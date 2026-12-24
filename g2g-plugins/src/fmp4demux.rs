// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Fragmented-MP4 / CMAF byte-stream demuxer (Fmp4Demux): `ByteStream{IsoBmff}`
//! in, `CompressedVideo{H264|H265}` Annex-B access units out. The streaming
//! counterpart of the file-based [`Mp4Src`](crate::mp4src); both share the
//! `fmp4` parser. This is what an HLS/DASH fMP4 segment stream
//! (init segment + media fragments) feeds into, the analog of `tsdemux` for the
//! TS path.
//!
//! Bytes arrive in arbitrary chunks (whole segments, or split mid-box by a
//! generic source), so it buffers and processes one complete top-level box at a
//! time: `moov` yields the codec/geometry and the parameter sets, announced as
//! `CapsChanged` at the first `moof`, whose `tfhd` can declare the frame rate;
//! each `moof`+`mdat` pair yields samples. The out-of-band
//! parameter sets are prepended to the first emitted access unit so a decoder can
//! start. Single video track; the profile `mp4mux` writes (see `fmp4`).

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::runtime::{ElementSeekRoute, SeekController};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim,
    ElementMetadata, FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    Rate, Segment, VideoCodec,
};
#[cfg(any(feature = "hls", feature = "mp4-cenc"))]
use g2g_core::{PropError, PropValue, PropertySpec};

use crate::demuxseek::{Admitted, DemuxSeek};
use crate::fifobuffer::FifoBuffer;
use crate::fmp4::{
    fragment_framerate_q16, parse_all_tracks, parse_fragments, parse_fragments_multi, parse_header,
    parse_tile_base_header, prepend_param_sets, starts_with_param_set, starts_with_tile_base,
    FragmentStarts, FragmentTrack, Header, Sample, TrackHeader,
};
use crate::mp4box::{find_box, next_box_len};
use crate::mp4tileset::{absent_samples, TileSets};
use crate::pcmclip::shifted_by;

// what its pad template lists, and negotiation picks from
const OUTPUT_CODECS: [VideoCodec; 2] = [VideoCodec::H264, VideoCodec::H265];

// an H.265 tile base with its tile tracks, whose samples join into the base's pictures
#[derive(Debug)]
struct TileSetTracks {
    tracks: Vec<TrackHeader>,
    samples: TileSets,
}

impl TileSetTracks {
    fn read(moov: &[u8]) -> Result<Self, G2gError> {
        let mut tracks = parse_all_tracks(moov)?;
        let base = tracks.first().ok_or(G2gError::CapsMismatch)?.track_id;
        tracks.retain(|track| track.track_id == base || track.tile_base == Some(base));
        let mut samples = TileSets::default();
        samples.read_tracks(&tracks)?;
        Ok(Self { tracks, samples })
    }
}

fn track_samples(samples: Vec<(u32, Sample)>) -> Vec<Sample> {
    samples.into_iter().map(|(_, sample)| sample).collect()
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::fmp4demux::Fmp4Demux;
///
/// let element = Fmp4Demux::new();
/// ```
#[derive(Debug)]
pub struct Fmp4Demux {
    buffer: FifoBuffer<u8>,
    header: Option<Header>,
    tile_set: Option<TileSetTracks>,
    /// A `moof` box awaiting its following `mdat` to form a complete fragment,
    /// with its byte offset in the stream (which keys the content key in force).
    pending_moof: Option<(u64, Vec<u8>)>,
    fragment_starts: FragmentStarts,
    /// Negotiation-time output codec (refined from the `moov` at runtime).
    out_codec: VideoCodec,
    /// Prepend the config-record parameter sets to the first access unit.
    need_param_sets: bool,
    /// Content keys (a store shared with `HlsSrc`, or the `decryption-key(s)`
    /// properties); the IV comes from the init segment's `tenc` or the sample aux
    /// info. Without them an encrypted track fails loud.
    #[cfg(any(feature = "hls", feature = "mp4-cenc"))]
    decryption_keys: crate::cenc::DecryptionKeys,
    caps_sent: bool,
    /// Byte offset of the next box to leave `buffer`, in the stream as received.
    /// A rotating `#EXT-X-KEY` publishes its key against this coordinate, so a
    /// fragment decrypts with the key its own segment carried even when the
    /// source has already fetched (and published) later segments.
    stream_pos: u64,
    sequence: u64,
    configured: bool,
    // goes out with the first sample under it, once the init segment is read
    source_segment: Option<Segment>,
    /// Seek support: app time seeks drive an upstream byte-seek and a
    /// re-sync. Inert unless `with_seek` wired the controllers.
    seek: DemuxSeek<Sample>,
}

impl Default for Fmp4Demux {
    fn default() -> Self {
        Self::new()
    }
}

impl Fmp4Demux {
    pub fn new() -> Self {
        Self {
            buffer: FifoBuffer::default(),
            header: None,
            tile_set: None,
            pending_moof: None,
            fragment_starts: FragmentStarts::default(),
            out_codec: VideoCodec::H264,
            need_param_sets: true,
            #[cfg(any(feature = "hls", feature = "mp4-cenc"))]
            decryption_keys: crate::cenc::DecryptionKeys::default(),
            caps_sent: false,
            stream_pos: 0,
            sequence: 0,
            configured: false,
            source_segment: None,
            seek: DemuxSeek::default(),
        }
    }

    /// Make the demuxer seekable: `app` carries app time seeks; `upstream`
    /// is the byte source's ([`FileSrc`](crate::filesrc)) byte-seek controller,
    /// which a time seek drives to reposition the stream. On the resulting
    /// `Flush` the parser resets and re-syncs from the keyframe at/before target.
    pub fn with_seek(mut self, app: SeekController, upstream: SeekController) -> Self {
        AsyncElement::set_seek(&mut self, app, upstream);
        self
    }

    /// Reset the parser for a discontinuity (a `Flush` / seek): drop buffered
    /// bytes and any half-formed fragment, and re-prepend parameter sets to the
    /// next emitted access unit. The codec / caps are unchanged (same file), so
    /// `header` / `caps_sent` are kept (no redundant `CapsChanged`).
    fn reset_parser(&mut self) {
        // The byte coordinate restarts with the re-read stream: the source zeroes
        // its own counter at the same flush, so published keys stay aligned.
        self.stream_pos = 0;
        self.buffer.clear();
        self.pending_moof = None;
        self.fragment_starts = FragmentStarts::default();
        self.need_param_sets = true;
        if let Some(tile_set) = &mut self.tile_set {
            tile_set.samples.discard();
        }
    }

    /// Share the cbcs key handle a `HlsSrc` publishes into (the auto-wired HLS
    /// SAMPLE-AES path for fMP4/CMAF). The decryptor pairs it with the constant
    /// IV from the segment's `tenc`.
    #[cfg(any(feature = "hls", feature = "mp4-cenc"))]
    pub fn with_cbcs_key_handle(mut self, handle: crate::cenc::CencKeyHandle) -> Self {
        self.decryption_keys.share(handle);
        self
    }

    /// Parse a fragment's samples, decrypting in place when the track is
    /// encrypted: each sample's key comes from the shared store, selected by the
    /// KID the container names and by the fragment's position in the stream (so a
    /// mid-stream key rotation switches at the right segment). The scheme, IV and
    /// pattern come from the sample's own crypto (`tenc` defaults folded with the
    /// fragment's aux info and `seig` groups).
    #[cfg(any(feature = "hls", feature = "mp4-cenc"))]
    fn parse_fragment_samples(
        &mut self,
        frag: &[u8],
        frag_at: u64,
        track: FragmentTrack<'_>,
    ) -> Result<Vec<Sample>, G2gError> {
        if track.cenc.is_none() {
            return parse_fragments(frag, track, frag_at, &mut self.fragment_starts, None);
        }
        let mut decrypt = self
            .decryption_keys
            .decryptor()
            .ok_or(G2gError::CapsMismatch)?;
        parse_fragments(
            frag,
            track,
            frag_at,
            &mut self.fragment_starts,
            Some(&mut decrypt),
        )
    }

    /// Without the `hls` or `mp4-cenc` feature there is no AES: an encrypted track fails loud.
    #[cfg(not(any(feature = "hls", feature = "mp4-cenc")))]
    fn parse_fragment_samples(
        &mut self,
        frag: &[u8],
        frag_at: u64,
        track: FragmentTrack<'_>,
    ) -> Result<Vec<Sample>, G2gError> {
        parse_fragments(frag, track, frag_at, &mut self.fragment_starts, None)
    }

    fn input_caps() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        }
    }

    // filesrc types a fragmented file as the whole-file `Mp4` form, which reads the same
    fn accepts_input(caps: &Caps) -> bool {
        matches!(
            caps,
            Caps::ByteStream {
                encoding: ByteStreamEncoding::IsoBmff | ByteStreamEncoding::Mp4
            }
        )
    }

    fn output_caps(
        codec: VideoCodec,
        width: Dim,
        height: Dim,
        framerate: Rate,
        pixel_aspect: g2g_core::PixelAspect,
        colorimetry: g2g_core::Colorimetry,
    ) -> Caps {
        Caps::CompressedVideo {
            codec,
            width,
            height,
            framerate,
            colorimetry,
            pixel_aspect,
            alignment: crate::annexb::sample_alignment(codec),
        }
    }

    // re-reading the moov on a seek does not re-announce the unchanged caps
    async fn announce_caps(
        &mut self,
        moof_box: &[u8],
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if self.caps_sent {
            return Ok(());
        }
        let Some(header) = &self.header else {
            return Ok(());
        };
        let framerate_q16 = header.framerate_q16.or_else(|| {
            find_box(moof_box, b"moof").and_then(|moof| fragment_framerate_q16(moof, header))
        });
        let caps = Self::output_caps(
            header.codec,
            Dim::Fixed(header.width),
            Dim::Fixed(header.height),
            framerate_q16.map_or(Rate::Any, Rate::Fixed),
            header.pixel_aspect,
            header.colorimetry,
        );
        self.out_codec = header.codec;
        out.push(PipelinePacket::CapsChanged(caps)).await?;
        self.caps_sent = true;
        Ok(())
    }

    /// Process every complete top-level box now buffered, emitting access units.
    async fn drain(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        while let Some(total) = next_box_len(self.buffer.as_slice())? {
            if self.buffer.len() < total {
                break; // wait for the rest of this box
            }
            let box_at = self.stream_pos;
            self.stream_pos = self.stream_pos.saturating_add(total as u64);
            let kind: [u8; 4] = self.buffer.as_slice()[4..8]
                .try_into()
                .expect("8-byte box header");
            match &kind {
                b"moov" => {
                    let moov = self.buffer.take_front(total);
                    self.finish_tile_set(out).await?;
                    (self.header, self.tile_set) = match starts_with_tile_base(&moov) {
                        true => (
                            Some(parse_tile_base_header(&moov)?),
                            Some(TileSetTracks::read(&moov)?),
                        ),
                        false => (Some(parse_header(&moov)?), None),
                    };
                }
                b"moof" => {
                    let moof = self.buffer.take_front(total);
                    self.announce_caps(&moof, out).await?;
                    if let Some(tile_set) = &mut self.tile_set {
                        let absent = find_box(&moof, b"moof").and_then(absent_samples);
                        if let Some(absent) = absent {
                            let joined =
                                tile_set.samples.join_without(&absent, &tile_set.tracks)?;
                            self.emit_samples(track_samples(joined), out).await?;
                            continue;
                        }
                    }
                    self.pending_moof = Some((box_at, moof));
                }
                b"mdat" => {
                    let mdat = &self.buffer.as_slice()[..total];
                    let pending_moof = self.pending_moof.take().map(|(frag_at, mut frag)| {
                        frag.extend_from_slice(mdat);
                        (frag_at, frag)
                    });
                    self.buffer.discard(total);
                    let Some((frag_at, frag)) = pending_moof else {
                        return Err(G2gError::CapsMismatch); // mdat without moof
                    };
                    // header must exist (moov precedes the first fragment)
                    let Some(header) = self.header.as_ref() else {
                        return Err(G2gError::CapsMismatch);
                    };
                    if let Some(tile_set) = &mut self.tile_set {
                        #[cfg(any(feature = "hls", feature = "mp4-cenc"))]
                        let mut decryptor = self.decryption_keys.decryptor();
                        #[cfg(any(feature = "hls", feature = "mp4-cenc"))]
                        let decrypt = decryptor
                            .as_mut()
                            .map(|d| d as crate::fmp4::SampleDecrypt<'_>);
                        #[cfg(not(any(feature = "hls", feature = "mp4-cenc")))]
                        let decrypt = None;
                        let stored = parse_fragments_multi(
                            &frag,
                            &tile_set.tracks,
                            frag_at,
                            &mut self.fragment_starts,
                            decrypt,
                        )?;
                        let joined = tile_set.samples.join(stored)?;
                        self.emit_samples(track_samples(joined), out).await?;
                        continue;
                    }
                    let header = header.clone();

                    let samples =
                        self.parse_fragment_samples(&frag, frag_at, header.fragment_track())?;
                    self.emit_samples(samples, out).await?;
                }
                // ftyp / styp / sidx / free / etc.: not needed for demux
                _ => self.buffer.discard(total),
            }
        }
        Ok(())
    }

    // the pictures still held go out with the tiles they have
    async fn finish_tile_set(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let Some(tile_set) = &mut self.tile_set else {
            return Ok(());
        };
        let joined = tile_set.samples.finish()?;
        self.emit_samples(track_samples(joined), out).await
    }

    async fn emit_samples(
        &mut self,
        samples: Vec<Sample>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        for s in samples {
            // M362 seek: hold samples from the keyframe at/before the
            // target until the target, then a fresh segment and them.
            let admitted = self
                .seek
                .admit_reordered(0, s.pts_ns, s.dts_ns, s.keyframe, s);
            self.send_admitted(admitted, out).await?;
        }
        Ok(())
    }

    async fn send_admitted(
        &mut self,
        admitted: Admitted<Sample>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let Some(header) = &self.header else {
            return Ok(());
        };
        let codec = header.codec;
        let param_sets = header.param_sets.clone();
        if let Some(seg) = admitted.segment {
            out.push(PipelinePacket::Segment(seg)).await?;
        }
        if let Some(segment) = self.source_segment.take() {
            // the samples go out with their media times
            let on_media_time = shifted_by(segment, -header.edit_shift_ns(&self.fragment_starts));
            out.push(PipelinePacket::Segment(on_media_time)).await?;
        }
        for s in admitted {
            let opening = self.seek.opening_segment(s.pts_ns);
            if let Some(seg) = self.seek.lowered_segment(s.pts_ns).or(opening) {
                out.push(PipelinePacket::Segment(seg)).await?;
            }
            let mut annexb = s.annexb;
            if self.need_param_sets && !starts_with_param_set(&annexb, codec) {
                annexb = prepend_param_sets(&annexb, &param_sets, codec);
            }
            self.need_param_sets = false;
            let frame = Frame::from_system_bytes(
                annexb,
                FrameTiming {
                    pts_ns: s.pts_ns,
                    dts_ns: s.dts_ns,
                    duration_ns: s.duration_ns,
                    capture_ns: s.pts_ns,
                    arrival_ns: g2g_core::metrics::monotonic_ns(),
                    keyframe: s.keyframe, // fMP4 trun keyframe flag
                    ..FrameTiming::default()
                },
                self.sequence,
            );
            self.sequence += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

impl AsyncElement for Fmp4Demux {
    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.seek.with(app, upstream);
    }

    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if Self::accepts_input(upstream_caps) {
            return Ok(upstream_caps.clone());
        }
        upstream_caps.intersect(&Self::input_caps())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        // ByteStream{IsoBmff} or a file's Mp4 in -> the video track out. The default codec, or the one
        // downstream takes, is refined from the moov via CapsChanged at runtime (like tsdemux).
        let mut codecs = OUTPUT_CODECS;
        codecs.sort_by_key(|codec| *codec != self.out_codec);
        CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| {
            if Self::accepts_input(input) {
                CapsSet::from_alternatives(
                    codecs.map(crate::typefind::elementary_video_caps).to_vec(),
                )
            } else {
                CapsSet::from_alternatives(Vec::new())
            }
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if !Self::accepts_input(absolute_caps) {
            return Err(G2gError::CapsMismatch);
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "fMP4 / CMAF demuxer",
            "Codec/Demuxer",
            "Demuxes a fragmented-MP4 / CMAF byte stream",
            crate::AARON_BOXER,
        )
    }

    #[cfg(any(feature = "hls", feature = "mp4-cenc"))]
    fn properties(&self) -> &'static [PropertySpec] {
        &[
            crate::cenc::DecryptionKeys::KEY_SPEC,
            crate::cenc::DecryptionKeys::KEYS_SPEC,
        ]
    }

    #[cfg(any(feature = "hls", feature = "mp4-cenc"))]
    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        self.decryption_keys.set_property(name, &value)
    }

    #[cfg(any(feature = "hls", feature = "mp4-cenc"))]
    fn content_key_slot(&mut self) -> Option<&mut Option<g2g_core::runtime::ContentKeyStore>> {
        Some(self.decryption_keys.content_key_slot())
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            // M362: a pending app seek triggers an upstream byte-seek; until its
            // `Flush` returns, drop input so no stale pre-seek units are emitted.
            self.seek.hold_at_segment_end().await;
            self.seek.poll_request();
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.buffer.extend_from_slice(slice);
                    self.drain(out).await?;
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => self.process(PipelinePacket::Eos, out).await?,
                // The upstream byte-seek's flush: reset the parser, then re-sync
                // from the re-read stream. Forward it downstream unless the seek
                // was non-flushing.
                PipelinePacket::Flush => {
                    let forward = self.seek.on_flush();
                    self.reset_parser();
                    if forward {
                        out.push(PipelinePacket::Flush).await?;
                    }
                }
                // Incomplete trailing boxes are dropped. The
                // runner's transform arm forwards the EOS itself.
                PipelinePacket::Eos => {
                    if self
                        .seek
                        .eos_before_flush(self.seek.dropping_input())
                        .await?
                    {
                        return Ok(());
                    }
                    self.finish_tile_set(out).await?;
                    let last = self.seek.admit_end(0);
                    self.send_admitted(last, out).await?;
                    self.seek.end_and_wait_for_seek(out).await?;
                }
                PipelinePacket::CapsChanged(_) => {}
                // hlssrc and dashsrc place a segment on the presentation timeline, any other source leaves the runner's opening one
                PipelinePacket::Segment(segment) if segment != Segment::new() => {
                    self.seek.keep_segment();
                    self.source_segment = Some(segment);
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for Fmp4Demux {
    fn pad_templates() -> Vec<PadTemplate> {
        let video = |codec| {
            Self::output_caps(
                codec,
                Dim::Any,
                Dim::Any,
                Rate::Any,
                g2g_core::PixelAspect::Any,
                g2g_core::Colorimetry::UNKNOWN,
            )
        };
        Vec::from([
            PadTemplate::sink(CapsSet::one(Self::input_caps())),
            PadTemplate::source(CapsSet::from_alternatives(
                OUTPUT_CODECS.map(video).to_vec(),
            )),
        ])
    }
}

#[cfg(fuzzing)]
pub fn fuzz_parse(data: &[u8]) {
    let mut demux = Fmp4Demux::new();
    if demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
        .is_err()
    {
        return;
    }
    let frame = Frame::from_system_bytes(data.to_vec(), FrameTiming::default(), 0);
    let _ = crate::fuzz_process(&mut demux, PipelinePacket::DataFrame(frame));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_box_len_distinguishes_incomplete_from_malformed() {
        // Fewer than 8 bytes: header not yet buffered, keep waiting.
        assert_eq!(next_box_len(&[0, 0, 0, 16, b'm']), Ok(None));
        // size==1 large-size form without the full 64-bit field yet: keep waiting.
        assert_eq!(
            next_box_len(&[0, 0, 0, 1, b'm', b'd', b'a', b't', 0, 0, 0, 0]),
            Ok(None)
        );
        // A framed box reports its total length.
        assert_eq!(
            next_box_len(&[0, 0, 0, 16, b'f', b't', b'y', b'p']),
            Ok(Some(16))
        );
        // size < 8 is malformed: fail loud instead of stalling the demuxer.
        assert_eq!(
            next_box_len(&[0, 0, 0, 0, b'm', b'o', b'o', b'v']),
            Err(G2gError::CapsMismatch)
        );
        assert_eq!(
            next_box_len(&[0, 0, 0, 7, b'f', b'r', b'e', b'e']),
            Err(G2gError::CapsMismatch)
        );
    }

    #[test]
    fn a_fragment_without_tfdt_starts_where_the_previous_one_ended() {
        use crate::testutil::{data_pts_ns, run, two_fragments_with_and_without_tfdt};
        let (with_tfdt, without_tfdt) = two_fragments_with_and_without_tfdt();
        let demux = |file: &[u8]| {
            let sink = run(&mut Fmp4Demux::new(), &Fmp4Demux::input_caps(), &[file]);
            data_pts_ns(&sink.packets)
        };
        assert_eq!(demux(&without_tfdt), demux(&with_tfdt));
    }
}
