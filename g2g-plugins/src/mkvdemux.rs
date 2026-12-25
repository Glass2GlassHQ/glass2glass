// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Matroska / WebM demuxer element: `Caps::ByteStream{Matroska}` in, one
//! selected elementary stream out. Video leaves as `Caps::CompressedVideo`
//! (H.264 / H.265 / VP8 / VP9 / AV1 / AV2), audio as `Caps::Audio` (AAC / Opus).
//!
//! Wraps the pure [`crate::matroska::MatroskaDemuxer`] parser, the MKV sibling of
//! [`crate::tsdemux::TsDemux`]. The parser reassembles every track the Segment's
//! Tracks element names; this element has one output pad, so a [`MkvStream`]
//! selection picks which to emit, and a second `mkvdemux` selecting another
//! stream demuxes the rest of the file. CPU, `no_std` baseline.
//!
//! ```text
//! filesrc(location=x.webm, caps=ByteStream{Matroska}) ! mkvdemux stream=vp9 ! <decoder> ! <sink>
//! mkvdemux stream=opus ! <audio>
//! ```
//!
//! The selection is by codec, like `TsDemux`, because the output pad's media type
//! is fixed at negotiation before any byte is parsed. Unlike `TsDemux`, the
//! Tracks element carries concrete geometry / audio parameters, so once parsed
//! the demuxer refines the caps itself via `CapsChanged` (no downstream parser
//! needed for the dimensions). The default is `Vp9`, WebM's video codec; set the
//! `stream` property to match the file.
//!
//! Seeking uses the `Cues` index: with it parsed the demuxer byte-seeks
//! straight to the target Cluster, keeping its parser state. When `Cues` sit at
//! the end of the file (the common layout) and a `SeekHead` at the start locates
//! them, a seek first prefetches them (a byte-seek to `Cues`, parse, then a
//! byte-seek to the target) so the first seek is index-fast without reading
//! the whole file. With neither, it falls back to a re-scan from offset 0.
//!
//! Scope (v1): the first track of the selected codec; multi-track-of-one-codec
//! selection and lacing are follow-ups (design/containers.md).

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::caps::framerate_q16_from_fraction;
use g2g_core::frame::Frame;
use g2g_core::log::Target;
use g2g_core::runtime::{ElementSeekRoute, SeekController, StreamSelectController};
use g2g_core::CodecTag;
use g2g_core::{
    g2g_error, g2g_warn, AsyncElement, AudioFormat, BusHandle, BusMessage, ByteStreamEncoding,
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, FrameTiming, G2gError,
    MultiOutputElement, MultiOutputSink, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    ProResVariant, PropError, PropKind, PropValue, PropertySpec, Rate, RawVideoFormat, Segment,
    Stream, StreamType, SubPictureFormat, TagList, TagScope, TextFormat, VideoCodec,
};

use crate::avidemux::pcm_alternatives;
use crate::codectag::{tagged_stream_name, TaggedStream};
use crate::outputselector::push_to_every_port;
use crate::streamtags::{tags_packet, HeldTags};

use crate::aacparse::{adts_from_asc, is_raw_aac_config};
use crate::demuxseek::{decoder_preroll_ns, Admitted, DemuxSeek, SeekUnit, SharedSegment};
use crate::demuxstreams::{confirm_selection, map_ports, post_collection, take_selection};
use crate::matroska::{prores_frame_with_header, MatroskaDemuxer, MkvCodec, MkvTrack};
use crate::openingunits::{OpeningUnits, UnitPlace};
use crate::pcmclip::{presentation_after, shifted_by, within_presentation};
use crate::silenttext::SilentTextPorts;
use crate::typefind::{container_video_caps, framerate_within_placeholder, with_picture_size};
use crate::uncompressedvideo::{
    raw_video_caps, raw_video_formats, raw_video_frame_bytes, raw_video_placeholder_caps,
    raw_video_stream_from_str, raw_video_stream_str, warn_short_raw_video_frame, with_colorimetry,
};

const NANOSECONDS_PER_SECOND: u32 = 1_000_000_000;

// the track's DefaultDuration as a rate, Any when absent or outside the negotiated range
fn default_duration_framerate(default_duration_ns: u64) -> Rate {
    let framerate_q16 = u32::try_from(default_duration_ns)
        .ok()
        .and_then(|duration| framerate_q16_from_fraction(NANOSECONDS_PER_SECOND, duration));
    framerate_within_placeholder(framerate_q16)
}

/// Which elementary stream a [`MkvDemux`] instance forwards. One output pad
/// carries one stream; the choice is by codec because the output caps are fixed
/// at negotiation before any byte is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MkvStream {
    H264,
    H265,
    H266,
    Vp8,
    /// The first VP9 video stream. The default (WebM's video codec).
    #[default]
    Vp9,
    Av1,
    Mjpeg,
    Aac,
    Opus,
    /// The first AC-3 audio stream (`A_AC3`).
    Ac3,
    /// The first FLAC audio stream (`A_FLAC`); its `CodecPrivate` `fLaC` header
    /// is forwarded in-band before the first frame (decoder extradata).
    Flac,
    // the three header packets of its `CodecPrivate` go in band ahead of the first block
    Vorbis,
    /// A timed-text subtitle stream (`S_TEXT/UTF8` -> `Caps::Text { format }`).
    Subtitle(TextFormat),
    /// A DVD subpicture (bitmap) subtitle stream (`S_VOBSUB` ->
    /// `Caps::SubPicture { VobSub }`). The track's `CodecPrivate` (the `.idx`
    /// text with the palette and display size) is forwarded in band before the
    /// first cue, the way the FLAC / Opus headers are.
    VobSub,
    /// A DVB subtitle (bitmap) stream (`S_DVBSUB` -> `Caps::SubPicture
    /// { DvbSub }`). Its `CodecPrivate` (the composition / ancillary page ids)
    /// is forwarded in band the same way.
    DvbSub,
    /// A Blu-ray PGS subtitle (bitmap) stream (`S_HDMV/PGS` ->
    /// `Caps::SubPicture { Pgs }`). Everything the decoder needs is in the
    /// blocks, so there is no config frame to forward.
    Pgs,
    /// The first raw PCM audio stream (`A_PCM/*`) of this PCM sample format.
    Pcm(AudioFormat),
    RawVideo(RawVideoFormat),
    Theora,
    ProRes(ProResVariant),
    // the first `V_MS/VFW/FOURCC` / `V_QUICKTIME` track of this tag, its `CodecPrivate` leading it
    TaggedVideo(CodecTag),
    // the first `A_MS/ACM` track of this tag, its `CodecPrivate` leading it
    TaggedAudio(CodecTag),
    Mp2,
    Mp3,
    // the first `A_MS/ACM` track whose WAVEFORMATEX names this format
    AcmAudio(AudioFormat),
    Mpeg2,
    Mpeg4Part2,
    Av2,
    // the first `A_EAC3` track
    Eac3,
    // the first `A_DTS` stream
    Dts,
    // the first `A_WAVPACK4` stream, its block headers rebuilt
    Wavpack,
}

/// A Matroska `Cues` prefetch in flight: an end-of-file `Cues` index
/// located by a `SeekHead` is fetched via a byte-seek *before* the real seek, so
/// the demuxer can then jump straight to the target Cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CuePrefetch {
    Idle,
    /// Byte-seek to the `Cues` element issued; `flushed` flips on the upstream
    /// flush, after which incoming bytes are the `Cues` element to parse.
    Fetching {
        target_pts_ns: u64,
        flushed: bool,
    },
}

impl CuePrefetch {
    /// Service a pending app seek. Three paths, cheapest first:
    /// `Cues` already parsed -> seek straight to the target Cluster; only a
    /// `SeekHead` locating `Cues` -> prefetch them (byte-seek to `Cues`, then to
    /// the target); neither -> re-scan from offset 0. A no-op while a seek or
    /// prefetch is already in flight, or with no pending app seek.
    fn poll(&mut self, seek: &mut DemuxSeek<crate::matroska::MkvFrame>, demux: &MatroskaDemuxer) {
        if *self != CuePrefetch::Idle || seek.is_seeking() || !seek.app_seek_pending() {
            return;
        }
        if !demux.cues().is_empty() {
            // Index known: seek directly to the target Cluster.
            seek.poll_request_indexed(|t| demux.cue_seek_offset(t));
        } else if let (Some(cues_off), Some(stream_start_ns)) = (
            // filesrc reads on to the end of the file after the Cues, and returns there unless the run parks it
            demux
                .cue_index_offset()
                .filter(|_| seek.takes_seeks_after_end()),
            seek.stream_start_ns(),
        ) {
            // Index located but not parsed: prefetch it before the real seek.
            if let Some(app_seek) = seek.take_app_seek() {
                seek.seek_upstream(cues_off);
                *self = CuePrefetch::Fetching {
                    target_pts_ns: app_seek.start.saturating_add(stream_start_ns),
                    flushed: false,
                };
            }
        } else {
            // No index at all, or no first frame yet to count the target from:
            // re-scan from the start (M364).
            seek.poll_request_indexed(|_| None);
        }
    }

    fn take_bytes(
        &mut self,
        seek: &mut DemuxSeek<crate::matroska::MkvFrame>,
        demux: &mut MatroskaDemuxer,
        slice: &[u8],
    ) -> bool {
        match *self {
            // Awaiting the prefetch byte-seek's flush: drop in-flight
            // pre-seek bytes (the same as `dropping_input`).
            CuePrefetch::Fetching { flushed: false, .. } => true,
            // Reading the Cues element: parse it (emit nothing); once
            // the index is populated, seek to the real target Cluster.
            CuePrefetch::Fetching {
                flushed: true,
                target_pts_ns,
            } => {
                demux.push_data(slice);
                if !demux.cues().is_empty() {
                    let off = demux
                        .cue_seek_offset(seek.decode_start_ns(target_pts_ns))
                        .unwrap_or(0);
                    seek.begin_indexed_seek(target_pts_ns, off);
                    *self = CuePrefetch::Idle;
                }
                true
            }
            CuePrefetch::Idle => false,
        }
    }

    fn take_flush(&mut self, demux: &mut MatroskaDemuxer) -> bool {
        let CuePrefetch::Fetching {
            target_pts_ns,
            flushed: false,
        } = *self
        else {
            return false;
        };
        *self = CuePrefetch::Fetching {
            target_pts_ns,
            flushed: true,
        };
        demux.reset_keeping_tracks();
        true
    }
}

/// Demuxes a Matroska / WebM byte stream into one selected elementary stream.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::mkvdemux::{MkvDemux, MkvStream};
///
/// let demux = MkvDemux::new().with_stream(MkvStream::H264);
/// ```
#[derive(Debug)]
pub struct MkvDemux {
    demux: MatroskaDemuxer,
    stream: MkvStream,
    // the TrackNumber among the tracks of `stream`'s codec, `None` for the first of them
    track_number: Option<u64>,
    configured: bool,
    emitted: u64,
    last_caps: Option<Caps>,
    bus: Option<BusHandle>,
    /// Bus posting of the container's tags and chapters, once each.
    metadata: MetadataPoster,
    /// Set once the `StreamCollection` has been announced, so the demuxer
    /// posts the available-streams list once, when the `Tracks` element parses.
    collection_posted: bool,
    /// App-driven stream selection: the app names the stream id to forward
    /// (from the announced collection); the demuxer switches its single output to
    /// that track. Inert unless `with_stream_select` wired it.
    stream_select: Option<StreamSelectController>,
    /// Seek support: app time seeks drive an upstream byte-seek and a
    /// re-sync. Inert unless `with_seek` wired the controllers.
    opening: OpeningUnits<crate::matroska::MkvFrame>,
    seek: DemuxSeek<crate::matroska::MkvFrame>,
    /// Whether the selected track's `CodecPrivate` has been forwarded in-band,
    /// once, before its first frame (see [`config_headers`]). Re-armed on a flush.
    config_sent: bool,
    /// `Cues`-prefetch state. `Idle` outside a prefetch.
    prefetch: CuePrefetch,
    presented: Segment,
}

impl Default for MkvDemux {
    fn default() -> Self {
        Self::new()
    }
}

impl MkvDemux {
    pub fn new() -> Self {
        Self {
            demux: MatroskaDemuxer::new(),
            stream: MkvStream::default(),
            track_number: None,
            configured: false,
            emitted: 0,
            last_caps: None,
            bus: None,
            metadata: MetadataPoster::default(),
            collection_posted: false,
            stream_select: None,
            opening: OpeningUnits::default(),
            seek: DemuxSeek::default(),
            config_sent: false,
            prefetch: CuePrefetch::Idle,
            presented: Segment::new(),
        }
    }

    /// Make the demuxer seekable: `app` carries app time seeks; `upstream`
    /// is the byte source's (`FileSrc`) byte-seek controller.
    /// On a time seek the demuxer rewinds the source and re-syncs from the
    /// keyframe at/before the target; with a `Cues` index (parsed, or located via a
    /// `SeekHead` and prefetched) it jumps straight to the Cluster.
    pub fn with_seek(mut self, app: SeekController, upstream: SeekController) -> Self {
        AsyncElement::set_seek(&mut self, app, upstream);
        self
    }

    /// Reset the parser for a discontinuity (a `Flush` / seek): drop the
    /// demuxer's EBML/Cluster state, which the re-read stream re-establishes from
    /// its EBML header. The codec / caps and posted tags are unchanged (same
    /// file), so `last_caps` / `tags` are kept (no redundant re-emit).
    fn reset_parser(&mut self) {
        self.demux.reset();
    }

    // the AES key for each ContentEncKeyID of a WebM Encryption track
    #[cfg(feature = "matroska-decrypt")]
    pub fn with_content_keys(mut self, keys: &[([u8; 16], [u8; 16])]) -> Self {
        self.demux = core::mem::take(&mut self.demux).with_content_keys(keys);
        self
    }

    /// Select which elementary stream to forward (default [`MkvStream::Vp9`]).
    pub fn with_stream(mut self, stream: MkvStream) -> Self {
        self.stream = stream;
        self
    }

    /// Attach the pipeline bus so the Segment's `Tags` / `Info` `Title` metadata
    /// posts as a [`BusMessage::Tag`] once parsed, and a `Targets`-scoped tag as
    /// a [`BusMessage::StreamTag`] on its track's stream id.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    /// Make the demuxer's output stream app-selectable: the controller
    /// carries a selection of stream ids (from the announced collection); the
    /// demuxer switches its single output to the named track and confirms the
    /// active id on the bus ([`BusMessage::StreamsSelected`]). Pair with
    /// [`with_bus`](Self::with_bus) so the app can discover the ids first.
    pub fn with_stream_select(mut self, select: StreamSelectController) -> Self {
        self.stream_select = Some(select);
        self
    }

    /// The elementary stream this instance forwards.
    pub fn stream(&self) -> MkvStream {
        self.stream
    }

    /// Count of frames forwarded.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    /// The input this element accepts: a Matroska / WebM byte stream.
    fn input_caps() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska,
        }
    }

    /// The placeholder output caps for the selected stream at negotiation. Video
    /// geometry is unknown until Tracks is parsed, so it advertises a fixatable
    /// `Range` refined via `CapsChanged`; audio advertises a sentinel
    /// channels/rate, likewise refined once Tracks lands.
    fn output_caps(stream: MkvStream) -> Caps {
        match stream {
            MkvStream::H264 => container_video_caps(VideoCodec::H264),
            MkvStream::H265 => container_video_caps(VideoCodec::H265),
            MkvStream::H266 => container_video_caps(VideoCodec::H266),
            MkvStream::Vp8 => container_video_caps(VideoCodec::Vp8),
            MkvStream::Vp9 => container_video_caps(VideoCodec::Vp9),
            MkvStream::Av1 => container_video_caps(VideoCodec::Av1),
            MkvStream::Av2 => container_video_caps(VideoCodec::Av2),
            MkvStream::Mjpeg => container_video_caps(VideoCodec::Mjpeg),
            MkvStream::Mpeg2 => container_video_caps(VideoCodec::Mpeg2),
            MkvStream::Mpeg4Part2 => container_video_caps(VideoCodec::Mpeg4Part2),
            MkvStream::Theora => container_video_caps(VideoCodec::Theora),
            MkvStream::ProRes(variant) => container_video_caps(VideoCodec::ProRes { variant }),
            MkvStream::Aac => Caps::Audio {
                format: AudioFormat::Aac,
                channels: 0,
                sample_rate: 0,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            },
            MkvStream::Ac3 => Caps::Audio {
                format: AudioFormat::Ac3,
                channels: 0,
                sample_rate: 0,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            },
            MkvStream::Flac => Caps::Audio {
                format: AudioFormat::Flac,
                channels: 0,
                sample_rate: 0,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            },
            MkvStream::Opus => Caps::Audio {
                format: AudioFormat::Opus,
                channels: 0,
                sample_rate: 0,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            },
            MkvStream::Vorbis => Caps::Audio {
                format: AudioFormat::Vorbis,
                channels: 0,
                sample_rate: 0,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            },
            MkvStream::Mp2 => crate::typefind::elementary_audio_caps(AudioFormat::Mp2),
            MkvStream::Eac3 => crate::typefind::elementary_audio_caps(AudioFormat::Eac3),
            MkvStream::Mp3 => crate::typefind::elementary_audio_caps(AudioFormat::Mp3),
            MkvStream::Dts => crate::typefind::elementary_audio_caps(AudioFormat::Dts),
            MkvStream::Wavpack => crate::typefind::elementary_audio_caps(AudioFormat::Wavpack),
            // Every subtitle stream is de-framed to plain UTF-8 cue text at emit
            // (the source syntax, `S_TEXT/UTF8` / `ASS` / `WEBVTT`, only selects the
            // de-framing), so the forwarded caps is always `Text { Utf8 }`.
            MkvStream::Subtitle(_) => Caps::Text {
                format: TextFormat::Utf8,
            },
            MkvStream::VobSub => Caps::SubPicture {
                format: SubPictureFormat::VobSub,
            },
            MkvStream::DvbSub => Caps::SubPicture {
                format: SubPictureFormat::DvbSub,
            },
            MkvStream::Pgs => Caps::SubPicture {
                format: SubPictureFormat::Pgs,
            },
            MkvStream::Pcm(format) | MkvStream::AcmAudio(format) => Caps::Audio {
                format,
                channels: 0,
                sample_rate: 0,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            },
            MkvStream::RawVideo(format) => raw_video_placeholder_caps(format),
            MkvStream::TaggedVideo(tag) => container_video_caps(VideoCodec::Tagged(tag)),
            MkvStream::TaggedAudio(tag) => Caps::Audio {
                format: AudioFormat::Tagged(tag),
                channels: 0,
                sample_rate: 0,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            },
        }
    }

    /// The concrete caps for the selected track once Tracks has been parsed,
    /// with real geometry / audio parameters. `None` until the track is known.
    fn concrete_caps(&self) -> Option<Caps> {
        Self::concrete_caps_of(&self.demux, self.stream, self.track_number)
    }

    // the first track of the codec unless `track_number` pins one, the others stay out of the output
    fn selected_track(
        demux: &MatroskaDemuxer,
        stream: MkvStream,
        track_number: Option<u64>,
    ) -> Option<u64> {
        selected_track_entry(demux, stream, track_number).map(|t| t.number)
    }

    /// The concrete caps for `stream` in `demux` once Tracks has been parsed, with
    /// real geometry / audio parameters (`None` until that track is known). The
    /// stream-parameterized form [`concrete_caps`](Self::concrete_caps) and the
    /// multi-output [`MkvDemuxN`] share, so a per-port announce reuses it.
    fn concrete_caps_of(
        demux: &MatroskaDemuxer,
        stream: MkvStream,
        track_number: Option<u64>,
    ) -> Option<Caps> {
        let track = selected_track_entry(demux, stream, track_number)?;
        match Self::output_caps(stream) {
            Caps::CompressedVideo { codec, .. } if track.width > 0 && track.height > 0 => {
                Some(Caps::CompressedVideo {
                    codec,
                    width: Dim::Fixed(track.width),
                    height: Dim::Fixed(track.height),
                    framerate: default_duration_framerate(track.default_duration_ns),
                    colorimetry: track.colorimetry,
                    pixel_aspect: track.pixel_aspect,
                    alignment: crate::annexb::sample_alignment(codec),
                })
            }
            Caps::RawVideo { format, .. } if track.width > 0 && track.height > 0 => {
                Some(with_colorimetry(
                    raw_video_caps(
                        format,
                        Dim::Fixed(track.width),
                        Dim::Fixed(track.height),
                        default_duration_framerate(track.default_duration_ns),
                        track.pixel_aspect,
                    ),
                    track.colorimetry,
                ))
            }
            Caps::Audio { format, .. } if track.sample_rate > 0 => Some(Caps::Audio {
                format,
                channels: track.channels.max(1),
                sample_rate: track.sample_rate,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            }),
            // A text / subpicture track carries no geometry or rate to refine
            // here (a subpicture's display size rides its `CodecPrivate`), so
            // the caps is already final.
            final_caps @ (Caps::Text { .. } | Caps::SubPicture { .. }) => Some(final_caps),
            _ => None,
        }
    }

    /// Autoplug support: WebM / Matroska carries a single video elementary stream
    /// whose codec the caller cannot know up front (the default selection is Vp9),
    /// so a VP8 / AV1 / H.264 file would otherwise forward nothing. Once Tracks is
    /// parsed, if the selected stream's codec is absent, fall back to the file's
    /// first video track.
    fn auto_select_video_track(&mut self) {
        let tracks = self.demux.tracks();
        if tracks.is_empty()
            || self.track_number.is_some()
            || tracks
                .iter()
                .any(|t| codec_to_stream(t.codec) == Some(self.stream))
        {
            return;
        }
        if let Some(stream) = tracks.iter().find_map(|t| {
            matches!(
                t.codec,
                MkvCodec::H264
                    | MkvCodec::H265
                    | MkvCodec::H266
                    | MkvCodec::Vp8
                    | MkvCodec::Vp9
                    | MkvCodec::Av1
                    | MkvCodec::Av2
            )
            .then(|| codec_to_stream(t.codec))
            .flatten()
        }) {
            self.stream = stream;
        }
    }

    /// Post any tags parsed since the last call: whole-stream ones as a
    /// [`BusMessage::Tag`], `Targets`-scoped ones as a [`BusMessage::StreamTag`].
    /// Returns them for the output pad, none when nothing new has been parsed.
    fn post_tags(&mut self) -> FreshTags {
        self.metadata.post_chapters(&self.demux, self.bus.as_ref());
        self.metadata.post(&self.demux, self.bus.as_ref())
    }

    /// Announce every elementary stream the container declares as a
    /// [`BusMessage::StreamCollection`], once, when the `Tracks` element
    /// has parsed. Lists all tracks regardless of which one this instance
    /// forwards: the discovery half of the playbin model. A no-op without a bus,
    /// before Tracks is parsed, or once already posted (kept across a mid-segment
    /// seek's `reset_keeping_tracks`, so an unchanged collection re-posts).
    fn post_stream_collection(&mut self) {
        post_collection(
            &mut self.collection_posted,
            self.bus.as_ref(),
            "matroska-0",
            self.demux.tracks().iter().filter_map(Self::track_to_stream),
        );
    }

    /// Map one parsed Matroska track to a [`Stream`] for the collection: its kind
    /// (video / audio) and the [`Caps`] it carries, with concrete geometry / audio
    /// parameters when the track declared them. `None` for an unmappable codec.
    pub(crate) fn track_to_stream(track: &crate::matroska::MkvTrack) -> Option<Stream> {
        let id = stream_id(track.number);
        let dim = |pixels| match pixels {
            0 => Dim::Any,
            pixels => Dim::Fixed(pixels),
        };
        let video = |codec| Caps::CompressedVideo {
            codec,
            width: dim(track.width),
            height: dim(track.height),
            framerate: Rate::Any,
            colorimetry: track.colorimetry,
            pixel_aspect: track.pixel_aspect,
            alignment: crate::annexb::sample_alignment(codec),
        };
        let audio = |format| Caps::Audio {
            format,
            channels: track.channels.max(1),
            sample_rate: track.sample_rate,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        let (stream_type, caps) = match track.codec {
            MkvCodec::H264 => (StreamType::Video, video(VideoCodec::H264)),
            MkvCodec::H265 => (StreamType::Video, video(VideoCodec::H265)),
            MkvCodec::H266 => (StreamType::Video, video(VideoCodec::H266)),
            MkvCodec::Vp8 => (StreamType::Video, video(VideoCodec::Vp8)),
            MkvCodec::Vp9 => (StreamType::Video, video(VideoCodec::Vp9)),
            MkvCodec::Av1 => (StreamType::Video, video(VideoCodec::Av1)),
            MkvCodec::Av2 => (StreamType::Video, video(VideoCodec::Av2)),
            MkvCodec::Mjpeg => (StreamType::Video, video(VideoCodec::Mjpeg)),
            MkvCodec::Mpeg2 => (StreamType::Video, video(VideoCodec::Mpeg2)),
            MkvCodec::Mpeg4Part2 => (StreamType::Video, video(VideoCodec::Mpeg4Part2)),
            MkvCodec::Theora => (StreamType::Video, video(VideoCodec::Theora)),
            MkvCodec::ProRes(variant) => (StreamType::Video, video(VideoCodec::ProRes { variant })),
            MkvCodec::Aac => (StreamType::Audio, audio(AudioFormat::Aac)),
            MkvCodec::Opus => (StreamType::Audio, audio(AudioFormat::Opus)),
            MkvCodec::Ac3 => (StreamType::Audio, audio(AudioFormat::Ac3)),
            MkvCodec::Eac3 => (StreamType::Audio, audio(AudioFormat::Eac3)),
            MkvCodec::Dts => (StreamType::Audio, audio(AudioFormat::Dts)),
            MkvCodec::Wavpack => (StreamType::Audio, audio(AudioFormat::Wavpack)),
            MkvCodec::Flac => (StreamType::Audio, audio(AudioFormat::Flac)),
            MkvCodec::Vorbis => (StreamType::Audio, audio(AudioFormat::Vorbis)),
            MkvCodec::Mp2 => (StreamType::Audio, audio(AudioFormat::Mp2)),
            MkvCodec::Mp3 => (StreamType::Audio, audio(AudioFormat::Mp3)),
            MkvCodec::Pcm { format, .. } | MkvCodec::AcmAudio(format) => {
                (StreamType::Audio, audio(format))
            }
            MkvCodec::RawVideo(format) => (
                StreamType::Video,
                with_colorimetry(
                    raw_video_caps(
                        format,
                        dim(track.width),
                        dim(track.height),
                        Rate::Any,
                        track.pixel_aspect,
                    ),
                    track.colorimetry,
                ),
            ),
            MkvCodec::TaggedVideo(tag) => (StreamType::Video, video(VideoCodec::Tagged(tag))),
            MkvCodec::TaggedAudio(tag) => (StreamType::Audio, audio(AudioFormat::Tagged(tag))),
            // Forwarded as plain UTF-8 text (de-framed at emit), whatever the source.
            MkvCodec::Subtitle(_) => (
                StreamType::Text,
                Caps::Text {
                    format: TextFormat::Utf8,
                },
            ),
            MkvCodec::VobSub => (
                StreamType::Text,
                Caps::SubPicture {
                    format: SubPictureFormat::VobSub,
                },
            ),
            MkvCodec::DvbSub => (
                StreamType::Text,
                Caps::SubPicture {
                    format: SubPictureFormat::DvbSub,
                },
            ),
            MkvCodec::Pgs => (
                StreamType::Text,
                Caps::SubPicture {
                    format: SubPictureFormat::Pgs,
                },
            ),
            MkvCodec::Other => return None,
        };
        Some(Stream::new(id, stream_type, caps))
    }

    /// Apply any pending app stream selection: switch the single output to
    /// the first selected id that names a forwardable track, force a `CapsChanged`
    /// for the new stream, and confirm the active id on the bus
    /// ([`BusMessage::StreamsSelected`]). The current stream stays when no id
    /// resolves. A selection made before `Tracks` parses stays pending.
    fn apply_stream_selection(&mut self) {
        let tracks_known = !self.demux.tracks().is_empty();
        let Some(ids) = take_selection(self.stream_select.as_ref(), tracks_known) else {
            return;
        };
        let resolved = ids
            .into_iter()
            .find_map(|id| resolve_stream_id(&self.demux, &id).map(|track| (id, track)));
        let Some((id, (stream, track_number))) = resolved else {
            return;
        };
        let forwarded = Self::selected_track(&self.demux, self.stream, self.track_number);
        if forwarded != Some(track_number) {
            // Re-emit caps and codec config for the newly selected stream on the next frame.
            self.last_caps = None;
            self.config_sent = false;
        }
        self.stream = stream;
        self.track_number = Some(track_number);
        confirm_selection(self.bus.as_ref(), alloc::vec![id]);
    }

    /// Emit a `CapsChanged` once the selected track's concrete caps are known,
    /// then forward each demuxed frame of that stream.
    async fn emit_ready(&mut self, ended: bool, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if self.bus.is_some() {
            // Collection first: a per-track tag names a stream id from it.
            self.post_stream_collection();
        }
        let fresh_tags = self.post_tags();
        // Honor an app stream selection before computing this batch's caps, so the
        // switch (and its CapsChanged) takes effect for the frames forwarded now.
        self.apply_stream_selection();
        // Fall back to the file's actual video track when the default (Vp9)
        // selection is absent, so autoplug of a VP8 / AV1 / H.264 WebM works.
        self.auto_select_video_track();
        let selected_track = Self::selected_track(&self.demux, self.stream, self.track_number);
        if let (Some(number), None) = (self.track_number, selected_track) {
            if !self.demux.tracks().is_empty() {
                g2g_error!(
                    Target::category("mkvdemux"),
                    "track-number={number} names no {} track",
                    mkv_stream_str(self.stream)
                );
                return Err(G2gError::CapsMismatch);
            }
        }
        reject_undecodable_encoding(&self.demux, self.stream, self.track_number)?;
        if let Some(caps) = self.concrete_caps() {
            if self.last_caps.as_ref() != Some(&caps) {
                out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                self.last_caps = Some(caps);
            }
        }
        if let Some(tags) = tags_packet(fresh_tags.global, TagScope::Global) {
            out.push(tags).await?;
        }
        for (track, tags) in fresh_tags.per_track {
            if let Some(tags) =
                tags_packet(tags, TagScope::Stream).filter(|_| Some(track) == selected_track)
            {
                out.push(tags).await?;
            }
        }
        let frames = self.demux.take_frames();
        let expected = selected_track.as_slice();
        let place = |f: &crate::matroska::MkvFrame| opening_place(f, expected);
        let places = frames.iter().map(place).collect();
        let preroll_ns = decoder_preroll_ns(&Self::output_caps(self.stream));
        self.seek.set_preroll_ns(0, preroll_ns);
        for f in self.opening.pass(frames, expected, places, ended) {
            self.seek.note_stream_start(f.pts_ns);
            if Some(f.track) != selected_track {
                continue; // a stream other than the selected one
            }
            self.seek.lower_seek_stream_start(f.pts_ns);
            self.metadata.post_duration(
                &self.demux,
                self.seek.stream_start_ns(),
                self.bus.as_ref(),
            );
            // M362 seek: hold frames from the keyframe at/before the target (the
            // Matroska block keyframe flag) until the target, then a segment and them.
            let priming_ns = track_priming_ns(&self.demux, f.track);
            let presentation_ns = f.pts_ns.saturating_sub(priming_ns);
            let decode_ns = f.decode_ns().saturating_sub(priming_ns);
            let admitted = self
                .seek
                .admit_reordered(0, presentation_ns, decode_ns, f.keyframe, f);
            self.send_admitted(admitted, priming_ns, out).await?;
        }
        Ok(())
    }

    async fn send_admitted(
        &mut self,
        admitted: Admitted<crate::matroska::MkvFrame>,
        priming_ns: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if let Some(seg) = admitted.segment {
            out.push(PipelinePacket::Segment(shifted_by(
                seg,
                i128::from(priming_ns),
            )))
            .await?;
        }
        for f in admitted {
            // Stream start: map the first emitted timestamp to running time 0.
            // Matroska normally starts at 0, so this is usually the identity, but
            // a file cut from a live recording need not, and every demuxer opens
            // its stream the same way. A frame presenting earlier than the
            // stream start, an open-GOP B frame, lowers it.
            let opening = self
                .seek
                .opening_segment(self.opening.segment_start_ns(f.pts_ns));
            if opening.is_some() {
                self.presented = presentation_after(f.pts_ns, priming_ns);
            }
            if let Some(seg) = self.seek.lowered_segment(f.pts_ns).or(opening) {
                out.push(PipelinePacket::Segment(within_presentation(
                    seg,
                    &self.presented,
                )))
                .await?;
            }
            // The track's decoder-init bytes go in band once, ahead of its first
            // frame (FLAC STREAMINFO, Opus `OpusHead`).
            if !self.config_sent {
                self.config_sent = true;
                for header in config_headers(&self.demux, f.codec, f.track) {
                    let frame = Frame::from_system_bytes(
                        header,
                        FrameTiming {
                            pts_ns: f.pts_ns,
                            dts_ns: f.pts_ns,
                            ..FrameTiming::default()
                        },
                        self.emitted,
                    );
                    self.emitted += 1;
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
            }
            let Some(frame) = block_frame(&self.demux, f, self.emitted) else {
                continue;
            };
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

impl AsyncElement for MkvDemux {
    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn configure_liveness(&mut self, live: bool) {
        self.opening.configure_liveness(live);
    }

    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.seek.with(app, upstream);
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Matroska demuxer",
            "Codec/Demuxer",
            "Demuxes Matroska / WebM into one selected elementary stream",
            crate::AARON_BOXER,
        )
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
        upstream_caps.intersect(&Self::input_caps())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        // ByteStream{Matroska} in -> the selected elementary stream out. The
        // demuxer refines geometry / audio params from Tracks via CapsChanged.
        let stream = self.stream;
        CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| match input {
            Caps::ByteStream {
                encoding: ByteStreamEncoding::Matroska,
            } => match stream {
                // a lone rate and channel wildcard cannot fixate
                MkvStream::Pcm(format) => CapsSet::from_alternatives(pcm_alternatives(format)),
                _ => CapsSet::one(Self::output_caps(stream)),
            },
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if !matches!(
            absolute_caps,
            Caps::ByteStream {
                encoding: ByteStreamEncoding::Matroska
            }
        ) {
            return Err(G2gError::CapsMismatch);
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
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
            // M362/M373/M374: service a pending app seek (direct index hit,
            // SeekHead-located Cues prefetch, or re-scan from 0). Until the
            // resulting flush returns, input is dropped so no stale frames emit.
            self.seek.hold_at_segment_end().await;
            self.prefetch.poll(&mut self.seek, &self.demux);
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    if self
                        .prefetch
                        .take_bytes(&mut self.seek, &mut self.demux, slice)
                    {
                        return Ok(());
                    }
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    self.demux.push_data(slice);
                    self.emit_ready(false, out).await?;
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => self.process(PipelinePacket::Eos, out).await?,
                // The upstream byte-seek's flush. The internal Cues-prefetch flush
                // is consumed (not forwarded): downstream sees a flush only on the
                // real seek. Our own seek's flush resets the parser, keeping the
                // Tracks / TimestampScale / Cues a mid-segment (indexed) landing
                // does not re-send (a from-start re-scan fully resets, re-reading
                // the EBML header), then forwards the flush. A flush we did not
                // ask for is an upstream discontinuity: reset outright, since the
                // new bytes may be anything.
                PipelinePacket::Flush => {
                    if self.prefetch.take_flush(&mut self.demux) {
                        return Ok(());
                    }
                    let ours = self.seek.dropping_input();
                    let forward = self.seek.on_flush();
                    self.opening.flush();
                    if ours && self.seek.keeps_state() {
                        self.demux.reset_keeping_tracks();
                    } else {
                        self.reset_parser();
                    }
                    if forward {
                        // a fresh decoder after the flush needs the header again.
                        self.config_sent = false;
                        out.push(PipelinePacket::Flush).await?;
                    }
                }
                PipelinePacket::Eos => {
                    let awaiting_flush =
                        self.seek.dropping_input() || self.prefetch != CuePrefetch::Idle;
                    if self.seek.eos_before_flush(awaiting_flush).await? {
                        return Ok(());
                    }
                    // Emit any final frames; the runner's transform arm forwards EOS.
                    self.demux.finish();
                    self.emit_ready(true, out).await?;
                    let last = self.seek.admit_end(0);
                    let track = Self::selected_track(&self.demux, self.stream, self.track_number);
                    let priming_ns = track.map_or(0, |track| track_priming_ns(&self.demux, track));
                    self.send_admitted(last, priming_ns, out).await?;
                    if self.seek.takes_seeks_after_end() {
                        out.push(PipelinePacket::Eos).await?;
                        self.seek.wait_for_seek_or_shutdown().await;
                        self.prefetch.poll(&mut self.seek, &self.demux);
                    }
                }
                // ByteStream caps carry no geometry; nothing to forward.
                PipelinePacket::CapsChanged(_) => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        MKVDEMUX_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "stream" => {
                let s = value.as_str().ok_or(PropError::Type)?;
                self.stream = mkv_stream_from_str(s).ok_or(PropError::Value)?;
                Ok(())
            }
            "track-number" => {
                let number = value.as_uint().ok_or(PropError::Type)?;
                self.track_number = (number != 0).then_some(number);
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "stream" => Some(PropValue::Str(mkv_stream_str(self.stream))),
            "track-number" => Some(PropValue::Uint(self.track_number.unwrap_or(0))),
            _ => None,
        }
    }
}

/// `MkvDemux`'s settable properties.
static MKVDEMUX_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "stream",
        PropKind::Str,
        "elementary stream to emit: h264 | h265 | h266 | vp8 | vp9 | av1 | av2 | mjpeg | theora | prores-proxy | prores-lt | prores-standard | prores-hq | prores-4444 | prores-4444xq | aac | opus | ac3 | dts | wavpack | eac3 | flac | vorbis | mp2 | mp3 | vobsub | dvbsub | pgs | a raw PCM format (U8 | S16LE | S24LE | S32LE | F32LE) | uncompressed video by layout (raw-i420 | raw-yuy2 | raw-uyvy | raw-v210) | video-riff-<fourcc> | video-mov-<fourcc> | audio-riff-0x<tag> (a codec known only by its tag, with ffmpeg-long-tail)",
    ),
    PropertySpec::new(
        "track-number",
        PropKind::Uint,
        "TrackNumber of the track to emit among those of the `stream` codec (0 = the first of them)",
    ),
];

/// The [`MkvStream`] a demuxer forwards for a parsed track's codec, or `None` for
/// an unmappable one. Shared by the single-output and multi-output selection paths.
fn codec_to_stream(codec: MkvCodec) -> Option<MkvStream> {
    match codec {
        MkvCodec::H264 => Some(MkvStream::H264),
        MkvCodec::H265 => Some(MkvStream::H265),
        MkvCodec::H266 => Some(MkvStream::H266),
        MkvCodec::Vp8 => Some(MkvStream::Vp8),
        MkvCodec::Vp9 => Some(MkvStream::Vp9),
        MkvCodec::Av1 => Some(MkvStream::Av1),
        MkvCodec::Av2 => Some(MkvStream::Av2),
        MkvCodec::Mjpeg => Some(MkvStream::Mjpeg),
        MkvCodec::Mpeg2 => Some(MkvStream::Mpeg2),
        MkvCodec::Mpeg4Part2 => Some(MkvStream::Mpeg4Part2),
        MkvCodec::Theora => Some(MkvStream::Theora),
        MkvCodec::ProRes(variant) => Some(MkvStream::ProRes(variant)),
        MkvCodec::Aac => Some(MkvStream::Aac),
        MkvCodec::Opus => Some(MkvStream::Opus),
        MkvCodec::Ac3 => Some(MkvStream::Ac3),
        MkvCodec::Eac3 => Some(MkvStream::Eac3),
        MkvCodec::Dts => Some(MkvStream::Dts),
        MkvCodec::Wavpack => Some(MkvStream::Wavpack),
        MkvCodec::Flac => Some(MkvStream::Flac),
        MkvCodec::Vorbis => Some(MkvStream::Vorbis),
        MkvCodec::Mp2 => Some(MkvStream::Mp2),
        MkvCodec::Mp3 => Some(MkvStream::Mp3),
        MkvCodec::Subtitle(format) => Some(MkvStream::Subtitle(format)),
        MkvCodec::VobSub => Some(MkvStream::VobSub),
        MkvCodec::DvbSub => Some(MkvStream::DvbSub),
        MkvCodec::Pgs => Some(MkvStream::Pgs),
        MkvCodec::Pcm { format, .. } => Some(MkvStream::Pcm(format)),
        MkvCodec::RawVideo(format) => Some(MkvStream::RawVideo(format)),
        MkvCodec::TaggedVideo(tag) => Some(MkvStream::TaggedVideo(tag)),
        MkvCodec::TaggedAudio(tag) => Some(MkvStream::TaggedAudio(tag)),
        MkvCodec::AcmAudio(format) => Some(MkvStream::AcmAudio(format)),
        MkvCodec::Other => None,
    }
}

/// De-frame a demuxed frame's bytes for forwarding: an H.264 / H.265 block converts from the container's
/// length-prefixed framing to Annex-B (see [`video_block_to_annexb`]); an AAC
/// block is ADTS-framed from the track's AudioSpecificConfig; big-endian PCM is
/// byte-swapped to the graph's little-endian samples; every other codec passes
/// through unchanged. `None` drops an
/// uncompressed video frame too short for its track's geometry and a malformed
/// WavPack block.
fn deframe_block(demux: &MatroskaDemuxer, f: crate::matroska::MkvFrame) -> Option<Vec<u8>> {
    Some(match f.codec {
        MkvCodec::H264 | MkvCodec::H265 | MkvCodec::H266 => {
            let private = demux.codec_private(f.track);
            video_block_to_annexb(f.codec, f.keyframe, private, f.data)
        }
        MkvCodec::Pcm {
            format,
            big_endian: true,
        } => {
            let mut samples = f.data;
            if let Some(width) = format.bytes_per_sample() {
                crate::pcmendian::swap_endian(&mut samples, width);
            }
            samples
        }
        // ER AAC, ELD and USAC have no ADTS form and go raw behind their config
        MkvCodec::Aac => demux
            .codec_private(f.track)
            .and_then(|config| adts_from_asc(config, &f.data))
            .unwrap_or(f.data),
        MkvCodec::Wavpack => {
            let rebuilt = demux
                .codec_private(f.track)
                .and_then(|version| crate::wavpackparse::frame_from_matroska(version, &f.data));
            if rebuilt.is_none() {
                g2g_warn!(
                    Target::category("mkvdemux"),
                    "dropped a WavPack block with no version or a wrong size"
                );
            }
            rebuilt?
        }
        MkvCodec::ProRes(_) => prores_frame_with_header(f.data),
        MkvCodec::RawVideo(format) => {
            let track = demux.tracks().iter().find(|t| t.number == f.track)?;
            let (width, height) = (track.width, track.height);
            let mut data = f.data;
            let Some(pixels) = raw_video_frame_bytes(format, width, height, data.len()) else {
                warn_short_raw_video_frame("mkvdemux", format, width, height, data.len());
                return None;
            };
            data.truncate(pixels);
            data
        }
        _ => f.data,
    })
}

/// Convert a length-prefixed (AVCC / HVCC, the Matroska-native H.26x framing
/// declared by the track's `avcC` / `hvcC` `CodecPrivate`) block to the Annex-B
/// framing the g2g pipeline assumes, prepending the config record's parameter
/// sets on keyframes so a decoder can tune in (ffmpeg's `h264_mp4toannexb`
/// discipline). Blocks pass through unchanged when the track carries no
/// parseable config record or the length walk does not consume the block
/// exactly (already-Annex-B data fails it), so a nonstandard stream is
/// forwarded as-is rather than mis-framed.
fn video_block_to_annexb(
    codec: MkvCodec,
    keyframe: bool,
    private: Option<&[u8]>,
    data: Vec<u8>,
) -> Vec<u8> {
    use crate::annexb::{
        length_prefixed_to_annexb, parse_avcc, parse_hvcc, parse_vvcc, prepend_param_sets,
        starts_with_param_set,
    };
    let Some(private) = private else {
        return data;
    };
    let (vcodec, record) = match codec {
        MkvCodec::H264 => (VideoCodec::H264, parse_avcc(private)),
        MkvCodec::H265 => (VideoCodec::H265, parse_hvcc(private)),
        MkvCodec::H266 => (VideoCodec::H266, parse_vvcc(private)),
        _ => return data,
    };
    let Ok(record) = record else {
        return data;
    };
    let Some(annexb) = length_prefixed_to_annexb(&data, record.nal_length_size) else {
        return data;
    };
    if keyframe && !starts_with_param_set(&annexb, vcodec) {
        return prepend_param_sets(&annexb, &record.parameter_sets, vcodec);
    }
    annexb
}

/// One forwardable elementary stream discovered in a parsed Matroska container:
/// which [`MkvStream`] a demux port would carry, the elementary [`Caps`]
/// a decode branch plugs from (the demux's per-port output caps), and whether it
/// is video (vs audio). The `playbin uri=` auto-fan-out builds one decode branch
/// per entry.
#[derive(Debug, Clone)]
pub struct MkvStreamInfo {
    /// The stream a demux port forwards for this track.
    pub stream: MkvStream,
    /// The elementary-stream caps the decode chain plugs from.
    pub caps: Caps,
    /// `true` for a video stream, `false` for audio (picks the auto sink: an
    /// `autovideosink` vs an `autoaudiosink`).
    pub video: bool,
    pub track_number: u64,
}

fn track_priming_ns(demux: &MatroskaDemuxer, track: u64) -> u64 {
    demux
        .tracks()
        .iter()
        .find(|entry| entry.number == track)
        .map_or(0, MkvTrack::decoder_priming_ns)
}

fn selected_track_entry(
    demux: &MatroskaDemuxer,
    stream: MkvStream,
    track_number: Option<u64>,
) -> Option<&MkvTrack> {
    demux
        .tracks()
        .iter()
        .filter(|t| track_number.is_none_or(|number| t.number == number))
        .find(|t| codec_to_stream(t.codec) == Some(stream))
}

/// Refuse a selected track whose `ContentEncoding` the demuxer cannot undo (an
/// encryption without its content key, bzip2 / lzo without
/// `matroska-compression`, an unknown algorithm): its blocks are the stored
/// encoded bytes, and forwarding them would hand them downstream as the clear
/// bitstream. Tracks whose encodings are decoded at demux pass.
fn reject_undecodable_encoding(
    demux: &MatroskaDemuxer,
    stream: MkvStream,
    track_number: Option<u64>,
) -> Result<(), G2gError> {
    if !selected_track_entry(demux, stream, track_number).is_some_and(|t| t.unsupported_encoding) {
        return Ok(());
    }
    g2g_error!(
        Target::category("mkvdemux"),
        "{} track declares a ContentEncoding this demuxer cannot undo (encryption without its content key, or bzip2 / lzo without matroska-compression)",
        mkv_stream_str(stream)
    );
    Err(G2gError::CapsMismatch)
}

// the audio and video streams whose track declares a ContentEncoding the demuxer cannot undo
pub fn encoded_streams(demux: &MatroskaDemuxer) -> Vec<MkvStream> {
    demux
        .tracks()
        .iter()
        .filter(|track| track.unsupported_encoding)
        .filter_map(|track| codec_to_stream(track.codec))
        .filter(|stream| !is_subtitle(*stream))
        .collect()
}

/// The forwardable elementary streams a parsed Matroska container carries, in
/// track order: one [`MkvStreamInfo`] per track whose codec maps to an
/// [`MkvStream`] (an unmappable track, or one whose `ContentEncoding` the demuxer
/// cannot undo, is dropped). `demux` must have parsed its
/// `Tracks` element (feed a file prefix first); returns empty for a
/// non-Matroska or not-yet-parsed input, which the `playbin` hook reads as
/// "decline, fall through to single-stream playbin".
pub fn forwardable_streams(demux: &MatroskaDemuxer) -> Vec<MkvStreamInfo> {
    demux
        .tracks()
        .iter()
        .filter(|t| !t.unsupported_encoding)
        .filter_map(|t| {
            let stream = codec_to_stream(t.codec)?;
            // Subtitle tracks reach the graph through the overlay branch
            // (`subtitle_streams`), not as an A/V sink of their own.
            if is_subtitle(stream) {
                return None;
            }
            // Fill the concrete channel count from the track header for an audio
            // stream: `output_caps` is the generic per-stream placeholder (channels
            // 0), but an Opus decoder must be created with the real channel count
            // (libopus is per-channel-count, unlike AAC where libavcodec discovers
            // it from the bitstream), so the playbin audio branch needs it up front.
            // The sample rate stays the "unknown until parsed" placeholder (0):
            // compressed-audio caps intersect the rate strictly (only PCM has the
            // wildcard), so a concrete rate would not match a `rate: 0` decoder pad.
            // PCM takes the track's rate, since its wildcard rate cannot fixate.
            let caps = match MkvDemux::output_caps(stream) {
                Caps::Audio {
                    format,
                    sample_rate,
                    ..
                } => Caps::Audio {
                    format,
                    channels: t.channels.max(1),
                    sample_rate: if g2g_core::pcm_formats().contains(&format) {
                        t.sample_rate
                    } else {
                        sample_rate
                    },
                    channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
                },
                // the track's pixel size lets auto-plug weigh decoders by cost
                video @ Caps::CompressedVideo { .. } => {
                    with_picture_size(&video, t.width, t.height).unwrap_or(video)
                }
                other => other,
            };
            Some(MkvStreamInfo {
                stream,
                video: StreamType::of(&caps) == StreamType::Video,
                caps,
                track_number: t.number,
            })
        })
        .collect()
}

/// Whether a stream is a subtitle track, timed text (`Caps::Text`) or bitmap cues
/// (`Caps::SubPicture`). Both reach the picture through the overlay branch rather
/// than through a sink of their own, so both are kept out of the A/V fan-out.
fn is_subtitle(stream: MkvStream) -> bool {
    matches!(
        stream,
        MkvStream::Subtitle(_) | MkvStream::VobSub | MkvStream::DvbSub | MkvStream::Pgs
    )
}

/// The subtitle tracks a parsed Matroska container carries, in track order:
/// one [`MkvStreamInfo`] per timed-text or bitmap-subtitle track whose
/// `ContentEncoding` the demuxer undoes. The
/// read-side complement of [`forwardable_streams`] (which is A/V-only): the
/// subtitle-overlay `playbin` builder pairs these with the A/V streams to plug an
/// overlay onto the video branch (the MKV sibling of
/// `mp4demuxn::subtitle_streams`). `video` is always `false` for a subtitle track.
pub fn subtitle_streams(demux: &MatroskaDemuxer) -> Vec<MkvStreamInfo> {
    demux
        .tracks()
        .iter()
        .filter(|t| !t.unsupported_encoding)
        .filter_map(|t| {
            let stream = codec_to_stream(t.codec)?;
            if !is_subtitle(stream) {
                return None;
            }
            Some(MkvStreamInfo {
                stream,
                caps: MkvDemux::output_caps(stream),
                video: false,
                track_number: t.number,
            })
        })
        .collect()
}

/// Resolve a published stream id (`matroska-track-N`) to the [`MkvStream`] the
/// demuxer forwards for it, given the parsed tracks (`None` if the id is unknown or
/// its codec is unforwardable). Needs `Tracks` parsed (the ids come from it).
fn resolve_stream_id(demux: &MatroskaDemuxer, id: &str) -> Option<(MkvStream, u64)> {
    let num: u64 = id.strip_prefix(STREAM_ID_PREFIX)?.parse().ok()?;
    let track = demux.tracks().iter().find(|t| t.number == num)?;
    Some((codec_to_stream(track.codec)?, num))
}

/// The decoder-init packets to forward in band ahead of a track's first frame,
/// none for a codec that carries its config in the stream. FLAC needs the
/// native `fLaC` STREAMINFO as extradata; an Opus track's `CodecPrivate` is its
/// RFC 7845 `OpusHead`, and forwarding it is how the pre-skip reaches `OpusDec`
/// and a remuxer (the convention `OggDemux` / `Mp4DemuxN` already use).
/// The `OpusHead` is validated rather than trusted: a `CodecPrivate` that is not
/// one is dropped, since a decoder would read garbage from it. A Vorbis or
/// Theora `CodecPrivate` laces the identification, comment and setup headers,
/// which go as three packets, the way `OggDemux` forwards them. An AAC config
/// ADTS cannot carry (ER AAC, ELD, USAC) leads the track's raw blocks.
fn config_headers(demux: &MatroskaDemuxer, codec: MkvCodec, track: u64) -> Vec<Vec<u8>> {
    #[cfg(feature = "ffmpeg-long-tail")]
    if let Some(header) = demux.tta_config_header(track) {
        return alloc::vec![header];
    }
    let Some(private) = demux.codec_private(track) else {
        return Vec::new();
    };
    let whole = |valid: bool| {
        if valid {
            alloc::vec![private.to_vec()]
        } else {
            Vec::new()
        }
    };
    match codec {
        MkvCodec::Flac => whole(true),
        MkvCodec::Opus => whole(crate::opusparse::parse_opus_head(private).is_some()),
        // the `.idx` text carrying the palette and display size
        MkvCodec::VobSub => whole(crate::vobsub::parse_idx(private).is_some()),
        // the composition / ancillary page ids the display sets compose under
        MkvCodec::DvbSub => whole(crate::dvbsub::parse_page_ids(private).is_some()),
        MkvCodec::Vorbis => xiph_headers(private, [0x01, 0x03, 0x05], b"vorbis"),
        MkvCodec::Theora => xiph_headers(private, [0x80, 0x81, 0x82], b"theora"),
        MkvCodec::Aac => whole(is_raw_aac_config(private)),
        MkvCodec::TaggedVideo(_) | MkvCodec::TaggedAudio(_) => whole(true),
        // the start-code headers lead the frames in band, where the parser and decoder read them
        MkvCodec::Mpeg2 | MkvCodec::Mpeg4Part2 => whole(true),
        _ => Vec::new(),
    }
}

fn block_frame(
    demux: &MatroskaDemuxer,
    block: crate::matroska::MkvFrame,
    sequence: u64,
) -> Option<Frame> {
    let timing = block_timing(&block);
    if let MkvCodec::Subtitle(format) = block.codec {
        let payload = alloc::string::String::from_utf8_lossy(&block.data);
        let (text, settings) = crate::subparse::deframe_subtitle_block(&payload, format);
        let cue = crate::subparse::Cue {
            start_ns: timing.pts_ns,
            end_ns: timing.pts_ns.saturating_add(timing.duration_ns),
            text,
            settings,
        };
        let frame = crate::subparse::frame_of_cue(cue, timing, sequence);
        #[cfg(all(feature = "text-shaping", feature = "metadata"))]
        let frame = {
            let mut frame = frame;
            let script = demux.ass_script(block.track);
            if let Some(event) = script.and_then(|script| script.block_event(&payload)) {
                frame.meta.attach(crate::ass::AssEventMeta {
                    event: alloc::sync::Arc::new(event),
                });
            }
            frame
        };
        return Some(frame);
    }
    #[cfg(feature = "metadata")]
    let alpha = block.alpha;
    let block = crate::matroska::MkvFrame {
        alpha: None,
        ..block
    };
    let frame = Frame::from_system_bytes(deframe_block(demux, block)?, timing, sequence);
    #[cfg(feature = "metadata")]
    let frame = crate::codecalpha::with_alpha(frame, alpha);
    Some(frame)
}

impl SeekUnit for crate::matroska::MkvFrame {
    fn duration_ns(&self) -> u64 {
        self.duration_ns
    }
}

fn opening_place(frame: &crate::matroska::MkvFrame, tracks: &[u64]) -> UnitPlace {
    UnitPlace {
        track: Some(frame.track).filter(|track| tracks.contains(track)),
        pts_ns: frame.pts_ns,
        dts_ns: frame.decode_ns(),
    }
}

fn block_timing(frame: &crate::matroska::MkvFrame) -> FrameTiming {
    FrameTiming {
        pts_ns: frame.pts_ns,
        dts_ns: frame.decode_ns(),
        // block timing is millisecond-grained, and VorbisDec trims each packet to the duration it gets
        duration_ns: match frame.codec {
            MkvCodec::Vorbis => 0,
            _ => frame.duration_ns,
        },
        end_discard_ns: frame.end_discard_ns,
        keyframe: frame.keyframe,
        ..FrameTiming::default()
    }
}

// identification, comment and setup, in that order, or none
fn xiph_headers(private: &[u8], header_types: [u8; 3], magic: &[u8]) -> Vec<Vec<u8>> {
    let Some(packets) = crate::matroska::split_xiph_codec_private(private) else {
        return Vec::new();
    };
    let well_formed = packets.len() == header_types.len()
        && packets
            .iter()
            .zip(header_types)
            .all(|(packet, kind)| packet.first() == Some(&kind) && packet[1..].starts_with(magic));
    if !well_formed {
        return Vec::new();
    }
    packets.into_iter().map(<[u8]>::to_vec).collect()
}

/// Prefix of the published stream ids (`matroska-track-N`, N the track number).
const STREAM_ID_PREFIX: &str = "matroska-track-";

/// The published stream id of a track number.
fn stream_id(number: u64) -> alloc::string::String {
    alloc::format!("{STREAM_ID_PREFIX}{number}")
}

/// Posts a container's out-of-band metadata on the bus once each: the
/// whole-stream tags as [`BusMessage::Tag`], the per-track ones as
/// [`BusMessage::StreamTag`] on that track's stream id, and the `Chapters`
/// table of contents as [`BusMessage::Chapters`]. A track's metadata
/// reaches the file two ways, its `TrackEntry` (`Name` / `Language`) and a
/// `Targets`-scoped `Tag`; both merge into one message per stream, so the
/// application sees one view however the file stored it. Shared by the single-
/// and multi-output demuxers, which both parse with one [`MatroskaDemuxer`]; the
/// counts survive a mid-segment seek (same file, so nothing re-posts).
#[derive(Debug, Default)]
struct MetadataPoster {
    /// Tags already posted, so a `Tags` element trailing the `Info` `Title` posts
    /// only its own entries.
    posted: usize,
    /// `TrackEntry` tag groups already posted (one per track that declares any).
    entry_posted: usize,
    /// Track-scoped tag groups already posted (one per scoped `Tag` element).
    track_posted: usize,
    /// Chapters already posted, so a second call re-posts nothing.
    chapters_posted: usize,
    posted_duration_ns: Option<u64>,
}

// a seek counts from the stream's first frame, the segment's end from timestamp 0
fn stream_time_duration(demux: &MatroskaDemuxer, stream_start_ns: Option<u64>) -> Option<u64> {
    Some(demux.presented_end_ns()?.saturating_sub(stream_start_ns?))
}

// the tags parsed since the last call, for the elements downstream
#[derive(Debug, Default)]
struct FreshTags {
    global: TagList,
    // by track number
    per_track: Vec<(u64, TagList)>,
}

impl MetadataPoster {
    /// Post whatever the demuxer has parsed since the last call, and return it;
    /// a no-op when nothing is new.
    fn post(&mut self, demux: &MatroskaDemuxer, bus: Option<&BusHandle>) -> FreshTags {
        let mut fresh_tags = FreshTags::default();
        let total = demux.tags().len();
        if total > self.posted {
            let fresh: TagList = demux.tags().tags()[self.posted..].iter().cloned().collect();
            self.posted = total;
            if let Some(bus) = bus {
                bus.try_post(BusMessage::Tag {
                    tags: fresh.clone(),
                    program: None,
                });
            }
            fresh_tags.global = fresh;
        }
        // A track-scoped group needs `Tracks` to map its UID to a stream id; hold
        // it until they parse rather than dropping it (element order is the
        // file's choice).
        if demux.tracks().is_empty() {
            return fresh_tags;
        }
        let fresh = &mut fresh_tags.per_track;
        // TrackEntry metadata first: it is declared with the track itself, so it
        // leads the stream's tag list.
        let entries = demux.track_entry_tags();
        if entries.len() > self.entry_posted {
            for (number, tags) in &entries[self.entry_posted..] {
                merge_stream_tags(fresh, *number, tags);
            }
            self.entry_posted = entries.len();
        }
        let scoped = demux.track_tags();
        if scoped.len() > self.track_posted {
            for (uid, tags) in &scoped[self.track_posted..] {
                if let Some(track) = demux.tracks().iter().find(|t| t.uid == *uid && t.uid != 0) {
                    merge_stream_tags(fresh, track.number, tags);
                }
            }
            self.track_posted = scoped.len();
        }
        if let Some(bus) = bus {
            for (number, tags) in fresh {
                bus.try_post(BusMessage::StreamTag {
                    stream_id: stream_id(*number),
                    tags: tags.clone(),
                });
            }
        }
        fresh_tags
    }

    /// Post the Segment `Info` `Duration`, measured from the stream's first
    /// frame, as a [`BusMessage::DurationChanged`], so an application knows the
    /// file's length without waiting for it to play out. A Matroska stream is
    /// demuxed, not sourced, so the runner's `query_duration` path never sees it.
    fn post_duration(
        &mut self,
        demux: &MatroskaDemuxer,
        stream_start_ns: Option<u64>,
        bus: Option<&BusHandle>,
    ) {
        let Some(duration_ns) = stream_time_duration(demux, stream_start_ns) else {
            return;
        };
        if self.posted_duration_ns == Some(duration_ns) {
            return;
        }
        self.posted_duration_ns = Some(duration_ns);
        if let Some(bus) = bus {
            bus.try_post(BusMessage::DurationChanged { duration_ns });
        }
    }

    /// Post the `Chapters` table of contents once it has parsed. Separate from
    /// the tag walk because it needs neither `Tracks` nor a stream id: the
    /// chapters describe the timeline, not a track.
    fn post_chapters(&mut self, demux: &MatroskaDemuxer, bus: Option<&BusHandle>) {
        let total = demux.chapters().len();
        if total <= self.chapters_posted {
            return;
        }
        let fresh = demux.chapters()[self.chapters_posted..].to_vec();
        self.chapters_posted = total;
        if let Some(bus) = bus {
            bus.try_post(BusMessage::Chapters(fresh));
        }
    }
}

/// Append `tags` to `out`'s entry for `track`, or add one, so a stream's tags from
/// both sources post as a single message.
fn merge_stream_tags(out: &mut Vec<(u64, TagList)>, track: u64, tags: &TagList) {
    let slot = match out.iter_mut().find(|(existing, _)| *existing == track) {
        Some((_, list)) => list,
        None => {
            out.push((track, TagList::new()));
            &mut out.last_mut().expect("just pushed").1
        }
    };
    for tag in tags.tags() {
        slot.push(tag.clone());
    }
}

// the `stream=` names the mp4 demuxers select the same profiles by
pub(crate) fn prores_stream_str(variant: ProResVariant) -> &'static str {
    match variant {
        ProResVariant::Proxy => "prores-proxy",
        ProResVariant::Lt => "prores-lt",
        ProResVariant::Standard => "prores-standard",
        ProResVariant::Hq => "prores-hq",
        ProResVariant::FourFourFourFour => "prores-4444",
        ProResVariant::FourFourFourFourXq => "prores-4444xq",
    }
}

pub(crate) fn prores_stream_from_str(name: &str) -> Option<ProResVariant> {
    ProResVariant::ALL
        .into_iter()
        .find(|variant| prores_stream_str(*variant) == name)
}

fn mkv_stream_from_str(s: &str) -> Option<MkvStream> {
    match s {
        "h264" => Some(MkvStream::H264),
        "h265" => Some(MkvStream::H265),
        "h266" => Some(MkvStream::H266),
        "vp8" => Some(MkvStream::Vp8),
        "vp9" => Some(MkvStream::Vp9),
        "av1" => Some(MkvStream::Av1),
        "av2" => Some(MkvStream::Av2),
        "mjpeg" => Some(MkvStream::Mjpeg),
        "mpeg2" => Some(MkvStream::Mpeg2),
        "mpeg4part2" => Some(MkvStream::Mpeg4Part2),
        "theora" => Some(MkvStream::Theora),
        "aac" => Some(MkvStream::Aac),
        "opus" => Some(MkvStream::Opus),
        "ac3" => Some(MkvStream::Ac3),
        "eac3" => Some(MkvStream::Eac3),
        "dts" => Some(MkvStream::Dts),
        "wavpack" => Some(MkvStream::Wavpack),
        "flac" => Some(MkvStream::Flac),
        "vorbis" => Some(MkvStream::Vorbis),
        "mp2" => Some(MkvStream::Mp2),
        "mp3" => Some(MkvStream::Mp3),
        "vobsub" | "dvdsub" => Some(MkvStream::VobSub),
        "dvbsub" => Some(MkvStream::DvbSub),
        "pgs" | "hdmvpgs" => Some(MkvStream::Pgs),
        _ => g2g_core::pcm_from_gst_format(s)
            .map(MkvStream::Pcm)
            .or_else(|| {
                ACM_STREAM_NAMES
                    .iter()
                    .find_map(|(name, format)| (*name == s).then_some(MkvStream::AcmAudio(*format)))
            })
            .or_else(|| raw_video_stream_from_str(s).map(MkvStream::RawVideo))
            .or_else(|| prores_stream_from_str(s).map(MkvStream::ProRes))
            .or_else(|| match crate::codectag::tagged_stream_from_name(s)? {
                TaggedStream::Video(tag) => Some(MkvStream::TaggedVideo(tag)),
                TaggedStream::Audio(tag) => Some(MkvStream::TaggedAudio(tag)),
            }),
    }
}

/// The `stream` property value naming an [`MkvStream`] (the hook and launch use it).
pub fn mkv_stream_str(stream: MkvStream) -> alloc::string::String {
    let name = match stream {
        MkvStream::H264 => "h264",
        MkvStream::H265 => "h265",
        MkvStream::H266 => "h266",
        MkvStream::Vp8 => "vp8",
        MkvStream::Vp9 => "vp9",
        MkvStream::Av1 => "av1",
        MkvStream::Av2 => "av2",
        MkvStream::Mjpeg => "mjpeg",
        MkvStream::Mpeg2 => "mpeg2",
        MkvStream::Mpeg4Part2 => "mpeg4part2",
        MkvStream::Theora => "theora",
        MkvStream::ProRes(variant) => prores_stream_str(variant),
        MkvStream::Aac => "aac",
        MkvStream::Opus => "opus",
        MkvStream::Ac3 => "ac3",
        MkvStream::Eac3 => "eac3",
        MkvStream::Dts => "dts",
        MkvStream::Wavpack => "wavpack",
        MkvStream::Flac => "flac",
        MkvStream::Vorbis => "vorbis",
        MkvStream::Mp2 => "mp2",
        MkvStream::Mp3 => "mp3",
        MkvStream::Subtitle(_) => "text",
        MkvStream::VobSub => "vobsub",
        MkvStream::DvbSub => "dvbsub",
        MkvStream::Pgs => "pgs",
        MkvStream::Pcm(format) => {
            g2g_core::pcm_gst_format(format).expect("a PCM stream names a PCM format")
        }
        MkvStream::RawVideo(format) => raw_video_stream_str(format)
            .expect("an uncompressed stream names a layout from the fourcc table"),
        MkvStream::TaggedVideo(tag) => return tagged_stream_name(TaggedStream::Video(tag)),
        MkvStream::TaggedAudio(tag) => return tagged_stream_name(TaggedStream::Audio(tag)),
        MkvStream::AcmAudio(format) => ACM_STREAM_NAMES
            .iter()
            .find_map(|(name, known)| (*known == format).then_some(*name))
            .expect("an A_MS/ACM stream names a format from the ACM table"),
    };
    alloc::string::String::from(name)
}

// the formats Matroska carries only as `A_MS/ACM`, by `stream` name
const ACM_STREAM_NAMES: [(&str, AudioFormat); 3] = [
    ("alaw", AudioFormat::Alaw),
    ("mulaw", AudioFormat::Mulaw),
    ("ima-adpcm", AudioFormat::ImaAdpcm),
];

// the streams a name selects without a sample format, layout or tag
const CODEC_STREAMS: [MkvStream; 25] = [
    MkvStream::H264,
    MkvStream::H265,
    MkvStream::H266,
    MkvStream::Vp8,
    MkvStream::Vp9,
    MkvStream::Av1,
    MkvStream::Av2,
    MkvStream::Mjpeg,
    MkvStream::Mpeg2,
    MkvStream::Mpeg4Part2,
    MkvStream::Theora,
    MkvStream::Aac,
    MkvStream::Opus,
    MkvStream::Ac3,
    MkvStream::Eac3,
    MkvStream::Dts,
    MkvStream::Wavpack,
    MkvStream::Flac,
    MkvStream::Vorbis,
    MkvStream::Mp2,
    MkvStream::Mp3,
    MkvStream::Subtitle(TextFormat::Utf8),
    MkvStream::VobSub,
    MkvStream::DvbSub,
    MkvStream::Pgs,
];

fn codec_and_pcm_streams() -> impl Iterator<Item = MkvStream> {
    CODEC_STREAMS
        .into_iter()
        .chain(g2g_core::pcm_formats().map(MkvStream::Pcm))
        .chain(ACM_STREAM_NAMES.map(|(_, format)| MkvStream::AcmAudio(format)))
}

#[cfg(feature = "std")]
pub(crate) fn stream_for_consumer(accepted: &CapsSet) -> Option<alloc::string::String> {
    crate::demuxstream::stream_for_consumer(
        &CapsSet::one(MkvDemux::output_caps(MkvStream::default())),
        codec_and_pcm_streams().map(|stream| (stream, MkvDemux::output_caps(stream))),
        accepted,
    )
    .map(mkv_stream_str)
}

impl PadTemplates for MkvDemux {
    fn pad_templates() -> Vec<PadTemplate> {
        // One sink (the Matroska byte stream); the source pad can carry any of
        // the selectable elementary streams (an instance pins one via with_stream).
        let mut source: Vec<Caps> = codec_and_pcm_streams().map(Self::output_caps).collect();
        source.extend(raw_video_formats().map(raw_video_placeholder_caps));
        source.extend(
            ProResVariant::ALL.map(|variant| Self::output_caps(MkvStream::ProRes(variant))),
        );
        Vec::from([
            PadTemplate::sink(CapsSet::one(Self::input_caps())),
            PadTemplate::source(CapsSet::from_alternatives(source)),
        ])
    }
}

/// Multi-output Matroska / WebM demuxer: one Matroska byte stream in, N
/// elementary streams out, one per output port (the decodebin core). The
/// multi-output counterpart of [`MkvDemux`] (which forwards a single selected
/// stream); the read-side analog of `MkvMuxN`.
///
/// A [`MultiOutputElement`] driven by
/// `run_source_fanout`: each port carries
/// one selected [`MkvStream`] (the "dark slots", design/runtime.md), so one demuxer feeds
/// several decode branches in one pipeline rather than instantiating a
/// single-output demuxer per stream. The demuxer parses the container once and
/// routes each track's access units to its port by codec, and by track number for
/// ports built with `from_stream_infos`; a parsed track with no matching port is
/// dropped. Port `i` emits its concrete [`Caps`]
/// ([`PipelinePacket::CapsChanged`]) before its first frame, so the branch retypes
/// from the (byte-stream) input caps to the elementary stream, exactly as the
/// single-output demuxer announces its output. A port whose stream the container
/// does not carry simply stays dark.
///
/// The app picks the per-port streams from the announced
/// [`StreamCollection`](BusMessage::StreamCollection); wiring a `demux`
/// node into the `gst-launch` text DSL and a `playbin` element are the follow-ups.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::mkvdemux::{MkvDemuxN, MkvStream};
///
/// let demux = MkvDemuxN::new(vec![MkvStream::H264, MkvStream::Opus]);
/// ```
#[derive(Debug)]
pub struct MkvDemuxN {
    demux: MatroskaDemuxer,
    /// Port `i` emits this elementary stream (one selected stream per output pad).
    ports: Vec<MkvStream>,
    // the TrackNumber port `i` carries, `None` for the first track of its stream's codec
    port_tracks: Vec<Option<u64>>,
    // the probed caps of the PCM track port `i` carries, whose wildcard rate would not fixate
    port_caps: Vec<Option<Caps>>,
    /// Whether port `i` has emitted its opening `CapsChanged` yet.
    announced: Vec<bool>,
    held_tags: HeldTags,
    /// Whether port `i` has forwarded its track's `CodecPrivate` in band yet
    /// (see [`config_headers`]). Re-armed on a flush, like the caps.
    config_sent: Vec<bool>,
    bus: Option<BusHandle>,
    /// Bus posting of the container's tags and chapters, once each.
    metadata: MetadataPoster,
    /// Set once the `StreamCollection` has been announced, so it posts once.
    collection_posted: bool,
    /// App-driven stream selection: the app names the stream id each port
    /// should carry (port `i` <- selection id `i`); the demuxer re-maps its ports.
    /// Inert unless `with_stream_select` wired it.
    stream_select: Option<StreamSelectController>,
    emitted: u64,
    /// Stream-start timestamp (ns) from the first routed frame, lowered by any
    /// later frame presenting earlier; every port's `Segment` maps it to
    /// running time 0, so the ports share one running-time origin.
    segment: SharedSegment,
    opening: OpeningUnits<crate::matroska::MkvFrame>,
    seek: DemuxSeek<crate::matroska::MkvFrame>,
    prefetch: CuePrefetch,
    silent_text: SilentTextPorts,
}

impl MkvDemuxN {
    /// A demuxer with one output port per entry of `ports` (the selected streams),
    /// in port order. Panics if `ports` is empty (a fan-out needs a port).
    pub fn new(ports: Vec<MkvStream>) -> Self {
        assert!(
            !ports.is_empty(),
            "MkvDemuxN needs at least one output port"
        );
        let announced = alloc::vec![false; ports.len()];
        let held_tags = HeldTags::new(ports.len());
        let config_sent = alloc::vec![false; ports.len()];
        let port_tracks = alloc::vec![None; ports.len()];
        let port_caps = alloc::vec![None; ports.len()];
        let segment = SharedSegment::new(ports.len());
        let silent_text = SilentTextPorts::new(ports.len());
        let seek = DemuxSeek::for_ports(ports.len());
        Self {
            silent_text,
            demux: MatroskaDemuxer::new(),
            ports,
            port_tracks,
            port_caps,
            announced,
            held_tags,
            config_sent,
            segment,
            bus: None,
            metadata: MetadataPoster::default(),
            collection_posted: false,
            stream_select: None,
            emitted: 0,
            opening: OpeningUnits::default(),
            seek,
            prefetch: CuePrefetch::Idle,
        }
    }

    // one port per probed track, so two tracks of one codec each reach their own port
    pub fn from_stream_infos(infos: &[MkvStreamInfo]) -> Self {
        let mut demux = Self::new(infos.iter().map(|info| info.stream).collect());
        demux.port_tracks = infos.iter().map(|info| Some(info.track_number)).collect();
        demux.port_caps = infos
            .iter()
            .map(|info| matches!(info.stream, MkvStream::Pcm(_)).then(|| info.caps.clone()))
            .collect();
        demux
    }

    // the AES key for each ContentEncKeyID of a WebM Encryption track
    #[cfg(feature = "matroska-decrypt")]
    pub fn with_content_keys(mut self, keys: &[([u8; 16], [u8; 16])]) -> Self {
        self.demux = core::mem::take(&mut self.demux).with_content_keys(keys);
        self
    }

    /// Attach the pipeline bus so the container's `StreamCollection` and
    /// `Tags` post once parsed, the way [`MkvDemux::with_bus`] does.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    /// Make the per-port stream assignment app-selectable: the controller
    /// carries stream ids (from the announced collection); port `i` re-maps to the
    /// stream named by selection id `i`. The demuxer re-emits that port's
    /// `CapsChanged` for the new stream and confirms the active ids on the bus
    /// ([`BusMessage::StreamsSelected`]). Switching a port to a different *codec*
    /// needs its downstream decode branch re-plugged (a follow-up); a same-codec
    /// switch (e.g. between two AAC language tracks) takes effect directly.
    pub fn with_stream_select(mut self, select: StreamSelectController) -> Self {
        self.stream_select = Some(select);
        self
    }

    /// Apply any pending app selection: re-map port `i` to the stream named
    /// by the `i`-th selected id, re-arming that port's `CapsChanged` when its
    /// stream changes, and confirm the active ids on the bus. A selection made
    /// before `Tracks` parses stays pending.
    fn apply_stream_selection(&mut self) {
        let tracks_known = !self.demux.tracks().is_empty();
        let Some(ids) = take_selection(self.stream_select.as_ref(), tracks_known) else {
            return;
        };
        let active = map_ports(&ids, self.ports.len(), |port, id| {
            let Some((stream, track_number)) = resolve_stream_id(&self.demux, id) else {
                return false;
            };
            if self.ports[port] != stream || self.port_tracks[port] != Some(track_number) {
                self.ports[port] = stream;
                self.port_tracks[port] = Some(track_number);
                self.announced[port] = false; // re-emit caps for the new stream
                self.config_sent[port] = false; // and the new track's config
            }
            true
        });
        confirm_selection(self.bus.as_ref(), active);
    }

    /// Number of output ports (the selected-stream count).
    pub fn port_count(&self) -> usize {
        self.ports.len()
    }

    /// Count of frames forwarded across all ports.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    // `None` drops the frame: no port carries its track
    fn port_for_track(&self, codec: MkvCodec, track: u64) -> Option<usize> {
        (0..self.ports.len()).position(|port| {
            codec_to_stream(codec) == Some(self.ports[port])
                && MkvDemux::selected_track(&self.demux, self.ports[port], self.port_tracks[port])
                    == Some(track)
        })
    }

    fn past_opening(&mut self, ended: bool) -> Vec<crate::matroska::MkvFrame> {
        let frames = self.demux.take_frames();
        if self.opening.is_open() {
            return frames;
        }
        let expected: Vec<u64> = (0..self.ports.len())
            .filter(|&port| !is_subtitle(self.ports[port]))
            .filter_map(|port| {
                MkvDemux::selected_track(&self.demux, self.ports[port], self.port_tracks[port])
            })
            .collect();
        let place = |f: &crate::matroska::MkvFrame| opening_place(f, &expected);
        let places = frames.iter().map(place).collect();
        self.opening.pass(frames, &expected, places, ended)
    }

    async fn route_frames(
        &mut self,
        ended: bool,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        // gst's matroskademux counts on a cue being stored less than this behind the other tracks
        const TEXT_LAG_NS: u64 = 500_000_000;
        for (port, &stream) in self.ports.iter().enumerate() {
            let preroll_ns = decoder_preroll_ns(&MkvDemux::output_caps(stream));
            self.seek.set_preroll_ns(port, preroll_ns);
        }
        for f in self.past_opening(ended) {
            self.seek.note_track_unit(f.track, f.pts_ns);
            let pts_ns = f.pts_ns;
            let is_text = codec_to_stream(f.codec).is_some_and(is_subtitle);
            // no port may carry its track
            if let Some(port) = self.port_for_track(f.codec, f.track) {
                let priming_ns = track_priming_ns(&self.demux, f.track);
                let presentation_ns = f.pts_ns.saturating_sub(priming_ns);
                let decode_ns = f.decode_ns().saturating_sub(priming_ns);
                let admitted =
                    self.seek
                        .admit_reordered(port, presentation_ns, decode_ns, f.keyframe, f);
                self.send_admitted(port, admitted, out).await?;
            }
            if !is_text {
                self.send_text_gaps(pts_ns.saturating_sub(TEXT_LAG_NS), out)
                    .await?;
            }
        }
        Ok(())
    }

    async fn send_text_gaps(
        &mut self,
        until_ns: u64,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        for port in 0..self.ports.len() {
            if !is_subtitle(self.ports[port]) {
                continue;
            }
            let silent = self
                .silent_text
                .silent_until(port, until_ns, &mut self.seek);
            let Some((kept, gap)) = silent else {
                continue;
            };
            for f in kept {
                self.emit_frame(port, f, out).await?;
            }
            let start_ns = self.seek.stream_start_ns().unwrap_or(until_ns);
            self.segment
                .send_before_unit(port, start_ns, None, 0, out)
                .await?;
            out.push_to(port, gap).await?;
        }
        Ok(())
    }

    async fn send_admitted(
        &mut self,
        port: usize,
        admitted: Admitted<crate::matroska::MkvFrame>,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        if let Some(seek_segment) = admitted.segment {
            self.segment.restart_at(seek_segment);
        }
        for f in admitted {
            self.emit_frame(port, f, out).await?;
        }
        Ok(())
    }

    async fn emit_frame(
        &mut self,
        port: usize,
        f: crate::matroska::MkvFrame,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        self.silent_text.note_unit(port, f.pts_ns);
        let priming_ns = track_priming_ns(&self.demux, f.track);
        self.segment
            .send_before_unit(
                port,
                self.opening.segment_start_ns(f.pts_ns),
                Some(f.pts_ns),
                priming_ns,
                out,
            )
            .await?;
        if !self.announced[port] {
            let caps =
                MkvDemux::concrete_caps_of(&self.demux, self.ports[port], self.port_tracks[port])
                    .unwrap_or_else(|| MkvDemux::output_caps(self.ports[port]));
            out.push_to(port, PipelinePacket::CapsChanged(caps)).await?;
            self.announced[port] = true;
        }
        self.held_tags.send(port, out).await?;
        // The track's decoder-init bytes lead its audio on this
        // port, once (FLAC STREAMINFO, Opus `OpusHead`).
        if !self.config_sent[port] {
            self.config_sent[port] = true;
            for header in config_headers(&self.demux, f.codec, f.track) {
                let lead = Frame::from_system_bytes(
                    header,
                    FrameTiming {
                        pts_ns: f.pts_ns,
                        dts_ns: f.pts_ns,
                        ..FrameTiming::default()
                    },
                    self.emitted,
                );
                self.emitted += 1;
                out.push_to(port, PipelinePacket::DataFrame(lead)).await?;
            }
        }
        let Some(out_frame) = block_frame(&self.demux, f, self.emitted) else {
            return Ok(());
        };
        self.emitted += 1;
        out.push_to(port, PipelinePacket::DataFrame(out_frame))
            .await?;
        Ok(())
    }

    /// Announce every container track as a [`BusMessage::StreamCollection`],
    /// once, when `Tracks` has parsed. Mirrors [`MkvDemux::post_stream_collection`]
    /// (lists all tracks, not just the ported ones, so the app can re-select).
    fn post_stream_collection(&mut self) {
        post_collection(
            &mut self.collection_posted,
            self.bus.as_ref(),
            "matroska-0",
            self.demux
                .tracks()
                .iter()
                .filter_map(MkvDemux::track_to_stream),
        );
    }

    /// Post the container's tags the way [`MkvDemux::post_tags`] does: the
    /// whole-stream ones as [`BusMessage::Tag`], the `Targets`-scoped ones as
    /// [`BusMessage::StreamTag`] per track. The whole-stream ones go to every
    /// port, a track's to the port that carries it.
    fn announce_tags(&mut self) {
        self.metadata.post_chapters(&self.demux, self.bus.as_ref());
        let fresh_tags = self.metadata.post(&self.demux, self.bus.as_ref());
        self.held_tags
            .hold_for_every_port(tags_packet(fresh_tags.global, TagScope::Global));
        for (track, tags) in fresh_tags.per_track {
            let port = self
                .demux
                .tracks()
                .iter()
                .find(|entry| entry.number == track)
                .and_then(|entry| self.port_for_track(entry.codec, track));
            if let Some(port) = port {
                self.held_tags
                    .hold(port, tags_packet(tags, TagScope::Stream));
            }
        }
    }
}

impl MultiOutputElement for MkvDemuxN {
    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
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
        upstream_caps.intersect(&MkvDemux::input_caps())
    }

    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(MkvDemux::input_caps()))
    }

    /// Declare each port's elementary-stream caps, so the solver negotiates
    /// each branch against its codec at startup and a real decoder downstream of
    /// the port configures against it (geometry is a placeholder `Range`, refined
    /// at runtime by the port's `CapsChanged`). `None` for an out-of-range port.
    fn port_output_caps(&self, port: usize) -> Option<Caps> {
        let stream = *self.ports.get(port)?;
        Some(
            self.port_caps[port]
                .clone()
                .unwrap_or_else(|| MkvDemux::output_caps(stream)),
        )
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        // Accept the negotiated byte-stream input; per-port output caps are
        // announced from `process` as each stream first routes.
        absolute_caps
            .intersect(&MkvDemux::input_caps())
            .map(|_| ConfigureOutcome::Accepted)
    }

    fn query_duration(&self) -> Option<u64> {
        stream_time_duration(&self.demux, self.seek.stream_start_ns())
    }

    fn configure_liveness(&mut self, live: bool) {
        self.opening.configure_liveness(live);
    }

    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.seek.with(app, upstream);
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            self.seek.hold_at_segment_end().await;
            self.prefetch.poll(&mut self.seek, &self.demux);
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    if self
                        .prefetch
                        .take_bytes(&mut self.seek, &mut self.demux, slice)
                        || self.seek.dropping_input()
                    {
                        return Ok(());
                    }
                    self.demux.push_data(slice);
                    if self.bus.is_some() {
                        self.post_stream_collection();
                    }
                    // Honor an app selection before routing this batch, so a re-map
                    // (and its re-armed CapsChanged) takes effect for the frames now.
                    self.apply_stream_selection();
                    self.announce_tags();
                    for (&stream, &track_number) in self.ports.iter().zip(&self.port_tracks) {
                        reject_undecodable_encoding(&self.demux, stream, track_number)?;
                    }
                    self.route_frames(false, out).await?;
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => self.process(PipelinePacket::Eos, out).await?,
                // Flush / Segment apply to every branch (the parser resets on a
                // flush, as the single-output demuxer does).
                PipelinePacket::Flush => {
                    if self.prefetch.take_flush(&mut self.demux) {
                        return Ok(());
                    }
                    let rescan = self.seek.dropping_input() && !self.seek.keeps_state();
                    let forward = self.seek.on_flush();
                    self.opening.flush();
                    if rescan {
                        self.demux.reset();
                    } else {
                        self.demux.reset_keeping_tracks();
                    }
                    if !forward {
                        return Ok(());
                    }
                    self.silent_text.restart();
                    for port in 0..self.ports.len() {
                        // The decoder is reset by the flush, so it needs the
                        // track's config again before the resumed audio.
                        self.config_sent[port] = false;
                        out.push_to(port, PipelinePacket::Flush).await?;
                    }
                }
                PipelinePacket::Segment(seg) => {
                    for port in 0..self.ports.len() {
                        out.push_to(port, PipelinePacket::Segment(seg)).await?;
                    }
                }
                // The input's own (byte-stream) CapsChanged is consumed: each port
                // defines its own caps, announced per port above.
                PipelinePacket::CapsChanged(_) => {}
                // The runner broadcasts the single merged Eos to every port.
                PipelinePacket::Eos => {
                    let awaiting_flush =
                        self.seek.dropping_input() || self.prefetch != CuePrefetch::Idle;
                    if self.seek.eos_before_flush(awaiting_flush).await? {
                        return Ok(());
                    }
                    self.demux.finish();
                    self.route_frames(true, out).await?;
                    for port in 0..self.ports.len() {
                        let last = self.seek.admit_end(port);
                        self.send_admitted(port, last, out).await?;
                    }
                    self.seek
                        .end_ports_and_wait_for_seek(self.ports.len(), out)
                        .await?;
                    self.prefetch.poll(&mut self.seek, &self.demux);
                }
                tags @ PipelinePacket::Tags { .. } => push_to_every_port(tags, out).await?,
                // future PipelinePacket variants: no-op.
                _ => {}
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::{PushOutcome, RawVideoFormat};

    // Synthetic WebM builders (mirror the matroska parser unit tests).
    fn vint(value: u64) -> Vec<u8> {
        // Grow until the value fits and isn't the all-ones (unknown-size) pattern.
        let mut len = 1usize;
        while len < 8 && value >= (1u64 << (7 * len)) - 1 {
            len += 1;
        }
        let mut out = alloc::vec![0u8; len];
        let mut v = value;
        for i in (0..len).rev() {
            out[i] = (v & 0xFF) as u8;
            v >>= 8;
        }
        out[0] |= 1 << (8 - len);
        out
    }

    fn elem(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.extend_from_slice(&vint(body.len() as u64));
        out.extend_from_slice(body);
        out
    }

    fn uint_body(v: u64) -> Vec<u8> {
        if v == 0 {
            return alloc::vec![0];
        }
        let mut bytes = v.to_be_bytes().to_vec();
        while bytes.len() > 1 && bytes[0] == 0 {
            bytes.remove(0);
        }
        bytes
    }

    fn block(track: u64, rel: i16, frame: &[u8]) -> Vec<u8> {
        let mut b = vint(track);
        b.extend_from_slice(&rel.to_be_bytes());
        b.push(0x80); // keyframe, no lacing
        b.extend_from_slice(frame);
        b
    }

    fn video_track(num: u64, codec: &[u8], w: u32, h: u32) -> Vec<u8> {
        let v = [
            elem(&[0xB0], &uint_body(w as u64)),
            elem(&[0xBA], &uint_body(h as u64)),
        ]
        .concat();
        let body = [
            elem(&[0xD7], &uint_body(num)),
            elem(&[0x86], codec),
            elem(&[0xE0], &v),
        ]
        .concat();
        elem(&[0xAE], &body)
    }

    fn audio_track(num: u64, codec: &[u8], ch: u8, sr: u32) -> Vec<u8> {
        let mut a = elem(&[0x9F], &uint_body(ch as u64));
        a.extend_from_slice(&elem(&[0xB5], &(sr as f32).to_be_bytes()));
        let body = [
            elem(&[0xD7], &uint_body(num)),
            elem(&[0x86], codec),
            elem(&[0xE1], &a),
        ]
        .concat();
        elem(&[0xAE], &body)
    }

    fn webm() -> Vec<u8> {
        let tracks = elem(
            &[0x16, 0x54, 0xAE, 0x6B],
            &[
                video_track(1, b"V_VP9", 320, 240),
                audio_track(2, b"A_OPUS", 2, 48_000),
            ]
            .concat(),
        );
        let cluster = elem(
            &[0x1F, 0x43, 0xB6, 0x75],
            &[
                elem(&[0xE7], &uint_body(0)),
                elem(&[0xA3], &block(1, 0, &[0x11, 0x22])),
                elem(&[0xA3], &block(2, 0, &[0x33, 0x44])),
                elem(&[0xA3], &block(1, 40, &[0x55, 0x66])),
            ]
            .concat(),
        );
        let segment = elem(&[0x18, 0x53, 0x80, 0x67], &[tracks, cluster].concat());
        [elem(&[0x1A, 0x45, 0xDF, 0xA3], &[]), segment].concat()
    }

    #[derive(Default)]
    struct CaptureSink {
        caps: Vec<Caps>,
        frames: Vec<Vec<u8>>,
        eos: bool,
    }
    impl OutputSink for CaptureSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            core::task::Poll::Ready({
                match packet {
                    PipelinePacket::CapsChanged(c) => self.caps.push(c),
                    PipelinePacket::DataFrame(f) => {
                        if let Some(s) = f.domain.as_system_slice() {
                            self.frames.push(s.to_vec());
                        }
                    }
                    PipelinePacket::Eos => self.eos = true,
                    _ => {}
                }
                Ok(PushOutcome::Accepted)
            })
        }
    }

    async fn run(stream: MkvStream, bytes: &[u8], sink: &mut CaptureSink) {
        let mut d = MkvDemux::new().with_stream(stream);
        d.configure_pipeline(&MkvDemux::input_caps()).unwrap();
        let frame = Frame::from_system_bytes(bytes.to_vec(), FrameTiming::default(), 0);
        d.process(PipelinePacket::DataFrame(frame), sink)
            .await
            .unwrap();
        d.process(PipelinePacket::Eos, sink).await.unwrap();
    }

    #[test]
    fn default_duration_framerate_refuses_zero_and_huge_durations() {
        const NANOSECONDS_PER_FRAME_AT_25_FPS: u64 = 40_000_000;
        assert_eq!(
            default_duration_framerate(NANOSECONDS_PER_FRAME_AT_25_FPS),
            Rate::Fixed(25 << 16)
        );
        assert_eq!(default_duration_framerate(0), Rate::Any);
        assert_eq!(default_duration_framerate(u64::MAX), Rate::Any);
        assert_eq!(
            default_duration_framerate(1),
            Rate::Any,
            "a rate past the negotiated range"
        );
    }
    #[test]
    fn forwardable_video_streams_carry_the_track_picture_size() {
        const AV1_FIXTURE_SIZE: (u32, u32) = (321, 181);
        const H265_FIXTURE_SIZE: (u32, u32) = (3840, 2160);
        for (file, (width, height)) in [
            (
                include_bytes!("../tests/fixtures/av1_321x181_24fps.mkv").as_slice(),
                AV1_FIXTURE_SIZE,
            ),
            (
                include_bytes!("../tests/fixtures/h265_3840x2160.mkv").as_slice(),
                H265_FIXTURE_SIZE,
            ),
        ] {
            let mut demux = MatroskaDemuxer::new();
            demux.push_data(file);
            let video = forwardable_streams(&demux)
                .into_iter()
                .find(|info| info.video)
                .expect("a video track");
            let (probed_width, probed_height, _) = video.caps.dims().expect("video caps");
            assert_eq!(
                (probed_width, probed_height),
                (&Dim::Fixed(width), &Dim::Fixed(height))
            );
        }
    }

    #[test]
    fn forwardable_streams_carry_concrete_audio_channels() {
        // An Opus decoder is created per channel count, so the playbin audio branch
        // needs the real channels from the container up front (not the channels-0
        // placeholder): forwardable_streams must fill them from the track header.
        let mut demux = MatroskaDemuxer::new();
        demux.push_data(&webm());
        let infos = forwardable_streams(&demux);
        let opus = infos
            .iter()
            .find(|i| {
                matches!(
                    i.caps,
                    Caps::Audio {
                        format: AudioFormat::Opus,
                        ..
                    }
                )
            })
            .expect("WebM has an Opus track");
        assert_eq!(
            opus.caps,
            Caps::Audio {
                format: AudioFormat::Opus,
                channels: 2,
                sample_rate: 0,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED
            },
            "Opus forwardable caps carry the track's concrete channel count (rate stays the \
             unknown-until-parsed placeholder, since compressed rate intersects strictly)"
        );
        assert!(!opus.video);
    }

    #[test]
    fn caps_byte_stream_in_compressed_out() {
        let d = MkvDemux::new();
        assert!(d.intercept_caps(&MkvDemux::input_caps()).is_ok());
        let raw = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(2),
            height: Dim::Fixed(2),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert!(d.intercept_caps(&raw).is_err());
        // A TS byte stream is the wrong container.
        let ts = Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegTs,
        };
        assert!(d.intercept_caps(&ts).is_err());
    }

    #[tokio::test]
    async fn selects_video_with_refined_geometry() {
        let mut sink = CaptureSink::default();
        run(MkvStream::Vp9, &webm(), &mut sink).await;

        // The demuxer refines geometry from Tracks before the frames.
        assert_eq!(
            sink.caps,
            alloc::vec![Caps::CompressedVideo {
                codec: VideoCodec::Vp9,
                width: Dim::Fixed(320),
                height: Dim::Fixed(240),
                framerate: Rate::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            }]
        );
        assert_eq!(
            sink.frames,
            alloc::vec![alloc::vec![0x11, 0x22], alloc::vec![0x55, 0x66]]
        );
        assert!(
            !sink.eos,
            "EOS is forwarded by the runner's arm, not the element"
        );
    }

    #[tokio::test]
    async fn an_uncompressed_track_leaves_as_raw_video_cut_to_its_pixels() {
        const WIDTH: u32 = 4;
        const HEIGHT: u32 = 2;
        let pixels = crate::pixel::frame_byte_size(RawVideoFormat::I420, WIDTH, HEIGHT);
        let geometry = [
            elem(&[0xB0], &uint_body(WIDTH.into())),
            elem(&[0xBA], &uint_body(HEIGHT.into())),
            elem(&[0x2E, 0xB5, 0x24], b"I420"),
        ]
        .concat();
        let track = elem(
            &[0xAE],
            &[
                elem(&[0xD7], &uint_body(1)),
                elem(&[0x86], b"V_UNCOMPRESSED"),
                elem(&[0xE0], &geometry),
            ]
            .concat(),
        );
        let cluster = elem(
            &[0x1F, 0x43, 0xB6, 0x75],
            &[
                elem(&[0xE7], &uint_body(0)),
                elem(
                    &[0xA3],
                    &block(
                        1,
                        0,
                        &[alloc::vec![1u8; pixels], alloc::vec![9; 3]].concat(),
                    ),
                ),
                elem(&[0xA3], &block(1, 40, &alloc::vec![2u8; pixels - 1])),
                elem(&[0xA3], &block(1, 80, &alloc::vec![3u8; pixels])),
            ]
            .concat(),
        );
        let segment = elem(
            &[0x18, 0x53, 0x80, 0x67],
            &[elem(&[0x16, 0x54, 0xAE, 0x6B], &track), cluster].concat(),
        );
        let file = [elem(&[0x1A, 0x45, 0xDF, 0xA3], &[]), segment].concat();

        let mut demux = MatroskaDemuxer::new();
        demux.push_data(&file);
        let stream = forwardable_streams(&demux)[0].stream;
        assert_eq!(stream, MkvStream::RawVideo(RawVideoFormat::I420));
        let mut sink = CaptureSink::default();
        run(
            mkv_stream_from_str(&mkv_stream_str(stream)).expect("the name reads back"),
            &file,
            &mut sink,
        )
        .await;
        assert_eq!(
            sink.caps,
            alloc::vec![raw_video_caps(
                RawVideoFormat::I420,
                Dim::Fixed(WIDTH),
                Dim::Fixed(HEIGHT),
                Rate::Any,
                g2g_core::PixelAspect::Any
            )]
        );
        assert_eq!(
            sink.frames,
            alloc::vec![alloc::vec![1u8; pixels], alloc::vec![3u8; pixels]],
            "the short frame is dropped and the long one cut"
        );
    }

    #[tokio::test]
    async fn a_theora_track_leads_with_its_three_headers() {
        let headers: [&[u8]; 3] = [b"\x80theora\x03", b"\x81theora", b"\x82theora\x55"];
        let laced = [
            &[2u8, headers[0].len() as u8, headers[1].len() as u8][..],
            headers[0],
            headers[1],
            headers[2],
        ]
        .concat();
        let geometry = [elem(&[0xB0], &uint_body(64)), elem(&[0xBA], &uint_body(48))].concat();
        let track = elem(
            &[0xAE],
            &[
                elem(&[0xD7], &uint_body(1)),
                elem(&[0x86], b"V_THEORA"),
                elem(&[0x63, 0xA2], &laced),
                elem(&[0xE0], &geometry),
            ]
            .concat(),
        );
        let cluster = elem(
            &[0x1F, 0x43, 0xB6, 0x75],
            &[
                elem(&[0xE7], &uint_body(0)),
                elem(&[0xA3], &block(1, 0, &[0x00, 0x11])),
            ]
            .concat(),
        );
        let segment = elem(
            &[0x18, 0x53, 0x80, 0x67],
            &[elem(&[0x16, 0x54, 0xAE, 0x6B], &track), cluster].concat(),
        );
        let file = [elem(&[0x1A, 0x45, 0xDF, 0xA3], &[]), segment].concat();

        let mut sink = CaptureSink::default();
        run(MkvStream::Theora, &file, &mut sink).await;
        assert!(matches!(
            sink.caps[..],
            [Caps::CompressedVideo {
                codec: VideoCodec::Theora,
                width: Dim::Fixed(64),
                height: Dim::Fixed(48),
                ..
            }]
        ));
        let mut expected: Vec<Vec<u8>> = headers.iter().map(|header| header.to_vec()).collect();
        expected.push(alloc::vec![0x00, 0x11]);
        assert_eq!(sink.frames, expected);
    }

    #[tokio::test]
    async fn a_prores_block_regains_its_icpf_frame_header() {
        let geometry = [elem(&[0xB0], &uint_body(64)), elem(&[0xBA], &uint_body(48))].concat();
        let track = elem(
            &[0xAE],
            &[
                elem(&[0xD7], &uint_body(1)),
                elem(&[0x86], b"V_PRORES"),
                elem(&[0x63, 0xA2], b"apch"),
                elem(&[0xE0], &geometry),
            ]
            .concat(),
        );
        let bare = [0x00u8, 0xA8, 0x11, 0x22];
        let already_framed = [&12u32.to_be_bytes()[..], b"icpf", &bare].concat();
        let cluster = elem(
            &[0x1F, 0x43, 0xB6, 0x75],
            &[
                elem(&[0xE7], &uint_body(0)),
                elem(&[0xA3], &block(1, 0, &bare)),
                elem(&[0xA3], &block(1, 40, &already_framed)),
            ]
            .concat(),
        );
        let segment = elem(
            &[0x18, 0x53, 0x80, 0x67],
            &[elem(&[0x16, 0x54, 0xAE, 0x6B], &track), cluster].concat(),
        );
        let file = [elem(&[0x1A, 0x45, 0xDF, 0xA3], &[]), segment].concat();

        let mut demux = MatroskaDemuxer::new();
        demux.push_data(&file);
        let stream = forwardable_streams(&demux)[0].stream;
        assert_eq!(stream, MkvStream::ProRes(ProResVariant::Hq));
        let mut sink = CaptureSink::default();
        run(stream, &file, &mut sink).await;
        assert!(matches!(
            sink.caps[..],
            [Caps::CompressedVideo {
                codec: VideoCodec::ProRes {
                    variant: ProResVariant::Hq
                },
                ..
            }]
        ));
        assert_eq!(
            sink.frames,
            alloc::vec![already_framed.clone(), already_framed]
        );
    }

    #[tokio::test]
    async fn selects_audio_with_refined_params() {
        let mut sink = CaptureSink::default();
        run(MkvStream::Opus, &webm(), &mut sink).await;

        assert_eq!(
            sink.caps,
            alloc::vec![Caps::Audio {
                format: AudioFormat::Opus,
                channels: 2,
                sample_rate: 48_000,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED
            }]
        );
        assert_eq!(sink.frames, alloc::vec![alloc::vec![0x33, 0x44]]);
    }

    #[test]
    fn output_caps_track_the_selection() {
        assert!(matches!(
            MkvDemux::output_caps(MkvStream::Vp8),
            Caps::CompressedVideo {
                codec: VideoCodec::Vp8,
                ..
            }
        ));
        assert!(matches!(
            MkvDemux::output_caps(MkvStream::Opus),
            Caps::Audio {
                format: AudioFormat::Opus,
                ..
            }
        ));
    }

    /// A WebM with a Segment `Title`, a VP9 track, a `Tags` element, then one
    /// Cluster frame.
    fn webm_with_tags() -> Vec<u8> {
        let info = elem(&[0x15, 0x49, 0xA9, 0x66], &elem(&[0x7B, 0xA9], b"My Clip")); // Info/Title
        let tracks = elem(
            &[0x16, 0x54, 0xAE, 0x6B],
            &video_track(1, b"V_VP9", 320, 240),
        );
        let simple = [elem(&[0x45, 0xA3], b"ARTIST"), elem(&[0x44, 0x87], b"Band")].concat();
        let tag = [elem(&[0x63, 0xC0], &[]), elem(&[0x67, 0xC8], &simple)].concat();
        let tags = elem(&[0x12, 0x54, 0xC3, 0x67], &elem(&[0x73, 0x73], &tag));
        let cluster = elem(
            &[0x1F, 0x43, 0xB6, 0x75],
            &[
                elem(&[0xE7], &uint_body(0)),
                elem(&[0xA3], &block(1, 0, &[0x11, 0x22])),
            ]
            .concat(),
        );
        let segment = elem(
            &[0x18, 0x53, 0x80, 0x67],
            &[info, tracks, tags, cluster].concat(),
        );
        [elem(&[0x1A, 0x45, 0xDF, 0xA3], &[]), segment].concat()
    }

    #[tokio::test]
    async fn posts_tags_on_the_bus() {
        use g2g_core::{Bus, BusMessage, Tag};
        let (bus, handle) = Bus::new(8);
        let mut d = MkvDemux::new().with_stream(MkvStream::Vp9).with_bus(handle);
        d.configure_pipeline(&MkvDemux::input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        let frame = Frame::from_system_bytes(webm_with_tags(), FrameTiming::default(), 0);
        d.process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();

        let mut posted = TagList::new();
        while let Some(m) = bus.try_recv() {
            if let BusMessage::Tag { tags: t, .. } = m {
                for tag in t.tags() {
                    posted.push(tag.clone());
                }
            }
        }
        assert_eq!(
            posted.tags(),
            &[Tag::Title("My Clip".into()), Tag::Artist("Band".into())]
        );
        // The selected video frame still flows while the tags go out of band.
        assert_eq!(sink.frames, alloc::vec![alloc::vec![0x11, 0x22]]);
    }

    #[test]
    fn stream_property_round_trips() {
        let mut d = MkvDemux::new();
        assert_eq!(d.get_property("stream"), Some(PropValue::Str("vp9".into())));
        d.set_property("stream", PropValue::Str("opus".into()))
            .unwrap();
        assert_eq!(d.stream(), MkvStream::Opus);
        assert_eq!(
            d.set_property("stream", PropValue::Str("dirac".into())),
            Err(PropError::Value)
        );
    }

    // two AAC tracks, one block each
    fn two_aac_tracks() -> Vec<u8> {
        let tracks = elem(
            &[0x16, 0x54, 0xAE, 0x6B],
            &[
                audio_track(1, b"A_AAC", 2, 48_000),
                audio_track(2, b"A_AAC", 2, 48_000),
            ]
            .concat(),
        );
        let cluster = elem(
            &[0x1F, 0x43, 0xB6, 0x75],
            &[
                elem(&[0xE7], &uint_body(0)),
                elem(&[0xA3], &block(1, 0, &[0x11])),
                elem(&[0xA3], &block(2, 0, &[0x22])),
            ]
            .concat(),
        );
        let segment = elem(&[0x18, 0x53, 0x80, 0x67], &[tracks, cluster].concat());
        [elem(&[0x1A, 0x45, 0xDF, 0xA3], &[]), segment].concat()
    }

    #[tokio::test]
    async fn an_mpeg_audio_layer_3_track_demuxes_as_mp3() {
        let tracks = elem(
            &[0x16, 0x54, 0xAE, 0x6B],
            &audio_track(1, b"A_MPEG/L3", 2, 44_100),
        );
        let cluster = elem(
            &[0x1F, 0x43, 0xB6, 0x75],
            &[
                elem(&[0xE7], &uint_body(0)),
                elem(&[0xA3], &block(1, 0, &[0xFF, 0xFB])),
            ]
            .concat(),
        );
        let segment = elem(&[0x18, 0x53, 0x80, 0x67], &[tracks, cluster].concat());
        let file = [elem(&[0x1A, 0x45, 0xDF, 0xA3], &[]), segment].concat();
        let mut sink = CaptureSink::default();
        run(MkvStream::Mp3, &file, &mut sink).await;
        assert_eq!(
            sink.caps.last(),
            Some(&Caps::Audio {
                format: AudioFormat::Mp3,
                channels: 2,
                sample_rate: 44_100,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            })
        );
        assert_eq!(sink.frames, alloc::vec![alloc::vec![0xFF, 0xFB]]);
    }

    #[tokio::test]
    async fn a_second_track_of_the_selected_codec_stays_out() {
        let mut sink = CaptureSink::default();
        run(MkvStream::Aac, &two_aac_tracks(), &mut sink).await;
        assert_eq!(sink.frames, alloc::vec![alloc::vec![0x11]]);
    }

    struct OnePortSink(CaptureSink);
    impl MultiOutputSink for OnePortSink {
        fn poll_push_to(
            &mut self,
            cx: &mut core::task::Context<'_>,
            _port: usize,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            self.0.poll_push(cx, packet_slot)
        }
        fn port_count(&self) -> usize {
            1
        }
    }

    #[tokio::test]
    async fn a_port_carries_one_track_of_its_codec() {
        let mut demux = MkvDemuxN::new(alloc::vec![MkvStream::Aac]);
        demux.configure_pipeline(&MkvDemux::input_caps()).unwrap();
        let mut sink = OnePortSink(CaptureSink::default());
        let frame = Frame::from_system_bytes(two_aac_tracks(), FrameTiming::default(), 0);
        demux
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
        assert_eq!(sink.0.frames, alloc::vec![alloc::vec![0x11]]);
    }

    // one A_AAC track carrying `config` as its CodecPrivate, with one block of `access_unit`
    fn aac_with_config(config: &[u8], access_unit: &[u8]) -> Vec<u8> {
        let track_number = 1;
        let track = [
            elem(&[0xD7], &uint_body(track_number)),
            elem(&[0x86], b"A_AAC"),
            elem(&[0x63, 0xA2], config),
        ]
        .concat();
        let tracks = elem(&[0x16, 0x54, 0xAE, 0x6B], &elem(&[0xAE], &track));
        let cluster = elem(
            &[0x1F, 0x43, 0xB6, 0x75],
            &[
                elem(&[0xE7], &uint_body(0)),
                elem(&[0xA3], &block(track_number, 0, access_unit)),
            ]
            .concat(),
        );
        let segment = elem(&[0x18, 0x53, 0x80, 0x67], &[tracks, cluster].concat());
        [elem(&[0x1A, 0x45, 0xDF, 0xA3], &[]), segment].concat()
    }

    #[tokio::test]
    async fn an_aac_lc_block_leaves_adts_framed() {
        let access_unit = [0x21, 0x10, 0x05];
        let adts = crate::aacparse::test_frames::adts_au(&access_unit);
        let config = crate::aacparse::asc_from_adts(&adts).unwrap();
        let mut sink = CaptureSink::default();
        run(
            MkvStream::Aac,
            &aac_with_config(&config, &access_unit),
            &mut sink,
        )
        .await;
        assert_eq!(sink.frames, alloc::vec![adts]);
    }

    #[tokio::test]
    async fn an_eld_config_leads_its_raw_blocks() {
        // AAC-ELD 48 kHz stereo, an object type ADTS has no profile for
        const ELD_CONFIG: [u8; 4] = [0xF8, 0xE6, 0x40, 0x00];
        let access_unit = [0x7E, 0x89, 0xB4];
        let mut sink = CaptureSink::default();
        run(
            MkvStream::Aac,
            &aac_with_config(&ELD_CONFIG, &access_unit),
            &mut sink,
        )
        .await;
        assert_eq!(
            sink.frames,
            alloc::vec![ELD_CONFIG.to_vec(), access_unit.to_vec()]
        );
    }

    // one stereo 48 kHz 16-bit `codec_id` track with `entry_children` appended, and one block of `samples`
    fn pcm_file(codec_id: &[u8], entry_children: &[u8], samples: &[u8]) -> Vec<u8> {
        let track_number = 1;
        let audio = [
            elem(&[0x9F], &uint_body(2)),
            elem(&[0xB5], &48_000f32.to_be_bytes()),
            elem(&[0x62, 0x64], &uint_body(16)),
        ]
        .concat();
        let track = [
            elem(&[0xD7], &uint_body(track_number)),
            elem(&[0x86], codec_id),
            elem(&[0xE1], &audio),
            entry_children.to_vec(),
        ]
        .concat();
        let tracks = elem(&[0x16, 0x54, 0xAE, 0x6B], &elem(&[0xAE], &track));
        let cluster = elem(
            &[0x1F, 0x43, 0xB6, 0x75],
            &[
                elem(&[0xE7], &uint_body(0)),
                elem(&[0xA3], &block(track_number, 0, samples)),
            ]
            .concat(),
        );
        let segment = elem(&[0x18, 0x53, 0x80, 0x67], &[tracks, cluster].concat());
        [elem(&[0x1A, 0x45, 0xDF, 0xA3], &[]), segment].concat()
    }

    #[tokio::test]
    async fn a_big_endian_pcm_block_leaves_little_endian() {
        let samples: [i16; 4] = [0x1234, -0x5678, 1, -1];
        let big_endian: Vec<u8> = samples.iter().flat_map(|s| s.to_be_bytes()).collect();
        let little_endian: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut sink = CaptureSink::default();
        run(
            MkvStream::Pcm(AudioFormat::PcmS16Le),
            &pcm_file(b"A_PCM/INT/BIG", &[], &big_endian),
            &mut sink,
        )
        .await;
        assert_eq!(sink.frames, alloc::vec![little_endian]);
        assert_eq!(
            sink.caps.last(),
            Some(&Caps::Audio {
                format: AudioFormat::PcmS16Le,
                channels: 2,
                sample_rate: 48_000,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            })
        );
    }

    #[cfg(not(feature = "matroska-compression"))]
    #[tokio::test]
    async fn lzo_compressed_pcm_fails_instead_of_forwarding_packed_bytes() {
        const LZO_COMPRESSION_ALGORITHM: u64 = 2;
        let compression = elem(
            &[0x50, 0x34],
            &elem(&[0x42, 0x54], &uint_body(LZO_COMPRESSION_ALGORITHM)),
        );
        let encodings = elem(&[0x6D, 0x80], &elem(&[0x62, 0x40], &compression));
        let mut demux = MkvDemux::new().with_stream(MkvStream::Pcm(AudioFormat::PcmS16Le));
        demux.configure_pipeline(&MkvDemux::input_caps()).unwrap();
        let file = pcm_file(b"A_PCM/INT/LIT", &encodings, b"lzo bytes");
        let frame = Frame::from_system_bytes(file, FrameTiming::default(), 0);
        let mut sink = CaptureSink::default();
        assert_eq!(
            demux
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await,
            Err(G2gError::CapsMismatch)
        );
        assert!(sink.frames.is_empty());
    }

    // python-lzo compressed the payload, in tools/mkv-content-encoding-fixtures.sh
    #[cfg(feature = "matroska-compression")]
    #[tokio::test]
    async fn lzo_compressed_pcm_forwards_the_decoded_samples() {
        const LZO_COMPRESSION_ALGORITHM: u64 = 2;
        let samples = include_bytes!("../tests/fixtures/mkv_encoding_payload.txt");
        let stored = include_bytes!("../tests/fixtures/mkv_encoding_payload.lzo");
        let compression = elem(
            &[0x50, 0x34],
            &elem(&[0x42, 0x54], &uint_body(LZO_COMPRESSION_ALGORITHM)),
        );
        let encodings = elem(&[0x6D, 0x80], &elem(&[0x62, 0x40], &compression));
        let mut sink = CaptureSink::default();
        run(
            MkvStream::Pcm(AudioFormat::PcmS16Le),
            &pcm_file(b"A_PCM/INT/LIT", &encodings, stored),
            &mut sink,
        )
        .await;
        assert_eq!(sink.frames, alloc::vec![samples.to_vec()]);
    }

    fn subtitle_track(num: u64, codec: &[u8]) -> Vec<u8> {
        // TrackNumber, TrackType(subtitle=0x11), CodecID.
        let body = [
            elem(&[0xD7], &uint_body(num)),
            elem(&[0x83], &uint_body(0x11)),
            elem(&[0x86], codec),
        ]
        .concat();
        elem(&[0xAE], &body)
    }

    fn mkv_subtitle(codec: &[u8], payload: &[u8]) -> Vec<u8> {
        let tracks = elem(&[0x16, 0x54, 0xAE, 0x6B], &subtitle_track(1, codec));
        let cluster = elem(
            &[0x1F, 0x43, 0xB6, 0x75],
            &[
                elem(&[0xE7], &uint_body(0)),
                elem(&[0xA3], &block(1, 0, payload)),
            ]
            .concat(),
        );
        let segment = elem(&[0x18, 0x53, 0x80, 0x67], &[tracks, cluster].concat());
        [elem(&[0x1A, 0x45, 0xDF, 0xA3], &[]), segment].concat()
    }

    #[tokio::test]
    async fn s_text_ass_deframes_to_plain_utf8() {
        // A Matroska ASS block is `ReadOrder,Layer,Style,Name,MarginL,MarginR,
        // MarginV,Effect,Text`; the demuxer extracts the Text field (tags / `\N`
        // resolved) and forwards it as `Text { Utf8 }`.
        let bytes = mkv_subtitle(
            b"S_TEXT/ASS",
            b"0,0,Default,,0,0,0,,{\\i1}Hello{\\i0}\\Nthere",
        );
        let mut sink = CaptureSink::default();
        run(MkvStream::Subtitle(TextFormat::Ssa), &bytes, &mut sink).await;
        assert_eq!(
            sink.caps,
            alloc::vec![Caps::Text {
                format: TextFormat::Utf8
            }]
        );
        assert_eq!(sink.frames, alloc::vec![b"Hello\nthere".to_vec()]);
    }

    #[tokio::test]
    async fn s_text_webvtt_strips_inline_tags() {
        let bytes = mkv_subtitle(b"S_TEXT/WEBVTT", b"<c.yellow>Hi</c> there");
        let mut sink = CaptureSink::default();
        run(MkvStream::Subtitle(TextFormat::WebVtt), &bytes, &mut sink).await;
        assert_eq!(
            sink.caps,
            alloc::vec![Caps::Text {
                format: TextFormat::Utf8
            }]
        );
        assert_eq!(sink.frames, alloc::vec![b"Hi there".to_vec()]);

        let bytes = mkv_subtitle(b"S_TEXT/WEBVTT", b"<v Ann>R&amp;D</v> is <i>1 &lt; 2</i>");
        let mut sink = CaptureSink::default();
        run(MkvStream::Subtitle(TextFormat::WebVtt), &bytes, &mut sink).await;
        assert_eq!(sink.frames, alloc::vec![b"R&D is 1 < 2".to_vec()]);
    }
}
