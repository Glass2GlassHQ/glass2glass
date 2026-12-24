// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Ogg demuxer element: `Caps::ByteStream{Ogg}` in, the selected
//! elementary stream out (by default the file's first stream of the kind the
//! consumer takes, `stream=flac` for the Ogg-FLAC mapping, `stream=vorbis`
//! for Vorbis, `stream=vp8` for the VP8 video mapping).
//!
//! Wraps the pure [`crate::ogg::OggDemuxer`], the Ogg sibling of
//! [`crate::mkvdemux::MkvDemux`]: it reassembles the logical bitstream's packets,
//! skips the codec setup headers, and forwards the audio packets. Once the
//! identification header is parsed the channels / rate are known, so the demuxer
//! refines the caps via `CapsChanged` before the first frame. The codec header
//! goes downstream in-band first (`OpusHead` for the decoder's pre-skip; the
//! native `fLaC` STREAMINFO as the `ffmpegaudiodec` extradata). CPU,
//! `no_std` baseline.
//!
//! ```text
//! filesrc(location=x.opus, caps=ByteStream{Ogg}) ! oggdemux ! <opus decoder>
//! filesrc(location=x.oga) ! oggdemux stream=flac ! <flac decoder>
//! ```
//!
//! Scope: one logical bitstream per physical stream; a stream not matching the
//! `stream` selection is parsed but not forwarded.
//!
//! **Seeking.** Ogg carries no index, so a time seek guesses the
//! byte offset to land at: the page granules seen while playing give
//! `(byte offset, stream time)` anchors, the target interpolates through them,
//! and the landing is backed off so it sits before the target and, when the
//! source reports a byte length, short of the end of the stream. The parser
//! re-syncs there keeping what it knows of the bitstream (codec, headers), and
//! re-times from the granule of the first page it lands on, so the packets from
//! the target on are exactly the ones a re-scan from the file start delivers.
//! A landing past the target, in another physical stream (a chained file), or
//! in an unparseable region falls back: one corrected guess, then the plain
//! re-scan from offset `0`.
//!
//! **Chained files.** A chain (a second physical stream after the first
//! one's end-of-stream page, the radio-stream form) is *sequential*: the same
//! output pad continues with the next chain's stream of the selected codec,
//! distinct from the *concurrent* grouped streams that
//! [`OggDemuxN`] splits onto separate pads. Each chain is announced with a
//! [`PipelinePacket::Segment`] whose `start` / `base` is the summed **playable**
//! duration of the chains before it (the end-granule-clamped decode position,
//! less the Opus pre-skip the decoder discards), so the chains concatenate
//! sample-exactly: a chain plays exactly as it would alone, shifted by what
//! came before, and ffmpeg / GStreamer report the same total. Stream time
//! restarts at zero per chain, running time carries on. The chain's own codec
//! headers go downstream in-band ahead of its audio (so a decoder re-inits on
//! the new pre-skip / codebooks) and its parameters re-announce via
//! `CapsChanged`. A chain that carries no stream of the selected codec fails
//! loud with [`G2gError::CapsMismatch`]: one output pad names one codec, so a
//! cross-codec chain has nowhere to go.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::caps::framerate_q16_from_fraction;
use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogName, LogSource, Target};
use g2g_core::runtime::{ElementSeekRoute, PadKind, SeekController};
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    g2g_debug, g2g_error, AsyncElement, AudioFormat, BusHandle, BusMessage, ByteStreamEncoding,
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, FrameTiming, G2gError,
    LatencyReport, MultiOutputElement, MultiOutputSink, OutputSink, PadTemplate, PadTemplates,
    PipelinePacket, PropError, PropKind, PropValue, PropertySpec, Segment, Stream,
    StreamCollection, StreamType, TagList, TagScope, VideoCodec,
};

use crate::audioconvert::samples_to_ns;
use crate::demuxseek::{
    decoder_preroll_ns, Admitted, DemuxSeek, SeekUnit, SharedSegment, TailRead,
};
use crate::ogg::{
    last_granules, parse_theora_identification, parse_vp8_stream_info, theora_granule_frame_end,
    theora_keyframe, vp8_granule_frame_end, vp8_shows_frame, OggCodec, OggDemuxer,
    OggLogicalStream, OggPacket, OggStreamInfo,
};
use crate::openingunits::{OpeningUnits, UnitPlace};
use crate::opusparse::{packet_samples as opus_packet_samples, OPUS_RATE_HZ};
use crate::outputselector::push_to_every_port;
use crate::streamtags::{announced, send_held, tags_packet, HeldTags};
use crate::typefind::framerate_within_placeholder;
use crate::vorbiscomment::parse_vorbis_comment;

/// Fraction of a proportional seek guess to land early, plus a fixed slack: a
/// stretch of the file denser than the observed average would otherwise land
/// past the target, which costs a second seek.
const GUESS_BACKOFF_DIV: u64 = 8;
const GUESS_SLACK_BYTES: u64 = 8 * 1024;
/// Below this a re-scan from the start reads about as much, so it is not worth
/// a guess.
const MIN_GUESS_BYTES: u64 = 64 * 1024;
/// Bytes a landing stays clear of the end of the stream: it must still have a
/// granule-bearing page ahead of it (an Ogg page is at most ~64 kB), and landing
/// early only costs a scan.
const GUESS_EOF_MARGIN: u64 = 64 * 1024;
/// Span the two interpolation anchors must cover before a guess extrapolates
/// from them.
const MIN_ANCHOR_NS: u64 = 1_000_000_000;
const MIN_ANCHOR_BYTES: u64 = 32 * 1024;
/// Bytes read past a landing without reaching a granule-bearing page before the
/// landing is abandoned (a garbage / unparseable region).
const RESUME_SCAN_LIMIT: u64 = 4 * 1024 * 1024;
/// Byte-offset guesses per app seek: the proportional one plus one correction
/// from the time the landing turned out to be at.
const MAX_GUESSES: u8 = 2;

/// The byte offset to land at for `target_ns`, interpolated through two
/// observed `(byte offset, stream time ns)` points and backed off so a denser
/// stretch still lands before the target. Two points rather than a ratio
/// against the origin, so the header pages' fixed cost cancels. `stream_len`,
/// when the source published one, keeps the landing inside the stream: a guess
/// past the end reaches EOF instead of the target. `None` when the pair is too
/// short to extrapolate from, the target is behind it, or the landing would not
/// save a useful number of bytes.
fn guess_offset(
    first: (u64, u64),
    last: (u64, u64),
    target_ns: u64,
    stream_len: Option<u64>,
) -> Option<u64> {
    let (b1, t1) = first;
    let (b2, t2) = last;
    let bytes = b2.checked_sub(b1)?;
    let span = t2.checked_sub(t1)?;
    if span < MIN_ANCHOR_NS || bytes < MIN_ANCHOR_BYTES || target_ns <= t1 {
        return None;
    }
    // The anchors come from the file, so fold the extrapolation in u128.
    let ahead = u128::from(target_ns - t1) * u128::from(bytes) / u128::from(span);
    let raw = (u128::from(b1) + ahead).min(u128::from(u64::MAX)) as u64;
    let mut off = raw
        .saturating_sub(raw / GUESS_BACKOFF_DIV)
        .saturating_sub(GUESS_SLACK_BYTES);
    if let Some(len) = stream_len {
        off = off.min(len.saturating_sub(GUESS_EOF_MARGIN));
    }
    (off >= MIN_GUESS_BYTES).then_some(off)
}

/// A byte-offset guess in flight.
#[derive(Debug, Default, Clone, Copy)]
struct GuessedSeek {
    /// Offset of the landing, `None` when the seek in flight is a plain re-scan
    /// from the file start.
    landing: Option<u64>,
    /// Guesses issued for the current app seek, capped at [`MAX_GUESSES`].
    attempts: u8,
    target_ns: u64,
    // the target less the longest preroll a port's decoder needs
    decode_start_ns: u64,
    /// Chain the guess was planned in. A landing in another one is a chained
    /// file, which a single global proportion cannot describe.
    chain: u32,
}

#[derive(Debug, Default)]
struct OggSeekGuess {
    /// Byte offset of the next source byte: the seek guess is
    /// proportional in bytes, so the element tracks where in the file it reads.
    read_offset: u64,
    /// Earliest and latest observed `(parsed byte offset, stream time ns)`, the
    /// pair a seek guess interpolates through.
    anchor_first: Option<(u64, u64)>,
    anchor_last: Option<(u64, u64)>,
    /// The byte-offset guess in flight, if any.
    guess: GuessedSeek,
}

impl OggSeekGuess {
    /// Service a pending app time seek. Ogg carries no index, so the
    /// byte offset to land at is guessed proportionally: the granule positions
    /// seen so far give `(byte offset, stream time)` anchors, and the target
    /// interpolates through them. The landing is deliberately early, and the
    /// scan from it to the last packet at/before the target delivers exactly
    /// what a re-scan from the file start would. Without usable anchors (too
    /// little played, a chained file, headers not yet in hand) it re-scans from
    /// offset `0`.
    fn poll<U: SeekUnit>(&mut self, seek: &mut DemuxSeek<U>, chain: u32, resumable: bool) {
        if seek.is_seeking() {
            return;
        }
        let anchors = self
            .anchor_first
            .zip(self.anchor_last)
            .filter(|_| resumable);
        let stream_len = seek.upstream_len();
        let mut chosen: Option<(u64, u64)> = None;
        let started = seek.poll_request_indexed(|decode_start_ns| {
            let (first, last) = anchors?;
            let offset = guess_offset(first, last, decode_start_ns, stream_len)?;
            chosen = Some((decode_start_ns, offset));
            Some(offset)
        });
        if !started {
            return;
        }
        self.guess = match (chosen, seek.target_pts_ns()) {
            (Some((decode_start_ns, offset)), Some(target_ns)) => GuessedSeek {
                landing: Some(offset),
                attempts: 1,
                target_ns,
                decode_start_ns,
                chain,
            },
            _ => GuessedSeek::default(),
        };
    }

    fn note_read(&mut self, bytes: usize) {
        self.read_offset = self.read_offset.saturating_add(bytes as u64);
    }

    /// Note where the parse has reached, as the `(byte offset, stream time)`
    /// pair a later seek guess interpolates through. Only while playing
    /// normally: mid-seek the two are not the same position.
    fn note_anchor<U: SeekUnit>(&mut self, seek: &DemuxSeek<U>, demux: &OggDemuxer, time_ns: u64) {
        if seek.is_seeking() || demux.chain() != 0 {
            return;
        }
        let offset = self.read_offset.saturating_sub(demux.buffered() as u64);
        if time_ns == 0 || offset == 0 {
            return;
        }
        if self.anchor_first.is_none() {
            self.anchor_first = Some((offset, time_ns));
        }
        self.anchor_last = Some((offset, time_ns));
    }

    /// Whether a landing that cannot serve the seek has been reached: it left
    /// the physical stream that was resumed (a chained file), or it is scanning
    /// through a region with no parseable page.
    fn landing_lost<U: SeekUnit>(
        &self,
        seek: &DemuxSeek<U>,
        demux: &OggDemuxer,
        awaiting_anchor: bool,
    ) -> bool {
        if !seek.is_seeking() || self.guess.landing.is_none() {
            return false;
        }
        if demux.foreign_page() || demux.chain() != self.guess.chain {
            return true;
        }
        let scanned = self
            .read_offset
            .saturating_sub(self.guess.landing.unwrap_or(0));
        awaiting_anchor && scanned > RESUME_SCAN_LIMIT
    }

    fn landed_too_late(&self, at_ns: u64) -> bool {
        self.guess.landing.is_some() && at_ns > self.guess.decode_start_ns
    }

    /// Re-seek after a landing that cannot serve the target. `landed` is the
    /// stream time the landing turned out to be at, when known: it makes one
    /// corrected guess possible (the same interpolation against a true point
    /// this time). Otherwise, and after the correction, re-scan from the file
    /// start, which always works.
    fn reseek<U: SeekUnit>(&mut self, seek: &mut DemuxSeek<U>, landed: Option<u64>) {
        let target_ns = self.guess.target_ns;
        let corrected = match (self.guess.landing, landed, self.anchor_first) {
            (Some(landing), Some(at), Some(first)) if self.guess.attempts < MAX_GUESSES => {
                let decode_start_ns = self.guess.decode_start_ns;
                guess_offset(first, (landing, at), decode_start_ns, seek.upstream_len())
                    .filter(|off| *off < landing)
            }
            _ => None,
        };
        match corrected {
            Some(offset) => {
                g2g_debug!(
                    Target::category("oggdemux"),
                    "seek guess for {target_ns} ns landed too late, retrying at {offset}"
                );
                self.guess.landing = Some(offset);
                self.guess.attempts = self.guess.attempts.saturating_add(1);
                seek.begin_seek_at(target_ns, offset, true);
            }
            None => {
                g2g_debug!(
                    Target::category("oggdemux"),
                    "seek guess abandoned, re-scanning from the start"
                );
                self.guess = GuessedSeek::default();
                seek.begin_seek_at(target_ns, 0, false);
            }
        }
    }

    fn on_flush(&mut self, ours: bool) {
        if ours {
            self.read_offset = self.guess.landing.unwrap_or(0);
            return;
        }
        // An upstream discontinuity we did not ask for: the byte
        // position is no longer known, so the anchors go too.
        *self = Self {
            guess: self.guess,
            ..Self::default()
        };
    }
}

impl SeekUnit for (Vec<u8>, FrameTiming) {
    fn duration_ns(&self) -> u64 {
        self.1.duration_ns
    }
}

/// Demuxes an Ogg byte stream into one of its elementary streams.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::oggdemux::OggDemux;
///
/// let demux = OggDemux::new();
/// ```
#[derive(Debug)]
pub struct OggDemux {
    demux: OggDemuxer,
    configured: bool,
    emitted: u64,
    bus: Option<BusHandle>,
    /// The chain whose VorbisComment tags have been posted, so each physical
    /// stream's metadata posts once.
    tags_posted: Option<u32>,
    held_tags: Vec<PipelinePacket>,
    /// The logical stream to emit (`stream` property): Opus, Flac for the
    /// Ogg-FLAC mapping, Vorbis, VP8 or Theora. A file with no stream of that
    /// codec fails loud. `None` emits the file's first stream of the output's kind.
    selection: Option<OggCodec>,
    // audio or video from the negotiated output caps, `Any` until `configure_output`
    output_kind: PadKind,
    /// Caps, in-band config and packet timing for the selected bitstream.
    emitter: StreamEmitter,
    /// Seek support: app time seeks drive an upstream byte-seek and a
    /// re-sync. Inert unless `with_seek` wired the controllers.
    seek: DemuxSeek<(Vec<u8>, FrameTiming)>,
    guess: OggSeekGuess,
    /// Runner-assigned instance name plus any category override, for logging.
    log_name: LogName,
}

impl Default for OggDemux {
    fn default() -> Self {
        Self::new()
    }
}

impl OggDemux {
    pub fn new() -> Self {
        Self {
            demux: OggDemuxer::new(),
            configured: false,
            emitted: 0,
            bus: None,
            tags_posted: None,
            held_tags: Vec::new(),
            selection: None,
            output_kind: PadKind::Any,
            emitter: StreamEmitter::default(),
            seek: DemuxSeek::default(),
            guess: OggSeekGuess::default(),
            log_name: LogName::new(),
        }
    }

    /// Make the demuxer seekable: `app` carries app time seeks; `upstream`
    /// is the byte source's (`FileSrc`) byte-seek controller.
    /// On a time seek the demuxer repositions the source and re-syncs from the
    /// packet at/before the target (every audio packet is a resync point).
    pub fn with_seek(mut self, app: SeekController, upstream: SeekController) -> Self {
        AsyncElement::set_seek(&mut self, app, upstream);
        self
    }

    /// Whether a seek can land mid-file instead of re-scanning: not in a
    /// chained file (a chain boundary breaks a single global proportion), and
    /// not before the stream's codec headers are in hand (a mid-file landing has
    /// no beginning-of-stream page to re-read them from).
    fn resumable(&self) -> bool {
        let Some(stream) = self.selected().map(|i| &self.demux.streams()[i]) else {
            return false;
        };
        let Some(codec) = stream.info().map(|info| info.codec) else {
            return false;
        };
        self.demux.chain() == 0
            && !in_band_headers(codec, stream).is_empty()
            && self.emitter.can_resume(codec)
    }

    fn poll_seek(&mut self) {
        let resumable = self.resumable();
        self.guess
            .poll(&mut self.seek, self.demux.chain(), resumable);
    }

    /// Reset the parser for a discontinuity (a `Flush` / seek): drop the Ogg
    /// page/packet state and the running PTS, which the re-read stream
    /// re-establishes from its first page.
    fn reset_parser(&mut self) {
        self.demux = OggDemuxer::new();
        self.emitter.reset();
    }

    /// Attach the pipeline bus so the stream's VorbisComment metadata posts as a
    /// [`BusMessage::Tag`] once the comment header is parsed.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    /// Count of audio packets forwarded.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    fn input_caps() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Ogg,
        }
    }

    /// The placeholder output for the selected stream: a sentinel channels/rate
    /// or a `Range` geometry, refined from the identification header via
    /// `CapsChanged` once parsed.
    pub(crate) fn output_caps(stream: OggCodec) -> Caps {
        let format = match stream {
            OggCodec::Vp8 => return crate::typefind::elementary_video_caps(VideoCodec::Vp8),
            OggCodec::Theora => return crate::typefind::elementary_video_caps(VideoCodec::Theora),
            OggCodec::Flac => AudioFormat::Flac,
            OggCodec::Vorbis => AudioFormat::Vorbis,
            _ => AudioFormat::Opus,
        };
        Caps::Audio {
            format,
            channels: 0,
            sample_rate: 0,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    // `None` while a stream ahead of the first one of the output's kind is unparsed, or the file has none
    fn stream(&self) -> Option<OggCodec> {
        if let Some(selection) = self.selection {
            return Some(selection);
        }
        for stream in self.demux.streams().iter().filter(|s| s.chain() == 0) {
            let codec = stream.info()?.codec;
            let kind_matches = match self.output_kind {
                PadKind::Video => is_video_codec(codec),
                PadKind::Audio => !is_video_codec(codec),
                PadKind::Text | PadKind::Any => true,
            };
            if codec != OggCodec::Other && kind_matches {
                return Some(codec);
            }
        }
        None
    }

    /// The logical bitstream this element forwards out of the chain being
    /// parsed: the first one whose codec is the `stream` selection. A grouped
    /// file carries several, so the selection picks among them; a
    /// single-stream file has only one candidate.
    fn selected(&self) -> Option<usize> {
        self.demux.stream_of(self.stream()?)
    }

    /// The selected bitstream of every retained chain, in play order: a
    /// chained file continues on this pad with the next physical stream's
    /// stream of the same codec.
    fn selected_streams(&self) -> Vec<usize> {
        let Some(codec) = self.stream() else {
            return Vec::new();
        };
        let mut picked: Option<u32> = None;
        let mut out = Vec::new();
        for (index, stream) in self.demux.streams().iter().enumerate() {
            if picked == Some(stream.chain()) {
                continue;
            }
            if stream.info().map(|i| i.codec) == Some(codec) {
                picked = Some(stream.chain());
                out.push(index);
            }
        }
        out
    }

    /// Every physical stream, the first included, carries the selected codec, or
    /// this pad cannot present it: the output caps name one codec, so a file or
    /// chain without it (or with only mappings g2g does not read) fails loud
    /// instead of silently going quiet. Waits while the chain's opening group is
    /// still arriving.
    fn check_chain_codec(&self) -> Result<(), G2gError> {
        let chain = self.demux.chain();
        if !self.demux.grouping_done() {
            return Ok(());
        }
        let group = || self.demux.streams().iter().filter(|s| s.chain() == chain);
        // Still arriving: an identification packet of the group is unparsed.
        if group().next().is_none() || group().any(|s| s.info().is_none()) {
            return Ok(());
        }
        let stream = self.stream();
        if stream.is_some_and(|codec| group().any(|s| s.info().map(|i| i.codec) == Some(codec))) {
            return Ok(());
        }
        let carried: Vec<OggCodec> = group().filter_map(|s| s.info().map(|i| i.codec)).collect();
        match stream {
            Some(codec) => g2g_error!(
                self,
                "physical stream {chain} carries no {codec:?} bitstream, only {carried:?}: one output pad presents one codec"
            ),
            None => g2g_error!(
                self,
                "physical stream {chain} carries no readable {:?} bitstream, only {carried:?}",
                self.output_kind
            ),
        }
        Err(G2gError::CapsMismatch)
    }

    /// Emit a `CapsChanged` once the stream parameters are known, then forward
    /// each audio packet. A file with no stream of the selected codec fails loud
    /// (the output pad is typed by the selection).
    async fn emit_ready(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        // Surface the stream's metadata once per chain, as soon as its comment
        // header lands (a chained file's next physical stream has its own).
        if self.tags_posted != Some(self.demux.chain()) {
            let comment = self
                .selected()
                .and_then(|i| self.demux.streams()[i].comment_header());
            if let Some(comment) = comment {
                let tags = parse_vorbis_comment(comment);
                self.tags_posted = Some(self.demux.chain());
                self.held_tags
                    .extend(announced(tags, TagScope::Stream, self.bus.as_ref()));
            }
        }
        // Drain every logical bitstream (an unselected one must not accumulate
        // packets for the length of the file), keeping the selected one of each
        // chain: a chained file's physical streams play back to back on this
        // pad, in order.
        let chosen = self.selected_streams();
        let mut batches: Vec<(usize, Vec<OggPacket>)> = Vec::new();
        for index in 0..self.demux.streams().len() {
            let taken = self
                .demux
                .stream_mut(index)
                .map(|s| s.take_paged_packets())
                .unwrap_or_default();
            if chosen.contains(&index) {
                batches.push((index, taken));
            }
        }
        for (index, packets) in batches {
            let stream = &self.demux.streams()[index];
            // A finished chain's leftovers are drained above; only its own or a
            // later chain drives the timeline forward.
            if stream.chain() < self.emitter.chain() {
                continue;
            }
            let stream_chain = stream.chain();
            if let Some(codec) = self.stream() {
                self.seek
                    .set_preroll_ns(0, decoder_preroll_ns(&Self::output_caps(codec)));
            }
            let ready = self.emitter.step(stream, packets);
            let first_time_ns = ready.first_time_ns();
            // M862: a landing past the target cannot deliver the packets a
            // re-scan would, so nothing of this batch goes out (the codec
            // headers included: the re-seek sends them again) and the seek
            // starts over closer to the target.
            if let Some(at) = ready
                .resumed_at
                .filter(|&at| self.guess.landed_too_late(at))
            {
                self.guess.reseek(&mut self.seek, Some(at));
                return Ok(());
            }
            if let Some(caps) = ready.caps {
                out.push(PipelinePacket::CapsChanged(caps)).await?;
            }
            if let Some(seg) = ready.segment {
                out.push(PipelinePacket::Segment(seg)).await?;
            }
            if let Some(start_ns) =
                first_time_ns.filter(|_| stream_chain == 0 && !self.seek.is_seeking())
            {
                let opening = self.seek.opening_segment(start_ns);
                if let Some(segment) = opening.filter(|segment| segment.start > 0) {
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
            }
            if !ready.frames.is_empty() {
                send_held(&mut self.held_tags, out).await?;
            }
            for (payload, timing, config) in ready.frames {
                // M362 seek: every audio packet and every VP8 keyframe is a resync
                // point, so hold packets from the last one at/before the target
                // until the target, then a fresh segment and them. The in-band
                // codec config always flows: the decoder needs it whatever the seek target.
                let admitted = if config {
                    Admitted::emit((payload, timing))
                } else {
                    let resync_point =
                        timing.keyframe || !self.stream().is_some_and(is_video_codec);
                    self.seek
                        .admit(0, timing.pts_ns, resync_point, (payload, timing))
                };
                self.send_admitted(admitted, out).await?;
            }
        }
        self.check_chain_codec()
    }

    async fn send_admitted(
        &mut self,
        admitted: Admitted<(Vec<u8>, FrameTiming)>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if let Some(seg) = admitted.segment {
            out.push(PipelinePacket::Segment(seg)).await?;
        }
        for (payload, timing) in admitted {
            let frame = Frame::from_system_bytes(payload, timing, self.emitted);
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

const MILLISECONDS_PER_SECOND: u32 = 1_000;

// the rate an audio mapping's granule positions count at
fn timeline_rate(info: OggStreamInfo) -> u32 {
    match info.codec {
        OggCodec::Opus => OPUS_RATE_HZ,
        _ => info.sample_rate,
    }
}

/// What one demux step produced for a logical bitstream: the refined caps (when
/// they changed), the segment opening a chained physical stream, and the
/// frames to forward, the in-band codec config first.
#[derive(Debug, Default)]
struct StreamReady {
    caps: Option<Caps>,
    segment: Option<Segment>,
    /// The frames to forward, each flagged when it is codec config rather than
    /// audio (config rides the same pad and flows whatever a seek is doing).
    frames: Vec<(Vec<u8>, FrameTiming, bool)>,
    /// Stream time a mid-file landing anchored at, in the batch that anchored it.
    /// The caller compares it against the seek target.
    resumed_at: Option<u64>,
    // summed durations of the first audio page's packets, in the batch that carries them
    first_page_ns: Option<u64>,
}

impl StreamReady {
    fn first_time_ns(&self) -> Option<u64> {
        let mut timed = self.frames.iter().filter(|(_, _, config)| !config);
        timed.next().map(|(_, timing, _)| timing.pts_ns)
    }
}

/// The per-logical-bitstream half of the demux elements: caps announcement,
/// in-band codec-config forwarding, and packet timing for each of the three
/// mappings. [`OggDemux`] owns one for its selected stream, [`OggDemuxN`] one
/// per output port, so this mapping logic is written once.
#[derive(Debug, Default)]
struct StreamEmitter {
    /// Last caps announced, so an unchanged refinement is not re-emitted.
    last_caps: Option<Caps>,
    // whether the first page placed the stream, which can start after the others
    is_placed: bool,
    // a chained stream plays on from the one before it, wherever its granule positions start
    granule_origin: u64,
    /// Running count of decoded samples (per channel; 48 kHz incl. pre-skip for
    /// Opus, the header rate otherwise) over the audio packets seen so far and
    /// the gaps the granule positions name between them.
    /// Compared against the end-of-stream granule position to trim the encoder
    /// padding off the final packet(s).
    decoded_samples: u64,
    /// Whether the in-band codec header (`OpusHead` / the native `fLaC`
    /// STREAMINFO / the three Vorbis headers) was forwarded to the decoder.
    /// Reset on a flush so the re-read stream re-sends it.
    head_forwarded: bool,
    /// Vorbis packet-duration tables, parsed from the ident + setup
    /// headers once both land. `None` until then / for other codecs / when the
    /// setup scan fails (packets then ride untimed and untrimmed).
    vorbis: Option<crate::ogg::VorbisTiming>,
    /// The previous Vorbis audio packet's block size (`None` before the first,
    /// whose window has no predecessor: it primes the overlap and decodes to
    /// nothing, counting `blocksize / 2` on the timeline).
    prev_blocksize: Option<u32>,
    /// Vorbis timeline anchor: the excess of the natural packet
    /// durations over the first audio page's granule position, clipped off the
    /// front of the emitted timeline (initial encoder priming). `Some(0)` when
    /// the first page is the EOS page (an end clamp, not an anchor).
    anchor_offset: Option<u64>,
    /// The chain (physical stream) this timing state belongs to. A chained
    /// file's next chain restarts the state on top of `chain_offset_ns`.
    chain: u32,
    /// Where the current chain starts on the output timeline (ns): the summed
    /// playable duration of the chains before it.
    chain_offset_ns: u64,
    /// Playable end reached in the current chain (ns, on its own timeline): the
    /// end-granule-clamped decode position, less the Opus pre-skip the decoder
    /// discards. Fixes where the next chain starts.
    playable_end_ns: u64,
    /// Timeline position (ns) after the last packet emitted, the time axis of
    /// the proportional seek guess.
    position_ns: u64,
    /// Waiting for a mid-file landing's granule anchor: packets are not
    /// timed from the file start any more, so nothing is emitted until the
    /// landing's first granule-bearing page says where it is.
    awaiting_anchor: bool,
    // counted against the first audio page's packet count to find where that page ends
    audio_packets_stepped: u64,
    // VP8 frames with the show_frame bit set, or Theora packets, so far in this chain
    shown_frames: u64,
}

impl StreamEmitter {
    /// Drop the timing state for a discontinuity (a `Flush` / seek), which the
    /// re-read stream re-establishes from its first page. The caps are unchanged
    /// (same file), so `last_caps` is kept (no redundant `CapsChanged`).
    fn reset(&mut self) {
        let caps = self.last_caps.take();
        *self = Self::default();
        self.last_caps = caps;
    }

    /// The chain (physical stream) this emitter is timing.
    fn chain(&self) -> u32 {
        self.chain
    }

    /// Timeline position (ns) after the last packet emitted.
    fn position_ns(&self) -> u64 {
        self.position_ns
    }

    /// Whether a mid-file landing is still waiting for its granule anchor.
    fn awaiting_anchor(&self) -> bool {
        self.awaiting_anchor
    }

    /// Whether this emitter can time packets from a mid-file landing.
    /// Vorbis also needs its block-size tables and the priming anchor, both
    /// learned from the start of the stream the landing skips past.
    fn can_resume(&self, codec: OggCodec) -> bool {
        match codec {
            OggCodec::Vorbis => self.vorbis.is_some() && self.anchor_offset.is_some(),
            // timed by counting frames from the start of the stream
            OggCodec::Vp8 | OggCodec::Theora => false,
            _ => true,
        }
    }

    /// Arm a mid-file landing: the position state is re-established from
    /// the landing's page granule, while the caps, the codec headers to re-send,
    /// the Vorbis tables and the priming anchor carry over (same stream, same
    /// file).
    fn begin_resume(&mut self) {
        self.decoded_samples = 0;
        self.position_ns = 0;
        self.head_forwarded = false;
        self.prev_blocksize = None;
        self.awaiting_anchor = true;
        self.audio_packets_stepped = 0;
    }

    /// Rebase onto a chained physical stream: the previous chain's
    /// playable end becomes the new chain's zero and the per-chain timing state
    /// restarts. The returned segment carries that offset as both `start` (the
    /// new chain's earliest stream timestamp) and `base` (its running time), so
    /// running time stays continuous while stream time restarts at zero. The
    /// caps are kept, so an identically-parameterized chain re-announces
    /// nothing.
    fn begin_chain(&mut self, chain: u32) -> Segment {
        let offset = self.chain_offset_ns.saturating_add(self.playable_end_ns);
        let caps = self.last_caps.take();
        *self = Self {
            last_caps: caps,
            chain,
            chain_offset_ns: offset,
            ..Self::default()
        };
        Segment {
            start: offset,
            base: offset,
            position: offset,
            ..Segment::new()
        }
    }

    /// Turn this batch of `packets` from `stream` into the caps + frames to
    /// forward.
    fn step(&mut self, stream: &OggLogicalStream, packets: Vec<OggPacket>) -> StreamReady {
        let mut ready = StreamReady::default();
        let Some(info) = stream.info() else {
            return ready;
        };
        if stream.chain() != self.chain {
            ready.segment = Some(self.begin_chain(stream.chain()));
        }
        let codec = info.codec;
        // Mid-file landing (M862): the granule position of the page the parser
        // resumed on is the decode position the packets after it start from, so
        // the timeline continues exactly where a scan from the file start would
        // have it. Nothing is emitted before that anchor lands.
        if self.awaiting_anchor {
            let Some((granule, prev)) = stream.resume_anchor() else {
                return ready;
            };
            let at = samples_to_ns(granule, timeline_rate(info));
            // The Vorbis timeline is the natural decode count less the initial
            // priming the anchor clips off the front, so add it back to get the
            // count the granule stands for.
            self.decoded_samples = granule.saturating_add(self.anchor_offset.unwrap_or(0));
            self.is_placed = true;
            self.position_ns = at.saturating_add(self.chain_offset_ns);
            // The first emitted packet laps against the packet the anchor page
            // ended on.
            self.prev_blocksize = self.vorbis.as_ref().and_then(|t| t.packet_blocksize(prev));
            self.awaiting_anchor = false;
            ready.resumed_at = Some(self.position_ns);
        }
        if let Some(caps) = concrete_caps(stream) {
            if self.last_caps.as_ref() != Some(&caps) {
                self.last_caps = Some(caps.clone());
                ready.caps = Some(caps);
            }
        }
        // Forward the codec config in-band once, before the first audio packet.
        // Codec config, not audio, so the decoder consumes it without emitting
        // PCM.
        if !self.head_forwarded && !packets.is_empty() {
            let heads = in_band_headers(codec, stream);
            if !heads.is_empty() {
                self.head_forwarded = true;
                ready
                    .frames
                    .extend(heads.into_iter().map(|h| (h, FrameTiming::default(), true)));
            }
        }
        if codec == OggCodec::Vp8 {
            self.step_vp8(stream, packets, &mut ready);
            return ready;
        }
        if codec == OggCodec::Theora {
            self.step_theora(stream, packets, &mut ready);
            return ready;
        }
        // Vorbis timing tables (M778): parse once ident + setup have landed.
        if codec == OggCodec::Vorbis && self.vorbis.is_none() {
            if let (Some(h), Some(s)) = (stream.head_header(), stream.setup_header()) {
                self.vorbis = crate::ogg::VorbisTiming::parse(h, s);
            }
        }
        // Total decodable samples (incl. pre-skip); the tail beyond it is padding.
        let end_granule = stream
            .end_granule()
            .map(|end| end.saturating_sub(self.granule_origin));
        let spans: Vec<u64> = packets
            .iter()
            .map(|packet| self.packet_samples(codec, &packet.data))
            .collect();
        // Vorbis timeline anchor (M778): the first audio page's granule names
        // the timeline position after its last packet, so the excess of the
        // natural durations over it is initial priming, clipped off the front
        // (ffmpeg anchors the same way, as a negative first pts).
        if codec == OggCodec::Vorbis && self.anchor_offset.is_none() && self.vorbis.is_some() {
            if let Some((gp, count, eos)) = stream.first_data_granule() {
                // the first packet counts half its block and decodes to nothing
                let priming = spans.first().copied().unwrap_or(0);
                let natural: u64 = spans.iter().take(count as usize).sum();
                self.anchor_offset = if self.decoded_samples > 0 {
                    // Already streaming (a headerless mid-join): no anchor.
                    Some(0)
                } else if eos || gp >= natural.saturating_sub(priming) {
                    // An end of stream page ends early for the padding, and a
                    // stream that starts late ends its first page later.
                    Some(priming)
                } else {
                    Some(natural.saturating_sub(gp))
                };
            }
        }
        let clipped = self.anchor_offset.unwrap_or(0);
        let ends = packets.iter().map(|packet| {
            // a Vorbis stream whose setup scan failed has no durations to place
            let granule = packet
                .page_granule
                .filter(|_| codec != OggCodec::Vorbis || self.vorbis.is_some())?;
            granule.checked_add(clipped)
        });
        let ends = ends.collect();
        let rounding = u64::from(timeline_rate(info) / MILLISECONDS_PER_SECOND);
        let starts = self.packet_starts(self.decoded_samples, &spans, ends, rounding);
        let first_page_packets = stream
            .first_data_granule()
            .filter(|_| self.audio_packets_stepped == 0)
            .map(|(_, count, _)| count as usize);
        let mut first_page_ns = 0u64;
        self.audio_packets_stepped = self
            .audio_packets_stepped
            .saturating_add(packets.len() as u64);
        for (index, packet) in packets.into_iter().enumerate() {
            let pkt_samples = spans[index];
            self.decoded_samples = starts[index].saturating_add(pkt_samples);
            // Anchored timeline position (M778): the Vorbis initial-priming
            // offset is clipped off the front; Opus / FLAC anchor at zero.
            let anchored_before = starts[index].saturating_sub(clipped);
            let anchored_after = self.decoded_samples.saturating_sub(clipped);
            // End-of-stream trim (Opus + Vorbis; FLAC carries no padding
            // convention): keep only the samples up to the final granule
            // position. A packet wholly past it is pure padding, so drop it; a
            // straddling packet is kept but marked short via `duration_ns`,
            // which the decoder honors. Without a known end granule keep the
            // packet whole.
            let span = anchored_after.saturating_sub(anchored_before);
            let keep = match end_granule {
                Some(gp) if matches!(codec, OggCodec::Opus | OggCodec::Vorbis) => {
                    gp.saturating_sub(anchored_before).min(span)
                }
                _ => span,
            };
            // Sample-accurate at the header rate (per-packet rounding would
            // drift at non-48 kHz rates).
            let ns = |samples: u64| samples_to_ns(samples, timeline_rate(info));
            let pts_ns = ns(anchored_before);
            let duration_ns = ns(anchored_before.saturating_add(keep)).saturating_sub(pts_ns);
            // Where this chain's playable content ends on its own timeline: the
            // clamped decode position, less the pre-skip the decoder discards.
            // The next chain of a chained file starts there (M827).
            let playable = anchored_before
                .saturating_add(keep)
                .saturating_sub(u64::from(info.pre_skip));
            self.playable_end_ns = ns(playable);
            // Chained physical streams share the output pad, so each chain's
            // timeline rides on the summed playable duration before it.
            let pts_ns = pts_ns.saturating_add(self.chain_offset_ns);
            // Drop a timed packet wholly past the end granule (Opus padding /
            // Vorbis tail). A head-clipped packet (anchored position still 0,
            // e.g. the Vorbis priming packet) and an untimed one (pkt_samples
            // 0: a Vorbis stream whose setup scan failed) always flow, since
            // the decoder needs them to prime its window.
            if keep == 0 && anchored_before > 0 && pkt_samples > 0 {
                continue;
            }
            self.position_ns = pts_ns.saturating_add(duration_ns);
            if first_page_packets.is_some_and(|count| index < count) {
                first_page_ns = first_page_ns.saturating_add(duration_ns);
            }
            ready.frames.push((
                packet.data,
                FrameTiming {
                    pts_ns,
                    dts_ns: pts_ns,
                    duration_ns,
                    ..FrameTiming::default()
                },
                false,
            ));
        }
        ready.first_page_ns = first_page_packets.map(|_| first_page_ns);
        ready
    }

    fn packet_samples(&mut self, codec: OggCodec, packet: &[u8]) -> u64 {
        match codec {
            // Each Ogg-FLAC audio packet is one whole frame; its header
            // carries the block size.
            OggCodec::Flac => crate::flacparse::parse_frame_header(packet)
                .map_or(0, |header| u64::from(header.block_size)),
            OggCodec::Opus => opus_packet_samples(packet) as u64,
            // Vorbis (M778): the lapped `(prev + cur) / 4` from the mode
            // tables (the stream's first packet gets its nominal `bs / 2`
            // while decoding to nothing; the anchor clips it off the front).
            OggCodec::Vorbis => {
                let timing = self.vorbis.as_ref();
                let Some(current) = timing.and_then(|t| t.packet_blocksize(packet)) else {
                    return 0;
                };
                let previous = self.prev_blocksize.replace(current).unwrap_or(current);
                u64::from((previous + current) / 4)
            }
            _ => 0,
        }
    }

    // one frame per packet, timed by the count of shown frames before it, so an invisible (altref) frame takes no time
    fn step_vp8(
        &mut self,
        stream: &OggLogicalStream,
        packets: Vec<OggPacket>,
        ready: &mut StreamReady,
    ) {
        const INTERFRAME_BIT: u8 = 0x01;
        let Some(vp8) = stream.head_header().and_then(parse_vp8_stream_info) else {
            return;
        };
        let frames_to_ns = |frames: u64| {
            video_frames_to_ns(frames, vp8.framerate_numerator, vp8.framerate_denominator)
        };
        let spans = packets
            .iter()
            .map(|packet| u64::from(vp8_shows_frame(&packet.data)));
        let starts = self.video_starts(&packets, &spans.collect::<Vec<_>>(), vp8_granule_frame_end);
        for (packet, shown_before) in packets.into_iter().zip(starts) {
            let packet = packet.data;
            // the parser drops empty packets
            let frame_tag = packet[0];
            self.shown_frames = shown_before.saturating_add(u64::from(vp8_shows_frame(&packet)));
            let start_ns = frames_to_ns(shown_before);
            let duration_ns = frames_to_ns(self.shown_frames).saturating_sub(start_ns);
            let pts_ns = start_ns.saturating_add(self.chain_offset_ns);
            self.playable_end_ns = start_ns.saturating_add(duration_ns);
            self.position_ns = pts_ns.saturating_add(duration_ns);
            ready.frames.push((
                packet,
                FrameTiming {
                    pts_ns,
                    dts_ns: pts_ns,
                    duration_ns,
                    keyframe: frame_tag & INTERFRAME_BIT == 0,
                    ..FrameTiming::default()
                },
                false,
            ));
        }
    }

    fn video_starts(
        &mut self,
        packets: &[OggPacket],
        spans: &[u64],
        frame_end: impl Fn(u64) -> Option<u64>,
    ) -> Vec<u64> {
        let ends = packets
            .iter()
            .map(|packet| packet.page_granule.and_then(&frame_end));
        self.packet_starts(self.shown_frames, spans, ends.collect(), 0)
    }

    // Where each packet starts, in the units of `spans`. `ends` has the end a page's granule position names for the last packet on it.
    fn packet_starts(
        &mut self,
        mut position: u64,
        spans: &[u64],
        ends: Vec<Option<u64>>,
        // muxers fed from a container with millisecond times round a granule position by up to one
        rounding: u64,
    ) -> Vec<u64> {
        let gap_before = |position: u64, spans: &[u64], end: u64| {
            let counted_end = spans
                .iter()
                .fold(position, |at, span| at.saturating_add(*span));
            let gap = end.saturating_sub(counted_end);
            Some(gap).filter(|gap| *gap > rounding).unwrap_or(0)
        };
        let first_page = ends
            .iter()
            .enumerate()
            .find_map(|(last, end)| Some((last, (*end)?)));
        if let Some((last, end)) = first_page.filter(|_| !self.is_placed) {
            let late = gap_before(position, &spans[..=last], end);
            match self.chain {
                0 => position = position.saturating_add(late),
                _ => self.granule_origin = late,
            }
        }
        self.is_placed |= !spans.is_empty();
        let mut starts = Vec::with_capacity(spans.len());
        for (index, (span, end)) in spans.iter().zip(ends).enumerate() {
            // gst's oggdemux puts a gap ahead of the last packet of the page that names it too
            if let Some(end) = end {
                let end = end.saturating_sub(self.granule_origin);
                position =
                    position.saturating_add(gap_before(position, &spans[index..=index], end));
            }
            starts.push(position);
            position = position.saturating_add(*span);
        }
        starts
    }

    // an empty packet repeats the last frame, so it takes its time but has nothing to decode
    fn step_theora(
        &mut self,
        stream: &OggLogicalStream,
        packets: Vec<OggPacket>,
        ready: &mut StreamReady,
    ) {
        let Some(header) = stream.head_header() else {
            return;
        };
        let Some(theora) = parse_theora_identification(header) else {
            return;
        };
        let frames_to_ns = |frames: u64| {
            video_frames_to_ns(
                frames,
                theora.framerate_numerator,
                theora.framerate_denominator,
            )
        };
        let spans = alloc::vec![1; packets.len()];
        let frame_end = |granule: u64| theora_granule_frame_end(header, granule);
        let starts = self.video_starts(&packets, &spans, frame_end);
        for (packet, shown_before) in packets.into_iter().zip(starts) {
            let packet = packet.data;
            let start_ns = frames_to_ns(shown_before);
            self.shown_frames = shown_before.saturating_add(1);
            let duration_ns = frames_to_ns(self.shown_frames).saturating_sub(start_ns);
            let pts_ns = start_ns.saturating_add(self.chain_offset_ns);
            self.playable_end_ns = start_ns.saturating_add(duration_ns);
            self.position_ns = pts_ns.saturating_add(duration_ns);
            if packet.is_empty() {
                continue;
            }
            let keyframe = theora_keyframe(&packet);
            ready.frames.push((
                packet,
                FrameTiming {
                    pts_ns,
                    dts_ns: pts_ns,
                    duration_ns,
                    keyframe,
                    ..FrameTiming::default()
                },
                false,
            ));
        }
    }
}

/// The concrete caps of a parsed stream, or `None` for a codec with no g2g
/// mapping / before the identification header lands.
pub(crate) fn concrete_caps(stream: &OggLogicalStream) -> Option<Caps> {
    let info = stream.info()?;
    if info.codec == OggCodec::Theora {
        let theora = parse_theora_identification(stream.head_header()?)?;
        return Some(Caps::CompressedVideo {
            codec: VideoCodec::Theora,
            width: Dim::Fixed(theora.picture_width),
            height: Dim::Fixed(theora.picture_height),
            framerate: framerate_within_placeholder(framerate_q16_from_fraction(
                theora.framerate_numerator,
                theora.framerate_denominator,
            )),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        });
    }
    if info.codec == OggCodec::Vp8 {
        let vp8 = parse_vp8_stream_info(stream.head_header()?)?;
        return Some(Caps::CompressedVideo {
            codec: VideoCodec::Vp8,
            width: Dim::Fixed(u32::from(vp8.width)),
            height: Dim::Fixed(u32::from(vp8.height)),
            framerate: framerate_within_placeholder(framerate_q16_from_fraction(
                vp8.framerate_numerator,
                vp8.framerate_denominator,
            )),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        });
    }
    if info.sample_rate == 0 {
        return None;
    }
    Some(Caps::Audio {
        format: match info.codec {
            OggCodec::Opus => AudioFormat::Opus,
            OggCodec::Flac => AudioFormat::Flac,
            OggCodec::Vorbis => AudioFormat::Vorbis,
            _ => return None,
        },
        channels: info.channels.max(1),
        sample_rate: info.sample_rate,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    })
}

/// The codec config to forward in-band ahead of the audio packets: `OpusHead`
/// as-is (the decoder reads its pre-skip from it); for FLAC the native `fLaC`
/// STREAMINFO the mapping's first packet embeds at offset 9, with the
/// last-metadata-block flag set so the standalone header terminates (`detect()`
/// already validated the layout); for Vorbis all three headers (ident / comment
/// / setup, each with its unambiguous `\x0Nvorbis` prefix; the decoder needs
/// ident + setup). Empty until the headers have parsed.
fn in_band_headers(codec: OggCodec, stream: &OggLogicalStream) -> Vec<Vec<u8>> {
    let mut heads: Vec<Vec<u8>> = Vec::new();
    match codec {
        OggCodec::Vorbis | OggCodec::Theora => {
            if let (Some(h), Some(c), Some(s)) = (
                stream.head_header(),
                stream.comment_header(),
                stream.setup_header(),
            ) {
                heads.extend([h.to_vec(), c.to_vec(), s.to_vec()]);
            }
        }
        OggCodec::Flac => {
            if let Some(head) = stream.head_header() {
                let mut native = head[9..].to_vec();
                native[4] |= 0x80;
                heads.push(native);
            }
        }
        // the stream-info header is container framing a VP8 decoder does not read
        OggCodec::Vp8 => {}
        _ => {
            if let Some(head) = stream.head_header() {
                heads.push(head.to_vec());
            }
        }
    }
    heads
}

impl AsyncElement for OggDemux {
    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.seek.with(app, upstream);
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Ogg demuxer",
            "Codec/Demuxer",
            "Demuxes an Ogg bitstream into its logical streams",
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

    // with no selection the consumer picks the kind, and the file's first stream of it fills the pad
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let selection = self.selection;
        CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| match input {
            Caps::ByteStream {
                encoding: ByteStreamEncoding::Ogg,
            } => match selection {
                Some(codec) => CapsSet::one(Self::output_caps(codec)),
                None => CapsSet::from_alternatives(
                    READABLE_CODECS.into_iter().map(Self::output_caps).collect(),
                ),
            },
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_output(&mut self, output_caps: &Caps) -> Result<(), G2gError> {
        self.output_kind = match output_caps {
            Caps::CompressedVideo { .. } => PadKind::Video,
            _ => PadKind::Audio,
        };
        Ok(())
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if !matches!(
            absolute_caps,
            Caps::ByteStream {
                encoding: ByteStreamEncoding::Ogg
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
            // M362: a pending app seek triggers an upstream byte-seek; until its
            // `Flush` returns, drop input so no stale pre-seek packets are emitted.
            self.seek.hold_at_segment_end().await;
            self.poll_seek();
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.guess.note_read(slice.len());
                    self.demux.push_data(slice);
                    self.emit_ready(out).await?;
                    let awaiting_anchor = self.emitter.awaiting_anchor();
                    if self
                        .guess
                        .landing_lost(&self.seek, &self.demux, awaiting_anchor)
                    {
                        self.guess.reseek(&mut self.seek, None);
                    } else {
                        let time_ns = self.emitter.position_ns();
                        self.guess.note_anchor(&self.seek, &self.demux, time_ns);
                    }
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => self.process(PipelinePacket::Eos, out).await?,
                // The upstream byte-seek's flush: re-sync from the repositioned
                // stream. A mid-file landing keeps what is known about the
                // bitstream (M862); a re-scan from the start resets outright.
                // Forward it downstream unless the seek was non-flushing.
                PipelinePacket::Flush => {
                    let ours = self.seek.dropping_input();
                    let forward = self.seek.on_flush();
                    self.guess.on_flush(ours);
                    if ours && self.seek.keeps_state() {
                        self.demux.resume_mid_stream();
                        self.emitter.begin_resume();
                    } else {
                        self.reset_parser();
                    }
                    if forward {
                        out.push(PipelinePacket::Flush).await?;
                    }
                }
                PipelinePacket::Eos => {
                    if self
                        .seek
                        .eos_before_flush(self.seek.dropping_input())
                        .await?
                    {
                        return Ok(());
                    }
                    // Emit any final packets; the runner's transform arm forwards EOS.
                    self.emit_ready(out).await?;
                    let last = self.seek.admit_end(0);
                    self.send_admitted(last, out).await?;
                    if self.seek.takes_seeks_after_end() {
                        out.push(PipelinePacket::Eos).await?;
                        self.seek.wait_for_seek_or_shutdown().await;
                        self.poll_seek();
                    }
                }
                PipelinePacket::CapsChanged(_) => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        OGGDEMUX_PROPS
    }

    fn set_instance_name(&mut self, name: alloc::string::String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: alloc::string::String) {
        self.log_name.set_category(category);
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "stream" => {
                self.selection = match value.as_str().ok_or(PropError::Type)? {
                    "auto" => None,
                    "opus" => Some(OggCodec::Opus),
                    "flac" => Some(OggCodec::Flac),
                    "vorbis" => Some(OggCodec::Vorbis),
                    "vp8" => Some(OggCodec::Vp8),
                    "theora" => Some(OggCodec::Theora),
                    _ => return Err(PropError::Value),
                };
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "stream" => Some(PropValue::Str(
                match self.selection {
                    None => "auto",
                    Some(OggCodec::Flac) => "flac",
                    Some(OggCodec::Vorbis) => "vorbis",
                    Some(OggCodec::Vp8) => "vp8",
                    Some(OggCodec::Theora) => "theora",
                    Some(OggCodec::Opus | OggCodec::Other) => "opus",
                }
                .into(),
            )),
            _ => None,
        }
    }
}

/// Log identity. Category is the short type name (what the runner derives
/// for the instance name, so one `G2G_DEBUG` entry filters both).
impl LogSource for OggDemux {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

/// `OggDemux`'s settable properties.
static OGGDEMUX_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "stream",
    PropKind::Str,
    "logical stream to emit: auto (the file's first stream of the consumer's kind) | opus | flac | vorbis | vp8 | theora",
)
.with_default("auto")];

// every mapping the single-output demuxer emits, the audio ones first
const READABLE_CODECS: [OggCodec; 5] = [
    OggCodec::Opus,
    OggCodec::Vorbis,
    OggCodec::Flac,
    OggCodec::Vp8,
    OggCodec::Theora,
];

fn is_video_codec(codec: OggCodec) -> bool {
    matches!(codec, OggCodec::Vp8 | OggCodec::Theora)
}

/// The published stream id of the bitstream in slot `slot`. Positional,
/// matching the output-port order of [`OggDemuxN`].
fn stream_id(slot: usize) -> alloc::string::String {
    alloc::format!("ogg-stream-{slot}")
}

/// One output port of [`OggDemuxN`]: which logical bitstream it carries and the
/// codec that types it at negotiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OggPort {
    /// Slot of the logical bitstream within its physical stream, in
    /// beginning-of-stream order. A chained file's next chain continues on the
    /// same port through the same slot.
    pub stream: usize,
    /// Expected codec, from the file probe. The port's runtime `CapsChanged`
    /// carries the concrete channels / rate.
    pub codec: OggCodec,
}

impl OggPort {
    pub fn new(stream: usize, codec: OggCodec) -> Self {
        Self { stream, codec }
    }
}

/// Multi-output Ogg demuxer: one grouped Ogg byte stream in, N audio
/// elementary streams out, one per output port. The multi-output counterpart of
/// [`OggDemux`] (which forwards a single selected stream); the read-side analog
/// of [`crate::oggmuxn::OggMuxN`].
///
/// A [`MultiOutputElement`] driven by
/// `run_source_fanout`. Routing is
/// **positional**: each [`OggPort`] names the slot of the logical bitstream it
/// carries, in beginning-of-stream order. Ogg groups streams rather than typing
/// them, and a file with two streams of the same codec is ordinary, so there is
/// no codec-keyed selection to route by; a port's codec is only the
/// negotiation-time expectation from the file probe, which its runtime
/// `CapsChanged` then refines. A stream no port names is drained and dropped.
///
/// A chained file continues each port with the same slot of the next
/// physical stream, on the rebased timeline [`OggDemux`] documents, and
/// re-announces the collection and tags per chain.
///
/// The container's per-stream metadata posts as
/// [`BusMessage::StreamTag`] under the same ids as the announced
/// [`StreamCollection`](BusMessage::StreamCollection).
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::ogg::OggCodec;
/// use g2g_plugins::oggdemux::{OggDemuxN, OggPort};
///
/// let demux = OggDemuxN::new(vec![
///     OggPort::new(0, OggCodec::Opus),
///     OggPort::new(1, OggCodec::Vorbis),
/// ]);
/// ```
#[derive(Debug)]
pub struct OggDemuxN {
    demux: OggDemuxer,
    /// The logical bitstream each output port carries, in port order.
    ports: Vec<OggPort>,
    /// Caps, in-band config and packet timing per port.
    emitters: Vec<StreamEmitter>,
    bus: Option<BusHandle>,
    /// The chain whose `StreamCollection` has been announced, so each physical
    /// stream's collection posts once.
    collection_posted: Option<u32>,
    /// The chain whose tags `tags_posted` tracks.
    tags_chain: Option<u32>,
    /// Whether the tags of the bitstream in each slot of that chain have been
    /// posted.
    tags_posted: Vec<bool>,
    held_tags: HeldTags,
    emitted: u64,
    // a page's packets emit only once the whole page has parsed
    held_page_ns: Vec<Option<u64>>,
    // the first chain opens with it, a later chain with a segment of its own
    segment: SharedSegment,
    // the runner's segment starts at 0, so a stream that does too sends none
    starts_late: Option<bool>,
    opening: OpeningUnits<OggUnit>,
    held_until_anchored: Vec<OggUnit>,
    seek: DemuxSeek<OggUnit>,
    guess: OggSeekGuess,
    tail: TailRead,
    // each logical stream's last granule, read from the tail of the file
    last_granules: Vec<(u32, u64)>,
    // until the first unit shows where the stream starts, which the duration counts from
    audio_end_ns: Option<u64>,
    duration_ns: Option<u64>,
}

#[derive(Debug)]
struct OggUnit {
    port: usize,
    chain: u32,
    payload: Vec<u8>,
    timing: FrameTiming,
    // the time of the first packet it goes ahead of, for config
    opens_at_ns: u64,
    // the decoder needs the in-band codec config whatever the seek target
    config: bool,
}

impl SeekUnit for OggUnit {
    fn duration_ns(&self) -> u64 {
        self.timing.duration_ns
    }
}

fn video_frames_to_ns(frames: u64, numerator: u32, denominator: u32) -> u64 {
    ticks_to_ns(frames.saturating_mul(u64::from(denominator)), numerator)
}

fn video_duration_ns(stream: &OggLogicalStream, last: u64) -> Option<u64> {
    let (first, frames_through_first, _) = stream.first_data_granule()?;
    if first > i64::MAX as u64 || last > i64::MAX as u64 {
        return None;
    }
    let header = stream.head_header()?;
    let (first_end, last_end, numerator, denominator) = match stream.info()?.codec {
        OggCodec::Theora => {
            let info = parse_theora_identification(header)?;
            (
                theora_granule_frame_end(header, first)?,
                theora_granule_frame_end(header, last)?,
                info.framerate_numerator,
                info.framerate_denominator,
            )
        }
        OggCodec::Vp8 => {
            let info = parse_vp8_stream_info(header)?;
            (
                vp8_granule_frame_end(first)?,
                vp8_granule_frame_end(last)?,
                info.framerate_numerator,
                info.framerate_denominator,
            )
        }
        _ => return None,
    };
    let frames = last_end
        .checked_sub(first_end)?
        .checked_add(u64::from(frames_through_first))?;
    let duration = video_frames_to_ns(frames, numerator, denominator);
    (duration != u64::MAX).then_some(duration)
}

fn has_audio(demux: &OggDemuxer) -> bool {
    demux.streams().iter().any(|stream| {
        stream.info().is_some_and(|info| {
            matches!(
                info.codec,
                OggCodec::Opus | OggCodec::Vorbis | OggCodec::Flac
            )
        })
    })
}

fn longest_video_duration_ns(demux: &OggDemuxer, last_granules: &[(u32, u64)]) -> Option<u64> {
    demux
        .streams()
        .iter()
        .filter_map(|stream| {
            let (_, last) = last_granules
                .iter()
                .find(|(serial, _)| *serial == stream.serial())?;
            video_duration_ns(stream, *last)
        })
        .max()
}

// the end of the longest audio stream, from its last granule, as gst's oggdemux and ffmpeg read it
fn audio_end_ns(demux: &OggDemuxer, last_granules: &[(u32, u64)]) -> Option<u64> {
    demux
        .streams()
        .iter()
        .filter_map(|stream| {
            let info = stream.info().filter(|info| !is_video_codec(info.codec))?;
            let (_, granule) = last_granules
                .iter()
                .find(|(serial, _)| *serial == stream.serial())?;
            match info.codec {
                OggCodec::Opus => Some(samples_to_ns(
                    granule.saturating_sub(u64::from(info.pre_skip)),
                    OPUS_RATE_HZ,
                )),
                _ if info.sample_rate > 0 => Some(samples_to_ns(*granule, info.sample_rate)),
                _ => None,
            }
        })
        .max()
}

// twice ffmpeg's default page duration
const MAX_HELD_PAGE_NS: u64 = 2_000_000_000;

impl OggDemuxN {
    /// A demuxer with one output port per entry of `ports`. Panics if `ports` is
    /// empty (a fan-out needs a port).
    pub fn new(ports: Vec<OggPort>) -> Self {
        assert!(
            !ports.is_empty(),
            "OggDemuxN needs at least one output port"
        );
        let emitters = (0..ports.len()).map(|_| StreamEmitter::default()).collect();
        let held_page_ns = alloc::vec![None; ports.len()];
        let held_tags = HeldTags::new(ports.len());
        let mut seek = DemuxSeek::for_ports(ports.len());
        for (index, port) in ports.iter().enumerate() {
            seek.set_preroll_ns(
                index,
                decoder_preroll_ns(&OggDemux::output_caps(port.codec)),
            );
        }
        let segment = SharedSegment::new(ports.len());
        Self {
            demux: OggDemuxer::new(),
            ports,
            emitters,
            bus: None,
            collection_posted: None,
            tags_chain: None,
            tags_posted: Vec::new(),
            held_tags,
            emitted: 0,
            held_page_ns,
            segment,
            starts_late: None,
            opening: OpeningUnits::default(),
            held_until_anchored: Vec::new(),
            seek,
            tail: TailRead::default(),
            last_granules: Vec::new(),
            audio_end_ns: None,
            duration_ns: None,
            guess: OggSeekGuess::default(),
        }
    }

    /// Attach the pipeline bus so the file's `StreamCollection` and per-stream
    /// VorbisComment tags post once parsed.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    async fn send_opening(
        &mut self,
        units: Vec<OggUnit>,
        ended: bool,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        let ports: Vec<u64> = (0..self.ports.len() as u64).collect();
        let place = |unit: &OggUnit| UnitPlace {
            track: Some(unit.port as u64),
            pts_ns: unit.timing.pts_ns,
            dts_ns: unit.timing.dts_ns,
        };
        let places = units.iter().filter(|unit| !unit.config).map(place);
        let places = places.collect();
        let units = self.opening.pass(units, &ports, places, ended);
        // the streams of one read follow each other, and a seek counts from the earliest
        for unit in units.iter().filter(|unit| !unit.config) {
            let slot = self.ports[unit.port].stream;
            self.seek.note_track_unit(slot as u64, unit.timing.pts_ns);
        }
        for unit in units {
            self.send(unit, out).await?;
        }
        if let Some(start_ns) = self.seek.stream_start_ns() {
            if let Some(end_ns) = self.audio_end_ns.take() {
                self.duration_ns = Some(end_ns.saturating_sub(start_ns));
                self.seek.set_duration(self.duration_ns);
            }
        }
        Ok(())
    }

    async fn send(&mut self, unit: OggUnit, out: &mut dyn MultiOutputSink) -> Result<(), G2gError> {
        let port = unit.port;
        let video = is_video_codec(self.ports[port].codec);
        let admitted = if unit.config {
            Admitted::emit(unit)
        } else {
            let resync_point = unit.timing.keyframe || !video;
            self.seek
                .admit(port, unit.timing.pts_ns, resync_point, unit)
        };
        self.send_admitted(port, admitted, out).await
    }

    async fn send_admitted(
        &mut self,
        port: usize,
        admitted: Admitted<OggUnit>,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        if let Some(seek_segment) = admitted.segment {
            self.segment.restart_at(seek_segment);
            for port in 0..self.ports.len() {
                self.segment
                    .send_before_unit(port, seek_segment.start, None, 0, out)
                    .await?;
            }
        }
        for unit in admitted {
            let start_ns = self.opening.segment_start_ns(unit.opens_at_ns);
            let starts_late = *self.starts_late.get_or_insert(start_ns > 0);
            if unit.chain == 0 && starts_late && !self.seek.is_seeking() {
                let pts_ns = unit.opens_at_ns;
                self.segment
                    .send_before_unit(port, start_ns, Some(pts_ns), 0, out)
                    .await?;
            }
            self.held_tags.send(port, out).await?;
            let frame = Frame::from_system_bytes(unit.payload, unit.timing, self.emitted);
            self.emitted += 1;
            out.push_to(port, PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }

    fn resumable(&self) -> bool {
        let first_chain = self.demux.streams().iter().filter(|s| s.chain() == 0);
        let port_resumes = |port: &OggPort, emitter: &StreamEmitter| {
            let Some(stream) = first_chain.clone().find(|s| s.slot() == port.stream) else {
                return false;
            };
            let Some(codec) = stream.info().map(|info| info.codec) else {
                return false;
            };
            !in_band_headers(codec, stream).is_empty() && emitter.can_resume(codec)
        };
        self.demux.chain() == 0
            && self
                .ports
                .iter()
                .zip(&self.emitters)
                .all(|(port, emitter)| port_resumes(port, emitter))
    }

    fn poll_seek(&mut self) {
        let resumable = self.resumable();
        self.guess
            .poll(&mut self.seek, self.demux.chain(), resumable);
    }

    /// Number of output ports.
    pub fn port_count(&self) -> usize {
        self.ports.len()
    }

    /// Count of frames forwarded across all ports.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    /// Announce the chain's logical bitstreams as a
    /// [`BusMessage::StreamCollection`], once its beginning-of-stream block has
    /// parsed (so the list is complete). Lists all of them, not just the ported
    /// ones; a chained file announces one collection per physical stream, under
    /// the id `ogg-<chain>`.
    fn post_stream_collection(&mut self) {
        let chain = self.demux.chain();
        if self.collection_posted == Some(chain) || !self.demux.grouping_done() {
            return;
        }
        let streams: Vec<Stream> = self
            .demux
            .streams()
            .iter()
            .filter(|s| s.chain() == chain)
            .filter_map(|s| {
                let caps = concrete_caps(s)?;
                let stream_type = match caps {
                    Caps::CompressedVideo { .. } => StreamType::Video,
                    _ => StreamType::Audio,
                };
                Some(Stream::new(stream_id(s.slot()), stream_type, caps))
            })
            .collect();
        if streams.is_empty() {
            return;
        }
        self.collection_posted = Some(chain);
        if let Some(bus) = &self.bus {
            bus.try_post(BusMessage::StreamCollection(StreamCollection::new(
                alloc::format!("ogg-{chain}"),
                streams,
            )));
        }
    }

    /// Post each stream's VorbisComment metadata as a [`BusMessage::StreamTag`]
    /// and send it on the stream's port, once per chain, as its comment header
    /// lands.
    fn announce_tags(&mut self) {
        let chain = self.demux.chain();
        if self.tags_chain != Some(chain) {
            self.tags_chain = Some(chain);
            self.tags_posted.clear();
        }
        let mut fresh: Vec<(usize, TagList)> = Vec::new();
        for stream in self.demux.streams().iter().filter(|s| s.chain() == chain) {
            let slot = stream.slot();
            if self.tags_posted.len() <= slot {
                self.tags_posted.resize(slot + 1, false);
            }
            if self.tags_posted[slot] {
                continue;
            }
            let Some(comment) = stream.comment_header() else {
                continue;
            };
            self.tags_posted[slot] = true;
            let tags = parse_vorbis_comment(comment);
            if !tags.is_empty() {
                fresh.push((slot, tags));
            }
        }
        for (slot, tags) in fresh {
            if let Some(bus) = &self.bus {
                bus.try_post(BusMessage::StreamTag {
                    stream_id: stream_id(slot),
                    tags: tags.clone(),
                });
            }
            let port = self.ports.iter().position(|port| port.stream == slot);
            if let Some(port) = port {
                self.held_tags
                    .hold(port, tags_packet(tags, TagScope::Stream));
            }
        }
    }
}

impl MultiOutputElement for OggDemuxN {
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
        upstream_caps.intersect(&OggDemux::input_caps())
    }

    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(OggDemux::input_caps()))
    }

    /// Declare each port's elementary-stream caps, so the solver negotiates each
    /// branch against its codec at startup; the concrete channels / rate arrive
    /// at runtime via the port's `CapsChanged`.
    fn port_output_caps(&self, port: usize) -> Option<Caps> {
        self.ports.get(port).map(|p| OggDemux::output_caps(p.codec))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        absolute_caps
            .intersect(&OggDemux::input_caps())
            .map(|_| ConfigureOutcome::Accepted)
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

    fn query_duration(&self) -> Option<u64> {
        self.duration_ns
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            self.seek.hold_at_segment_end().await;
            if !self.tail.in_flight() {
                self.poll_seek();
            }
            let ended = matches!(packet, PipelinePacket::Eos);
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    if self.tail.takes_bytes(&self.seek, slice) {
                        return Ok(());
                    }
                    self.guess.note_read(slice.len());
                    self.demux.push_data(slice);
                    if self.duration_ns.is_none() {
                        self.duration_ns = if has_audio(&self.demux) {
                            self.audio_end_ns = audio_end_ns(&self.demux, &self.last_granules);
                            self.audio_end_ns
                        } else {
                            longest_video_duration_ns(&self.demux, &self.last_granules)
                        };
                        self.seek.set_duration(self.duration_ns);
                    }
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => return self.process(PipelinePacket::Eos, out).await,
                PipelinePacket::Flush if self.tail.takes_flush() => return Ok(()),
                PipelinePacket::Flush => {
                    let ours = self.seek.dropping_input();
                    let forward = self.seek.on_flush();
                    self.opening.flush();
                    // a seek ahead of the first unit counts from the earliest stream, so each one shows its start first
                    if self.seek.awaits_stream_start() {
                        self.opening.configure_liveness(false);
                    }
                    self.held_until_anchored.clear();
                    self.guess.on_flush(ours);
                    if ours && self.seek.keeps_state() {
                        self.demux.resume_mid_stream();
                        for emitter in &mut self.emitters {
                            emitter.begin_resume();
                        }
                    } else {
                        self.demux = OggDemuxer::new();
                        for emitter in &mut self.emitters {
                            emitter.reset();
                        }
                    }
                    if forward {
                        for port in 0..self.ports.len() {
                            out.push_to(port, PipelinePacket::Flush).await?;
                        }
                    }
                    return Ok(());
                }
                // Emit any final packets; the runner forwards EOS to every port.
                PipelinePacket::Eos => {
                    if let Some(tail) = self.tail.take_tail(&self.seek) {
                        self.last_granules = last_granules(&tail);
                        return Ok(());
                    }
                    if self
                        .seek
                        .eos_before_flush(self.seek.dropping_input() || self.tail.in_flight())
                        .await?
                    {
                        return Ok(());
                    }
                }
                PipelinePacket::CapsChanged(_) => return Ok(()),
                tags @ PipelinePacket::Tags { .. } => return push_to_every_port(tags, out).await,
                _ => return Ok(()),
            }
            if self.bus.is_some() {
                self.post_stream_collection();
            }
            self.announce_tags();
            // Drain every logical bitstream first: one no port carries must not
            // accumulate packets for the length of the file.
            let drained: Vec<(usize, Vec<OggPacket>)> = (0..self.demux.streams().len())
                .map(|i| {
                    let packets = self
                        .demux
                        .stream_mut(i)
                        .map(|s| s.take_paged_packets())
                        .unwrap_or_default();
                    (i, packets)
                })
                .collect();
            // Route by slot, so a chained file's next physical stream continues
            // on the same ports (M827); a finished chain's leftovers are drained
            // above but no longer drive a port's timeline.
            let mut units = Vec::new();
            for (index, packets) in drained {
                let (chain, slot) = {
                    let stream = &self.demux.streams()[index];
                    (stream.chain(), stream.slot())
                };
                let Some(port) = self.ports.iter().position(|p| p.stream == slot) else {
                    continue;
                };
                if chain < self.emitters[port].chain() {
                    continue;
                }
                let ready = self.emitters[port].step(&self.demux.streams()[index], packets);
                let first_time_ns = ready.first_time_ns().unwrap_or(0);
                // nothing of this batch goes out, the re-seek sends the codec headers again
                if let Some(at) = ready
                    .resumed_at
                    .filter(|&at| self.guess.landed_too_late(at))
                {
                    self.guess.reseek(&mut self.seek, Some(at));
                    return Ok(());
                }
                if self.held_page_ns[port].is_none() {
                    self.held_page_ns[port] = ready
                        .first_page_ns
                        .filter(|&page_ns| page_ns > 0 && page_ns <= MAX_HELD_PAGE_NS);
                }
                if ready.segment.is_some() {
                    self.opening.stop_waiting();
                    self.send_opening(core::mem::take(&mut units), true, out)
                        .await?;
                }
                if let Some(caps) = ready.caps {
                    out.push_to(port, PipelinePacket::CapsChanged(caps)).await?;
                }
                if let Some(seg) = ready.segment {
                    out.push_to(port, PipelinePacket::Segment(seg)).await?;
                }
                let frames = ready.frames.into_iter();
                units.extend(frames.map(|(payload, timing, config)| OggUnit {
                    opens_at_ns: if config { first_time_ns } else { timing.pts_ns },
                    port,
                    chain,
                    payload,
                    timing,
                    config,
                }));
            }
            let awaiting_anchor = self.emitters.iter().any(StreamEmitter::awaiting_anchor);
            self.held_until_anchored.append(&mut units);
            // a stream whose first page is still ahead can turn out to have landed too late
            if ended || !awaiting_anchor {
                let units = core::mem::take(&mut self.held_until_anchored);
                self.send_opening(units, ended, out).await?;
            }
            if ended {
                for port in 0..self.ports.len() {
                    let last = self.seek.admit_end(port);
                    self.send_admitted(port, last, out).await?;
                }
                self.seek
                    .end_ports_and_wait_for_seek(self.ports.len(), out)
                    .await?;
                self.poll_seek();
                return Ok(());
            }
            if self
                .guess
                .landing_lost(&self.seek, &self.demux, awaiting_anchor)
            {
                self.guess.reseek(&mut self.seek, None);
            } else {
                let time_ns = self.emitters[0].position_ns();
                self.guess.note_anchor(&self.seek, &self.demux, time_ns);
            }
            Ok(())
        })
    }

    fn latency(&self) -> LatencyReport {
        let held_ns = self
            .held_page_ns
            .iter()
            .flatten()
            .copied()
            .max()
            .unwrap_or(0);
        LatencyReport::buffered(held_ns, Some(held_ns))
    }
}

impl PadTemplates for OggDemux {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(Self::input_caps())),
            PadTemplate::source(CapsSet::from_alternatives(Vec::from([
                Self::output_caps(OggCodec::Opus),
                Self::output_caps(OggCodec::Flac),
                Self::output_caps(OggCodec::Vorbis),
                Self::output_caps(OggCodec::Vp8),
                Self::output_caps(OggCodec::Theora),
            ]))),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::{Dim, PushOutcome, Rate, RawVideoFormat, Tag};

    /// Build one Ogg page carrying `packets` for `serial` (mirrors the parser
    /// test helper).
    fn page(header_type: u8, serial: u32, seq: u32, packets: &[&[u8]]) -> Vec<u8> {
        let mut table = Vec::new();
        let mut body = Vec::new();
        for p in packets {
            let mut n = p.len();
            loop {
                let seg = n.min(255);
                table.push(seg as u8);
                n -= seg;
                if seg < 255 {
                    break;
                }
            }
            body.extend_from_slice(p);
        }
        let mut out = b"OggS".to_vec();
        out.push(0);
        out.push(header_type);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&serial.to_le_bytes());
        out.extend_from_slice(&seq.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.push(table.len() as u8);
        out.extend_from_slice(&table);
        out.extend_from_slice(&body);
        out
    }

    fn opus_head(channels: u8) -> Vec<u8> {
        let mut h = b"OpusHead".to_vec();
        h.push(1);
        h.push(channels);
        h.extend_from_slice(&[0, 0]);
        h.extend_from_slice(&48_000u32.to_le_bytes());
        h.extend_from_slice(&[0, 0, 0]);
        h
    }

    /// An `OpusTags` comment header carrying `comments` (a "g2g" vendor string).
    fn opus_tags(comments: &[(&str, &str)]) -> Vec<u8> {
        let mut p = b"OpusTags".to_vec();
        let vendor: &[u8] = b"g2g";
        p.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
        p.extend_from_slice(vendor);
        p.extend_from_slice(&(comments.len() as u32).to_le_bytes());
        for (k, v) in comments {
            let field = [k.as_bytes(), b"=", v.as_bytes()].concat();
            p.extend_from_slice(&(field.len() as u32).to_le_bytes());
            p.extend_from_slice(&field);
        }
        p
    }

    #[derive(Default)]
    struct CaptureSink {
        caps: Vec<Caps>,
        frames: Vec<Vec<u8>>,
        timings: Vec<FrameTiming>,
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
                        self.timings.push(f.timing);
                    }
                    PipelinePacket::Eos => self.eos = true,
                    _ => {}
                }
                Ok(PushOutcome::Accepted)
            })
        }
    }

    // the VP8 mapping's stream-info header at square pixels
    fn vp8_stream_info(width: u16, height: u16, framerate: (u32, u32)) -> Vec<u8> {
        const MAPPING_VERSION: [u8; 2] = [1, 0];
        const ONE_24_BIT: [u8; 3] = [0, 0, 1];
        [
            b"OVP80\x01".as_slice(),
            &MAPPING_VERSION,
            &width.to_be_bytes(),
            &height.to_be_bytes(),
            &ONE_24_BIT,
            &ONE_24_BIT,
            &framerate.0.to_be_bytes(),
            &framerate.1.to_be_bytes(),
        ]
        .concat()
    }

    #[tokio::test]
    async fn demuxes_vp8_frames_timed_by_shown_frames() {
        const KEYFRAME_SHOWN: u8 = 0x10;
        const INTERFRAME_HIDDEN: u8 = 0x01;
        const INTERFRAME_SHOWN: u8 = 0x11;
        const WIDTH: u16 = 320;
        const HEIGHT: u16 = 240;
        const FRAMERATE: (u32, u32) = (30, 1);
        let comment = b"OVP80\x02\x20comments".to_vec();
        let frames = [
            alloc::vec![KEYFRAME_SHOWN, 0xAA],
            alloc::vec![INTERFRAME_HIDDEN, 0xBB],
            alloc::vec![INTERFRAME_SHOWN, 0xCC],
        ];
        let serial = 9;
        let mut stream = page(
            0x02,
            serial,
            0,
            &[&vp8_stream_info(WIDTH, HEIGHT, FRAMERATE)],
        );
        stream.extend_from_slice(&page(0x00, serial, 1, &[&comment]));
        let packets: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        stream.extend_from_slice(&page(0x00, serial, 2, &packets));

        let mut d = OggDemux::new();
        d.set_property("stream", PropValue::Str("vp8".into()))
            .unwrap();
        d.configure_pipeline(&OggDemux::input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        let frame = Frame::from_system_bytes(stream, FrameTiming::default(), 0);
        d.process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();

        assert_eq!(
            sink.caps,
            alloc::vec![Caps::CompressedVideo {
                codec: VideoCodec::Vp8,
                width: Dim::Fixed(u32::from(WIDTH)),
                height: Dim::Fixed(u32::from(HEIGHT)),
                framerate: Rate::Fixed(
                    framerate_q16_from_fraction(FRAMERATE.0, FRAMERATE.1).unwrap()
                ),
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            }]
        );
        assert_eq!(
            sink.frames, frames,
            "the two header packets stay in the container"
        );
        // each frame start rounds to the nearest ns, so a duration can be one ns longer than the last
        let frame_start_ns = |frame: u64| ticks_to_ns(frame * u64::from(FRAMERATE.1), FRAMERATE.0);
        let timing = |frame: u64, shown: bool, keyframe| {
            let shown_frames = frame + u64::from(shown);
            FrameTiming {
                pts_ns: frame_start_ns(frame),
                dts_ns: frame_start_ns(frame),
                duration_ns: frame_start_ns(shown_frames) - frame_start_ns(frame),
                keyframe,
                ..FrameTiming::default()
            }
        };
        assert_eq!(
            sink.timings,
            alloc::vec![
                timing(0, true, true),
                // an invisible frame shows nothing, so it takes no time
                timing(1, false, false),
                timing(1, true, false),
            ]
        );
    }

    // a Theora identification header: 320x240 frame, 300x200 picture, 25 fps
    fn theora_identification() -> Vec<u8> {
        const VERSION: [u8; 3] = [3, 2, 1];
        const FRAME_MACROBLOCKS: [u16; 2] = [20, 15];
        const PICTURE: [u8; 6] = [0, 0x01, 0x2C, 0, 0, 0xC8];
        const PICTURE_OFFSET: [u8; 2] = [0, 0];
        const FRAMERATE: (u32, u32) = (25, 1);
        const TRAILER: [u8; 12] = [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0xC0, 0];
        [
            b"\x80theora".as_slice(),
            &VERSION,
            &FRAME_MACROBLOCKS[0].to_be_bytes(),
            &FRAME_MACROBLOCKS[1].to_be_bytes(),
            &PICTURE,
            &PICTURE_OFFSET,
            &FRAMERATE.0.to_be_bytes(),
            &FRAMERATE.1.to_be_bytes(),
            &TRAILER,
        ]
        .concat()
    }

    #[tokio::test]
    async fn demuxes_theora_with_its_headers_in_band() {
        const INTRA_FRAME: u8 = 0x00;
        const INTER_FRAME: u8 = 0x40;
        const FRAME_PERIOD_NS: u64 = 40_000_000;
        let identification = theora_identification();
        let comment = b"\x81theora\x00\x00\x00\x00\x00\x00\x00\x00".to_vec();
        let setup = b"\x82theora\x55".to_vec();
        let frames = [
            alloc::vec![INTRA_FRAME, 0xAA],
            Vec::new(),
            alloc::vec![INTER_FRAME, 0xCC],
        ];
        let serial = 5;
        let mut stream = page(0x02, serial, 0, &[&identification]);
        stream.extend_from_slice(&page(0x00, serial, 1, &[&comment, &setup]));
        let packets: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        stream.extend_from_slice(&page(0x00, serial, 2, &packets));

        let mut d = OggDemux::new();
        d.set_property("stream", PropValue::Str("theora".into()))
            .unwrap();
        d.configure_pipeline(&OggDemux::input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        let frame = Frame::from_system_bytes(stream, FrameTiming::default(), 0);
        d.process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();

        assert_eq!(
            sink.caps,
            alloc::vec![Caps::CompressedVideo {
                codec: VideoCodec::Theora,
                width: Dim::Fixed(300),
                height: Dim::Fixed(200),
                framerate: Rate::Fixed(25 << 16),
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            }]
        );
        assert_eq!(
            sink.frames,
            alloc::vec![
                identification,
                comment,
                setup,
                frames[0].clone(),
                frames[2].clone()
            ],
            "the headers lead and the empty packet is not forwarded"
        );
        let frame_timings: Vec<(u64, bool)> = sink.timings[3..]
            .iter()
            .map(|timing| (timing.pts_ns, timing.keyframe))
            .collect();
        assert_eq!(
            frame_timings,
            alloc::vec![(0, true), (2 * FRAME_PERIOD_NS, false)],
            "the empty packet still takes its frame period"
        );
    }

    #[test]
    fn caps_byte_stream_in_opus_out() {
        let d = OggDemux::new();
        assert!(d.intercept_caps(&OggDemux::input_caps()).is_ok());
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
        // The Matroska byte stream is the wrong container.
        let mkv = Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska,
        };
        assert!(d.intercept_caps(&mkv).is_err());
    }

    #[tokio::test]
    async fn demuxes_opus_with_refined_caps() {
        let serial = 7;
        let mut stream = Vec::new();
        stream.extend_from_slice(&page(0x02, serial, 0, &[&opus_head(2)]));
        stream.extend_from_slice(&page(0x00, serial, 1, &[b"OpusTags"]));
        stream.extend_from_slice(&page(0x00, serial, 2, &[&[0x11, 0x22], &[0x33]]));

        let mut d = OggDemux::new();
        d.configure_pipeline(&OggDemux::input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        let frame = Frame::from_system_bytes(stream, FrameTiming::default(), 0);
        d.process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
        d.process(PipelinePacket::Eos, &mut sink).await.unwrap();

        assert_eq!(
            sink.caps,
            alloc::vec![Caps::Audio {
                format: AudioFormat::Opus,
                channels: 2,
                sample_rate: 48_000,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED
            }]
        );
        // OpusHead is forwarded in-band (the decoder's pre-skip source), ahead of
        // the two audio packets.
        assert_eq!(
            sink.frames,
            alloc::vec![opus_head(2), alloc::vec![0x11, 0x22], alloc::vec![0x33]]
        );
        assert!(
            !sink.eos,
            "EOS is forwarded by the runner's arm, not the element"
        );
        assert_eq!(d.emitted(), 3);
    }

    #[test]
    fn guess_offset_interpolates_and_lands_early() {
        // 10 kB per second from 2 s on, with 4 kB of headers ahead of it: the
        // two anchors cancel the fixed cost, so 20 s sits at 204 kB, and the
        // guess lands short of it.
        let first = (24_000, 2_000_000_000);
        let last = (124_000, 12_000_000_000);
        let off = guess_offset(first, last, 20_000_000_000, None).expect("a guess");
        assert!(off < 204_000, "the landing is early, got {off}");
        assert!(off > 170_000, "but not by much, got {off}");
        // Behind the pair, too short a span, and too small a saving: no guess.
        assert_eq!(guess_offset(first, last, 1_000_000_000, None), None);
        assert_eq!(
            guess_offset(first, (24_500, 2_500_000_000), 20_000_000_000, None),
            None
        );
        assert_eq!(
            guess_offset((0, 0), (40_000, 4_000_000_000), 5_000_000_000, None),
            None,
            "a landing under 64 kB saves nothing worth a seek"
        );
    }

    #[test]
    fn guess_offset_clamps_to_the_stream_length() {
        // The same front-measured proportion, but the file ends at 200 kB: the
        // landing sits a page-max short of the end rather than past it.
        let first = (24_000, 2_000_000_000);
        let last = (124_000, 12_000_000_000);
        assert_eq!(
            guess_offset(first, last, 20_000_000_000, Some(200_000)),
            Some(200_000 - GUESS_EOF_MARGIN)
        );
        // Clamped below the minimum saving: fall back to the plain re-scan.
        assert_eq!(
            guess_offset(first, last, 20_000_000_000, Some(100_000)),
            None,
            "no runway left between the clamp and the file start"
        );
    }

    #[test]
    fn parse_vorbis_comment_reads_fields_and_rejects_non_comment() {
        let tags = parse_vorbis_comment(&opus_tags(&[("TITLE", "Song"), ("ENCODER", "libopus")]));
        assert_eq!(
            tags.tags(),
            &[Tag::Title("Song".into()), Tag::Encoder("libopus".into())]
        );
        // The identification header (OpusHead) is not a comment block.
        assert!(parse_vorbis_comment(&opus_head(2)).is_empty());
    }

    #[tokio::test]
    async fn posts_vorbis_comment_tags_on_the_bus() {
        use g2g_core::Bus;
        let (bus, handle) = Bus::new(8);
        let serial = 9;
        let mut stream = Vec::new();
        stream.extend_from_slice(&page(0x02, serial, 0, &[&opus_head(2)]));
        stream.extend_from_slice(&page(
            0x00,
            serial,
            1,
            &[&opus_tags(&[("TITLE", "Song"), ("ARTIST", "Band")])],
        ));
        stream.extend_from_slice(&page(0x00, serial, 2, &[&[0x10, 0x11]]));

        let mut d = OggDemux::new().with_bus(handle);
        d.configure_pipeline(&OggDemux::input_caps()).unwrap();
        let mut sink = CaptureSink::default();
        let frame = Frame::from_system_bytes(stream, FrameTiming::default(), 0);
        d.process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();

        let mut posted = None;
        while let Some(m) = bus.try_recv() {
            if let BusMessage::Tag { tags: t, .. } = m {
                posted = Some(t);
            }
        }
        let tags = posted.expect("a Tag message was posted");
        assert_eq!(
            tags.tags(),
            &[Tag::Title("Song".into()), Tag::Artist("Band".into())]
        );
    }
}
