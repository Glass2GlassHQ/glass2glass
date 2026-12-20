// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Closed-caption insertion element (`no_std`): the encode-side counterpart
//! of [`CcExtract`](crate::ccextract). It takes a compressed H.264 / H.265 access
//! unit stream and a timed `Caps::Text{Utf8}` cue stream, encodes the cues to
//! CEA-608 `cc_data` with [`Cc608Enc`], and writes a `GA94`
//! caption SEI ([`build_cc_sei`]) into each access unit,
//! so a downstream decoder / TV recovers the captions. Compressed video in (plus a
//! cue pad), compressed video out, the inverse of `CcExtract`'s extract.
//!
//! The caption channel carries two `cc_data` bytes per video frame, and the video
//! provides that frame clock: each access unit drains the next pair from the
//! encoder (null padding when idle). A cue is queued as a pop-on sequence when it
//! arrives (the two pads are merged by PTS, so a cue lands just before the frame
//! it covers), and an erase is queued when the displayed caption's window ends.
//! [`CcInsert::cea608_roll_up`] types each cue's words onto a scrolling roll-up
//! window instead, for live text such as a transcript, and leaves them on screen.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::g2g_warn;
use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, G2gError,
    MultiInputElement, OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
    Rate, VideoCodec,
};

use crate::annexb::vcl_start;
use crate::cea::{build_cc_sei, Cc608Enc, Cc708Enc, CcTriple, Cea608RollUpRows};
use crate::subparse::Cue;

use core::future::Future;
use core::pin::Pin;

/// The caption encoder behind a [`CcInsert`]: CEA-608 (cc_type 0 byte pairs) or
/// CEA-708 DTVCC (cc_type 2/3 triples). One caption triple is drained per video
/// frame whichever it is.
#[derive(Debug)]
enum CcEncoder {
    Cea608(Cc608Enc),
    Cea608RollUp(Cc608Enc, Cea608RollUpRows),
    Cea708(Cc708Enc),
}

impl CcEncoder {
    fn pending(&self) -> bool {
        match self {
            CcEncoder::Cea608(e) | CcEncoder::Cea608RollUp(e, _) => e.pending(),
            CcEncoder::Cea708(e) => e.pending(),
        }
    }
    fn push_cue(&mut self, cue: &Cue) {
        match self {
            CcEncoder::Cea608(e) => e.push_cue(cue),
            CcEncoder::Cea608RollUp(e, rows) => e.push_roll_up(&cue.text, *rows),
            CcEncoder::Cea708(e) => e.push_cue(cue),
        }
    }
    fn erase(&mut self) {
        match self {
            CcEncoder::Cea608(e) | CcEncoder::Cea608RollUp(e, _) => e.erase(),
            CcEncoder::Cea708(e) => e.erase(),
        }
    }
    // gst tttocea608's mode nicks
    fn mode_nick(&self) -> &'static str {
        match self {
            CcEncoder::Cea608(_) | CcEncoder::Cea708(_) => "pop-on",
            CcEncoder::Cea608RollUp(_, Cea608RollUpRows::Two) => "roll-up2",
            CcEncoder::Cea608RollUp(_, Cea608RollUpRows::Three) => "roll-up3",
            CcEncoder::Cea608RollUp(_, Cea608RollUpRows::Four) => "roll-up4",
        }
    }
    fn cea608_for_mode(nick: &str) -> Option<Self> {
        let rows = match nick {
            "pop-on" => return Some(CcEncoder::Cea608(Cc608Enc::new())),
            "roll-up2" => Cea608RollUpRows::Two,
            "roll-up3" => Cea608RollUpRows::Three,
            "roll-up4" => Cea608RollUpRows::Four,
            _ => return None,
        };
        Some(CcEncoder::Cea608RollUp(Cc608Enc::new(), rows))
    }
    // roll-up text stays on screen and scrolls away, the other modes show one cue at a time
    fn erases_at_cue_end(&self) -> bool {
        !matches!(self, CcEncoder::Cea608RollUp(..))
    }
    /// The next caption triple to carry this frame (CEA-608 is always cc_type 0).
    fn next_triple(&mut self) -> CcTriple {
        match self {
            CcEncoder::Cea608(e) | CcEncoder::Cea608RollUp(e, _) => {
                let (b0, b1) = e.next_pair();
                CcTriple { cc_type: 0, b0, b1 }
            }
            CcEncoder::Cea708(e) => {
                let (cc_type, b0, b1) = e.next_triple();
                CcTriple { cc_type, b0, b1 }
            }
        }
    }
}

/// Insert closed captions, encoded from a cue stream, into a compressed
/// H.264 / H.265 access-unit stream's SEI. A [`MultiInputElement`]: input 0 is the
/// video access units (and the merged output), input 1 the timed text cues.
/// Encodes CEA-608 by default ([`new`](CcInsert::new)) or CEA-708
/// ([`cea708`](CcInsert::cea708)).
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::ccinsert::CcInsert;
///
/// let cea608 = CcInsert::new();
/// let cea708 = CcInsert::cea708(1);
/// ```
#[derive(Debug)]
pub struct CcInsert {
    enc: CcEncoder,
    /// Input codec, fixed at `configure(VIDEO)`; selects the SEI NAL framing.
    codec: Option<VideoCodec>,
    /// The negotiated video caps, the merged output (it follows the video pad).
    video_caps: Option<Caps>,
    /// End PTS of the currently displayed caption; when a video access unit reaches
    /// it (and no newer cue has superseded it) an erase is queued. `None` when no
    /// caption is shown.
    erase_at: Option<u64>,
    /// Cues received on the cue pad, and whether any caption byte was actually
    /// written into a video access unit. If cues arrived but nothing was emitted
    /// (the video carried no usable PTS, so the PTS merge delivered every cue after
    /// the last frame), the captions are silently lost; a warning is logged once at
    /// end of stream. See [`Self::warn_if_dropped`].
    cues_received: u64,
    caption_emitted: bool,
    warned: bool,
    /// Meta-sourced mode ([`from_meta`](CcInsert::from_meta)): one input pad, and
    /// each access unit's caption bytes come from the video frame's `CaptionMeta`
    /// rather than from an encoded cue stream.
    #[cfg(feature = "metadata")]
    from_meta: bool,
    /// Runner-assigned instance name plus any category override, for logging.
    log_name: LogName,
}

impl Default for CcInsert {
    fn default() -> Self {
        Self::with_encoder(CcEncoder::Cea608(Cc608Enc::new()))
    }
}

impl CcInsert {
    /// Input pad indices: compressed video on 0, the text-cue stream on 1.
    pub const VIDEO: usize = 0;
    pub const CUE: usize = 1;

    /// A CEA-608 caption inserter (channel CC1).
    pub fn new() -> Self {
        Self::default()
    }

    /// A CEA-608 caption inserter that types each cue's words onto a roll-up window
    /// of `rows`, for live text such as `whispertranscribe commit=agreement`.
    pub fn cea608_roll_up(rows: Cea608RollUpRows) -> Self {
        Self::with_encoder(CcEncoder::Cea608RollUp(Cc608Enc::new(), rows))
    }

    /// A CEA-708 (DTVCC) caption inserter writing `service` (1 = primary).
    pub fn cea708(service: u8) -> Self {
        Self::with_encoder(CcEncoder::Cea708(Cc708Enc::for_service(service)))
    }

    /// A caption inserter with **no cue pad**: each access unit's caption bytes
    /// are taken from the video frame's
    /// [`CaptionMeta`](g2g_core::meta::CaptionMeta), which the H.264 / H.265
    /// parser attached upstream and which survives a decode + re-encode. This is
    /// the transcode passthrough: `h264parse ! decode ! encode ! ccinsert` keeps
    /// the source's captions with no cue stream to author or merge.
    ///
    /// Frames without caption meta pass through unchanged (no SEI is written),
    /// so a stream that never carried captions is byte-identical.
    #[cfg(feature = "metadata")]
    pub fn from_meta() -> Self {
        Self {
            from_meta: true,
            ..Self::default()
        }
    }

    fn with_encoder(enc: CcEncoder) -> Self {
        Self {
            enc,
            codec: None,
            video_caps: None,
            erase_at: None,
            cues_received: 0,
            caption_emitted: false,
            warned: false,
            #[cfg(feature = "metadata")]
            from_meta: false,
            log_name: LogName::new(),
        }
    }

    /// Warn once at end of stream if cues were received but no caption byte ever
    /// reached a video access unit, the silent-drop symptom of an untimed video
    /// source (the PTS merge delivers every cue after the last frame, so there is
    /// nothing left to carry it). Called on each pad's `Eos`, so it fires whichever
    /// pad ends last.
    fn warn_if_dropped(&mut self) {
        if !self.warned && self.cues_received > 0 && !self.caption_emitted {
            self.warned = true;
            g2g_warn!(
                self,
                "{} cue(s) received but no caption was embedded: the video source carried no usable timestamps, so the captions could not be paced against it (author from a timed source, e.g. an MP4/MKV, not a raw elementary stream)",
                self.cues_received
            );
        }
    }

    /// The compressed-video caps the video pad accepts (its output follows it).
    fn video_alternatives() -> CapsSet {
        CapsSet::from_alternatives(Vec::from([
            Caps::CompressedVideo {
                codec: VideoCodec::H264,
                width: Dim::Any,
                height: Dim::Any,
                framerate: Rate::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            },
            Caps::CompressedVideo {
                codec: VideoCodec::H265,
                width: Dim::Any,
                height: Dim::Any,
                framerate: Rate::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            },
        ]))
    }

    /// The caption triples to carry in this access unit: the frame's own
    /// `CaptionMeta` in meta-sourced mode (empty when it carries none), else the
    /// one triple the cue encoder has queued for this frame (null padding when
    /// idle). Pending-before-drain marks a real caption byte vs that padding.
    #[cfg_attr(not(feature = "metadata"), allow(unused_variables))]
    fn au_triples(&mut self, frame: &Frame) -> Vec<CcTriple> {
        #[cfg(feature = "metadata")]
        if self.from_meta {
            let Some(meta) = frame.meta.get::<g2g_core::meta::CaptionMeta>() else {
                return Vec::new();
            };
            self.caption_emitted = true;
            return meta.iter().map(|t| CcTriple::from(*t)).collect();
        }
        let real = self.enc.pending();
        let triple = self.enc.next_triple();
        if real {
            self.caption_emitted = true;
        }
        Vec::from([triple])
    }

    /// Rewrite one access unit's bytes with the caption SEI inserted before the
    /// first VCL slice NAL (spec position: after any AUD / parameter sets), and
    /// emit it preserving the frame's timing / keyframe flag.
    async fn emit_au(&mut self, frame: Frame, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let Some(codec) = self.codec else {
            return Err(G2gError::NotConfigured);
        };
        if frame.domain.as_system_slice().is_none() {
            // A non-system buffer carries no walkable bitstream; pass it through.
            return out.push(PipelinePacket::DataFrame(frame)).await.map(|_| ());
        }
        let triples = self.au_triples(&frame);
        if triples.is_empty() {
            // Meta-sourced mode with no captions on this frame: leave it alone.
            return out.push(PipelinePacket::DataFrame(frame)).await.map(|_| ());
        }
        let au = frame
            .domain
            .as_system_slice()
            .expect("system slice checked above");
        let sei = build_cc_sei(&triples, codec);

        let mut bytes = Vec::with_capacity(au.len() + sei.len());
        match vcl_start(au, codec) {
            Some(off) => {
                bytes.extend_from_slice(&au[..off]);
                bytes.extend_from_slice(&sei);
                bytes.extend_from_slice(&au[off..]);
            }
            // No VCL slice (e.g. a parameter-set-only AU): leave it unchanged.
            None => bytes.extend_from_slice(au),
        }
        let new = Frame::from_system_bytes(bytes, frame.timing, frame.sequence);
        out.push(PipelinePacket::DataFrame(new)).await.map(|_| ())
    }
}

static CCINSERT_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "mode",
    PropKind::Str,
    "pop-on shows each cue whole until it ends, roll-up types its words onto a scrolling window of 2, 3 or 4 rows",
)
.with_default("pop-on")
.with_enum_values("pop-on | roll-up2 | roll-up3 | roll-up4")];

impl MultiInputElement for CcInsert {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Closed-caption inserter",
            "Filter/Video/ClosedCaption",
            "Encodes timed text as CEA-608 or CEA-708 captions in H.264 and H.265 SEI",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        CCINSERT_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name != "mode" {
            return Err(PropError::Unknown);
        }
        let nick = value.as_str().ok_or(PropError::Type)?;
        // roll-up is a CEA-608 mode, CEA-708 windows take every cue as pop-on
        if matches!(self.enc, CcEncoder::Cea708(_)) {
            return Err(PropError::Value);
        }
        self.enc = CcEncoder::cea608_for_mode(nick).ok_or(PropError::Value)?;
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        (name == "mode").then(|| PropValue::Str(self.enc.mode_nick().into()))
    }

    /// Walks the access unit's bytes to place the SEI and reads the cue pad's
    /// text, so every pad takes system frames only. The allocation cascade turns
    /// that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        // Meta-sourced mode has no cue pad: the captions ride the video frames.
        #[cfg(feature = "metadata")]
        if self.from_meta {
            return 1;
        }
        2
    }

    /// Merge the video and cue pads by PTS, so a cue is queued just before the
    /// access units that carry its caption bytes.
    fn input_pts_ordered(&self) -> bool {
        true
    }

    /// The merged output is the video pad's compressed stream (with SEI inserted),
    /// so the solver derives the output caps from pad 0.
    fn output_follows_input(&self) -> Option<usize> {
        Some(Self::VIDEO)
    }

    fn intercept_caps(&self, input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match input {
            Self::VIDEO
                if matches!(
                    upstream_caps,
                    Caps::CompressedVideo {
                        codec: VideoCodec::H264 | VideoCodec::H265,
                        ..
                    }
                ) =>
            {
                Ok(upstream_caps.clone())
            }
            Self::CUE
                if matches!(
                    upstream_caps,
                    Caps::Text {
                        format: g2g_core::TextFormat::Utf8
                    }
                ) =>
            {
                Ok(upstream_caps.clone())
            }
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn caps_constraint_as_input(&self, input: usize) -> CapsConstraint<'_> {
        match input {
            Self::CUE => CapsConstraint::Accepts(CapsSet::one(Caps::Text {
                format: g2g_core::TextFormat::Utf8,
            })),
            // VIDEO (and any out-of-range pad, defensively): compressed H.264 / H.265.
            _ => CapsConstraint::Accepts(Self::video_alternatives()),
        }
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        match input {
            Self::VIDEO => match absolute_caps {
                Caps::CompressedVideo {
                    codec: codec @ (VideoCodec::H264 | VideoCodec::H265),
                    ..
                } => {
                    self.codec = Some(*codec);
                    self.video_caps = Some(absolute_caps.clone());
                    Ok(ConfigureOutcome::Accepted)
                }
                _ => Err(G2gError::CapsMismatch),
            },
            Self::CUE => match absolute_caps {
                Caps::Text {
                    format: g2g_core::TextFormat::Utf8,
                } => Ok(ConfigureOutcome::Accepted),
                _ => Err(G2gError::CapsMismatch),
            },
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        self.video_caps.clone().ok_or(G2gError::NotConfigured)
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match input {
                Self::VIDEO => match packet {
                    PipelinePacket::DataFrame(frame) => {
                        // Erase the displayed caption once its window has elapsed and
                        // no newer cue has replaced it.
                        if let Some(end) = self.erase_at {
                            if frame.timing.pts_ns >= end {
                                self.enc.erase();
                                self.erase_at = None;
                            }
                        }
                        self.emit_au(frame, out).await
                    }
                    // Forward stream control as-is; the runner aggregates the per-pad
                    // Eos, so the element does not forward it.
                    PipelinePacket::Eos => {
                        self.warn_if_dropped();
                        Ok(())
                    }
                    other => out.push(other).await.map(|_| ()),
                },
                // The cue pad (and any other pad, defensively, though there are two).
                _ => {
                    if let PipelinePacket::Eos = packet {
                        self.warn_if_dropped();
                    }
                    if let PipelinePacket::DataFrame(frame) = packet {
                        if let Some(slice) = frame.domain.as_system_slice() {
                            let text = String::from_utf8_lossy(slice).into_owned();
                            let start = frame.timing.pts_ns;
                            let end = start.saturating_add(frame.timing.duration_ns);
                            // Recover the cue placement from frame-meta (M406) when
                            // present; default otherwise (and on the ZST baseline).
                            #[cfg(feature = "metadata")]
                            let settings = frame
                                .meta
                                .get::<crate::subparse::TextCueMeta>()
                                .map(|m| m.settings.clone())
                                .unwrap_or_default();
                            #[cfg(not(feature = "metadata"))]
                            let settings = crate::subparse::CueSettings::default();
                            let cue = crate::subparse::Cue {
                                start_ns: start,
                                end_ns: end,
                                text,
                                settings,
                            };
                            self.enc.push_cue(&cue);
                            self.cues_received += 1;
                            // The new pop-on caption supersedes any shown one; erase
                            // when this cue's window ends.
                            if self.enc.erases_at_cue_end() {
                                self.erase_at = Some(end);
                            }
                        }
                    }
                    // Cue pad packets do not drive the video output; nothing forwarded.
                    Ok(())
                }
            }
        })
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }
}

impl LogSource for CcInsert {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cea::{extract_cc_data, Cea608, Cea708};
    use alloc::vec;
    use g2g_core::{FrameTiming, PushOutcome, TextFormat};

    #[derive(Default)]
    struct RecordingSink {
        aus: Vec<Frame>,
    }
    impl OutputSink for RecordingSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            core::task::Poll::Ready({
                if let PipelinePacket::DataFrame(f) = packet {
                    self.aus.push(f);
                }
                Ok(PushOutcome::Accepted)
            })
        }
    }

    fn h264_caps() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    /// A minimal Annex-B access unit: one VCL IDR slice NAL (type 5) with a little
    /// payload, no captions.
    fn plain_au() -> Vec<u8> {
        vec![0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00]
    }

    fn video_frame(pts: u64) -> PipelinePacket {
        let f = Frame::from_system_bytes(
            plain_au(),
            FrameTiming {
                pts_ns: pts,
                ..Default::default()
            },
            0,
        );
        PipelinePacket::DataFrame(f)
    }

    fn cue_frame(text: &str, start: u64, dur: u64) -> PipelinePacket {
        let f = Frame::from_system_bytes(
            text.as_bytes().to_vec(),
            FrameTiming {
                pts_ns: start,
                duration_ns: dur,
                ..Default::default()
            },
            0,
        );
        PipelinePacket::DataFrame(f)
    }

    #[tokio::test]
    async fn round_trips_a_caption_through_insert_then_extract() {
        // Encode a cue into the SEI of a run of access units, then extract + decode
        // the output and recover the text: CcInsert is the inverse of CcExtract.
        let mut el = CcInsert::new();
        el.configure_pipeline(CcInsert::VIDEO, &h264_caps())
            .unwrap();
        el.configure_pipeline(
            CcInsert::CUE,
            &Caps::Text {
                format: TextFormat::Utf8,
            },
        )
        .unwrap();
        let mut sink = RecordingSink::default();

        // Cue at t=0 for ~1s, then a run of frames at 33 ms to carry the cc_data.
        el.process(
            CcInsert::CUE,
            cue_frame("HELLO", 0, 1_000_000_000),
            &mut sink,
        )
        .await
        .unwrap();
        let frame_dur = 33_000_000u64;
        for n in 0..40u64 {
            el.process(CcInsert::VIDEO, video_frame(n * frame_dur), &mut sink)
                .await
                .unwrap();
        }
        assert_eq!(sink.aus.len(), 40, "every access unit is forwarded");

        // The SEI carries the captions: extract + decode the output stream.
        let mut dec = Cea608::new();
        for f in &sink.aus {
            let Some(s) = f.domain.as_system_slice() else {
                continue;
            };
            for t in extract_cc_data(s, VideoCodec::H264) {
                if t.cc_type == 0 {
                    dec.push_pair(t.b0, t.b1, f.timing.pts_ns);
                }
            }
        }
        dec.flush(100 * frame_dur);
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1, "the inserted caption is recovered");
        assert_eq!(cues[0].text, "HELLO");
    }

    #[tokio::test]
    async fn roll_up_keeps_short_word_cues_on_screen() {
        let mut el = CcInsert::cea608_roll_up(Cea608RollUpRows::Two);
        el.configure_pipeline(CcInsert::VIDEO, &h264_caps())
            .unwrap();
        el.configure_pipeline(
            CcInsert::CUE,
            &Caps::Text {
                format: TextFormat::Utf8,
            },
        )
        .unwrap();
        let mut sink = RecordingSink::default();
        let frame_dur = 33_000_000u64;
        let word_dur = 200_000_000u64;
        for (index, word) in ["live", "words", "stay"].into_iter().enumerate() {
            let start = index as u64 * 10 * frame_dur;
            el.process(CcInsert::CUE, cue_frame(word, start, word_dur), &mut sink)
                .await
                .unwrap();
            for n in 0..10u64 {
                el.process(
                    CcInsert::VIDEO,
                    video_frame(start + n * frame_dur),
                    &mut sink,
                )
                .await
                .unwrap();
            }
        }

        let mut dec = Cea608::new();
        let mut erased = false;
        for f in &sink.aus {
            for t in extract_cc_data(f.domain.as_system_slice().unwrap(), VideoCodec::H264) {
                erased |= (t.b0 & 0x7F, t.b1 & 0x7F) == (0x14, 0x2C);
                dec.push_pair(t.b0, t.b1, f.timing.pts_ns);
            }
        }
        dec.flush(100 * frame_dur);
        assert!(!erased, "no EDM after a word's cue ends");
        let cues = dec.take_cues();
        assert_eq!(
            cues.last().map(|cue| cue.text.as_str()),
            Some("live words stay")
        );
    }

    #[test]
    fn inserts_sei_before_the_first_vcl_slice() {
        // The SEI NAL must precede the VCL slice: an AUD-led AU keeps the AUD first.
        let mut au = vec![0x00, 0x00, 0x00, 0x01, 0x09, 0x10]; // AUD (type 9)
        au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x65, 0x88]); // IDR slice (type 5)
        let off = vcl_start(&au, VideoCodec::H264).unwrap();
        assert_eq!(off, 6, "first VCL slice starts after the 6-byte AUD NAL");
    }

    #[tokio::test]
    async fn requires_configure() {
        let mut el = CcInsert::new();
        let mut sink = RecordingSink::default();
        // The video pad before configure is NotConfigured (no codec for the SEI).
        assert!(el
            .process(CcInsert::VIDEO, video_frame(0), &mut sink)
            .await
            .is_err());
    }

    #[tokio::test]
    async fn round_trips_a_708_caption_through_insert_then_extract() {
        // The CEA-708 mode authors DTVCC into the SEI; extract + decode the output
        // through the 708 decoder and recover the text.
        let mut el = CcInsert::cea708(1);
        el.configure_pipeline(CcInsert::VIDEO, &h264_caps())
            .unwrap();
        el.configure_pipeline(
            CcInsert::CUE,
            &Caps::Text {
                format: TextFormat::Utf8,
            },
        )
        .unwrap();
        let mut sink = RecordingSink::default();

        el.process(
            CcInsert::CUE,
            cue_frame("HI 708", 0, 1_000_000_000),
            &mut sink,
        )
        .await
        .unwrap();
        let frame_dur = 33_000_000u64;
        for n in 0..40u64 {
            el.process(CcInsert::VIDEO, video_frame(n * frame_dur), &mut sink)
                .await
                .unwrap();
        }

        let mut dec = Cea708::new();
        for f in &sink.aus {
            let Some(s) = f.domain.as_system_slice() else {
                continue;
            };
            for t in extract_cc_data(s, VideoCodec::H264) {
                dec.push_triple(t.cc_type, t.b0, t.b1, f.timing.pts_ns);
            }
        }
        dec.flush(100 * frame_dur);
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1, "the inserted 708 caption is recovered");
        assert_eq!(cues[0].text, "HI 708");
    }

    #[tokio::test]
    async fn untimed_video_drops_caption_and_flags_it() {
        // The untimed-video failure: the cue arrives only after every video frame
        // (as a pts=0 source makes the PTS merge do), so it is never carried. The
        // output has no real captions, and the element flags the drop rather than
        // emitting a caption-free stream silently.
        let mut el = CcInsert::new();
        el.configure_pipeline(CcInsert::VIDEO, &h264_caps())
            .unwrap();
        el.configure_pipeline(
            CcInsert::CUE,
            &Caps::Text {
                format: TextFormat::Utf8,
            },
        )
        .unwrap();
        let mut sink = RecordingSink::default();

        // All video frames first (no cue yet -> null padding), then the cue, then Eos.
        for n in 0..5u64 {
            el.process(CcInsert::VIDEO, video_frame(n * 33_000_000), &mut sink)
                .await
                .unwrap();
        }
        el.process(
            CcInsert::CUE,
            cue_frame("LATE", 0, 1_000_000_000),
            &mut sink,
        )
        .await
        .unwrap();
        el.process(CcInsert::VIDEO, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        el.process(CcInsert::CUE, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();

        // No caption byte reached any access unit (every SEI is a null pair).
        for f in &sink.aus {
            let Some(s) = f.domain.as_system_slice() else {
                continue;
            };
            assert!(extract_cc_data(s, VideoCodec::H264)
                .iter()
                .all(|t| (t.b0 & 0x7F) == 0));
        }
        assert!(el.warned, "the silent caption drop is flagged");
    }
}
