// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Closed-caption extraction element (`no_std`): tap a compressed
//! H.264 / H.265 / MPEG-2 video stream, mine the in-band closed-caption `cc_data`
//! triples from each access unit (SEI, or MPEG-2 picture `user_data`), decode the
//! selected service, and emit timed
//! `Caps::Text{Utf8}` cues, one frame per cue (the same shape `crate::subparse`
//! emits, so a `TextOverlay` / text sink consumes either interchangeably).
//!
//! It also takes a `Caps::ClosedCaption` link, where the caption data is
//! already its own elementary stream (an MP4 `c608` / `c708` raw-caption track a
//! demuxer split out): those frames carry the same `cc_data` triples, so only the
//! mining step differs and the decode below it is identical.
//!
//! Closed captions ride *inside* the compressed bitstream rather than in a
//! container text track (see [`crate::cea`]), so this element sits on the
//! compressed-video link, in parallel with the decoder: tee the parser output,
//! send one branch to the decoder and the other to `CcExtract`. It consumes the
//! access units (it is a branch leaf, not a pass-through), runs
//! [`extract_cc_data`] on each, and drives the
//! CEA-608 or CEA-708 state machine selected at construction
//! ([`CcSource`]; default CEA-608 CC1).

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ClosedCaptionFormat, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    PropError, PropKind, PropValue, PropertySpec, Segment, TextFormat, VideoCodec,
};

use crate::access_unit::lowers_start;
pub use crate::cea::CcSource;
use crate::cea::{extract_cc_data, parse_cc_data, CaptionDecoder, CcTriple, Cea608Channel};
use crate::presentationorder::PresentationOrder;
use crate::subparse::{frame_of_cue, Cue};

use core::future::Future;
use core::pin::Pin;

/// Closed-caption extraction element: a compressed `H.264` / `H.265` / `MPEG-2`
/// video stream
/// (or a demuxed `Caps::ClosedCaption` raw-caption track) in, timed
/// `Caps::Text{Utf8}` cue frames out. See the module docs for the teed-branch
/// topology. The service selection ([`CcSource`]) and decode are the shared
/// [`CaptionDecoder`].
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::cea::Cea608Channel;
/// use g2g_plugins::ccextract::CcExtract;
///
/// let cc1 = CcExtract::cea608(Cea608Channel::Cc1);
/// let service1 = CcExtract::cea708(1);
/// ```
#[derive(Debug)]
pub struct CcExtract {
    decoder: CaptionDecoder,
    /// Where the caption triples come from, fixed at `configure_pipeline`.
    input: Option<CcInput>,
    /// In-band captions follow decode order in the bitstream, and a caption's
    /// bytes are spread over the pictures in display order.
    order: Option<PresentationOrder<TimedTriples>>,
    /// Whether the output `Caps::Text{Utf8}` has been announced downstream.
    caps_emitted: bool,
    /// The most recent access unit's PTS, the end time used to flush a still-shown
    /// caption at `Eos`.
    last_pts: u64,
    sequence: u64,
    last_segment: Option<Segment>,
}

pub(crate) const OPEN_ENDED_PROPERTY: PropertySpec = PropertySpec::new(
    "open-ended",
    PropKind::Bool,
    "send a caption when it appears, without a duration, and an empty one when it is erased, \
     which an overlay on a live stream needs. A subtitle writer needs the default, one with \
     its duration once it is erased",
)
.with_default("false");
#[derive(Debug)]
struct TimedTriples {
    pts_ns: u64,
    triples: Vec<CcTriple>,
}

/// Where a frame's caption triples are mined from, decided by the caps the sink
/// pad negotiated: the SEI of a coded video stream, or a raw-caption track whose
/// frames are the `cc_data` triples themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CcInput {
    /// Mine each access unit's in-band caption blocks (`codec` selects the
    /// framing: H.264 / H.265 SEI, or MPEG-2 picture `user_data`).
    InBand(VideoCodec),
    /// The frame payload is already a packed `cc_data` triple stream.
    CcData,
}

impl Default for CcExtract {
    fn default() -> Self {
        Self::new()
    }
}

impl CcExtract {
    /// A fresh extractor rendering the default source (CEA-608 CC1).
    pub fn new() -> Self {
        Self::for_source(CcSource::default())
    }

    /// A fresh extractor rendering CEA-608 `channel` (CC1..CC4).
    pub fn cea608(channel: Cea608Channel) -> Self {
        Self::for_source(CcSource::Cea608(channel))
    }

    /// A fresh extractor rendering CEA-708 `service` (1 = primary).
    pub fn cea708(service: u8) -> Self {
        Self::for_source(CcSource::Cea708(service))
    }

    /// A fresh extractor rendering `source`.
    pub fn for_source(source: CcSource) -> Self {
        Self {
            decoder: CaptionDecoder::new(source),
            input: None,
            order: None,
            caps_emitted: false,
            last_pts: 0,
            sequence: 0,
            last_segment: None,
        }
    }

    pub fn with_open_ended(mut self, open_ended: bool) -> Self {
        self.decoder = CaptionDecoder::new(self.decoder.source()).with_open_ended(open_ended);
        self
    }

    /// What this element's sink pad takes: the compressed-video codecs whose SEI it
    /// mines, or a raw-caption track's `cc_data` stream.
    fn input_alternatives() -> CapsSet {
        CapsSet::from_alternatives(Vec::from([
            Caps::CompressedVideo {
                codec: VideoCodec::H264,
                width: g2g_core::Dim::Any,
                height: g2g_core::Dim::Any,
                framerate: g2g_core::Rate::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            },
            Caps::CompressedVideo {
                codec: VideoCodec::H265,
                width: g2g_core::Dim::Any,
                height: g2g_core::Dim::Any,
                framerate: g2g_core::Rate::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            },
            Caps::CompressedVideo {
                codec: VideoCodec::Mpeg2,
                width: g2g_core::Dim::Any,
                height: g2g_core::Dim::Any,
                framerate: g2g_core::Rate::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            },
            Caps::ClosedCaption {
                format: ClosedCaptionFormat::Cea608,
            },
            Caps::ClosedCaption {
                format: ClosedCaptionFormat::Cea708,
            },
        ]))
    }

    fn output_caps() -> Caps {
        Caps::Text {
            format: TextFormat::Utf8,
        }
    }

    fn decode(&mut self, shown: Vec<TimedTriples>) {
        for picture in shown {
            self.decoder.push_triples(&picture.triples, picture.pts_ns);
        }
    }
}

pub(crate) async fn push_decoded(
    out: &mut dyn OutputSink,
    decoder: &mut CaptionDecoder,
    caps_emitted: &mut bool,
    sequence: &mut u64,
) -> Result<(), G2gError> {
    push_cue_frames(out, decoder.take_cues(), caps_emitted, sequence).await?;
    if let Some(pts_ns) = decoder.decoded_through_ns() {
        // the next picture can change the caption, so only this one's time is covered
        out.push(PipelinePacket::Gap {
            pts_ns,
            duration_ns: 1,
        })
        .await?;
    }
    Ok(())
}

/// Emit a run of finished caption cues as `Caps::Text{Utf8}` `DataFrame`s, one per
/// cue, announcing the text caps before the first frame (tracked by
/// `caps_emitted`) and stamping each with `sequence`.
pub(crate) async fn push_cue_frames(
    out: &mut dyn OutputSink,
    cues: Vec<Cue>,
    caps_emitted: &mut bool,
    sequence: &mut u64,
) -> Result<(), G2gError> {
    for cue in cues {
        if !*caps_emitted {
            out.push(PipelinePacket::CapsChanged(Caps::Text {
                format: TextFormat::Utf8,
            }))
            .await?;
            *caps_emitted = true;
        }
        let timing = FrameTiming {
            pts_ns: cue.start_ns,
            duration_ns: cue.end_ns.saturating_sub(cue.start_ns),
            ..Default::default()
        };
        let frame = frame_of_cue(cue, timing, *sequence);
        *sequence += 1;
        out.push(PipelinePacket::DataFrame(frame)).await?;
    }
    Ok(())
}

impl AsyncElement for CcExtract {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match upstream_caps {
            Caps::CompressedVideo {
                codec: VideoCodec::H264 | VideoCodec::H265 | VideoCodec::Mpeg2,
                ..
            }
            | Caps::ClosedCaption { .. } => Ok(upstream_caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    /// Decoder-style: a compressed H.264 / H.265 / MPEG-2 stream (or a raw-caption track)
    /// in, plain UTF-8 text out, so the solver negotiates `Text{Utf8}` onto the
    /// downstream link whichever caption source the sink pad took.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::CompressedVideo {
                codec: VideoCodec::H264 | VideoCodec::H265 | VideoCodec::Mpeg2,
                ..
            }
            | Caps::ClosedCaption { .. } => CapsSet::one(Self::output_caps()),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        match absolute_caps {
            Caps::CompressedVideo {
                codec: codec @ (VideoCodec::H264 | VideoCodec::H265 | VideoCodec::Mpeg2),
                ..
            } => {
                let input = Some(CcInput::InBand(*codec));
                if self.input != input {
                    self.order = Some(PresentationOrder::new(*codec));
                }
                self.input = input;
                Ok(ConfigureOutcome::Accepted)
            }
            Caps::ClosedCaption { .. } => {
                self.input = Some(CcInput::CcData);
                self.order = None;
                Ok(ConfigureOutcome::Accepted)
            }
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Closed-caption extractor",
            "Codec/Parser/ClosedCaption",
            "Extracts CEA-608 / CEA-708 captions from H.264 / H.265 SEI, MPEG-2 user data, or a raw-caption track into timed UTF-8 text cues",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        &[OPEN_ENDED_PROPERTY]
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name != "open-ended" {
            return Err(PropError::Unknown);
        }
        let open_ended = value.as_bool().ok_or(PropError::Type)?;
        self.decoder = CaptionDecoder::new(self.decoder.source()).with_open_ended(open_ended);
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        (name == "open-ended").then_some(PropValue::Bool(self.decoder.is_open_ended()))
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let Some(input) = self.input else {
                return Err(G2gError::NotConfigured);
            };
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let pts_ns = frame.timing.pts_ns;
                    self.last_pts = self.last_pts.max(pts_ns);
                    if let Some(data) = frame.domain.as_system_slice() {
                        let timed = |triples| TimedTriples { pts_ns, triples };
                        // Drive the decoder from this frame's bytes; any newly
                        // finished cue is drained and emitted below.
                        let shown = match (input, &mut self.order) {
                            (CcInput::InBand(codec), Some(order)) => {
                                order.push(data, &frame.timing, timed(extract_cc_data(data, codec)))
                            }
                            _ => Vec::from([timed(parse_cc_data(data))]),
                        };
                        self.decode(shown);
                    }
                }
                // The output caps are negotiated up front (DerivedOutput) and
                // announced at the first cue; an inbound video caps change carries
                // no caption effect.
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Segment(segment) => {
                    let same_timeline = self
                        .last_segment
                        .is_some_and(|last| lowers_start(&last, &segment));
                    // the held captions are timed by the segment before this one
                    if !same_timeline {
                        let shown = self.order.as_mut().map(PresentationOrder::finish_timeline);
                        self.decode(shown.unwrap_or_default());
                        // a rate change goes on from the last picture, a loop goes back
                        let goes_back = segment.start <= self.last_pts;
                        if goes_back {
                            self.decoder.erase_shown_caption(self.last_pts);
                        } else {
                            self.decoder.end_shown_caption(self.last_pts);
                        }
                        push_decoded(
                            out,
                            &mut self.decoder,
                            &mut self.caps_emitted,
                            &mut self.sequence,
                        )
                        .await?;
                        if goes_back {
                            self.decoder.reset();
                        } else {
                            self.decoder.restart_timeline();
                        }
                        self.last_pts = 0;
                    }
                    self.last_segment = Some(segment);
                    out.push(PipelinePacket::Segment(segment)).await?;
                    return Ok(());
                }
                PipelinePacket::Flush => {
                    self.decoder.reset();
                    if let Some(order) = &mut self.order {
                        order.clear();
                    }
                    self.last_pts = 0;
                    out.push(PipelinePacket::Flush).await?;
                }
                // Finalize a still-shown caption at the last access unit's PTS; the
                // runner arm forwards the trailing Eos.
                PipelinePacket::Eos => {
                    let still_waiting = self.order.as_mut().map(PresentationOrder::flush);
                    self.decode(still_waiting.unwrap_or_default());
                    self.decoder.flush(self.last_pts);
                }
                other => {
                    out.push(other).await?;
                }
            }
            push_decoded(
                out,
                &mut self.decoder,
                &mut self.caps_emitted,
                &mut self.sequence,
            )
            .await
        })
    }
}

impl PadTemplates for CcExtract {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(Self::input_alternatives()),
            PadTemplate::source(CapsSet::one(Self::output_caps())),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cea::CcTriple;
    use crate::testutil::CollectSink;
    use alloc::vec;
    use g2g_core::frame::Frame;

    // A recording sink that captures the emitted packets so a test can assert on
    // the cue frames the element produced.

    /// The text payload of each emitted `DataFrame`, in order.
    fn cue_texts(sink: &CollectSink) -> Vec<(u64, u64, alloc::string::String)> {
        sink.packets
            .iter()
            .filter_map(|p| match p {
                PipelinePacket::DataFrame(f) => {
                    if let Some(s) = f.domain.as_system_slice() {
                        let text = alloc::string::String::from_utf8_lossy(s).into_owned();
                        Some((f.timing.pts_ns, f.timing.duration_ns, text))
                    } else {
                        None
                    }
                }
                _ => None,
            })
            .collect()
    }

    /// Build an H.264 access unit: a single SEI NAL carrying a `GA94` `cc_data`
    /// block of `triples`, Annex-B framed. Mirrors the `cea` test fixture.
    fn h264_au_with_triples(triples: &[CcTriple]) -> Vec<u8> {
        // ATSC1 user-data: GA94 user-identifier, type 0x03 (cc_data).
        let mut payload = vec![0xB5, 0x00, 0x31]; // itu-t-t35 country + provider (GA94 below)
        payload.extend_from_slice(&[0x47, 0x41, 0x39, 0x34]); // "GA94"
        payload.push(0x03); // user_data_type_code = cc_data
                            // cc_data header: process_cc_data_flag(0x40) | cc_count, then em_data 0xFF.
        let cc_count = triples.len() as u8;
        payload.push(0x40 | (cc_count & 0x1F));
        payload.push(0xFF);
        for t in triples {
            // marker bits 0xF8 | cc_valid(0x04) | cc_type(0..3).
            payload.push(0xF8 | 0x04 | (t.cc_type & 0x03));
            payload.push(t.b0);
            payload.push(t.b1);
        }
        payload.push(0xFF); // marker

        // SEI message: payloadType 4 (user_data_registered_itu_t_t35), size, payload.
        let mut sei = vec![0x04, payload.len() as u8];
        sei.extend_from_slice(&payload);
        sei.push(0x80); // rbsp_trailing

        // SEI NAL (type 6) + Annex-B start code.
        let mut au = vec![0x00, 0x00, 0x00, 0x01, 0x06];
        au.extend_from_slice(&sei);
        au
    }

    fn h264_caps() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: g2g_core::Dim::Any,
            height: g2g_core::Dim::Any,
            framerate: g2g_core::Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    fn data_frame(au: Vec<u8>, pts: u64) -> PipelinePacket {
        let frame = Frame::from_system_bytes(
            au,
            FrameTiming {
                pts_ns: pts,
                ..Default::default()
            },
            0,
        );
        PipelinePacket::DataFrame(frame)
    }

    #[test]
    fn negotiates_video_in_text_out() {
        let el = CcExtract::new();
        assert_eq!(el.intercept_caps(&h264_caps()).unwrap(), h264_caps());
        assert!(el
            .intercept_caps(&Caps::Text {
                format: TextFormat::Utf8
            })
            .is_err());
        let derived = match el.caps_constraint_as_transform() {
            CapsConstraint::DerivedOutput(f) => f(&h264_caps()),
            _ => panic!("expected DerivedOutput"),
        };
        assert_eq!(derived.alternatives(), &[CcExtract::output_caps()]);
    }

    #[tokio::test]
    async fn extracts_a_608_pop_on_caption() {
        // A CEA-608 CC1 pop-on caption (RCL, write "HI", EOC to display) then EDM
        // to erase, fed as field-1 (`cc_type` 0) triples over two access units.
        let mut el = CcExtract::new();
        el.configure_pipeline(&h264_caps()).expect("accepts H.264");
        let mut sink = CollectSink::default();

        // RCL (0x14 0x20) resume caption loading; 'H','I'; EOC (0x14 0x2F) display.
        let au1 = h264_au_with_triples(&[
            CcTriple {
                cc_type: 0,
                b0: 0x14,
                b1: 0x20,
            },
            CcTriple {
                cc_type: 0,
                b0: b'H',
                b1: b'I',
            },
            CcTriple {
                cc_type: 0,
                b0: 0x14,
                b1: 0x2F,
            },
        ]);
        el.process(data_frame(au1, 1_000), &mut sink).await.unwrap();
        // EDM (0x14 0x2C) erase displayed memory ends the caption.
        let au2 = h264_au_with_triples(&[CcTriple {
            cc_type: 0,
            b0: 0x14,
            b1: 0x2C,
        }]);
        el.process(data_frame(au2, 5_000), &mut sink).await.unwrap();

        let cues = cue_texts(&sink);
        assert_eq!(cues.len(), 1, "one finished caption");
        assert_eq!(cues[0].2, "HI");
        assert_eq!(cues[0].0, 1_000); // started at the EOC access unit
        assert_eq!(cues[0].0 + cues[0].1, 5_000); // ended at the EDM access unit
                                                  // The output caps are announced before the first cue frame.
        assert!(matches!(
            sink.packets.first(),
            Some(PipelinePacket::CapsChanged(Caps::Text {
                format: TextFormat::Utf8
            }))
        ));
    }

    #[tokio::test]
    async fn renders_only_the_selected_708_service() {
        // The element selects CEA-708 service 1; a field-1 608 triple in the same
        // stream must not produce a cue.
        let mut el = CcExtract::cea708(1);
        el.configure_pipeline(&h264_caps()).expect("accepts H.264");
        let mut sink = CollectSink::default();
        // A lone 608 pair (no 708 packet) yields nothing from the 708 decoder.
        let au = h264_au_with_triples(&[CcTriple {
            cc_type: 0,
            b0: b'H',
            b1: b'I',
        }]);
        el.process(data_frame(au, 1_000), &mut sink).await.unwrap();
        el.process(PipelinePacket::Eos, &mut sink).await.unwrap();
        assert!(cue_texts(&sink).is_empty());
    }

    #[tokio::test]
    async fn requires_configure() {
        let mut el = CcExtract::new();
        let mut sink = CollectSink::default();
        let au = h264_au_with_triples(&[CcTriple {
            cc_type: 0,
            b0: b'H',
            b1: b'I',
        }]);
        // Processing before configure_pipeline is a NotConfigured error.
        assert!(el.process(data_frame(au, 0), &mut sink).await.is_err());
    }
}
