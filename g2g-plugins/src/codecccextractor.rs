// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use core::future::Future;
use core::marker::PhantomData;
use core::pin::Pin;

use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ClosedCaptionFormat, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    Segment,
};

use crate::access_unit::lowers_start;
use crate::cea::{extract_cc_data, write_cc_data};
use crate::h264parse::H264Codec;
use crate::h265parse::H265Codec;
use crate::nalparse::{NalCodec, NalParse};
use crate::presentationorder::PresentationOrder;

pub type H264CcExtractor = CodecCcExtractor<H264Codec>;
pub type H265CcExtractor = CodecCcExtractor<H265Codec>;

pub struct CodecCcExtractor<C: NalCodec> {
    codec: PhantomData<C>,
    order: PresentationOrder<PictureCaptions>,
    configured: bool,
    caps_emitted: bool,
    sequence: u64,
    last_segment: Option<Segment>,
}

struct PictureCaptions {
    timing: FrameTiming,
    cc_data: Vec<u8>,
}

impl<C: NalCodec> fmt::Debug for CodecCcExtractor<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodecCcExtractor")
            .field("codec", &C::CODEC)
            .field("configured", &self.configured)
            .field("sequence", &self.sequence)
            .finish()
    }
}

impl<C: NalCodec> Default for CodecCcExtractor<C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C: NalCodec> CodecCcExtractor<C> {
    const OUTPUT_CAPS: Caps = Caps::ClosedCaption {
        format: ClosedCaptionFormat::Cea708,
    };

    pub fn new() -> Self {
        Self {
            codec: PhantomData,
            order: PresentationOrder::new(C::CODEC),
            configured: false,
            caps_emitted: false,
            sequence: 0,
            last_segment: None,
        }
    }

    async fn emit(
        &mut self,
        shown: Vec<PictureCaptions>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        for picture in shown {
            if !self.caps_emitted {
                out.push(PipelinePacket::CapsChanged(Self::OUTPUT_CAPS))
                    .await?;
                self.caps_emitted = true;
            }
            let timing = picture.timing;
            if !picture.cc_data.is_empty() {
                let frame = Frame::from_system_bytes(picture.cc_data, timing, self.sequence);
                self.sequence += 1;
                out.push(PipelinePacket::DataFrame(frame)).await?;
            } else if let Some(pts_ns) = timing.pts() {
                out.push(PipelinePacket::Gap {
                    pts_ns,
                    duration_ns: timing.duration_ns,
                })
                .await?;
            }
        }
        Ok(())
    }
}

impl<C: NalCodec> AsyncElement for CodecCcExtractor<C> {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&NalParse::<C>::any_caps())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Mapping(Vec::from([(
            CapsSet::one(NalParse::<C>::any_caps()),
            CapsSet::one(Self::OUTPUT_CAPS),
        )]))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        match absolute_caps {
            Caps::CompressedVideo { codec, .. } if *codec == C::CODEC => {
                self.configured = true;
                Ok(ConfigureOutcome::Accepted)
            }
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "In-band closed-caption extractor",
            "Codec/Video/Filter",
            "Takes the cc_data out of each access unit's SEI and sends it on as a caption stream in display order",
            crate::AARON_BOXER,
        )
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
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let Some(access_unit) = frame.domain.as_system_slice() else {
                        return Err(G2gError::UnsupportedDomain);
                    };
                    let captions = PictureCaptions {
                        timing: FrameTiming {
                            dts_ns: FrameTiming::DTS_NONE,
                            ..frame.timing
                        },
                        cc_data: write_cc_data(&extract_cc_data(access_unit, C::CODEC)),
                    };
                    let shown = self.order.push(access_unit, &frame.timing, captions);
                    self.emit(shown, out).await
                }
                PipelinePacket::CapsChanged(_) => Ok(()),
                PipelinePacket::Flush => {
                    self.order.clear();
                    out.push(PipelinePacket::Flush).await.map(|_| ())
                }
                PipelinePacket::Eos => {
                    let shown = self.order.flush();
                    self.emit(shown, out).await
                }
                PipelinePacket::Segment(segment) => {
                    let same_timeline = self
                        .last_segment
                        .is_some_and(|last| lowers_start(&last, &segment));
                    // the held captions are timed by the segment before this one
                    if !same_timeline {
                        let shown = self.order.finish_timeline();
                        self.emit(shown, out).await?;
                    }
                    self.last_segment = Some(segment);
                    out.push(PipelinePacket::Segment(segment)).await.map(|_| ())
                }
                gap @ PipelinePacket::Gap { .. } => {
                    let shown = self.order.flush();
                    self.emit(shown, out).await?;
                    out.push(gap).await.map(|_| ())
                }
                other => out.push(other).await.map(|_| ()),
            }
        })
    }
}

impl<C: NalCodec> PadTemplates for CodecCcExtractor<C> {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(NalParse::<C>::any_caps())),
            PadTemplate::source(CapsSet::one(Self::OUTPUT_CAPS)),
        ])
    }
}
