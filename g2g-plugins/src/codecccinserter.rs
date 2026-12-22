// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::future::Future;
use core::marker::PhantomData;
use core::pin::Pin;

use g2g_core::memory::SystemSlice;
use g2g_core::meta::CaptionMeta;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    MemoryDomain, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec,
};

use crate::captionedunits::{with_captions, CaptionedUnits};
use crate::cea::{is_cc_data_message, CcTriple};
use crate::h264parse::H264Codec;
use crate::h265parse::H265Codec;
use crate::nalparse::{NalCodec, NalParse};
use crate::sei::without_messages;

pub type H264CcInserter = CodecCcInserter<H264Codec>;
pub type H265CcInserter = CodecCcInserter<H265Codec>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptionMetaOrder {
    Decode,
    Display,
}

const DECODE: &str = "decode";
const DISPLAY: &str = "display";

static CODEC_CC_INSERTER_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "caption-meta-order",
        PropKind::Str,
        "decode when each buffer has its own picture's captions, display when the captions are in display order whatever buffer they came on",
    )
    .with_default(DECODE)
    .with_enum_values("decode | display"),
    PropertySpec::new(
        "remove-caption-meta",
        PropKind::Bool,
        "remove the caption meta from the video frames sent on",
    )
    .with_default("false"),
];

pub struct CodecCcInserter<C: NalCodec> {
    codec: PhantomData<C>,
    units: CaptionedUnits,
    meta_order: CaptionMetaOrder,
    remove_caption_meta: bool,
    // in the order the buffers came, for `CaptionMetaOrder::Display`
    captions: VecDeque<Vec<CcTriple>>,
    configured: bool,
}

impl<C: NalCodec> fmt::Debug for CodecCcInserter<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodecCcInserter")
            .field("codec", &C::CODEC)
            .field("meta_order", &self.meta_order)
            .field("remove_caption_meta", &self.remove_caption_meta)
            .finish()
    }
}

impl<C: NalCodec> Default for CodecCcInserter<C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C: NalCodec> CodecCcInserter<C> {
    pub fn new() -> Self {
        Self {
            codec: PhantomData,
            units: CaptionedUnits::new(C::CODEC),
            meta_order: CaptionMetaOrder::Decode,
            remove_caption_meta: false,
            captions: VecDeque::new(),
            configured: false,
        }
    }
}

impl<C: NalCodec> AsyncElement for CodecCcInserter<C> {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&NalParse::<C>::any_caps())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(CapsSet::one(NalParse::<C>::any_caps()))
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
            "In-band closed-caption inserter",
            "Codec/Video/Filter",
            "Writes each frame's CaptionMeta into its access unit's SEI, in place of the captions already there",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        CODEC_CC_INSERTER_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "caption-meta-order" if self.configured => return Err(PropError::NotWhileRunning),
            "caption-meta-order" => {
                self.meta_order = match value.as_str().ok_or(PropError::Type)? {
                    DECODE => CaptionMetaOrder::Decode,
                    DISPLAY => CaptionMetaOrder::Display,
                    _ => return Err(PropError::Value),
                };
            }
            "remove-caption-meta" => {
                self.remove_caption_meta = value.as_bool().ok_or(PropError::Type)?;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "caption-meta-order" => Some(PropValue::Str(String::from(match self.meta_order {
                CaptionMetaOrder::Decode => DECODE,
                CaptionMetaOrder::Display => DISPLAY,
            }))),
            "remove-caption-meta" => Some(PropValue::Bool(self.remove_caption_meta)),
            _ => None,
        }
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
            let captions = &mut self.captions;
            match packet {
                PipelinePacket::DataFrame(mut frame) => {
                    let of_this_buffer: Vec<CcTriple> = frame
                        .meta
                        .get::<CaptionMeta>()
                        .map(|meta| meta.iter().map(|triple| CcTriple::from(*triple)).collect())
                        .unwrap_or_default();
                    if self.remove_caption_meta {
                        frame.meta.remove::<CaptionMeta>();
                    }
                    let without_captions = frame.domain.as_system_slice().and_then(|access_unit| {
                        without_messages(access_unit, C::CODEC, is_cc_data_message)
                    });
                    if let Some(bytes) = without_captions {
                        frame.domain =
                            MemoryDomain::System(SystemSlice::from_boxed(bytes.into_boxed_slice()));
                    }
                    match self.meta_order {
                        CaptionMetaOrder::Decode => {
                            let frame = with_captions(frame, &of_this_buffer, C::CODEC);
                            out.push(PipelinePacket::DataFrame(frame)).await.map(|_| ())
                        }
                        CaptionMetaOrder::Display => {
                            captions.push_back(of_this_buffer);
                            let next = |_: &_| captions.pop_front().unwrap_or_default();
                            self.units.push(frame, next, out).await
                        }
                    }
                }
                PipelinePacket::Flush => {
                    self.units.clear();
                    captions.clear();
                    out.push(PipelinePacket::Flush).await.map(|_| ())
                }
                PipelinePacket::Eos => {
                    let next = |_: &_| captions.pop_front().unwrap_or_default();
                    self.units.finish(next, out).await
                }
                other => self.units.push_packet(other, out).await,
            }
        })
    }
}

impl<C: NalCodec> PadTemplates for CodecCcInserter<C> {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(NalParse::<C>::any_caps())),
            PadTemplate::source(CapsSet::one(NalParse::<C>::any_caps())),
        ])
    }
}
