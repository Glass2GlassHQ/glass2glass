// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::task::{Context, Poll};

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
use crate::av1dpb::{
    split_av1_pictures, Av1Picture, AV1_DAMAGE_REFUSALS, MISSING_AV1_SEQUENCE_HEADER,
};
#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
use crate::av1frameheader::Av1SequenceHeader;
use crate::decoderecovery::{frames_to_recover, DecodeErrorRecovery};
use crate::decoderinputs::DecoderInputs;
use crate::displayorder::{PictureMeta, ReorderBuffer, TimedPicture};
use crate::h264dpb::{
    split_h264_pictures, H264ParameterSetTable, H264Picture, H264_DAMAGE_REFUSALS,
    MISSING_PARAMETER_SET,
};
use crate::h264parse::H264Sps;
#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
use crate::h265dpb::{split_h265_pictures, H265_DAMAGE_REFUSALS};
#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
use crate::h265parametersets::{
    H265ParameterSetTable, H265ParameterSets, H265Picture, MISSING_H265_PARAMETER_SET,
};
use crate::heldpictures::HeldPictures;
use crate::inputstamp::InputStamp;
use crate::streamrefused::StreamRefused;
use g2g_core::frame::Frame;
use g2g_core::log::{ClockTime, Target};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AllocationParams, AsyncElement, BitstreamAlignment, Caps, CapsConstraint, CapsSet, Colorimetry,
    ConfigureOutcome, Dim, ElementMetadata, FrameTiming, G2gError, Interlace, MemoryDomain,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PixelAspect, PropError, PropKind,
    PropValue, PropertySpec, Rate, RawVideoFormat, VideoCodec,
};

#[derive(Debug, Clone, Copy)]
pub struct StreamProperties {
    pub format: RawVideoFormat,
    pub colorimetry: Colorimetry,
    pub reorder_depth: usize,
}

pub trait HardwareCodec: Send + 'static {
    const CODEC: VideoCodec;
    const OUTPUT_FORMATS: &'static [RawVideoFormat];
    // what a lost or corrupt packet leaves behind, which the next keyframe repairs
    const DAMAGE_REFUSALS: &'static [StreamRefused];
    const MISSING_PARAMETER_SET: StreamRefused;
    const PROPERTIES: &'static [PropertySpec];
    type ParameterSets: Default + Send;
    type Parameters;
    type Picture<'s>;

    fn has_parameter_sets(sets: &Self::ParameterSets) -> bool;
    fn split_pictures<'s>(
        sets: &mut Self::ParameterSets,
        access_unit: &'s [u8],
    ) -> Result<Vec<Self::Picture<'s>>, StreamRefused>;
    fn parameters<'p>(picture: &'p Self::Picture<'_>) -> &'p Self::Parameters;
    fn stream_properties(parameters: &Self::Parameters) -> StreamProperties;
}

#[derive(Debug)]
pub struct H264;

#[derive(Debug, Default)]
pub struct H264StreamSets(H264ParameterSetTable);

impl HardwareCodec for H264 {
    const CODEC: VideoCodec = VideoCodec::H264;
    const OUTPUT_FORMATS: &'static [RawVideoFormat] = &[RawVideoFormat::Nv12];
    const DAMAGE_REFUSALS: &'static [StreamRefused] = &H264_DAMAGE_REFUSALS;
    const MISSING_PARAMETER_SET: StreamRefused = MISSING_PARAMETER_SET;
    const PROPERTIES: &'static [PropertySpec] = REORDERING_DEC_PROPERTIES;
    type ParameterSets = H264StreamSets;
    type Parameters = H264Sps;
    type Picture<'s> = H264Picture<'s>;

    fn has_parameter_sets(sets: &H264StreamSets) -> bool {
        !sets.0.sps.is_empty() && !sets.0.pps.is_empty()
    }

    fn split_pictures<'s>(
        sets: &mut H264StreamSets,
        access_unit: &'s [u8],
    ) -> Result<Vec<H264Picture<'s>>, StreamRefused> {
        split_h264_pictures(&mut sets.0, access_unit)
    }

    fn parameters<'p>(picture: &'p H264Picture<'_>) -> &'p H264Sps {
        &picture.sps
    }

    fn stream_properties(sps: &H264Sps) -> StreamProperties {
        StreamProperties {
            format: RawVideoFormat::Nv12,
            colorimetry: Colorimetry::from_cicp(
                sps.color_primaries,
                sps.transfer_characteristics,
                sps.matrix_coefficients,
                sps.video_full_range_flag,
            ),
            reorder_depth: usize::from(sps.reorder_depth()),
        }
    }
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[derive(Debug)]
pub struct H265;

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[derive(Debug, Default)]
pub struct H265StreamSets {
    sets: H265ParameterSetTable,
    // an end-of-sequence NAL unit ended the last access unit, before any next picture
    end_of_sequence_pending: bool,
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
impl HardwareCodec for H265 {
    const CODEC: VideoCodec = VideoCodec::H265;
    const OUTPUT_FORMATS: &'static [RawVideoFormat] = &[RawVideoFormat::Nv12, RawVideoFormat::P010];
    const DAMAGE_REFUSALS: &'static [StreamRefused] = &H265_DAMAGE_REFUSALS;
    const MISSING_PARAMETER_SET: StreamRefused = MISSING_H265_PARAMETER_SET;
    const PROPERTIES: &'static [PropertySpec] = REORDERING_DEC_PROPERTIES;
    type ParameterSets = H265StreamSets;
    type Parameters = H265ParameterSets;
    type Picture<'s> = H265Picture<'s>;

    fn has_parameter_sets(stream: &H265StreamSets) -> bool {
        stream.sets.first_complete().is_some()
    }

    fn split_pictures<'s>(
        stream: &mut H265StreamSets,
        access_unit: &'s [u8],
    ) -> Result<Vec<H265Picture<'s>>, StreamRefused> {
        split_h265_pictures(
            &mut stream.sets,
            &mut stream.end_of_sequence_pending,
            access_unit,
            |_| Ok(()),
        )
    }

    fn parameters<'p>(picture: &'p H265Picture<'_>) -> &'p H265ParameterSets {
        &picture.sets
    }

    fn stream_properties(sets: &H265ParameterSets) -> StreamProperties {
        let sps = &sets.sps;
        StreamProperties {
            format: if sps.bit_depth_luma_minus8 == 0 {
                RawVideoFormat::Nv12
            } else {
                RawVideoFormat::P010
            },
            colorimetry: Colorimetry::from_cicp(
                sps.color_primaries,
                sps.transfer_characteristics,
                sps.matrix_coefficients,
                sps.video_full_range_flag,
            ),
            reorder_depth: sps.max_num_reorder_pics(),
        }
    }
}

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[derive(Debug)]
pub struct Av1;

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[derive(Debug, Default)]
pub struct Av1StreamSequence(Option<alloc::sync::Arc<Av1SequenceHeader>>);

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
impl HardwareCodec for Av1 {
    const CODEC: VideoCodec = VideoCodec::Av1;
    const OUTPUT_FORMATS: &'static [RawVideoFormat] = &[RawVideoFormat::Nv12, RawVideoFormat::P010];
    const DAMAGE_REFUSALS: &'static [StreamRefused] = &AV1_DAMAGE_REFUSALS;
    const MISSING_PARAMETER_SET: StreamRefused = MISSING_AV1_SEQUENCE_HEADER;
    const PROPERTIES: &'static [PropertySpec] = &[];
    type ParameterSets = Av1StreamSequence;
    type Parameters = Av1SequenceHeader;
    type Picture<'s> = Av1Picture<'s>;

    fn has_parameter_sets(sequence: &Av1StreamSequence) -> bool {
        sequence.0.is_some()
    }

    fn split_pictures<'s>(
        sequence: &mut Av1StreamSequence,
        access_unit: &'s [u8],
    ) -> Result<Vec<Av1Picture<'s>>, StreamRefused> {
        split_av1_pictures(&mut sequence.0, access_unit)
    }

    fn parameters<'p>(picture: &'p Av1Picture<'_>) -> &'p Av1SequenceHeader {
        &picture.sequence
    }

    fn stream_properties(sequence: &Av1SequenceHeader) -> StreamProperties {
        // the pictures of an AV1 stream are shown in the order it codes them
        const NO_REORDER: usize = 0;
        let color = &sequence.color;
        StreamProperties {
            format: if color.bit_depth == 8 {
                RawVideoFormat::Nv12
            } else {
                RawVideoFormat::P010
            },
            colorimetry: Colorimetry::from_cicp(
                color.color_primaries,
                color.transfer_characteristics,
                color.matrix_coefficients,
                color.color_range,
            ),
            reorder_depth: NO_REORDER,
        }
    }
}

pub trait HardwareDecoder: Sized + Send + core::fmt::Debug {
    type Codec: HardwareCodec;
    type Picture: Send;
    type Error: core::fmt::Debug + From<StreamRefused>;
    const LOG_CATEGORY: &'static str;
    const OUTPUT_DOMAINS: DomainSet;

    fn metadata() -> ElementMetadata;
    // `picture` is the size the stream shows, when its caps have one
    fn is_supported(picture: Option<(u32, u32)>) -> bool;
    fn open() -> Result<Self, Self::Error>;
    // true before the first picture and once a picture has another size or DPB
    fn needs_new_session(
        &self,
        parameters: &<Self::Codec as HardwareCodec>::Parameters,
    ) -> Result<bool, Self::Error>;
    fn start_session(
        &mut self,
        parameters: &<Self::Codec as HardwareCodec>::Parameters,
        reorder_depth: usize,
    ) -> Result<(), Self::Error>;
    fn poll_free_picture(&self, cx: &mut Context<'_>) -> Poll<()>;
    // `None` for a picture the stream never shows, or not until its second field
    fn decode_picture(
        &mut self,
        picture: &<Self::Codec as HardwareCodec>::Picture<'_>,
    ) -> Result<Option<(PictureMeta, Self::Picture)>, Self::Error>;
    fn reset(&mut self);
    fn picture_extent(&self, picture: &Self::Picture) -> (u32, u32);
    fn output(
        &mut self,
        picture: Self::Picture,
        domain: MemoryDomainKind,
    ) -> Result<MemoryDomain, Self::Error>;
    fn stream_refusal(error: &Self::Error) -> Option<StreamRefused>;
    fn refused(error: Self::Error) -> G2gError;
}

const PICTURE_ENTERED_WITH_PTS: &str =
    "every picture leaving the reorder buffer entered it with a pts";

pub struct HardwareDec<B: HardwareDecoder> {
    decoder: Option<B>,
    out_domain: MemoryDomainKind,
    parameter_sets: <B::Codec as HardwareCodec>::ParameterSets,
    framerate: Rate,
    input_pixel_aspect: PixelAspect,
    stream: StreamProperties,
    reorder: ReorderBuffer<TimedPicture<B::Picture>>,
    // of the last picture that codes fields, so a deinterlacer keeps its window through the others
    latched_interlace: Interlace,
    low_latency: bool,
    // of the last access unit, when its last picture was not shown
    unshown_unit: Option<(FrameTiming, InputStamp)>,
    input_stamps: DecoderInputs,
    held_pictures: HeldPictures,
    recovery: DecodeErrorRecovery,
    last_caps: Option<Caps>,
    emitted: u64,
}

impl<B: HardwareDecoder> core::fmt::Debug for HardwareDec<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct(B::LOG_CATEGORY)
            .field("decoder", &self.decoder)
            .field("out_domain", &self.out_domain)
            .finish_non_exhaustive()
    }
}

impl<B: HardwareDecoder> Default for HardwareDec<B> {
    fn default() -> Self {
        Self::new()
    }
}

fn raw_caps(
    format: RawVideoFormat,
    width: Dim,
    height: Dim,
    framerate: Rate,
    colorimetry: Colorimetry,
    pixel_aspect: PixelAspect,
) -> Caps {
    Caps::RawVideo {
        format,
        width,
        height,
        framerate,
        interlace: Interlace::Any,
        colorimetry,
        pixel_aspect,
    }
}

fn compressed_caps(codec: VideoCodec) -> Caps {
    Caps::CompressedVideo {
        codec,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    }
}

impl<B: HardwareDecoder> HardwareDec<B> {
    pub fn new() -> Self {
        Self {
            decoder: None,
            out_domain: MemoryDomainKind::System,
            parameter_sets: Default::default(),
            framerate: Rate::Any,
            input_pixel_aspect: PixelAspect::Any,
            stream: StreamProperties {
                format: B::Codec::OUTPUT_FORMATS[0],
                colorimetry: Colorimetry::UNKNOWN,
                reorder_depth: 0,
            },
            reorder: ReorderBuffer::new(),
            low_latency: false,
            latched_interlace: Interlace::Any,
            unshown_unit: None,
            input_stamps: DecoderInputs::default(),
            held_pictures: HeldPictures::default(),
            recovery: DecodeErrorRecovery::default(),
            last_caps: None,
            emitted: 0,
        }
    }

    pub fn accepts_input(input: &Caps) -> bool {
        let Caps::CompressedVideo {
            codec,
            width,
            height,
            ..
        } = input
        else {
            return false;
        };
        let picture = match (width, height) {
            (Dim::Fixed(width), Dim::Fixed(height)) => Some((*width, *height)),
            _ => None,
        };
        *codec == B::Codec::CODEC && B::is_supported(picture)
    }

    #[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
    pub(crate) fn decoder(&self) -> Option<&B> {
        self.decoder.as_ref()
    }

    fn apply_reorder_depth(&mut self) {
        self.reorder.max_hold = self.stream.reorder_depth;
        self.reorder.low_latency = self.low_latency;
    }

    async fn prepare_session(
        &mut self,
        parameters: &<B::Codec as HardwareCodec>::Parameters,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let stream = B::Codec::stream_properties(parameters);
        let decoder = self.decoder.as_ref().ok_or(G2gError::NotConfigured)?;
        if decoder.needs_new_session(parameters).map_err(B::refused)? {
            // ffmpeg outputs every waiting picture before a size change too
            let held = self.reorder.flush();
            self.emit(held, out).await?;
            self.decoder
                .as_mut()
                .ok_or(G2gError::NotConfigured)?
                .start_session(parameters, stream.reorder_depth)
                .map_err(B::refused)?;
        }
        self.stream = stream;
        self.apply_reorder_depth();
        Ok(())
    }

    async fn decode(&mut self, frame: Frame, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let access_unit = frame.domain.require_system_slice(B::LOG_CATEGORY)?;
        let is_keyframe = || crate::annexb::au_is_keyframe(B::Codec::CODEC, access_unit);
        if !self.recovery.admits(is_keyframe) {
            return Ok(());
        }
        let frames_to_recover = || frames_to_recover(B::Codec::CODEC, access_unit);
        // H.265 CRA pictures and H.264 recovery points continue the picture order count
        if self
            .input_stamps
            .jumps_back(frame.timing.pts_ns, || frames_to_recover().is_some())
        {
            let held = self.reorder.flush();
            self.emit(held, out).await?;
            // intra refresh pictures reference the ones before them until the refresh is complete
            if frames_to_recover() == Some(0) {
                self.unshown_unit = None;
                self.decoder
                    .as_mut()
                    .ok_or(G2gError::NotConfigured)?
                    .reset();
            }
        }
        let pictures = match B::Codec::split_pictures(&mut self.parameter_sets, access_unit) {
            Ok(pictures) => pictures,
            // a stream joined between keyframes has slices before its first parameter sets
            Err(refused)
                if refused == B::Codec::MISSING_PARAMETER_SET
                    && !B::Codec::has_parameter_sets(&self.parameter_sets) =>
            {
                return Ok(());
            }
            Err(refused) => return self.decode_failed(refused.into()),
        };
        let timing = frame.timing;
        let mut input_stamp = Some(InputStamp::of(&frame));
        let mut ends_unshown = false;
        for picture in &pictures {
            self.prepare_session(B::Codec::parameters(picture), out)
                .await?;
            let decoder = self.decoder.as_mut().ok_or(G2gError::NotConfigured)?;
            core::future::poll_fn(|cx| decoder.poll_free_picture(cx)).await;
            let (meta, decoded) = match decoder.decode_picture(picture) {
                Ok(Some(decoded)) => decoded,
                Ok(None) => {
                    ends_unshown = true;
                    continue;
                }
                Err(error) => return self.decode_failed(error),
            };
            ends_unshown = false;
            // a frame whose first field came in the unit before is shown at that field's time
            let first_field_unit = self.unshown_unit.take().filter(|_| meta.is_field_pair);
            let (timing, stamp) = match first_field_unit {
                Some((timing, stamp)) => (timing, Some(stamp)),
                None => (timing, input_stamp.take()),
            };
            if let Some(stamp) = stamp {
                self.input_stamps.insert(timing.pts_ns, stamp);
            }
            // the reorder buffer releases every earlier picture ahead of this one
            if meta.is_keyframe {
                self.held_pictures.start_sequence();
            }
            self.held_pictures.fed(timing.pts_ns);
            let release = self.reorder.push(
                &meta,
                TimedPicture {
                    timing,
                    interlace: meta.interlace,
                    picture: decoded,
                },
            );
            for _ in release.dropped {
                let pts_ns = self
                    .held_pictures
                    .take_earliest()
                    .expect(PICTURE_ENTERED_WITH_PTS);
                self.input_stamps.take(pts_ns);
            }
            self.emit(release.output, out).await?;
        }
        self.unshown_unit = ends_unshown.then(|| (timing, input_stamp.take().unwrap_or_default()));
        self.recovery.decoded();
        Ok(())
    }

    fn decode_failed(&mut self, error: B::Error) -> Result<(), G2gError> {
        let damaged = B::stream_refusal(&error)
            .is_some_and(|refusal| B::Codec::DAMAGE_REFUSALS.contains(&refusal));
        if !damaged {
            return Err(B::refused(error));
        }
        g2g_core::g2g_warn!(
            Target::category(B::LOG_CATEGORY),
            "dropping pictures up to the next keyframe: {error:?}"
        );
        self.recovery.failed().map_err(|_| B::refused(error))?;
        self.unshown_unit = None;
        self.decoder
            .as_mut()
            .ok_or(G2gError::NotConfigured)?
            .reset();
        Ok(())
    }

    async fn emit(
        &mut self,
        pictures: Vec<TimedPicture<B::Picture>>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let decoder = self.decoder.as_mut().ok_or(G2gError::NotConfigured)?;
        for TimedPicture {
            timing,
            interlace,
            picture,
        } in pictures
        {
            if interlace.is_interleaved() {
                self.latched_interlace = interlace;
            }
            let timing = FrameTiming {
                pts_ns: self
                    .held_pictures
                    .take_earliest()
                    .expect(PICTURE_ENTERED_WITH_PTS),
                ..timing
            };
            let input = self.input_stamps.take(timing.pts_ns);
            if !input.segment_presents(timing.pts_ns) {
                g2g_core::g2g_log!(
                    Target::category(B::LOG_CATEGORY),
                    "dropping frame pts {} outside the segment",
                    ClockTime(timing.pts_ns)
                );
                continue;
            }
            self.input_stamps.send_segments_before(&input, out).await?;
            let (width, height) = decoder.picture_extent(&picture);
            let caps = Caps::RawVideo {
                format: self.stream.format,
                width: Dim::Fixed(width),
                height: Dim::Fixed(height),
                framerate: self.framerate.clone(),
                interlace: self.latched_interlace,
                colorimetry: self.stream.colorimetry,
                pixel_aspect: self.input_pixel_aspect,
            };
            if self.last_caps.as_ref() != Some(&caps) {
                out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                self.last_caps = Some(caps);
            }
            let domain = decoder
                .output(picture, self.out_domain)
                .map_err(B::refused)?;
            let frame = Frame {
                domain,
                timing: FrameTiming {
                    dts_ns: timing.pts_ns,
                    duration_ns: 0,
                    ..timing
                },
                sequence: self.emitted,
                meta: input.meta,
            };
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

impl<B: HardwareDecoder> PadTemplates for HardwareDec<B> {
    fn pad_templates() -> Vec<PadTemplate> {
        let outputs = B::Codec::OUTPUT_FORMATS
            .iter()
            .map(|&format| {
                raw_caps(
                    format,
                    Dim::Any,
                    Dim::Any,
                    Rate::Any,
                    Colorimetry::UNKNOWN,
                    PixelAspect::Any,
                )
            })
            .collect();
        Vec::from([
            PadTemplate::sink(CapsSet::from_alternatives(Vec::from([compressed_caps(
                B::Codec::CODEC,
            )]))),
            PadTemplate::source(CapsSet::from_alternatives(outputs)),
        ])
    }
}

impl<B: HardwareDecoder> AsyncElement for HardwareDec<B> {
    type ProcessFuture<'a>
        = core::pin::Pin<Box<dyn core::future::Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps
            .intersect(&compressed_caps(B::Codec::CODEC))
            .map_err(|_| G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::CompressedVideo {
                codec,
                width,
                height,
                framerate,
                pixel_aspect,
                ..
            } if *codec == B::Codec::CODEC => CapsSet::from_alternatives(
                B::Codec::OUTPUT_FORMATS
                    .iter()
                    .map(|&format| {
                        raw_caps(
                            format,
                            width.clone(),
                            height.clone(),
                            framerate.clone(),
                            Colorimetry::UNKNOWN,
                            *pixel_aspect,
                        )
                    })
                    .collect(),
            ),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn output_memory(&self) -> MemoryDomainKind {
        self.out_domain
    }

    fn output_domains(&self) -> DomainSet {
        B::OUTPUT_DOMAINS
    }

    fn configure_allocation(&mut self, params: &AllocationParams) {
        if let Ok(resolved) = params.clone().resolve_for_producer(B::OUTPUT_DOMAINS) {
            self.out_domain = resolved.domain;
        }
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::CompressedVideo {
            codec,
            framerate,
            pixel_aspect,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if *codec != B::Codec::CODEC {
            return Err(G2gError::CapsMismatch);
        }
        self.framerate = framerate.clone();
        self.input_pixel_aspect = *pixel_aspect;
        // configure runs again on every caps change, and pictures already sent belong to the open device
        if self.decoder.is_some() {
            return Ok(ConfigureOutcome::Accepted);
        }
        self.decoder = Some(B::open().map_err(B::refused)?);
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        B::metadata()
    }

    fn properties(&self) -> &'static [PropertySpec] {
        B::Codec::PROPERTIES
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if self.get_property(name).is_none() {
            return Err(PropError::Unknown);
        }
        match name {
            "low-latency" => {
                self.low_latency = value.as_bool().ok_or(PropError::Type)?;
                self.apply_reorder_depth();
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let exposed = B::Codec::PROPERTIES.iter().any(|spec| spec.name == name);
        match name {
            _ if !exposed => None,
            "low-latency" => Some(PropValue::Bool(self.low_latency)),
            _ => None,
        }
    }

    fn log_category(&self) -> &'static str {
        B::LOG_CATEGORY
    }

    fn take_reconfigure(&mut self) -> Option<g2g_core::Reconfigure> {
        self.recovery.take_keyframe_request()
    }

    fn latency(&self) -> g2g_core::query::LatencyReport {
        self.reorder.latency(0, self.framerate.clone())
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => self.decode(frame, out).await,
                PipelinePacket::CapsChanged(caps) => match &caps {
                    Caps::CompressedVideo {
                        codec,
                        pixel_aspect,
                        ..
                    } if *codec == B::Codec::CODEC => {
                        self.input_pixel_aspect = *pixel_aspect;
                        Ok(())
                    }
                    // the runner hands the element its own solved output caps before the first frame
                    Caps::RawVideo { format, .. } if B::Codec::OUTPUT_FORMATS.contains(format) => {
                        out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                        self.last_caps = Some(caps);
                        Ok(())
                    }
                    _ => Err(G2gError::CapsMismatch),
                },
                PipelinePacket::Eos => {
                    let held = self.reorder.flush();
                    self.reorder.reset();
                    self.emit(held, out).await?;
                    self.input_stamps.send_all_segments(out).await?;
                    out.push(PipelinePacket::Eos).await?;
                    Ok(())
                }
                PipelinePacket::Flush => {
                    if let Some(decoder) = self.decoder.as_mut() {
                        decoder.reset();
                    }
                    self.reorder.reset();
                    self.unshown_unit = None;
                    self.held_pictures.clear();
                    self.recovery = DecodeErrorRecovery::default();
                    self.last_caps = None;
                    self.input_stamps.flush(out).await?;
                    Ok(())
                }
                PipelinePacket::Segment(segment) => {
                    self.input_stamps.add_segment(segment, out).await?;
                    Ok(())
                }
                gap @ PipelinePacket::Gap { .. } => {
                    self.input_stamps.add_gap(gap, out).await?;
                    Ok(())
                }
                other => {
                    out.push(other).await?;
                    Ok(())
                }
            }
        })
    }
}

static REORDERING_DEC_PROPERTIES: &[PropertySpec] = &[PropertySpec::new(
    "low-latency",
    PropKind::Bool,
    "emit each picture as soon as its display position is certain, as gst's low-latency bump mode does",
)];
