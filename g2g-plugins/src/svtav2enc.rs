// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;
use core::ptr::NonNull;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::ffi::CString;
use alloc::string::String;
use alloc::vec::Vec;

use crate::av2obu::{stamp_decode_times, TemporalUnitSplitter, TimedUnit};
use crate::scte35::SpliceKeyframes;
use g2g_core::caps::{framerate_q16_to_fraction, ASSUMED_FRAMERATE_Q16};
use g2g_core::element::BoxFuture;
use g2g_core::log::short_type_name;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, BitstreamAlignment, Caps, CapsConstraint, CapsSet, Colorimetry, ConfigureOutcome,
    Dim, ElementMetadata, G2gError, HardwareError, Interlace, OutputSink, PadTemplate,
    PadTemplates, PipelinePacket, PixelAspect, PropError, PropKind, PropValue, PropertySpec, Rate,
    RawVideoFormat, VideoCodec,
};

#[allow(
    non_camel_case_types,
    non_upper_case_globals,
    non_snake_case,
    dead_code,
    unreachable_pub
)]
mod ffi {
    include!(concat!(env!("OUT_DIR"), "/svtav2_ffi.rs"));
}

const INPUT_FORMATS: [RawVideoFormat; 6] = [
    RawVideoFormat::I420,
    RawVideoFormat::I422,
    RawVideoFormat::I444,
    RawVideoFormat::I420p10,
    RawVideoFormat::I422p10,
    RawVideoFormat::I444p10,
];

const DEFAULT_PRESET: i8 = 5;
const AUTOMATIC_INTRA_PERIOD: i32 = -2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RateControl {
    LibraryDefault,
    ConstantRateFactor(u8),
    TargetKilobits(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Settings {
    preset: i8,
    rate_control: RateControl,
    intra_period_length: i32,
    level_of_parallelism: u32,
    parameters: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            preset: DEFAULT_PRESET,
            rate_control: RateControl::LibraryDefault,
            intra_period_length: AUTOMATIC_INTRA_PERIOD,
            level_of_parallelism: 0,
            parameters: String::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct InputVideo {
    format: RawVideoFormat,
    width: u32,
    height: u32,
    framerate: Rate,
    colorimetry: Colorimetry,
    pixel_aspect: PixelAspect,
}

impl InputVideo {
    fn output_caps(&self) -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::Av2,
            width: Dim::Fixed(self.width),
            height: Dim::Fixed(self.height),
            framerate: self.framerate.clone(),
            colorimetry: self.colorimetry,
            pixel_aspect: self.pixel_aspect,
            alignment: BitstreamAlignment::Unspecified,
        }
    }
}

#[derive(Debug, Default)]
pub struct SvtAv2Enc {
    settings: Settings,
    video: Option<InputVideo>,
    encoder: Option<SvtEncoder>,
    announced_caps: Option<Caps>,
    emitted: u64,
    input_arrivals: crate::ptsmap::PendingByPts<u64>,
    keyframe_requested: bool,
    splice_keyframes: SpliceKeyframes,
}

impl SvtAv2Enc {
    pub fn new() -> Self {
        Self::default()
    }

    async fn emit(
        &mut self,
        packets: Vec<TimedUnit>,
        caps: Caps,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let mut caps_sent = self.announced_caps.as_ref() == Some(&caps);
        let feedback = crate::encoder_base::emit_packets(
            &mut caps_sent,
            &mut self.emitted,
            &mut self.input_arrivals,
            packets,
            &caps,
            out,
        )
        .await?;
        if caps_sent {
            self.announced_caps = Some(caps);
        }
        self.keyframe_requested |= feedback.requests_keyframe();
        Ok(())
    }

    async fn finish_encoder(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let Some(encoder) = self.encoder.take() else {
            return Ok(());
        };
        let caps = encoder.video.output_caps();
        let packets = encoder.finish()?;
        self.emit(packets, caps, out).await
    }
}

fn check_svt(status: ffi::SvtErrorType) -> Result<(), G2gError> {
    if status == ffi::SVT_ErrorNone {
        Ok(())
    } else {
        Err(G2gError::Hardware(HardwareError::Other))
    }
}

fn zeroed_configuration() -> Box<ffi::SvtAv2EncConfiguration> {
    // SAFETY: the configuration is a C struct of integers, floats, bools and pointers, all valid as zero.
    Box::new(unsafe { core::mem::zeroed() })
}

fn apply_parameters(
    parameters: &str,
    configuration: &mut ffi::SvtAv2EncConfiguration,
) -> Result<(), PropError> {
    for parameter in parameters.split(':').filter(|entry| !entry.is_empty()) {
        let (name, value) = parameter.split_once('=').ok_or(PropError::Value)?;
        let name = CString::new(name).map_err(|_| PropError::Value)?;
        let value = CString::new(value).map_err(|_| PropError::Value)?;
        // SAFETY: `configuration` is writable and both strings end in a null byte and outlive the call.
        let status = unsafe {
            ffi::svt_av2_enc_parse_parameter(configuration, name.as_ptr(), value.as_ptr())
        };
        check_svt(status).map_err(|_| PropError::Value)?;
    }
    // SVT-AV2 takes the views of one instant as consecutive pictures, which no caps describe
    if configuration.num_views > 1 {
        return Err(PropError::Value);
    }
    Ok(())
}

#[derive(Debug)]
struct SvtEncoder {
    component: NonNull<ffi::SvtComponentType>,
    video: InputVideo,
    settings: Settings,
    low_delay: bool,
    next_frame_number: u64,
    pts_by_frame_number: BTreeMap<u64, u64>,
    splitter: TemporalUnitSplitter,
    previous_packet_pts_ns: Option<u64>,
}

// SAFETY: SVT-AV2 has no thread-local state for a component, and every call goes through `&mut self`.
unsafe impl Send for SvtEncoder {}

impl SvtEncoder {
    fn open(video: InputVideo, settings: Settings) -> Result<Self, G2gError> {
        let mut configuration = zeroed_configuration();
        let mut component = core::ptr::null_mut();
        // SAFETY: both pointers are writable, and SVT-AV2 fills the configuration with its defaults.
        check_svt(unsafe { ffi::svt_av2_enc_init_handle(&mut component, &mut *configuration) })?;
        let mut encoder = Self {
            component: NonNull::new(component).ok_or(G2gError::Hardware(HardwareError::Other))?,
            video,
            settings,
            low_delay: false,
            next_frame_number: 0,
            pts_by_frame_number: BTreeMap::new(),
            splitter: TemporalUnitSplitter::default(),
            previous_packet_pts_ns: None,
        };
        encoder.configure(&mut configuration)?;
        encoder.low_delay = configuration.pred_structure == ffi::LOW_DELAY;
        // SAFETY: the component is live, and SVT-AV2 copies the configuration.
        check_svt(unsafe {
            ffi::svt_av2_enc_set_parameter(encoder.component.as_ptr(), &mut *configuration)
        })?;
        // SAFETY: the component is live and its parameters are set.
        check_svt(unsafe { ffi::svt_av2_enc_init(encoder.component.as_ptr()) })?;
        Ok(encoder)
    }

    fn configure(&self, configuration: &mut ffi::SvtAv2EncConfiguration) -> Result<(), G2gError> {
        let (settings, video) = (&self.settings, &self.video);
        configuration.enc_mode = settings.preset;
        configuration.intra_period_length = settings.intra_period_length;
        configuration.level_of_parallelism = settings.level_of_parallelism;
        match settings.rate_control {
            RateControl::LibraryDefault => {}
            RateControl::ConstantRateFactor(crf) => configuration.qp = i32::from(crf),
            RateControl::TargetKilobits(kilobits) => {
                configuration.rate_control_mode = ffi::SVT_AV2_RC_MODE_VBR as u8;
                configuration.target_bit_rate = kilobits * 1000;
            }
        }
        apply_parameters(&settings.parameters, configuration)
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;

        let framerate_q16 = match video.framerate {
            Rate::Fixed(q16) if q16 > 0 => q16,
            _ => ASSUMED_FRAMERATE_Q16,
        };
        let (numerator, denominator) = framerate_q16_to_fraction(framerate_q16);
        configuration.frame_rate_numerator = numerator;
        configuration.frame_rate_denominator = denominator;
        configuration.source_width = video.width;
        configuration.source_height = video.height;
        configuration.encoder_bit_depth = u32::from(video.format.bit_depth());
        configuration.encoder_color_format = match video.format.chroma_shift() {
            Some((1, 1)) => ffi::SVT_YUV420,
            Some((1, 0)) => ffi::SVT_YUV422,
            Some((0, 0)) => ffi::SVT_YUV444,
            _ => return Err(G2gError::CapsMismatch),
        };
        Ok(())
    }

    fn encode(
        &mut self,
        picture: &[u8],
        pts_ns: u64,
        keyframe: bool,
    ) -> Result<Vec<TimedUnit>, G2gError> {
        self.send_picture(picture, pts_ns, keyframe)?;
        self.receive_packets(false)
    }

    fn finish(mut self) -> Result<Vec<TimedUnit>, G2gError> {
        // SAFETY: the header is a C struct of integers, floats and pointers, all valid as zero.
        let mut end_of_stream: ffi::SvtBufferHeaderType = unsafe { core::mem::zeroed() };
        end_of_stream.size = size_of::<ffi::SvtBufferHeaderType>() as u32;
        end_of_stream.flags = ffi::SVT_BUFFERFLAG_EOS;
        end_of_stream.pic_type = ffi::SVT_AV2_INVALID_PICTURE;
        // SAFETY: the component is initialized, and SVT-AV2 takes a header with no picture as the end of stream.
        check_svt(unsafe {
            ffi::svt_av2_enc_send_picture(self.component.as_ptr(), &mut end_of_stream)
        })?;
        self.receive_packets(true)
    }

    fn send_picture(
        &mut self,
        picture: &[u8],
        pts_ns: u64,
        keyframe: bool,
    ) -> Result<(), G2gError> {
        let InputVideo {
            format,
            width,
            height,
            ..
        } = self.video;
        let picture_bytes = format
            .unpadded_frame_bytes(width, height)
            .and_then(|bytes| u32::try_from(bytes).ok())
            .filter(|&bytes| picture.len() >= bytes as usize)
            .ok_or(G2gError::CapsMismatch)?;
        let plane = |index: usize| -> Result<*mut u8, G2gError> {
            let offset = format
                .plane_offset(index, width, height)
                .ok_or(G2gError::CapsMismatch)?;
            Ok(picture[offset as usize..].as_ptr().cast_mut())
        };
        let stride_in_samples = |index: usize| -> Result<u32, G2gError> {
            let stride = format
                .plane_stride(index, width)
                .ok_or(G2gError::CapsMismatch)?;
            Ok(stride / format.bytes_per_sample() as u32)
        };
        let mut planes = ffi::SvtIOFormat {
            luma: plane(0)?,
            cb: plane(1)?,
            cr: plane(2)?,
            y_stride: stride_in_samples(0)?,
            cb_stride: stride_in_samples(1)?,
            cr_stride: stride_in_samples(2)?,
        };
        // SAFETY: the header is a C struct of integers, floats and pointers, all valid as zero.
        let mut header: ffi::SvtBufferHeaderType = unsafe { core::mem::zeroed() };
        header.size = size_of::<ffi::SvtBufferHeaderType>() as u32;
        header.p_buffer = (&raw mut planes).cast();
        header.n_filled_len = picture_bytes;
        // SVT-AV2 sorts pictures by a pts difference cut to 32 bits, which nanoseconds overflow after two seconds
        header.pts = self.next_frame_number as i64;
        header.pic_type = if keyframe {
            ffi::SVT_AV2_KEY_PICTURE
        } else {
            ffi::SVT_AV2_INVALID_PICTURE
        };
        // SAFETY: the component is initialized, the planes lie inside `picture`, and SVT-AV2 copies them before it returns.
        check_svt(unsafe { ffi::svt_av2_enc_send_picture(self.component.as_ptr(), &mut header) })?;
        self.pts_by_frame_number
            .insert(self.next_frame_number, pts_ns);
        self.next_frame_number += 1;
        Ok(())
    }

    fn receive_packet(&mut self, end_of_stream: bool) -> Result<Option<SvtPacket>, G2gError> {
        let mut header = core::ptr::null_mut();
        // SAFETY: the component is initialized and `header` is writable.
        let status = unsafe {
            ffi::svt_av2_enc_get_packet(
                self.component.as_ptr(),
                &mut header,
                u8::from(end_of_stream),
            )
        };
        if status == ffi::SVT_NoErrorEmptyQueue {
            return Ok(None);
        }
        // SAFETY: a non-null header stays valid until it is released below.
        let packet = unsafe { header.as_ref() }.map(|packet| SvtPacket {
            data: if packet.n_filled_len == 0 {
                Vec::new()
            } else {
                // SAFETY: `p_buffer` points at `n_filled_len` bytes of bitstream.
                unsafe {
                    core::slice::from_raw_parts(packet.p_buffer, packet.n_filled_len as usize)
                }
                .to_vec()
            },
            frame_number: packet.pts as u64,
        });
        // SAFETY: `header` came from `svt_av2_enc_get_packet` and is released once, null is accepted.
        unsafe { ffi::svt_av2_enc_release_out_buffer(&mut header) };
        check_svt(status)?;
        Ok(packet)
    }

    fn receive_packets(&mut self, end_of_stream: bool) -> Result<Vec<TimedUnit>, G2gError> {
        let mut units = Vec::new();
        while let Some(packet) = self.receive_packet(end_of_stream)? {
            // SVT-AV2 returns an empty packet for a picture the decoder shows without any bits, and for the end of stream
            if !packet.data.is_empty() {
                units.extend(self.split_packet(&packet)?);
            }
            // in low delay SVT-AV2 has one packet per picture, and blocks when asked for another
            if self.low_delay && !end_of_stream {
                break;
            }
        }
        Ok(units)
    }

    // SVT-AV2 gives a packet the frame number of its last unit only
    fn split_packet(&mut self, packet: &SvtPacket) -> Result<Vec<TimedUnit>, G2gError> {
        let unexpected_packet = || G2gError::Hardware(HardwareError::Other);
        let mut timed = Vec::new();
        for unit in self
            .splitter
            .split(&packet.data)
            .ok_or_else(unexpected_packet)?
        {
            let pts_ns = packet
                .frame_number
                .checked_add_signed(unit.pictures_after_last)
                .and_then(|frame_number| self.pts_by_frame_number.remove(&frame_number))
                .ok_or_else(unexpected_packet)?;
            timed.push(TimedUnit {
                data: unit.bytes.to_vec(),
                pts_ns,
                dts_ns: pts_ns,
                duration_ns: 0,
            });
        }
        stamp_decode_times(&mut timed, self.previous_packet_pts_ns);
        self.previous_packet_pts_ns = timed.last().map(|unit| unit.pts_ns);
        Ok(timed)
    }
}

struct SvtPacket {
    data: Vec<u8>,
    frame_number: u64,
}

impl Drop for SvtEncoder {
    fn drop(&mut self) {
        // SAFETY: the component came from `svt_av2_enc_init_handle` and is freed only here.
        unsafe {
            ffi::svt_av2_enc_deinit(self.component.as_ptr());
            ffi::svt_av2_enc_deinit_handle(self.component.as_ptr());
        }
    }
}

fn int_in_range(value: PropValue, lowest: i64, highest: i64) -> Result<i64, PropError> {
    let value = value.as_int().ok_or(PropError::Type)?;
    (lowest..=highest)
        .contains(&value)
        .then_some(value)
        .ok_or(PropError::Value)
}

fn uint_up_to(value: PropValue, highest: u32) -> Result<u32, PropError> {
    let value = value.as_uint().ok_or(PropError::Type)?;
    u32::try_from(value)
        .ok()
        .filter(|&value| value <= highest)
        .ok_or(PropError::Value)
}

fn input_caps(format: RawVideoFormat) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        interlace: Interlace::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

impl AsyncElement for SvtAv2Enc {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    #[cfg(feature = "metadata")]
    fn meta_transform(&self) -> Option<g2g_core::meta::Transform> {
        Some(g2g_core::meta::Transform::Encode)
    }

    fn handles_keyframe_requests(&self) -> bool {
        true
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        INPUT_FORMATS
            .into_iter()
            .find_map(|format| upstream_caps.intersect(&input_caps(format)).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::RawVideo {
                format,
                width,
                height,
                framerate,
                colorimetry,
                pixel_aspect,
                ..
            } if INPUT_FORMATS.contains(format) => CapsSet::one(Caps::CompressedVideo {
                codec: VideoCodec::Av2,
                width: width.clone(),
                height: height.clone(),
                framerate: framerate.clone(),
                colorimetry: *colorimetry,
                pixel_aspect: *pixel_aspect,
                alignment: BitstreamAlignment::Unspecified,
            }),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::RawVideo {
            format,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate,
            colorimetry,
            pixel_aspect,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if !INPUT_FORMATS.contains(format) {
            return Err(G2gError::CapsMismatch);
        }
        self.video = Some(InputVideo {
            format: *format,
            width: *width,
            height: *height,
            framerate: framerate.clone(),
            colorimetry: *colorimetry,
            pixel_aspect: *pixel_aspect,
        });
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "SVT-AV2 video encoder",
            "Codec/Encoder/Video",
            "Encodes I420, I422 and I444 at 8 or 10 bits to AV2 with SVT-AV2",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        // gst svtav1enc names and units
        const PROPS: &[PropertySpec] = &[
            PropertySpec::new(
                "preset",
                PropKind::Int,
                "speed preset, -2 slowest and best .. 5 fastest",
            )
            .with_range("-2", "5")
            .with_default("5"),
            PropertySpec::new(
                "crf",
                PropKind::Int,
                "constant quality, 0 best .. 255 worst (-1 = SVT-AV2's default), clears target-bitrate",
            )
            .with_range("-1", "255")
            .with_default("-1"),
            PropertySpec::new(
                "target-bitrate",
                PropKind::Uint,
                "variable bitrate target, kbit/s (0 = constant quality), clears crf",
            )
            .with_range("0", "100000")
            .with_default("0"),
            PropertySpec::new(
                "intra-period-length",
                PropKind::Int,
                "pictures between two key frames (-2 = about 5 seconds, -1 = only the first)",
            )
            .with_range("-2", "2147483646")
            .with_default("-2"),
            PropertySpec::new(
                "level-of-parallelism",
                PropKind::Uint,
                "threads and pictures in flight, 1 fewest .. 6 most (0 = from the CPU count)",
            )
            .with_range("0", "6")
            .with_default("0"),
            PropertySpec::new(
                "parameters-string",
                PropKind::Str,
                "more SVT-AV2 options as name=value pairs separated by colons, applied last",
            )
            .with_default(""),
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "preset" => {
                self.settings.preset = int_in_range(value, -2, i64::from(DEFAULT_PRESET))? as i8;
            }
            "crf" => {
                let crf = int_in_range(value, -1, 255)?;
                if let Ok(crf) = u8::try_from(crf) {
                    self.settings.rate_control = RateControl::ConstantRateFactor(crf);
                } else if matches!(
                    self.settings.rate_control,
                    RateControl::ConstantRateFactor(_)
                ) {
                    self.settings.rate_control = RateControl::LibraryDefault;
                }
            }
            "target-bitrate" => {
                let kilobits = uint_up_to(value, 100_000)?;
                if kilobits > 0 {
                    self.settings.rate_control = RateControl::TargetKilobits(kilobits);
                } else if matches!(self.settings.rate_control, RateControl::TargetKilobits(_)) {
                    self.settings.rate_control = RateControl::LibraryDefault;
                }
            }
            "intra-period-length" => {
                self.settings.intra_period_length =
                    int_in_range(value, -2, i64::from(i32::MAX) - 1)? as i32;
            }
            "level-of-parallelism" => {
                self.settings.level_of_parallelism = uint_up_to(value, 6)?;
            }
            "parameters-string" => {
                let parameters = value.as_str().ok_or(PropError::Type)?;
                apply_parameters(parameters, &mut zeroed_configuration())?;
                self.settings.parameters = parameters.into();
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let settings = &self.settings;
        Some(match name {
            "preset" => PropValue::Int(settings.preset.into()),
            "crf" => PropValue::Int(match settings.rate_control {
                RateControl::ConstantRateFactor(crf) => crf.into(),
                _ => -1,
            }),
            "target-bitrate" => PropValue::Uint(match settings.rate_control {
                RateControl::TargetKilobits(kilobits) => kilobits.into(),
                _ => 0,
            }),
            "intra-period-length" => PropValue::Int(settings.intra_period_length.into()),
            "level-of-parallelism" => PropValue::Uint(settings.level_of_parallelism.into()),
            "parameters-string" => PropValue::Str(settings.parameters.clone()),
            _ => return None,
        })
    }

    fn finish_timeline<'a>(
        &'a mut self,
        out: &'a mut dyn OutputSink,
    ) -> Option<BoxFuture<'a, Result<(), G2gError>>> {
        Some(Box::pin(self.finish_encoder(out)))
    }

    fn reset_timeline(&mut self) {
        self.encoder = None;
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            self.keyframe_requested |= self.splice_keyframes.starts_at(&packet)?;
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let picture = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    let video = self.video.clone().ok_or(G2gError::NotConfigured)?;
                    let stale = self.encoder.as_ref().is_some_and(|encoder| {
                        encoder.video != video || encoder.settings != self.settings
                    });
                    if stale {
                        self.finish_encoder(out).await?;
                    }
                    if self.encoder.is_none() {
                        self.encoder = Some(SvtEncoder::open(video, self.settings.clone())?);
                    }
                    let encoder = self.encoder.as_mut().ok_or(G2gError::NotConfigured)?;
                    self.input_arrivals
                        .insert(frame.timing.pts_ns, frame.timing.arrival_ns);
                    let keyframe = core::mem::take(&mut self.keyframe_requested);
                    let packets = encoder.encode(picture, frame.timing.pts_ns, keyframe)?;
                    let caps = encoder.video.output_caps();
                    self.emit(packets, caps, out).await?;
                }
                PipelinePacket::Eos => self.finish_encoder(out).await?,
                gap @ PipelinePacket::Gap { .. } => {
                    self.finish_encoder(out).await?;
                    out.push(gap).await?;
                }
                PipelinePacket::CapsChanged(_) => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for SvtAv2Enc {
    fn pad_templates() -> Vec<PadTemplate> {
        let inputs = INPUT_FORMATS.into_iter().map(input_caps).collect();
        let output = Caps::CompressedVideo {
            codec: VideoCodec::Av2,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            alignment: BitstreamAlignment::Unspecified,
        };
        Vec::from([
            PadTemplate::sink(CapsSet::from_alternatives(inputs)),
            PadTemplate::source(CapsSet::one(output)),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annexb::au_is_keyframe;
    use g2g_core::frame::Frame;
    use g2g_core::{FrameTiming, PushOutcome, Reconfigure};

    const FRAME_NS: u64 = 40_000_000;
    const TEMPORAL_DELIMITER: [u8; 2] = [1, 2 << 2];

    fn caps(format: RawVideoFormat, width: u32, height: u32) -> Caps {
        Caps::RawVideo {
            format,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate: Rate::Fixed(25 << 16),
            interlace: Interlace::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        }
    }

    fn moving_gradient(format: RawVideoFormat, width: u32, height: u32, number: u64) -> Frame {
        let samples = (0..3u32).flat_map(|plane| {
            let columns = format.plane_stride(plane as usize, width).unwrap()
                / format.bytes_per_sample() as u32;
            let rows = format.plane_rows(plane as usize, height).unwrap();
            (0..rows).flat_map(move |y| {
                (0..columns).map(move |x| (x * 3 + y * 2 + plane * 40 + number as u32 * 5) as u8)
            })
        });
        let picture = if format.bytes_per_sample() == 2 {
            samples
                .flat_map(|sample| (u16::from(sample) << 2).to_le_bytes())
                .collect()
        } else {
            samples.collect::<Vec<u8>>()
        };
        let timing = FrameTiming {
            pts_ns: number * FRAME_NS,
            ..FrameTiming::default()
        };
        Frame::from_system_bytes(picture, timing, number)
    }

    #[derive(Debug, PartialEq)]
    enum Output {
        Caps(Caps),
        Unit { pts_ns: u64, keyframe: bool },
        Gap,
    }

    #[derive(Default)]
    struct RecordingSink {
        outputs: Vec<Output>,
        request_keyframe_at: Option<usize>,
        last_dts_ns: Option<u64>,
    }

    impl RecordingSink {
        fn units(&self) -> Vec<(u64, bool)> {
            let unit = |output: &Output| match output {
                Output::Unit { pts_ns, keyframe } => Some((*pts_ns, *keyframe)),
                Output::Caps(_) | Output::Gap => None,
            };
            self.outputs.iter().filter_map(unit).collect()
        }
    }

    impl OutputSink for RecordingSink {
        fn poll_push(
            &mut self,
            _context: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            match packet_slot.take().expect("a packet") {
                PipelinePacket::CapsChanged(caps) => self.outputs.push(Output::Caps(caps)),
                PipelinePacket::DataFrame(frame) => {
                    let unit = frame.domain.as_system_slice().expect("system memory");
                    assert!(unit.starts_with(&TEMPORAL_DELIMITER), "{:?}", &unit[..2]);
                    assert_eq!(frame.timing.keyframe, au_is_keyframe(VideoCodec::Av2, unit));
                    let FrameTiming { pts_ns, dts_ns, .. } = frame.timing;
                    assert!(dts_ns <= pts_ns, "{dts_ns} is after {pts_ns}");
                    assert!(self.last_dts_ns < Some(dts_ns), "{dts_ns} does not rise");
                    self.last_dts_ns = Some(dts_ns);
                    self.outputs.push(Output::Unit {
                        pts_ns: frame.timing.pts_ns,
                        keyframe: frame.timing.keyframe,
                    });
                }
                PipelinePacket::Gap { .. } => self.outputs.push(Output::Gap),
                other => panic!("unexpected {other:?}"),
            }
            let outcome = if self.request_keyframe_at == Some(self.units().len()) {
                self.request_keyframe_at = None;
                PushOutcome::Reconfigure(Reconfigure::ForceKeyframe)
            } else {
                PushOutcome::Accepted
            };
            core::task::Poll::Ready(Ok(outcome))
        }
    }

    fn encoder(properties: &[(&str, PropValue)]) -> SvtAv2Enc {
        let mut encoder = SvtAv2Enc::new();
        for (name, value) in properties {
            encoder.set_property(name, value.clone()).expect(name);
        }
        encoder
    }

    async fn push_frames(
        encoder: &mut SvtAv2Enc,
        format: RawVideoFormat,
        (width, height): (u32, u32),
        numbers: core::ops::Range<u64>,
        sink: &mut RecordingSink,
    ) {
        encoder
            .configure_pipeline(&caps(format, width, height))
            .unwrap();
        for number in numbers {
            let frame = moving_gradient(format, width, height, number);
            encoder
                .process(PipelinePacket::DataFrame(frame), sink)
                .await
                .unwrap();
        }
    }

    fn assert_one_keyframe_and_every_pts(units: &[(u64, bool)], frames: u64) {
        assert_eq!(units.first(), Some(&(0, true)));
        assert!(units[1..].iter().all(|(_, keyframe)| !keyframe));
        let mut pts: Vec<u64> = units.iter().map(|(pts_ns, _)| *pts_ns).collect();
        pts.sort_unstable();
        let every_pts: Vec<u64> = (0..frames).map(|number| number * FRAME_NS).collect();
        assert_eq!(pts, every_pts);
    }

    #[tokio::test]
    async fn encodes_every_input_format() {
        for format in INPUT_FORMATS {
            let mut encoder = encoder(&[]);
            let mut sink = RecordingSink::default();
            push_frames(&mut encoder, format, (66, 70), 0..20, &mut sink).await;
            encoder
                .process(PipelinePacket::Eos, &mut sink)
                .await
                .unwrap();
            let expected = encoder.video.as_ref().unwrap().output_caps();
            assert_eq!(sink.outputs[0], Output::Caps(expected), "{format:?}");
            assert_one_keyframe_and_every_pts(&sink.units(), 20);
        }
    }

    #[tokio::test]
    async fn low_delay_returns_a_packet_for_each_picture_without_waiting() {
        let parameters = PropValue::Str("pred-struct=1".into());
        let mut encoder = encoder(&[("parameters-string", parameters)]);
        let mut sink = RecordingSink::default();
        push_frames(
            &mut encoder,
            RawVideoFormat::I420,
            (64, 64),
            0..12,
            &mut sink,
        )
        .await;
        encoder
            .process(PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        assert_one_keyframe_and_every_pts(&sink.units(), 12);
    }

    #[tokio::test]
    async fn a_new_size_comes_after_every_picture_of_the_old_one() {
        let mut encoder = encoder(&[]);
        let mut sink = RecordingSink::default();
        push_frames(
            &mut encoder,
            RawVideoFormat::I420,
            (64, 64),
            0..10,
            &mut sink,
        )
        .await;
        let small = encoder.video.as_ref().unwrap().output_caps();
        push_frames(
            &mut encoder,
            RawVideoFormat::I420,
            (128, 96),
            10..20,
            &mut sink,
        )
        .await;
        let large = encoder.video.as_ref().unwrap().output_caps();
        encoder
            .process(PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();

        assert_eq!(sink.outputs[0], Output::Caps(small));
        let change = sink
            .outputs
            .iter()
            .position(|output| *output == Output::Caps(large.clone()))
            .expect("the new caps");
        let resized = Output::Unit {
            pts_ns: 10 * FRAME_NS,
            keyframe: true,
        };
        assert_eq!(sink.outputs[change + 1], resized);
        let old = sink.outputs[1..change].iter();
        assert!(old.clone().count() > 1, "the lookahead was encoded");
        assert!(old.into_iter().all(
            |output| matches!(output, Output::Unit { pts_ns, .. } if *pts_ns < 10 * FRAME_NS)
        ));
    }

    #[tokio::test]
    async fn a_gap_comes_after_every_picture_before_it() {
        const SIZE: (u32, u32) = (64, 64);
        let mut encoder = encoder(&[]);
        let mut sink = RecordingSink::default();
        push_frames(&mut encoder, RawVideoFormat::I420, SIZE, 0..10, &mut sink).await;
        let gap = PipelinePacket::Gap {
            pts_ns: 10 * FRAME_NS,
            duration_ns: 10 * FRAME_NS,
        };
        encoder.process(gap, &mut sink).await.unwrap();
        assert_eq!(sink.outputs.last(), Some(&Output::Gap));
        assert_one_keyframe_and_every_pts(&sink.units(), 10);

        push_frames(&mut encoder, RawVideoFormat::I420, SIZE, 20..30, &mut sink).await;
        encoder
            .process(PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
        assert_eq!(sink.units()[10], (20 * FRAME_NS, true));
    }

    #[tokio::test]
    async fn a_keyframe_request_gives_a_second_keyframe() {
        for rate in [
            ("crf", PropValue::Int(160)),
            ("target-bitrate", PropValue::Uint(200)),
        ] {
            let name = rate.0;
            let mut encoder = encoder(&[rate, ("intra-period-length", PropValue::Int(1000))]);
            let mut sink = RecordingSink {
                request_keyframe_at: Some(1),
                ..RecordingSink::default()
            };
            push_frames(
                &mut encoder,
                RawVideoFormat::I420,
                (64, 64),
                0..150,
                &mut sink,
            )
            .await;
            encoder
                .process(PipelinePacket::Eos, &mut sink)
                .await
                .unwrap();
            let keyframes = sink
                .units()
                .iter()
                .filter(|(_, keyframe)| *keyframe)
                .count();
            assert_eq!(keyframes, 2, "{name}");
        }
    }

    #[test]
    fn rejects_parameters_the_library_or_the_element_cannot_take() {
        let mut encoder = SvtAv2Enc::new();
        for bad in ["no-such-option=1", "tile-rows", "num-views=2"] {
            assert_eq!(
                encoder.set_property("parameters-string", PropValue::Str(bad.into())),
                Err(PropError::Value),
                "{bad}"
            );
        }
        let good = PropValue::Str("tile-rows=1:enable-qm=1".into());
        encoder
            .set_property("parameters-string", good.clone())
            .unwrap();
        assert_eq!(encoder.get_property("parameters-string"), Some(good));
    }

    #[test]
    fn crf_and_target_bitrate_replace_each_other() {
        let mut encoder = encoder(&[("crf", PropValue::Int(120))]);
        encoder
            .set_property("target-bitrate", PropValue::Uint(800))
            .unwrap();
        assert_eq!(encoder.get_property("crf"), Some(PropValue::Int(-1)));
        encoder.set_property("crf", PropValue::Int(0)).unwrap();
        assert_eq!(
            encoder.get_property("target-bitrate"),
            Some(PropValue::Uint(0))
        );
        assert_eq!(encoder.get_property("crf"), Some(PropValue::Int(0)));
    }
}
