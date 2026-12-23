// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! AV1 frame parser that refines source-side `Caps` from the sequence header.
//!
//! The AV1 sibling of `vp9parse`: it walks the OBUs of each `DataFrame` (the
//! low-overhead bitstream format, size-delimited), and when a sequence-header
//! OBU is present parses `max_frame_width` / `max_frame_height`, emitting a
//! `CapsChanged` with `Dim::Fixed` geometry before forwarding. A demuxer
//! (mkvdemux) can take geometry from the container Tracks; this recovers it from
//! the bitstream, where the sequence header rides the keyframe temporal unit.
//!
//! Two layers: an OBU walk (1-byte `obu_header`, optional extension byte, a
//! LEB128 size) selects the `OBU_SEQUENCE_HEADER`, then the sequence header is
//! read MSB-first via the shared `annexb::BitReader`. The header is the fiddliest
//! of the parser sprint: past `seq_profile` it branches on
//! `reduced_still_picture_header`, then walks the operating-points loop (with the
//! optional `timing_info` / `decoder_model_info` / `initial_display_delay`
//! sub-structures) to reach the `frame_width_bits` / `frame_height_bits` sizing
//! and the variable-width size fields. Refined caps carry the frame rate an
//! upstream `CapsChanged` declared, else the header's `timing_info`, else
//! `Rate::Any`.
//! Frames without a sequence-header OBU forward without a caps change.
//!
//! The same walk reads the header's `color_config`, so the refined caps also
//! carry the stream's colorimetry (`Colorimetry::UNKNOWN` where the header codes
//! no colour description).
//!
//! In re-framing mode ([`Av1Parse::reframing`], what `gst-launch` and the
//! auto-plugged decode chains build) a byte stream that carries temporal
//! delimiters, a raw `.obu` file read in arbitrary chunks, is split into one
//! temporal unit per `DataFrame`. Input without delimiters (the container
//! mappings strip them) already arrives one unit per buffer and passes through.
//! The split units are flagged as keyframes, and the ones their source left
//! unstamped are timed one frame period apart.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::caps::{framerate_q16_from_fraction, framerate_q16_period_ns};

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, Target};
use g2g_core::{
    g2g_warn, AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata,
    FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, Rate, Segment,
    VideoCodec,
};

use crate::access_unit::{lowers_start, CapsRefinement};
use crate::annexb::BitReader;
use crate::temporalunits::{PendingUnits, TimedTemporalUnit};
use crate::video_pts_synth::source_pts;

/// `OBU_SEQUENCE_HEADER` type, the only OBU carrying frame geometry.
pub(crate) const OBU_SEQUENCE_HEADER: u8 = 1;

/// What every CICP colour field spells "unspecified", the value `color_config`
/// leaves its fields at when it codes no colour description.
const CICP_UNSPECIFIED: u32 = 2;

/// # Example
///
/// ```no_run
/// use g2g_plugins::av1parse::Av1Parse;
///
/// let parser = Av1Parse::new();
/// assert_eq!(parser.caps_changes_emitted(), 0);
/// ```
#[derive(Debug, Default)]
pub struct Av1Parse {
    configured: bool,
    caps: CapsRefinement,
    reframe: bool,
    framer: TemporalUnitFramer,
    // `Some` once the first buffer opened an Annex B temporal unit
    annexb: Option<AnnexBFramer>,
    first_buffer_seen: bool,
    clock: TemporalUnitClock,
    frame_period_ns: Option<u64>,
    reframed_sequence: u64,
    last_segment: Option<Segment>,
    #[cfg(feature = "metadata")]
    input_stamps: crate::inputstamp::PendingInputStamps,
    // dav1d keeps HDR metadata until a later OBU replaces it, the AV1 spec gives it no persistence
    #[cfg(feature = "metadata")]
    bitstream_meta: crate::sei::BitstreamMetaLatch,
}

impl Av1Parse {
    pub fn new() -> Self {
        Self::default()
    }

    // splits a delimited byte stream into one temporal unit per frame
    pub fn reframing() -> Self {
        Self {
            reframe: true,
            ..Self::default()
        }
    }

    /// Count of `CapsChanged` packets pushed downstream, for tests asserting
    /// re-emission is suppressed when the dimensions are unchanged.
    pub fn caps_changes_emitted(&self) -> u64 {
        self.caps.changes_emitted
    }

    async fn refine_caps(
        &mut self,
        temporal_unit: &[u8],
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let Some(info) = extract_seq_header(temporal_unit) else {
            return Ok(());
        };
        let framerate = self.caps.framerate(info.framerate_q16);
        self.frame_period_ns = match framerate {
            Rate::Fixed(q16) => framerate_q16_period_ns(q16),
            _ => None,
        };
        let new_caps = Caps::CompressedVideo {
            codec: VideoCodec::Av1,
            width: Dim::Fixed(info.width),
            height: Dim::Fixed(info.height),
            framerate,
            colorimetry: self.caps.colorimetry(info.colorimetry),
            // AV1 has no sample aspect field, the container's ratio passes through
            pixel_aspect: self.caps.pixel_aspect(g2g_core::PixelAspect::Any),
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        self.caps.refine(new_caps, out).await
    }

    async fn emit_temporal_unit(
        &mut self,
        temporal_unit: Vec<u8>,
        input_timing: FrameTiming,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        self.refine_caps(&temporal_unit, out).await?;
        let timing = FrameTiming {
            keyframe: av1_keyframe(&temporal_unit),
            ..self.clock.stamp(input_timing, self.frame_period_ns)
        };
        #[cfg(feature = "metadata")]
        let info = metadata_obu_info(&temporal_unit);
        #[allow(unused_mut)]
        let mut frame = Frame::from_system_bytes(temporal_unit, timing, self.reframed_sequence);
        #[cfg(feature = "metadata")]
        {
            frame.meta = self.input_stamps.take(input_timing.pts_ns).meta;
            self.bitstream_meta.attach(&mut frame, info);
        }
        self.reframed_sequence += 1;
        out.push(PipelinePacket::DataFrame(frame)).await?;
        Ok(())
    }
}

impl AsyncElement for Av1Parse {
    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "AV1 parser",
            "Codec/Parser/Video",
            "Frames an AV1 OBU stream and reads its sequence header",
            crate::AARON_BOXER,
        )
    }
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        let supported = Caps::CompressedVideo {
            codec: VideoCodec::Av1,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        upstream_caps.intersect(&supported)
    }

    /// Pass-through identity over AV1 of any geometry (the parser refines
    /// geometry mid-stream from the sequence header but never changes media type).
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(CapsSet::one(Caps::CompressedVideo {
            codec: VideoCodec::Av1,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        match absolute_caps {
            Caps::CompressedVideo {
                codec: VideoCodec::Av1,
                ..
            } => {
                self.configured = true;
                Ok(ConfigureOutcome::Accepted)
            }
            _ => Err(G2gError::CapsMismatch),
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
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let Some(bytes) = frame.domain.as_system_slice() else {
                        out.push(PipelinePacket::DataFrame(frame)).await?;
                        return Ok(());
                    };
                    if !self.first_buffer_seen {
                        self.first_buffer_seen = true;
                        if opens_annexb_temporal_unit(bytes) {
                            self.annexb = Some(AnnexBFramer::default());
                        }
                    }
                    if let Some(annexb) = self.annexb.as_mut() {
                        for (temporal_unit, timing) in annexb.push(bytes, frame.timing)? {
                            self.emit_temporal_unit(temporal_unit, timing, out).await?;
                        }
                        return Ok(());
                    }
                    let delimited_input =
                        self.reframe && (self.framer.started || opens_temporal_unit(bytes));
                    if !delimited_input {
                        self.refine_caps(bytes, out).await?;
                        #[cfg(feature = "metadata")]
                        let info = metadata_obu_info(bytes);
                        #[allow(unused_mut)]
                        let mut frame = frame;
                        #[cfg(feature = "metadata")]
                        self.bitstream_meta.attach(&mut frame, info);
                        out.push(PipelinePacket::DataFrame(frame)).await?;
                        return Ok(());
                    }
                    #[cfg(feature = "metadata")]
                    self.input_stamps.insert(
                        frame.timing.pts_ns,
                        crate::inputstamp::InputStamp::of(&frame),
                    );
                    for (temporal_unit, timing) in self.framer.push(bytes, frame.timing)? {
                        self.emit_temporal_unit(temporal_unit, timing, out).await?;
                    }
                }
                PipelinePacket::CapsChanged(c) => {
                    self.caps.observe_upstream(&c);
                    out.push(PipelinePacket::CapsChanged(c)).await?;
                }
                PipelinePacket::Flush => {
                    self.caps.forget();
                    self.framer = TemporalUnitFramer::default();
                    self.clock = TemporalUnitClock::default();
                    self.last_segment = None;
                    if let Some(annexb) = self.annexb.as_mut() {
                        *annexb = AnnexBFramer::default();
                    }
                    #[cfg(feature = "metadata")]
                    {
                        self.input_stamps = crate::inputstamp::PendingInputStamps::default();
                    }
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(seg) => {
                    if !self
                        .last_segment
                        .is_some_and(|last| lowers_start(&last, &seg))
                    {
                        // the held temporal unit is timed by the segment before this one
                        let held = self.framer.finish().unwrap_or_default();
                        if let Some((temporal_unit, timing)) = held {
                            self.emit_temporal_unit(temporal_unit, timing, out).await?;
                        }
                    }
                    self.last_segment = Some(seg);
                    out.push(PipelinePacket::Segment(seg)).await?;
                }
                PipelinePacket::Eos => {
                    if let Some(annexb) = &self.annexb {
                        annexb.finish()?;
                    }
                    if let Some((temporal_unit, timing)) = self.framer.finish()? {
                        self.emit_temporal_unit(temporal_unit, timing, out).await?;
                    }
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for Av1Parse {
    fn pad_templates() -> Vec<PadTemplate> {
        let av1 = Caps::CompressedVideo {
            codec: VideoCodec::Av1,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        Vec::from([
            PadTemplate::sink(CapsSet::one(av1.clone())),
            PadTemplate::source(CapsSet::one(av1)),
        ])
    }
}

/// The fields decoded from an AV1 sequence header: the geometry the caps need
/// plus the first operating point's level/tier and the `color_config`, which
/// together are exactly the `AV1CodecConfigurationRecord` (`av1C`) header a
/// muxer writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av1SeqHeader {
    pub width: u32,
    pub height: u32,
    /// `seq_profile` (0..=2): bit depth + chroma support.
    pub profile: u8,
    /// `seq_level_idx[0]` (the first operating point, what `av1C` carries).
    pub level: u8,
    /// `seq_tier[0]` (0 unless the level has a tier bit).
    pub tier: u8,
    pub high_bitdepth: bool,
    pub twelve_bit: bool,
    pub monochrome: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    /// `chroma_sample_position` (2 bits; 0 = unknown).
    pub chroma_sample_position: u8,
    /// The `color_config` colour description as caps colorimetry, `UNKNOWN` when
    /// the header codes none (or its tail was truncated).
    pub colorimetry: g2g_core::Colorimetry,
    // only a timing_info with equal_picture_interval codes a frame rate
    pub framerate_q16: Option<u32>,
    /// Every other sequence-header field, which a decoder needs. `None` when the
    /// header ends before `film_grain_params_present`.
    pub detail: Option<Av1SeqHeaderDetail>,
}

/// The sequence-header fields beyond what caps and `av1C` carry (spec 5.5.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av1SeqHeaderDetail {
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub timing_info_present_flag: bool,
    pub decoder_model_info_present_flag: bool,
    pub decoder_model: Option<Av1DecoderModel>,
    pub initial_display_delay_present_flag: bool,
    pub operating_points_cnt_minus_1: u8,
    // the layers a decoder decodes by default, 0 for a stream without layers
    pub operating_point_idc0: u16,
    pub frame_width_bits_minus_1: u8,
    pub frame_height_bits_minus_1: u8,
    pub tools: Av1SequenceTools,
    pub color_description_present_flag: bool,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub color_range: bool,
    pub separate_uv_delta_q: bool,
    pub film_grain_params_present: bool,
}

// spec 5.5.5: operating_points_cnt_minus_1 is 5 bits
const AV1_MAX_OPERATING_POINTS: usize = 32;

// the decoder model fields that size the times in each frame header (spec 5.9.2)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av1DecoderModel {
    // None with equal_picture_interval, when frame headers carry no presentation time
    pub frame_presentation_time_length: Option<u8>,
    pub buffer_removal_time_length: u8,
    // operating_point_idc of the operating points that have a decoder model
    pub modelled_operating_points: [Option<u16>; AV1_MAX_OPERATING_POINTS],
}

/// The flag block between the geometry and `color_config` (spec 5.5.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Av1SequenceTools {
    pub frame_id_numbers_present_flag: bool,
    pub delta_frame_id_length_minus_2: u8,
    pub additional_frame_id_length_minus_1: u8,
    pub use_128x128_superblock: bool,
    pub enable_filter_intra: bool,
    pub enable_intra_edge_filter: bool,
    pub enable_interintra_compound: bool,
    pub enable_masked_compound: bool,
    pub enable_warped_motion: bool,
    pub enable_dual_filter: bool,
    pub enable_order_hint: bool,
    pub enable_jnt_comp: bool,
    pub enable_ref_frame_mvs: bool,
    /// [`SELECT_SCREEN_CONTENT_TOOLS`] when chosen per frame.
    pub seq_force_screen_content_tools: u8,
    /// [`SELECT_INTEGER_MV`] when chosen per frame.
    pub seq_force_integer_mv: u8,
    /// `OrderHintBits` (0 when `enable_order_hint` is clear).
    pub order_hint_bits: u8,
    pub enable_superres: bool,
    pub enable_cdef: bool,
    pub enable_restoration: bool,
}

/// `seq_force_screen_content_tools` / `seq_force_integer_mv` value for "chosen
/// per frame" (spec 6.4.2).
pub const SELECT_SCREEN_CONTENT_TOOLS: u8 = 2;
pub const SELECT_INTEGER_MV: u8 = 2;

/// LEB128 (unsigned, little-endian 7-bit groups) read at `*pos`, advancing it.
/// `None` on truncation or an over-long (> 8 byte) encoding.
pub(crate) fn read_leb128(data: &[u8], pos: &mut usize) -> Option<u32> {
    let mut value = 0u64;
    for i in 0..8 {
        let byte = *data.get(*pos)?;
        *pos += 1;
        value |= u64::from(byte & 0x7f) << (7 * i);
        if byte & 0x80 == 0 {
            // AV1 spec 4.10.5: leb128 values above 2^32 - 1 are invalid
            return u32::try_from(value).ok();
        }
    }
    None
}

/// One OBU located in a temporal unit: its type, the whole-OBU byte range
/// (header through payload), and the payload's start offset.
pub(crate) struct ObuRange {
    pub(crate) obu_type: u8,
    // whole-OBU start: only the std-gated muxer helpers slice from it.
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) start: usize,
    pub(crate) payload: usize,
    pub(crate) end: usize,
}

/// Walk the OBUs of one temporal unit (low-overhead format: size-delimited).
/// `None` on malformed framing (a forbidden bit, a truncated size). Shared by
/// the caps parse, the muxers' `av1C` extraction, and temporal-delimiter
/// stripping.
pub(crate) fn obu_ranges(data: &[u8]) -> Option<Vec<ObuRange>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        let start = pos;
        let header = data[pos];
        pos += 1;
        if header & 0x80 != 0 {
            return None; // obu_forbidden_bit must be 0
        }
        let obu_type = (header >> 3) & 0x0F;
        let has_extension = (header >> 2) & 1 == 1;
        let has_size = (header >> 1) & 1 == 1;
        if has_extension {
            pos += 1; // skip the 1-byte obu_extension_header
            if pos > data.len() {
                return None;
            }
        }
        let size = if has_size {
            usize::try_from(read_leb128(data, &mut pos)?).ok()?
        } else {
            data.len().checked_sub(pos)? // no size: OBU runs to the end
        };
        let payload = pos;
        let end = pos.checked_add(size)?;
        if end > data.len() {
            return None;
        }
        out.push(ObuRange {
            obu_type,
            start,
            payload,
            end,
        });
        pos = end;
    }
    Some(out)
}

/// One OBU of a temporal unit: its type, its `obu_extension_header` ids when
/// it carries one, and its payload (past header and size).
// only the Vulkan decoder reads every field
#[cfg_attr(not(feature = "vulkan-video"), allow(dead_code))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Obu<'a> {
    pub obu_type: u8,
    pub extension: Option<ObuExtension>,
    pub payload: &'a [u8],
}

#[cfg_attr(
    not(any(feature = "vulkan-video", feature = "mp4-cenc")),
    allow(dead_code)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ObuExtension {
    pub temporal_id: u8,
    pub spatial_id: u8,
}

#[cfg_attr(
    not(any(feature = "vulkan-video", feature = "mp4-cenc")),
    allow(dead_code)
)]
impl ObuExtension {
    pub(crate) fn in_operating_point(self, operating_point_idc: u16) -> bool {
        let in_temporal_layer = (operating_point_idc >> self.temporal_id) & 1 == 1;
        let in_spatial_layer = (operating_point_idc >> (self.spatial_id + 8)) & 1 == 1;
        operating_point_idc == 0 || (in_temporal_layer && in_spatial_layer)
    }
}

#[cfg_attr(not(feature = "vulkan-video"), allow(dead_code))]
impl Obu<'_> {
    // spec 5.3.1: a decoder drops every OBU outside its operating point's layers
    pub(crate) fn in_operating_point(&self, operating_point_idc: u16) -> bool {
        let Some(extension) = self.extension else {
            return true;
        };
        let applies_to_every_layer =
            matches!(self.obu_type, OBU_SEQUENCE_HEADER | OBU_TEMPORAL_DELIMITER);
        applies_to_every_layer || extension.in_operating_point(operating_point_idc)
    }
}

/// The OBUs of one temporal unit, empty when its framing is malformed.
#[cfg_attr(not(feature = "vulkan-video"), allow(dead_code))]
pub(crate) fn obus(data: &[u8]) -> Vec<Obu<'_>> {
    obu_ranges(data)
        .unwrap_or_default()
        .iter()
        .map(|o| Obu {
            obu_type: o.obu_type,
            extension: obu_extension(data, o.start),
            payload: &data[o.payload..o.end],
        })
        .collect()
}

// `start` is an OBU `obu_ranges` accepted, so its extension byte is present
pub(crate) fn obu_extension(data: &[u8], start: usize) -> Option<ObuExtension> {
    let has_extension = (data[start] >> 2) & 1 == 1;
    has_extension.then(|| {
        let extension = data[start + 1];
        ObuExtension {
            temporal_id: extension >> 5,
            spatial_id: (extension >> 3) & 3,
        }
    })
}

/// Whether a temporal unit carries a sequence-header OBU. The MP4 demuxers use
/// it to decide if the `av1C` configOBUs need prepending to the first sample.
pub(crate) fn has_sequence_header(data: &[u8]) -> bool {
    obu_ranges(data).is_some_and(|obus| obus.iter().any(|o| o.obu_type == OBU_SEQUENCE_HEADER))
}

// far above any real temporal unit
const MAX_TEMPORAL_UNIT_BYTES: usize = 16 * 1024 * 1024;

// a byte-stream chunk boundary can land on a delimiter by chance
const TEMPORAL_UNIT_ALIGNED_CONFIRMATIONS: u8 = 2;

// spec 4.10.5: `leb128()` codes at most 8 bytes
const LEB128_MAX_BYTES: usize = 8;

// seq_profile 3..=7 are reserved
const MAX_SEQ_PROFILE: u8 = 2;

fn obu_type(header: u8) -> u8 {
    (header >> 3) & 0x0F
}

fn opens_temporal_unit(data: &[u8]) -> bool {
    data.first()
        .is_some_and(|&header| obu_type(header) == OBU_TEMPORAL_DELIMITER)
}

// Ok(None) until all of the OBU's bytes have arrived
fn delimited_obu_at(data: &[u8], start: usize) -> Result<Option<ObuRange>, G2gError> {
    let Some(&header) = data.get(start) else {
        return Ok(None);
    };
    let has_extension = (header >> 2) & 1 == 1;
    let has_size = (header >> 1) & 1 == 1;
    // the low-overhead format codes every OBU's size
    if header & 0x80 != 0 || !has_size {
        return Err(G2gError::CapsMismatch);
    }
    let size_start = start + 1 + usize::from(has_extension);
    let mut payload = size_start;
    let Some(size) = read_leb128(data, &mut payload) else {
        let size_truncated = data.len().saturating_sub(size_start) < LEB128_MAX_BYTES;
        return if size_truncated {
            Ok(None)
        } else {
            Err(G2gError::CapsMismatch)
        };
    };
    let size = usize::try_from(size)
        .ok()
        .filter(|&size| size <= MAX_TEMPORAL_UNIT_BYTES)
        .ok_or(G2gError::CapsMismatch)?;
    let end = payload.checked_add(size).ok_or(G2gError::CapsMismatch)?;
    Ok((end <= data.len()).then_some(ObuRange {
        obu_type: obu_type(header),
        start,
        payload,
        end,
    }))
}

// a raw .obu file opens on an empty temporal delimiter, then a sequence header
pub(crate) fn opens_obu_stream(data: &[u8]) -> bool {
    let Ok(Some(delimiter)) = delimited_obu_at(data, 0) else {
        return false;
    };
    let Ok(Some(sequence_header)) = delimited_obu_at(data, delimiter.end) else {
        return false;
    };
    let reserved_bits_clear =
        data[delimiter.start] & 1 == 0 && data[sequence_header.start] & 1 == 0;
    delimiter.obu_type == OBU_TEMPORAL_DELIMITER
        && delimiter.payload == delimiter.end
        && sequence_header.obu_type == OBU_SEQUENCE_HEADER
        && reserved_bits_clear
        && parse_complete_sequence_header(&data[sequence_header.payload..sequence_header.end])
            .is_some_and(|header| header.profile <= MAX_SEQ_PROFILE)
}

const OBU_FORBIDDEN_BIT: u8 = 0x80;
const OBU_EXTENSION_FLAG: u8 = 0x04;
const OBU_HAS_SIZE_FIELD: u8 = 0x02;

pub(crate) fn write_leb128(mut value: usize, out: &mut Vec<u8>) {
    loop {
        let low_bits = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 {
            out.push(low_bits);
            return;
        }
        out.push(low_bits | 0x80);
    }
}

// a leb128 length at `*pos` whose bytes end by `unit_end`, the end of the unit holding it
fn annexb_length(data: &[u8], pos: &mut usize, unit_end: usize) -> Result<usize, G2gError> {
    let length = read_leb128(data, pos)
        .and_then(|length| usize::try_from(length).ok())
        .ok_or(G2gError::CapsMismatch)?;
    let fits = pos
        .checked_add(length)
        .is_some_and(|whole_end| whole_end <= unit_end);
    if !fits {
        return Err(G2gError::CapsMismatch);
    }
    Ok(length)
}

// spec 5.3.1: the low-overhead format codes every OBU's size, which Annex B may leave out
fn push_low_overhead_obu(obu: &[u8], out: &mut Vec<u8>) -> Result<(), G2gError> {
    let &header = obu.first().ok_or(G2gError::CapsMismatch)?;
    if header & OBU_FORBIDDEN_BIT != 0 {
        return Err(G2gError::CapsMismatch);
    }
    let header_len = 1 + usize::from(header & OBU_EXTENSION_FLAG != 0);
    let header_bytes = obu.get(..header_len).ok_or(G2gError::CapsMismatch)?;
    if header & OBU_HAS_SIZE_FIELD != 0 {
        let mut payload = header_len;
        let size = read_leb128(obu, &mut payload).ok_or(G2gError::CapsMismatch)?;
        if payload.checked_add(size as usize) != Some(obu.len()) {
            return Err(G2gError::CapsMismatch);
        }
        out.extend_from_slice(obu);
        return Ok(());
    }
    out.push(header | OBU_HAS_SIZE_FIELD);
    out.extend_from_slice(&header_bytes[1..]);
    write_leb128(obu.len() - header_len, out);
    out.extend_from_slice(&obu[header_len..]);
    Ok(())
}

pub(crate) fn push_rtp_obu(obu: &[u8], out: &mut Vec<u8>) -> Result<(), G2gError> {
    // AV1 RTP receivers ignore temporal delimiters and tile list OBUs.
    const OBU_TILE_LIST: u8 = 8;
    let &header = obu.first().ok_or(G2gError::CapsMismatch)?;
    if matches!(obu_type(header), OBU_TEMPORAL_DELIMITER | OBU_TILE_LIST) {
        return Ok(());
    }
    push_low_overhead_obu(obu, out)
}

// spec annex B: a temporal_unit_size, then frame units each led by a frame_unit_size, each holding
// OBUs led by an obu_length. The unit at the front of `data` as low-overhead OBUs and the bytes it
// spanned, or Ok(None) until all of it has arrived
fn annexb_temporal_unit(data: &[u8]) -> Result<Option<(Vec<u8>, usize)>, G2gError> {
    let mut pos = 0;
    let Some(temporal_unit_size) = read_leb128(data, &mut pos) else {
        return if data.len() < LEB128_MAX_BYTES {
            Ok(None)
        } else {
            Err(G2gError::CapsMismatch)
        };
    };
    let temporal_unit_size = usize::try_from(temporal_unit_size)
        .ok()
        .filter(|&size| size <= MAX_TEMPORAL_UNIT_BYTES)
        .ok_or(G2gError::CapsMismatch)?;
    let end = pos + temporal_unit_size;
    let Some(temporal_unit) = data.get(..end) else {
        return Ok(None);
    };
    let mut obus = Vec::with_capacity(temporal_unit_size);
    while pos < end {
        let frame_unit_size = annexb_length(temporal_unit, &mut pos, end)?;
        let frame_unit_end = pos + frame_unit_size;
        while pos < frame_unit_end {
            let obu_length = annexb_length(temporal_unit, &mut pos, frame_unit_end)?;
            push_low_overhead_obu(&temporal_unit[pos..pos + obu_length], &mut obus)?;
            pos += obu_length;
        }
    }
    Ok(Some((obus, end)))
}

// the complete OBUs of an Annex B stream's first frame unit, as low-overhead OBUs
fn annexb_leading_obus(data: &[u8]) -> Option<Vec<u8>> {
    let mut pos = 0;
    let temporal_unit_size = read_leb128(data, &mut pos)? as usize;
    let temporal_unit_end = pos.checked_add(temporal_unit_size)?;
    let frame_unit_size = annexb_length(data, &mut pos, temporal_unit_end).ok()?;
    let frame_unit_end = pos + frame_unit_size;
    let mut obus = Vec::new();
    while pos < frame_unit_end {
        let obu_length = annexb_length(data, &mut pos, frame_unit_end).ok()?;
        let Some(obu) = data.get(pos..pos + obu_length) else {
            break;
        };
        push_low_overhead_obu(obu, &mut obus).ok()?;
        pos += obu_length;
    }
    Some(obus)
}

// an Annex B stream opens on a temporal delimiter OBU, a header byte with no payload
fn opens_annexb_temporal_unit(data: &[u8]) -> bool {
    annexb_leading_obus(data).is_some_and(|obus| {
        obus.starts_with(&[OBU_TEMPORAL_DELIMITER << 3 | OBU_HAS_SIZE_FIELD, 0])
    })
}

// as `opens_obu_stream` asks of a low-overhead file: a temporal delimiter, then a sequence header
pub(crate) fn opens_annexb_stream(data: &[u8]) -> bool {
    annexb_leading_obus(data).is_some_and(|obus| opens_obu_stream(&obus))
}

// the leading temporal units of an Annex B byte stream, each converted to low-overhead OBUs
#[derive(Debug, Default)]
struct AnnexBFramer {
    pending: Vec<u8>,
    // the timing of the buffer the first pending byte arrived in
    head_timing: FrameTiming,
}

impl AnnexBFramer {
    fn push(
        &mut self,
        bytes: &[u8],
        timing: FrameTiming,
    ) -> Result<Vec<TimedTemporalUnit>, G2gError> {
        if self.pending.is_empty() {
            self.head_timing = timing;
        }
        self.pending.extend_from_slice(bytes);
        let mut consumed = 0;
        let mut temporal_units = Vec::new();
        loop {
            let (obus, len) = match annexb_temporal_unit(&self.pending[consumed..]) {
                Ok(Some(temporal_unit)) => temporal_unit,
                Ok(None) => break,
                Err(error) if temporal_units.is_empty() => return Err(error),
                // the broken unit stays pending, so the next push or `finish` fails
                Err(_) => break,
            };
            // a unit that completes here ends in this buffer, so the next one starts in it
            temporal_units.push((obus, core::mem::replace(&mut self.head_timing, timing)));
            consumed += len;
        }
        self.pending.drain(..consumed);
        Ok(temporal_units)
    }

    fn finish(&self) -> Result<(), G2gError> {
        if self.pending.is_empty() {
            Ok(())
        } else {
            Err(G2gError::CapsMismatch)
        }
    }
}

// the last unit waits for the next delimiter unless input proved one unit per buffer
#[derive(Debug, Default)]
struct TemporalUnitFramer {
    units: PendingUnits,
    // consecutive buffers that began on a delimiter
    aligned_runs: u8,
    // one buffer that begins inside a temporal unit proves later ones can open on one by chance
    input_splits_temporal_units: bool,
    // every buffer after the first delimited one goes through the framer
    started: bool,
}

// AV1 shows one picture per temporal unit, in coded order
#[derive(Debug)]
struct TemporalUnitClock {
    latest_stamp_ns: Option<u64>,
    next_pts_ns: Option<u64>,
}

impl Default for TemporalUnitClock {
    fn default() -> Self {
        Self {
            latest_stamp_ns: None,
            next_pts_ns: Some(0),
        }
    }
}

impl TemporalUnitClock {
    fn stamp(&mut self, input: FrameTiming, frame_period_ns: Option<u64>) -> FrameTiming {
        // a source that has stamped a buffer above 0 is not a byte source
        let stamp = if self.latest_stamp_ns.is_some() {
            input.pts()
        } else {
            source_pts(input.pts_ns)
        };
        // the later units of one buffer carry its stamp again
        let new_stamp = stamp.filter(|_| stamp != self.latest_stamp_ns);
        self.latest_stamp_ns = new_stamp.or(self.latest_stamp_ns);
        let pts_ns = new_stamp.or(self.next_pts_ns);
        self.next_pts_ns = pts_ns
            .zip(frame_period_ns)
            .map(|(pts_ns, period_ns)| pts_ns.saturating_add(period_ns));
        if new_stamp.is_some() {
            return input;
        }
        FrameTiming {
            pts_ns: pts_ns.unwrap_or(FrameTiming::PTS_NONE),
            dts_ns: FrameTiming::DTS_NONE,
            ..input
        }
    }
}

impl TemporalUnitFramer {
    fn push(
        &mut self,
        bytes: &[u8],
        timing: FrameTiming,
    ) -> Result<Vec<TimedTemporalUnit>, G2gError> {
        self.started = true;
        let boundary = self.units.bytes.len();
        self.units.bytes.extend_from_slice(bytes);
        let broken = loop {
            match delimited_obu_at(&self.units.bytes, self.units.walked) {
                Ok(Some(obu)) => {
                    if obu.obu_type == OBU_TEMPORAL_DELIMITER {
                        self.units.starts.push((obu.start, timing));
                    }
                    self.units.walked = obu.end;
                }
                Ok(None) => break None,
                Err(error) => break Some(error),
            }
        };
        let opened_a_unit = self
            .units
            .starts
            .iter()
            .any(|&(start, _)| start == boundary);
        if !opened_a_unit {
            self.input_splits_temporal_units = true;
            // the tail of a unit released early goes out on its own
            if boundary == 0 {
                self.units.starts.insert(0, (0, timing));
            }
        } else if boundary > 0 {
            // the first buffer opens a unit by construction
            self.aligned_runs = self.aligned_runs.saturating_add(1);
        }
        let aligned = !self.input_splits_temporal_units
            && self.aligned_runs >= TEMPORAL_UNIT_ALIGNED_CONFIRMATIONS
            && self.units.walked == self.units.bytes.len();
        // OBUs behind the delimiter are the unit that the broken bytes cut off
        let last_unit = &self.units.bytes[self.units.last_start()..self.units.walked];
        let has_picture_obus = obu_ranges(last_unit).is_some_and(|obus| obus.len() > 1);
        let complete_through = if aligned || (broken.is_some() && has_picture_obus) {
            self.units.walked
        } else {
            self.units.last_start()
        };
        let temporal_units = self.units.split_off(complete_through);
        match broken {
            // the broken bytes stay pending, so the next push fails
            Some(_) if !temporal_units.is_empty() => return Ok(temporal_units),
            Some(error) => return Err(error),
            None => {}
        }
        if self.units.bytes.len() > MAX_TEMPORAL_UNIT_BYTES {
            return Err(G2gError::CapsMismatch);
        }
        Ok(temporal_units)
    }

    fn finish(&mut self) -> Result<Option<TimedTemporalUnit>, G2gError> {
        let tail = &self.units.bytes[self.units.walked..];
        // gst's av1parse ends such a stream without an error too
        if delimited_obu_at(tail, 0).is_err() {
            g2g_warn!(
                Target::category(short_type_name::<Av1Parse>()),
                "dropping {} bytes behind the last OBU",
                tail.len()
            );
            self.units.bytes.truncate(self.units.walked);
        }
        Ok(self.units.finish()?.pop())
    }
}

/// Walk the OBUs of one temporal unit and parse the first sequence-header OBU.
/// `None` if none is present or the framing is malformed.
pub(crate) fn extract_seq_header(data: &[u8]) -> Option<Av1SeqHeader> {
    let obus = obu_ranges(data)?;
    obus.iter()
        .filter(|o| o.obu_type == OBU_SEQUENCE_HEADER)
        .find_map(|o| parse_sequence_header(&data[o.payload..o.end]))
}

/// The first sequence-header OBU of a temporal unit, whole (header byte through
/// payload), as a muxer's `av1C` `configOBUs` carries it verbatim. Paired with
/// its parse, so a caller gets consistent record fields and config bytes.
pub(crate) fn seq_header_obu(data: &[u8]) -> Option<(Av1SeqHeader, &[u8])> {
    let obus = obu_ranges(data)?;
    obus.iter()
        .filter(|o| o.obu_type == OBU_SEQUENCE_HEADER)
        .find_map(|o| {
            // Strict: the muxer's av1C must carry real color_config fields.
            parse_sequence_header_at(&data[o.payload..o.end], true)
                .map(|h| (h, &data[o.start..o.end]))
        })
}

/// `OBU_TEMPORAL_DELIMITER` type.
pub(crate) const OBU_TEMPORAL_DELIMITER: u8 = 2;
/// `OBU_FRAME_HEADER` / `OBU_FRAME` types (the ones opening a coded frame).
pub(crate) const OBU_FRAME_HEADER: u8 = 3;
pub(crate) const OBU_FRAME: u8 = 6;
#[cfg(any(
    all(
        any(target_os = "linux", target_os = "windows"),
        feature = "vulkan-video"
    ),
    all(target_os = "windows", feature = "d3d12-decode"),
    feature = "mp4-cenc"
))]
pub(crate) const OBU_TILE_GROUP: u8 = 4;

/// A temporal unit with its temporal-delimiter OBUs stripped, as the ISOBMFF /
/// Matroska AV1 mappings store samples (the container frames the units, so the
/// delimiter is redundant). Unparseable framing passes through unchanged.
#[cfg(feature = "std")]
pub(crate) fn strip_temporal_delimiters(data: &[u8]) -> Vec<u8> {
    let Some(obus) = obu_ranges(data) else {
        return data.to_vec();
    };
    let mut out = Vec::with_capacity(data.len());
    for o in &obus {
        if o.obu_type != OBU_TEMPORAL_DELIMITER {
            out.extend_from_slice(&data[o.start..o.end]);
        }
    }
    out
}

#[cfg(any(feature = "metadata", feature = "std"))]
pub(crate) const OBU_METADATA: u8 = 5;
#[cfg(feature = "metadata")]
const METADATA_TYPE_HDR_CLL: u32 = 1;
#[cfg(feature = "metadata")]
const METADATA_TYPE_HDR_MDCV: u32 = 2;
#[cfg(any(feature = "metadata", feature = "std"))]
pub(crate) const METADATA_TYPE_ITUT_T35: u32 = 4;

#[cfg(feature = "metadata")]
fn metadata_obu_info(temporal_unit: &[u8]) -> crate::sei::SeiInfo {
    let mut info = crate::sei::SeiInfo::default();
    let mut hdr = g2g_core::meta::HdrStaticMeta::default();
    for obu in obus(temporal_unit) {
        if obu.obu_type != OBU_METADATA {
            continue;
        }
        let mut at = 0;
        let Some(metadata_type) = read_leb128(obu.payload, &mut at) else {
            continue;
        };
        // AV1 6.7.1: the last nonzero byte carries the trailing one bit
        let Some(trailing) = obu.payload.iter().rposition(|&byte| byte != 0) else {
            continue;
        };
        let Some(content) = obu.payload.get(at..trailing) else {
            continue;
        };
        match metadata_type {
            METADATA_TYPE_HDR_CLL => {
                if let Some((cll, fall)) = crate::sei::parse_content_light_level(content) {
                    hdr.max_content_light_level = Some(cll);
                    hdr.max_frame_average_light_level = Some(fall);
                }
            }
            METADATA_TYPE_HDR_MDCV => {
                if let Some(mastering) = parse_mastering_display(content) {
                    hdr.mastering = Some(mastering);
                }
            }
            METADATA_TYPE_ITUT_T35 => {
                crate::cea::parse_caption_payload(content, &mut info.captions);
                if let Some(hdr10_plus) = crate::sei::parse_hdr10_plus(content) {
                    info.hdr10_plus = Some(hdr10_plus);
                }
            }
            _ => {}
        }
    }
    info.hdr = (!hdr.is_empty()).then_some(hdr);
    info
}

#[cfg(feature = "metadata")]
fn parse_mastering_display(p: &[u8]) -> Option<g2g_core::meta::MasteringDisplay> {
    use crate::bereader::{be_u16, be_u32};
    use g2g_core::meta::{Chromaticity, MasteringDisplay};
    // AV1 6.7.4: chromaticity is 0.16 fixed point, peak luminance 24.8 and black level 18.14
    const CHROMATICITY_ONE: f32 = (1u32 << 16) as f32;
    const MAX_LUMINANCE_ONE: f32 = (1u32 << 8) as f32;
    const MIN_LUMINANCE_ONE: f32 = (1u32 << 14) as f32;
    let chroma = |i: usize| -> Option<Chromaticity> {
        Some(Chromaticity {
            x: f32::from(be_u16(p, i * 4)?) / CHROMATICITY_ONE,
            y: f32::from(be_u16(p, i * 4 + 2)?) / CHROMATICITY_ONE,
        })
    };
    Some(MasteringDisplay {
        // AV1 codes the primaries red, green, blue
        display_primaries: [chroma(0)?, chroma(1)?, chroma(2)?],
        white_point: chroma(3)?,
        max_luminance: be_u32(p, 16)? as f32 / MAX_LUMINANCE_ONE,
        min_luminance: be_u32(p, 20)? as f32 / MIN_LUMINANCE_ONE,
    })
}

/// Whether a temporal unit is a random-access (sync) sample: it carries a
/// sequence header (encoders re-send it on key frames), or its first frame OBU
/// codes `frame_type == KEY` with `show_existing_frame == 0`. Malformed framing
/// is not a sync point. Used for a muxer's keyframe flag and for the MPEG-TS
/// demuxer's seek resume point.
pub(crate) fn av1_keyframe(data: &[u8]) -> bool {
    let Some(obus) = obu_ranges(data) else {
        return false;
    };
    if obus.iter().any(|o| o.obu_type == OBU_SEQUENCE_HEADER) {
        return true;
    }
    for o in &obus {
        if o.obu_type == OBU_FRAME || o.obu_type == OBU_FRAME_HEADER {
            // show_existing_frame(1), frame_type(2): KEY = 0. (A
            // reduced-still-picture stream omits these bits, but such a stream
            // is a single still whose unit carries the sequence header above.)
            let Some(&b0) = data.get(o.payload) else {
                return false;
            };
            let show_existing = b0 >> 7 == 1;
            let frame_type = (b0 >> 5) & 3;
            return !show_existing && frame_type == 0;
        }
    }
    false
}

/// Parse a sequence-header OBU payload. The geometry / level prefix is
/// required; the tail through `film_grain_params_present` is best-effort for
/// the caps parse (a truncated header keeps the 8-bit 4:2:0 defaults) and
/// required when `strict` (the muxer's `av1C` and a decoder need real fields).
fn parse_sequence_header(payload: &[u8]) -> Option<Av1SeqHeader> {
    parse_sequence_header_at(payload, false)
}

/// [`parse_sequence_header`] requiring the whole header, so `detail` is set.
pub(crate) fn parse_complete_sequence_header(payload: &[u8]) -> Option<Av1SeqHeader> {
    parse_sequence_header_at(payload, true)
}

fn parse_sequence_header_at(payload: &[u8], strict: bool) -> Option<Av1SeqHeader> {
    let mut br = BitReader::new(payload);
    let seq_profile = br.read_bits(3)? as u8;
    let still_picture = br.read_bit()? == 1;
    let reduced_still_picture_header = br.read_bit()?;

    let mut level = 0u8;
    let mut tier = 0u8;
    let mut timing_info_present = 0u32;
    let mut decoder_model = None;
    let mut initial_display_delay_present = 0u32;
    let mut operating_points_cnt_minus_1 = 0u32;
    let mut operating_point_idc0 = 0u16;
    let mut framerate_q16 = None;
    if reduced_still_picture_header == 1 {
        level = br.read_bits(5)? as u8;
    } else {
        timing_info_present = br.read_bit()?;
        let mut buffer_delay_length = 0u32;
        if timing_info_present == 1 {
            let num_units_in_display_tick = br.read_bits(32)?;
            let time_scale = br.read_bits(32)?;
            let equal_picture_interval = br.read_bit()? == 1;
            if equal_picture_interval {
                let num_ticks_per_picture_minus_1 = read_uvlc(&mut br)?;
                framerate_q16 = num_ticks_per_picture_minus_1
                    .checked_add(1)
                    .and_then(|ticks_per_picture| {
                        num_units_in_display_tick.checked_mul(ticks_per_picture)
                    })
                    .and_then(|picture_ticks| {
                        framerate_q16_from_fraction(time_scale, picture_ticks)
                    })
                    .filter(|&q16| q16 > 0);
            }
            let decoder_model_info_present = br.read_bit()? == 1;
            if decoder_model_info_present {
                buffer_delay_length = br.read_bits(5)? + 1; // buffer_delay_length_minus_1
                br.read_bits(32)?; // num_units_in_decoding_tick
                let buffer_removal_time_length = br.read_bits(5)? as u8 + 1;
                let frame_presentation_time_length = br.read_bits(5)? as u8 + 1;
                decoder_model = Some(Av1DecoderModel {
                    frame_presentation_time_length: (!equal_picture_interval)
                        .then_some(frame_presentation_time_length),
                    buffer_removal_time_length,
                    modelled_operating_points: [None; AV1_MAX_OPERATING_POINTS],
                });
            }
        }
        initial_display_delay_present = br.read_bit()?;
        operating_points_cnt_minus_1 = br.read_bits(5)?;
        for i in 0..=operating_points_cnt_minus_1 {
            let operating_point_idc = br.read_bits(12)? as u16;
            let seq_level_idx = br.read_bits(5)?;
            let seq_tier = if seq_level_idx > 7 {
                br.read_bit()? // seq_tier[i]
            } else {
                0
            };
            if i == 0 {
                // The first operating point is what `av1C` describes.
                operating_point_idc0 = operating_point_idc;
                level = seq_level_idx as u8;
                tier = seq_tier as u8;
            }
            if let Some(model) = &mut decoder_model {
                let decoder_model_present_for_this_op = br.read_bit()? == 1;
                if decoder_model_present_for_this_op {
                    model.modelled_operating_points[i as usize] = Some(operating_point_idc);
                    // operating_parameters_info(i): two f(n) delays + a flag.
                    br.read_bits(buffer_delay_length)?; // decoder_buffer_delay
                    br.read_bits(buffer_delay_length)?; // encoder_buffer_delay
                    br.read_bit()?; // low_delay_mode_flag
                }
            }
            if initial_display_delay_present == 1 && br.read_bit()? == 1 {
                br.read_bits(4)?; // initial_display_delay_minus_1[i]
            }
        }
    }

    let frame_width_bits_minus_1 = br.read_bits(4)?;
    let frame_height_bits_minus_1 = br.read_bits(4)?;
    let max_frame_width = br.read_bits(frame_width_bits_minus_1 + 1)? + 1;
    let max_frame_height = br.read_bits(frame_height_bits_minus_1 + 1)? + 1;

    let mut header = Av1SeqHeader {
        width: max_frame_width,
        height: max_frame_height,
        profile: seq_profile,
        level,
        tier,
        // 8-bit 4:2:0 defaults; overwritten from color_config below.
        high_bitdepth: false,
        twelve_bit: false,
        monochrome: false,
        subsampling_x: true,
        subsampling_y: true,
        chroma_sample_position: 0,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        framerate_q16,
        detail: None,
    };
    let Some((tools, color)) =
        parse_color_config(&mut br, reduced_still_picture_header, seq_profile)
    else {
        // Truncated tail: the caps parse only needs the geometry.
        return (!strict).then_some(header);
    };
    header.high_bitdepth = color.high_bitdepth;
    header.twelve_bit = color.twelve_bit;
    header.monochrome = color.monochrome;
    header.subsampling_x = color.subsampling_x;
    header.subsampling_y = color.subsampling_y;
    header.chroma_sample_position = color.chroma_sample_position;
    header.colorimetry = color.colorimetry();
    let mut read_trailer = || {
        // the monochrome branch of color_config codes no separate_uv_delta_q
        let separate_uv_delta_q = !color.monochrome && br.read_bit()? == 1;
        let film_grain_params_present = br.read_bit()? == 1;
        Some((separate_uv_delta_q, film_grain_params_present))
    };
    let Some((separate_uv_delta_q, film_grain_params_present)) = read_trailer() else {
        return (!strict).then_some(header);
    };
    header.detail = Some(Av1SeqHeaderDetail {
        still_picture,
        reduced_still_picture_header: reduced_still_picture_header == 1,
        timing_info_present_flag: timing_info_present == 1,
        decoder_model_info_present_flag: decoder_model.is_some(),
        decoder_model,
        initial_display_delay_present_flag: initial_display_delay_present == 1,
        operating_points_cnt_minus_1: operating_points_cnt_minus_1 as u8,
        operating_point_idc0,
        frame_width_bits_minus_1: frame_width_bits_minus_1 as u8,
        frame_height_bits_minus_1: frame_height_bits_minus_1 as u8,
        tools,
        color_description_present_flag: color.color_description_present_flag,
        color_primaries: color.color_primaries,
        transfer_characteristics: color.transfer_characteristics,
        matrix_coefficients: color.matrix_coefficients,
        color_range: color.color_range,
        separate_uv_delta_q,
        film_grain_params_present,
    });
    Some(header)
}

/// What `color_config` (spec 5.5.2) codes: the sample layout the geometry parse
/// folds into [`Av1SeqHeader`], and the colour description.
struct ColorConfig {
    high_bitdepth: bool,
    twelve_bit: bool,
    monochrome: bool,
    subsampling_x: bool,
    subsampling_y: bool,
    chroma_sample_position: u8,
    color_description_present_flag: bool,
    color_primaries: u8,
    transfer_characteristics: u8,
    matrix_coefficients: u8,
    color_range: bool,
}

impl ColorConfig {
    fn colorimetry(&self) -> g2g_core::Colorimetry {
        g2g_core::Colorimetry::from_cicp(
            self.color_primaries,
            self.transfer_characteristics,
            self.matrix_coefficients,
            self.color_range,
        )
    }
}

/// Parse the flag block between the geometry and `color_config` (spec 5.5.1)
/// and `color_config` itself (5.5.2) up to `separate_uv_delta_q`. `None` on
/// truncation.
fn parse_color_config(
    br: &mut BitReader,
    reduced_still_picture_header: u32,
    seq_profile: u8,
) -> Option<(Av1SequenceTools, ColorConfig)> {
    let mut tools = Av1SequenceTools {
        seq_force_screen_content_tools: SELECT_SCREEN_CONTENT_TOOLS,
        seq_force_integer_mv: SELECT_INTEGER_MV,
        ..Av1SequenceTools::default()
    };
    if reduced_still_picture_header == 0 && br.read_bit()? == 1 {
        tools.frame_id_numbers_present_flag = true;
        tools.delta_frame_id_length_minus_2 = br.read_bits(4)? as u8;
        tools.additional_frame_id_length_minus_1 = br.read_bits(3)? as u8;
    }
    tools.use_128x128_superblock = br.read_bit()? == 1;
    tools.enable_filter_intra = br.read_bit()? == 1;
    tools.enable_intra_edge_filter = br.read_bit()? == 1;
    if reduced_still_picture_header == 0 {
        tools.enable_interintra_compound = br.read_bit()? == 1;
        tools.enable_masked_compound = br.read_bit()? == 1;
        tools.enable_warped_motion = br.read_bit()? == 1;
        tools.enable_dual_filter = br.read_bit()? == 1;
        tools.enable_order_hint = br.read_bit()? == 1;
        if tools.enable_order_hint {
            tools.enable_jnt_comp = br.read_bit()? == 1;
            tools.enable_ref_frame_mvs = br.read_bit()? == 1;
        }
        // seq_choose_screen_content_tools -> SELECT, else an explicit bit.
        if br.read_bit()? == 0 {
            tools.seq_force_screen_content_tools = br.read_bit()? as u8;
        }
        // seq_choose_integer_mv -> SELECT, else an explicit bit.
        if tools.seq_force_screen_content_tools > 0 && br.read_bit()? == 0 {
            tools.seq_force_integer_mv = br.read_bit()? as u8;
        }
        if tools.enable_order_hint {
            tools.order_hint_bits = br.read_bits(3)? as u8 + 1; // order_hint_bits_minus_1
        }
    }
    tools.enable_superres = br.read_bit()? == 1;
    tools.enable_cdef = br.read_bit()? == 1;
    tools.enable_restoration = br.read_bit()? == 1;

    // color_config (spec 5.5.2).
    let high_bitdepth = br.read_bit()? == 1;
    let twelve_bit = if seq_profile == 2 && high_bitdepth {
        br.read_bit()? == 1
    } else {
        false
    };
    let monochrome = if seq_profile == 1 {
        false
    } else {
        br.read_bit()? == 1
    };
    // Absent a color_description the three fields are CICP unspecified.
    let color_description_present_flag = br.read_bit()? == 1;
    let (mut primaries, mut transfer, mut matrix) =
        (CICP_UNSPECIFIED, CICP_UNSPECIFIED, CICP_UNSPECIFIED);
    if color_description_present_flag {
        primaries = br.read_bits(8)?;
        transfer = br.read_bits(8)?;
        matrix = br.read_bits(8)?;
    }
    let mut color = ColorConfig {
        high_bitdepth,
        twelve_bit,
        monochrome,
        subsampling_x: true,
        subsampling_y: true,
        chroma_sample_position: 0,
        color_description_present_flag,
        color_primaries: primaries as u8,
        transfer_characteristics: transfer as u8,
        matrix_coefficients: matrix as u8,
        color_range: false,
    };
    // CP_BT_709 / TC_SRGB / MC_IDENTITY: the RGB case with no subsampling.
    let identity_matrix = matrix == 0 && primaries == 1 && transfer == 13;
    if monochrome {
        color.color_range = br.read_bit()? == 1;
        return Some((tools, color));
    }
    if identity_matrix {
        // The GBR case codes no range bit: it is full by definition.
        color.color_range = true;
        color.subsampling_x = false;
        color.subsampling_y = false;
        return Some((tools, color));
    }
    color.color_range = br.read_bit()? == 1;
    let (ssx, ssy) = match seq_profile {
        0 => (true, true),
        1 => (false, false),
        _ => {
            if twelve_bit {
                let ssx = br.read_bit()? == 1;
                let ssy = if ssx { br.read_bit()? == 1 } else { false };
                (ssx, ssy)
            } else {
                (true, false)
            }
        }
    };
    color.subsampling_x = ssx;
    color.subsampling_y = ssy;
    if ssx && ssy {
        color.chroma_sample_position = br.read_bits(2)? as u8;
    }
    Some((tools, color))
}

/// AV1 unsigned variable-length code (spec `uvlc()`): count leading zeros, then
/// read that many value bits. `>= 32` leading zeros saturates with no value read.
pub(crate) fn read_uvlc(br: &mut BitReader) -> Option<u32> {
    let mut leading_zeros = 0u32;
    while br.read_bit()? == 0 {
        leading_zeros = leading_zeros.saturating_add(1);
    }
    if leading_zeros >= 32 {
        return Some(u32::MAX);
    }
    let value = br.read_bits(leading_zeros)?;
    Some(value + (1u32 << leading_zeros) - 1)
}

/// Fuzzing entry: walk an AV1 temporal unit's OBUs and parse the sequence
/// header (the hand-written LEB128 / bit-reader path). Exposed only under
/// `--cfg fuzzing` (set by cargo-fuzz) so the normal public API is unchanged.
#[cfg(fuzzing)]
pub fn fuzz_parse(data: &[u8]) {
    let _ = extract_seq_header(data);
}

/// Parse an `av1C` (AV1CodecConfigurationRecord) body into its config OBUs (the
/// sequence header). Layout: [0] `marker` (1) + `version` (7, must be 1), [1..4]
/// seq profile / level / tier / bit-depth / chroma flags, then the config OBUs to
/// the end. AV1 samples are already OBU framed, so only the sequence header is
/// needed for init and no per-sample reframing happens. `None` on a bad marker /
/// version or empty config OBUs.
pub(crate) fn parse_av1c_config(av1c: &[u8]) -> Option<Vec<u8>> {
    let b0 = *av1c.first()?;
    if (b0 >> 7) != 1 || (b0 & 0x7F) != 1 {
        return None;
    }
    let obus = av1c.get(4..)?;
    if obus.is_empty() {
        return None;
    }
    Some(obus.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annexb::BitWriter;
    use crate::testutil::{frame_with_bytes, CollectSink};
    use alloc::vec;

    fn leb128(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let mut byte = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if v == 0 {
                break;
            }
        }
        out
    }

    /// Bits needed to represent `v` (at least 1).
    fn bits_for(v: u32) -> u32 {
        if v == 0 {
            1
        } else {
            32 - v.leading_zeros()
        }
    }

    /// A non-reduced sequence-header OBU payload for `width` x `height` at
    /// `profile`: one operating point, no timing / decoder-model / display-delay.
    fn seq_header_payload(width: u32, height: u32, profile: u8) -> Vec<u8> {
        let mut w = BitWriter::default();
        write_header_through_geometry(&mut w, profile, (width, height));
        w.align_to_byte();
        w.into_bytes()
    }

    fn write_header_through_geometry(w: &mut BitWriter, profile: u8, (width, height): (u32, u32)) {
        w.write_bits(profile as u32, 3); // seq_profile
        w.write_bit(0); // still_picture
        w.write_bit(0); // reduced_still_picture_header
        w.write_bit(0); // timing_info_present_flag
        w.write_bit(0); // initial_display_delay_present_flag
        w.write_bits(0, 5); // operating_points_cnt_minus_1
        w.write_bits(0, 12); // operating_point_idc[0]
        w.write_bits(0, 5); // seq_level_idx[0] (<= 7, no tier)
        write_geometry(w, (width, height));
    }

    fn write_geometry(w: &mut BitWriter, (width, height): (u32, u32)) {
        let (wm1, hm1) = (width - 1, height - 1);
        let (nw, nh) = (bits_for(wm1), bits_for(hm1));
        w.write_bits(nw - 1, 4); // frame_width_bits_minus_1
        w.write_bits(nh - 1, 4); // frame_height_bits_minus_1
        w.write_bits(wm1, nw); // max_frame_width_minus_1
        w.write_bits(hm1, nh); // max_frame_height_minus_1
    }

    /// A reduced-still-picture sequence-header OBU payload.
    fn reduced_seq_header_payload(width: u32, height: u32, profile: u8) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.write_bits(profile as u32, 3); // seq_profile
        w.write_bit(1); // still_picture
        w.write_bit(1); // reduced_still_picture_header
        w.write_bits(0, 5); // seq_level_idx[0]
        let (wm1, hm1) = (width - 1, height - 1);
        let (nw, nh) = (bits_for(wm1), bits_for(hm1));
        w.write_bits(nw - 1, 4);
        w.write_bits(nh - 1, 4);
        w.write_bits(wm1, nw);
        w.write_bits(hm1, nh);
        w.align_to_byte();
        w.into_bytes()
    }

    /// Wrap `payload` as a size-delimited OBU of `obu_type`.
    fn obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
        let header = (obu_type << 3) | 0x02; // ext_flag=0, has_size_field=1
        let mut out = vec![header];
        out.extend_from_slice(&leb128(payload.len() as u64));
        out.extend_from_slice(payload);
        out
    }

    /// A temporal unit: a temporal-delimiter OBU then a sequence-header OBU.
    fn temporal_unit(width: u32, height: u32, profile: u8) -> Vec<u8> {
        let mut tu = obu(2, &[]); // OBU_TEMPORAL_DELIMITER
        tu.extend_from_slice(&obu(
            OBU_SEQUENCE_HEADER,
            &seq_header_payload(width, height, profile),
        ));
        tu
    }

    #[test]
    fn recovers_1920x1080_after_temporal_delimiter() {
        let info =
            extract_seq_header(&temporal_unit(1920, 1080, 0)).expect("seq header must parse");
        assert_eq!((info.width, info.height), (1920, 1080));
        assert_eq!(info.profile, 0);
    }

    #[test]
    fn recovers_non_power_of_two_dimensions() {
        let info = extract_seq_header(&temporal_unit(1280, 720, 2)).expect("seq header must parse");
        assert_eq!((info.width, info.height), (1280, 720));
        assert_eq!(info.profile, 2);
    }

    #[test]
    fn parses_reduced_still_picture_header() {
        let obu = obu(
            OBU_SEQUENCE_HEADER,
            &reduced_seq_header_payload(800, 600, 1),
        );
        let info = extract_seq_header(&obu).expect("reduced seq header must parse");
        assert_eq!((info.width, info.height), (800, 600));
        assert_eq!(info.profile, 1);
    }

    #[test]
    fn ignores_a_frame_obu_without_a_sequence_header() {
        // A temporal delimiter + a frame OBU (type 6) carries no sequence header.
        let mut tu = obu(2, &[]);
        tu.extend_from_slice(&obu(6, &[0xAA, 0xBB, 0xCC]));
        assert!(extract_seq_header(&tu).is_none());
    }

    #[test]
    fn rejects_forbidden_bit_and_empty() {
        assert!(
            extract_seq_header(&[0x80]).is_none(),
            "obu_forbidden_bit set"
        );
        assert!(extract_seq_header(&[]).is_none());
    }

    #[test]
    fn read_leb128_decodes_multibyte() {
        // 300 = 0xAC 0x02 in LEB128.
        let mut pos = 0;
        assert_eq!(read_leb128(&[0xAC, 0x02], &mut pos), Some(300));
        assert_eq!(pos, 2);
    }

    #[test]
    fn read_leb128_refuses_a_value_above_u32() {
        let mut pos = 0;
        assert_eq!(
            read_leb128(&leb128(u64::from(u32::MAX) + 1), &mut pos),
            None
        );
        pos = 0;
        assert_eq!(
            read_leb128(&leb128(u64::from(u32::MAX)), &mut pos),
            Some(u32::MAX)
        );
    }

    // -- Element-level tests (drive Av1Parse::process directly) -------------

    fn av1_caps() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::Av1,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    #[cfg(feature = "metadata")]
    #[tokio::test]
    async fn metadata_obus_become_hdr_and_caption_frame_meta() {
        use crate::cea::{cc_t35_payload, CcTriple};
        use g2g_core::meta::{CaptionMeta, CaptionTriple, HdrStaticMeta};
        const TRAILING_ONE_BIT: u8 = 0x80;
        let metadata_obu = |metadata_type: u8, content: &[u8]| {
            obu(
                OBU_METADATA,
                &[&[metadata_type][..], content, &[TRAILING_ONE_BIT]].concat(),
            )
        };
        // BT.2020 red, green, blue and D65 in 0.16 fixed point, then 1000 and 0.005 cd/m2
        let mut mdcv = Vec::new();
        for (x, y) in [
            (0.708, 0.292),
            (0.170, 0.797),
            (0.131, 0.046),
            (0.3127, 0.3290),
        ] {
            mdcv.extend_from_slice(&((x * 65536.0f64) as u16).to_be_bytes());
            mdcv.extend_from_slice(&((y * 65536.0f64) as u16).to_be_bytes());
        }
        mdcv.extend_from_slice(&(1000u32 << 8).to_be_bytes());
        mdcv.extend_from_slice(&((0.005f64 * 16384.0) as u32).to_be_bytes());
        let cll = [1200u16.to_be_bytes(), 300u16.to_be_bytes()].concat();
        let triple = CcTriple {
            cc_type: 0,
            b0: 0x94,
            b1: 0x2C,
        };
        let first = [
            temporal_unit(1920, 1080, 0),
            metadata_obu(METADATA_TYPE_HDR_MDCV as u8, &mdcv),
            metadata_obu(METADATA_TYPE_HDR_CLL as u8, &cll),
            metadata_obu(METADATA_TYPE_ITUT_T35 as u8, &cc_t35_payload(&[triple])),
        ]
        .concat();
        let second = obu(OBU_TEMPORAL_DELIMITER, &[]);

        let mut parse = Av1Parse::new();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();
        for (sequence, unit) in [first, second].into_iter().enumerate() {
            let frame = frame_with_bytes(sequence as u64, unit);
            parse
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .unwrap();
        }
        let frames: Vec<&Frame> = sink
            .packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => Some(frame),
                _ => None,
            })
            .collect();
        assert_eq!(frames.len(), 2);
        for frame in &frames {
            let hdr = frame
                .meta
                .get::<HdrStaticMeta>()
                .expect("latched HDR metadata");
            let mastering = hdr.mastering.expect("mastering display");
            assert!(
                (mastering.display_primaries[0].x - 0.708).abs() < 1e-4,
                "red x"
            );
            assert!(
                (mastering.white_point.y - 0.3290).abs() < 1e-4,
                "D65 white y"
            );
            assert!((mastering.max_luminance - 1000.0).abs() < 1e-3);
            assert!((mastering.min_luminance - 0.005).abs() < 1e-4);
            assert_eq!(hdr.max_content_light_level, Some(1200));
            assert_eq!(hdr.max_frame_average_light_level, Some(300));
        }
        let captions: Vec<CaptionTriple> = frames[0]
            .meta
            .get::<CaptionMeta>()
            .expect("captions")
            .iter()
            .copied()
            .collect();
        assert_eq!(captions, [triple.into()]);
        assert!(frames[1].meta.get::<CaptionMeta>().is_none());
    }

    #[tokio::test]
    async fn emits_caps_changed_before_first_data_frame() {
        let mut parse = Av1Parse::new();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();

        let frame = frame_with_bytes(0, temporal_unit(1920, 1080, 0));
        parse
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();

        assert_eq!(sink.packets.len(), 2, "expected CapsChanged then DataFrame");
        match &sink.packets[0] {
            PipelinePacket::CapsChanged(Caps::CompressedVideo { width, height, .. }) => {
                assert_eq!(*width, Dim::Fixed(1920));
                assert_eq!(*height, Dim::Fixed(1080));
            }
            other => panic!("expected CapsChanged first, got {other:?}"),
        }
        assert!(matches!(sink.packets[1], PipelinePacket::DataFrame(_)));
        assert_eq!(parse.caps_changes_emitted(), 1);
    }

    #[tokio::test]
    async fn does_not_re_emit_caps_when_unchanged() {
        let mut parse = Av1Parse::new();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();

        for seq in 0..3 {
            let frame = frame_with_bytes(seq, temporal_unit(1280, 720, 0));
            parse
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .unwrap();
        }

        let caps_count = sink
            .packets
            .iter()
            .filter(|p| matches!(p, PipelinePacket::CapsChanged(_)))
            .count();
        assert_eq!(
            caps_count, 1,
            "CapsChanged fires once for identical dimensions"
        );
    }

    #[tokio::test]
    async fn re_emits_caps_on_resolution_change() {
        let mut parse = Av1Parse::new();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();

        parse
            .process(
                PipelinePacket::DataFrame(frame_with_bytes(0, temporal_unit(1280, 720, 0))),
                &mut sink,
            )
            .await
            .unwrap();
        parse
            .process(
                PipelinePacket::DataFrame(frame_with_bytes(1, temporal_unit(1920, 1080, 0))),
                &mut sink,
            )
            .await
            .unwrap();

        let widths: Vec<Dim> = sink
            .packets
            .iter()
            .filter_map(|p| match p {
                PipelinePacket::CapsChanged(Caps::CompressedVideo { width, .. }) => {
                    Some(width.clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(widths, vec![Dim::Fixed(1280), Dim::Fixed(1920)]);
        assert_eq!(parse.caps_changes_emitted(), 2);
    }

    fn delimited_unit(tag: u8, with_sequence_header: bool) -> Vec<u8> {
        let mut unit = obu(OBU_TEMPORAL_DELIMITER, &[]);
        if with_sequence_header {
            unit.extend(obu(OBU_SEQUENCE_HEADER, &seq_header_payload(64, 48, 0)));
        }
        unit.extend(obu(OBU_FRAME, &[tag; 7]));
        unit
    }

    fn delimited_units(count: u8) -> Vec<Vec<u8>> {
        (0..count)
            .map(|tag| delimited_unit(tag, tag == 0))
            .collect()
    }

    fn data_payloads(sink: &CollectSink) -> Vec<Vec<u8>> {
        sink.packets
            .iter()
            .filter_map(|p| match p {
                PipelinePacket::DataFrame(f) => f.domain.as_system_slice().map(<[u8]>::to_vec),
                _ => None,
            })
            .collect()
    }

    async fn push_each(parse: &mut Av1Parse, buffers: &[Vec<u8>], sink: &mut CollectSink) {
        for (sequence, buffer) in buffers.iter().enumerate() {
            parse
                .process(
                    PipelinePacket::DataFrame(frame_with_bytes(sequence as u64, buffer.clone())),
                    sink,
                )
                .await
                .unwrap();
        }
    }

    const OBU_FIXTURE: &[u8] = include_bytes!("../tests/fixtures/av1_321x181.obu");
    // tools/av1-annexb-fixture.sh: gst's av1parse writes it from OBU_FIXTURE and reads it back to those bytes
    const ANNEXB_FIXTURE: &[u8] = include_bytes!("../tests/fixtures/av1_321x181_annexb.obu");

    async fn parse_annexb(
        mut parse: Av1Parse,
        buffers: &[Vec<u8>],
    ) -> Result<CollectSink, G2gError> {
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();
        for (sequence, buffer) in buffers.iter().enumerate() {
            let frame = frame_with_bytes(sequence as u64, buffer.clone());
            parse
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await?;
        }
        parse.process(PipelinePacket::Eos, &mut sink).await?;
        Ok(sink)
    }

    #[tokio::test]
    async fn annexb_input_comes_out_as_the_obu_stream_gst_converts_it_to() {
        let delimiters = obu_ranges(OBU_FIXTURE)
            .unwrap()
            .iter()
            .filter(|obu| obu.obu_type == OBU_TEMPORAL_DELIMITER)
            .count();
        // lands inside sizes, OBUs and units
        let chunk_len = 7;
        for (parse, chunk_len) in [
            (Av1Parse::reframing(), chunk_len),
            (Av1Parse::new(), ANNEXB_FIXTURE.len()),
        ] {
            let chunks: Vec<Vec<u8>> = ANNEXB_FIXTURE
                .chunks(chunk_len)
                .map(<[u8]>::to_vec)
                .collect();
            let sink = parse_annexb(parse, &chunks).await.unwrap();
            let units = data_payloads(&sink);
            assert_eq!(units.len(), delimiters, "one buffer per temporal unit");
            assert!(units.iter().all(|unit| opens_temporal_unit(unit)));
            assert_eq!(units.concat(), OBU_FIXTURE);
            assert!(matches!(
                sink.packets[0],
                PipelinePacket::CapsChanged(Caps::CompressedVideo {
                    width: Dim::Fixed(321),
                    height: Dim::Fixed(181),
                    ..
                })
            ));
        }
    }

    #[tokio::test]
    async fn annexb_lengths_that_overrun_their_unit_fail_the_parse() {
        let mut first_unit_end = 0;
        let first_unit_size = read_leb128(ANNEXB_FIXTURE, &mut first_unit_end).unwrap() as usize;
        first_unit_end += first_unit_size;
        // a temporal unit of 3 bytes holding a frame unit of 2 whose one OBU claims 2
        let overrun = [3, 2, 2, OBU_TEMPORAL_DELIMITER << 3];
        let corrupt = [&ANNEXB_FIXTURE[..first_unit_end], &overrun[..]].concat();
        assert_eq!(
            parse_annexb(Av1Parse::reframing(), &[corrupt]).await.err(),
            Some(G2gError::CapsMismatch)
        );
        let truncated = ANNEXB_FIXTURE[..ANNEXB_FIXTURE.len() - 1].to_vec();
        assert_eq!(
            parse_annexb(Av1Parse::reframing(), &[truncated])
                .await
                .err(),
            Some(G2gError::CapsMismatch),
            "a stream that ends inside a unit"
        );
    }

    #[test]
    fn annexb_sniff_wants_a_sequence_header_after_the_delimiter() {
        assert!(opens_annexb_stream(ANNEXB_FIXTURE));
        assert!(!opens_annexb_stream(OBU_FIXTURE));
        // a temporal unit of one frame unit holding only a delimiter OBU
        let delimiter_only = [3, 2, 1, OBU_TEMPORAL_DELIMITER << 3];
        assert!(opens_annexb_temporal_unit(&delimiter_only));
        assert!(!opens_annexb_stream(&delimiter_only));
    }

    #[tokio::test]
    async fn reframing_splits_a_chunked_obu_stream_into_temporal_units() {
        let units = delimited_units(4);
        let stream = units.concat();
        // lands on no unit start
        let chunk_len = 9;
        let chunks: Vec<Vec<u8>> = stream.chunks(chunk_len).map(<[u8]>::to_vec).collect();
        let mut parse = Av1Parse::reframing();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();

        push_each(&mut parse, &chunks, &mut sink).await;
        assert_eq!(
            data_payloads(&sink),
            units[..units.len() - 1],
            "every unit but the last is out, whole"
        );
        parse.process(PipelinePacket::Eos, &mut sink).await.unwrap();
        assert_eq!(data_payloads(&sink), units, "Eos flushes the last one");
        assert!(matches!(
            sink.packets[0],
            PipelinePacket::CapsChanged(Caps::CompressedVideo {
                width: Dim::Fixed(64),
                height: Dim::Fixed(48),
                ..
            })
        ));
    }

    #[tokio::test]
    async fn reframing_stops_holding_once_the_input_proves_unit_aligned() {
        let units = delimited_units(4);
        let mut parse = Av1Parse::reframing();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();

        push_each(&mut parse, &units, &mut sink).await;
        assert_eq!(
            data_payloads(&sink),
            units,
            "a unit-per-buffer upstream is not held back a frame"
        );
    }

    #[cfg(feature = "metadata")]
    #[tokio::test]
    async fn reframing_keeps_each_buffers_meta_on_the_unit_it_starts() {
        use g2g_core::meta::{CropMeta, CropRectangle};
        const UNIT_SPACING_NS: u64 = 1_000;
        let crop = |index: u32| CropMeta {
            rectangle: CropRectangle {
                left: index,
                top: 0,
                width: 1,
                height: 1,
            },
        };
        let units = delimited_units(3);
        let mut parse = Av1Parse::reframing();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();
        for (index, unit) in units.iter().enumerate() {
            let mut frame = frame_with_bytes(index as u64, unit.clone());
            frame.timing.pts_ns = index as u64 * UNIT_SPACING_NS;
            frame.meta.attach(crop(index as u32));
            parse
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .unwrap();
        }
        parse.process(PipelinePacket::Eos, &mut sink).await.unwrap();
        let crops: Vec<Option<CropMeta>> = sink
            .packets
            .iter()
            .filter_map(|p| match p {
                PipelinePacket::DataFrame(f) => Some(f.meta.get::<CropMeta>().copied()),
                _ => None,
            })
            .collect();
        let expected: Vec<Option<CropMeta>> =
            (0..units.len() as u32).map(|i| Some(crop(i))).collect();
        assert_eq!(crops, expected);
    }

    #[tokio::test]
    async fn buffers_that_split_temporal_units_never_release_one_early() {
        let units = delimited_units(7);
        let delimiter_len = obu(OBU_TEMPORAL_DELIMITER, &[]).len();
        let head = |n: usize| units[n][..delimiter_len].to_vec();
        let tail = |n: usize| units[n][delimiter_len..].to_vec();
        // one split buffer, then two that open on a unit
        let buffers = [
            [units[0].clone(), head(1)].concat(),
            [tail(1), head(2)].concat(),
            tail(2),
            units[3].clone(),
            units[4].clone(),
            head(5),
            [tail(5), units[6].clone()].concat(),
        ];
        let mut parse = Av1Parse::reframing();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();

        push_each(&mut parse, &buffers, &mut sink).await;
        parse.process(PipelinePacket::Eos, &mut sink).await.unwrap();
        assert_eq!(data_payloads(&sink), units);
    }

    #[tokio::test]
    async fn the_tail_of_a_unit_released_early_keeps_its_bytes_and_stops_early_release() {
        let units = delimited_units(5);
        let delimiter_len = obu(OBU_TEMPORAL_DELIMITER, &[]).len();
        let head = units[3][..delimiter_len].to_vec();
        let tail = units[3][delimiter_len..].to_vec();
        let buffers = [
            units[0].clone(),
            units[1].clone(),
            units[2].clone(),
            head.clone(),
            [tail.clone(), units[4].clone()].concat(),
        ];
        let mut parse = Av1Parse::reframing();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();

        push_each(&mut parse, &buffers, &mut sink).await;
        parse.process(PipelinePacket::Eos, &mut sink).await.unwrap();
        let expected: Vec<Vec<u8>> = units[..3]
            .iter()
            .cloned()
            .chain([head, tail, units[4].clone()])
            .collect();
        assert_eq!(data_payloads(&sink), expected);
    }

    #[tokio::test]
    async fn reframing_passes_undelimited_units_straight_through() {
        // the container mappings strip the delimiters
        let units: Vec<Vec<u8>> = (0..3).map(|tag| obu(OBU_FRAME, &[tag; 7])).collect();
        let mut parse = Av1Parse::reframing();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();

        push_each(&mut parse, &units, &mut sink).await;
        assert_eq!(data_payloads(&sink), units);
    }

    #[tokio::test]
    async fn bytes_that_are_no_obu_do_not_lose_the_units_before_them() {
        let units = delimited_units(4);
        let zeros = [0u8; 2];
        let stream = [units.concat(), zeros.to_vec()].concat();
        // the zeros behind the units, and in a buffer of their own
        for buffers in [vec![stream], vec![units.concat(), zeros.to_vec()]] {
            let mut parse = Av1Parse::reframing();
            parse.configure_pipeline(&av1_caps()).unwrap();
            let mut sink = CollectSink::default();
            for buffer in buffers {
                let packet = PipelinePacket::DataFrame(frame_with_bytes(0, buffer));
                parse.process(packet, &mut sink).await.unwrap();
            }
            parse.process(PipelinePacket::Eos, &mut sink).await.unwrap();
            assert_eq!(data_payloads(&sink), units);
        }
    }

    #[tokio::test]
    async fn a_broken_annexb_unit_does_not_lose_the_units_before_it() {
        // a temporal unit of 3 bytes holding a frame unit of 2 whose one OBU claims 2
        let overrun = [3, 2, 2, OBU_TEMPORAL_DELIMITER << 3];
        let stream = [ANNEXB_FIXTURE, &overrun].concat();
        let mut parse = Av1Parse::reframing();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();
        let packet = PipelinePacket::DataFrame(frame_with_bytes(0, stream));
        parse.process(packet, &mut sink).await.unwrap();
        assert_eq!(data_payloads(&sink).concat(), OBU_FIXTURE);
        let end = parse.process(PipelinePacket::Eos, &mut sink).await;
        assert_eq!(end, Err(G2gError::CapsMismatch));
    }

    #[tokio::test]
    async fn reframing_refuses_an_obu_size_past_the_cap() {
        let mut stream = obu(OBU_TEMPORAL_DELIMITER, &[]);
        stream.push((OBU_FRAME << 3) | 0x02);
        stream.extend(leb128(MAX_TEMPORAL_UNIT_BYTES as u64 + 1));
        let mut parse = Av1Parse::reframing();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();

        let result = parse
            .process(
                PipelinePacket::DataFrame(frame_with_bytes(0, stream)),
                &mut sink,
            )
            .await;
        assert_eq!(result, Err(G2gError::CapsMismatch));
    }

    #[tokio::test]
    async fn rejects_non_av1_caps_in_intercept() {
        let parse = Av1Parse::new();
        let vp9 = Caps::CompressedVideo {
            codec: VideoCodec::Vp9,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        assert_eq!(parse.intercept_caps(&vp9), Err(G2gError::CapsMismatch));
    }

    #[test]
    fn caps_constraint_is_identity_av1_any() {
        let parse = Av1Parse::new();
        let c = parse.caps_constraint_as_transform();
        match c {
            CapsConstraint::Identity(set) => {
                assert_eq!(
                    set.alternatives(),
                    &[Caps::CompressedVideo {
                        codec: VideoCodec::Av1,
                        width: Dim::Any,
                        height: Dim::Any,
                        framerate: Rate::Any,
                        colorimetry: g2g_core::Colorimetry::UNKNOWN,
                        pixel_aspect: g2g_core::PixelAspect::Any,
                        alignment: g2g_core::BitstreamAlignment::Unspecified,
                    }]
                );
            }
            _ => panic!("expected Identity"),
        }
    }

    const GEOMETRY: (u32, u32) = (1280, 720);

    fn write_tools(w: &mut BitWriter, tools: &Av1SequenceTools) {
        w.write_bit(u32::from(tools.frame_id_numbers_present_flag));
        if tools.frame_id_numbers_present_flag {
            w.write_bits(u32::from(tools.delta_frame_id_length_minus_2), 4);
            w.write_bits(u32::from(tools.additional_frame_id_length_minus_1), 3);
        }
        w.write_bit(u32::from(tools.use_128x128_superblock));
        w.write_bit(u32::from(tools.enable_filter_intra));
        w.write_bit(u32::from(tools.enable_intra_edge_filter));
        w.write_bit(u32::from(tools.enable_interintra_compound));
        w.write_bit(u32::from(tools.enable_masked_compound));
        w.write_bit(u32::from(tools.enable_warped_motion));
        w.write_bit(u32::from(tools.enable_dual_filter));
        w.write_bit(u32::from(tools.enable_order_hint));
        if tools.enable_order_hint {
            w.write_bit(u32::from(tools.enable_jnt_comp));
            w.write_bit(u32::from(tools.enable_ref_frame_mvs));
        }
        let choose_screen_content_tools =
            tools.seq_force_screen_content_tools == SELECT_SCREEN_CONTENT_TOOLS;
        w.write_bit(u32::from(choose_screen_content_tools));
        if !choose_screen_content_tools {
            w.write_bit(u32::from(tools.seq_force_screen_content_tools));
        }
        if tools.seq_force_screen_content_tools > 0 {
            let choose_integer_mv = tools.seq_force_integer_mv == SELECT_INTEGER_MV;
            w.write_bit(u32::from(choose_integer_mv));
            if !choose_integer_mv {
                w.write_bit(u32::from(tools.seq_force_integer_mv));
            }
        }
        if tools.enable_order_hint {
            w.write_bits(u32::from(tools.order_hint_bits) - 1, 3); // order_hint_bits_minus_1
        }
        w.write_bit(u32::from(tools.enable_superres));
        w.write_bit(u32::from(tools.enable_cdef));
        w.write_bit(u32::from(tools.enable_restoration));
    }

    fn select_tools() -> Av1SequenceTools {
        Av1SequenceTools {
            seq_force_screen_content_tools: SELECT_SCREEN_CONTENT_TOOLS,
            seq_force_integer_mv: SELECT_INTEGER_MV,
            ..Av1SequenceTools::default()
        }
    }

    fn header_through_tools(profile: u8, tools: &Av1SequenceTools) -> BitWriter {
        let mut w = BitWriter::default();
        write_header_through_geometry(&mut w, profile, GEOMETRY);
        write_tools(&mut w, tools);
        w
    }

    fn parse_written(mut w: BitWriter) -> Av1SeqHeader {
        w.align_to_byte();
        parse_complete_sequence_header(&w.into_bytes()).expect("the whole header parses")
    }

    // 8-bit 4:2:0 at limited range with no colour description
    fn expected_header(profile: u8, tools: Av1SequenceTools) -> Av1SeqHeader {
        Av1SeqHeader {
            width: GEOMETRY.0,
            height: GEOMETRY.1,
            profile,
            level: 0,
            tier: 0,
            high_bitdepth: false,
            twelve_bit: false,
            monochrome: false,
            subsampling_x: true,
            subsampling_y: true,
            chroma_sample_position: 0,
            colorimetry: g2g_core::Colorimetry::from_cicp(
                CICP_UNSPECIFIED as u8,
                CICP_UNSPECIFIED as u8,
                CICP_UNSPECIFIED as u8,
                false,
            ),
            framerate_q16: None,
            detail: Some(Av1SeqHeaderDetail {
                still_picture: false,
                reduced_still_picture_header: false,
                timing_info_present_flag: false,
                decoder_model_info_present_flag: false,
                decoder_model: None,
                initial_display_delay_present_flag: false,
                operating_points_cnt_minus_1: 0,
                operating_point_idc0: 0,
                frame_width_bits_minus_1: (bits_for(GEOMETRY.0 - 1) - 1) as u8,
                frame_height_bits_minus_1: (bits_for(GEOMETRY.1 - 1) - 1) as u8,
                tools,
                color_description_present_flag: false,
                color_primaries: CICP_UNSPECIFIED as u8,
                transfer_characteristics: CICP_UNSPECIFIED as u8,
                matrix_coefficients: CICP_UNSPECIFIED as u8,
                color_range: false,
                separate_uv_delta_q: false,
                film_grain_params_present: false,
            }),
        }
    }

    fn detail(header: &mut Av1SeqHeader) -> &mut Av1SeqHeaderDetail {
        header
            .detail
            .as_mut()
            .expect("expected headers carry the detail")
    }

    // the color_config and trailer flags of expected_header
    fn write_plain_color_config(w: &mut BitWriter) {
        w.write_bit(0); // high_bitdepth
        w.write_bit(0); // mono_chrome
        w.write_bit(0); // color_description_present_flag
        w.write_bit(0); // color_range
        w.write_bits(0, 2); // chroma_sample_position
        w.write_bit(0); // separate_uv_delta_q
        w.write_bit(0); // film_grain_params_present
    }

    #[test]
    fn sequence_header_reads_every_coded_tool_flag() {
        let tools = Av1SequenceTools {
            frame_id_numbers_present_flag: true,
            delta_frame_id_length_minus_2: 5,
            additional_frame_id_length_minus_1: 3,
            use_128x128_superblock: true,
            enable_filter_intra: true,
            enable_intra_edge_filter: true,
            enable_interintra_compound: true,
            enable_masked_compound: true,
            enable_warped_motion: true,
            enable_dual_filter: true,
            enable_order_hint: true,
            enable_jnt_comp: true,
            enable_ref_frame_mvs: true,
            seq_force_screen_content_tools: 1,
            seq_force_integer_mv: 0,
            order_hint_bits: 7,
            enable_superres: true,
            enable_cdef: true,
            enable_restoration: true,
        };
        let mut w = header_through_tools(0, &tools);
        w.write_bit(0); // high_bitdepth
        w.write_bit(0); // mono_chrome
        w.write_bit(1); // color_description_present_flag
        w.write_bits(1, 8); // color_primaries BT.709
        w.write_bits(1, 8); // transfer_characteristics BT.709
        w.write_bits(1, 8); // matrix_coefficients BT.709
        w.write_bit(0); // color_range
        w.write_bits(1, 2); // chroma_sample_position vertical
        w.write_bit(1); // separate_uv_delta_q
        w.write_bit(1); // film_grain_params_present
        let mut expected = expected_header(0, tools);
        expected.chroma_sample_position = 1;
        expected.colorimetry = g2g_core::Colorimetry::BT709;
        let expected_detail = detail(&mut expected);
        expected_detail.color_description_present_flag = true;
        expected_detail.color_primaries = 1;
        expected_detail.transfer_characteristics = 1;
        expected_detail.matrix_coefficients = 1;
        expected_detail.separate_uv_delta_q = true;
        expected_detail.film_grain_params_present = true;
        assert_eq!(parse_written(w), expected);
    }

    #[test]
    fn sequence_header_keeps_per_frame_tool_choices() {
        for tools in [
            select_tools(),
            // no screen content tools, so integer motion vectors are not coded
            Av1SequenceTools {
                seq_force_screen_content_tools: 0,
                ..select_tools()
            },
        ] {
            let mut w = header_through_tools(0, &tools);
            write_plain_color_config(&mut w);
            assert_eq!(parse_written(w), expected_header(0, tools));
        }
    }

    #[test]
    fn reduced_still_picture_header_codes_only_the_still_tools() {
        let mut w = BitWriter::default();
        w.write_bits(0, 3); // seq_profile
        w.write_bit(1); // still_picture
        w.write_bit(1); // reduced_still_picture_header
        w.write_bits(0, 5); // seq_level_idx[0]
        write_geometry(&mut w, GEOMETRY);
        w.write_bit(1); // use_128x128_superblock
        w.write_bit(1); // enable_filter_intra
        w.write_bit(1); // enable_intra_edge_filter
        w.write_bit(1); // enable_superres
        w.write_bit(1); // enable_cdef
        w.write_bit(1); // enable_restoration
        write_plain_color_config(&mut w);
        let tools = Av1SequenceTools {
            use_128x128_superblock: true,
            enable_filter_intra: true,
            enable_intra_edge_filter: true,
            enable_superres: true,
            enable_cdef: true,
            enable_restoration: true,
            ..select_tools()
        };
        let mut expected = expected_header(0, tools);
        let expected_detail = detail(&mut expected);
        expected_detail.still_picture = true;
        expected_detail.reduced_still_picture_header = true;
        assert_eq!(parse_written(w), expected);
    }

    #[test]
    fn twelve_bit_professional_profile_codes_its_subsampling() {
        // 4:4:4 codes subsampling_x clear and no subsampling_y or sample position
        let mut w = header_through_tools(2, &select_tools());
        w.write_bit(1); // high_bitdepth
        w.write_bit(1); // twelve_bit
        w.write_bit(0); // mono_chrome
        w.write_bit(0); // color_description_present_flag
        w.write_bit(1); // color_range
        w.write_bit(0); // subsampling_x
        w.write_bit(1); // separate_uv_delta_q
        w.write_bit(0); // film_grain_params_present
        let mut expected = expected_header(2, select_tools());
        expected.high_bitdepth = true;
        expected.twelve_bit = true;
        expected.subsampling_x = false;
        expected.subsampling_y = false;
        expected.colorimetry.range = g2g_core::ColorRange::Full;
        detail(&mut expected).color_range = true;
        detail(&mut expected).separate_uv_delta_q = true;
        assert_eq!(parse_written(w), expected);

        let mut w = header_through_tools(2, &select_tools());
        w.write_bit(1); // high_bitdepth
        w.write_bit(1); // twelve_bit
        w.write_bit(0); // mono_chrome
        w.write_bit(0); // color_description_present_flag
        w.write_bit(0); // color_range
        w.write_bit(1); // subsampling_x
        w.write_bit(1); // subsampling_y
        w.write_bits(2, 2); // chroma_sample_position colocated
        write_cleared_trailer_flags(&mut w);
        let mut expected = expected_header(2, select_tools());
        expected.high_bitdepth = true;
        expected.twelve_bit = true;
        expected.chroma_sample_position = 2;
        assert_eq!(parse_written(w), expected);
    }

    fn write_cleared_trailer_flags(w: &mut BitWriter) {
        w.write_bit(0);
        w.write_bit(0);
    }

    #[test]
    fn main_profile_ten_bit_codes_no_twelve_bit_flag() {
        let mut w = header_through_tools(0, &select_tools());
        w.write_bit(1); // high_bitdepth
        w.write_bit(0); // mono_chrome
        w.write_bit(0); // color_description_present_flag
        w.write_bit(0); // color_range
        w.write_bits(1, 2); // chroma_sample_position vertical
        write_cleared_trailer_flags(&mut w);
        let mut expected = expected_header(0, select_tools());
        expected.high_bitdepth = true;
        expected.chroma_sample_position = 1;
        assert_eq!(parse_written(w), expected);
    }

    #[test]
    fn ten_bit_professional_profile_is_four_two_two() {
        let mut w = header_through_tools(2, &select_tools());
        w.write_bit(1); // high_bitdepth, no twelve_bit at 10 bits
        w.write_bit(0); // mono_chrome
        w.write_bit(0); // color_description_present_flag
        w.write_bit(0); // color_range
        write_cleared_trailer_flags(&mut w);
        let mut expected = expected_header(2, select_tools());
        expected.high_bitdepth = true;
        expected.subsampling_y = false;
        assert_eq!(parse_written(w), expected);
    }

    #[test]
    fn high_profile_is_four_four_four_and_never_monochrome() {
        let mut w = header_through_tools(1, &select_tools());
        w.write_bit(0); // high_bitdepth, then no mono_chrome bit
        w.write_bit(0); // color_description_present_flag
        w.write_bit(0); // color_range
        write_cleared_trailer_flags(&mut w);
        let mut expected = expected_header(1, select_tools());
        expected.subsampling_x = false;
        expected.subsampling_y = false;
        assert_eq!(parse_written(w), expected);
    }

    #[test]
    fn monochrome_codes_a_range_and_no_chroma_fields() {
        let mut w = header_through_tools(0, &select_tools());
        w.write_bit(0); // high_bitdepth
        w.write_bit(1); // mono_chrome
        w.write_bit(0); // color_description_present_flag
        w.write_bit(1); // color_range
        w.write_bit(1); // film_grain_params_present, no separate_uv_delta_q
        let mut expected = expected_header(0, select_tools());
        expected.monochrome = true;
        expected.colorimetry.range = g2g_core::ColorRange::Full;
        detail(&mut expected).color_range = true;
        detail(&mut expected).film_grain_params_present = true;
        assert_eq!(parse_written(w), expected);
    }

    #[test]
    fn identity_matrix_needs_bt709_primaries_and_srgb_transfer() {
        const BT709: u32 = 1;
        const SRGB: u32 = 13;
        const IDENTITY: u32 = 0;
        // only the sRGB case is full-range RGB with no range bit coded
        for (primaries, transfer, rgb) in [
            (BT709, SRGB, true),
            (BT709, BT709, false),
            (BT709 + 1, SRGB, false),
        ] {
            let mut w = header_through_tools(1, &select_tools());
            w.write_bit(0); // high_bitdepth
            w.write_bit(1); // color_description_present_flag
            w.write_bits(primaries, 8);
            w.write_bits(transfer, 8);
            w.write_bits(IDENTITY, 8);
            if !rgb {
                w.write_bit(0); // color_range
            }
            w.write_bit(1); // separate_uv_delta_q
            w.write_bit(0); // film_grain_params_present
            let header = parse_written(w);
            let header_detail = header.detail.expect("whole header");
            assert_eq!(
                header_detail.color_range, rgb,
                "primaries {primaries} transfer {transfer}"
            );
            assert!(
                header_detail.separate_uv_delta_q,
                "primaries {primaries} transfer {transfer}"
            );
            assert_eq!(
                header.colorimetry,
                g2g_core::Colorimetry::from_cicp(
                    primaries as u8,
                    transfer as u8,
                    IDENTITY as u8,
                    rgb
                )
            );
        }
    }

    #[test]
    fn operating_points_take_level_tier_and_layers_from_the_first() {
        let mut w = BitWriter::default();
        w.write_bits(0, 3); // seq_profile
        w.write_bit(0); // still_picture
        w.write_bit(0); // reduced_still_picture_header
        w.write_bit(1); // timing_info_present_flag
        w.write_bits(1001, 32); // num_units_in_display_tick
        w.write_bits(30_000, 32); // time_scale
        w.write_bit(1); // equal_picture_interval
        w.write_bit(1); // num_ticks_per_picture_minus_1 = uvlc 0
        w.write_bit(1); // decoder_model_info_present_flag
        let buffer_delay_length_minus_1 = 9;
        w.write_bits(buffer_delay_length_minus_1, 5);
        w.write_bits(1001, 32); // num_units_in_decoding_tick
        let buffer_removal_time_length_minus_1 = 6;
        w.write_bits(buffer_removal_time_length_minus_1, 5);
        w.write_bits(0, 5); // frame_presentation_time_length_minus_1
        w.write_bit(1); // initial_display_delay_present_flag
        w.write_bits(1, 5); // operating_points_cnt_minus_1
                            // the first point has a level with a tier bit, the second the highest without
        let (first_level, first_tier, second_level) = (9, 1, 7);
        // temporal layers 0 and 1 of spatial layer 0, then temporal layer 0 alone
        let (first_layers, second_layers) = (0x103, 0x101);
        w.write_bits(first_layers, 12); // operating_point_idc[0]
        w.write_bits(first_level, 5);
        w.write_bit(first_tier);
        w.write_bit(1); // decoder_model_present_for_this_op[0]
        w.write_bits(1000, buffer_delay_length_minus_1 + 1); // decoder_buffer_delay
        w.write_bits(600, buffer_delay_length_minus_1 + 1); // encoder_buffer_delay
        w.write_bit(1); // low_delay_mode_flag
        w.write_bit(1); // initial_display_delay_present_for_this_op[0]
        w.write_bits(3, 4); // initial_display_delay_minus_1[0]
        w.write_bits(second_layers, 12); // operating_point_idc[1]
        w.write_bits(second_level, 5);
        w.write_bit(1); // decoder_model_present_for_this_op[1]
        w.write_bits(500, buffer_delay_length_minus_1 + 1); // decoder_buffer_delay
        w.write_bits(300, buffer_delay_length_minus_1 + 1); // encoder_buffer_delay
        w.write_bit(0); // low_delay_mode_flag
        w.write_bit(0); // initial_display_delay_present_for_this_op[1]
        write_geometry(&mut w, GEOMETRY);
        write_tools(&mut w, &select_tools());
        write_plain_color_config(&mut w);
        let mut expected = expected_header(0, select_tools());
        expected.level = first_level as u8;
        expected.tier = first_tier as u8;
        expected.framerate_q16 = framerate_q16_from_fraction(30_000, 1001);
        let expected_detail = detail(&mut expected);
        expected_detail.operating_point_idc0 = first_layers as u16;
        expected_detail.timing_info_present_flag = true;
        expected_detail.decoder_model_info_present_flag = true;
        let mut modelled_operating_points = [None; AV1_MAX_OPERATING_POINTS];
        modelled_operating_points[..2]
            .copy_from_slice(&[Some(first_layers as u16), Some(second_layers as u16)]);
        expected_detail.decoder_model = Some(Av1DecoderModel {
            frame_presentation_time_length: None,
            buffer_removal_time_length: buffer_removal_time_length_minus_1 as u8 + 1,
            modelled_operating_points,
        });
        expected_detail.initial_display_delay_present_flag = true;
        expected_detail.operating_points_cnt_minus_1 = 1;
        assert_eq!(parse_written(w), expected);
    }

    #[test]
    fn caps_parse_keeps_the_colour_of_a_header_cut_before_its_trailer() {
        // 31 geometry bits end color_config on a byte boundary
        let geometry = (4096, 2048);
        let mut w = BitWriter::default();
        write_header_through_geometry(&mut w, 0, geometry);
        write_tools(&mut w, &select_tools());
        w.write_bit(1); // high_bitdepth
        w.write_bit(0); // mono_chrome
        w.write_bit(0); // color_description_present_flag
        w.write_bit(1); // color_range
        w.write_bits(0, 2); // chroma_sample_position
        let payload = w.into_bytes();
        assert_eq!(parse_complete_sequence_header(&payload), None);
        let header = parse_sequence_header(&payload).expect("the caps parse is best effort");
        assert_eq!((header.width, header.height), geometry);
        assert!(header.high_bitdepth);
        assert_eq!(header.colorimetry.range, g2g_core::ColorRange::Full);
        assert_eq!(header.detail, None);
    }

    #[test]
    fn timing_info_crosses_the_largest_ticks_per_picture() {
        let mut w = BitWriter::default();
        w.write_bits(0, 3); // seq_profile
        w.write_bit(0); // still_picture
        w.write_bit(0); // reduced_still_picture_header
        w.write_bit(1); // timing_info_present_flag
        w.write_bits(1, 32); // num_units_in_display_tick
        w.write_bits(25, 32); // time_scale
        w.write_bit(1); // equal_picture_interval
                        // uvlc for 2^32 - 1: 32 leading zeros, the stop bit and no value bits
        w.write_bits(0, 32);
        w.write_bit(1);
        w.write_bit(0); // decoder_model_info_present_flag
        w.write_bit(0); // initial_display_delay_present_flag
        w.write_bits(0, 5); // operating_points_cnt_minus_1
        w.write_bits(0, 12); // operating_point_idc[0]
        w.write_bits(0, 5); // seq_level_idx[0]
        write_geometry(&mut w, GEOMETRY);
        write_tools(&mut w, &select_tools());
        write_plain_color_config(&mut w);
        let mut expected = expected_header(0, select_tools());
        detail(&mut expected).timing_info_present_flag = true;
        assert_eq!(parse_written(w), expected);
    }

    #[test]
    fn uvlc_reads_leading_zeros_then_that_many_value_bits() {
        // (leading zeros, value bits, value bit count, decoded)
        let codes = [
            (0, 0, 0, 0),
            (1, 0, 1, 1),
            (1, 1, 1, 2),
            (3, 0b101, 3, 12),
            (31, u32::MAX >> 1, 31, u32::MAX - 1),
        ];
        for (leading_zeros, value, value_bits, decoded) in codes {
            let mut w = BitWriter::default();
            w.write_bits(0, leading_zeros);
            w.write_bit(1);
            w.write_bits(value, value_bits);
            w.write_bit(1); // a marker the reader should land on
            w.align_to_byte();
            let bytes = w.into_bytes();
            let mut br = BitReader::new(&bytes);
            assert_eq!(
                read_uvlc(&mut br),
                Some(decoded),
                "{leading_zeros} leading zeros"
            );
            assert_eq!(br.read_bit(), Some(1), "{leading_zeros} leading zeros");
        }
    }

    fn obu_header_with_extension(obu_type: u8, has_size: bool) -> u8 {
        (obu_type << 3) | 0x04 | (u8::from(has_size) << 1)
    }

    // temporal_id 1, spatial_id 0
    const OBU_EXTENSION: u8 = 0x20;

    #[test]
    fn obu_walk_skips_the_extension_header() {
        let payload = seq_header_payload(GEOMETRY.0, GEOMETRY.1, 0);
        let mut unit = vec![
            obu_header_with_extension(OBU_SEQUENCE_HEADER, true),
            OBU_EXTENSION,
        ];
        unit.extend(leb128(payload.len() as u64));
        unit.extend(&payload);
        // a last OBU without a size field runs to the end of the unit
        unit.extend([
            obu_header_with_extension(OBU_FRAME, false),
            OBU_EXTENSION,
            0xAA,
        ]);
        let walked: Vec<(u8, Option<ObuExtension>, &[u8])> = obus(&unit)
            .iter()
            .map(|obu| (obu.obu_type, obu.extension, obu.payload))
            .collect();
        let extension = Some(ObuExtension {
            temporal_id: 1,
            spatial_id: 0,
        });
        assert_eq!(
            walked,
            vec![
                (OBU_SEQUENCE_HEADER, extension, &payload[..]),
                (OBU_FRAME, extension, &[0xAA][..])
            ]
        );
        let info = extract_seq_header(&unit).expect("sequence header parses");
        assert_eq!((info.width, info.height), GEOMETRY);
    }

    #[test]
    fn operating_point_keeps_only_its_own_layers() {
        // temporal layers 0 and 1 of spatial layer 0
        const BASE_LAYER_TWO_RATES: u16 = 0x103;
        let obu = |obu_type, temporal_id, spatial_id| Obu {
            obu_type,
            extension: Some(ObuExtension {
                temporal_id,
                spatial_id,
            }),
            payload: &[],
        };
        let kept = |obu: Obu<'_>| obu.in_operating_point(BASE_LAYER_TWO_RATES);
        assert!(kept(obu(OBU_FRAME, 0, 0)));
        assert!(kept(obu(OBU_FRAME, 1, 0)));
        assert!(!kept(obu(OBU_FRAME, 2, 0)), "temporal layer 2 is outside");
        assert!(!kept(obu(OBU_FRAME, 0, 1)), "spatial layer 1 is outside");
        assert!(kept(obu(OBU_SEQUENCE_HEADER, 2, 1)));
        assert!(kept(obu(OBU_TEMPORAL_DELIMITER, 2, 1)));
        assert!(
            obu(OBU_FRAME, 2, 1).in_operating_point(0),
            "a stream without layers keeps every OBU"
        );
        let without_extension = Obu {
            obu_type: OBU_FRAME,
            extension: None,
            payload: &[],
        };
        assert!(kept(without_extension));
    }

    #[test]
    fn obu_walk_rejects_a_unit_cut_inside_the_extension_header() {
        assert!(obus(&[obu_header_with_extension(OBU_FRAME, true)]).is_empty());
        let empty_delimiter = [
            obu_header_with_extension(OBU_TEMPORAL_DELIMITER, false),
            OBU_EXTENSION,
        ];
        assert_eq!(
            obus(&empty_delimiter).len(),
            1,
            "an empty OBU may end the unit"
        );
    }

    #[tokio::test]
    async fn reframing_walks_obus_with_extension_headers() {
        let mut first = vec![
            obu_header_with_extension(OBU_TEMPORAL_DELIMITER, true),
            OBU_EXTENSION,
            0,
        ];
        first.extend(obu(OBU_FRAME, &[1; 7]));
        let second = delimited_unit(2, false);
        let stream = [first.clone(), second.clone()].concat();
        let mut parse = Av1Parse::reframing();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();
        push_each(&mut parse, &[stream], &mut sink).await;
        parse.process(PipelinePacket::Eos, &mut sink).await.unwrap();
        assert_eq!(data_payloads(&sink), vec![first, second]);
    }

    async fn reframe_result(stream: Vec<u8>) -> Result<(), G2gError> {
        let mut parse = Av1Parse::reframing();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();
        parse
            .process(
                PipelinePacket::DataFrame(frame_with_bytes(0, stream)),
                &mut sink,
            )
            .await
    }

    #[tokio::test]
    async fn reframing_refuses_an_obu_without_a_size_field() {
        let mut stream = obu(OBU_TEMPORAL_DELIMITER, &[]);
        stream.extend([OBU_FRAME << 3, 0xAA]);
        assert_eq!(reframe_result(stream).await, Err(G2gError::CapsMismatch));
    }

    #[tokio::test]
    async fn reframing_refuses_a_size_longer_than_leb128_allows() {
        let mut stream = obu(OBU_TEMPORAL_DELIMITER, &[]);
        stream.push((OBU_FRAME << 3) | 0x02);
        // every byte says another follows
        stream.extend([0x80; LEB128_MAX_BYTES]);
        assert_eq!(reframe_result(stream).await, Err(G2gError::CapsMismatch));
    }

    #[tokio::test]
    async fn reframing_holds_a_unit_up_to_the_cap_and_refuses_one_past_it() {
        for (held_bytes, expected) in [
            (MAX_TEMPORAL_UNIT_BYTES, Ok(())),
            (MAX_TEMPORAL_UNIT_BYTES + 1, Err(G2gError::CapsMismatch)),
        ] {
            let mut stream = obu(OBU_TEMPORAL_DELIMITER, &[]);
            stream.push((OBU_FRAME << 3) | 0x02);
            stream.extend(leb128(MAX_TEMPORAL_UNIT_BYTES as u64));
            // the frame OBU is still arriving
            stream.resize(held_bytes, 0);
            assert_eq!(
                reframe_result(stream).await,
                expected,
                "{held_bytes} bytes held"
            );
        }
    }

    #[tokio::test]
    async fn reframing_waits_for_two_more_delimited_buffers_before_trusting_alignment() {
        let units = delimited_units(3);
        let mut parse = Av1Parse::reframing();
        parse.configure_pipeline(&av1_caps()).unwrap();
        let mut sink = CollectSink::default();
        push_each(&mut parse, &units[..2], &mut sink).await;
        assert_eq!(
            data_payloads(&sink),
            units[..1],
            "the second unit may still grow"
        );
        push_each(&mut parse, &units[2..], &mut sink).await;
        assert_eq!(data_payloads(&sink), units);
    }

    fn complete_sequence_header_payload(profile: u8) -> Vec<u8> {
        let mut w = header_through_tools(profile, &select_tools());
        write_plain_color_config(&mut w);
        w.align_to_byte();
        w.into_bytes()
    }

    fn raw_obu_file_start() -> Vec<u8> {
        let mut start = obu(OBU_TEMPORAL_DELIMITER, &[]);
        start.extend(obu(
            OBU_SEQUENCE_HEADER,
            &complete_sequence_header_payload(0),
        ));
        start
    }

    #[test]
    fn a_raw_obu_file_opens_on_an_empty_delimiter_then_a_sequence_header() {
        assert!(opens_obu_stream(&raw_obu_file_start()));

        let mut delimiter_reserved_bit = raw_obu_file_start();
        delimiter_reserved_bit[0] |= 1;
        assert!(!opens_obu_stream(&delimiter_reserved_bit));

        let mut header_reserved_bit = raw_obu_file_start();
        let header_start = obu(OBU_TEMPORAL_DELIMITER, &[]).len();
        header_reserved_bit[header_start] |= 1;
        assert!(!opens_obu_stream(&header_reserved_bit));

        let mut delimiter_with_payload = obu(OBU_TEMPORAL_DELIMITER, &[0]);
        delimiter_with_payload.extend(obu(
            OBU_SEQUENCE_HEADER,
            &complete_sequence_header_payload(0),
        ));
        assert!(!opens_obu_stream(&delimiter_with_payload));

        let mut frame_first = obu(OBU_TEMPORAL_DELIMITER, &[]);
        frame_first.extend(obu(OBU_FRAME, &[0; 7]));
        assert!(!opens_obu_stream(&frame_first));

        let mut reserved_profile = obu(OBU_TEMPORAL_DELIMITER, &[]);
        reserved_profile.extend(obu(
            OBU_SEQUENCE_HEADER,
            &complete_sequence_header_payload(MAX_SEQ_PROFILE + 1),
        ));
        assert!(!opens_obu_stream(&reserved_profile));
    }

    #[cfg(feature = "std")]
    #[test]
    fn sequence_header_obu_is_returned_whole_with_its_parse() {
        let mut unit = obu(OBU_TEMPORAL_DELIMITER, &[]);
        let sequence_header = obu(OBU_SEQUENCE_HEADER, &complete_sequence_header_payload(0));
        unit.extend(&sequence_header);
        unit.extend(obu(OBU_FRAME, &[0; 7]));
        let (header, bytes) = seq_header_obu(&unit).expect("unit carries a sequence header");
        assert_eq!(header, expected_header(0, select_tools()));
        assert_eq!(bytes, &sequence_header[..]);
    }

    // show_existing_frame then the two frame_type bits open a frame header
    fn frame_header_byte(show_existing_frame: bool, frame_type: u8) -> u8 {
        (u8::from(show_existing_frame) << 7) | (frame_type << 5)
    }

    const KEY_FRAME: u8 = 0;
    const INTER_FRAME: u8 = 1;
    const INTRA_ONLY_FRAME: u8 = 2;

    #[test]
    fn keyframe_is_a_shown_key_frame_or_a_unit_with_a_sequence_header() {
        let unit_with = |obu_type: u8, first_byte: u8| {
            let mut unit = obu(OBU_TEMPORAL_DELIMITER, &[]);
            unit.extend(obu(obu_type, &[first_byte, 0, 0]));
            unit
        };
        assert!(av1_keyframe(&temporal_unit(GEOMETRY.0, GEOMETRY.1, 0)));
        assert!(av1_keyframe(&unit_with(
            OBU_FRAME,
            frame_header_byte(false, KEY_FRAME)
        )));
        assert!(av1_keyframe(&unit_with(
            OBU_FRAME_HEADER,
            frame_header_byte(false, KEY_FRAME)
        )));
        assert!(!av1_keyframe(&unit_with(
            OBU_FRAME,
            frame_header_byte(true, KEY_FRAME)
        )));
        assert!(!av1_keyframe(&unit_with(
            OBU_FRAME,
            frame_header_byte(false, INTER_FRAME)
        )));
        assert!(!av1_keyframe(&unit_with(
            OBU_FRAME,
            frame_header_byte(false, INTRA_ONLY_FRAME)
        )));
        // padding (15) carries no frame
        assert!(!av1_keyframe(&unit_with(
            15,
            frame_header_byte(false, KEY_FRAME)
        )));
        assert!(!av1_keyframe(&[0x80]), "malformed framing");
        let mut empty_frame = obu(OBU_TEMPORAL_DELIMITER, &[]);
        empty_frame.extend(obu(OBU_FRAME, &[]));
        assert!(!av1_keyframe(&empty_frame));
    }

    #[test]
    fn parse_av1c_extracts_config_obus() {
        let obus: &[u8] = &[0x0a, 0x0b, 0x0c];
        let mut av1c = vec![0x81u8, 0x00, 0x00, 0x00]; // marker=1, version=1, 3 bytes
        av1c.extend_from_slice(obus);
        assert_eq!(parse_av1c_config(&av1c).as_deref(), Some(obus));

        // Bad marker or version -> None.
        let mut bad = av1c.clone();
        bad[0] = 0x01; // marker = 0
        assert!(parse_av1c_config(&bad).is_none());
        bad[0] = 0x82; // version = 2
        assert!(parse_av1c_config(&bad).is_none());
    }
}
