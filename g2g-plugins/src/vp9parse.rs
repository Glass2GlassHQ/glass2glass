// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! VP9 frame parser that refines source-side `Caps` from the uncompressed header.
//!
//! The VP9 sibling of `vp8parse`: it reads each frame's uncompressed header (the
//! VP9 bitstream `uncompressed_header()`) and, on a key frame, the coded
//! dimensions, emitting a `CapsChanged` with `Dim::Fixed` width/height before
//! forwarding. A demuxer (mkvdemux) can take geometry from the container Tracks;
//! this recovers it from the bitstream when that is absent.
//!
//! Unlike VP8 the VP9 header is bit-packed (not byte fields): `frame_marker`,
//! profile, the `49 83 42` sync code, a variable-length `color_config`, then the
//! 16-bit `frame_width_minus_1` / `frame_height_minus_1`, all MSB-first, so it
//! uses the shared `annexb::BitReader`. Dimensions are read only from key frames
//! (`frame_type == 0`); inter and `show_existing_frame` frames carry none and
//! forward without a caps change. VP9 has no framerate or pixel aspect in
//! the bitstream, so refined caps carry what an upstream `CapsChanged` declared.
//! Intra-only inter frames (which can also resize) are a follow-up.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, Rate, VideoCodec,
};

use crate::access_unit::CapsRefinement;
use crate::annexb::BitReader;

/// VP9 colour space signalling RGB (`CS_RGB`); its `color_config` branch omits
/// the `color_range` bit the YUV spaces carry.
const CS_RGB: u32 = 7;

/// # Example
///
/// ```no_run
/// use g2g_plugins::vp9parse::Vp9Parse;
///
/// let parse = Vp9Parse::new();
/// ```
#[derive(Debug, Default)]
pub struct Vp9Parse {
    configured: bool,
    caps: CapsRefinement,
}

impl Vp9Parse {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count of `CapsChanged` packets pushed downstream, for tests asserting
    /// re-emission is suppressed when the dimensions are unchanged.
    pub fn caps_changes_emitted(&self) -> u64 {
        self.caps.changes_emitted
    }
}

impl AsyncElement for Vp9Parse {
    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "VP9 parser",
            "Codec/Parser/Video",
            "Frames a VP9 stream and reads its keyframe geometry",
            crate::AARON_BOXER,
        )
    }
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        let supported = Caps::CompressedVideo {
            codec: VideoCodec::Vp9,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        upstream_caps.intersect(&supported)
    }

    /// Pass-through identity over VP9 of any geometry (the parser refines
    /// geometry mid-stream from the keyframe but never changes media type).
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(CapsSet::one(Caps::CompressedVideo {
            codec: VideoCodec::Vp9,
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
                codec: VideoCodec::Vp9,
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
                    if let g2g_core::MemoryDomain::System(slice) = &frame.domain {
                        if let Some(info) = parse_key_picture(slice.as_slice()) {
                            let new_caps = Caps::CompressedVideo {
                                codec: VideoCodec::Vp9,
                                width: Dim::Fixed(info.width),
                                height: Dim::Fixed(info.height),
                                framerate: self.caps.framerate(None),
                                colorimetry: self.caps.colorimetry(info.colorimetry),
                                pixel_aspect: self.caps.pixel_aspect(g2g_core::PixelAspect::Any),
                                alignment: g2g_core::BitstreamAlignment::Unspecified,
                            };
                            self.caps.refine(new_caps, out).await?;
                        }
                    }
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                PipelinePacket::CapsChanged(c) => {
                    self.caps.observe_upstream(&c);
                    out.push(PipelinePacket::CapsChanged(c)).await?;
                }
                PipelinePacket::Flush => {
                    self.caps.forget();
                    out.push(PipelinePacket::Flush).await?;
                }
                // Segment is control: forward unchanged.
                PipelinePacket::Segment(seg) => {
                    out.push(PipelinePacket::Segment(seg)).await?;
                }
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for Vp9Parse {
    fn pad_templates() -> Vec<PadTemplate> {
        let vp9 = Caps::CompressedVideo {
            codec: VideoCodec::Vp9,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        Vec::from([
            PadTemplate::sink(CapsSet::one(vp9.clone())),
            PadTemplate::source(CapsSet::one(vp9)),
        ])
    }
}

/// The dimensions (and profile) decoded from a VP9 key frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vp9KeyFrame {
    pub width: u32,
    pub height: u32,
    /// Bitstream profile (0..=3): bit depth + chroma subsampling support. Not
    /// carried in `Caps`, surfaced for completeness.
    pub profile: u8,
    pub colorimetry: g2g_core::Colorimetry,
}

/// Whether `packet` is a shown VP9 key frame with a readable header.
pub(crate) fn is_keyframe(packet: &[u8]) -> bool {
    parse_keyframe(packet).is_some()
}

/// A key picture opens with a keyframe and can include higher spatial layers.
pub(crate) fn parse_key_picture(packet: &[u8]) -> Option<Vp9KeyFrame> {
    let mut info = parse_keyframe(packet)?;
    for frame in superframe_frames(packet).into_iter().skip(1) {
        if let Some(Vp9FrameHeader {
            kind:
                Vp9FrameKind::Decoded {
                    coded_size: Some((width, height)),
                    ..
                },
            ..
        }) = frame_header(frame)
        {
            info.width = width;
            info.height = height;
        }
    }
    Some(info)
}

/// Decode a VP9 key-frame uncompressed header. `None` when the marker / sync
/// code don't match, the frame is not a (shown) key frame, or the header is
/// truncated before the size fields.
pub(crate) fn parse_keyframe(packet: &[u8]) -> Option<Vp9KeyFrame> {
    let mut br = BitReader::new(packet);
    let color = read_keyframe_head(&mut br)?;
    let (width, height) = read_frame_size(&mut br)?;
    Some(Vp9KeyFrame {
        width,
        height,
        profile: color.profile,
        colorimetry: color_space_cicp(color.color_space).map_or(
            g2g_core::Colorimetry::UNKNOWN,
            |[primaries, transfer, matrix]| {
                g2g_core::Colorimetry::from_cicp(primaries, transfer, matrix, color.full_range)
            },
        ),
    })
}

pub(crate) fn vpcc_colorimetry(vpcc: &[u8]) -> Option<g2g_core::Colorimetry> {
    const FULL_RANGE_FLAG: u8 = 1;
    // version 0 has other fields at these places
    let [1, _, _, _, _profile, _level, depth_chroma_range, primaries, transfer, matrix, ..] = vpcc
    else {
        return None;
    };
    Some(g2g_core::Colorimetry::from_cicp(
        *primaries,
        *transfer,
        *matrix,
        depth_chroma_range & FULL_RANGE_FLAG != 0,
    ))
}

pub(crate) fn color_space_cicp(color_space: u32) -> Option<[u8; 3]> {
    // CICP primaries, transfer and matrix of the presets gst's vp9parse picks
    match color_space {
        1 | 3 => Some([6, 6, 6]),
        2 => Some([1, 1, 1]),
        4 => Some([7, 7, 7]),
        5 => Some([9, 14, 9]),
        7 => Some([1, 13, 0]),
        _ => None,
    }
}

// a keyframe's uncompressed header up to and including its color_config
fn read_keyframe_head(br: &mut BitReader) -> Option<Vp9ColorConfig> {
    if br.read_bits(2)? != 2 {
        return None; // frame_marker is always 0b10
    }
    let profile_low = br.read_bit()?;
    let profile_high = br.read_bit()?;
    let profile = ((profile_high << 1) | profile_low) as u8;
    if profile == 3 {
        br.read_bit()?; // reserved_zero
    }
    if br.read_bit()? == 1 {
        return None; // show_existing_frame references a stored frame, no new dims
    }
    if br.read_bit()? != 0 {
        return None; // frame_type: only KEY_FRAME (0) carries the size here
    }
    br.read_bit()?; // show_frame
    br.read_bit()?; // error_resilient_mode
    read_sync_code(br)?;
    read_color_config(br, profile)
}

// frame_sync_code: 0x49 0x83 0x42, bit-aligned to the current position
fn read_sync_code(br: &mut BitReader) -> Option<()> {
    (br.read_bits(8)? == 0x49 && br.read_bits(8)? == 0x83 && br.read_bits(8)? == 0x42).then_some(())
}

// a keyframe's color_config, the fields an MP4 `vpcC` record describes
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Vp9ColorConfig {
    pub(crate) profile: u8,
    pub(crate) bit_depth: u8,
    pub(crate) color_space: u32,
    pub(crate) full_range: bool,
    pub(crate) subsampling_x: bool,
    pub(crate) subsampling_y: bool,
}

// color_config: its length depends on profile and colour space
fn read_color_config(br: &mut BitReader, profile: u8) -> Option<Vp9ColorConfig> {
    let bit_depth = match profile {
        0 | 1 => 8,
        _ if br.read_bit()? == 0 => 10,
        _ => 12,
    };
    let color_space = br.read_bits(3)?;
    let four_two_zero_only = profile == 0 || profile == 2;
    let (full_range, subsampling_x, subsampling_y) = if color_space != CS_RGB {
        let full_range = br.read_bit()? == 1;
        if four_two_zero_only {
            (full_range, true, true)
        } else {
            let subsampling = (br.read_bit()? == 1, br.read_bit()? == 1);
            br.read_bit()?; // reserved_zero
            (full_range, subsampling.0, subsampling.1)
        }
    } else {
        if !four_two_zero_only {
            br.read_bit()?; // reserved_zero
        }
        (true, false, false)
    };
    Some(Vp9ColorConfig {
        profile,
        bit_depth,
        color_space,
        full_range,
        subsampling_x,
        subsampling_y,
    })
}

// the color_config of a packet that opens on a keyframe
#[cfg(feature = "std")]
pub(crate) fn keyframe_color_config(packet: &[u8]) -> Option<Vp9ColorConfig> {
    read_keyframe_head(&mut BitReader::new(packet))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Vp9FrameKind {
    // repeats the frame held in reference slot `slot`
    ShowExisting {
        slot: u8,
    },
    Decoded {
        key_frame: bool,
        shown: bool,
        intra: bool,
        refresh_slots: u8,
        // `None` when an inter frame takes the size of a reference
        coded_size: Option<(u32, u32)>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Vp9FrameHeader {
    pub(crate) profile: u8,
    pub(crate) kind: Vp9FrameKind,
}

// frame_size: 16-bit minus-1 fields
fn read_frame_size(br: &mut BitReader) -> Option<(u32, u32)> {
    Some((br.read_bits(16)? + 1, br.read_bits(16)? + 1))
}

// frame_size_with_refs, after the reference indices and sign biases
fn inter_frame_size(br: &mut BitReader) -> Option<(u32, u32)> {
    const REFS_PER_FRAME: u32 = 3;
    br.read_bits(REFS_PER_FRAME * 4)?; // ref_frame_idx and ref_frame_sign_bias
    for _ in 0..REFS_PER_FRAME {
        if br.read_bit()? == 1 {
            return None; // found_ref
        }
    }
    read_frame_size(br)
}

// the uncompressed header up to the frame size
pub(crate) fn frame_header(frame: &[u8]) -> Option<Vp9FrameHeader> {
    const KEY_FRAME_REFRESHES_EVERY_SLOT: u8 = 0xFF;
    let mut br = BitReader::new(frame);
    if br.read_bits(2)? != 2 {
        return None;
    }
    let profile_low = br.read_bit()?;
    let profile_high = br.read_bit()?;
    let profile = ((profile_high << 1) | profile_low) as u8;
    if profile == 3 {
        br.read_bit()?; // reserved_zero
    }
    if br.read_bit()? == 1 {
        let slot = br.read_bits(3)? as u8;
        return Some(Vp9FrameHeader {
            profile,
            kind: Vp9FrameKind::ShowExisting { slot },
        });
    }
    let key_frame = br.read_bit()? == 0;
    let shown = br.read_bit()? == 1;
    let error_resilient = br.read_bit()? == 1;
    let intra_only = !key_frame && !shown && br.read_bit()? == 1;
    let (refresh_slots, coded_size) = if key_frame {
        let coded_size = read_sync_code(&mut br)
            .and_then(|()| read_color_config(&mut br, profile))
            .and_then(|_| read_frame_size(&mut br));
        (KEY_FRAME_REFRESHES_EVERY_SLOT, coded_size)
    } else {
        if !error_resilient {
            br.read_bits(2)?; // reset_frame_context
        }
        if intra_only {
            read_sync_code(&mut br)?;
            if profile > 0 {
                read_color_config(&mut br, profile)?;
            }
        }
        let refresh_slots = br.read_bits(8)? as u8;
        let coded_size = if intra_only {
            read_frame_size(&mut br)
        } else {
            inter_frame_size(&mut br)
        };
        (refresh_slots, coded_size)
    };
    Some(Vp9FrameHeader {
        profile,
        kind: Vp9FrameKind::Decoded {
            key_frame,
            shown,
            intra: key_frame || intra_only,
            refresh_slots,
            coded_size,
        },
    })
}

// VP9 spec 3: the decoder keeps eight reference frames
#[cfg(feature = "mp4-cenc")]
const NUM_REF_FRAMES: usize = 8;

// the coded size each reference slot holds, which frame_size_with_refs copies
#[cfg(feature = "mp4-cenc")]
pub(crate) type Vp9ReferenceSizes = [Option<(u32, u32)>; NUM_REF_FRAMES];

// VP9 spec 6.2: the bytes of uncompressed_header() and its trailing_bits(), updating the
// reference sizes the frame refreshes. A show_existing_frame header is the whole frame.
#[cfg(feature = "mp4-cenc")]
pub(crate) fn uncompressed_header_len(
    frame: &[u8],
    reference_sizes: &mut Vp9ReferenceSizes,
) -> Option<usize> {
    const KEY_FRAME_REFRESHES_EVERY_SLOT: u8 = 0xFF;
    let mut br = BitReader::new(frame);
    if br.read_bits(2)? != 2 {
        return None;
    }
    let profile_low = br.read_bit()?;
    let profile_high = br.read_bit()?;
    let profile = ((profile_high << 1) | profile_low) as u8;
    if profile == 3 {
        br.read_bit()?; // reserved_zero
    }
    if br.read_bit()? == 1 {
        return Some(frame.len());
    }
    let key_frame = br.read_bit()? == 0;
    let shown = br.read_bit()? == 1;
    let error_resilient = br.read_bit()? == 1;
    let (refresh_slots, frame_size) = if key_frame {
        read_sync_code(&mut br)?;
        read_color_config(&mut br, profile)?;
        let frame_size = read_frame_size(&mut br)?;
        read_render_size(&mut br)?;
        (KEY_FRAME_REFRESHES_EVERY_SLOT, frame_size)
    } else {
        let intra_only = !shown && br.read_bit()? == 1;
        if !error_resilient {
            br.read_bits(2)?; // reset_frame_context
        }
        if intra_only {
            read_sync_code(&mut br)?;
            if profile > 0 {
                read_color_config(&mut br, profile)?;
            }
            let refresh_slots = br.read_bits(8)? as u8;
            let frame_size = read_frame_size(&mut br)?;
            read_render_size(&mut br)?;
            (refresh_slots, frame_size)
        } else {
            let refresh_slots = br.read_bits(8)? as u8;
            let mut reference_slots = [0usize; 3];
            for slot in &mut reference_slots {
                *slot = br.read_bits(3)? as usize;
                br.read_bit()?; // ref_frame_sign_bias
            }
            let frame_size = frame_size_with_refs(&mut br, &reference_slots, reference_sizes)?;
            br.read_bit()?; // allow_high_precision_mv
            if br.read_bit()? == 0 {
                br.read_bits(2)?; // raw_interpolation_filter
            }
            (refresh_slots, frame_size)
        }
    };
    if !error_resilient {
        br.read_bits(2)?; // refresh_frame_context, frame_parallel_decoding_mode
    }
    br.read_bits(2)?; // frame_context_idx
    skip_loop_filter_params(&mut br)?;
    skip_quantization_params(&mut br)?;
    skip_segmentation_params(&mut br)?;
    skip_tile_info(&mut br, frame_size.0)?;
    br.read_bits(16)?; // header_size_in_bytes
    for (slot, size) in reference_sizes.iter_mut().enumerate() {
        if refresh_slots & (1 << slot) != 0 {
            *size = Some(frame_size);
        }
    }
    Some(br.bit_pos().div_ceil(8))
}

#[cfg(feature = "mp4-cenc")]
fn read_render_size(br: &mut BitReader) -> Option<()> {
    if br.read_bit()? == 1 {
        br.read_bits(32)?; // render_width_minus_1, render_height_minus_1
    }
    Some(())
}

#[cfg(feature = "mp4-cenc")]
fn frame_size_with_refs(
    br: &mut BitReader,
    reference_slots: &[usize; 3],
    reference_sizes: &Vp9ReferenceSizes,
) -> Option<(u32, u32)> {
    let mut found = None;
    for &slot in reference_slots {
        if br.read_bit()? == 1 {
            found = Some(reference_sizes[slot]?);
            break;
        }
    }
    let frame_size = match found {
        Some(size) => size,
        None => read_frame_size(br)?,
    };
    read_render_size(br)?;
    Some(frame_size)
}

#[cfg(feature = "mp4-cenc")]
fn skip_loop_filter_params(br: &mut BitReader) -> Option<()> {
    // VP9 spec 6.2.8: four reference deltas then two mode deltas, each an su(6)
    const LOOP_FILTER_DELTAS: usize = 4 + 2;
    br.read_bits(6 + 3)?; // loop_filter_level, loop_filter_sharpness
    if br.read_bit()? == 1 && br.read_bit()? == 1 {
        for _ in 0..LOOP_FILTER_DELTAS {
            if br.read_bit()? == 1 {
                br.read_bits(6 + 1)?;
            }
        }
    }
    Some(())
}

#[cfg(feature = "mp4-cenc")]
fn skip_quantization_params(br: &mut BitReader) -> Option<()> {
    br.read_bits(8)?; // base_q_idx
                      // delta_q_y_dc, delta_q_uv_dc and delta_q_uv_ac, each an optional su(4)
    for _ in 0..3 {
        if br.read_bit()? == 1 {
            br.read_bits(4 + 1)?;
        }
    }
    Some(())
}

#[cfg(feature = "mp4-cenc")]
fn skip_segmentation_params(br: &mut BitReader) -> Option<()> {
    // VP9 spec 6.2.11 and the segmentation_feature_bits / _signed tables of 10.3
    const TREE_PROBS: usize = 7;
    const PRED_PROBS: usize = 3;
    const MAX_SEGMENTS: usize = 8;
    const FEATURE_BITS: [u32; 4] = [8, 6, 2, 0];
    const FEATURE_SIGNED: [bool; 4] = [true, true, false, false];
    if br.read_bit()? == 0 {
        return Some(());
    }
    let skip_probs = |br: &mut BitReader, count: usize| -> Option<()> {
        for _ in 0..count {
            if br.read_bit()? == 1 {
                br.read_bits(8)?;
            }
        }
        Some(())
    };
    if br.read_bit()? == 1 {
        skip_probs(br, TREE_PROBS)?;
        if br.read_bit()? == 1 {
            skip_probs(br, PRED_PROBS)?;
        }
    }
    if br.read_bit()? == 1 {
        br.read_bit()?; // segmentation_abs_or_delta_update
        for _ in 0..MAX_SEGMENTS {
            for (bits, signed) in FEATURE_BITS.into_iter().zip(FEATURE_SIGNED) {
                if br.read_bit()? == 1 {
                    br.read_bits(bits + u32::from(signed))?;
                }
            }
        }
    }
    Some(())
}

#[cfg(feature = "mp4-cenc")]
fn skip_tile_info(br: &mut BitReader, frame_width: u32) -> Option<()> {
    // VP9 spec 6.2.12: MAX_TILE_WIDTH_B64 and MIN_TILE_WIDTH_B64
    const MAX_TILE_WIDTH_B64: u32 = 64;
    const MIN_TILE_WIDTH_B64: u32 = 4;
    let mi_cols = frame_width.div_ceil(8);
    let sb64_cols = mi_cols.div_ceil(8);
    let mut min_log2 = 0;
    while (MAX_TILE_WIDTH_B64 << min_log2) < sb64_cols {
        min_log2 += 1;
    }
    let mut max_log2 = 1;
    while (sb64_cols >> max_log2) >= MIN_TILE_WIDTH_B64 {
        max_log2 += 1;
    }
    let mut tile_cols_log2 = min_log2;
    while tile_cols_log2 < max_log2 - 1 && br.read_bit()? == 1 {
        tile_cols_log2 += 1;
    }
    if br.read_bit()? == 1 {
        br.read_bit()?; // increment_tile_rows_log2
    }
    Some(())
}

const SUPERFRAME_MARKER: u8 = 0b1100_0000;
const SUPERFRAME_MARKER_BITS: u8 = 0b1110_0000;
const SUPERFRAME_COUNT_BITS: u8 = 0b111;
const SUPERFRAME_SIZE_SHIFT: u8 = 3;
pub(crate) const MAX_SPATIAL_LAYERS: usize = SUPERFRAME_COUNT_BITS as usize + 1;

/// Append the VP9 superframe index for two or more concatenated frames.
pub(crate) fn append_superframe_index(packet: &mut Vec<u8>, sizes: &[u32]) {
    debug_assert!((2..=MAX_SPATIAL_LAYERS).contains(&sizes.len()));
    let largest = sizes.iter().copied().max().unwrap_or(1).max(1);
    let size_bytes = (u32::BITS - largest.leading_zeros()).div_ceil(8) as usize;
    let marker = SUPERFRAME_MARKER
        | ((size_bytes as u8 - 1) << SUPERFRAME_SIZE_SHIFT)
        | (sizes.len() as u8 - 1);
    packet.push(marker);
    for &size in sizes {
        packet.extend_from_slice(&size.to_le_bytes()[..size_bytes]);
    }
    packet.push(marker);
}

// the frames of a superframe, or the whole packet when it carries no valid index
pub(crate) fn superframe_frames(packet: &[u8]) -> Vec<&[u8]> {
    let whole = || Vec::from([packet]);
    let Some(&last) = packet.last() else {
        return whole();
    };
    if last & SUPERFRAME_MARKER_BITS != SUPERFRAME_MARKER {
        return whole();
    }
    let frames = usize::from(last & SUPERFRAME_COUNT_BITS) + 1;
    let size_bytes = usize::from((last >> SUPERFRAME_SIZE_SHIFT) & 0b11) + 1;
    let index_len = 2 + size_bytes * frames;
    let Some(index_start) = packet.len().checked_sub(index_len) else {
        return whole();
    };
    if packet[index_start] != last {
        return whole();
    }
    let mut out = Vec::with_capacity(frames);
    let mut offset = 0usize;
    for sizes in packet[index_start + 1..packet.len() - 1].chunks_exact(size_bytes) {
        let size = sizes
            .iter()
            .rev()
            .fold(0usize, |size, &byte| (size << 8) | usize::from(byte));
        let Some(frame) = offset
            .checked_add(size)
            .and_then(|end| packet[..index_start].get(offset..end))
            .filter(|frame| !frame.is_empty())
        else {
            return whole();
        };
        out.push(frame);
        offset += size;
    }
    if offset == index_start {
        out
    } else {
        whole()
    }
}

/// Fuzzing entry: parse a VP9 keyframe's uncompressed header (frame-marker /
/// profile / sync-code / hand-written dimension bit reads). Exposed only under
/// `--cfg fuzzing` (cargo-fuzz) so the normal public API is unchanged.
#[cfg(fuzzing)]
pub fn fuzz_parse(data: &[u8]) {
    let _ = parse_keyframe(data);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annexb::BitWriter;
    use crate::testutil::{frame_with_bytes, CollectSink};
    use alloc::vec;

    /// Build a VP9 key-frame uncompressed header for `width` x `height` at
    /// `profile` (colour space BT.709, 4:2:0).
    fn keyframe(width: u32, height: u32, profile: u8) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.write_bits(2, 2); // frame_marker
        w.write_bit((profile & 1) as u32); // profile_low_bit
        w.write_bit(((profile >> 1) & 1) as u32); // profile_high_bit
        if profile == 3 {
            w.write_bit(0); // reserved_zero
        }
        w.write_bit(0); // show_existing_frame
        w.write_bit(0); // frame_type = KEY_FRAME
        w.write_bit(1); // show_frame
        w.write_bit(0); // error_resilient_mode
        w.write_bits(0x49, 8); // frame_sync_code
        w.write_bits(0x83, 8);
        w.write_bits(0x42, 8);
        if profile >= 2 {
            w.write_bit(0); // ten_or_twelve_bit
        }
        w.write_bits(2, 3); // color_space = CS_BT_709 (not CS_RGB)
        w.write_bit(0); // color_range
        if profile == 1 || profile == 3 {
            w.write_bit(1); // subsampling_x
            w.write_bit(1); // subsampling_y
            w.write_bit(0); // reserved_zero
        }
        w.write_bits(width - 1, 16); // frame_width_minus_1
        w.write_bits(height - 1, 16); // frame_height_minus_1
        w.align_to_byte();
        w.into_bytes()
    }

    #[test]
    fn recovers_1920x1080_profile0() {
        let info = parse_keyframe(&keyframe(1920, 1080, 0)).expect("keyframe must parse");
        assert_eq!((info.width, info.height), (1920, 1080));
        assert_eq!(info.profile, 0);
        assert_eq!(info.colorimetry, g2g_core::Colorimetry::BT709);
    }

    #[test]
    fn recovers_profile1_with_subsampling_bits() {
        let info = parse_keyframe(&keyframe(640, 360, 1)).expect("profile-1 keyframe must parse");
        assert_eq!((info.width, info.height), (640, 360));
        assert_eq!(info.profile, 1);
    }

    #[test]
    fn recovers_profile2_with_bit_depth_bit() {
        let info = parse_keyframe(&keyframe(1280, 720, 2)).expect("profile-2 keyframe must parse");
        assert_eq!((info.width, info.height), (1280, 720));
        assert_eq!(info.profile, 2);
    }

    #[test]
    fn rejects_inter_frame() {
        // frame_type = 1 (NON_KEY_FRAME): the parser stops before the size.
        let mut w = BitWriter::default();
        w.write_bits(2, 2);
        w.write_bit(0);
        w.write_bit(0); // profile 0
        w.write_bit(0); // show_existing_frame
        w.write_bit(1); // frame_type = NON_KEY_FRAME
        w.write_bit(1); // show_frame
        w.write_bit(0); // error_resilient_mode
        w.align_to_byte();
        assert!(parse_keyframe(&w.into_bytes()).is_none());
    }

    #[test]
    fn rejects_show_existing_frame() {
        let mut w = BitWriter::default();
        w.write_bits(2, 2);
        w.write_bit(0);
        w.write_bit(0); // profile 0
        w.write_bit(1); // show_existing_frame = 1
        w.write_bits(0, 3); // frame_to_show_map_idx
        w.align_to_byte();
        assert!(parse_keyframe(&w.into_bytes()).is_none());
    }

    #[test]
    fn rejects_bad_marker_and_sync_code() {
        // Wrong frame_marker.
        let mut bad_marker = BitWriter::default();
        bad_marker.write_bits(0, 2);
        bad_marker.align_to_byte();
        assert!(parse_keyframe(&bad_marker.into_bytes()).is_none());

        // Valid profile-0 header up to the sync code (byte-aligned at byte 1),
        // then a corrupted sync byte.
        let mut f = keyframe(640, 480, 0);
        f[1] = 0x00;
        assert!(parse_keyframe(&f).is_none());
    }

    #[test]
    fn rejects_empty_input() {
        assert!(parse_keyframe(&[]).is_none());
    }

    // -- Element-level tests (drive Vp9Parse::process directly) -------------

    fn vp9_caps() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::Vp9,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    #[tokio::test]
    async fn emits_caps_changed_before_first_data_frame() {
        let mut parse = Vp9Parse::new();
        parse.configure_pipeline(&vp9_caps()).unwrap();
        let mut sink = CollectSink::default();

        let frame = frame_with_bytes(0, keyframe(1920, 1080, 0));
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
        let mut parse = Vp9Parse::new();
        parse.configure_pipeline(&vp9_caps()).unwrap();
        let mut sink = CollectSink::default();

        for seq in 0..3 {
            let frame = frame_with_bytes(seq, keyframe(1280, 720, 0));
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
        assert_eq!(parse.caps_changes_emitted(), 1);
    }

    #[tokio::test]
    async fn re_emits_caps_on_resolution_change() {
        let mut parse = Vp9Parse::new();
        parse.configure_pipeline(&vp9_caps()).unwrap();
        let mut sink = CollectSink::default();

        parse
            .process(
                PipelinePacket::DataFrame(frame_with_bytes(0, keyframe(1280, 720, 0))),
                &mut sink,
            )
            .await
            .unwrap();
        parse
            .process(
                PipelinePacket::DataFrame(frame_with_bytes(1, keyframe(1920, 1080, 0))),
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

    #[tokio::test]
    async fn rejects_non_vp9_caps_in_intercept() {
        let parse = Vp9Parse::new();
        let vp8 = Caps::CompressedVideo {
            codec: VideoCodec::Vp8,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        assert_eq!(parse.intercept_caps(&vp8), Err(G2gError::CapsMismatch));
    }

    #[test]
    fn caps_constraint_is_identity_vp9_any() {
        let parse = Vp9Parse::new();
        let c = parse.caps_constraint_as_transform();
        match c {
            CapsConstraint::Identity(set) => {
                assert_eq!(
                    set.alternatives(),
                    &[Caps::CompressedVideo {
                        codec: VideoCodec::Vp9,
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

    #[cfg(all(any(target_os = "linux", windows), feature = "nvdec"))]
    fn inter_frame(
        shown: bool,
        intra_only: bool,
        refresh_slots: u8,
        coded_size: Option<(u32, u32)>,
    ) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.write_bits(2, 2); // frame_marker
        w.write_bits(0, 2); // profile 0
        w.write_bit(0); // show_existing_frame
        w.write_bit(1); // frame_type = NON_KEY_FRAME
        w.write_bit(shown as u32);
        w.write_bit(0); // error_resilient_mode
        if !shown {
            w.write_bit(intra_only as u32);
        }
        w.write_bits(0, 2); // reset_frame_context
        if intra_only {
            w.write_bits(0x49, 8); // frame_sync_code
            w.write_bits(0x83, 8);
            w.write_bits(0x42, 8);
        }
        w.write_bits(u32::from(refresh_slots), 8);
        if !intra_only {
            w.write_bits(0, 12); // ref_frame_idx and ref_frame_sign_bias
            w.write_bits(0, 2); // found_ref for the first two references
            w.write_bit(coded_size.is_none() as u32);
        }
        if let Some((width, height)) = coded_size {
            w.write_bits(width - 1, 16);
            w.write_bits(height - 1, 16);
        }
        w.align_to_byte();
        w.into_bytes()
    }

    #[cfg(all(any(target_os = "linux", windows), feature = "nvdec"))]
    #[test]
    fn frame_header_reads_what_each_frame_shows_refreshes_and_codes() {
        let decoded = |key_frame, shown, intra, refresh_slots, coded_size| Vp9FrameKind::Decoded {
            key_frame,
            shown,
            intra,
            refresh_slots,
            coded_size,
        };
        let kind = |frame: &[u8]| frame_header(frame).map(|header| header.kind);
        assert_eq!(
            kind(&keyframe(64, 64, 0)),
            Some(decoded(true, true, true, 0xFF, Some((64, 64))))
        );
        assert_eq!(
            kind(&inter_frame(true, false, 0b0000_0101, None)),
            Some(decoded(false, true, false, 0b0000_0101, None)),
            "a frame that takes a reference's size codes none"
        );
        assert_eq!(
            kind(&inter_frame(true, false, 0b0000_0101, Some((640, 360)))),
            Some(decoded(false, true, false, 0b0000_0101, Some((640, 360))))
        );
        assert_eq!(
            kind(&inter_frame(false, true, 0b1000_0000, Some((32, 16)))),
            Some(decoded(false, false, true, 0b1000_0000, Some((32, 16))))
        );
        // frame_marker 2, profile 0, show_existing_frame 1, frame_to_show_map_idx 5
        assert_eq!(
            kind(&[0b1000_1101, 0]),
            Some(Vp9FrameKind::ShowExisting { slot: 5 })
        );
        assert_eq!(
            frame_header(&keyframe(64, 64, 3)).map(|h| h.profile),
            Some(3)
        );
        assert_eq!(kind(&[0]), None, "no frame marker");
    }

    #[test]
    fn superframe_frames_splits_by_the_trailing_index() {
        // two frames of 3 and 2 bytes, then an index of one-byte sizes
        let marker = 0b1100_0001;
        let packet = [1, 2, 3, 4, 5, marker, 3, 2, marker];
        assert_eq!(
            superframe_frames(&packet),
            vec![&[1, 2, 3][..], &[4, 5][..]]
        );
        let oversized = [1, 2, 3, 4, 5, marker, 9, 2, marker];
        assert_eq!(superframe_frames(&oversized), vec![&oversized[..]]);
        let plain = [0x82, 0x49, 0x83];
        assert_eq!(superframe_frames(&plain), vec![&plain[..]]);
    }
}
