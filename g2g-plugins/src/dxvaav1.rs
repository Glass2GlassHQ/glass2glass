// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::mem::{offset_of, size_of};

use crate::av1dpb::{Av1PictureSlots, Av1References};
use crate::av1frameheader::{
    Av1FilmGrain, Av1FrameHeader, Av1SequenceHeader, Av1TileInfo, AV1_GM_ROTZOOM,
    AV1_NUM_REF_FRAMES, AV1_REFS_PER_FRAME, AV1_WARPEDMODEL_PREC_BITS,
};
use crate::dxva::{pack_bitfields, DxvaStruct};

const TILE_SIZES: usize = 64;
const UNUSED_INDEX: u8 = 0xff;
// SUPERRES_NUM (AV1 spec 3)
const SUPERRES_NUMERATOR: u32 = 8;
// CICP matrix_coefficients
const MATRIX_IDENTITY: u8 = 0;

// dxva.h packs these structs to one byte (`#pragma pack(push, 1)`)
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DxvaPictureEntryAv1 {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) global_motion: [i32; 6],
    pub(crate) global_motion_flags: u8,
    pub(crate) index: u8,
    pub(crate) reserved_16_bits: u16,
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DxvaPictureParametersAv1 {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) max_width: u32,
    pub(crate) max_height: u32,
    pub(crate) current_picture: u8,
    pub(crate) superres_denom: u8,
    pub(crate) bit_depth: u8,
    pub(crate) seq_profile: u8,
    pub(crate) tile_columns: u8,
    pub(crate) tile_rows: u8,
    pub(crate) context_update_tile_id: u16,
    pub(crate) tile_widths: [u16; TILE_SIZES],
    pub(crate) tile_heights: [u16; TILE_SIZES],
    pub(crate) coding_tool_flags: u32,
    pub(crate) format_and_picture_flags: u8,
    pub(crate) primary_ref_frame: u8,
    pub(crate) order_hint: u8,
    pub(crate) order_hint_bits: u8,
    pub(crate) references: [DxvaPictureEntryAv1; AV1_REFS_PER_FRAME],
    pub(crate) reference_frame_slots: [u8; AV1_NUM_REF_FRAMES],
    pub(crate) loop_filter: DxvaLoopFilterAv1,
    pub(crate) quantization: DxvaQuantizationAv1,
    pub(crate) cdef_flags: u8,
    pub(crate) cdef_y_strengths: [u8; 8],
    pub(crate) cdef_uv_strengths: [u8; 8],
    pub(crate) interpolation_filter: u8,
    pub(crate) segmentation_flags: u8,
    pub(crate) reserved_24_bits: [u8; 3],
    pub(crate) segmentation_feature_masks: [u8; 8],
    pub(crate) segmentation_feature_data: [[i16; 8]; 8],
    pub(crate) film_grain: DxvaFilmGrainAv1,
    pub(crate) reserved_32_bits: u32,
    pub(crate) status_report_feedback_number: u32,
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DxvaLoopFilterAv1 {
    pub(crate) levels: [u8; 4],
    pub(crate) sharpness: u8,
    pub(crate) flags: u8,
    pub(crate) ref_deltas: [i8; 8],
    pub(crate) mode_deltas: [i8; 2],
    pub(crate) delta_lf_res: u8,
    pub(crate) frame_restoration_types: [u8; 3],
    pub(crate) log2_restoration_unit_sizes: [u16; 3],
    pub(crate) reserved_16_bits: u16,
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DxvaQuantizationAv1 {
    pub(crate) flags: u8,
    pub(crate) base_qindex: u8,
    pub(crate) y_dc_delta_q: i8,
    pub(crate) u_dc_delta_q: i8,
    pub(crate) v_dc_delta_q: i8,
    pub(crate) u_ac_delta_q: i8,
    pub(crate) v_ac_delta_q: i8,
    pub(crate) matrix_levels: [u8; 3],
    pub(crate) reserved_16_bits: u16,
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DxvaFilmGrainAv1 {
    pub(crate) flags: u16,
    pub(crate) seed: u16,
    pub(crate) scaling_points_y: [[u8; 2]; 14],
    pub(crate) num_y_points: u8,
    pub(crate) scaling_points_cb: [[u8; 2]; 10],
    pub(crate) num_cb_points: u8,
    pub(crate) scaling_points_cr: [[u8; 2]; 10],
    pub(crate) num_cr_points: u8,
    pub(crate) ar_coeffs_y: [u8; 24],
    pub(crate) ar_coeffs_cb: [u8; 25],
    pub(crate) ar_coeffs_cr: [u8; 25],
    pub(crate) cb_mult: u8,
    pub(crate) cb_luma_mult: u8,
    pub(crate) cr_mult: u8,
    pub(crate) cr_luma_mult: u8,
    pub(crate) reserved_8_bits: u8,
    pub(crate) cb_offset: i16,
    pub(crate) cr_offset: i16,
}

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DxvaTileAv1 {
    pub(crate) data_offset: u32,
    pub(crate) data_size: u32,
    pub(crate) row: u16,
    pub(crate) column: u16,
    pub(crate) reserved_16_bits: u16,
    pub(crate) anchor_frame: u8,
    pub(crate) reserved_8_bits: u8,
}

// SAFETY: a packed struct has no padding.
unsafe impl DxvaStruct for DxvaPictureParametersAv1 {}
// SAFETY: a packed struct has no padding.
unsafe impl DxvaStruct for DxvaTileAv1 {}

// sizes and offsets printed by a C program built against dxva.h from Windows SDK 10.0.26100.0
const _: () = assert!(size_of::<DxvaPictureParametersAv1>() == 912);
const _: () = assert!(size_of::<DxvaPictureEntryAv1>() == 36);
const _: () = assert!(size_of::<DxvaTileAv1>() == 16);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, current_picture) == 16);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, seq_profile) == 19);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, context_update_tile_id) == 22);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, tile_widths) == 24);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, tile_heights) == 152);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, coding_tool_flags) == 280);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, format_and_picture_flags) == 284);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, order_hint_bits) == 287);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, references) == 288);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, reference_frame_slots) == 540);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, loop_filter) == 548);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, quantization) == 576);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, cdef_flags) == 588);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, cdef_uv_strengths) == 597);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, interpolation_filter) == 605);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, segmentation_feature_masks) == 610);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, segmentation_feature_data) == 618);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, film_grain) == 746);
const _: () = assert!(offset_of!(DxvaPictureParametersAv1, status_report_feedback_number) == 908);
const _: () = assert!(offset_of!(DxvaPictureEntryAv1, global_motion) == 8);
const _: () = assert!(offset_of!(DxvaPictureEntryAv1, index) == 33);
const _: () = assert!(offset_of!(DxvaLoopFilterAv1, ref_deltas) == 6);
const _: () = assert!(offset_of!(DxvaLoopFilterAv1, delta_lf_res) == 16);
const _: () = assert!(offset_of!(DxvaLoopFilterAv1, log2_restoration_unit_sizes) == 20);
const _: () = assert!(offset_of!(DxvaQuantizationAv1, base_qindex) == 1);
const _: () = assert!(offset_of!(DxvaQuantizationAv1, matrix_levels) == 7);
const _: () = assert!(offset_of!(DxvaFilmGrainAv1, num_y_points) == 32);
const _: () = assert!(offset_of!(DxvaFilmGrainAv1, num_cb_points) == 53);
const _: () = assert!(offset_of!(DxvaFilmGrainAv1, num_cr_points) == 74);
const _: () = assert!(offset_of!(DxvaFilmGrainAv1, ar_coeffs_cb) == 99);
const _: () = assert!(offset_of!(DxvaFilmGrainAv1, cb_mult) == 149);
const _: () = assert!(offset_of!(DxvaFilmGrainAv1, cb_offset) == 154);
const _: () = assert!(offset_of!(DxvaTileAv1, row) == 8);
const _: () = assert!(offset_of!(DxvaTileAv1, anchor_frame) == 14);

fn coding_tool_flags(fh: &Av1FrameHeader, seq: &Av1SequenceHeader) -> u32 {
    // zero only for a show_existing_frame of a key frame, which never decodes
    const REFERENCE_FRAME_UPDATE: bool = true;
    let flag = |on: bool| (u32::from(on), 1);
    pack_bitfields(&[
        flag(seq.use_128x128_superblock),
        flag(seq.enable_intra_edge_filter),
        flag(seq.enable_interintra_compound),
        flag(seq.enable_masked_compound),
        flag(fh.allow_warped_motion),
        flag(seq.enable_dual_filter),
        flag(seq.enable_jnt_comp),
        flag(fh.allow_screen_content_tools),
        flag(fh.force_integer_mv),
        flag(seq.enable_cdef),
        flag(seq.enable_restoration),
        flag(seq.film_grain_params_present),
        flag(fh.allow_intrabc),
        flag(fh.allow_high_precision_mv),
        flag(fh.is_motion_mode_switchable),
        flag(seq.enable_filter_intra),
        flag(fh.disable_frame_end_update_cdf),
        flag(fh.disable_cdf_update),
        flag(fh.reference_select),
        flag(fh.skip_mode_present),
        flag(fh.reduced_tx_set),
        flag(fh.use_superres),
        (u32::from(fh.tx_mode), 2),
        flag(fh.use_ref_frame_mvs),
        flag(seq.enable_ref_frame_mvs),
        flag(REFERENCE_FRAME_UPDATE),
    ])
}

fn format_and_picture_flags(fh: &Av1FrameHeader, seq: &Av1SequenceHeader) -> u8 {
    pack_bitfields(&[
        (u32::from(fh.frame_type), 2),
        (u32::from(fh.show_frame), 1),
        (u32::from(fh.showable_frame), 1),
        (u32::from(seq.color.subsampling_x), 1),
        (u32::from(seq.color.subsampling_y), 1),
        (u32::from(seq.color.mono_chrome), 1),
    ]) as u8
}

fn round_two_signed(value: i64, bits: u32) -> i64 {
    let magnitude = (value.abs() + ((1 << bits) >> 1)) >> bits;
    if value < 0 {
        -magnitude
    } else {
        magnitude
    }
}

// the shear setup process (AV1 spec 7.11.3.6)
fn global_motion_is_valid(parameters: &[i32; 6]) -> bool {
    const DIVISOR_LOOKUP_BITS: u32 = 8;
    const DIVISOR_PRECISION_BITS: u32 = 14;
    const REDUCE_BITS: u32 = 6;
    const ONE: i64 = 1 << AV1_WARPEDMODEL_PREC_BITS;
    let [_, _, a, b, c, d] = parameters.map(i64::from);
    if a <= 0 {
        return false;
    }
    // the resolve divisor process (7.11.3.7), whose table is this rounded reciprocal
    let log2_divisor = a.ilog2();
    let remainder = a - (1 << log2_divisor);
    let index = if log2_divisor > DIVISOR_LOOKUP_BITS {
        round_two_signed(remainder, log2_divisor - DIVISOR_LOOKUP_BITS)
    } else {
        remainder << (DIVISOR_LOOKUP_BITS - log2_divisor)
    };
    let divisor = (1 << DIVISOR_LOOKUP_BITS) + index;
    let reciprocal =
        ((1 << (DIVISOR_LOOKUP_BITS + DIVISOR_PRECISION_BITS)) + divisor / 2) / divisor;
    let shift = log2_divisor + DIVISOR_PRECISION_BITS;

    let clamp = |value: i64| value.clamp(i64::from(i16::MIN), i64::from(i16::MAX));
    let reduce = |value: i64| (round_two_signed(clamp(value), REDUCE_BITS) << REDUCE_BITS).abs();
    let alpha = reduce(a - ONE);
    let beta = reduce(b);
    let gamma = reduce(round_two_signed(c * ONE * reciprocal, shift));
    let delta = reduce(d - round_two_signed(b * c * reciprocal, shift) - ONE);
    4 * alpha + 7 * beta < ONE && 4 * gamma + 4 * delta < ONE
}

fn picture_references(
    fh: &Av1FrameHeader,
    references: &Av1References,
    slots: &Av1PictureSlots,
) -> [DxvaPictureEntryAv1; AV1_REFS_PER_FRAME] {
    core::array::from_fn(|name| {
        let motion = name + 1;
        let motion_type = fh.gm.gm_type[motion];
        let global_motion = fh.gm.gm_params[motion];
        let invalid = motion_type >= AV1_GM_ROTZOOM && !global_motion_is_valid(&global_motion);
        let (upscaled_width, height) =
            slots.name_slots[name].map_or((0, 0), |slot| references.state(slot).coded_extent());
        // nvidia matches a superres frame only against reference widths scaled down by its denominator
        let denominator = u32::from(fh.superres_denom);
        let width = (upscaled_width * SUPERRES_NUMERATOR + denominator / 2) / denominator;
        DxvaPictureEntryAv1 {
            width,
            height,
            global_motion,
            global_motion_flags: pack_bitfields(&[
                (u32::from(invalid), 1),
                (u32::from(motion_type), 2),
            ]) as u8,
            // an index into `reference_frame_slots`, not a slot
            index: slots.name_slots[name].map_or(UNUSED_INDEX, |_| fh.ref_frame_idx[name] as u8),
            reserved_16_bits: 0,
        }
    })
}

fn loop_filter(fh: &Av1FrameHeader) -> DxvaLoopFilterAv1 {
    // `loop_restoration_size` is the log2 size above this
    const RESTORATION_UNIT_LOG2_BASE: u16 = 5;
    const RESTORATION_OFF_UNIT_LOG2: u16 = 8;
    DxvaLoopFilterAv1 {
        levels: fh.lf.level,
        sharpness: fh.lf.sharpness,
        flags: pack_bitfields(&[
            (u32::from(fh.lf.delta_enabled), 1),
            (u32::from(fh.lf.delta_update), 1),
            (u32::from(fh.delta_lf_multi), 1),
            (u32::from(fh.delta_lf_present), 1),
        ]) as u8,
        ref_deltas: fh.lf.ref_deltas,
        mode_deltas: fh.lf.mode_deltas,
        delta_lf_res: fh.delta_lf_res,
        frame_restoration_types: fh.lr.frame_restoration_type,
        log2_restoration_unit_sizes: if fh.lr.uses_lr {
            fh.lr
                .loop_restoration_size
                .map(|size| size + RESTORATION_UNIT_LOG2_BASE)
        } else {
            [RESTORATION_OFF_UNIT_LOG2; 3]
        },
        reserved_16_bits: 0,
    }
}

fn quantization(fh: &Av1FrameHeader) -> DxvaQuantizationAv1 {
    const NO_MATRICES: [u8; 3] = [0xff; 3];
    let quant = &fh.quant;
    DxvaQuantizationAv1 {
        flags: pack_bitfields(&[
            (u32::from(fh.delta_q_present), 1),
            (u32::from(fh.delta_q_res), 2),
        ]) as u8,
        base_qindex: quant.base_q_idx,
        y_dc_delta_q: quant.delta_q_y_dc,
        u_dc_delta_q: quant.delta_q_u_dc,
        v_dc_delta_q: quant.delta_q_v_dc,
        u_ac_delta_q: quant.delta_q_u_ac,
        v_ac_delta_q: quant.delta_q_v_ac,
        matrix_levels: if quant.using_qmatrix {
            [quant.qm_y, quant.qm_u, quant.qm_v]
        } else {
            NO_MATRICES
        },
        reserved_16_bits: 0,
    }
}

fn film_grain(grain: &Av1FilmGrain, seq: &Av1SequenceHeader) -> DxvaFilmGrainAv1 {
    if !grain.apply_grain {
        return DxvaFilmGrainAv1::default();
    }
    // dxva.h takes these as the bitstream codes them, offset by 128 (256 for the offsets)
    let coded = |value: i32| (value + 128) as u8;
    let chroma_coefficients = |plane: usize| {
        core::array::from_fn(|index| coded(i32::from(grain.ar_coeffs_uv[plane][index])))
    };
    DxvaFilmGrainAv1 {
        flags: pack_bitfields(&[
            (1, 1),
            (u32::from(grain.scaling_shift - 8), 2),
            (u32::from(grain.chroma_scaling_from_luma), 1),
            (grain.ar_coeff_lag as u32, 2),
            (u32::from(grain.ar_coeff_shift - 6), 2),
            (u32::from(grain.grain_scale_shift), 2),
            (u32::from(grain.overlap_flag), 1),
            (u32::from(grain.clip_to_restricted_range), 1),
            (
                u32::from(seq.color.matrix_coefficients == MATRIX_IDENTITY),
                1,
            ),
        ]) as u16,
        seed: grain.seed,
        scaling_points_y: grain.y_points,
        num_y_points: grain.num_y_points as u8,
        scaling_points_cb: grain.uv_points[0],
        num_cb_points: grain.num_uv_points[0] as u8,
        scaling_points_cr: grain.uv_points[1],
        num_cr_points: grain.num_uv_points[1] as u8,
        ar_coeffs_y: grain
            .ar_coeffs_y
            .map(|coefficient| coded(i32::from(coefficient))),
        ar_coeffs_cb: chroma_coefficients(0),
        ar_coeffs_cr: chroma_coefficients(1),
        cb_mult: coded(grain.uv_mult[0]),
        cb_luma_mult: coded(grain.uv_luma_mult[0]),
        cr_mult: coded(grain.uv_mult[1]),
        cr_luma_mult: coded(grain.uv_luma_mult[1]),
        reserved_8_bits: 0,
        cb_offset: (grain.uv_offset[0] + 256) as i16,
        cr_offset: (grain.uv_offset[1] + 256) as i16,
    }
}

fn tile_sizes(sizes_minus_1: &[u16]) -> [u16; TILE_SIZES] {
    core::array::from_fn(|tile| sizes_minus_1.get(tile).map_or(0, |size| size + 1))
}

pub(crate) fn av1_picture_parameters(
    fh: &Av1FrameHeader,
    seq: &Av1SequenceHeader,
    references: &Av1References,
    slots: &Av1PictureSlots,
) -> DxvaPictureParametersAv1 {
    let strengths = |primary: [u8; 8], secondary: [u8; 8]| {
        core::array::from_fn(|index| {
            pack_bitfields(&[
                (u32::from(primary[index]), 6),
                (u32::from(secondary[index]), 2),
            ]) as u8
        })
    };
    DxvaPictureParametersAv1 {
        width: fh.upscaled_width,
        height: fh.frame_height,
        max_width: seq.max_frame_width_minus_1 + 1,
        max_height: seq.max_frame_height_minus_1 + 1,
        current_picture: slots.target as u8,
        superres_denom: fh.superres_denom,
        bit_depth: seq.color.bit_depth,
        seq_profile: seq.seq_profile,
        tile_columns: fh.tile.tile_cols as u8,
        tile_rows: fh.tile.tile_rows as u8,
        context_update_tile_id: fh.tile.context_update_tile_id as u16,
        tile_widths: tile_sizes(&fh.tile.width_in_sbs_minus_1),
        tile_heights: tile_sizes(&fh.tile.height_in_sbs_minus_1),
        coding_tool_flags: coding_tool_flags(fh, seq),
        format_and_picture_flags: format_and_picture_flags(fh, seq),
        primary_ref_frame: fh.primary_ref_frame,
        order_hint: fh.order_hint,
        order_hint_bits: seq.order_hint_bits,
        references: picture_references(fh, references, slots),
        reference_frame_slots: references
            .frame_slots()
            .map(|slot| slot.map_or(UNUSED_INDEX, |slot| slot as u8)),
        loop_filter: loop_filter(fh),
        quantization: quantization(fh),
        cdef_flags: pack_bitfields(&[
            (u32::from(fh.cdef.damping_minus_3), 2),
            (u32::from(fh.cdef.bits), 2),
        ]) as u8,
        cdef_y_strengths: strengths(fh.cdef.y_pri, fh.cdef.y_sec),
        cdef_uv_strengths: strengths(fh.cdef.uv_pri, fh.cdef.uv_sec),
        interpolation_filter: fh.interpolation_filter,
        segmentation_flags: pack_bitfields(&[
            (u32::from(fh.seg.enabled), 1),
            (u32::from(fh.seg.update_map), 1),
            (u32::from(fh.seg.update_data), 1),
            (u32::from(fh.seg.temporal_update), 1),
        ]) as u8,
        reserved_24_bits: [0; 3],
        segmentation_feature_masks: fh.seg.feature_enabled,
        segmentation_feature_data: fh.seg.feature_data,
        film_grain: film_grain(&fh.film_grain, seq),
        reserved_32_bits: 0,
        // ffmpeg leaves this zero: a nonzero number breaks decoding on NVIDIA 457.09
        status_report_feedback_number: 0,
    }
}

pub(crate) fn av1_tiles(
    offsets: &[u32],
    sizes: &[u32],
    tile: &Av1TileInfo,
) -> alloc::vec::Vec<DxvaTileAv1> {
    const NO_ANCHOR_FRAME: u8 = 0xff;
    offsets
        .iter()
        .zip(sizes)
        .zip(0u32..)
        .map(|((&data_offset, &data_size), number)| DxvaTileAv1 {
            data_offset,
            data_size,
            row: (number / tile.tile_cols) as u16,
            column: (number % tile.tile_cols) as u16,
            reserved_16_bits: 0,
            anchor_frame: NO_ANCHOR_FRAME,
            reserved_8_bits: 0,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::av1dpb::{split_av1_pictures, Av1Op};
    use crate::av1frameheader::av1_tile_layout;

    const DPB_SLOTS: usize = AV1_NUM_REF_FRAMES + 1;
    const ONE: i32 = 1 << AV1_WARPEDMODEL_PREC_BITS;

    struct DriverPicture {
        parameters: DxvaPictureParametersAv1,
        tiles: alloc::vec::Vec<DxvaTileAv1>,
        bitstream_len: usize,
    }

    fn driver_pictures(stream: &[u8]) -> alloc::vec::Vec<DriverPicture> {
        let pictures = split_av1_pictures(&mut None, stream).expect("split the fixture");
        let mut references = Av1References::new(DPB_SLOTS);
        let mut decoded = alloc::vec::Vec::new();
        for picture in &pictures {
            let seq = &picture.sequence;
            let frame = match &picture.op {
                Av1Op::ShowExisting { payload, .. } => {
                    references
                        .show_existing_slot(payload, seq)
                        .expect("the shown frame is a reference");
                    continue;
                }
                Av1Op::Decode { frame, .. } => frame,
            };
            let header = references
                .parse_frame_header(frame, seq)
                .expect("frame header");
            let slots = references.begin_frame(&header).expect("a free slot");
            let (units, groups) = frame
                .bitstream_layout(header.header_byte_len)
                .expect("bitstream layout");
            let (offsets, sizes) = av1_tile_layout(&groups, &header.tile).expect("tile layout");
            decoded.push(DriverPicture {
                parameters: av1_picture_parameters(&header, seq, &references, &slots),
                tiles: av1_tiles(&offsets, &sizes, &header.tile),
                bitstream_len: units.iter().map(|unit| unit.len()).sum(),
            });
            references.end_frame(&header, &slots);
        }
        decoded
    }

    #[test]
    fn a_tiled_frame_lists_every_tile_inside_its_bitstream() {
        let pictures =
            driver_pictures(include_bytes!("../tests/fixtures/av1_640x480_tiles2x2.obu"));
        for picture in &pictures {
            let places: alloc::vec::Vec<(u16, u16)> = picture
                .tiles
                .iter()
                .map(|tile| (tile.row, tile.column))
                .collect();
            assert_eq!(places, [(0, 0), (0, 1), (1, 0), (1, 1)]);
            for tile in &picture.tiles {
                assert!((tile.data_offset + tile.data_size) as usize <= picture.bitstream_len);
            }
            let widths = picture.parameters.tile_widths;
            // 64x64 superblocks over 640 columns
            assert_eq!(widths.iter().sum::<u16>(), 10);
        }
    }

    #[test]
    fn references_name_a_frame_slot_that_holds_a_texture() {
        let pictures = driver_pictures(include_bytes!(
            "../tests/fixtures/av1_640x480_showexisting.obu"
        ));
        assert!(pictures[0]
            .parameters
            .references
            .iter()
            .all(|entry| entry.index == UNUSED_INDEX));
        for picture in &pictures[1..] {
            let slots = picture.parameters.reference_frame_slots;
            for entry in picture.parameters.references {
                let slot = slots[usize::from(entry.index)];
                assert!(usize::from(slot) < DPB_SLOTS);
                assert_ne!(slot, picture.parameters.current_picture);
            }
        }
    }

    #[test]
    fn a_superres_frame_scales_its_reference_widths_down() {
        const DENOMINATOR: u32 = 13;
        const UPSCALED_WIDTH: u32 = 320;
        let pictures =
            driver_pictures(include_bytes!("../tests/fixtures/av1_320x192_superres.obu"));
        let superres = &pictures[1].parameters;
        assert_eq!(u32::from(superres.superres_denom), DENOMINATOR);
        assert_eq!({ superres.width }, UPSCALED_WIDTH);
        let expected = (UPSCALED_WIDTH * SUPERRES_NUMERATOR + DENOMINATOR / 2) / DENOMINATOR;
        for entry in superres.references {
            assert_eq!({ entry.width }, expected);
        }
    }

    #[test]
    fn film_grain_keeps_the_offsets_the_bitstream_codes() {
        let pictures = driver_pictures(include_bytes!(
            "../tests/fixtures/av1_320x180_filmgrain_test1.obu"
        ));
        let grain = pictures[0].parameters.film_grain;
        // ffmpeg's trace_headers of the first frame
        assert_eq!({ grain.seed }, 48612);
        assert_eq!(
            (grain.num_y_points, grain.num_cb_points, grain.num_cr_points),
            (14, 8, 9)
        );
        assert_eq!(grain.scaling_points_y[13], [178, 184]);
        assert_eq!(grain.ar_coeffs_y[2], 70);
        assert_eq!(
            (grain.cb_mult, grain.cb_luma_mult, { grain.cb_offset }),
            (247, 192, 18)
        );
        assert_eq!(
            (grain.cr_mult, grain.cr_luma_mult, { grain.cr_offset }),
            (229, 192, 54)
        );
    }

    #[test]
    fn a_global_motion_with_too_much_shear_is_invalid() {
        assert!(global_motion_is_valid(&[0, 0, ONE, 0, 0, ONE]));
        assert!(global_motion_is_valid(&[
            5,
            -9,
            ONE + 256,
            128,
            -128,
            ONE + 256
        ]));
        assert!(!global_motion_is_valid(&[0, 0, ONE, ONE / 2, 0, ONE]));
        assert!(!global_motion_is_valid(&[0, 0, 0, 0, 0, ONE]));
    }
}
