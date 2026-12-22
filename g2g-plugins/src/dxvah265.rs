// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::mem::{offset_of, size_of};

use crate::dxva::{picture_entry, DxvaStruct, DXVA_PICTURE_ENTRY_UNUSED};
use crate::h265dpb::{H265PictureSlots, H265_CURRENT_REFERENCES, H265_NO_REFERENCE_PICTURE};
use crate::h265parametersets::{H265ParameterSets, H265Picture, H265Pps, H265Sps};
use crate::h265parse::{H265ScalingLists, H265_MAX_TILE_COLUMNS, H265_MAX_TILE_ROWS};
use crate::streamrefused::StreamRefused;

pub(crate) const DXVA_H265_REFERENCE_FRAMES: usize = 15;

// dxva.h packs these structs to one byte (`#pragma pack(push, 1)`)
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DxvaPictureParametersH265 {
    pub(crate) picture_width_in_min_coding_blocks: u16,
    pub(crate) picture_height_in_min_coding_blocks: u16,
    pub(crate) format_and_sequence_flags: u16,
    pub(crate) current_picture: u8,
    pub(crate) max_dec_pic_buffering_minus1: u8,
    pub(crate) log2_min_luma_coding_block_size_minus3: u8,
    pub(crate) log2_diff_max_min_luma_coding_block_size: u8,
    pub(crate) log2_min_transform_block_size_minus2: u8,
    pub(crate) log2_diff_max_min_transform_block_size: u8,
    pub(crate) max_transform_hierarchy_depth_inter: u8,
    pub(crate) max_transform_hierarchy_depth_intra: u8,
    pub(crate) num_short_term_ref_pic_sets: u8,
    pub(crate) num_long_term_ref_pics_sps: u8,
    pub(crate) num_ref_idx_l0_default_active_minus1: u8,
    pub(crate) num_ref_idx_l1_default_active_minus1: u8,
    pub(crate) init_qp_minus26: i8,
    pub(crate) num_delta_pocs_of_ref_rps_idx: u8,
    pub(crate) num_bits_for_short_term_rps_in_slice: u16,
    pub(crate) reserved_bits_2: u16,
    pub(crate) coding_tool_flags: u32,
    pub(crate) coding_setting_flags: u32,
    pub(crate) pps_cb_qp_offset: i8,
    pub(crate) pps_cr_qp_offset: i8,
    pub(crate) num_tile_columns_minus1: u8,
    pub(crate) num_tile_rows_minus1: u8,
    pub(crate) column_width_minus1: [u16; H265_MAX_TILE_COLUMNS - 1],
    pub(crate) row_height_minus1: [u16; H265_MAX_TILE_ROWS - 1],
    pub(crate) diff_cu_qp_delta_depth: u8,
    pub(crate) pps_beta_offset_div2: i8,
    pub(crate) pps_tc_offset_div2: i8,
    pub(crate) log2_parallel_merge_level_minus2: u8,
    pub(crate) current_pic_order_cnt: i32,
    pub(crate) reference_pictures: [u8; DXVA_H265_REFERENCE_FRAMES],
    pub(crate) reserved_bits_5: u8,
    pub(crate) reference_pic_order_cnts: [i32; DXVA_H265_REFERENCE_FRAMES],
    pub(crate) short_term_before: [u8; H265_CURRENT_REFERENCES],
    pub(crate) short_term_after: [u8; H265_CURRENT_REFERENCES],
    pub(crate) long_term: [u8; H265_CURRENT_REFERENCES],
    pub(crate) reserved_bits_6: u16,
    pub(crate) reserved_bits_7: u16,
    pub(crate) status_report_feedback_number: u32,
}

// sizes and offsets printed by a C program built against dxva.h from Windows SDK 10.0.26100.0
const _: () = assert!(size_of::<DxvaPictureParametersH265>() == 232);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, format_and_sequence_flags) == 4);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, current_picture) == 6);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, init_qp_minus26) == 18);
const _: () = assert!(
    offset_of!(
        DxvaPictureParametersH265,
        num_bits_for_short_term_rps_in_slice
    ) == 20
);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, coding_tool_flags) == 24);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, coding_setting_flags) == 28);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, pps_cb_qp_offset) == 32);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, column_width_minus1) == 36);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, row_height_minus1) == 74);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, diff_cu_qp_delta_depth) == 116);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, current_pic_order_cnt) == 120);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, reference_pictures) == 124);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, reference_pic_order_cnts) == 140);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, short_term_before) == 200);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, long_term) == 216);
const _: () = assert!(offset_of!(DxvaPictureParametersH265, status_report_feedback_number) == 228);

#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DxvaScalingMatricesH265 {
    pub(crate) scaling_lists_4x4: [[u8; 16]; 6],
    pub(crate) scaling_lists_8x8: [[u8; 64]; 6],
    pub(crate) scaling_lists_16x16: [[u8; 64]; 6],
    pub(crate) scaling_lists_32x32: [[u8; 64]; 2],
    pub(crate) dc_coefficients_16x16: [u8; 6],
    pub(crate) dc_coefficients_32x32: [u8; 2],
}

const _: () = assert!(size_of::<DxvaScalingMatricesH265>() == 1000);
const _: () = assert!(offset_of!(DxvaScalingMatricesH265, scaling_lists_8x8) == 96);
const _: () = assert!(offset_of!(DxvaScalingMatricesH265, scaling_lists_16x16) == 480);
const _: () = assert!(offset_of!(DxvaScalingMatricesH265, scaling_lists_32x32) == 864);
const _: () = assert!(offset_of!(DxvaScalingMatricesH265, dc_coefficients_16x16) == 992);
const _: () = assert!(offset_of!(DxvaScalingMatricesH265, dc_coefficients_32x32) == 998);

// SAFETY: a packed struct has no padding.
unsafe impl DxvaStruct for DxvaPictureParametersH265 {}
// SAFETY: a packed struct has no padding.
unsafe impl DxvaStruct for DxvaScalingMatricesH265 {}

// packs (value, bit width) fields from the least significant bit up, as MSVC allocates bitfields
pub(crate) fn pack_bitfields(fields: &[(u32, u32)]) -> u32 {
    let (packed, _) = fields
        .iter()
        .fold((0, 0), |(packed, shift), &(value, width)| {
            debug_assert!(
                value < 1 << width,
                "a parsed field fits its dxva.h bitfield"
            );
            (
                packed | (value & ((1 << width) - 1)) << shift,
                shift + width,
            )
        });
    packed
}

fn format_and_sequence_flags(sps: &H265Sps) -> u16 {
    const NO_SEPARATE_COLOUR_PLANES: u32 = 0;
    pack_bitfields(&[
        (u32::from(sps.chroma_format_idc), 2),
        (NO_SEPARATE_COLOUR_PLANES, 1),
        (u32::from(sps.bit_depth_luma_minus8), 3),
        (u32::from(sps.bit_depth_chroma_minus8), 3),
        (u32::from(sps.log2_max_pic_order_cnt_lsb_minus4), 4),
    ]) as u16
}

fn coding_tool_flags(sps: &H265Sps, pps: &H265Pps) -> u32 {
    let scaling_lists_enabled = sps.scaling_lists.is_some();
    // the PCM fields of an SPS without PCM are zero in dxva.h's terms
    let pcm = |value: u8| {
        if sps.pcm_enabled_flag == 1 {
            u32::from(value)
        } else {
            0
        }
    };
    pack_bitfields(&[
        (u32::from(scaling_lists_enabled), 1),
        (u32::from(sps.amp_enabled_flag), 1),
        (u32::from(sps.sample_adaptive_offset_enabled_flag), 1),
        (u32::from(sps.pcm_enabled_flag), 1),
        (pcm(sps.pcm_sample_bit_depth_luma_minus1), 4),
        (pcm(sps.pcm_sample_bit_depth_chroma_minus1), 4),
        (pcm(sps.log2_min_pcm_luma_coding_block_size_minus3), 2),
        (pcm(sps.log2_diff_max_min_pcm_luma_coding_block_size), 2),
        (pcm(sps.pcm_loop_filter_disabled_flag), 1),
        (u32::from(sps.long_term_ref_pics_present_flag), 1),
        (u32::from(sps.sps_temporal_mvp_enabled_flag), 1),
        (u32::from(sps.strong_intra_smoothing_enabled_flag), 1),
        (u32::from(pps.dependent_slice_segments_enabled_flag), 1),
        (u32::from(pps.output_flag_present_flag), 1),
        (u32::from(pps.num_extra_slice_header_bits), 3),
        (u32::from(pps.sign_data_hiding_enabled_flag), 1),
        (u32::from(pps.cabac_init_present_flag), 1),
    ])
}

fn coding_setting_flags(picture: &H265Picture<'_>) -> u32 {
    let pps = &picture.sets.pps;
    let header = &picture.header;
    let filter_across_tiles =
        pps.tiles_enabled_flag == 1 && pps.loop_filter_across_tiles_enabled_flag == 1;
    pack_bitfields(&[
        (u32::from(pps.constrained_intra_pred_flag), 1),
        (u32::from(pps.transform_skip_enabled_flag), 1),
        (u32::from(pps.cu_qp_delta_enabled_flag), 1),
        (u32::from(pps.pps_slice_chroma_qp_offsets_present_flag), 1),
        (u32::from(pps.weighted_pred_flag), 1),
        (u32::from(pps.weighted_bipred_flag), 1),
        (u32::from(pps.transquant_bypass_enabled_flag), 1),
        (u32::from(pps.tiles_enabled_flag), 1),
        (u32::from(pps.entropy_coding_sync_enabled_flag), 1),
        (u32::from(pps.uniform_spacing_flag), 1),
        (u32::from(filter_across_tiles), 1),
        (u32::from(pps.pps_loop_filter_across_slices_enabled_flag), 1),
        (u32::from(pps.deblocking_filter_override_enabled_flag), 1),
        (u32::from(pps.pps_deblocking_filter_disabled_flag), 1),
        (u32::from(pps.lists_modification_present_flag), 1),
        (
            u32::from(pps.slice_segment_header_extension_present_flag),
            1,
        ),
        (u32::from(header.is_irap), 1),
        (u32::from(header.is_idr), 1),
        // gstreamer's and ffmpeg's dxva h265 decoders set IntraPicFlag on IRAP pictures
        (u32::from(header.is_irap), 1),
    ])
}

pub(crate) fn h265_picture_parameters(
    picture: &H265Picture<'_>,
    slots: &H265PictureSlots,
) -> DxvaPictureParametersH265 {
    let sps = &picture.sets.sps;
    let pps = &picture.sets.pps;
    let header = &picture.header;
    assert!(
        slots.references.len() <= DXVA_H265_REFERENCE_FRAMES,
        "an H.265 DPB of 16 pictures holds at most 15 references"
    );
    let log2_min_coding_block = u32::from(sps.log2_min_luma_coding_block_size_minus3) + 3;
    let mut reference_pictures = [DXVA_PICTURE_ENTRY_UNUSED; DXVA_H265_REFERENCE_FRAMES];
    let mut reference_pic_order_cnts = [0; DXVA_H265_REFERENCE_FRAMES];
    for (entry, (slot, reference)) in slots.references.iter().enumerate() {
        reference_pictures[entry] = picture_entry(*slot, reference.is_long_term);
        reference_pic_order_cnts[entry] = reference.poc;
    }
    // dxva.h's current reference sets hold indices into its reference picture list
    let list_entries = |current: &[u8; H265_CURRENT_REFERENCES]| {
        current.map(|slot| {
            slots
                .references
                .iter()
                .position(|(held, _)| *held == usize::from(slot))
                .map_or(H265_NO_REFERENCE_PICTURE, |entry| entry as u8)
        })
    };
    DxvaPictureParametersH265 {
        picture_width_in_min_coding_blocks: (sps.pic_width_in_luma_samples >> log2_min_coding_block)
            as u16,
        picture_height_in_min_coding_blocks: (sps.pic_height_in_luma_samples
            >> log2_min_coding_block) as u16,
        format_and_sequence_flags: format_and_sequence_flags(sps),
        current_picture: picture_entry(slots.target, false),
        max_dec_pic_buffering_minus1: (sps.max_dec_pic_buffering() - 1) as u8,
        log2_min_luma_coding_block_size_minus3: sps.log2_min_luma_coding_block_size_minus3,
        log2_diff_max_min_luma_coding_block_size: sps.log2_diff_max_min_luma_coding_block_size,
        log2_min_transform_block_size_minus2: sps.log2_min_luma_transform_block_size_minus2,
        log2_diff_max_min_transform_block_size: sps.log2_diff_max_min_luma_transform_block_size,
        max_transform_hierarchy_depth_inter: sps.max_transform_hierarchy_depth_inter,
        max_transform_hierarchy_depth_intra: sps.max_transform_hierarchy_depth_intra,
        num_short_term_ref_pic_sets: sps.num_short_term_ref_pic_sets,
        num_long_term_ref_pics_sps: sps.num_long_term_ref_pics_sps,
        num_ref_idx_l0_default_active_minus1: pps.num_ref_idx_l0_default_active_minus1,
        num_ref_idx_l1_default_active_minus1: pps.num_ref_idx_l1_default_active_minus1,
        init_qp_minus26: pps.init_qp_minus26,
        num_delta_pocs_of_ref_rps_idx: header.num_delta_pocs_of_ref_rps_idx,
        num_bits_for_short_term_rps_in_slice: header.num_bits_for_st_rps,
        reserved_bits_2: 0,
        coding_tool_flags: coding_tool_flags(sps, pps),
        coding_setting_flags: coding_setting_flags(picture),
        pps_cb_qp_offset: pps.pps_cb_qp_offset,
        pps_cr_qp_offset: pps.pps_cr_qp_offset,
        num_tile_columns_minus1: pps.num_tile_columns_minus1,
        num_tile_rows_minus1: pps.num_tile_rows_minus1,
        column_width_minus1: pps.column_width_minus1,
        row_height_minus1: pps.row_height_minus1,
        diff_cu_qp_delta_depth: pps.diff_cu_qp_delta_depth,
        pps_beta_offset_div2: pps.pps_beta_offset_div2,
        pps_tc_offset_div2: pps.pps_tc_offset_div2,
        log2_parallel_merge_level_minus2: pps.log2_parallel_merge_level_minus2,
        current_pic_order_cnt: slots.pic_order_cnt,
        reference_pictures,
        reserved_bits_5: 0,
        reference_pic_order_cnts,
        short_term_before: list_entries(&slots.short_term_before),
        short_term_after: list_entries(&slots.short_term_after),
        long_term: list_entries(&slots.long_term),
        reserved_bits_6: 0,
        reserved_bits_7: 0,
        status_report_feedback_number: 1,
    }
}

// `None` when the SPS turns scaling lists off
pub(crate) fn h265_scaling_matrices(picture: &H265Picture<'_>) -> Option<DxvaScalingMatricesH265> {
    let sps_lists = picture.sets.sps.scaling_lists.as_ref()?;
    let lists: &H265ScalingLists = picture.sets.pps.scaling_lists.as_ref().unwrap_or(sps_lists);
    let [lists_4x4, lists_8x8, lists_16x16, lists_32x32] = &lists.coefficients;
    let [dc_16x16, dc_32x32] = &lists.dc_coefficients;
    Some(DxvaScalingMatricesH265 {
        scaling_lists_4x4: core::array::from_fn(|matrix| {
            core::array::from_fn(|coefficient| lists_4x4[matrix][coefficient])
        }),
        scaling_lists_8x8: *lists_8x8,
        scaling_lists_16x16: *lists_16x16,
        scaling_lists_32x32: [lists_32x32[0], lists_32x32[1]],
        dc_coefficients_16x16: *dc_16x16,
        dc_coefficients_32x32: [dc_32x32[0], dc_32x32[1]],
    })
}

const OUT_OF_RANGE_PARAMETER_SETS: StreamRefused =
    StreamRefused("H.265 parameter sets have a size outside the range the specification allows");

// every size and count the driver sizes its tables by
pub(crate) fn check_h265_parameter_sets(sets: &H265ParameterSets) -> Result<(), StreamRefused> {
    let H265ParameterSets { sps, pps, .. } = sets;
    let wide = |value: u8| u32::from(value);
    // H.265 7.4.3.2.1
    let min_coding_block = wide(sps.log2_min_luma_coding_block_size_minus3) + 3;
    let coding_tree_block = min_coding_block + wide(sps.log2_diff_max_min_luma_coding_block_size);
    let min_transform_block = wide(sps.log2_min_luma_transform_block_size_minus2) + 2;
    let max_transform_block =
        min_transform_block + wide(sps.log2_diff_max_min_luma_transform_block_size);
    let block_sizes_in_range = (4..=6).contains(&coding_tree_block)
        && min_transform_block < min_coding_block
        && max_transform_block <= coding_tree_block.min(5);
    if !block_sizes_in_range {
        return Err(OUT_OF_RANGE_PARAMETER_SETS);
    }
    let deepest_hierarchy = coding_tree_block - min_transform_block;
    let hierarchy_in_range = wide(sps.max_transform_hierarchy_depth_inter) <= deepest_hierarchy
        && wide(sps.max_transform_hierarchy_depth_intra) <= deepest_hierarchy;
    let picture = (
        sps.pic_width_in_luma_samples,
        sps.pic_height_in_luma_samples,
    );
    let min_coding_block_size = 1 << min_coding_block;
    let picture_in_range = [picture.0, picture.1].iter().all(|&size| {
        size > 0
            && size.is_multiple_of(min_coding_block_size)
            && size >> min_coding_block <= u32::from(u16::MAX)
    });
    let min_pcm_block = wide(sps.log2_min_pcm_luma_coding_block_size_minus3) + 3;
    let max_pcm_block = min_pcm_block + wide(sps.log2_diff_max_min_pcm_luma_coding_block_size);
    let pcm_in_range = sps.pcm_enabled_flag == 0
        || (min_pcm_block >= min_coding_block.min(5) && max_pcm_block <= coding_tree_block.min(5));

    // H.265 7.4.3.3.1
    let picture_in_ctbs = (
        picture.0.div_ceil(1 << coding_tree_block),
        picture.1.div_ceil(1 << coding_tree_block),
    );
    let tiles_fit = |last: u8, sizes_minus1: &[u16], ctbs: u32| {
        let explicit: u32 = sizes_minus1[..usize::from(last)]
            .iter()
            .map(|&size| u32::from(size) + 1)
            .sum();
        wide(last) < ctbs && (pps.uniform_spacing_flag == 1 || explicit < ctbs)
    };
    let tiles_in_range = pps.tiles_enabled_flag == 0
        || (tiles_fit(
            pps.num_tile_columns_minus1,
            &pps.column_width_minus1,
            picture_in_ctbs.0,
        ) && tiles_fit(
            pps.num_tile_rows_minus1,
            &pps.row_height_minus1,
            picture_in_ctbs.1,
        ));
    let quantization_in_range = (-(26 + 6 * i32::from(sps.bit_depth_luma_minus8))..=25)
        .contains(&i32::from(pps.init_qp_minus26))
        && pps.diff_cu_qp_delta_depth <= sps.log2_diff_max_min_luma_coding_block_size
        && [pps.pps_cb_qp_offset, pps.pps_cr_qp_offset]
            .iter()
            .all(|offset| (-12..=12).contains(offset));
    let merge_level_in_range = wide(pps.log2_parallel_merge_level_minus2) + 2 <= coding_tree_block;
    let in_range = hierarchy_in_range
        && picture_in_range
        && pcm_in_range
        && tiles_in_range
        && quantization_in_range
        && merge_level_in_range;
    in_range.then_some(()).ok_or(OUT_OF_RANGE_PARAMETER_SETS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h265dpb::{split_h265_pictures, H265References};
    use crate::h265parametersets::{extract_h265_parameter_sets, H265ParameterSetTable};

    const SLICES: &[u8] = include_bytes!("../tests/fixtures/h265_320x180_slices.hevc");
    const DPB_SLOTS: usize = 16;

    // the parameters of every picture, each decoded as the driver would
    fn picture_parameters(stream: &[u8]) -> alloc::vec::Vec<DxvaPictureParametersH265> {
        let pictures = split_h265_pictures(
            &mut H265ParameterSetTable::default(),
            &mut false,
            stream,
            |_| Ok(()),
        )
        .expect("split the fixture");
        let mut references = H265References::new(DPB_SLOTS);
        pictures
            .iter()
            .map(|picture| {
                check_h265_parameter_sets(&picture.sets).expect("the fixture is in range");
                let slots = references.begin_picture(picture).expect("a free slot");
                let parameters = h265_picture_parameters(picture, &slots);
                references.end_picture(picture, &slots);
                parameters
            })
            .collect()
    }

    #[test]
    fn bitfields_fill_from_the_least_significant_bit() {
        assert_eq!(pack_bitfields(&[(1, 2), (0, 1), (5, 3)]), 0b101_0_01);
    }

    #[test]
    fn the_current_reference_sets_index_the_reference_list_by_picture_order() {
        let parameters = picture_parameters(SLICES);
        let mut predicted = 0;
        for picture in &parameters {
            let current = picture.current_pic_order_cnt;
            let order_counts = picture.reference_pic_order_cnts;
            let used = |set: [u8; H265_CURRENT_REFERENCES]| {
                set.into_iter()
                    .filter(|&entry| entry != H265_NO_REFERENCE_PICTURE)
                    .map(|entry| order_counts[usize::from(entry)])
                    .collect::<alloc::vec::Vec<i32>>()
            };
            let before = used(picture.short_term_before);
            let after = used(picture.short_term_after);
            assert!(before.iter().all(|&count| count < current));
            assert!(after.iter().all(|&count| count > current));
            assert!(!picture
                .reference_pictures
                .contains(&picture.current_picture));
            predicted += usize::from(!after.is_empty());
        }
        assert!(predicted > 0, "the fixture has B-frames");
    }

    #[test]
    fn a_picture_size_counts_minimum_coding_blocks() {
        let parameters = picture_parameters(SLICES)[0];
        let min_coding_block = 8 << parameters.log2_min_luma_coding_block_size_minus3;
        // 180 rows are coded as 184
        assert_eq!(
            (
                parameters.picture_width_in_min_coding_blocks * min_coding_block,
                parameters.picture_height_in_min_coding_blocks * min_coding_block,
            ),
            (320, 184)
        );
    }

    #[test]
    fn sizes_a_driver_would_index_by_are_refused_out_of_range() {
        let sets = extract_h265_parameter_sets(SLICES).expect("parameter sets");
        assert_eq!(check_h265_parameter_sets(&sets), Ok(()));
        let breaks: [fn(&mut H265ParameterSets); 7] = [
            |sets| sets.sps.log2_min_luma_coding_block_size_minus3 = 44,
            |sets| sets.sps.log2_diff_max_min_luma_transform_block_size = 200,
            |sets| sets.sps.max_transform_hierarchy_depth_inter = 9,
            |sets| sets.sps.pic_width_in_luma_samples = 321,
            |sets| {
                sets.pps.tiles_enabled_flag = 1;
                sets.pps.num_tile_columns_minus1 = 19;
            },
            |sets| {
                sets.pps.tiles_enabled_flag = 1;
                sets.pps.uniform_spacing_flag = 0;
                sets.pps.num_tile_columns_minus1 = 1;
                sets.pps.column_width_minus1[0] = 4000;
            },
            |sets| sets.pps.diff_cu_qp_delta_depth = 7,
        ];
        for (index, damage) in breaks.iter().enumerate() {
            let mut damaged = sets.clone();
            damage(&mut damaged);
            assert!(
                check_h265_parameter_sets(&damaged).is_err(),
                "case {index} passed"
            );
        }
    }

    #[test]
    fn scaling_matrices_are_sent_only_when_the_sps_turns_them_on() {
        let mut pictures = split_h265_pictures(
            &mut H265ParameterSetTable::default(),
            &mut false,
            SLICES,
            |_| Ok(()),
        )
        .expect("split the fixture");
        let mut picture = pictures.remove(0);
        let matrices = h265_scaling_matrices(&picture).expect("scaling lists are on");
        // the first and last intra 8x8 weights of table 7-6
        assert_eq!(matrices.scaling_lists_8x8[0][0], 16);
        assert_eq!(matrices.scaling_lists_8x8[0][63], 115);
        picture.sets.sps.scaling_lists = None;
        assert!(h265_scaling_matrices(&picture).is_none());
    }
}
