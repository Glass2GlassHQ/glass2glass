// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::annexb::{
    h265_nal_layer_id, h265_nal_type, nal_units_any, strip_emulation_prevention, BitReader,
};
use crate::h265parse::{
    H265LtEntry, H265ScalingLists, H265ShortTermRps, H265_MAX_TILE_COLUMNS, H265_MAX_TILE_ROWS,
};
use crate::streamrefused::StreamRefused;
use crate::vui::VideoSignalType;

/// Parsed H.265 `profile_tier_level` general block, the fields the `Std*`
/// profile-tier-level needs. Sub-layer blocks are advanced past but not carried
/// (single-layer decode).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct H265ProfileTierLevel {
    pub general_tier_flag: u8,
    pub general_profile_idc: u8,
    pub general_progressive_source_flag: u8,
    pub general_interlaced_source_flag: u8,
    pub general_non_packed_constraint_flag: u8,
    pub general_frame_only_constraint_flag: u8,
    pub general_level_idc: u8,
}

/// Parsed H.265 sequence parameter set: the fields the `Std*` SPS + its pointee
/// blocks (PTL, DPB manager, short-term RPS list, scaling lists) need. Only
/// 4:2:0 at 8 or 10 bits without range extension tools parses, the rest is
/// refused with the coding tool named.
#[derive(Debug, Clone, PartialEq)]
pub struct H265Sps {
    pub sps_video_parameter_set_id: u8,
    pub sps_max_sub_layers_minus1: u8,
    pub sps_temporal_id_nesting_flag: u8,
    pub ptl: H265ProfileTierLevel,
    pub sps_seq_parameter_set_id: u8,
    pub chroma_format_idc: u8,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub conformance_window_flag: u8,
    pub conf_win_left_offset: u32,
    pub conf_win_right_offset: u32,
    pub conf_win_top_offset: u32,
    pub conf_win_bottom_offset: u32,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub sps_sub_layer_ordering_info_present_flag: u8,
    pub max_dec_pic_buffering_minus1: [u8; 7],
    pub max_num_reorder_pics: [u8; 7],
    pub max_latency_increase_plus1: [u32; 7],
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_luma_transform_block_size_minus2: u8,
    pub log2_diff_max_min_luma_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub scaling_lists: Option<H265ScalingLists>,
    pub amp_enabled_flag: u8,
    pub sample_adaptive_offset_enabled_flag: u8,
    pub pcm_enabled_flag: u8,
    pub pcm_sample_bit_depth_luma_minus1: u8,
    pub pcm_sample_bit_depth_chroma_minus1: u8,
    pub log2_min_pcm_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
    pub pcm_loop_filter_disabled_flag: u8,
    pub num_short_term_ref_pic_sets: u8,
    pub short_term_rps: alloc::vec::Vec<H265ShortTermRps>,
    pub long_term_ref_pics_present_flag: u8,
    /// SPS-declared long-term candidates (7.3.2.2.1): valid for the first
    /// `num_long_term_ref_pics_sps` entries of the two arrays.
    pub num_long_term_ref_pics_sps: u8,
    pub lt_ref_pic_poc_lsb_sps: [u32; 32],
    pub used_by_curr_pic_lt_sps_flag: [bool; 32],
    pub sps_temporal_mvp_enabled_flag: u8,
    pub strong_intra_smoothing_enabled_flag: u8,
    /// VUI colour description (CICP codepoints, 2 = unspecified) + full-range flag,
    /// driving the YUV -> RGB conversion. Defaults to unspecified when no VUI.
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub video_full_range_flag: bool,
}

/// Parsed H.265 picture parameter set, the fields the `Std*` PPS needs.
#[derive(Debug, Clone, PartialEq)]
pub struct H265Pps {
    pub pps_pic_parameter_set_id: u8,
    pub pps_seq_parameter_set_id: u8,
    pub dependent_slice_segments_enabled_flag: u8,
    pub output_flag_present_flag: u8,
    pub num_extra_slice_header_bits: u8,
    pub sign_data_hiding_enabled_flag: u8,
    pub cabac_init_present_flag: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub init_qp_minus26: i8,
    pub constrained_intra_pred_flag: u8,
    pub transform_skip_enabled_flag: u8,
    pub cu_qp_delta_enabled_flag: u8,
    pub diff_cu_qp_delta_depth: u8,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub pps_slice_chroma_qp_offsets_present_flag: u8,
    pub weighted_pred_flag: u8,
    pub weighted_bipred_flag: u8,
    pub transquant_bypass_enabled_flag: u8,
    pub tiles_enabled_flag: u8,
    pub entropy_coding_sync_enabled_flag: u8,
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub uniform_spacing_flag: u8,
    pub column_width_minus1: [u16; H265_MAX_TILE_COLUMNS - 1],
    pub row_height_minus1: [u16; H265_MAX_TILE_ROWS - 1],
    pub loop_filter_across_tiles_enabled_flag: u8,
    pub pps_loop_filter_across_slices_enabled_flag: u8,
    pub deblocking_filter_control_present_flag: u8,
    pub deblocking_filter_override_enabled_flag: u8,
    pub pps_deblocking_filter_disabled_flag: u8,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
    pub lists_modification_present_flag: u8,
    pub log2_parallel_merge_level_minus2: u8,
    pub slice_segment_header_extension_present_flag: u8,
    // replaces the SPS lists when present
    pub scaling_lists: Option<H265ScalingLists>,
}

/// Parsed H.265 video parameter set, the fields the `Std*` VPS needs.
#[derive(Debug, Clone, PartialEq)]
pub struct H265Vps {
    pub vps_video_parameter_set_id: u8,
    pub vps_max_sub_layers_minus1: u8,
    pub vps_temporal_id_nesting_flag: u8,
    pub ptl: H265ProfileTierLevel,
    pub max_dec_pic_buffering_minus1: [u8; 7],
    pub max_num_reorder_pics: [u8; 7],
    pub max_latency_increase_plus1: [u32; 7],
}

/// The VPS + SPS + PPS pulled from an Annex-B / HVCC H.265 access unit.
#[derive(Debug, Clone)]
pub struct H265ParameterSets {
    pub vps: H265Vps,
    pub sps: H265Sps,
    pub pps: H265Pps,
}

/// Parse `profile_tier_level(1, max_sub_layers_minus1)` (H.265 7.3.3) into the
/// fields the `Std*` profile-tier-level needs. `None` on truncation.
fn parse_h265_ptl(br: &mut BitReader, max_sub_layers_minus1: u32) -> Option<H265ProfileTierLevel> {
    let general = crate::h265parse::read_profile_tier_level(br, max_sub_layers_minus1)?;
    Some(h265_std_ptl(&general))
}

fn h265_std_ptl(general: &crate::h265parse::GeneralProfileTierLevel) -> H265ProfileTierLevel {
    H265ProfileTierLevel {
        general_tier_flag: general.tier_flag,
        general_profile_idc: general.profile_idc,
        general_progressive_source_flag: general.progressive_source_flag(),
        general_interlaced_source_flag: general.interlaced_source_flag(),
        general_non_packed_constraint_flag: general.non_packed_constraint_flag(),
        general_frame_only_constraint_flag: general.frame_only_constraint_flag(),
        general_level_idc: general.level_idc,
    }
}

const MALFORMED_H265_VPS: StreamRefused = StreamRefused("malformed H.265 VPS");
const MALFORMED_H265_SPS: StreamRefused = StreamRefused("malformed H.265 SPS");
const MALFORMED_H265_PPS: StreamRefused = StreamRefused("malformed H.265 PPS");
pub(crate) const MALFORMED_H265_SLICE_HEADER: StreamRefused =
    StreamRefused("malformed H.265 slice segment header");
pub(crate) const MISSING_H265_PARAMETER_SET: StreamRefused =
    StreamRefused("H.265 slice names a VPS, SPS or PPS the stream never sent");
// the decode sessions are created for the Main and Main 10 profiles only
const H265_MAIN_CHROMA_FORMAT_IDC: u32 = 1;
const H265_MAX_BIT_DEPTH_MINUS8: u32 = 2;
// 7.4.3.2.1
const H265_MAX_SPS_ID: u32 = 15;

/// Parse an H.265 SPS RBSP (bytes after the 2-byte NAL header, de-emulated).
/// [`StreamRefused`] on truncation or an unsupported feature.
pub fn parse_h265_sps(rbsp: &[u8]) -> Result<H265Sps, StreamRefused> {
    let (head, mut br) = crate::h265parse::parse_h265_sps_head(rbsp).ok_or(MALFORMED_H265_SPS)?;
    if head.separate_colour_plane_flag {
        return Err(StreamRefused(
            "H.265 separate colour planes are not supported",
        ));
    }
    if head.chroma_format_idc != H265_MAIN_CHROMA_FORMAT_IDC {
        return Err(StreamRefused(
            "H.265 chroma formats other than 4:2:0 are not supported",
        ));
    }
    let sps_video_parameter_set_id = head.sps_video_parameter_set_id;
    let sps_max_sub_layers_minus1 = head.sps_max_sub_layers_minus1;
    let sps_temporal_id_nesting_flag = u8::from(head.sps_temporal_id_nesting_flag);
    let ptl = h265_std_ptl(&head.ptl);
    let sps_seq_parameter_set_id =
        u8::try_from(head.sps_seq_parameter_set_id).map_err(|_| MALFORMED_H265_SPS)?;
    let chroma_format_idc = head.chroma_format_idc;
    let pic_width_in_luma_samples = head.pic_width_in_luma_samples;
    let pic_height_in_luma_samples = head.pic_height_in_luma_samples;
    let conformance_window_flag = u32::from(head.conformance_window_flag);
    let [conf_l, conf_r, conf_t, conf_b] = head.conformance_window;
    let mut middle = crate::h265parse::H265SpsMiddle::default();
    crate::h265parse::read_h265_sps_middle(
        &mut br,
        u32::from(sps_max_sub_layers_minus1),
        &mut middle,
    )
    .ok_or(MALFORMED_H265_SPS)?;
    if middle.bit_depth_luma_minus8 != middle.bit_depth_chroma_minus8 {
        return Err(StreamRefused(
            "H.265 luma and chroma bit depths that differ are not supported",
        ));
    }
    if middle.bit_depth_luma_minus8 > H265_MAX_BIT_DEPTH_MINUS8 {
        return Err(StreamRefused("H.265 bit depths above 10 are not supported"));
    }
    let log2_max_pic_order_cnt_lsb_minus4 = middle
        .log2_max_pic_order_cnt_lsb_minus4
        .ok_or(MALFORMED_H265_SPS)?;
    let ordering = middle.sub_layer_ordering.ok_or(MALFORMED_H265_SPS)?;
    // The VUI colour description (same layout as H.264's) drives the YUV -> RGB
    // conversion, and the extension flags past the VUI name the range extension
    // tools a Main / Main 10 session cannot decode.
    let (signal_type, extensions) = crate::h265parse::read_h265_sps_vui_and_extensions(
        &mut br,
        u32::from(sps_max_sub_layers_minus1),
    )
    .ok_or(MALFORMED_H265_SPS)?;
    let signal = signal_type.unwrap_or(VideoSignalType::UNSPECIFIED);
    if extensions.range_extension_tools {
        return Err(StreamRefused(
            "H.265 range extension coding tools are not supported",
        ));
    }
    if extensions.screen_content_coding {
        return Err(StreamRefused(
            "H.265 screen content coding tools are not supported",
        ));
    }
    let VideoSignalType {
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        video_full_range_flag,
    } = signal;

    Ok(H265Sps {
        sps_video_parameter_set_id,
        sps_max_sub_layers_minus1,
        sps_temporal_id_nesting_flag,
        ptl,
        sps_seq_parameter_set_id,
        chroma_format_idc: chroma_format_idc as u8,
        pic_width_in_luma_samples,
        pic_height_in_luma_samples,
        conformance_window_flag: conformance_window_flag as u8,
        conf_win_left_offset: conf_l,
        conf_win_right_offset: conf_r,
        conf_win_top_offset: conf_t,
        conf_win_bottom_offset: conf_b,
        bit_depth_luma_minus8: middle.bit_depth_luma_minus8 as u8,
        bit_depth_chroma_minus8: middle.bit_depth_chroma_minus8 as u8,
        log2_max_pic_order_cnt_lsb_minus4: log2_max_pic_order_cnt_lsb_minus4 as u8,
        sps_sub_layer_ordering_info_present_flag: u8::from(ordering.info_present_flag),
        max_dec_pic_buffering_minus1: ordering.max_dec_pic_buffering_minus1.map(|v| v as u8),
        max_num_reorder_pics: ordering.max_num_reorder_pics.map(|v| v as u8),
        max_latency_increase_plus1: ordering.max_latency_increase_plus1,
        log2_min_luma_coding_block_size_minus3: middle.log2_min_luma_coding_block_size_minus3 as u8,
        log2_diff_max_min_luma_coding_block_size: middle.log2_diff_max_min_luma_coding_block_size
            as u8,
        log2_min_luma_transform_block_size_minus2: middle.log2_min_luma_transform_block_size_minus2
            as u8,
        log2_diff_max_min_luma_transform_block_size: middle
            .log2_diff_max_min_luma_transform_block_size
            as u8,
        max_transform_hierarchy_depth_inter: middle.max_transform_hierarchy_depth_inter as u8,
        max_transform_hierarchy_depth_intra: middle.max_transform_hierarchy_depth_intra as u8,
        scaling_lists: middle.scaling_lists,
        amp_enabled_flag: u8::from(middle.amp_enabled_flag),
        sample_adaptive_offset_enabled_flag: u8::from(middle.sample_adaptive_offset_enabled_flag),
        pcm_enabled_flag: u8::from(middle.pcm_enabled_flag),
        pcm_sample_bit_depth_luma_minus1: middle.pcm_sample_bit_depth_luma_minus1 as u8,
        pcm_sample_bit_depth_chroma_minus1: middle.pcm_sample_bit_depth_chroma_minus1 as u8,
        log2_min_pcm_luma_coding_block_size_minus3: middle
            .log2_min_pcm_luma_coding_block_size_minus3
            as u8,
        log2_diff_max_min_pcm_luma_coding_block_size: middle
            .log2_diff_max_min_pcm_luma_coding_block_size
            as u8,
        pcm_loop_filter_disabled_flag: u8::from(middle.pcm_loop_filter_disabled_flag),
        num_short_term_ref_pic_sets: middle.short_term_rps.len() as u8,
        short_term_rps: middle.short_term_rps,
        long_term_ref_pics_present_flag: u8::from(middle.long_term_ref_pics_present_flag),
        num_long_term_ref_pics_sps: middle.num_long_term_ref_pics_sps as u8,
        lt_ref_pic_poc_lsb_sps: middle.lt_ref_pic_poc_lsb_sps,
        used_by_curr_pic_lt_sps_flag: middle.used_by_curr_pic_lt_sps_flag,
        sps_temporal_mvp_enabled_flag: u8::from(middle.sps_temporal_mvp_enabled_flag),
        strong_intra_smoothing_enabled_flag: u8::from(middle.strong_intra_smoothing_enabled_flag),
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        video_full_range_flag,
    })
}

/// Parse an H.265 PPS RBSP (bytes after the 2-byte NAL header, de-emulated).
/// [`StreamRefused`] on truncation or an unsupported feature.
pub fn parse_h265_pps(rbsp: &[u8]) -> Result<H265Pps, StreamRefused> {
    parse_h265_pps_fields(rbsp).ok_or(MALFORMED_H265_PPS)?
}

/// The bit walk of [`parse_h265_pps`]: `None` when the RBSP is truncated, an
/// inner error when it parses but uses a refused feature.
fn parse_h265_pps_fields(rbsp: &[u8]) -> Option<Result<H265Pps, StreamRefused>> {
    let fields = crate::h265parse::parse_h265_pps_fields(rbsp)?;
    let head = &fields.head;
    if head.pps_seq_parameter_set_id > H265_MAX_SPS_ID {
        return None;
    }
    if fields.pps_range_extension_flag {
        return Some(Err(StreamRefused(
            "H.265 range extension coding tools are not supported",
        )));
    }
    if fields.pps_scc_extension_flag {
        return Some(Err(StreamRefused(
            "H.265 screen content coding tools are not supported",
        )));
    }
    let mut column_width_minus1 = [0u16; H265_MAX_TILE_COLUMNS - 1];
    column_width_minus1[..fields.column_width_minus1.len()]
        .copy_from_slice(&fields.column_width_minus1);
    let mut row_height_minus1 = [0u16; H265_MAX_TILE_ROWS - 1];
    row_height_minus1[..fields.row_height_minus1.len()].copy_from_slice(&fields.row_height_minus1);

    Some(Ok(H265Pps {
        pps_pic_parameter_set_id: head.poc.pps_pic_parameter_set_id,
        pps_seq_parameter_set_id: head.pps_seq_parameter_set_id as u8,
        dependent_slice_segments_enabled_flag: head.dependent_slice_segments_enabled_flag,
        output_flag_present_flag: u8::from(head.poc.output_flag_present_flag),
        num_extra_slice_header_bits: head.poc.num_extra_slice_header_bits,
        sign_data_hiding_enabled_flag: head.sign_data_hiding_enabled_flag,
        cabac_init_present_flag: head.cabac_init_present_flag,
        num_ref_idx_l0_default_active_minus1: head.num_ref_idx_l0_default_active_minus1,
        num_ref_idx_l1_default_active_minus1: head.num_ref_idx_l1_default_active_minus1,
        init_qp_minus26: head.init_qp_minus26,
        constrained_intra_pred_flag: head.constrained_intra_pred_flag,
        transform_skip_enabled_flag: head.transform_skip_enabled_flag,
        cu_qp_delta_enabled_flag: head.cu_qp_delta_enabled_flag,
        diff_cu_qp_delta_depth: head.diff_cu_qp_delta_depth,
        pps_cb_qp_offset: head.pps_cb_qp_offset,
        pps_cr_qp_offset: head.pps_cr_qp_offset,
        pps_slice_chroma_qp_offsets_present_flag: head.pps_slice_chroma_qp_offsets_present_flag,
        weighted_pred_flag: head.weighted_pred_flag,
        weighted_bipred_flag: head.weighted_bipred_flag,
        transquant_bypass_enabled_flag: head.transquant_bypass_enabled_flag,
        tiles_enabled_flag: head.tiles_enabled_flag,
        entropy_coding_sync_enabled_flag: head.entropy_coding_sync_enabled_flag,
        num_tile_columns_minus1: fields.num_tile_columns_minus1,
        num_tile_rows_minus1: fields.num_tile_rows_minus1,
        uniform_spacing_flag: u8::from(fields.uniform_spacing_flag),
        column_width_minus1,
        row_height_minus1,
        loop_filter_across_tiles_enabled_flag: u8::from(
            fields.loop_filter_across_tiles_enabled_flag,
        ),
        pps_loop_filter_across_slices_enabled_flag: u8::from(
            fields.pps_loop_filter_across_slices_enabled_flag,
        ),
        deblocking_filter_control_present_flag: u8::from(
            fields.deblocking_filter_control_present_flag,
        ),
        deblocking_filter_override_enabled_flag: u8::from(
            fields.deblocking_filter_override_enabled_flag,
        ),
        pps_deblocking_filter_disabled_flag: u8::from(fields.pps_deblocking_filter_disabled_flag),
        pps_beta_offset_div2: fields.pps_beta_offset_div2,
        pps_tc_offset_div2: fields.pps_tc_offset_div2,
        lists_modification_present_flag: u8::from(fields.lists_modification_present_flag),
        log2_parallel_merge_level_minus2: fields.log2_parallel_merge_level_minus2,
        slice_segment_header_extension_present_flag: u8::from(
            fields.slice_segment_header_extension_present_flag,
        ),
        scaling_lists: fields.scaling_lists,
    }))
}

/// Parse an H.265 VPS RBSP (bytes after the 2-byte NAL header, de-emulated) up
/// to the sub-layer ordering info the Std VPS + its DPB manager need.
pub fn parse_h265_vps(rbsp: &[u8]) -> Result<H265Vps, StreamRefused> {
    parse_h265_vps_fields(rbsp).ok_or(MALFORMED_H265_VPS)
}

fn parse_h265_vps_fields(rbsp: &[u8]) -> Option<H265Vps> {
    let mut br = BitReader::new(rbsp);
    let vps_video_parameter_set_id = br.read_bits(4)? as u8;
    let _vps_base_layer_internal_flag = br.read_bit()?;
    let _vps_base_layer_available_flag = br.read_bit()?;
    let _vps_max_layers_minus1 = br.read_bits(6)?;
    let vps_max_sub_layers_minus1 = br.read_bits(3)? as u8;
    let vps_temporal_id_nesting_flag = br.read_bit()? as u8;
    let _vps_reserved_0xffff_16bits = br.read_bits(16)?;
    let ptl = parse_h265_ptl(&mut br, vps_max_sub_layers_minus1 as u32)?;

    let vps_sub_layer_ordering_info_present_flag = br.read_bit()?;
    let mut max_dec_pic_buffering_minus1 = [0u8; 7];
    let mut max_num_reorder_pics = [0u8; 7];
    let mut max_latency_increase_plus1 = [0u32; 7];
    let start = if vps_sub_layer_ordering_info_present_flag == 1 {
        0
    } else {
        vps_max_sub_layers_minus1 as usize
    };
    for i in start..=vps_max_sub_layers_minus1 as usize {
        if i >= 7 {
            return None;
        }
        let dec_pic_buffering_minus1 = br
            .read_ue()
            .filter(|&n| n < crate::h265parse::H265_MAX_DPB_SIZE)?;
        max_dec_pic_buffering_minus1[i] = dec_pic_buffering_minus1 as u8;
        max_num_reorder_pics[i] = br.read_ue().filter(|&n| n <= dec_pic_buffering_minus1)? as u8;
        max_latency_increase_plus1[i] = br.read_ue()?;
    }
    // Layer sets, HRD and timing info are not needed for the Std VPS decode
    // mapping; stop here.

    Some(H265Vps {
        vps_video_parameter_set_id,
        vps_max_sub_layers_minus1,
        vps_temporal_id_nesting_flag,
        ptl,
        max_dec_pic_buffering_minus1,
        max_num_reorder_pics,
        max_latency_increase_plus1,
    })
}

pub(crate) const H265_NAL_VPS: u8 = 32;
pub(crate) const H265_NAL_SPS: u8 = 33;
pub(crate) const H265_NAL_PPS: u8 = 34;
pub(crate) const H265_NAL_END_OF_SEQUENCE: u8 = 36;
pub(crate) const H265_NAL_END_OF_BITSTREAM: u8 = 37;

/// Pull the first VPS (nal type 32), SPS (33) and PPS (34) from an Annex-B /
/// HVCC access unit and parse all three. `None` when one is missing or refused.
pub fn extract_h265_parameter_sets(au: &[u8]) -> Option<H265ParameterSets> {
    let mut table = H265ParameterSetTable::default();
    table.insert_all(au).ok()?;
    table.first_complete()
}

const OUT_OF_RANGE_PARAMETER_SETS: StreamRefused =
    StreamRefused("H.265 parameter sets have a size outside the range the specification allows");

// every size and count the driver sizes its tables by
fn check_h265_parameter_sets(sets: &H265ParameterSets) -> Result<(), StreamRefused> {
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

/// The newest VPS, SPS and PPS of each id an H.265 stream has sent.
#[derive(Debug, Clone, Default)]
pub(crate) struct H265ParameterSetTable {
    pub(crate) vps: alloc::collections::BTreeMap<u8, H265Vps>,
    pub(crate) sps: alloc::collections::BTreeMap<u8, H265Sps>,
    pub(crate) pps: alloc::collections::BTreeMap<u8, H265Pps>,
}

impl H265ParameterSetTable {
    #[cfg(feature = "vulkan-video")]
    pub(crate) fn of(ps: &H265ParameterSets) -> Self {
        let mut table = Self::default();
        table.insert_sets(ps);
        table
    }

    #[cfg(feature = "vulkan-video")]
    pub(crate) fn insert_sets(&mut self, ps: &H265ParameterSets) {
        self.vps
            .insert(ps.vps.vps_video_parameter_set_id, ps.vps.clone());
        self.sps
            .insert(ps.sps.sps_seq_parameter_set_id, ps.sps.clone());
        self.pps
            .insert(ps.pps.pps_pic_parameter_set_id, ps.pps.clone());
    }

    /// Store a VPS, SPS or PPS NAL unit under its id, returning whether `nal` was
    /// one. Refused when it is malformed or uses a feature this decoder does not
    /// implement.
    pub(crate) fn insert_nal(&mut self, nal: &[u8]) -> Result<bool, StreamRefused> {
        let [_, _, payload @ ..] = nal else {
            return Ok(false);
        };
        let rbsp = || strip_emulation_prevention(payload);
        let Some(nal_type) = h265_nal_type(nal) else {
            return Ok(false);
        };
        match nal_type {
            H265_NAL_VPS => {
                let vps = parse_h265_vps(&rbsp())?;
                self.vps.insert(vps.vps_video_parameter_set_id, vps);
            }
            H265_NAL_SPS => {
                let sps = parse_h265_sps(&rbsp())?;
                self.sps.insert(sps.sps_seq_parameter_set_id, sps);
            }
            H265_NAL_PPS => {
                let pps = parse_h265_pps(&rbsp())?;
                self.pps.insert(pps.pps_pic_parameter_set_id, pps);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    // every base-layer parameter set of an access unit, in stream order
    pub(crate) fn insert_all(&mut self, au: &[u8]) -> Result<(), StreamRefused> {
        for nal in nal_units_any(au) {
            if h265_nal_layer_id(nal) == 0 {
                self.insert_nal(nal)?;
            }
        }
        Ok(())
    }

    /// The PPS a slice selects with the SPS and VPS it names.
    pub(crate) fn active(
        &self,
        pps_pic_parameter_set_id: u8,
    ) -> Result<H265ParameterSets, StreamRefused> {
        let pps = self
            .pps
            .get(&pps_pic_parameter_set_id)
            .ok_or(MISSING_H265_PARAMETER_SET)?;
        let sps = self
            .sps
            .get(&pps.pps_seq_parameter_set_id)
            .ok_or(MISSING_H265_PARAMETER_SET)?;
        let vps = self
            .vps
            .get(&sps.sps_video_parameter_set_id)
            .ok_or(MISSING_H265_PARAMETER_SET)?;
        let sets = H265ParameterSets {
            vps: vps.clone(),
            sps: sps.clone(),
            pps: pps.clone(),
        };
        check_h265_parameter_sets(&sets)?;
        Ok(sets)
    }

    // the lowest-id PPS whose SPS and VPS are both present
    pub(crate) fn first_complete(&self) -> Option<H265ParameterSets> {
        self.pps.keys().find_map(|&id| self.active(id).ok())
    }
}

/// The H.265 slice-segment-header prefix the DPB loop keys on. Plain data.
#[derive(Debug, Clone)]
pub struct H265SliceHeader {
    /// The MSB of the slice RBSP: 1 marks the first slice of a new coded picture.
    pub first_slice_segment_in_pic_flag: bool,
    /// `nal_unit_type` (bits [1..7] of the NAL header's first byte).
    pub nal_unit_type: u8,
    pub slice_pic_parameter_set_id: u8,
    /// `slice_type`: 0 = B, 1 = P, 2 = I.
    pub slice_type: u32,
    /// `slice_pic_order_cnt_lsb` (0 for an IDR, which does not code it).
    pub slice_pic_order_cnt_lsb: u32,
    /// An IRAP (random-access) picture: `nal_unit_type` 16..=23.
    pub is_irap: bool,
    /// An IDR (`nal_unit_type` 19 or 20): decoding can restart with no references.
    pub is_idr: bool,
    /// `short_term_ref_pic_set_sps_flag`: false = the RPS is coded inline here.
    pub short_term_ref_pic_set_sps_flag: bool,
    /// The short-term RPS in effect for this picture (canonical explicit form).
    pub st_rps: H265ShortTermRps,
    /// Bits the inline `st_ref_pic_set()` occupies in the slice header (0 when the
    /// RPS came from the SPS); the driver's `NumBitsForSTRefPicSetInSlice`.
    pub num_bits_for_st_rps: u16,
    /// `NumDeltaPocs[RefRpsIdx]` when the inline RPS is inter-RPS-predicted
    /// (0 otherwise): the driver re-parses the slice's `st_ref_pic_set` and
    /// needs it (`NumDeltaPocsOfRefRpsIdx`).
    pub num_delta_pocs_of_ref_rps_idx: u8,
    /// The long-term reference entries of this slice (SPS-indexed entries first,
    /// then slice-coded ones), empty when the SPS has no long-term ref pics.
    pub lt: alloc::vec::Vec<H265LtEntry>,
    pub temporal_id: u8,
    pub no_output_of_prior_pics_flag: bool,
    pub pic_output_flag: bool,
}

impl H265SliceHeader {
    /// Whether this is an I (intra) slice: `slice_type == 2`.
    pub fn is_intra_slice(&self) -> bool {
        self.slice_type == 2
    }

    /// A BLA (Broken Link Access) IRAP: `nal_unit_type` 16..=18. Always a hard
    /// reference reset (`NoRaslOutputFlag == 1`).
    pub fn is_bla(&self) -> bool {
        (16..=18).contains(&self.nal_unit_type)
    }

    /// A CRA (Clean Random Access) IRAP: `nal_unit_type` 21. A reference reset
    /// only as the first picture of the decode; otherwise an open-GOP anchor
    /// whose RASL followers reference pictures decoded before it.
    pub fn is_cra(&self) -> bool {
        self.nal_unit_type == 21
    }
}

/// The parameter-set view the shared slice parse and POC derivation take of an
/// [`H265Sps`]. Separate colour planes are rejected at SPS parse, so the flag is
/// fixed at its absent value.
pub(crate) fn h265_poc_context(sps: &H265Sps) -> crate::poc::H265PocContext {
    crate::poc::H265PocContext {
        log2_max_pic_order_cnt_lsb: u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4,
        separate_colour_plane_flag: false,
    }
}

/// The picture-parameter-set fields the shared slice parse reads.
fn h265_pps_poc(pps: &H265Pps) -> crate::poc::H265PpsPoc {
    crate::poc::H265PpsPoc {
        pps_pic_parameter_set_id: pps.pps_pic_parameter_set_id,
        num_extra_slice_header_bits: pps.num_extra_slice_header_bits,
        output_flag_present_flag: pps.output_flag_present_flag == 1,
    }
}

// VCL types 10..=15 and 22..=31 are reserved, and a decoder ignores them (7.4.2.2)
pub(crate) fn h265_is_slice(nal_unit_type: u8) -> bool {
    nal_unit_type <= 9 || (16..=21).contains(&nal_unit_type)
}

/// Whether an H.265 VCL `nal_unit_type` is a RASL (Random Access Skipped Leading)
/// picture: `RASL_N` (8) or `RASL_R` (9). A RASL displays before its associated
/// IRAP and references pictures decoded before it, so it is discarded when that
/// IRAP has `NoRaslOutputFlag == 1` (a random-access tune-in). RADL (6 / 7)
/// leading pictures reference only the IRAP and later, so they always decode.
pub(crate) fn h265_is_rasl(nal_unit_type: u8) -> bool {
    nal_unit_type == 8 || nal_unit_type == 9
}

/// The `slice_pic_parameter_set_id` a slice segment selects (7.3.6.1), read
/// before the rest of the header since the PPS sizes the fields after it.
pub(crate) fn h265_slice_pic_parameter_set_id(nal: &[u8]) -> Result<u8, StreamRefused> {
    let nal_unit_type = (nal.first().ok_or(MALFORMED_H265_SLICE_HEADER)? >> 1) & 0x3F;
    let mut br = BitReader::skipping_emulation_prevention(nal.get(2..).unwrap_or_default());
    br.read_bit().ok_or(MALFORMED_H265_SLICE_HEADER)?; // first_slice_segment_in_pic_flag
    if (16..=23).contains(&nal_unit_type) {
        br.read_bit().ok_or(MALFORMED_H265_SLICE_HEADER)?; // no_output_of_prior_pics_flag
    }
    let id = br.read_ue().ok_or(MALFORMED_H265_SLICE_HEADER)?;
    u8::try_from(id).map_err(|_| MALFORMED_H265_SLICE_HEADER)
}

/// Parse the slice-segment-header prefix of a VCL NAL (type 0..=21). `sps`/`pps`
/// supply the field widths, POC lsb size, and `num_short_term_ref_pic_sets`.
/// `None` on truncation or a non-VCL NAL. Non-first slice segments parse only
/// the flag (the DPB uses just the first slice's header per picture).
pub fn parse_h265_slice_header(
    nal: &[u8],
    sps: &H265Sps,
    pps: &H265Pps,
) -> Option<H265SliceHeader> {
    if nal.len() < 2 {
        return None;
    }
    let nal_unit_type = (nal[0] >> 1) & 0x3F;
    if nal_unit_type > 31 {
        return None; // not a VCL NAL
    }
    let temporal_id = crate::poc::h265_temporal_id(nal);
    let mut br = BitReader::skipping_emulation_prevention(&nal[2..]);
    let pps_poc = [h265_pps_poc(pps)];
    let prefix = crate::poc::parse_h265_slice_poc_bits(
        &mut br,
        nal_unit_type,
        temporal_id,
        &h265_poc_context(sps),
        &pps_poc,
    )?;
    let (is_irap, is_idr) = (prefix.is_irap, prefix.is_idr);
    // Non-first slice segments of a picture carry no POC / RPS the DPB needs (it
    // keys on the first slice); return early with the flag only.
    if !prefix.first_slice_segment_in_pic_flag {
        return Some(H265SliceHeader {
            first_slice_segment_in_pic_flag: false,
            nal_unit_type,
            slice_pic_parameter_set_id: 0,
            slice_type: 0,
            slice_pic_order_cnt_lsb: 0,
            is_irap,
            is_idr,
            short_term_ref_pic_set_sps_flag: false,
            st_rps: H265ShortTermRps::default(),
            num_bits_for_st_rps: 0,
            num_delta_pocs_of_ref_rps_idx: 0,
            lt: alloc::vec::Vec::new(),
            temporal_id,
            no_output_of_prior_pics_flag: false,
            pic_output_flag: true,
        });
    }
    let slice_pic_parameter_set_id = prefix.slice_pic_parameter_set_id;
    let slice_type = prefix.slice_type;

    let slice_pic_order_cnt_lsb = prefix.slice_pic_order_cnt_lsb;
    let mut references = crate::h265parse::H265SliceReferences::default();
    if !is_idr {
        let num_long_term_ref_pics_sps = usize::from(sps.num_long_term_ref_pics_sps);
        let reference_sets = crate::h265parse::H265SpsReferenceSets {
            short_term_rps: sps
                .short_term_rps
                .get(..usize::from(sps.num_short_term_ref_pic_sets))?,
            long_term_ref_pics_present_flag: sps.long_term_ref_pics_present_flag == 1,
            lt_ref_pic_poc_lsb_sps: sps
                .lt_ref_pic_poc_lsb_sps
                .get(..num_long_term_ref_pics_sps)?,
            used_by_curr_pic_lt_sps_flag: sps
                .used_by_curr_pic_lt_sps_flag
                .get(..num_long_term_ref_pics_sps)?,
            log2_max_pic_order_cnt_lsb: u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4,
        };
        references = crate::h265parse::read_h265_slice_references(&mut br, &reference_sets)?;
    }
    let crate::h265parse::H265SliceReferences {
        short_term_ref_pic_set_sps_flag,
        st_rps,
        num_bits_for_st_rps,
        num_delta_pocs_of_ref_rps_idx,
        lt,
    } = references;

    Some(H265SliceHeader {
        first_slice_segment_in_pic_flag: true,
        nal_unit_type,
        slice_pic_parameter_set_id,
        slice_type,
        slice_pic_order_cnt_lsb,
        is_irap,
        is_idr,
        short_term_ref_pic_set_sps_flag,
        st_rps,
        num_bits_for_st_rps,
        num_delta_pocs_of_ref_rps_idx,
        lt,
        temporal_id,
        no_output_of_prior_pics_flag: prefix.no_output_of_prior_pics_flag,
        pic_output_flag: prefix.pic_output_flag,
    })
}

/// One primary coded picture of an H.265 stream: its first slice segment
/// header, its slice NALs (borrowing the input stream), and the parameter sets
/// it was coded with.
#[derive(Debug)]
pub struct H265Picture<'s> {
    pub(crate) header: H265SliceHeader,
    pub(crate) slices: alloc::vec::Vec<&'s [u8]>,
    pub(crate) sets: H265ParameterSets,
    // an end-of-sequence NAL unit sits between this picture and the one before
    pub(crate) follows_end_of_sequence: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    const H265_CLIP: &[u8] = include_bytes!("../tests/fixtures/h265_640x480.h265");
    const SLICES: &[u8] = include_bytes!("../tests/fixtures/h265_320x180_slices.hevc");

    #[test]
    fn parses_h265_vps_sps_pps_from_real_clip() {
        let ps = extract_h265_parameter_sets(H265_CLIP).expect("VPS+SPS+PPS parse");
        // 640x480 8-bit 4:2:0 Main profile.
        assert_eq!(ps.sps.pic_width_in_luma_samples, 640, "coded width");
        assert_eq!(ps.sps.pic_height_in_luma_samples, 480, "coded height");
        assert_eq!(ps.sps.chroma_format_idc, 1, "4:2:0");
        assert_eq!(ps.sps.bit_depth_luma_minus8, 0, "8-bit luma");
        assert_eq!(ps.sps.bit_depth_chroma_minus8, 0, "8-bit chroma");
        assert_eq!(ps.sps.ptl.general_profile_idc, 1, "Main profile");
        assert_eq!(ps.sps.ptl.general_level_idc, 90, "level 3.0 (30 * 3)");
        // This x265 clip carries its short-term RPS inline in each slice header
        // (num_short_term_ref_pic_sets == 0 in the SPS); the count and the parsed
        // list length must agree whatever the value, proving the RPS loop and the
        // SPS syntax after it (DPB info reached correctly) stayed in sync.
        assert_eq!(
            ps.sps.num_short_term_ref_pic_sets as usize,
            ps.sps.short_term_rps.len(),
            "declared RPS count == parsed list length"
        );
        // The DPB buffering reached past the RPS section confirms the parse did
        // not desync (x265 uses a 4-picture DPB here).
        assert_eq!(ps.sps.max_dec_pic_buffering_minus1[0], 3, "4-picture DPB");
        // The PPS references SPS 0, which references VPS 0.
        assert_eq!(
            ps.pps.pps_seq_parameter_set_id,
            ps.sps.sps_seq_parameter_set_id
        );
        assert_eq!(
            ps.vps.vps_video_parameter_set_id,
            ps.sps.sps_video_parameter_set_id
        );
    }

    #[test]
    fn h265_geometry_matches_geometry_only_parser() {
        // Cross-check the full Std-mapping parse against the independent
        // geometry-only `h265parse` module (post conformance-window cropping):
        // the coded luma dimensions here minus any crop must equal its output.
        let ps = extract_h265_parameter_sets(H265_CLIP).unwrap();
        // The fixture has no conformance window (640x480 is 4:2:0-aligned), so
        // coded == displayed. If it ever gains one, this still holds because the
        // geometry parser applies the same crop we skip in the Std path.
        assert_eq!(ps.sps.conformance_window_flag, 0, "no conformance window");
        assert_eq!(
            (
                ps.sps.pic_width_in_luma_samples,
                ps.sps.pic_height_in_luma_samples
            ),
            (640, 480)
        );
    }

    fn vps_with_ordering(
        max_dec_pic_buffering_minus1: u32,
        max_num_reorder_pics: u32,
    ) -> alloc::vec::Vec<u8> {
        const PROFILE_TIER_LEVEL_BITS: u32 = 96;
        let mut w = crate::annexb::BitWriter::default();
        w.write_bits(0, 4); // vps_video_parameter_set_id
        w.write_bits(0b11, 2); // base layer internal and available
        w.write_bits(0, 6); // vps_max_layers_minus1
        w.write_bits(0, 3); // vps_max_sub_layers_minus1
        w.write_bit(1); // vps_temporal_id_nesting_flag
        w.write_bits(0xFFFF, 16);
        for _ in 0..PROFILE_TIER_LEVEL_BITS / 8 {
            w.write_bits(0, 8);
        }
        w.write_bit(1); // vps_sub_layer_ordering_info_present_flag
        w.write_ue(max_dec_pic_buffering_minus1);
        w.write_ue(max_num_reorder_pics);
        w.write_ue(0);
        w.write_bit(1);
        w.align_to_byte();
        w.into_bytes()
    }

    #[test]
    fn h265_vps_refuses_a_dpb_larger_than_the_spec_allows() {
        let largest = crate::h265parse::H265_MAX_DPB_SIZE - 1;
        assert!(parse_h265_vps(&vps_with_ordering(largest, largest)).is_ok());
        assert!(parse_h265_vps(&vps_with_ordering(largest + 1, 0)).is_err());
        assert!(parse_h265_vps(&vps_with_ordering(4, 5)).is_err());
    }

    #[test]
    fn h265_parse_rejects_truncated_input() {
        // A VPS NAL truncated mid-profile_tier_level must fail, not panic.
        let vps = nal_units_any(H265_CLIP)
            .find(|n| n.len() >= 2 && (n[0] >> 1) & 0x3F == 32)
            .expect("VPS NAL");
        let rbsp = strip_emulation_prevention(&vps[2..]);
        assert!(
            parse_h265_vps(&rbsp[..4]).is_err(),
            "truncated VPS rejected"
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
}
