// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::caps::framerate_q16_from_fraction;
use g2g_core::{Colorimetry, G2gError, PixelAspect, PropKind, PropertySpec, VideoCodec};

use crate::access_unit::StartCodeRole;
use crate::annexb::{ceil_log2, h266_nal_type, strip_emulation_prevention, BitReader};
use crate::nalparse::{NalCodec, NalParse, SpsGeometry};
use crate::vui::VideoSignalType;

pub type H266Parse = NalParse<H266Codec>;

#[derive(Debug)]
pub struct H266Codec;

// H.266 Table 5
pub(crate) const LAST_VCL_NUT: u8 = 11;
pub(crate) const RADL_NUT: u8 = 2;
pub(crate) const RASL_NUT: u8 = 3;
pub(crate) const IDR_W_RADL: u8 = 7;
pub(crate) const IDR_N_LP: u8 = 8;
pub(crate) const CRA_NUT: u8 = 9;
pub(crate) const GDR_NUT: u8 = 10;
pub(crate) const OPI_NUT: u8 = 12;
pub(crate) const DCI_NUT: u8 = 13;
pub(crate) const VPS_NUT: u8 = 14;
pub(crate) const SPS_NUT: u8 = 15;
pub(crate) const PPS_NUT: u8 = 16;
const PREFIX_APS_NUT: u8 = 17;
pub(crate) const PH_NUT: u8 = 19;
pub(crate) const AUD_NUT: u8 = 20;
pub(crate) const EOS_NUT: u8 = 21;
const PREFIX_SEI_NUT: u8 = 23;
const RESERVED_NON_VCL_26: u8 = 26;
const UNSPECIFIED_28: u8 = 28;
const UNSPECIFIED_29: u8 = 29;

pub(crate) const NAL_HEADER_BYTES: usize = 2;

impl NalCodec for H266Codec {
    const CODEC: VideoCodec = VideoCodec::H266;
    const NAME: &'static str = "H.266 parser";
    const DESCRIPTION: &'static str =
        "Parses an H.266 Annex-B stream and refines caps from VPS/SPS/PPS";
    const PROPERTIES: &'static [PropertySpec] = &[PropertySpec::new(
        "config-interval",
        PropKind::Int,
        "VPS/SPS/PPS re-insertion interval in seconds (0 = off, -1 = every IRAP, N = every N s)",
    )
    .with_range("-1", "3600")
    .with_default("0")];
    const PARAM_SET_TYPES: &'static [u8] = &[VPS_NUT, SPS_NUT, PPS_NUT];
    const SPS_TYPE: u8 = SPS_NUT;

    fn nal_type(nal: &[u8]) -> Option<u8> {
        h266_nal_type(nal)
    }

    fn unit_role(unit: &[u8]) -> Option<StartCodeRole> {
        unit.get(NAL_HEADER_BYTES - 1)?;
        let Some(nal_type) = h266_nal_type(unit) else {
            return Some(StartCodeRole::Continues);
        };
        if nal_type <= LAST_VCL_NUT {
            // H.266 7.4.8: a slice carrying the picture header is the only slice of its picture
            let picture_header_in_slice_header = unit.get(NAL_HEADER_BYTES)? & 0x80 != 0;
            return Some(if picture_header_in_slice_header {
                StartCodeRole::Picture
            } else {
                StartCodeRole::PictureContinuation
            });
        }
        if nal_type == PH_NUT {
            return Some(StartCodeRole::PictureHeader);
        }
        // H.266 7.4.2.4.3: these open an access unit when they follow the last slice of a picture
        Some(match nal_type {
            OPI_NUT | DCI_NUT | VPS_NUT | SPS_NUT | PPS_NUT | PREFIX_APS_NUT | AUD_NUT
            | PREFIX_SEI_NUT | RESERVED_NON_VCL_26 | UNSPECIFIED_28 | UNSPECIFIED_29 => {
                StartCodeRole::Leads
            }
            _ => StartCodeRole::Continues,
        })
    }

    fn sps_info(nals: &[&[u8]]) -> Option<SpsGeometry> {
        nals.iter()
            .filter_map(|nal| sps_rbsp(nal))
            .find_map(|rbsp| parse_sps(&rbsp))
    }
}

pub(crate) fn sps_rbsp(nal: &[u8]) -> Option<Vec<u8>> {
    if h266_nal_type(nal)? != SPS_NUT {
        return None;
    }
    Some(strip_emulation_prevention(nal.get(NAL_HEADER_BYTES..)?))
}

// H.266 A.4.1
const MAX_SUBLAYERS_MINUS1: u32 = 6;
const MAX_BIT_DEPTH_MINUS8: u32 = 8;
const MAX_SUBPICTURES: u32 = 600;
const MAX_SUBPICTURE_ID_LENGTH_MINUS1: u32 = 15;
// gci_present_flag is followed by this many fixed constraint flags (7.3.3.2)
const GENERAL_CONSTRAINT_FLAG_BITS: usize = 71;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProfileTierLevel {
    pub profile_idc: u8,
    pub tier_flag: bool,
    pub level_idc: u8,
    // ptl_frame_only_constraint_flag through the aligned end of general_constraints_info, as coded
    pub constraint_bytes: Vec<u8>,
    // indexed by sub-layer, `None` where the level is not coded
    pub sublayer_level_idc: Vec<Option<u8>>,
    pub sub_profile_idc: Vec<u32>,
}

fn align_to_byte(br: &mut BitReader) -> Option<()> {
    while !br.bit_pos().is_multiple_of(8) {
        br.read_bit()?;
    }
    Some(())
}

// H.266 7.3.3.1 with profileTierPresentFlag 1, `br` byte aligned at its start over `rbsp`
fn read_profile_tier_level(
    br: &mut BitReader,
    rbsp: &[u8],
    max_sublayers_minus1: u32,
) -> Option<ProfileTierLevel> {
    let profile_idc = br.read_bits(7)? as u8;
    let tier_flag = br.read_bit()? == 1;
    let level_idc = br.read_bits(8)? as u8;
    let constraint_start = br.bit_pos() / 8;
    br.read_bits(2)?; // ptl_frame_only_constraint_flag, ptl_multilayer_enabled_flag
    if br.read_bit()? == 1 {
        br.skip_bits(GENERAL_CONSTRAINT_FLAG_BITS)?;
        let additional_bits = br.read_bits(8)?;
        br.skip_bits(additional_bits as usize)?;
    }
    align_to_byte(br)?;
    let constraint_bytes = rbsp.get(constraint_start..br.bit_pos() / 8)?.to_vec();
    let mut level_present = Vec::new();
    for _ in 0..max_sublayers_minus1 {
        level_present.push(br.read_bit()? == 1);
    }
    // read from the highest sub-layer down
    level_present.reverse();
    align_to_byte(br)?;
    let mut sublayer_level_idc = alloc::vec![None; max_sublayers_minus1 as usize];
    for sublayer in (0..max_sublayers_minus1 as usize).rev() {
        if level_present[sublayer] {
            sublayer_level_idc[sublayer] = Some(br.read_bits(8)? as u8);
        }
    }
    let num_sub_profiles = br.read_bits(8)?;
    let sub_profile_idc = (0..num_sub_profiles)
        .map(|_| br.read_bits(32))
        .collect::<Option<Vec<_>>>()?;
    Some(ProfileTierLevel {
        profile_idc,
        tier_flag,
        level_idc,
        constraint_bytes,
        sublayer_level_idc,
        sub_profile_idc,
    })
}

// the SPS fields through sps_bitdepth_minus8 (7.3.2.4), as coded
#[derive(Debug, Clone)]
pub(crate) struct H266SpsHead {
    pub video_parameter_set_id: u32,
    pub max_sublayers_minus1: u32,
    pub chroma_format_idc: u32,
    pub log2_ctu_size: u32,
    // `None` when sps_ptl_dpb_hrd_params_present_flag is 0
    pub profile_tier_level: Option<ProfileTierLevel>,
    pub pic_width_max: u32,
    pub pic_height_max: u32,
    // left, right, top and bottom, in chroma samples
    pub conformance_window: [u32; 4],
    pub bit_depth_minus8: u32,
}

// takes the RBSP after the NAL header and returns the reader after sps_bitdepth_minus8
pub(crate) fn parse_h266_sps_head(rbsp: &[u8]) -> Option<(H266SpsHead, BitReader<'_>)> {
    let mut br = BitReader::new(rbsp);
    br.read_bits(4)?; // sps_seq_parameter_set_id
    let video_parameter_set_id = br.read_bits(4)?;
    let max_sublayers_minus1 = br
        .read_bits(3)
        .filter(|&minus1| minus1 <= MAX_SUBLAYERS_MINUS1)?;
    let chroma_format_idc = br.read_bits(2)?;
    let log2_ctu_size = br.read_bits(2)? + 5;
    let profile_tier_level = if br.read_bit()? == 1 {
        Some(read_profile_tier_level(
            &mut br,
            rbsp,
            max_sublayers_minus1,
        )?)
    } else {
        None
    };
    br.read_bit()?; // sps_gdr_enabled_flag
    let resolution_change_allowed = br.read_bit()? == 1 && br.read_bit()? == 1;
    let pic_width_max = br.read_ue().filter(|&width| width > 0)?;
    let pic_height_max = br.read_ue().filter(|&height| height > 0)?;
    let conformance_window = if br.read_bit()? == 1 {
        [br.read_ue()?, br.read_ue()?, br.read_ue()?, br.read_ue()?]
    } else {
        [0; 4]
    };
    let subpictures_present = br.read_bit()? == 1;
    if subpictures_present && resolution_change_allowed {
        return None;
    }
    if subpictures_present {
        skip_subpicture_info(&mut br, log2_ctu_size, pic_width_max, pic_height_max)?;
    }
    let bit_depth_minus8 = br
        .read_ue()
        .filter(|&minus8| minus8 <= MAX_BIT_DEPTH_MINUS8)?;
    let head = H266SpsHead {
        video_parameter_set_id,
        max_sublayers_minus1,
        chroma_format_idc,
        log2_ctu_size,
        profile_tier_level,
        pic_width_max,
        pic_height_max,
        conformance_window,
        bit_depth_minus8,
    };
    Some((head, br))
}

// from sps_num_subpics_minus1 through sps_subpic_id[]
fn skip_subpicture_info(
    br: &mut BitReader,
    log2_ctu_size: u32,
    pic_width_max: u32,
    pic_height_max: u32,
) -> Option<()> {
    let num_subpics_minus1 = br.read_ue().filter(|&minus1| minus1 < MAX_SUBPICTURES)?;
    let (mut independent, mut same_size) = (true, false);
    if num_subpics_minus1 > 0 {
        independent = br.read_bit()? == 1;
        same_size = br.read_bit()? == 1;
    }
    let ctu_size = 1u32 << log2_ctu_size;
    let ctus = |samples: u32| samples.div_ceil(ctu_size);
    let width_bits = ceil_log2(ctus(pic_width_max)) as usize;
    let height_bits = ceil_log2(ctus(pic_height_max)) as usize;
    let wide = pic_width_max > ctu_size;
    let tall = pic_height_max > ctu_size;
    for subpicture in 0..=num_subpics_minus1 {
        if num_subpics_minus1 == 0 {
            break;
        }
        if !same_size || subpicture == 0 {
            let not_first = subpicture > 0;
            let not_last = subpicture < num_subpics_minus1;
            if not_first && wide {
                br.skip_bits(width_bits)?;
            }
            if not_first && tall {
                br.skip_bits(height_bits)?;
            }
            if not_last && wide {
                br.skip_bits(width_bits)?;
            }
            if not_last && tall {
                br.skip_bits(height_bits)?;
            }
        }
        if !independent {
            br.read_bits(2)?;
        }
    }
    let id_length = br
        .read_ue()
        .filter(|&minus1| minus1 <= MAX_SUBPICTURE_ID_LENGTH_MINUS1)?
        + 1;
    // sps_subpic_id_mapping_explicitly_signalled_flag, then sps_subpic_id_mapping_present_flag
    if br.read_bit()? == 1 && br.read_bit()? == 1 {
        br.skip_bits((num_subpics_minus1 as usize + 1) * id_length as usize)?;
    }
    Some(())
}

// SubWidthC and SubHeightC (H.266 Table 2)
pub(crate) fn chroma_subsampling(chroma_format_idc: u32) -> (u32, u32) {
    match chroma_format_idc {
        1 => (2, 2),
        2 => (2, 1),
        _ => (1, 1),
    }
}

fn parse_sps(rbsp: &[u8]) -> Option<SpsGeometry> {
    let (head, mut br) = parse_h266_sps_head(rbsp)?;
    let (sub_width, sub_height) = chroma_subsampling(head.chroma_format_idc);
    let [left, right, top, bottom] = head.conformance_window;
    let width = head
        .pic_width_max
        .checked_sub(left.saturating_add(right).saturating_mul(sub_width))
        .filter(|width| *width > 0)?;
    let height = head
        .pic_height_max
        .checked_sub(top.saturating_add(bottom).saturating_mul(sub_height))
        .filter(|height| *height > 0)?;
    let mut tail = SpsTail::default();
    // past the head the walk is best effort, a stream it cannot cross keeps its geometry
    let _ = read_sps_tail(&mut br, &head, &mut tail);
    let reorder = tail.max_num_reorder_pics;
    Some(SpsGeometry {
        width,
        height,
        framerate: tail.framerate,
        colorimetry: tail.colorimetry,
        pixel_aspect: tail.pixel_aspect,
        pic_timing: None,
        // dpb_max_num_reorder_pics 0 forbids reordering outright (H.266 7.4.3.4)
        presents_in_decode_order: reorder == Some(0),
        poc: tail.poc,
        declared_reorder_frames: reorder.and_then(|pics| u8::try_from(pics).ok()),
    })
}

#[derive(Debug, Default)]
struct SpsTail {
    framerate: Option<u32>,
    colorimetry: Colorimetry,
    pixel_aspect: PixelAspect,
    max_num_reorder_pics: Option<u32>,
    poc: Option<crate::poc::SpsPocParams>,
}

// the most each list may hold (H.266 7.4.3.4)
const MAX_REFERENCE_ENTRIES: u32 = 29;
const MAX_REFERENCE_PICTURE_LISTS: u32 = 64;
const MAX_HRD_CPB_COUNT_MINUS1: u32 = 31;
const MAX_ELEMENTAL_DURATION_MINUS1: u32 = 2047;
const MAX_VIRTUAL_BOUNDARIES: u32 = 3;
const MAX_LOG2_MAX_PIC_ORDER_CNT_LSB_MINUS4: u32 = 12;
const MAX_QP_TABLE_START_MINUS26: i32 = 36;
const MAX_MERGE_CANDIDATES: u32 = 6;

// the SPS flags the walk from sps_bitdepth_minus8 to the VUI branches on
#[derive(Debug, Default, Clone, Copy)]
struct ReferenceListFlags {
    long_term_ref_pics: bool,
    inter_layer_prediction: bool,
    weighted_prediction: bool,
    log2_max_pic_order_cnt_lsb: u32,
}

// H.266 7.3.2.4 from sps_entropy_coding_sync_enabled_flag to the VUI
fn read_sps_tail(br: &mut BitReader, head: &H266SpsHead, tail: &mut SpsTail) -> Option<()> {
    let chroma = head.chroma_format_idc;
    br.read_bits(2)?; // sps_entropy_coding_sync_enabled_flag, sps_entry_point_offsets_present_flag
    let log2_max_pic_order_cnt_lsb = br
        .read_bits(4)
        .filter(|&minus4| minus4 <= MAX_LOG2_MAX_PIC_ORDER_CNT_LSB_MINUS4)?
        + 4;
    let poc_msb_cycle_length = if br.read_bit()? == 1 {
        let minus1 = br
            .read_ue()
            .filter(|&minus1| minus1 < 32 - log2_max_pic_order_cnt_lsb)?;
        Some(minus1 + 1)
    } else {
        None
    };
    let mut num_extra_ph_bits = 0;
    for _ in 0..br.read_bits(2)? * 8 {
        num_extra_ph_bits += br.read_bit()?;
    }
    let num_extra_sh_bytes = br.read_bits(2)?;
    br.skip_bits(num_extra_sh_bytes as usize * 8)?;
    tail.poc = Some(crate::poc::SpsPocParams {
        log2_max_pic_order_cnt_lsb,
        num_extra_ph_bits,
        poc_msb_cycle_length,
        ..crate::poc::SpsPocParams::default()
    });
    let ptl_dpb_hrd = head.profile_tier_level.is_some();
    let max_sublayers_minus1 = head.max_sublayers_minus1;
    if ptl_dpb_hrd {
        let sublayer_dpb_params = max_sublayers_minus1 > 0 && br.read_bit()? == 1;
        let first = if sublayer_dpb_params {
            0
        } else {
            max_sublayers_minus1
        };
        for _ in first..=max_sublayers_minus1 {
            br.read_ue()?; // dpb_max_dec_pic_buffering_minus1
            tail.max_num_reorder_pics = Some(br.read_ue()?);
            br.read_ue()?; // dpb_max_latency_increase_plus1
        }
    }
    let log2_ctu_size = head.log2_ctu_size;
    let log2_min_cb_size = br.read_ue().filter(|&minus2| minus2 <= 4)? + 2;
    if log2_min_cb_size > log2_ctu_size {
        return None;
    }
    br.read_bit()?; // sps_partition_constraints_override_enabled_flag
    br.read_ue()?; // sps_log2_diff_min_qt_min_cb_intra_slice_luma
    if br.read_ue()? != 0 {
        br.read_ue()?; // sps_log2_diff_max_bt_min_qt_intra_slice_luma
        br.read_ue()?; // sps_log2_diff_max_tt_min_qt_intra_slice_luma
    }
    let dual_tree = chroma != 0 && br.read_bit()? == 1;
    if dual_tree {
        br.read_ue()?; // sps_log2_diff_min_qt_min_cb_intra_slice_chroma
        if br.read_ue()? != 0 {
            br.read_ue()?;
            br.read_ue()?;
        }
    }
    br.read_ue()?; // sps_log2_diff_min_qt_min_cb_inter_slice
    if br.read_ue()? != 0 {
        br.read_ue()?;
        br.read_ue()?;
    }
    let luma_transform_64 = log2_ctu_size > 5 && br.read_bit()? == 1;
    let transform_skip = br.read_bit()? == 1;
    if transform_skip {
        br.read_ue()?; // sps_log2_transform_skip_max_size_minus2
        br.read_bit()?; // sps_bdpcm_enabled_flag
    }
    if br.read_bit()? == 1 {
        br.read_bits(2)?; // sps_explicit_mts_intra_enabled_flag, sps_explicit_mts_inter_enabled_flag
    }
    let lfnst = br.read_bit()? == 1;
    if chroma != 0 {
        skip_chroma_qp_tables(br, head.bit_depth_minus8)?;
    }
    br.read_bit()?; // sps_sao_enabled_flag
    if br.read_bit()? == 1 && chroma != 0 {
        br.read_bit()?; // sps_ccalf_enabled_flag
    }
    br.read_bit()?; // sps_lmcs_enabled_flag
    let weighted_pred = br.read_bit()? == 1;
    let weighted_bipred = br.read_bit()? == 1;
    let long_term_ref_pics = br.read_bit()? == 1;
    let inter_layer_prediction = head.video_parameter_set_id > 0 && br.read_bit()? == 1;
    br.read_bit()?; // sps_idr_rpl_present_flag
    let rpl1_same_as_rpl0 = br.read_bit()? == 1;
    let flags = ReferenceListFlags {
        long_term_ref_pics,
        inter_layer_prediction,
        weighted_prediction: weighted_pred || weighted_bipred,
        log2_max_pic_order_cnt_lsb,
    };
    let lists = if rpl1_same_as_rpl0 { 1 } else { 2 };
    for _ in 0..lists {
        let num_ref_pic_lists = br
            .read_ue()
            .filter(|&count| count <= MAX_REFERENCE_PICTURE_LISTS)?;
        for _ in 0..num_ref_pic_lists {
            skip_ref_pic_list_struct(br, flags)?;
        }
    }
    br.read_bit()?; // sps_ref_wraparound_enabled_flag
    if br.read_bit()? == 1 {
        br.read_bit()?; // sps_sbtmvp_enabled_flag
    }
    let amvr = br.read_bit()? == 1;
    if br.read_bit()? == 1 {
        br.read_bit()?; // sps_bdof_control_present_in_ph_flag
    }
    br.read_bit()?; // sps_smvd_enabled_flag
    if br.read_bit()? == 1 {
        br.read_bit()?; // sps_dmvr_control_present_in_ph_flag
    }
    if br.read_bit()? == 1 {
        br.read_bit()?; // sps_mmvd_fullpel_only_enabled_flag
    }
    let max_merge_candidates = MAX_MERGE_CANDIDATES.checked_sub(br.read_ue()?)?;
    br.read_bit()?; // sps_sbt_enabled_flag
    if br.read_bit()? == 1 {
        br.read_ue()?; // sps_five_minus_max_num_subblock_merge_cand
        br.read_bit()?; // sps_6param_affine_enabled_flag
        if amvr {
            br.read_bit()?; // sps_affine_amvr_enabled_flag
        }
        if br.read_bit()? == 1 {
            br.read_bit()?; // sps_prof_control_present_in_ph_flag
        }
    }
    br.read_bits(2)?; // sps_bcw_enabled_flag, sps_ciip_enabled_flag
    if max_merge_candidates >= 2 && br.read_bit()? == 1 && max_merge_candidates >= 3 {
        br.read_ue()?; // sps_max_num_merge_cand_minus_max_num_gpm_cand
    }
    br.read_ue()?; // sps_log2_parallel_merge_level_minus2
    br.read_bits(3)?; // sps_isp_enabled_flag, sps_mrl_enabled_flag, sps_mip_enabled_flag
    if chroma != 0 {
        br.read_bit()?; // sps_cclm_enabled_flag
    }
    if chroma == 1 {
        br.read_bits(2)?; // sps_chroma_horizontal_collocated_flag, sps_chroma_vertical_collocated_flag
    }
    let palette = br.read_bit()? == 1;
    let act = chroma == 3 && !luma_transform_64 && br.read_bit()? == 1;
    if transform_skip || palette {
        br.read_ue()?; // sps_min_qp_prime_ts
    }
    if br.read_bit()? == 1 {
        br.read_ue()?; // sps_six_minus_max_num_ibc_merge_cand
    }
    if br.read_bit()? == 1 {
        let intervals = br.read_bits(2)? + 1;
        br.read_se()?; // sps_ladf_lowest_interval_qp_offset
        for _ in 0..intervals {
            br.read_se()?;
            br.read_ue()?;
        }
    }
    let explicit_scaling_list = br.read_bit()? == 1;
    if lfnst && explicit_scaling_list {
        br.read_bit()?; // sps_scaling_matrix_for_lfnst_disabled_flag
    }
    if act && explicit_scaling_list && br.read_bit()? == 1 {
        br.read_bit()?; // sps_scaling_matrix_designated_colour_space_flag
    }
    br.read_bits(2)?; // sps_dep_quant_enabled_flag, sps_sign_data_hiding_enabled_flag
    if br.read_bit()? == 1 && br.read_bit()? == 1 {
        for _ in 0..2 {
            let boundaries = br
                .read_ue()
                .filter(|&count| count <= MAX_VIRTUAL_BOUNDARIES)?;
            for _ in 0..boundaries {
                br.read_ue()?;
            }
        }
    }
    if ptl_dpb_hrd && br.read_bit()? == 1 {
        tail.framerate = read_timing_hrd(br, max_sublayers_minus1);
    }
    br.read_bit()?; // sps_field_seq_flag
    if br.read_bit()? == 1 {
        br.read_ue()?; // sps_vui_payload_size_minus1
        align_to_byte(br)?;
        read_vui(br, tail)?;
    }
    Some(())
}

// H.266 7.3.2.4, the chroma QP mapping tables
fn skip_chroma_qp_tables(br: &mut BitReader, bit_depth_minus8: u32) -> Option<()> {
    let joint_cbcr = br.read_bit()? == 1;
    let same_table = br.read_bit()? == 1;
    let tables = match (same_table, joint_cbcr) {
        (true, _) => 1,
        (false, true) => 3,
        (false, false) => 2,
    };
    let qp_bit_depth_offset = 6 * bit_depth_minus8 as i32;
    for _ in 0..tables {
        let start_minus26 = br.read_se().filter(|start| {
            (-26 - qp_bit_depth_offset..=MAX_QP_TABLE_START_MINUS26).contains(start)
        })?;
        let points_minus1 = br.read_ue()?;
        if points_minus1 as i64 > i64::from(MAX_QP_TABLE_START_MINUS26 - start_minus26) {
            return None;
        }
        for _ in 0..=points_minus1 {
            br.read_ue()?; // sps_delta_qp_in_val_minus1
            br.read_ue()?; // sps_delta_qp_diff_val
        }
    }
    Some(())
}

// H.266 7.3.10, one ref_pic_list_struct coded in the SPS
fn skip_ref_pic_list_struct(br: &mut BitReader, flags: ReferenceListFlags) -> Option<()> {
    let entries = br
        .read_ue()
        .filter(|&count| count <= MAX_REFERENCE_ENTRIES)?;
    let long_term_in_header = flags.long_term_ref_pics && entries > 0 && br.read_bit()? == 1;
    for entry in 0..entries {
        let inter_layer = flags.inter_layer_prediction && br.read_bit()? == 1;
        if inter_layer {
            br.read_ue()?; // ilrp_idx
            continue;
        }
        let short_term = !flags.long_term_ref_pics || br.read_bit()? == 1;
        if short_term {
            let abs_delta = br.read_ue()?;
            let coded_delta_is_minus1 = !flags.weighted_prediction || entry == 0;
            if abs_delta > 0 || coded_delta_is_minus1 {
                br.read_bit()?; // strp_entry_sign_flag
            }
        } else if !long_term_in_header {
            br.skip_bits(flags.log2_max_pic_order_cnt_lsb as usize)?;
        }
    }
    Some(())
}

// general_timing_hrd_parameters and ols_timing_hrd_parameters (7.3.5), returning the picture rate as Q16
fn read_timing_hrd(br: &mut BitReader, max_sublayers_minus1: u32) -> Option<u32> {
    let num_units_in_tick = br.read_bits(32)?;
    let time_scale = br.read_bits(32)?;
    let nal_hrd = br.read_bit()? == 1;
    let vcl_hrd = br.read_bit()? == 1;
    let mut decoding_unit_hrd = false;
    let mut cpb_count_minus1 = 0;
    if nal_hrd || vcl_hrd {
        br.read_bit()?; // general_same_pic_timing_in_all_ols_flag
        decoding_unit_hrd = br.read_bit()? == 1;
        if decoding_unit_hrd {
            br.read_bits(8)?; // tick_divisor_minus2
        }
        br.read_bits(8)?; // bit_rate_scale, cpb_size_scale
        if decoding_unit_hrd {
            br.read_bits(4)?; // cpb_size_du_scale
        }
        cpb_count_minus1 = br
            .read_ue()
            .filter(|&minus1| minus1 <= MAX_HRD_CPB_COUNT_MINUS1)?;
    }
    let clock_tick_rate =
        framerate_q16_from_fraction(time_scale, num_units_in_tick).filter(|&q16| q16 > 0);
    let sublayer_cpb_params = max_sublayers_minus1 > 0 && br.read_bit()? == 1;
    let first = if sublayer_cpb_params {
        0
    } else {
        max_sublayers_minus1
    };
    let mut elemental_duration = None;
    for _ in first..=max_sublayers_minus1 {
        let fixed_general = br.read_bit()? == 1;
        let fixed_within_sequence = fixed_general || br.read_bit()? == 1;
        elemental_duration = if fixed_within_sequence {
            let minus1 = br
                .read_ue()
                .filter(|&minus1| minus1 <= MAX_ELEMENTAL_DURATION_MINUS1)?;
            Some(minus1 + 1)
        } else {
            if (nal_hrd || vcl_hrd) && cpb_count_minus1 == 0 {
                br.read_bit()?; // low_delay_hrd_flag
            }
            None
        };
        for _ in 0..u32::from(nal_hrd) + u32::from(vcl_hrd) {
            for _ in 0..=cpb_count_minus1 {
                br.read_ue()?; // bit_rate_value_minus1
                br.read_ue()?; // cpb_size_value_minus1
                if decoding_unit_hrd {
                    br.read_ue()?;
                    br.read_ue()?;
                }
                br.read_bit()?; // cbr_flag
            }
        }
    }
    // a fixed picture rate spans elemental_duration_in_tc_minus1 + 1 clock ticks (C.1)
    match elemental_duration {
        Some(ticks) => {
            framerate_q16_from_fraction(time_scale, num_units_in_tick.checked_mul(ticks)?)
                .filter(|&q16| q16 > 0)
        }
        None => clock_tick_rate,
    }
}

// vui_parameters (H.274 7.2 as H.266 references it) up to the colour description
fn read_vui(br: &mut BitReader, tail: &mut SpsTail) -> Option<()> {
    // vui_progressive_source_flag, vui_interlaced_source_flag, vui_non_packed_constraint_flag, vui_non_projected_constraint_flag
    br.read_bits(4)?;
    if br.read_bit()? == 1 {
        br.read_bit()?; // vui_aspect_ratio_constant_flag
        tail.pixel_aspect = crate::vui::read_sample_aspect(br)?;
    }
    if br.read_bit()? == 1 {
        br.read_bit()?; // vui_overscan_appropriate_flag
    }
    if br.read_bit()? == 1 {
        let color_primaries = br.read_bits(8)? as u8;
        let transfer_characteristics = br.read_bits(8)? as u8;
        let matrix_coefficients = br.read_bits(8)? as u8;
        let video_full_range_flag = br.read_bit()? == 1;
        tail.colorimetry = VideoSignalType {
            color_primaries,
            transfer_characteristics,
            matrix_coefficients,
            video_full_range_flag,
        }
        .colorimetry();
    }
    Some(())
}

// the parameter sets a vvcC carries, the VPS first when the stream has one
pub(crate) fn parameter_sets<'a>(nalus: &[&'a [u8]]) -> Result<Vec<&'a [u8]>, G2gError> {
    let find = |nal_type| {
        nalus
            .iter()
            .copied()
            .find(|nal| h266_nal_type(nal) == Some(nal_type))
    };
    let sps = find(SPS_NUT).ok_or(G2gError::CapsMismatch)?;
    let pps = find(PPS_NUT).ok_or(G2gError::CapsMismatch)?;
    #[cfg(feature = "std")]
    if vvcc_sps_head(sps).is_none() {
        return Err(G2gError::CapsMismatch);
    }
    Ok(find(VPS_NUT).into_iter().chain([sps, pps]).collect())
}

// ISO/IEC 14496-15 11.2.4.2 stores the picture size in 16 bits and the bit depth in 3
#[cfg(feature = "std")]
const MAX_VVCC_BIT_DEPTH_MINUS8: u32 = 7;
#[cfg(feature = "std")]
const MAX_VVCC_CONSTRAINT_BYTES: usize = 0x3F;

#[cfg(feature = "std")]
fn vvcc_sps_head(sps: &[u8]) -> Option<H266SpsHead> {
    let rbsp = sps_rbsp(sps)?;
    let (head, _) = parse_h266_sps_head(&rbsp)?;
    let describable = u16::try_from(head.pic_width_max).is_ok()
        && u16::try_from(head.pic_height_max).is_ok()
        && head.bit_depth_minus8 <= MAX_VVCC_BIT_DEPTH_MINUS8
        && head
            .profile_tier_level
            .as_ref()
            .is_none_or(|ptl| ptl.constraint_bytes.len() <= MAX_VVCC_CONSTRAINT_BYTES);
    describable.then_some(head)
}

// reserved bits of the first vvcC byte, then lengthSizeMinusOne 3 for four-byte lengths
#[cfg(feature = "std")]
const VVCC_FIRST_BYTE: u8 = 0xF8 | (3 << 1);
#[cfg(feature = "std")]
const VVCC_BIT_DEPTH_RESERVED_BITS: u8 = 0x1F;
#[cfg(feature = "std")]
const VVCC_ARRAY_COMPLETE: u8 = 0x80;

// the VvcDecoderConfigurationRecord (ISO/IEC 14496-15 11.2.4.2) over parameter sets `parameter_sets` accepted
#[cfg(feature = "std")]
pub(crate) fn vvcc_record(param_sets: &[&[u8]]) -> Vec<u8> {
    let sps = param_sets
        .iter()
        .find(|nal| h266_nal_type(nal) == Some(SPS_NUT))
        .expect("parameter_sets keeps an SPS");
    let head = vvcc_sps_head(sps).expect("parameter_sets refuses an SPS vvcC cannot describe");
    let mut record = Vec::new();
    record.push(VVCC_FIRST_BYTE | u8::from(head.profile_tier_level.is_some()));
    if let Some(ptl) = &head.profile_tier_level {
        let num_sublayers = head.max_sublayers_minus1 as u16 + 1;
        // ols_idx 0, then constant_frame_rate 0 for a rate the record does not promise
        record.extend_from_slice(
            &((num_sublayers << 4) | head.chroma_format_idc as u16).to_be_bytes(),
        );
        record.push(((head.bit_depth_minus8 as u8) << 5) | VVCC_BIT_DEPTH_RESERVED_BITS);
        record.push(ptl.constraint_bytes.len() as u8);
        record.push((ptl.profile_idc << 1) | u8::from(ptl.tier_flag));
        record.push(ptl.level_idc);
        record.extend_from_slice(&ptl.constraint_bytes);
        if num_sublayers > 1 {
            // one flag per sub-layer from the highest down, zero padded to the byte
            let flags = ptl
                .sublayer_level_idc
                .iter()
                .rev()
                .enumerate()
                .filter(|(_, level)| level.is_some())
                .fold(0u8, |flags, (bit, _)| flags | (0x80 >> bit));
            record.push(flags);
        }
        record.extend(ptl.sublayer_level_idc.iter().rev().flatten());
        record.push(ptl.sub_profile_idc.len() as u8);
        for sub_profile in &ptl.sub_profile_idc {
            record.extend_from_slice(&sub_profile.to_be_bytes());
        }
        record.extend_from_slice(&(head.pic_width_max as u16).to_be_bytes());
        record.extend_from_slice(&(head.pic_height_max as u16).to_be_bytes());
        // avg_frame_rate 0 is unspecified
        record.extend_from_slice(&0u16.to_be_bytes());
    }
    record.push(param_sets.len() as u8);
    for nal in param_sets {
        let nal_type = h266_nal_type(nal).expect("parameter_sets keeps typed NAL units");
        record.push(VVCC_ARRAY_COMPLETE | nal_type);
        record.extend_from_slice(&1u16.to_be_bytes());
        record.extend_from_slice(&(nal.len() as u16).to_be_bytes());
        record.extend_from_slice(nal);
    }
    record
}

#[cfg(fuzzing)]
pub fn fuzz_parse(data: &[u8]) {
    let _ = H266Codec::extract_sps_info(data);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access_unit::access_unit_starts;

    const TRAIL_NUT: u8 = 0;

    fn nal_unit(nal_type: u8) -> Vec<u8> {
        // layer 0, then the type and temporal id 0, then a payload without a picture header flag
        Vec::from([0, 0, 0, 1, 0, nal_type << 3 | 1, 0x40])
    }

    #[test]
    fn a_picture_header_nal_opens_the_picture_of_the_slices_behind_it() {
        let slices = [TRAIL_NUT, TRAIL_NUT];
        let pictures: [&[u8]; 6] = [
            &[SPS_NUT, PPS_NUT, PH_NUT],
            &[PH_NUT],
            &[PREFIX_APS_NUT, PH_NUT],
            &[PH_NUT, PREFIX_APS_NUT],
            &[AUD_NUT, PPS_NUT, PH_NUT, PREFIX_SEI_NUT],
            &[PH_NUT],
        ];
        let mut stream = Vec::new();
        let mut expected = Vec::new();
        for leading in pictures {
            expected.push(stream.len());
            stream.extend(leading.iter().chain(&slices).flat_map(|&nal| nal_unit(nal)));
        }
        let starts = access_unit_starts(&stream, true, H266Codec::unit_role);
        assert_eq!(starts, expected);
    }

    #[test]
    fn parameters_between_two_slices_open_no_picture() {
        let nals = [PH_NUT, TRAIL_NUT, PREFIX_APS_NUT, TRAIL_NUT];
        let stream: Vec<u8> = nals.into_iter().flat_map(nal_unit).collect();
        let starts = access_unit_starts(&stream, true, H266Codec::unit_role);
        assert_eq!(starts, [0]);
    }
}
