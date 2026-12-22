// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::annexb::{h265_nal_type, nal_units_any};
use crate::h265parametersets::{
    h265_is_slice, h265_nal_layer_id, h265_slice_pic_parameter_set_id, parse_h265_slice_header,
    H265ParameterSetTable, H265ParameterSets, H265SliceHeader, H265Sps, H265_NAL_END_OF_BITSTREAM,
    H265_NAL_END_OF_SEQUENCE, MALFORMED_H265_SLICE_HEADER,
};
use crate::h265parse::H265LtEntry;
use crate::streamrefused::StreamRefused;

/// A reference picture held in an H.265 DPB slot, keyed by picture-order-count
/// (H.265 reference lists match on POC, not `FrameNum`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct H265RefPic {
    pub(crate) poc: i32,
    /// Marked long-term by the current slice's RPS (re-derived per picture).
    pub(crate) is_long_term: bool,
}

/// One primary coded picture of an H.265 stream: its first slice segment
/// header, its slice NALs (borrowing the input stream), and the parameter sets
/// it was coded with.
#[derive(Debug)]
pub(crate) struct H265Picture<'s> {
    pub(crate) header: H265SliceHeader,
    pub(crate) slices: alloc::vec::Vec<&'s [u8]>,
    pub(crate) sets: H265ParameterSets,
    // an end-of-sequence NAL unit sits between this picture and the one before
    pub(crate) follows_end_of_sequence: bool,
}

/// The SPS fields a decode session and its DPB are sized from: a new SPS that
/// differs in any of them needs a new session, any other change does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct H265SessionShape {
    pub(crate) picture_size: (u32, u32),
    pub(crate) conformance_window: [u32; 4],
    pub(crate) max_dec_pic_buffering: usize,
    pub(crate) bit_depth_luma_minus8: u8,
}

impl H265Sps {
    pub(crate) fn session_shape(&self) -> H265SessionShape {
        H265SessionShape {
            picture_size: (
                self.pic_width_in_luma_samples,
                self.pic_height_in_luma_samples,
            ),
            conformance_window: [
                self.conf_win_left_offset,
                self.conf_win_right_offset,
                self.conf_win_top_offset,
                self.conf_win_bottom_offset,
            ],
            max_dec_pic_buffering: self.max_dec_pic_buffering(),
            bit_depth_luma_minus8: self.bit_depth_luma_minus8,
        }
    }

    // `sps_max_dec_pic_buffering_minus1 + 1` of the highest sub-layer, which bounds every lower one
    pub(crate) fn max_dec_pic_buffering(&self) -> usize {
        usize::from(self.max_dec_pic_buffering_minus1[usize::from(self.sps_max_sub_layers_minus1)])
            + 1
    }

    // PicWidthInCtbsY (7-15)
    pub(crate) fn picture_width_in_ctbs(&self) -> u32 {
        let log2_ctb_size = u32::from(self.log2_min_luma_coding_block_size_minus3)
            + 3
            + u32::from(self.log2_diff_max_min_luma_coding_block_size);
        self.pic_width_in_luma_samples
            .div_ceil(1u32.checked_shl(log2_ctb_size).unwrap_or(u32::MAX))
    }

    // `sps_max_num_reorder_pics` of the highest sub-layer, the bound the output process uses
    pub(crate) fn max_num_reorder_pics(&self) -> usize {
        usize::from(self.max_num_reorder_pics[usize::from(self.sps_max_sub_layers_minus1)])
    }
}

pub(crate) fn long_term_entry_poc(
    poc: i32,
    entry: &H265LtEntry,
    max_lsb: i32,
    slice_pic_order_cnt_lsb: u32,
) -> Option<i32> {
    let full = i64::from(poc)
        - i64::from(entry.delta_poc_msb_cycle) * i64::from(max_lsb)
        - (i64::from(slice_pic_order_cnt_lsb) - i64::from(entry.poc_lsb));
    // a POC outside i32 names no picture in the DPB
    i32::try_from(full).ok()
}

/// Split an Annex-B / HVCC stream into primary coded pictures. Access units
/// break on a VCL NAL whose `first_slice_segment_in_pic_flag` is 1. VPS / SPS
/// / PPS NALs update the parameter-set table in stream order, so each picture
/// is parsed against, and carries, the sets in effect at its first slice.
/// Reserved NAL unit types, other layers and other non-VCL NALs are skipped.
pub(crate) fn split_h265_pictures<'s>(
    parsed_sets: &mut H265ParameterSetTable,
    end_of_sequence_pending: &mut bool,
    stream: &'s [u8],
    accept_sets: impl Fn(&H265ParameterSets) -> Result<(), StreamRefused>,
) -> Result<alloc::vec::Vec<H265Picture<'s>>, StreamRefused> {
    let mut pictures = alloc::vec::Vec::new();
    let mut current: Option<H265Picture<'s>> = None;

    for nal in nal_units_any(stream) {
        if nal.len() < 2 || h265_nal_layer_id(nal) != 0 {
            continue;
        }
        if parsed_sets.insert_nal(nal)? {
            continue;
        }
        let Some(nal_unit_type) = h265_nal_type(nal) else {
            continue;
        };
        if matches!(
            nal_unit_type,
            H265_NAL_END_OF_SEQUENCE | H265_NAL_END_OF_BITSTREAM
        ) {
            *end_of_sequence_pending = true;
            continue;
        }
        if !h265_is_slice(nal_unit_type) {
            continue;
        }
        let sets = parsed_sets.active(h265_slice_pic_parameter_set_id(nal)?)?;
        accept_sets(&sets)?;
        let header = parse_h265_slice_header(nal, &sets.sps, &sets.pps)
            .ok_or(MALFORMED_H265_SLICE_HEADER)?;
        if header.first_slice_segment_in_pic_flag {
            pictures.extend(current.take());
        }
        current
            .get_or_insert_with(|| H265Picture {
                header,
                slices: alloc::vec::Vec::new(),
                sets,
                follows_end_of_sequence: core::mem::take(end_of_sequence_pending),
            })
            .slices
            .push(nal);
    }
    pictures.extend(current);
    Ok(pictures)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h265_long_term_poc_past_i32_names_no_picture() {
        let entry = |delta_poc_msb_cycle| H265LtEntry {
            poc_lsb: 2,
            used_by_curr: true,
            has_msb_cycle: true,
            delta_poc_msb_cycle,
        };
        assert_eq!(long_term_entry_poc(100, &entry(1), 16, 4), Some(82));
        assert_eq!(long_term_entry_poc(100, &entry(u32::MAX), 1 << 16, 4), None);
    }
}
