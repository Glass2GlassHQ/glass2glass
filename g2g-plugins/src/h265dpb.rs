// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::annexb::{h265_nal_type, nal_units_any};
use crate::displayorder::{H265DpbOccupancy, PictureMeta, MAX_DPB_SLOTS};
#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
use crate::h264dpb::{crop_rectangle, CHROMA_420_CROP_UNIT};
#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
use crate::h265parametersets::MISSING_H265_PARAMETER_SET;
use crate::h265parametersets::{
    h265_is_rasl, h265_is_slice, h265_nal_layer_id, h265_poc_context,
    h265_slice_pic_parameter_set_id, parse_h265_slice_header, H265ParameterSetTable,
    H265ParameterSets, H265Picture, H265Sps, H265_NAL_END_OF_BITSTREAM, H265_NAL_END_OF_SEQUENCE,
    MALFORMED_H265_SLICE_HEADER,
};
use crate::h265parse::H265LtEntry;
use crate::streamrefused::StreamRefused;
#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
use g2g_core::meta::CropRectangle;

/// A reference picture held in an H.265 DPB slot, keyed by picture-order-count
/// (H.265 reference lists match on POC, not `FrameNum`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct H265RefPic {
    pub(crate) poc: i32,
    /// Marked long-term by the current slice's RPS (re-derived per picture).
    pub(crate) is_long_term: bool,
}

/// The SPS fields a decode session and its DPB are sized from: a new SPS that
/// differs in any of them needs a new session, any other change does not.
#[cfg(feature = "vulkan-video")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct H265SessionShape {
    pub(crate) picture_size: (u32, u32),
    pub(crate) conformance_window: [u32; 4],
    pub(crate) max_dec_pic_buffering: usize,
    pub(crate) bit_depth_luma_minus8: u8,
}

impl H265Sps {
    #[cfg(feature = "vulkan-video")]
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
    #[cfg(feature = "vulkan-video")]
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

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
pub(crate) fn h265_visible_picture(sps: &H265Sps) -> Result<CropRectangle, StreamRefused> {
    crop_rectangle(
        (
            sps.pic_width_in_luma_samples,
            sps.pic_height_in_luma_samples,
        ),
        (CHROMA_420_CROP_UNIT, CHROMA_420_CROP_UNIT),
        [
            sps.conf_win_left_offset,
            sps.conf_win_right_offset,
            sps.conf_win_top_offset,
            sps.conf_win_bottom_offset,
        ],
    )
    .ok_or(StreamRefused("H.265 crop leaves no picture"))
}

fn long_term_entry_poc(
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

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
pub(crate) const H265_DPB_FULL: StreamRefused =
    StreamRefused("H.265 stream holds more reference pictures than its DPB has slots");
#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
// what a lost or corrupt packet leaves behind, which the next keyframe repairs
pub(crate) const H265_DAMAGE_REFUSALS: [StreamRefused; 3] = [
    MALFORMED_H265_SLICE_HEADER,
    MISSING_H265_PARAMETER_SET,
    H265_DPB_FULL,
];

// a used reference picture the DPB does not hold keeps its index in the list (8.3.2)
pub(crate) const H265_NO_REFERENCE_PICTURE: u8 = 0xff;
// the entries of each current reference picture set in the Vulkan and DXVA picture structs
pub(crate) const H265_CURRENT_REFERENCES: usize = 8;

/// The DPB slots one picture decodes with. The three lists are its reference
/// picture sets (8.3.2) in order, as slot indices.
#[derive(Debug)]
pub(crate) struct H265PictureSlots {
    pub(crate) pic_order_cnt: i32,
    pub(crate) target: usize,
    pub(crate) references: alloc::vec::Vec<(usize, H265RefPic)>,
    pub(crate) short_term_before: [u8; H265_CURRENT_REFERENCES],
    pub(crate) short_term_after: [u8; H265_CURRENT_REFERENCES],
    pub(crate) long_term: [u8; H265_CURRENT_REFERENCES],
    meta: PictureMeta,
}

/// The H.265 reference state of a DPB: which slots hold reference pictures, by
/// picture order count (8.3.1, 8.3.2). Holds no GPU state.
#[derive(Debug)]
pub(crate) struct H265References {
    slots: alloc::vec::Vec<Option<H265RefPic>>,
    poc: crate::poc::H265PocState,
    /// Whether the RASL leading pictures associated with the most recent IRAP are
    /// discarded (the IRAP's `NoRaslOutputFlag`). After a random-access tune-in
    /// (a seek that reset us to a CRA), the CRA's RASL followers reference pre-CRA
    /// pictures that are absent, so they cannot decode and are not output (H.265
    /// 8.1.3): set true at such an IRAP, false at an IRAP in continuous decoding.
    skip_rasl: bool,
}

impl H265References {
    pub(crate) fn new(num_slots: usize) -> Self {
        Self {
            slots: alloc::vec![None; num_slots],
            poc: crate::poc::H265PocState::default(),
            skip_rasl: false,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.slots.fill(None);
        self.poc = crate::poc::H265PocState::default();
        // The next IRAP sets this; a stray RASL before any IRAP is not skipped.
        self.skip_rasl = false;
    }

    /// Random-access tune-in: a RASL leading picture under an IRAP whose
    /// `NoRaslOutputFlag == 1` references pre-IRAP pictures that are absent, so
    /// it cannot decode and is not output. Checked before the POC derivation so
    /// the discarded picture leaves no trace in the POC prediction state the
    /// trailing pictures derive against.
    pub(crate) fn skips(&self, picture: &H265Picture<'_>) -> bool {
        h265_is_rasl(picture.header.nal_unit_type) && self.skip_rasl
    }

    /// The order of `picture` and its [`PictureMeta`], advancing the POC state
    /// (H.265 8.3.1).
    pub(crate) fn picture_meta(
        &mut self,
        picture: &H265Picture<'_>,
    ) -> (PictureMeta, crate::poc::H265PictureOrder) {
        if picture.follows_end_of_sequence {
            self.poc.end_of_sequence();
        }
        let hdr = &picture.header;
        let order = self.poc.compute(
            &h265_poc_context(&picture.sets.sps),
            &crate::poc::H265SlicePoc {
                first_slice_segment_in_pic_flag: hdr.first_slice_segment_in_pic_flag,
                nal_unit_type: hdr.nal_unit_type,
                slice_pic_parameter_set_id: hdr.slice_pic_parameter_set_id,
                slice_type: hdr.slice_type,
                slice_pic_order_cnt_lsb: hdr.slice_pic_order_cnt_lsb,
                is_irap: hdr.is_irap,
                is_idr: hdr.is_idr,
                temporal_id: hdr.temporal_id,
                no_output_of_prior_pics_flag: hdr.no_output_of_prior_pics_flag,
                pic_output_flag: hdr.pic_output_flag,
            },
        );
        let starts_sequence = hdr.is_irap && order.no_rasl_output_flag;
        let meta = PictureMeta {
            is_keyframe: starts_sequence,
            is_random_access: hdr.is_irap,
            frame_num: 0,
            poc: order.pic_order_cnt,
            pic_output_flag: hdr.pic_output_flag,
            is_reference: true,
            // a CRA starting a sequence infers NoOutputOfPriorPicsFlag 1 (C.5.2.2)
            discards_prior_pictures: starts_sequence
                && (hdr.no_output_of_prior_pics_flag || hdr.is_cra()),
            dpb: None,
        };
        (meta, order)
    }

    /// The DPB slot holding the reference picture with this POC, if any.
    fn slot_of_poc(&self, poc: i32) -> Option<usize> {
        self.slots
            .iter()
            .position(|r| matches!(r, Some(rp) if rp.poc == poc))
    }

    /// Apply the reference picture set of `picture` to the DPB and pick a free
    /// slot for it. `None` when every slot holds a reference.
    pub(crate) fn begin_picture(&mut self, picture: &H265Picture<'_>) -> Option<H265PictureSlots> {
        let hdr = &picture.header;
        let (meta, order) = self.picture_meta(picture);
        let poc = order.pic_order_cnt;
        let no_rasl_output = order.no_rasl_output_flag;
        // Associate this IRAP's RASL followers with its NoRaslOutputFlag: after a
        // tune-in the flag is 1 (skip them); in continuous decoding it is 0 (keep,
        // M577). Only IRAPs update it; a RASL only follows its own IRAP, so the
        // association is stable until the next IRAP.
        if hdr.is_irap {
            self.skip_rasl = no_rasl_output;
        }

        // Apply the RPS to the DPB before decoding. An IRAP with NoRaslOutputFlag
        // flushes it (closed-GOP / clean random access). Otherwise, including an
        // open-GOP CRA mid-stream, keep only the pictures the current RPS lists
        // (used or kept-for-future) and drop the rest (H.265 8.3.2): the CRA's RPS
        // retains the pre-CRA pictures its RASL leading pictures reference.
        // Resolve the slice's long-term entries against the DPB first (H.265
        // 8.3.2): an entry with an MSB cycle identifies its picture by full POC;
        // one without matches on POC lsb alone. A resolved slot is (re)marked
        // long-term, so the driver's reference info (and its MV scaling) mirrors
        // the slice's classification; the marking is re-derived per picture.
        let max_lsb = 1i32 << (u32::from(picture.sets.sps.log2_max_pic_order_cnt_lsb_minus4) + 4);
        for r in self.slots.iter_mut().flatten() {
            r.is_long_term = false;
        }
        let mut lt_resolved: alloc::vec::Vec<(Option<usize>, bool)> = alloc::vec::Vec::new();
        for e in &hdr.lt {
            let slot = if e.has_msb_cycle {
                long_term_entry_poc(poc, e, max_lsb, hdr.slice_pic_order_cnt_lsb)
                    .and_then(|full| self.slot_of_poc(full))
            } else {
                self.slots.iter().position(
                    |r| matches!(r, Some(rp) if rp.poc & (max_lsb - 1) == e.poc_lsb as i32),
                )
            };
            if let Some(rp) = slot.and_then(|s| self.slots[s].as_mut()) {
                rp.is_long_term = true;
            }
            lt_resolved.push((slot, e.used_by_curr));
        }

        if hdr.is_irap && no_rasl_output {
            self.slots.fill(None);
        } else {
            let mut keep: alloc::vec::Vec<i32> = alloc::vec::Vec::new();
            for i in 0..hdr.st_rps.num_negative_pics as usize {
                keep.push(poc.saturating_add(hdr.st_rps.delta_poc_s0[i]));
            }
            for i in 0..hdr.st_rps.num_positive_pics as usize {
                keep.push(poc.saturating_add(hdr.st_rps.delta_poc_s1[i]));
            }
            // Long-term-listed pictures are kept too (used-by-current or not).
            for s in lt_resolved.iter().filter_map(|(slot, _)| *slot) {
                if let Some(rp) = self.slots[s] {
                    keep.push(rp.poc);
                }
            }
            for r in &mut self.slots {
                if let Some(rp) = r {
                    if !keep.contains(&rp.poc) {
                        *r = None;
                    }
                }
            }
        }

        // The current reference slot lists (indices into the DPB), one entry per
        // used-by-current RPS entry. H.265 8.3.2 leaves a missing picture at its
        // index as "no reference picture" (0xff), so the slices' reference indices
        // still name the right entries after it.
        let slot_list = |slots: alloc::vec::Vec<Option<usize>>| {
            let mut list = [H265_NO_REFERENCE_PICTURE; H265_CURRENT_REFERENCES];
            for (entry, slot) in list.iter_mut().zip(slots) {
                if let Some(slot) = slot {
                    *entry = slot as u8;
                }
            }
            list
        };
        let st_used_slots = |count: u8, used: &[bool], delta_poc: &[i32]| {
            (0..usize::from(count))
                .filter(|&i| used[i])
                .map(|i| self.slot_of_poc(poc.saturating_add(delta_poc[i])))
                .collect::<alloc::vec::Vec<_>>()
        };
        let (short_term_before, short_term_after, long_term) = if hdr.is_irap {
            (
                [H265_NO_REFERENCE_PICTURE; H265_CURRENT_REFERENCES],
                [H265_NO_REFERENCE_PICTURE; H265_CURRENT_REFERENCES],
                [H265_NO_REFERENCE_PICTURE; H265_CURRENT_REFERENCES],
            )
        } else {
            (
                slot_list(st_used_slots(
                    hdr.st_rps.num_negative_pics,
                    &hdr.st_rps.used_s0,
                    &hdr.st_rps.delta_poc_s0,
                )),
                slot_list(st_used_slots(
                    hdr.st_rps.num_positive_pics,
                    &hdr.st_rps.used_s1,
                    &hdr.st_rps.delta_poc_s1,
                )),
                slot_list(
                    lt_resolved
                        .iter()
                        .filter(|(_, used)| *used)
                        .map(|(slot, _)| *slot)
                        .collect(),
                ),
            )
        };

        let references = self.active();
        let target = self.slots.iter().position(|r| r.is_none())?;
        Some(H265PictureSlots {
            pic_order_cnt: poc,
            target,
            references,
            short_term_before,
            short_term_after,
            long_term,
            meta,
        })
    }

    /// Store the decoded picture as a reference and return its metadata.
    pub(crate) fn end_picture(
        &mut self,
        picture: &H265Picture<'_>,
        slots: &H265PictureSlots,
    ) -> PictureMeta {
        // every decoded picture is a short-term reference until a later RPS drops
        // it (8.3.2): a sub-layer non-reference picture still serves higher sub-layers
        self.slots[slots.target] = Some(H265RefPic {
            poc: slots.pic_order_cnt,
            is_long_term: false,
        });
        let mut reference_pocs = [0; MAX_DPB_SLOTS];
        let mut reference_count = 0;
        for (slot, reference) in reference_pocs.iter_mut().zip(self.slots.iter().flatten()) {
            *slot = reference.poc;
            reference_count += 1;
        }
        PictureMeta {
            dpb: Some(H265DpbOccupancy {
                reference_pocs,
                reference_count,
                capacity: picture.sets.sps.max_dec_pic_buffering(),
            }),
            ..slots.meta
        }
    }

    pub(crate) fn active(&self) -> alloc::vec::Vec<(usize, H265RefPic)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(slot, reference)| reference.map(|r| (slot, r)))
            .collect()
    }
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
