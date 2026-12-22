// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::ops::Range;

use alloc::vec;
use alloc::vec::Vec;

use crate::annexb::{add_emulation_prevention, ceil_log2, h265_nal_type, BitReader, BitWriter};
use crate::h265parse::{H265PpsFields, H265SliceSps, H265TileGrid};

// MaxLumaPs of level 7.2 in H.265 Table A.8
const MAX_LUMA_PICTURE_SAMPLES: u64 = 142_606_336;
const SLICE_TYPE_I: u32 = 2;

// a slice segment of the same picture, whose picture-wide header fields the grey slice repeats
#[derive(Debug, Clone, Copy)]
pub(crate) struct SliceOfPicture<'a> {
    pub nal: &'a [u8],
    pub sps: &'a H265SliceSps,
    pub pps: &'a H265PpsFields,
    pub picture_wide_bits: &'a Range<usize>,
}

// one intra slice covering `tile`, every sample at half range, None for coding tools it does not write
pub(crate) fn grey_tile_slice(
    neighbour: SliceOfPicture<'_>,
    grid: &H265TileGrid,
    tile: usize,
) -> Option<Vec<u8>> {
    let SliceOfPicture { nal, sps, pps, .. } = neighbour;
    let picture_samples =
        u64::from(sps.pic_width_in_luma_samples) * u64::from(sps.pic_height_in_luma_samples);
    let min_block = 1u32 << sps.min_coding_block_log2_size;
    if sps.separate_colour_plane_flag
        || pps.head.entropy_coding_sync_enabled_flag == 1
        || picture_samples > MAX_LUMA_PICTURE_SAMPLES
        || sps.pic_width_in_luma_samples % min_block != 0
        || sps.pic_height_in_luma_samples % min_block != 0
    {
        return None;
    }
    let mut bits = BitWriter::default();
    write_slice_header(&mut bits, neighbour, grid.first_ctb(tile))?;
    let region = grid.region(tile);
    let stride = region.width.div_ceil(min_block) as usize;
    let quantizer = 26 + i32::from(pps.head.init_qp_minus26);
    let mut slice = GreySlice {
        cabac: CabacWriter::new(bits),
        contexts: Contexts::new(quantizer),
        sps,
        transquant_bypass: pps.head.transquant_bypass_enabled_flag == 1,
        width: region.width,
        height: region.height,
        stride,
        depths: vec![0; stride * region.height.div_ceil(min_block) as usize],
    };
    let ctb_size = 1usize << sps.ctb_log2_size;
    let ctbs = (0..region.height)
        .step_by(ctb_size)
        .flat_map(|y| (0..region.width).step_by(ctb_size).map(move |x| (x, y)));
    let last_ctb = (
        (region.width - 1) >> sps.ctb_log2_size << sps.ctb_log2_size,
        (region.height - 1) >> sps.ctb_log2_size << sps.ctb_log2_size,
    );
    for (x, y) in ctbs {
        slice.coding_quadtree(x, y, sps.ctb_log2_size, 0);
        // end_of_slice_segment_flag
        slice.cabac.terminate((x, y) == last_ctb);
    }
    let mut slice_nal = nal.get(..2)?.to_vec();
    slice_nal.extend(add_emulation_prevention(&slice.cabac.into_bytes()));
    Some(slice_nal)
}

fn write_slice_header(
    bits: &mut BitWriter,
    neighbour: SliceOfPicture<'_>,
    slice_segment_address: u32,
) -> Option<()> {
    let SliceOfPicture {
        nal,
        sps,
        pps,
        picture_wide_bits,
    } = neighbour;
    let mut neighbour_bits = BitReader::skipping_emulation_prevention(nal.get(2..)?);
    neighbour_bits.read_bit()?; // first_slice_segment_in_pic_flag
    let is_first = slice_segment_address == 0;
    bits.write_bit(u32::from(is_first));
    if (16..=23).contains(&h265_nal_type(nal)?) {
        bits.write_bit(neighbour_bits.read_bit()?); // no_output_of_prior_pics_flag
    }
    bits.write_ue(u32::from(pps.head.poc.pps_pic_parameter_set_id));
    if !is_first {
        if pps.head.dependent_slice_segments_enabled_flag == 1 {
            bits.write_bit(0); // dependent_slice_segment_flag
        }
        bits.write_bits(slice_segment_address, ceil_log2(sps.pic_size_in_ctbs_y));
    }
    // slice_reserved_flag
    bits.write_bits(0, u32::from(pps.head.poc.num_extra_slice_header_bits));
    bits.write_ue(SLICE_TYPE_I);
    neighbour_bits.skip_bits(
        picture_wide_bits
            .start
            .checked_sub(neighbour_bits.bit_pos())?,
    )?;
    for _ in picture_wide_bits.clone() {
        bits.write_bit(neighbour_bits.read_bit()?);
    }
    if sps.sample_adaptive_offset_enabled_flag {
        bits.write_bit(0); // slice_sao_luma_flag
        if sps.chroma_array_type != 0 {
            bits.write_bit(0); // slice_sao_chroma_flag
        }
    }
    bits.write_ue(0); // slice_qp_delta
    if pps.head.pps_slice_chroma_qp_offsets_present_flag == 1 {
        bits.write_ue(0); // slice_cb_qp_offset
        bits.write_ue(0); // slice_cr_qp_offset
    }
    if pps.chroma_qp_offset_list_enabled_flag {
        bits.write_bit(0); // cu_chroma_qp_offset_enabled_flag
    }
    if pps.deblocking_filter_override_enabled_flag {
        bits.write_bit(0); // deblocking_filter_override_flag
    }
    if pps.pps_loop_filter_across_slices_enabled_flag && !pps.pps_deblocking_filter_disabled_flag {
        bits.write_bit(0); // slice_loop_filter_across_slices_enabled_flag
    }
    if pps.head.tiles_enabled_flag == 1 {
        bits.write_ue(0); // num_entry_point_offsets
    }
    if pps.slice_segment_header_extension_present_flag {
        bits.write_ue(0); // slice_segment_header_extension_length
    }
    bits.write_bit(1); // alignment_bit_equal_to_one
    bits.align_to_byte();
    Some(())
}

// contexts of the bins an intra slice without residuals codes, initType 0 of H.265 Tables 9-7 to 9-19
#[derive(Debug)]
struct Contexts {
    split_coding_unit: [Context; 3],
    transquant_bypass: Context,
    part_mode: Context,
    most_probable_luma_mode: Context,
    chroma_mode: Context,
    split_transform: [Context; 3],
    luma_residual: [Context; 2],
    chroma_residual: Context,
}

impl Contexts {
    fn new(quantizer: i32) -> Self {
        let context = |init_value| Context::new(init_value, quantizer);
        Self {
            split_coding_unit: [139, 141, 157].map(context),
            transquant_bypass: context(154),
            part_mode: context(184),
            most_probable_luma_mode: context(184),
            chroma_mode: context(63),
            split_transform: [153, 138, 138].map(context),
            luma_residual: [111, 141].map(context),
            chroma_residual: context(94),
        }
    }
}

struct GreySlice<'a> {
    cabac: CabacWriter,
    contexts: Contexts,
    sps: &'a H265SliceSps,
    transquant_bypass: bool,
    // of the tile, and every position below counts from its corner
    width: u32,
    height: u32,
    // coding quadtree depth of each smallest coding block, in rows of `stride`
    depths: Vec<u8>,
    stride: usize,
}

impl GreySlice<'_> {
    fn depth_at(&self, x: u32, y: u32) -> u8 {
        let block = self.sps.min_coding_block_log2_size;
        self.depths[(y >> block) as usize * self.stride + (x >> block) as usize]
    }

    fn coding_quadtree(&mut self, x: u32, y: u32, log2_size: u32, depth: u8) {
        let size = 1u32 << log2_size;
        let fits = x + size <= self.width && y + size <= self.height;
        if fits && log2_size > self.sps.min_coding_block_log2_size {
            let deeper_left = x > 0 && self.depth_at(x - 1, y) > depth;
            let deeper_above = y > 0 && self.depth_at(x, y - 1) > depth;
            let context = usize::from(deeper_left) + usize::from(deeper_above);
            self.cabac
                .decision(&mut self.contexts.split_coding_unit[context], false);
        }
        if fits {
            self.note_depth(x, y, size, depth);
            self.coding_unit(log2_size);
            return;
        }
        let half = size / 2;
        for (x, y) in [(x, y), (x + half, y), (x, y + half), (x + half, y + half)] {
            if x < self.width && y < self.height {
                self.coding_quadtree(x, y, log2_size - 1, depth + 1);
            }
        }
    }

    fn note_depth(&mut self, x: u32, y: u32, size: u32, depth: u8) {
        let block = self.sps.min_coding_block_log2_size;
        let columns = (x >> block) as usize..((x + size) >> block) as usize;
        for row in (y >> block) as usize..((y + size) >> block) as usize {
            let row_start = row * self.stride;
            self.depths[row_start + columns.start..row_start + columns.end].fill(depth);
        }
    }

    fn coding_unit(&mut self, log2_size: u32) {
        let contexts = &mut self.contexts;
        let cabac = &mut self.cabac;
        if self.transquant_bypass {
            cabac.decision(&mut contexts.transquant_bypass, false);
        }
        if log2_size == self.sps.min_coding_block_log2_size {
            // PART_2Nx2N
            cabac.decision(&mut contexts.part_mode, true);
        }
        let codes_pcm_flag = self
            .sps
            .pcm_coding_block_log2_sizes
            .as_ref()
            .is_some_and(|sizes| sizes.contains(&log2_size));
        if codes_pcm_flag {
            cabac.terminate(false);
        }
        cabac.decision(&mut contexts.most_probable_luma_mode, true);
        cabac.bypass(false); // mpm_idx
        if self.sps.chroma_array_type != 0 {
            // the chroma mode follows the luma mode
            cabac.decision(&mut contexts.chroma_mode, false);
        }
        self.transform_tree(log2_size, 0);
    }

    fn transform_tree(&mut self, log2_size: u32, depth: u32) {
        let chroma_array_type = self.sps.chroma_array_type;
        let must_split = log2_size > self.sps.max_transform_block_log2_size;
        let codes_split_flag = !must_split
            && log2_size > self.sps.min_transform_block_log2_size
            && depth < self.sps.max_transform_hierarchy_depth_intra;
        if codes_split_flag {
            self.cabac.decision(
                &mut self.contexts.split_transform[(5 - log2_size) as usize],
                false,
            );
        }
        let has_chroma_block = (log2_size > 2 && chroma_array_type != 0) || chroma_array_type == 3;
        // a chroma residual flag of zero stands for every deeper block
        if depth == 0 && has_chroma_block {
            let blocks_per_plane = if chroma_array_type == 2 && (!must_split || log2_size == 3) {
                2
            } else {
                1
            };
            for _ in 0..2 * blocks_per_plane {
                self.cabac
                    .decision(&mut self.contexts.chroma_residual, false);
            }
        }
        if must_split {
            for _ in 0..4 {
                self.transform_tree(log2_size - 1, depth + 1);
            }
            return;
        }
        self.cabac.decision(
            &mut self.contexts.luma_residual[usize::from(depth == 0)],
            false,
        );
    }
}

#[derive(Debug, Clone, Copy)]
struct Context {
    state: u8,
    most_probable: bool,
}

impl Context {
    // H.265 9.3.2.2
    fn new(init_value: i32, quantizer: i32) -> Self {
        let slope = (init_value >> 4) * 5 - 45;
        let offset = ((init_value & 15) << 3) - 16;
        let state = (((slope * quantizer.clamp(0, 51)) >> 4) + offset).clamp(1, 126);
        let most_probable = state > 63;
        Self {
            state: if most_probable {
                state - 64
            } else {
                63 - state
            } as u8,
            most_probable,
        }
    }
}

// the arithmetic encoder of H.265 9.3.4.4
#[derive(Debug)]
struct CabacWriter {
    bits: BitWriter,
    low: u32,
    range: u32,
    is_first_bit: bool,
    outstanding_bits: u32,
}

impl CabacWriter {
    fn new(bits: BitWriter) -> Self {
        Self {
            bits,
            low: 0,
            range: 510,
            is_first_bit: true,
            outstanding_bits: 0,
        }
    }

    fn decision(&mut self, context: &mut Context, bin: bool) {
        let state = usize::from(context.state);
        let least_probable_range =
            u32::from(LEAST_PROBABLE_RANGE[state][((self.range >> 6) & 3) as usize]);
        self.range -= least_probable_range;
        if bin == context.most_probable {
            context.state = (context.state + 1).min(62);
        } else {
            self.low += self.range;
            self.range = least_probable_range;
            if context.state == 0 {
                context.most_probable = !context.most_probable;
            }
            context.state = STATE_AFTER_LEAST_PROBABLE[state];
        }
        self.renormalize();
    }

    fn bypass(&mut self, bin: bool) {
        self.low <<= 1;
        if bin {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.put_bit(1);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put_bit(0);
        } else {
            self.low -= 512;
            self.outstanding_bits += 1;
        }
    }

    // a true bin ends the slice data, and its last bit is the rbsp_stop_one_bit
    fn terminate(&mut self, bin: bool) {
        self.range -= 2;
        if !bin {
            self.renormalize();
            return;
        }
        self.low += self.range;
        self.range = 2;
        self.renormalize();
        self.put_bit((self.low >> 9) & 1);
        self.bits.write_bits(((self.low >> 7) & 3) | 1, 2);
    }

    fn renormalize(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(1);
            } else {
                self.low -= 256;
                self.outstanding_bits += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    fn put_bit(&mut self, bit: u32) {
        if self.is_first_bit {
            self.is_first_bit = false;
        } else {
            self.bits.write_bit(bit);
        }
        for _ in 0..core::mem::take(&mut self.outstanding_bits) {
            self.bits.write_bit(1 - bit);
        }
    }

    fn into_bytes(mut self) -> Vec<u8> {
        self.bits.align_to_byte();
        self.bits.into_bytes()
    }
}

// transIdxLps of H.265 Table 9-53
const STATE_AFTER_LEAST_PROBABLE: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21,
    21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34,
    34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

// rangeTabLps of H.265 Table 9-52
const LEAST_PROBABLE_RANGE: [[u8; 4]; 64] = [
    [128, 176, 208, 240],
    [128, 167, 197, 227],
    [128, 158, 187, 216],
    [123, 150, 178, 205],
    [116, 142, 169, 195],
    [111, 135, 160, 185],
    [105, 128, 152, 175],
    [100, 122, 144, 166],
    [95, 116, 137, 158],
    [90, 110, 130, 150],
    [85, 104, 123, 142],
    [81, 99, 117, 135],
    [77, 94, 111, 128],
    [73, 89, 105, 122],
    [69, 85, 100, 116],
    [66, 80, 95, 110],
    [62, 76, 90, 104],
    [59, 72, 86, 99],
    [56, 69, 81, 94],
    [53, 65, 77, 89],
    [51, 62, 73, 85],
    [48, 59, 69, 80],
    [46, 56, 66, 76],
    [43, 53, 63, 72],
    [41, 50, 59, 69],
    [39, 48, 56, 65],
    [37, 45, 54, 62],
    [35, 43, 51, 59],
    [33, 41, 48, 56],
    [32, 39, 46, 53],
    [30, 37, 43, 50],
    [29, 35, 41, 48],
    [27, 33, 39, 45],
    [26, 31, 37, 43],
    [24, 30, 35, 41],
    [23, 28, 33, 39],
    [22, 27, 32, 37],
    [21, 26, 30, 35],
    [20, 24, 29, 33],
    [19, 23, 27, 31],
    [18, 22, 26, 30],
    [17, 21, 25, 28],
    [16, 20, 23, 27],
    [15, 19, 22, 25],
    [14, 18, 21, 24],
    [14, 17, 20, 23],
    [13, 16, 19, 22],
    [12, 15, 18, 21],
    [12, 14, 17, 20],
    [11, 14, 16, 19],
    [11, 13, 15, 18],
    [10, 12, 15, 17],
    [10, 12, 14, 16],
    [9, 11, 13, 15],
    [9, 11, 12, 14],
    [8, 10, 12, 14],
    [8, 9, 11, 13],
    [7, 9, 11, 12],
    [7, 9, 10, 12],
    [7, 8, 10, 11],
    [6, 8, 9, 11],
    [6, 7, 9, 10],
    [6, 7, 8, 9],
    [2, 2, 2, 2],
];
