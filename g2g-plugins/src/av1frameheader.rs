// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::annexb::BitReader;
use crate::av1parse::{
    Av1DecoderModel, ObuExtension, SELECT_INTEGER_MV, SELECT_SCREEN_CONTENT_TOOLS,
};

// AV1 frame types (spec 6.8.2). KEY is the one the header parse emits directly;
// INTER / INTRA_ONLY / SWITCH are read as raw f(2) values.
pub(crate) const AV1_FRAME_TYPE_KEY: u8 = 0;
pub(crate) const AV1_FRAME_TYPE_INTER: u8 = 1;

/// Parsed AV1 color config (spec 5.5.2), the subset needed for the Std mapping.
#[derive(Debug, Clone)]
pub struct Av1ColorConfig {
    pub bit_depth: u8,
    pub mono_chrome: bool,
    pub color_description_present_flag: bool,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub color_range: bool,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub chroma_sample_position: u8,
    pub separate_uv_delta_q: bool,
    /// 1 for monochrome, else 3. Derived, not coded.
    pub num_planes: u8,
}

/// Parsed AV1 sequence header (spec 5.5.1), the subset the Vulkan Std mapping
/// and decode session need.
#[derive(Debug, Clone)]
pub struct Av1SequenceHeader {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub timing_info_present_flag: bool,
    pub decoder_model_info_present_flag: bool,
    pub decoder_model: Option<Av1DecoderModel>,
    pub initial_display_delay_present_flag: bool,
    pub operating_points_cnt_minus_1: u8,
    pub operating_point_idc0: u16,
    pub seq_level_idx0: u8,
    pub seq_tier0: u8,
    pub frame_width_bits_minus_1: u8,
    pub frame_height_bits_minus_1: u8,
    pub max_frame_width_minus_1: u32,
    pub max_frame_height_minus_1: u32,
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
    pub seq_force_screen_content_tools: u8,
    pub seq_force_integer_mv: u8,
    /// `OrderHintBits` (0 when `enable_order_hint` is clear).
    pub order_hint_bits: u8,
    pub enable_superres: bool,
    pub enable_cdef: bool,
    pub enable_restoration: bool,
    pub color: Av1ColorConfig,
    pub film_grain_params_present: bool,
}

/// Parse a sequence header OBU payload (spec 5.5.1) into the fields the Std
/// mapping and decode session need. `None` unless the whole header parses.
pub fn parse_av1_sequence_header(payload: &[u8]) -> Option<Av1SequenceHeader> {
    let header = crate::av1parse::parse_complete_sequence_header(payload)?;
    let detail = header.detail?;
    let tools = detail.tools;
    let bit_depth = match (header.twelve_bit, header.high_bitdepth) {
        (true, _) => 12,
        (false, true) => 10,
        (false, false) => 8,
    };
    let color = Av1ColorConfig {
        bit_depth,
        mono_chrome: header.monochrome,
        color_description_present_flag: detail.color_description_present_flag,
        color_primaries: detail.color_primaries,
        transfer_characteristics: detail.transfer_characteristics,
        matrix_coefficients: detail.matrix_coefficients,
        color_range: detail.color_range,
        subsampling_x: u8::from(header.subsampling_x),
        subsampling_y: u8::from(header.subsampling_y),
        chroma_sample_position: header.chroma_sample_position,
        separate_uv_delta_q: detail.separate_uv_delta_q,
        num_planes: if header.monochrome { 1 } else { 3 },
    };
    Some(Av1SequenceHeader {
        seq_profile: header.profile,
        still_picture: detail.still_picture,
        reduced_still_picture_header: detail.reduced_still_picture_header,
        timing_info_present_flag: detail.timing_info_present_flag,
        decoder_model_info_present_flag: detail.decoder_model_info_present_flag,
        decoder_model: detail.decoder_model,
        initial_display_delay_present_flag: detail.initial_display_delay_present_flag,
        operating_points_cnt_minus_1: detail.operating_points_cnt_minus_1,
        operating_point_idc0: detail.operating_point_idc0,
        seq_level_idx0: header.level,
        seq_tier0: header.tier,
        frame_width_bits_minus_1: detail.frame_width_bits_minus_1,
        frame_height_bits_minus_1: detail.frame_height_bits_minus_1,
        max_frame_width_minus_1: header.width - 1,
        max_frame_height_minus_1: header.height - 1,
        frame_id_numbers_present_flag: tools.frame_id_numbers_present_flag,
        delta_frame_id_length_minus_2: tools.delta_frame_id_length_minus_2,
        additional_frame_id_length_minus_1: tools.additional_frame_id_length_minus_1,
        use_128x128_superblock: tools.use_128x128_superblock,
        enable_filter_intra: tools.enable_filter_intra,
        enable_intra_edge_filter: tools.enable_intra_edge_filter,
        enable_interintra_compound: tools.enable_interintra_compound,
        enable_masked_compound: tools.enable_masked_compound,
        enable_warped_motion: tools.enable_warped_motion,
        enable_dual_filter: tools.enable_dual_filter,
        enable_order_hint: tools.enable_order_hint,
        enable_jnt_comp: tools.enable_jnt_comp,
        enable_ref_frame_mvs: tools.enable_ref_frame_mvs,
        seq_force_screen_content_tools: tools.seq_force_screen_content_tools,
        seq_force_integer_mv: tools.seq_force_integer_mv,
        order_hint_bits: tools.order_hint_bits,
        enable_superres: tools.enable_superres,
        enable_cdef: tools.enable_cdef,
        enable_restoration: tools.enable_restoration,
        color,
        film_grain_params_present: detail.film_grain_params_present,
    })
}

// ============================================================================
// AV1 uncompressed frame header parse (M506)
//
// Unlike H.264/H.265, where the driver parses the slice header from the
// bitstream, Vulkan Video AV1 decode requires the application to hand the driver
// a fully populated `StdVideoDecodeAV1PictureInfo` (+ its tile / quant /
// segmentation / loop-filter / CDEF / loop-restoration / global-motion / film-
// grain sub-structs). So the whole uncompressed frame header (AV1 spec 5.9.2 and
// its sub-parses) must be read here. Every value is cross-checked against ffmpeg
// `trace_headers` on the real fixture. Reference-loaded state (loop-filter deltas
// / segmentation / global motion carried from the primary reference frame when a
// field is not re-coded) comes from the per-slot `Av1InheritedParams`.

// AV1 reference-frame constants (spec 3, 6.10.24).
pub(crate) const AV1_NUM_REF_FRAMES: usize = 8;
pub(crate) const AV1_REFS_PER_FRAME: usize = 7;
pub(crate) const AV1_PRIMARY_REF_NONE: u8 = 7;
const AV1_FRAME_TYPE_INTRA_ONLY: u8 = 2;
const AV1_FRAME_TYPE_SWITCH: u8 = 3;
// Default loop-filter deltas from setup_past_independence (spec 7.20), indexed by
// reference name: INTRA=1, LAST/LAST2/LAST3=0, GOLDEN=-1, BWDREF=0, ALTREF2=-1,
// ALTREF=-1. The last two (ALTREF2 / ALTREF) are -1, not 0: getting them wrong
// leaves in-loop deblocking off for compound blocks that reference the alt frames,
// a small residual on inter frames past the first (M506c).
const AV1_DEFAULT_LF_REF_DELTAS: [i8; AV1_NUM_REF_FRAMES] = [1, 0, 0, 0, -1, 0, -1, -1];
// Warp model identity: params[i] is (1 << WARPEDMODEL_PREC_BITS) for the two
// scale terms (indices 2, 5), 0 otherwise (spec 7.10.1).
pub(crate) const AV1_WARPEDMODEL_PREC_BITS: u32 = 16;

/// AV1 global-motion transform types (spec 6.8.20 GmType).
pub(crate) const AV1_GM_IDENTITY: u8 = 0;
const AV1_GM_TRANSLATION: u8 = 1;
pub(crate) const AV1_GM_ROTZOOM: u8 = 2;
const AV1_GM_AFFINE: u8 = 3;

/// The reference-frame state the frame-header parse needs for an inter frame:
/// per DPB reference slot, whether it holds a valid picture, its order hint,
/// frame type, and its dimensions (for `frame_size_with_refs`). Maintained by
/// the decoder across frames; a key frame needs none of it.
#[derive(Debug, Clone)]
pub struct Av1RefFrames {
    pub valid: [bool; AV1_NUM_REF_FRAMES],
    pub order_hint: [u8; AV1_NUM_REF_FRAMES],
    pub frame_type: [u8; AV1_NUM_REF_FRAMES],
    pub upscaled_width: [u32; AV1_NUM_REF_FRAMES],
    pub frame_height: [u32; AV1_NUM_REF_FRAMES],
    pub render_width: [u32; AV1_NUM_REF_FRAMES],
    pub render_height: [u32; AV1_NUM_REF_FRAMES],
    pub inherited: [Av1InheritedParams; AV1_NUM_REF_FRAMES],
}

impl Default for Av1RefFrames {
    fn default() -> Self {
        Self {
            valid: [false; AV1_NUM_REF_FRAMES],
            order_hint: [0; AV1_NUM_REF_FRAMES],
            frame_type: [0; AV1_NUM_REF_FRAMES],
            upscaled_width: [0; AV1_NUM_REF_FRAMES],
            frame_height: [0; AV1_NUM_REF_FRAMES],
            render_width: [0; AV1_NUM_REF_FRAMES],
            render_height: [0; AV1_NUM_REF_FRAMES],
            inherited: [Av1InheritedParams::default(); AV1_NUM_REF_FRAMES],
        }
    }
}

#[cfg(feature = "mp4-cenc")]
impl Av1RefFrames {
    // the reference frame update process (spec 7.20) after a frame is decoded
    pub(crate) fn refresh(&mut self, fh: &Av1FrameHeader) {
        for slot in 0..AV1_NUM_REF_FRAMES {
            if fh.refresh_frame_flags & (1 << slot) == 0 {
                continue;
            }
            self.valid[slot] = true;
            self.order_hint[slot] = fh.order_hint;
            self.frame_type[slot] = fh.frame_type;
            self.upscaled_width[slot] = fh.upscaled_width;
            self.frame_height[slot] = fh.frame_height;
            self.render_width[slot] = fh.render_width;
            self.render_height[slot] = fh.render_height;
            self.inherited[slot] = fh.inherited_params();
        }
    }

    // spec 7.21: showing a stored key frame loads it and refreshes every slot to it
    pub(crate) fn show_existing(&mut self, slot: usize) {
        if self.frame_type[slot] != AV1_FRAME_TYPE_KEY {
            return;
        }
        self.valid = [self.valid[slot]; AV1_NUM_REF_FRAMES];
        self.order_hint = [self.order_hint[slot]; AV1_NUM_REF_FRAMES];
        self.frame_type = [self.frame_type[slot]; AV1_NUM_REF_FRAMES];
        self.upscaled_width = [self.upscaled_width[slot]; AV1_NUM_REF_FRAMES];
        self.frame_height = [self.frame_height[slot]; AV1_NUM_REF_FRAMES];
        self.render_width = [self.render_width[slot]; AV1_NUM_REF_FRAMES];
        self.render_height = [self.render_height[slot]; AV1_NUM_REF_FRAMES];
        self.inherited = [self.inherited[slot]; AV1_NUM_REF_FRAMES];
    }
}

// what load_previous() (spec 7.21) copies from the primary reference frame
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Av1InheritedParams {
    pub loop_filter_ref_deltas: [i8; AV1_NUM_REF_FRAMES],
    pub loop_filter_mode_deltas: [i8; 2],
    pub segmentation_feature_enabled: [u8; AV1_NUM_REF_FRAMES],
    pub segmentation_feature_data: [[i16; 8]; AV1_NUM_REF_FRAMES],
    pub gm_params: [[i32; 6]; AV1_NUM_REF_FRAMES],
}

// the setup_past_independence() (spec 7.20) values
impl Default for Av1InheritedParams {
    fn default() -> Self {
        Self {
            loop_filter_ref_deltas: AV1_DEFAULT_LF_REF_DELTAS,
            loop_filter_mode_deltas: [0, 0],
            segmentation_feature_enabled: [0; AV1_NUM_REF_FRAMES],
            segmentation_feature_data: [[0; 8]; AV1_NUM_REF_FRAMES],
            gm_params: [av1_default_warp_params(); AV1_NUM_REF_FRAMES],
        }
    }
}

#[derive(Debug, Clone)]
pub struct Av1TileInfo {
    pub uniform_spacing: bool,
    pub tile_cols_log2: u32,
    pub tile_rows_log2: u32,
    pub tile_cols: u32,
    pub tile_rows: u32,
    pub context_update_tile_id: u32,
    /// `TileSizeBytes` (1..=4); the per-tile size prefix width for multi-tile.
    pub tile_size_bytes: u32,
    pub mi_col_starts: alloc::vec::Vec<u16>,
    pub mi_row_starts: alloc::vec::Vec<u16>,
    pub width_in_sbs_minus_1: alloc::vec::Vec<u16>,
    pub height_in_sbs_minus_1: alloc::vec::Vec<u16>,
}

#[derive(Debug, Clone)]
pub struct Av1Quantization {
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub delta_q_u_dc: i8,
    pub delta_q_u_ac: i8,
    pub delta_q_v_dc: i8,
    pub delta_q_v_ac: i8,
    pub using_qmatrix: bool,
    pub diff_uv_delta: bool,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,
}

#[derive(Debug, Clone)]
pub struct Av1Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal_update: bool,
    pub update_data: bool,
    /// Per segment (8), a bitmask over the 8 segmentation features.
    pub feature_enabled: [u8; AV1_NUM_REF_FRAMES],
    pub feature_data: [[i16; 8]; AV1_NUM_REF_FRAMES],
}

#[derive(Debug, Clone)]
pub struct Av1LoopFilter {
    pub level: [u8; 4],
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub delta_update: bool,
    pub ref_deltas: [i8; AV1_NUM_REF_FRAMES],
    pub mode_deltas: [i8; 2],
}

#[derive(Debug, Clone)]
pub struct Av1Cdef {
    pub damping_minus_3: u8,
    pub bits: u8,
    pub y_pri: [u8; 8],
    pub y_sec: [u8; 8],
    pub uv_pri: [u8; 8],
    pub uv_sec: [u8; 8],
}

#[derive(Debug, Clone)]
pub struct Av1LoopRestoration {
    /// One of the `RESTORE_*` types per plane (0 = NONE).
    pub frame_restoration_type: [u8; 3],
    pub loop_restoration_size: [u16; 3],
    pub uses_lr: bool,
    pub uses_chroma_lr: bool,
}

#[derive(Debug, Clone)]
pub struct Av1GlobalMotion {
    pub gm_type: [u8; AV1_NUM_REF_FRAMES],
    pub gm_params: [[i32; 6]; AV1_NUM_REF_FRAMES],
}

/// Parsed AV1 uncompressed frame header (spec 5.9.2), everything the Vulkan
/// `StdVideoDecodeAV1PictureInfo` and its sub-structs need.
#[derive(Debug, Clone)]
pub struct Av1FrameHeader {
    pub show_existing_frame: bool,
    pub frame_to_show_map_idx: u8,
    pub frame_type: u8,
    pub frame_is_intra: bool,
    pub show_frame: bool,
    pub showable_frame: bool,
    pub error_resilient_mode: bool,
    pub disable_cdf_update: bool,
    pub allow_screen_content_tools: bool,
    pub force_integer_mv: bool,
    pub current_frame_id: u32,
    pub frame_size_override_flag: bool,
    pub order_hint: u8,
    pub primary_ref_frame: u8,
    pub refresh_frame_flags: u8,
    pub frame_refs_short_signaling: bool,
    pub ref_frame_idx: [i8; AV1_REFS_PER_FRAME],
    pub frame_width: u32,
    pub frame_height: u32,
    pub upscaled_width: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub use_superres: bool,
    pub superres_denom: u8,
    pub mi_cols: u32,
    pub mi_rows: u32,
    pub allow_high_precision_mv: bool,
    pub interpolation_filter: u8,
    pub is_motion_mode_switchable: bool,
    pub use_ref_frame_mvs: bool,
    pub disable_frame_end_update_cdf: bool,
    pub allow_intrabc: bool,
    pub reduced_tx_set: bool,
    pub tx_mode: u8,
    pub reference_select: bool,
    pub skip_mode_present: bool,
    pub skip_mode_frame: [u8; 2],
    pub allow_warped_motion: bool,
    pub delta_q_present: bool,
    pub delta_q_res: u8,
    pub delta_lf_present: bool,
    pub delta_lf_res: u8,
    pub delta_lf_multi: bool,
    pub coded_lossless: bool,
    pub all_lossless: bool,
    pub tile: Av1TileInfo,
    pub quant: Av1Quantization,
    pub seg: Av1Segmentation,
    pub lf: Av1LoopFilter,
    pub cdef: Av1Cdef,
    pub lr: Av1LoopRestoration,
    pub gm: Av1GlobalMotion,
    /// Parsed `film_grain_params()`. Grain is synthesized on the decoded output
    /// (the hardware produces the grain-free reconstruction); `apply_grain == false`
    /// when the stream carries no grain.
    pub film_grain: Av1FilmGrain,
    /// Byte offset (from the start of the frame OBU payload) where the tile group
    /// data begins, i.e. past the byte-aligned end of this header. For an
    /// `OBU_FRAME` the tile group follows in the same OBU.
    pub header_byte_len: usize,
}

impl Av1FrameHeader {
    // what the reference update process (spec 7.20) saves for a later load_previous()
    pub fn inherited_params(&self) -> Av1InheritedParams {
        Av1InheritedParams {
            loop_filter_ref_deltas: self.lf.ref_deltas,
            loop_filter_mode_deltas: self.lf.mode_deltas,
            segmentation_feature_enabled: self.seg.feature_enabled,
            segmentation_feature_data: self.seg.feature_data,
            gm_params: self.gm.gm_params,
        }
    }
}

/// `su(n)`: an `n`-bit value read MSB-first, then sign-extended from its top bit
/// (AV1 spec 4.10.6).
fn read_su(br: &mut BitReader, n: u32) -> Option<i32> {
    let value = br.read_bits(n)? as i32;
    let sign_mask = 1i32 << (n - 1);
    Some(if value & sign_mask != 0 {
        value - 2 * sign_mask
    } else {
        value
    })
}

/// `ns(n)`: non-symmetric unsigned encoding of a value in `0..n` (spec 4.10.7).
fn read_ns(br: &mut BitReader, n: u32) -> Option<u32> {
    if n <= 1 {
        return Some(0);
    }
    let w = 32 - (n - 1).leading_zeros(); // FloorLog2(n) + 1
    let m = (1u32 << w) - n;
    let v = br.read_bits(w - 1)?;
    if v < m {
        Some(v)
    } else {
        let extra = br.read_bit()?;
        Some((v << 1) - m + extra)
    }
}

/// `read_delta_q()` (spec 5.9.13): a flag then an optional signed 7-bit delta.
fn read_delta_q(br: &mut BitReader) -> Option<i8> {
    let delta_coded = br.read_bit()? == 1;
    if delta_coded {
        Some(read_su(br, 7)? as i8)
    } else {
        Some(0)
    }
}

/// `tile_log2(blkSize, target)` (spec 5.9.16): smallest k with `blkSize << k >= target`.
fn tile_log2(blk_size: u32, target: u32) -> u32 {
    let mut k = 0;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

const AV1_MAX_TILE_WIDTH_SB_SHIFT: u32 = 4096; // MAX_TILE_WIDTH in luma samples
const AV1_MAX_TILE_AREA: u32 = 4096 * 2304; // MAX_TILE_AREA in luma samples
pub(crate) const AV1_MAX_TILE_COLS: u32 = 64;
const AV1_MAX_TILE_ROWS: u32 = 64;

/// Parse `tile_info()` (spec 5.9.15). `mi_cols` / `mi_rows` come from the frame
/// size; `use_128x128` from the sequence header.
pub(crate) fn parse_av1_tile_info(
    br: &mut BitReader,
    mi_cols: u32,
    mi_rows: u32,
    use_128x128: bool,
) -> Option<Av1TileInfo> {
    let sb_shift = if use_128x128 { 5 } else { 4 };
    let sb_size = sb_shift + 2;
    let sb_cols = if use_128x128 {
        (mi_cols + 31) >> 5
    } else {
        (mi_cols + 15) >> 4
    };
    let sb_rows = if use_128x128 {
        (mi_rows + 31) >> 5
    } else {
        (mi_rows + 15) >> 4
    };
    let max_tile_width_sb = AV1_MAX_TILE_WIDTH_SB_SHIFT >> sb_size;
    let max_tile_area_sb = AV1_MAX_TILE_AREA >> (2 * sb_size);
    let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(AV1_MAX_TILE_COLS));
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(AV1_MAX_TILE_ROWS));
    let min_log2_tiles = min_log2_tile_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));

    let uniform_spacing = br.read_bit()? == 1;
    let mut mi_col_starts: alloc::vec::Vec<u16> = alloc::vec::Vec::new();
    let mut mi_row_starts: alloc::vec::Vec<u16> = alloc::vec::Vec::new();
    let mut width_in_sbs_minus_1: alloc::vec::Vec<u16> = alloc::vec::Vec::new();
    let mut height_in_sbs_minus_1: alloc::vec::Vec<u16> = alloc::vec::Vec::new();
    let tile_cols_log2;
    let tile_rows_log2;

    if uniform_spacing {
        let mut log2 = min_log2_tile_cols;
        while log2 < max_log2_tile_cols {
            if br.read_bit()? == 1 {
                log2 += 1;
            } else {
                break;
            }
        }
        tile_cols_log2 = log2;
        let tile_width_sb = (sb_cols + (1 << tile_cols_log2) - 1) >> tile_cols_log2;
        let mut start = 0u32;
        let mut i = 0u32;
        while start < sb_cols {
            mi_col_starts.push((start << sb_shift).min(mi_cols) as u16);
            // the last tile column keeps only the superblocks left over
            let width_sb = tile_width_sb.min(sb_cols - start);
            width_in_sbs_minus_1.push((width_sb - 1) as u16);
            start += tile_width_sb;
            i += 1;
        }
        mi_col_starts.push(mi_cols as u16);
        let tile_cols = i;

        let min_log2_tile_rows = min_log2_tiles.saturating_sub(tile_cols_log2);
        let mut log2r = min_log2_tile_rows;
        while log2r < max_log2_tile_rows {
            if br.read_bit()? == 1 {
                log2r += 1;
            } else {
                break;
            }
        }
        tile_rows_log2 = log2r;
        let tile_height_sb = (sb_rows + (1 << tile_rows_log2) - 1) >> tile_rows_log2;
        let mut startr = 0u32;
        let mut j = 0u32;
        while startr < sb_rows {
            mi_row_starts.push((startr << sb_shift).min(mi_rows) as u16);
            let height_sb = tile_height_sb.min(sb_rows - startr);
            height_in_sbs_minus_1.push((height_sb - 1) as u16);
            startr += tile_height_sb;
            j += 1;
        }
        mi_row_starts.push(mi_rows as u16);
        let tile_rows = j;

        finish_tile_info(
            br,
            tile_cols_log2,
            tile_rows_log2,
            tile_cols,
            tile_rows,
            uniform_spacing,
            mi_col_starts,
            mi_row_starts,
            width_in_sbs_minus_1,
            height_in_sbs_minus_1,
        )
    } else {
        // Non-uniform tiling: widths/heights coded explicitly.
        let mut widest_tile_sb = 0u32;
        let mut start = 0u32;
        let mut i = 0u32;
        while start < sb_cols {
            mi_col_starts.push((start << sb_shift).min(mi_cols) as u16);
            let max_width = (sb_cols - start).min(max_tile_width_sb);
            let width_sb = read_ns(br, max_width)? + 1;
            width_in_sbs_minus_1.push((width_sb - 1) as u16);
            widest_tile_sb = widest_tile_sb.max(width_sb);
            start += width_sb;
            i += 1;
        }
        mi_col_starts.push(mi_cols as u16);
        let tile_cols = i;
        let tile_cols_log2_local = tile_log2(1, tile_cols);

        let max_tile_area_sb2 = if min_log2_tiles > 0 {
            (sb_rows * sb_cols) >> (min_log2_tiles + 1)
        } else {
            sb_rows * sb_cols
        };
        let max_tile_height_sb = max_tile_area_sb2.checked_div(widest_tile_sb)?.max(1);
        let mut startr = 0u32;
        let mut j = 0u32;
        while startr < sb_rows {
            mi_row_starts.push((startr << sb_shift).min(mi_rows) as u16);
            let max_height = (sb_rows - startr).min(max_tile_height_sb);
            let height_sb = read_ns(br, max_height)? + 1;
            height_in_sbs_minus_1.push((height_sb - 1) as u16);
            startr += height_sb;
            j += 1;
        }
        mi_row_starts.push(mi_rows as u16);
        let tile_rows = j;
        let tile_rows_log2_local = tile_log2(1, tile_rows);

        finish_tile_info(
            br,
            tile_cols_log2_local,
            tile_rows_log2_local,
            tile_cols,
            tile_rows,
            uniform_spacing,
            mi_col_starts,
            mi_row_starts,
            width_in_sbs_minus_1,
            height_in_sbs_minus_1,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_tile_info(
    br: &mut BitReader,
    tile_cols_log2: u32,
    tile_rows_log2: u32,
    tile_cols: u32,
    tile_rows: u32,
    uniform_spacing: bool,
    mi_col_starts: alloc::vec::Vec<u16>,
    mi_row_starts: alloc::vec::Vec<u16>,
    width_in_sbs_minus_1: alloc::vec::Vec<u16>,
    height_in_sbs_minus_1: alloc::vec::Vec<u16>,
) -> Option<Av1TileInfo> {
    let (context_update_tile_id, tile_size_bytes) = if tile_cols_log2 > 0 || tile_rows_log2 > 0 {
        let id = br.read_bits(tile_rows_log2 + tile_cols_log2)?;
        let tsb = br.read_bits(2)? + 1;
        (id, tsb)
    } else {
        (0, 1)
    };
    // AV1 spec 5.9.15: TileCols and TileRows are at most 64 and context_update_tile_id names a tile
    let tiles_in_range = tile_cols <= AV1_MAX_TILE_COLS && tile_rows <= AV1_MAX_TILE_ROWS;
    if !tiles_in_range || context_update_tile_id >= tile_cols * tile_rows {
        return None;
    }
    Some(Av1TileInfo {
        uniform_spacing,
        tile_cols_log2,
        tile_rows_log2,
        tile_cols,
        tile_rows,
        context_update_tile_id,
        tile_size_bytes,
        mi_col_starts,
        mi_row_starts,
        width_in_sbs_minus_1,
        height_in_sbs_minus_1,
    })
}

// a `tile_group_obu` and the offset it starts at in the decode bitstream buffer
#[derive(Debug, Clone, Copy)]
pub(crate) struct Av1TileGroupBytes<'s> {
    pub(crate) buffer_offset: usize,
    pub(crate) bytes: &'s [u8],
}

/// Parse the tile-group headers + per-tile size prefixes of a frame's tile groups
/// (spec 5.11.1 `tile_group_obu`), returning each tile's byte offset in the
/// decode bitstream buffer and its size, which is exactly what the driver's
/// `pTileOffsets` / `pTileSizes` expect. An `OBU_FRAME` carries one tile group
/// after its byte-aligned header; a frame split into `OBU_FRAME_HEADER` +
/// `OBU_TILE_GROUP`s carries one per tile-group OBU. The groups must cover the
/// frame's tiles in order, each starting where the previous one ended, and end
/// on its last tile. Every length read from the stream is validated against the
/// group bounds (untrusted input): a malformed prefix, an out-of-range tile or a
/// gap in the tile numbering returns `None` rather than reading past the end.
pub(crate) fn av1_tile_layout(
    tile_groups: &[Av1TileGroupBytes<'_>],
    tile: &Av1TileInfo,
) -> Option<(alloc::vec::Vec<u32>, alloc::vec::Vec<u32>)> {
    let num_tiles = (tile.tile_cols as usize).checked_mul(tile.tile_rows as usize)?;
    if num_tiles == 0 || num_tiles > (AV1_MAX_TILE_COLS * AV1_MAX_TILE_ROWS) as usize {
        return None;
    }
    let tsb = tile.tile_size_bytes as usize;
    if !(1..=4).contains(&tsb) {
        return None;
    }

    let mut offsets = alloc::vec::Vec::with_capacity(num_tiles);
    let mut sizes = alloc::vec::Vec::with_capacity(num_tiles);
    for group in tile_groups {
        // tile_group_obu() header: an optional tile_start_and_end_present_flag +
        // tg_start / tg_end, then byte_alignment() before the first tile.
        let mut br = BitReader::new(group.bytes);
        let mut tg_start = 0usize;
        let mut tg_end = num_tiles - 1;
        if num_tiles > 1 && br.read_bit()? == 1 {
            let tile_bits = tile.tile_cols_log2 + tile.tile_rows_log2;
            tg_start = br.read_bits(tile_bits)? as usize;
            tg_end = br.read_bits(tile_bits)? as usize;
        }
        if tg_start != offsets.len() || tg_end < tg_start || tg_end >= num_tiles {
            return None;
        }
        // `cursor` is a byte offset from the tile group start.
        let mut cursor = br.bit_pos().div_ceil(8);
        for tile_num in tg_start..=tg_end {
            let tile_size = if tile_num == tg_end {
                // The last tile takes whatever remains of the tile group.
                group.bytes.len().checked_sub(cursor)?
            } else {
                // le(TileSizeBytes): little-endian tile_size_minus_1.
                let prefix = group.bytes.get(cursor..cursor.checked_add(tsb)?)?;
                let mut v = 0u64;
                for (i, &b) in prefix.iter().enumerate() {
                    v |= (b as u64) << (8 * i);
                }
                cursor = cursor.checked_add(tsb)?;
                (v as usize).checked_add(1)?
            };
            let end = cursor.checked_add(tile_size)?;
            if end > group.bytes.len() {
                return None;
            }
            offsets.push(u32::try_from(group.buffer_offset.checked_add(cursor)?).ok()?);
            sizes.push(u32::try_from(tile_size).ok()?);
            cursor = end;
        }
    }
    if offsets.len() != num_tiles {
        return None;
    }
    Some((offsets, sizes))
}

/// Parsed AV1 `film_grain_params()` (spec 5.9.30). `apply_grain == false` means no
/// synthesis. When `update_grain == false` the coefficients are copied from the
/// reference frame `ref_idx` at apply time (only `seed` is coded); otherwise every
/// field below is coded in the frame header.
#[derive(Debug, Clone, Copy, Default)]
pub struct Av1FilmGrain {
    pub apply_grain: bool,
    pub seed: u16,
    pub update_grain: bool,
    pub ref_idx: u8,
    pub num_y_points: usize,
    pub y_points: [[u8; 2]; 14],
    pub chroma_scaling_from_luma: bool,
    pub num_uv_points: [usize; 2],
    pub uv_points: [[[u8; 2]; 10]; 2],
    pub scaling_shift: u8,
    pub ar_coeff_lag: usize,
    pub ar_coeffs_y: [i8; 24],
    pub ar_coeffs_uv: [[i8; 28]; 2],
    pub ar_coeff_shift: u8,
    pub grain_scale_shift: u8,
    pub uv_mult: [i32; 2],
    pub uv_luma_mult: [i32; 2],
    pub uv_offset: [i32; 2],
    pub overlap_flag: bool,
    pub clip_to_restricted_range: bool,
}

/// Parse `film_grain_params()` (spec 5.9.30) from the frame header bit position.
/// Untrusted input: an out-of-range point count fails the parse (`None`).
fn parse_av1_film_grain(
    br: &mut BitReader,
    seq: &Av1SequenceHeader,
    frame_type: u8,
    show_frame: bool,
    showable_frame: bool,
) -> Option<Av1FilmGrain> {
    let mut fg = Av1FilmGrain::default();
    if !seq.film_grain_params_present || (!show_frame && !showable_frame) {
        return Some(fg);
    }
    fg.apply_grain = br.read_bit()? == 1;
    if !fg.apply_grain {
        return Some(fg);
    }
    fg.seed = br.read_bits(16)? as u16;
    fg.update_grain = if frame_type == AV1_FRAME_TYPE_INTER {
        br.read_bit()? == 1
    } else {
        true
    };
    if !fg.update_grain {
        fg.ref_idx = br.read_bits(3)? as u8;
        return Some(fg);
    }
    let num_y = br.read_bits(4)? as usize;
    if num_y > 14 {
        return None;
    }
    fg.num_y_points = num_y;
    for i in 0..num_y {
        fg.y_points[i][0] = br.read_bits(8)? as u8;
        if i != 0 && fg.y_points[i - 1][0] >= fg.y_points[i][0] {
            return None;
        }
        fg.y_points[i][1] = br.read_bits(8)? as u8;
    }
    let mono = seq.color.mono_chrome;
    fg.chroma_scaling_from_luma = if mono { false } else { br.read_bit()? == 1 };
    let ss_x = seq.color.subsampling_x == 1;
    let ss_y = seq.color.subsampling_y == 1;
    if mono || fg.chroma_scaling_from_luma || (ss_x && ss_y && num_y == 0) {
        fg.num_uv_points = [0, 0];
    } else {
        for pl in 0..2 {
            let n = br.read_bits(4)? as usize;
            if n > 10 {
                return None;
            }
            fg.num_uv_points[pl] = n;
            for i in 0..n {
                fg.uv_points[pl][i][0] = br.read_bits(8)? as u8;
                if i != 0 && fg.uv_points[pl][i - 1][0] >= fg.uv_points[pl][i][0] {
                    return None;
                }
                fg.uv_points[pl][i][1] = br.read_bits(8)? as u8;
            }
        }
    }
    if ss_x && ss_y && (fg.num_uv_points[0] != 0) != (fg.num_uv_points[1] != 0) {
        return None;
    }
    fg.scaling_shift = br.read_bits(2)? as u8 + 8;
    fg.ar_coeff_lag = br.read_bits(2)? as usize;
    let num_y_pos = 2 * fg.ar_coeff_lag * (fg.ar_coeff_lag + 1);
    if num_y != 0 {
        for coefficient in &mut fg.ar_coeffs_y[..num_y_pos] {
            *coefficient = (br.read_bits(8)? as i32 - 128) as i8;
        }
    }
    for pl in 0..2 {
        if fg.num_uv_points[pl] != 0 || fg.chroma_scaling_from_luma {
            let num_uv_pos = num_y_pos + (num_y != 0) as usize;
            for coefficient in &mut fg.ar_coeffs_uv[pl][..num_uv_pos] {
                *coefficient = (br.read_bits(8)? as i32 - 128) as i8;
            }
        }
    }
    fg.ar_coeff_shift = br.read_bits(2)? as u8 + 6;
    fg.grain_scale_shift = br.read_bits(2)? as u8;
    for pl in 0..2 {
        if fg.num_uv_points[pl] != 0 {
            fg.uv_mult[pl] = br.read_bits(8)? as i32 - 128;
            fg.uv_luma_mult[pl] = br.read_bits(8)? as i32 - 128;
            fg.uv_offset[pl] = br.read_bits(9)? as i32 - 256;
        }
    }
    fg.overlap_flag = br.read_bit()? == 1;
    fg.clip_to_restricted_range = br.read_bit()? == 1;
    Some(fg)
}

/// `quantization_params()` (spec 5.9.12). `num_planes` and `separate_uv_delta_q`
/// come from the sequence header's color config.
fn parse_av1_quantization(
    br: &mut BitReader,
    num_planes: u8,
    separate_uv_delta_q: bool,
) -> Option<Av1Quantization> {
    let base_q_idx = br.read_bits(8)? as u8;
    let delta_q_y_dc = read_delta_q(br)?;
    let mut diff_uv_delta = false;
    let (mut du_dc, mut du_ac, mut dv_dc, mut dv_ac) = (0i8, 0i8, 0i8, 0i8);
    if num_planes > 1 {
        if separate_uv_delta_q {
            diff_uv_delta = br.read_bit()? == 1;
        }
        du_dc = read_delta_q(br)?;
        du_ac = read_delta_q(br)?;
        if diff_uv_delta {
            dv_dc = read_delta_q(br)?;
            dv_ac = read_delta_q(br)?;
        } else {
            dv_dc = du_dc;
            dv_ac = du_ac;
        }
    }
    let using_qmatrix = br.read_bit()? == 1;
    let (mut qm_y, mut qm_u, mut qm_v) = (0u8, 0u8, 0u8);
    if using_qmatrix {
        qm_y = br.read_bits(4)? as u8;
        qm_u = br.read_bits(4)? as u8;
        qm_v = if !separate_uv_delta_q {
            qm_u
        } else {
            br.read_bits(4)? as u8
        };
    }
    Some(Av1Quantization {
        base_q_idx,
        delta_q_y_dc,
        delta_q_u_dc: du_dc,
        delta_q_u_ac: du_ac,
        delta_q_v_dc: dv_dc,
        delta_q_v_ac: dv_ac,
        using_qmatrix,
        diff_uv_delta,
        qm_y,
        qm_u,
        qm_v,
    })
}

// Segmentation feature bit widths / signedness / max (spec 5.9.14).
const AV1_SEG_LVL_MAX: usize = 8;
const AV1_SEG_FEATURE_BITS: [u32; AV1_SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
const AV1_SEG_FEATURE_SIGNED: [bool; AV1_SEG_LVL_MAX] =
    [true, true, true, true, true, false, false, false];
const AV1_SEG_FEATURE_MAX: [i32; AV1_SEG_LVL_MAX] = [255, 63, 63, 63, 63, 7, 0, 0];

/// `segmentation_params()` (spec 5.9.14). `primary_ref_none` selects the
/// setup-past-independence defaults (no update-data path). When segmentation is
/// enabled without re-coding the data (inter, primary ref present), the feature
/// values come from `previous`, the primary reference frame's saved values.
pub(crate) fn parse_av1_segmentation(
    br: &mut BitReader,
    primary_ref_none: bool,
    previous: &Av1InheritedParams,
) -> Option<Av1Segmentation> {
    let enabled = br.read_bit()? == 1;
    let mut seg = Av1Segmentation {
        enabled,
        update_map: false,
        temporal_update: false,
        update_data: false,
        feature_enabled: [0; AV1_NUM_REF_FRAMES],
        feature_data: [[0; 8]; AV1_NUM_REF_FRAMES],
    };
    if !enabled {
        return Some(seg);
    }
    if primary_ref_none {
        seg.update_map = true;
        seg.temporal_update = false;
        seg.update_data = true;
    } else {
        seg.update_map = br.read_bit()? == 1;
        if seg.update_map {
            seg.temporal_update = br.read_bit()? == 1;
        }
        seg.update_data = br.read_bit()? == 1;
    }
    if !seg.update_data {
        seg.feature_enabled = previous.segmentation_feature_enabled;
        seg.feature_data = previous.segmentation_feature_data;
    } else {
        for s in 0..AV1_NUM_REF_FRAMES {
            for (j, &bits) in AV1_SEG_FEATURE_BITS.iter().enumerate() {
                let feature_value;
                let feature_enabled = br.read_bit()? == 1;
                if feature_enabled {
                    seg.feature_enabled[s] |= 1 << j;
                    let limit = AV1_SEG_FEATURE_MAX[j];
                    if AV1_SEG_FEATURE_SIGNED[j] {
                        let v = read_su(br, bits + 1)?;
                        feature_value = v.clamp(-limit, limit);
                    } else if bits == 0 {
                        feature_value = 0;
                    } else {
                        let v = br.read_bits(bits)? as i32;
                        feature_value = v.clamp(0, limit);
                    }
                } else {
                    feature_value = 0;
                }
                seg.feature_data[s][j] = feature_value as i16;
            }
        }
    }
    Some(seg)
}

/// `loop_filter_params()` (spec 5.9.11). Deltas a frame does not re-code keep
/// `previous`, the primary reference frame's saved values.
pub(crate) fn parse_av1_loop_filter(
    br: &mut BitReader,
    num_planes: u8,
    coded_lossless: bool,
    allow_intrabc: bool,
    previous: &Av1InheritedParams,
) -> Option<Av1LoopFilter> {
    let mut lf = Av1LoopFilter {
        level: [0; 4],
        sharpness: 0,
        delta_enabled: true,
        delta_update: false,
        ref_deltas: previous.loop_filter_ref_deltas,
        mode_deltas: previous.loop_filter_mode_deltas,
    };
    if coded_lossless || allow_intrabc {
        // Filtering disabled; the spec resets the deltas to their defaults.
        lf.delta_enabled = false;
        lf.ref_deltas = AV1_DEFAULT_LF_REF_DELTAS;
        lf.mode_deltas = [0, 0];
        return Some(lf);
    }
    lf.level[0] = br.read_bits(6)? as u8;
    lf.level[1] = br.read_bits(6)? as u8;
    if num_planes > 1 && (lf.level[0] != 0 || lf.level[1] != 0) {
        lf.level[2] = br.read_bits(6)? as u8;
        lf.level[3] = br.read_bits(6)? as u8;
    }
    lf.sharpness = br.read_bits(3)? as u8;
    lf.delta_enabled = br.read_bit()? == 1;
    if lf.delta_enabled {
        lf.delta_update = br.read_bit()? == 1;
        if lf.delta_update {
            for delta in &mut lf.ref_deltas {
                if br.read_bit()? == 1 {
                    *delta = read_su(br, 7)? as i8;
                }
            }
            for delta in &mut lf.mode_deltas {
                if br.read_bit()? == 1 {
                    *delta = read_su(br, 7)? as i8;
                }
            }
        }
    }
    Some(lf)
}

/// `cdef_params()` (spec 5.9.19).
pub(crate) fn parse_av1_cdef(
    br: &mut BitReader,
    num_planes: u8,
    enable_cdef: bool,
    coded_lossless: bool,
    allow_intrabc: bool,
) -> Option<Av1Cdef> {
    let mut cdef = Av1Cdef {
        damping_minus_3: 0,
        bits: 0,
        y_pri: [0; 8],
        y_sec: [0; 8],
        uv_pri: [0; 8],
        uv_sec: [0; 8],
    };
    if coded_lossless || allow_intrabc || !enable_cdef {
        // Single default filter, all zero.
        return Some(cdef);
    }
    cdef.damping_minus_3 = br.read_bits(2)? as u8;
    cdef.bits = br.read_bits(2)? as u8;
    // secondary strengths stay as coded, the driver maps a coded 3 to strength 4
    for i in 0..(1usize << cdef.bits) {
        cdef.y_pri[i] = br.read_bits(4)? as u8;
        cdef.y_sec[i] = br.read_bits(2)? as u8;
        if num_planes > 1 {
            cdef.uv_pri[i] = br.read_bits(4)? as u8;
            cdef.uv_sec[i] = br.read_bits(2)? as u8;
        }
    }
    Some(cdef)
}

// Loop-restoration types (spec 6.10.15). Remap table applied to the coded 2 bits.
const AV1_REMAP_LR_TYPE: [u8; 4] = [0, 3, 1, 2]; // {NONE, SWITCHABLE, WIENER, SGRPROJ}

/// `lr_params()` (spec 5.9.20). `subsampling` = (subsampling_x, subsampling_y).
fn parse_av1_loop_restoration(
    br: &mut BitReader,
    num_planes: u8,
    use_128x128: bool,
    enable_restoration: bool,
    all_lossless: bool,
    allow_intrabc: bool,
    subsampling: (u8, u8),
) -> Option<Av1LoopRestoration> {
    let mut lr = Av1LoopRestoration {
        frame_restoration_type: [0; 3],
        // `StdVideoAV1LoopRestoration::LoopRestorationSize` is NOT the pixel unit
        // size (64/128/256): the Vulkan Std encodes it as `1 + lr_unit_shift` for
        // luma and `1 + lr_unit_shift - lr_uv_shift` for chroma (values 1..3), the
        // same encoding ffmpeg's Vulkan AV1 hwaccel passes. Passing the raw pixel
        // size mis-configures the driver's restoration and corrupts the whole
        // decode (even planes with RESTORE_NONE). Default (no LR) is `1 + 0`.
        loop_restoration_size: [1, 1, 1],
        uses_lr: false,
        uses_chroma_lr: false,
    };
    if all_lossless || allow_intrabc || !enable_restoration {
        return Some(lr);
    }
    let mut uses_lr = false;
    let mut uses_chroma_lr = false;
    let planes = &mut lr.frame_restoration_type[..num_planes as usize];
    for (plane, restoration_type) in planes.iter_mut().enumerate() {
        let lr_type = br.read_bits(2)?;
        *restoration_type = AV1_REMAP_LR_TYPE[lr_type as usize];
        if *restoration_type != 0 {
            uses_lr = true;
            if plane > 0 {
                uses_chroma_lr = true;
            }
        }
    }
    lr.uses_lr = uses_lr;
    lr.uses_chroma_lr = uses_chroma_lr;
    if uses_lr {
        let mut lr_unit_shift;
        if use_128x128 {
            lr_unit_shift = br.read_bit()? + 1;
        } else {
            lr_unit_shift = br.read_bit()?;
            if lr_unit_shift != 0 {
                let lr_unit_extra_shift = br.read_bit()?;
                lr_unit_shift += lr_unit_extra_shift;
            }
        }
        lr.loop_restoration_size[0] = (1 + lr_unit_shift) as u16;
        let lr_uv_shift = if subsampling.0 != 0 && subsampling.1 != 0 && uses_chroma_lr {
            br.read_bit()?
        } else {
            0
        };
        // Chroma unit size in the same `1 + shift` encoding, reduced by lr_uv_shift.
        let uv_size = (1 + lr_unit_shift - lr_uv_shift) as u16;
        lr.loop_restoration_size[1] = uv_size;
        lr.loop_restoration_size[2] = uv_size;
    }
    Some(lr)
}

/// Decode one global-motion parameter (spec 5.9.25 read_global_param + the
/// signed-subexp helpers 5.9.26-5.9.28), relative to `ref_val`.
fn read_global_param(
    br: &mut BitReader,
    gm_type: u8,
    idx: usize,
    ref_val: i32,
    allow_high_precision_mv: bool,
) -> Option<i32> {
    // Bit width per parameter (spec 5.9.25).
    const GM_ABS_TRANS_BITS: u32 = 12;
    const GM_ABS_TRANS_ONLY_BITS: u32 = 9;
    const GM_ABS_ALPHA_BITS: u32 = 12;
    const GM_ALPHA_PREC_BITS: u32 = 15;
    const GM_TRANS_PREC_BITS: u32 = 6;
    const GM_TRANS_ONLY_PREC_BITS: u32 = 3;
    const WARPEDMODEL_PREC_BITS: u32 = 16;

    let (abs_bits, prec_bits) = if idx >= 2 {
        (GM_ABS_ALPHA_BITS, GM_ALPHA_PREC_BITS)
    } else if gm_type == AV1_GM_TRANSLATION {
        let precision_reduction = u32::from(!allow_high_precision_mv);
        (
            GM_ABS_TRANS_ONLY_BITS - precision_reduction,
            GM_TRANS_ONLY_PREC_BITS - precision_reduction,
        )
    } else {
        (GM_ABS_TRANS_BITS, GM_TRANS_PREC_BITS)
    };
    let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
    let round = if idx % 3 == 2 {
        1i32 << WARPEDMODEL_PREC_BITS
    } else {
        0
    };
    let sub = if idx % 3 == 2 { 1i32 << prec_bits } else { 0 };
    let mx = 1i32 << abs_bits;
    let r = (ref_val >> prec_diff) - sub;
    let v = decode_signed_subexp_with_ref(br, -mx, mx + 1, r)?;
    Some((v << prec_diff) + round)
}

/// `decode_signed_subexp_with_ref` (spec 5.9.27).
fn decode_signed_subexp_with_ref(br: &mut BitReader, low: i32, high: i32, r: i32) -> Option<i32> {
    let x = decode_unsigned_subexp_with_ref(br, (high - low) as u32, (r - low) as u32)?;
    Some(x as i32 + low)
}

/// `decode_unsigned_subexp_with_ref` (spec 5.9.28) + `inverse_recenter` (5.9.29).
fn decode_unsigned_subexp_with_ref(br: &mut BitReader, mx: u32, r: u32) -> Option<u32> {
    let v = decode_subexp(br, mx)?;
    if (r << 1) <= mx {
        Some(inverse_recenter(r, v))
    } else {
        Some(mx - 1 - inverse_recenter(mx - 1 - r, v))
    }
}

fn inverse_recenter(r: u32, v: u32) -> u32 {
    if v > 2 * r {
        v
    } else if v & 1 != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

/// `decode_subexp` (spec 5.9.26).
fn decode_subexp(br: &mut BitReader, num_syms: u32) -> Option<u32> {
    let mut i = 0u32;
    let mut mk = 0u32;
    let k = 3u32;
    loop {
        let b2 = if i != 0 { k + i - 1 } else { k };
        let a = 1u32 << b2;
        if num_syms <= mk + 3 * a {
            let subexp_final_bits = read_ns(br, num_syms - mk)?;
            return Some(subexp_final_bits + mk);
        } else {
            let subexp_more_bits = br.read_bit()?;
            if subexp_more_bits != 0 {
                i += 1;
                mk += a;
            } else {
                let subexp_bits = br.read_bits(b2)?;
                return Some(subexp_bits + mk);
            }
        }
    }
}

/// `global_motion_params()` (spec 5.9.24). `previous_gm_params` is PrevGmParams:
/// the primary reference frame's saved models, identity without one.
pub(crate) fn parse_av1_global_motion(
    br: &mut BitReader,
    frame_is_intra: bool,
    allow_high_precision_mv: bool,
    previous_gm_params: &[[i32; 6]; AV1_NUM_REF_FRAMES],
) -> Option<Av1GlobalMotion> {
    let identity = av1_default_warp_params();
    let mut gm = Av1GlobalMotion {
        gm_type: [AV1_GM_IDENTITY; AV1_NUM_REF_FRAMES],
        gm_params: [identity; AV1_NUM_REF_FRAMES],
    };
    if frame_is_intra {
        return Some(gm);
    }
    // Reference frames LAST(1)..=ALTREF(7).
    for (r#ref, prev) in previous_gm_params.iter().enumerate().skip(1) {
        let mut gm_type = AV1_GM_IDENTITY;
        let is_global = br.read_bit()? == 1;
        if is_global {
            let is_rot_zoom = br.read_bit()? == 1;
            if is_rot_zoom {
                gm_type = AV1_GM_ROTZOOM;
            } else {
                let is_translation = br.read_bit()? == 1;
                gm_type = if is_translation {
                    AV1_GM_TRANSLATION
                } else {
                    AV1_GM_AFFINE
                };
            }
        }
        gm.gm_type[r#ref] = gm_type;
        let mut read =
            |idx: usize| read_global_param(br, gm_type, idx, prev[idx], allow_high_precision_mv);
        if gm_type >= AV1_GM_ROTZOOM {
            gm.gm_params[r#ref][2] = read(2)?;
            gm.gm_params[r#ref][3] = read(3)?;
            if gm_type == AV1_GM_AFFINE {
                gm.gm_params[r#ref][4] = read(4)?;
                gm.gm_params[r#ref][5] = read(5)?;
            } else {
                gm.gm_params[r#ref][4] = -gm.gm_params[r#ref][3];
                gm.gm_params[r#ref][5] = gm.gm_params[r#ref][2];
            }
        }
        if gm_type >= AV1_GM_TRANSLATION {
            gm.gm_params[r#ref][0] = read(0)?;
            gm.gm_params[r#ref][1] = read(1)?;
        }
    }
    Some(gm)
}

/// The identity warp model (spec 7.10.1): scale terms 1<<PREC, rest 0.
pub(crate) fn av1_default_warp_params() -> [i32; 6] {
    let one = 1i32 << AV1_WARPEDMODEL_PREC_BITS;
    [0, 0, one, 0, 0, one]
}

/// `get_relative_dist(a, b)` (spec 5.9.3): the wrapped order-hint distance.
pub(crate) fn av1_relative_dist(order_hint_bits: u32, a: i32, b: i32) -> i32 {
    if order_hint_bits == 0 {
        return 0;
    }
    let diff = a - b;
    let m = 1i32 << (order_hint_bits - 1);
    (diff & (m - 1)) - (diff & m)
}

fn av1_frame_refs(
    distances: &[i32; AV1_NUM_REF_FRAMES],
    last_frame_idx: usize,
    gold_frame_idx: usize,
) -> [i8; AV1_REFS_PER_FRAME] {
    const LAST: usize = 0;
    const LAST2: usize = 1;
    const LAST3: usize = 2;
    const GOLDEN: usize = 3;
    const BWDREF: usize = 4;
    const ALTREF2: usize = 5;
    const ALTREF: usize = 6;
    let mut names: [Option<usize>; AV1_REFS_PER_FRAME] = [None; AV1_REFS_PER_FRAME];
    names[LAST] = Some(last_frame_idx);
    names[GOLDEN] = Some(gold_frame_idx);

    // set_frame_refs() (AV1 spec 7.8) takes the last slot of equal latest hints and the first of equal earliest
    let distance = |&slot: &usize| distances[slot];
    let unused = |names: &[Option<usize>; AV1_REFS_PER_FRAME]| {
        let names = *names;
        (0..AV1_NUM_REF_FRAMES).filter(move |&slot| !names.contains(&Some(slot)))
    };
    let backward = |slot: &usize| distances[*slot] >= 0;
    let forward = |slot: &usize| distances[*slot] < 0;
    names[ALTREF] = unused(&names).filter(backward).max_by_key(distance);
    names[BWDREF] = unused(&names).filter(backward).min_by_key(distance);
    names[ALTREF2] = unused(&names).filter(backward).min_by_key(distance);
    for name in [LAST2, LAST3, BWDREF, ALTREF2, ALTREF] {
        if names[name].is_none() {
            names[name] = unused(&names).filter(forward).max_by_key(distance);
        }
    }
    let earliest = (0..AV1_NUM_REF_FRAMES)
        .min_by_key(distance)
        .expect("AV1 has eight reference slots");
    names.map(|slot| slot.unwrap_or(earliest) as i8)
}

/// The leading fields of an AV1 frame header (spec 5.9.2), enough to classify a
/// coded frame by type and whether it is shown. The full uncompressed header
/// (frame size, tile info, quant, loop filter, ...) belongs to the DPB decode
/// path.
#[derive(Debug, Clone, Copy)]
pub struct Av1FrameLead {
    pub show_existing_frame: bool,
    /// Frame type when directly coded; `0xff` for a `show_existing_frame` (the
    /// type comes from the referenced slot, unknown from the header alone).
    pub frame_type: u8,
    pub show_frame: bool,
}

/// Parse the leading fields of a frame header / frame OBU payload. `seq` gives
/// the context (reduced header, frame-id presence) needed to place the reader.
pub fn parse_av1_frame_lead(payload: &[u8], seq: &Av1SequenceHeader) -> Option<Av1FrameLead> {
    let mut br = BitReader::new(payload);
    if seq.reduced_still_picture_header {
        return Some(Av1FrameLead {
            show_existing_frame: false,
            frame_type: AV1_FRAME_TYPE_KEY,
            show_frame: true,
        });
    }
    let show_existing_frame = br.read_bit()? == 1;
    if show_existing_frame {
        br.read_bits(3)?; // frame_to_show_map_idx
                          // decoder_model temporal_point_info is skipped: this classifier does
                          // not target streams that carry a decoder model.
        if seq.frame_id_numbers_present_flag {
            let id_len = seq.additional_frame_id_length_minus_1 as u32
                + seq.delta_frame_id_length_minus_2 as u32
                + 3;
            br.read_bits(id_len)?; // display_frame_id
        }
        return Some(Av1FrameLead {
            show_existing_frame: true,
            frame_type: 0xff,
            show_frame: true,
        });
    }
    let frame_type = br.read_bits(2)? as u8;
    let show_frame = br.read_bit()? == 1;
    Some(Av1FrameLead {
        show_existing_frame: false,
        frame_type,
        show_frame,
    })
}

/// Parse the AV1 uncompressed frame header (spec 5.9.2) from a frame /
/// frame-header OBU payload, with the sequence header and current reference
/// state for context. Returns the parsed header including the byte length of the
/// header (where the tile group begins in an `OBU_FRAME`).
pub fn parse_av1_frame_header(
    payload: &[u8],
    seq: &Av1SequenceHeader,
    refs: &Av1RefFrames,
) -> Option<Av1FrameHeader> {
    let layers_have_decoder_models = seq.decoder_model.is_some_and(|model| {
        model
            .modelled_operating_points
            .iter()
            .flatten()
            .any(|&operating_point_idc| operating_point_idc != 0)
    });
    // the payload alone does not name its layer, which decides how many removal times it codes
    if layers_have_decoder_models {
        return None;
    }
    parse_av1_layer_frame_header(payload, None, seq, refs)
}

pub(crate) fn parse_av1_layer_frame_header(
    payload: &[u8],
    extension: Option<ObuExtension>,
    seq: &Av1SequenceHeader,
    refs: &Av1RefFrames,
) -> Option<Av1FrameHeader> {
    // spec 5.3.1: an OBU without an extension header is in temporal and spatial layer 0
    let layer = extension.unwrap_or(ObuExtension {
        temporal_id: 0,
        spatial_id: 0,
    });
    let frame_id_bits = seq.frame_id_numbers_present_flag.then(|| {
        u32::from(seq.additional_frame_id_length_minus_1)
            + u32::from(seq.delta_frame_id_length_minus_2)
            + 3
    });
    let presentation_time_bits = seq
        .decoder_model
        .and_then(|model| model.frame_presentation_time_length)
        .map(u32::from);
    let mut br = BitReader::new(payload);
    let order_hint_bits = seq.order_hint_bits as u32;
    let num_planes = seq.color.num_planes;
    let all_frames: u8 = 0xff;

    let mut fh = Av1FrameHeader {
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type: AV1_FRAME_TYPE_KEY,
        frame_is_intra: true,
        show_frame: true,
        showable_frame: false,
        error_resilient_mode: false,
        disable_cdf_update: false,
        allow_screen_content_tools: false,
        force_integer_mv: false,
        current_frame_id: 0,
        frame_size_override_flag: false,
        order_hint: 0,
        primary_ref_frame: AV1_PRIMARY_REF_NONE,
        refresh_frame_flags: 0,
        frame_refs_short_signaling: false,
        ref_frame_idx: [-1; AV1_REFS_PER_FRAME],
        frame_width: 0,
        frame_height: 0,
        upscaled_width: 0,
        render_width: 0,
        render_height: 0,
        use_superres: false,
        superres_denom: 8,
        mi_cols: 0,
        mi_rows: 0,
        allow_high_precision_mv: false,
        interpolation_filter: 0,
        is_motion_mode_switchable: false,
        use_ref_frame_mvs: false,
        disable_frame_end_update_cdf: false,
        allow_intrabc: false,
        reduced_tx_set: false,
        tx_mode: 0,
        reference_select: false,
        skip_mode_present: false,
        skip_mode_frame: [0, 0],
        allow_warped_motion: false,
        delta_q_present: false,
        delta_q_res: 0,
        delta_lf_present: false,
        delta_lf_res: 0,
        delta_lf_multi: false,
        coded_lossless: false,
        all_lossless: false,
        tile: Av1TileInfo {
            uniform_spacing: true,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            tile_cols: 1,
            tile_rows: 1,
            context_update_tile_id: 0,
            tile_size_bytes: 1,
            mi_col_starts: alloc::vec::Vec::new(),
            mi_row_starts: alloc::vec::Vec::new(),
            width_in_sbs_minus_1: alloc::vec::Vec::new(),
            height_in_sbs_minus_1: alloc::vec::Vec::new(),
        },
        quant: Av1Quantization {
            base_q_idx: 0,
            delta_q_y_dc: 0,
            delta_q_u_dc: 0,
            delta_q_u_ac: 0,
            delta_q_v_dc: 0,
            delta_q_v_ac: 0,
            using_qmatrix: false,
            diff_uv_delta: false,
            qm_y: 0,
            qm_u: 0,
            qm_v: 0,
        },
        seg: Av1Segmentation {
            enabled: false,
            update_map: false,
            temporal_update: false,
            update_data: false,
            feature_enabled: [0; AV1_NUM_REF_FRAMES],
            feature_data: [[0; 8]; AV1_NUM_REF_FRAMES],
        },
        lf: Av1LoopFilter {
            level: [0; 4],
            sharpness: 0,
            delta_enabled: false,
            delta_update: false,
            ref_deltas: AV1_DEFAULT_LF_REF_DELTAS,
            mode_deltas: [0, 0],
        },
        cdef: Av1Cdef {
            damping_minus_3: 0,
            bits: 0,
            y_pri: [0; 8],
            y_sec: [0; 8],
            uv_pri: [0; 8],
            uv_sec: [0; 8],
        },
        lr: Av1LoopRestoration {
            frame_restoration_type: [0; 3],
            loop_restoration_size: [0; 3],
            uses_lr: false,
            uses_chroma_lr: false,
        },
        gm: Av1GlobalMotion {
            gm_type: [AV1_GM_IDENTITY; AV1_NUM_REF_FRAMES],
            gm_params: [av1_default_warp_params(); AV1_NUM_REF_FRAMES],
        },
        film_grain: Av1FilmGrain::default(),
        header_byte_len: 0,
    };

    if seq.reduced_still_picture_header {
        // frame_type / show / intra already at their defaults (KEY, shown, intra).
    } else {
        fh.show_existing_frame = br.read_bit()? == 1;
        if fh.show_existing_frame {
            fh.frame_to_show_map_idx = br.read_bits(3)? as u8;
            if let Some(bits) = presentation_time_bits {
                br.read_bits(bits)?; // frame_presentation_time
            }
            if let Some(bits) = frame_id_bits {
                br.read_bits(bits)?; // display_frame_id
            }
            fh.frame_type = refs.frame_type[fh.frame_to_show_map_idx as usize];
            fh.header_byte_len = br.bit_pos().div_ceil(8);
            return Some(fh);
        }
        fh.frame_type = br.read_bits(2)? as u8;
        fh.frame_is_intra =
            fh.frame_type == AV1_FRAME_TYPE_KEY || fh.frame_type == AV1_FRAME_TYPE_INTRA_ONLY;
        fh.show_frame = br.read_bit()? == 1;
        if let (true, Some(bits)) = (fh.show_frame, presentation_time_bits) {
            br.read_bits(bits)?; // frame_presentation_time
        }
        if fh.show_frame {
            fh.showable_frame = fh.frame_type != AV1_FRAME_TYPE_KEY;
        } else {
            fh.showable_frame = br.read_bit()? == 1;
        }
        if fh.frame_type == AV1_FRAME_TYPE_SWITCH
            || (fh.frame_type == AV1_FRAME_TYPE_KEY && fh.show_frame)
        {
            fh.error_resilient_mode = true;
        } else {
            fh.error_resilient_mode = br.read_bit()? == 1;
        }
    }

    fh.disable_cdf_update = br.read_bit()? == 1;
    fh.allow_screen_content_tools =
        if seq.seq_force_screen_content_tools == SELECT_SCREEN_CONTENT_TOOLS {
            br.read_bit()? == 1
        } else {
            seq.seq_force_screen_content_tools != 0
        };
    if fh.allow_screen_content_tools {
        if seq.seq_force_integer_mv == SELECT_INTEGER_MV {
            fh.force_integer_mv = br.read_bit()? == 1;
        } else {
            fh.force_integer_mv = seq.seq_force_integer_mv != 0;
        }
    }
    if fh.frame_is_intra {
        fh.force_integer_mv = true;
    }

    if let Some(bits) = frame_id_bits {
        fh.current_frame_id = br.read_bits(bits)?;
    }

    fh.frame_size_override_flag = if fh.frame_type == AV1_FRAME_TYPE_SWITCH {
        true
    } else if seq.reduced_still_picture_header {
        false
    } else {
        br.read_bit()? == 1
    };

    fh.order_hint = br.read_bits(order_hint_bits)? as u8;

    fh.primary_ref_frame = if fh.frame_is_intra || fh.error_resilient_mode {
        AV1_PRIMARY_REF_NONE
    } else {
        br.read_bits(3)? as u8
    };

    if let Some(model) = &seq.decoder_model {
        let buffer_removal_time_present_flag = br.read_bit()? == 1;
        if buffer_removal_time_present_flag {
            for &operating_point_idc in model.modelled_operating_points.iter().flatten() {
                if layer.in_operating_point(operating_point_idc) {
                    br.read_bits(u32::from(model.buffer_removal_time_length))?;
                }
            }
        }
    }

    fh.refresh_frame_flags = if fh.frame_type == AV1_FRAME_TYPE_SWITCH
        || (fh.frame_type == AV1_FRAME_TYPE_KEY && fh.show_frame)
    {
        all_frames
    } else {
        br.read_bits(8)? as u8
    };

    // ref_order_hint: only signaled for error-resilient streams with order hints.
    if (!fh.frame_is_intra || fh.refresh_frame_flags != all_frames)
        && fh.error_resilient_mode
        && seq.enable_order_hint
    {
        for _ in 0..AV1_NUM_REF_FRAMES {
            br.read_bits(order_hint_bits)?; // ref_order_hint[i] (used only to refresh state)
        }
    }

    // Frame size + render size (+ superres), and reference selection.
    let read_frame_and_render_size = |br: &mut BitReader, fh: &mut Av1FrameHeader| -> Option<()> {
        // frame_size()
        if fh.frame_size_override_flag {
            let n = seq.frame_width_bits_minus_1 as u32 + 1;
            let m = seq.frame_height_bits_minus_1 as u32 + 1;
            fh.frame_width = br.read_bits(n)? + 1;
            fh.frame_height = br.read_bits(m)? + 1;
        } else {
            fh.frame_width = seq.max_frame_width_minus_1 + 1;
            fh.frame_height = seq.max_frame_height_minus_1 + 1;
        }
        // superres_params()
        fh.use_superres = if seq.enable_superres {
            br.read_bit()? == 1
        } else {
            false
        };
        if fh.use_superres {
            let coded_denom = br.read_bits(3)?;
            fh.superres_denom = (coded_denom + 9) as u8;
        } else {
            fh.superres_denom = 8;
        }
        fh.upscaled_width = fh.frame_width;
        fh.frame_width =
            (fh.upscaled_width * 8 + (fh.superres_denom as u32 / 2)) / fh.superres_denom as u32;
        // render_size()
        if br.read_bit()? == 1 {
            fh.render_width = br.read_bits(16)? + 1;
            fh.render_height = br.read_bits(16)? + 1;
        } else {
            fh.render_width = fh.upscaled_width;
            fh.render_height = fh.frame_height;
        }
        // compute_image_size()
        fh.mi_cols = 2 * ((fh.frame_width + 7) >> 3);
        fh.mi_rows = 2 * ((fh.frame_height + 7) >> 3);
        Some(())
    };

    if fh.frame_is_intra {
        read_frame_and_render_size(&mut br, &mut fh)?;
        if fh.allow_screen_content_tools && fh.upscaled_width == fh.frame_width {
            fh.allow_intrabc = br.read_bit()? == 1;
        }
    } else {
        if seq.enable_order_hint {
            fh.frame_refs_short_signaling = br.read_bit()? == 1;
            if fh.frame_refs_short_signaling {
                let last_frame_idx = br.read_bits(3)? as usize;
                let gold_frame_idx = br.read_bits(3)? as usize;
                let distances = refs.order_hint.map(|hint| {
                    av1_relative_dist(order_hint_bits, i32::from(hint), i32::from(fh.order_hint))
                });
                fh.ref_frame_idx = av1_frame_refs(&distances, last_frame_idx, gold_frame_idx);
            }
        }
        for i in 0..AV1_REFS_PER_FRAME {
            if !fh.frame_refs_short_signaling {
                fh.ref_frame_idx[i] = br.read_bits(3)? as i8;
            }
            if seq.frame_id_numbers_present_flag {
                br.read_bits(u32::from(seq.delta_frame_id_length_minus_2) + 2)?;
                // delta_frame_id_minus_1
            }
        }
        if fh.frame_size_override_flag && !fh.error_resilient_mode {
            // frame_size_with_refs: found_ref loop. Not exercised by the fixture
            // (override is 0), but handle it via the reference dimensions.
            let mut found = false;
            for i in 0..AV1_REFS_PER_FRAME {
                if br.read_bit()? == 1 {
                    let slot = fh.ref_frame_idx[i] as usize;
                    if !refs.valid[slot] {
                        return None;
                    }
                    fh.upscaled_width = refs.upscaled_width[slot];
                    fh.frame_width = fh.upscaled_width;
                    fh.frame_height = refs.frame_height[slot];
                    fh.render_width = refs.render_width[slot];
                    fh.render_height = refs.render_height[slot];
                    found = true;
                    break;
                }
            }
            if found {
                // superres_params() + compute_image_size()
                fh.use_superres = if seq.enable_superres {
                    br.read_bit()? == 1
                } else {
                    false
                };
                if fh.use_superres {
                    let coded_denom = br.read_bits(3)?;
                    fh.superres_denom = (coded_denom + 9) as u8;
                } else {
                    fh.superres_denom = 8;
                }
                let up = fh.upscaled_width;
                fh.frame_width =
                    (up * 8 + (fh.superres_denom as u32 / 2)) / fh.superres_denom as u32;
                fh.mi_cols = 2 * ((fh.frame_width + 7) >> 3);
                fh.mi_rows = 2 * ((fh.frame_height + 7) >> 3);
            } else {
                read_frame_and_render_size(&mut br, &mut fh)?;
            }
        } else {
            read_frame_and_render_size(&mut br, &mut fh)?;
        }
        fh.allow_high_precision_mv = if fh.force_integer_mv {
            false
        } else {
            br.read_bit()? == 1
        };
        // read_interpolation_filter()
        if br.read_bit()? == 1 {
            fh.interpolation_filter = 4; // SWITCHABLE
        } else {
            fh.interpolation_filter = br.read_bits(2)? as u8;
        }
        fh.is_motion_mode_switchable = br.read_bit()? == 1;
        fh.use_ref_frame_mvs = if fh.error_resilient_mode || !seq.enable_ref_frame_mvs {
            false
        } else {
            br.read_bit()? == 1
        };
    }

    fh.disable_frame_end_update_cdf = if seq.reduced_still_picture_header || fh.disable_cdf_update {
        true
    } else {
        br.read_bit()? == 1
    };

    // setup_past_independence() or load_previous() (spec 5.9.2)
    let previous = if fh.primary_ref_frame == AV1_PRIMARY_REF_NONE {
        Av1InheritedParams::default()
    } else {
        let slot = fh.ref_frame_idx[fh.primary_ref_frame as usize] as usize;
        if !refs.valid[slot] {
            return None;
        }
        refs.inherited[slot]
    };

    // tile_info + quant + segmentation.
    fh.tile = parse_av1_tile_info(&mut br, fh.mi_cols, fh.mi_rows, seq.use_128x128_superblock)?;
    fh.quant = parse_av1_quantization(&mut br, num_planes, seq.color.separate_uv_delta_q)?;
    fh.seg = parse_av1_segmentation(
        &mut br,
        fh.primary_ref_frame == AV1_PRIMARY_REF_NONE,
        &previous,
    )?;

    // delta_q_params()
    if fh.quant.base_q_idx > 0 {
        fh.delta_q_present = br.read_bit()? == 1;
    }
    if fh.delta_q_present {
        fh.delta_q_res = br.read_bits(2)? as u8;
    }
    // delta_lf_params()
    if fh.delta_q_present {
        if !fh.allow_intrabc {
            fh.delta_lf_present = br.read_bit()? == 1;
        }
        if fh.delta_lf_present {
            fh.delta_lf_res = br.read_bits(2)? as u8;
            fh.delta_lf_multi = br.read_bit()? == 1;
        }
    }

    // CodedLossless / AllLossless (spec 5.9.2).
    let mut coded_lossless = true;
    for seg_id in 0..AV1_NUM_REF_FRAMES {
        let qindex = av1_seg_qindex(&fh.seg, fh.quant.base_q_idx, seg_id);
        let lossless = qindex == 0
            && fh.quant.delta_q_y_dc == 0
            && fh.quant.delta_q_u_ac == 0
            && fh.quant.delta_q_u_dc == 0
            && fh.quant.delta_q_v_ac == 0
            && fh.quant.delta_q_v_dc == 0;
        if !lossless {
            coded_lossless = false;
        }
    }
    fh.coded_lossless = coded_lossless;
    fh.all_lossless = coded_lossless && fh.frame_width == fh.upscaled_width;

    // loop_filter + cdef + lr.
    fh.lf = parse_av1_loop_filter(
        &mut br,
        num_planes,
        fh.coded_lossless,
        fh.allow_intrabc,
        &previous,
    )?;
    fh.cdef = parse_av1_cdef(
        &mut br,
        num_planes,
        seq.enable_cdef,
        fh.coded_lossless,
        fh.allow_intrabc,
    )?;
    fh.lr = parse_av1_loop_restoration(
        &mut br,
        num_planes,
        seq.use_128x128_superblock,
        seq.enable_restoration,
        fh.all_lossless,
        fh.allow_intrabc,
        (seq.color.subsampling_x, seq.color.subsampling_y),
    )?;

    // read_tx_mode()
    fh.tx_mode = if fh.coded_lossless {
        0 // ONLY_4X4
    } else if br.read_bit()? == 1 {
        2 // SELECT
    } else {
        1 // LARGEST
    };

    // frame_reference_mode()
    fh.reference_select = if fh.frame_is_intra {
        false
    } else {
        br.read_bit()? == 1
    };

    // skip_mode_params()
    let (skip_mode_allowed, skip_frames) =
        av1_skip_mode_allowed(&fh, refs, seq.enable_order_hint, order_hint_bits);
    fh.skip_mode_frame = skip_frames;
    if skip_mode_allowed {
        fh.skip_mode_present = br.read_bit()? == 1;
    }

    fh.allow_warped_motion =
        if fh.frame_is_intra || fh.error_resilient_mode || !seq.enable_warped_motion {
            false
        } else {
            br.read_bit()? == 1
        };
    fh.reduced_tx_set = br.read_bit()? == 1;

    fh.gm = parse_av1_global_motion(
        &mut br,
        fh.frame_is_intra,
        fh.allow_high_precision_mv,
        &previous.gm_params,
    )?;

    // film_grain_params() (spec 5.9.30): parsed into `fh.film_grain`. The hardware
    // decoder produces the grain-free reconstruction; grain is synthesized on the
    // decoded output at display time (see `apply_film_grain_nv12`).
    fh.film_grain = parse_av1_film_grain(
        &mut br,
        seq,
        fh.frame_type,
        fh.show_frame,
        fh.showable_frame,
    )?;

    // byte_alignment() before the tile group.
    fh.header_byte_len = br.bit_pos().div_ceil(8);
    Some(fh)
}

/// The qindex for a segment considering only the segmentation ALT_Q feature
/// (SEG_LVL_ALT_Q == 0), used for the CodedLossless test.
fn av1_seg_qindex(seg: &Av1Segmentation, base_q_idx: u8, seg_id: usize) -> i32 {
    if seg.enabled && (seg.feature_enabled[seg_id] & 1) != 0 {
        let data = seg.feature_data[seg_id][0] as i32;
        (base_q_idx as i32 + data).clamp(0, 255)
    } else {
        base_q_idx as i32
    }
}

/// `skip_mode_params()` allowed test + the two skip-mode reference frames (spec
/// 5.9.22). Returns (skipModeAllowed, SkipModeFrame).
fn av1_skip_mode_allowed(
    fh: &Av1FrameHeader,
    refs: &Av1RefFrames,
    enable_order_hint: bool,
    order_hint_bits: u32,
) -> (bool, [u8; 2]) {
    const LAST_FRAME: u8 = 1;
    if fh.frame_is_intra || !fh.reference_select || !enable_order_hint {
        return (false, [0, 0]);
    }
    let cur = fh.order_hint as i32;
    let mut forward_idx: i32 = -1;
    let mut backward_idx: i32 = -1;
    let mut forward_hint = 0i32;
    let mut backward_hint = 0i32;
    for (i, &slot) in fh.ref_frame_idx.iter().enumerate() {
        let ref_hint = refs.order_hint[slot as usize] as i32;
        if av1_relative_dist(order_hint_bits, ref_hint, cur) < 0 {
            if forward_idx < 0 || av1_relative_dist(order_hint_bits, ref_hint, forward_hint) > 0 {
                forward_idx = i as i32;
                forward_hint = ref_hint;
            }
        } else if av1_relative_dist(order_hint_bits, ref_hint, cur) > 0
            && (backward_idx < 0 || av1_relative_dist(order_hint_bits, ref_hint, backward_hint) < 0)
        {
            backward_idx = i as i32;
            backward_hint = ref_hint;
        }
    }
    if forward_idx < 0 {
        (false, [0, 0])
    } else if backward_idx >= 0 {
        let a = forward_idx.min(backward_idx) as u8;
        let b = forward_idx.max(backward_idx) as u8;
        (true, [LAST_FRAME + a, LAST_FRAME + b])
    } else {
        // Only a forward reference: find a second forward one.
        let mut second_forward_idx: i32 = -1;
        let mut second_forward_hint = 0i32;
        for (i, &slot) in fh.ref_frame_idx.iter().enumerate() {
            let ref_hint = refs.order_hint[slot as usize] as i32;
            if av1_relative_dist(order_hint_bits, ref_hint, forward_hint) < 0
                && (second_forward_idx < 0
                    || av1_relative_dist(order_hint_bits, ref_hint, second_forward_hint) > 0)
            {
                second_forward_idx = i as i32;
                second_forward_hint = ref_hint;
            }
        }
        if second_forward_idx < 0 {
            (false, [0, 0])
        } else {
            let a = forward_idx.min(second_forward_idx) as u8;
            let b = forward_idx.max(second_forward_idx) as u8;
            (true, [LAST_FRAME + a, LAST_FRAME + b])
        }
    }
}
