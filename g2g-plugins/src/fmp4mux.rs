// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! The NAL / `avcC` / `hvcC` / sample-entry helpers shared by the MP4 muxer
//! [`Mp4MuxN`](crate::mp4muxn) and the Matroska muxer
//! [`MkvMuxN`](crate::mkvmuxn). H.264 carries `avc1`/`avcC` with SPS+PPS, H.265
//! `hvc1`/`hvcC` with VPS+SPS+PPS, and samples are AVCC-style 4-byte
//! length-prefixed NALUs. Pure `no_std + alloc`.

use alloc::vec::Vec;

use g2g_core::meta::CropRectangle;
use g2g_core::{
    AspectRatio, Caps, ColorRange, Colorimetry, Dim, G2gError, PixelAspect, VideoCodec,
};

use crate::annexb::au_is_keyframe;
// The Annex-B split / NAL-type / parameter-set / AVCC helpers moved to the
// ungated `annexb` module (M662, the no_std FLV muxer shares them);
// re-exported so this module's users keep their import path.
pub(crate) use crate::annexb::{avcc_record, avcc_sample, split_annexb};

use crate::mp4box::{full_box, mp4_box};

// --- box writers ----------------------------------------------------------

// the size of a video track's pictures and the aspect of their pixels, from its caps
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct VideoGeometry {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixel_aspect: PixelAspect,
}

impl VideoGeometry {
    // `None` for anything but compressed video of fixed size
    pub(crate) fn from_caps(caps: &Caps) -> Option<Self> {
        let (Caps::CompressedVideo {
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            pixel_aspect,
            ..
        }
        | Caps::RawVideo {
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            pixel_aspect,
            ..
        }) = caps
        else {
            return None;
        };
        Some(Self {
            width: *width,
            height: *height,
            pixel_aspect: *pixel_aspect,
        })
    }
}

/// The `VisualSampleEntry` box `fourcc` holding the codec's `config` box, and a
/// `pasp` box when the pixel aspect is known and a `clap` box for a clean aperture.
pub(crate) fn visual_sample_entry(
    fourcc: &[u8; 4],
    geometry: &VideoGeometry,
    config: &[u8],
    clean_aperture: Option<CropRectangle>,
) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0u8; 6]); // reserved
    p.extend_from_slice(&1u16.to_be_bytes()); // data reference index
    p.extend_from_slice(&[0u8; 16]); // pre_defined/reserved
    p.extend_from_slice(&(geometry.width as u16).to_be_bytes());
    p.extend_from_slice(&(geometry.height as u16).to_be_bytes());
    p.extend_from_slice(&0x00480000u32.to_be_bytes()); // 72 dpi horiz
    p.extend_from_slice(&0x00480000u32.to_be_bytes()); // 72 dpi vert
    p.extend_from_slice(&[0u8; 4]); // reserved
    p.extend_from_slice(&1u16.to_be_bytes()); // frame count
    p.extend_from_slice(&[0u8; 32]); // compressor name
    p.extend_from_slice(&0x0018u16.to_be_bytes()); // depth 24
    p.extend_from_slice(&0xFFFFu16.to_be_bytes()); // pre_defined -1
    p.extend_from_slice(config);
    if let PixelAspect::Exact(ratio) = geometry.pixel_aspect {
        p.extend_from_slice(&pasp(ratio));
    }
    if let Some(clap) = clean_aperture.and_then(|crop| clap_box(geometry, crop)) {
        p.extend_from_slice(&clap);
    }
    mp4_box(fourcc, &p)
}

pub(crate) fn pasp(ratio: AspectRatio) -> Vec<u8> {
    let spacing = [
        ratio.numerator().to_be_bytes(),
        ratio.denominator().to_be_bytes(),
    ];
    mp4_box(b"pasp", &spacing.concat())
}

fn clap_box(geometry: &VideoGeometry, crop: CropRectangle) -> Option<Vec<u8>> {
    if crop.width == 0
        || crop.height == 0
        || (crop.width == geometry.width && crop.height == geometry.height)
    {
        return None;
    }
    let offset_numerator = |picture: u32, before: u32, aperture: u32| {
        let picture = u32::from(u16::try_from(picture).ok()?);
        let after = picture.checked_sub(before)?.checked_sub(aperture)?;
        // The centre offset is half the difference between the two margins.
        Some(before as i32 - after as i32)
    };
    let horizontal = offset_numerator(geometry.width, crop.left, crop.width)?;
    let vertical = offset_numerator(geometry.height, crop.top, crop.height)?;
    let fields = [
        crop.width as i32,
        1,
        crop.height as i32,
        1,
        horizontal,
        2,
        vertical,
        2,
    ];
    Some(mp4_box(b"clap", &fields.map(i32::to_be_bytes).concat()))
}

/// The sample entry fourcc and config box for H.26x: `avc1`+`avcC` for H.264,
/// `hvc1`+`hvcC` for H.265, `vvc1`+`vvcC` for H.266. `param_sets` is the ordered
/// set the moov needs (SPS,PPS for H.264; VPS,SPS,PPS for H.265; the optional VPS,
/// SPS,PPS for H.266).
pub(crate) fn h26x_sample_config(
    codec: VideoCodec,
    param_sets: &[&[u8]],
) -> (&'static [u8; 4], Vec<u8>) {
    match codec {
        VideoCodec::H265 => (b"hvc1", hvcc(param_sets)),
        VideoCodec::H266 => (
            b"vvc1",
            full_box(b"vvcC", 0, 0, &crate::h266parse::vvcc_record(param_sets)),
        ),
        _ => (b"avc1", avcc(param_sets)),
    }
}

/// `avcC` decoder configuration record box. `param_sets` is [SPS, PPS].
fn avcc(param_sets: &[&[u8]]) -> Vec<u8> {
    mp4_box(b"avcC", &avcc_record(param_sets))
}

/// One Annex-B video access unit as the MP4 and Matroska muxers store it, and
/// whether it is a sync sample: H.26x as AVCC length-prefixed NALUs, AV1 without
/// temporal delimiters, VP8 / VP9 / MPEG-4 Part 2 verbatim.
pub(crate) fn video_sample(codec: VideoCodec, au: &[u8]) -> (Vec<u8>, bool) {
    match codec {
        VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H266 => {
            (avcc_sample(&split_annexb(au)), au_is_keyframe(codec, au))
        }
        VideoCodec::H265Tile => (
            avcc_sample(&split_annexb(au)),
            au_is_keyframe(VideoCodec::H265, au),
        ),
        VideoCodec::Mpeg4Part2 | VideoCodec::Mpeg2 => (au.to_vec(), au_is_keyframe(codec, au)),
        VideoCodec::Vp8 => (au.to_vec(), vp8_keyframe(au)),
        VideoCodec::Theora => (au.to_vec(), crate::ogg::theora_keyframe(au)),
        // JPEG has no inter prediction
        VideoCodec::Mjpeg => (au.to_vec(), true),
        VideoCodec::Av2 => crate::av2container::container_sample(au),
        VideoCodec::Av1 => (
            crate::av1parse::strip_temporal_delimiters(au),
            crate::av1parse::av1_keyframe(au),
        ),
        _ => (au.to_vec(), vp9_keyframe(au)),
    }
}

/// VP8 keyframe flag: the frame tag's bit 0 (`0` = key frame). Shared by the
/// container muxers that store VP8 frames verbatim (Matroska, MP4).
pub(crate) fn vp8_keyframe(frame: &[u8]) -> bool {
    frame.first().is_some_and(|b| b & 1 == 0)
}

/// VP9 keyframe flag from the uncompressed frame header: frame_marker(2)=0b10,
/// profile(2) (+1 reserved bit for profile 3), show_existing_frame(1), then
/// frame_type(1) where `0` = key frame. Superframes are not unpacked (the vpx
/// encoder emits a single frame per buffer). Shared by the VP9-carrying muxers.
pub(crate) fn vp9_keyframe(frame: &[u8]) -> bool {
    let Some(&b0) = frame.first() else {
        return false;
    };
    let bit = |i: u32| (b0 >> (7 - i)) & 1;
    if ((bit(0) << 1) | bit(1)) != 0b10 {
        return false; // not a valid VP9 frame marker
    }
    let profile = (bit(3) << 1) | bit(2);
    let mut cursor: u32 = 4;
    if profile == 3 {
        cursor += 1; // reserved_zero
    }
    if bit(cursor) == 1 {
        return false; // show_existing_frame: a repeat, not a key frame
    }
    cursor += 1;
    bit(cursor) == 0 // frame_type: 0 = key frame
}

/// `hvcC` decoder configuration record. `param_sets` is [VPS, SPS, PPS]. The
/// general profile_tier_level, chroma format, bit depths and temporal layers
/// are read from the SPS with its emulation prevention bytes removed. Parameter
/// sets stay in-band in each sample regardless.
fn hvcc(param_sets: &[&[u8]]) -> Vec<u8> {
    mp4_box(b"hvcC", &hvcc_record(param_sets))
}

/// The `hvcC` HEVCDecoderConfigurationRecord body (no box header), shared as the
/// Matroska `CodecPrivate` for `V_MPEGH/ISO/HEVC`. See [`hvcc`] for the field
/// layout; `param_sets` is [VPS, SPS, PPS].
pub(crate) fn hvcc_record(param_sets: &[&[u8]]) -> Vec<u8> {
    let vps = param_sets[0];
    let sps = param_sets[1];
    let pps = param_sets[2];
    let fields = crate::annexb::hvcc_sps_fields(sps)
        .expect("parameter_sets refuses an SPS hvcC cannot describe");

    let mut p = Vec::new();
    p.push(1); // configuration version
    p.extend_from_slice(&fields.profile_tier_level);
    p.extend_from_slice(&0xF000u16.to_be_bytes()); // reserved + min_spatial_segmentation_idc 0
    p.push(0xFC); // reserved + parallelismType 0
    p.push(0xFC | fields.chroma_format_idc);
    p.push(0xF8 | fields.bit_depth_luma_minus8);
    p.push(0xF8 | fields.bit_depth_chroma_minus8);
    p.extend_from_slice(&0u16.to_be_bytes()); // avgFrameRate (unspecified)
                                              // constantFrameRate(2)=0 | numTemporalLayers(3) | temporalIdNested(1) | lengthSizeMinusOne(2)=3
    p.push(
        ((fields.max_sub_layers_minus1 + 1) << 3) | (u8::from(fields.temporal_id_nesting) << 2) | 3,
    );
    p.push(3); // numOfArrays: VPS, SPS, PPS

    for (ty, nalu) in [(32u8, vps), (33u8, sps), (34u8, pps)] {
        p.push(0x80 | ty); // array_completeness=1, NAL_unit_type
        p.extend_from_slice(&1u16.to_be_bytes()); // numNalus
        p.extend_from_slice(&(nalu.len() as u16).to_be_bytes());
        p.extend_from_slice(nalu);
    }
    p
}

/// The `AV1CodecConfigurationRecord` body (no box header): the `av1C` box
/// payload and the Matroska `CodecPrivate` for `V_AV1`. Header fields come
/// from the parsed sequence header; `seq_obu` (the whole sequence-header OBU)
/// rides as `configOBUs` verbatim, so a player re-parses authoritative values.
/// `None` when `seq_obu` is not a sequence header OBU that parses.
pub(crate) fn av1c_record(seq_obu: &[u8]) -> Option<Vec<u8>> {
    let (seq, _) = crate::av1parse::seq_header_obu(seq_obu)?;
    let mut p = Vec::with_capacity(4 + seq_obu.len());
    p.push(0x81); // marker(1)=1 | version(7)=1
    p.push((seq.profile << 5) | (seq.level & 0x1F));
    p.push(
        ((seq.tier & 1) << 7)
            | ((seq.high_bitdepth as u8) << 6)
            | ((seq.twelve_bit as u8) << 5)
            | ((seq.monochrome as u8) << 4)
            | ((seq.subsampling_x as u8) << 3)
            | ((seq.subsampling_y as u8) << 2)
            | (seq.chroma_sample_position & 3),
    );
    p.push(0); // reserved + no initial_presentation_delay
    p.extend_from_slice(seq_obu);
    Some(p)
}

pub(crate) const VPCC_RECORD_LEN: usize = 8;
const CICP_UNSPECIFIED: u8 = 2;
const VPCC_CHROMA_420_COLOCATED: u8 = 1;
const VPCC_CHROMA_422: u8 = 2;
const VPCC_CHROMA_444: u8 = 3;
// VP8 is always 8-bit 4:2:0, its colour unknown to the muxer
pub(crate) const VP8_VPCC_RECORD: [u8; VPCC_RECORD_LEN] = [
    0,
    0,
    (8 << 4) | (VPCC_CHROMA_420_COLOCATED << 1),
    CICP_UNSPECIFIED,
    CICP_UNSPECIFIED,
    CICP_UNSPECIFIED,
    0,
    0,
];

// the caps have what a container or the application stated, which counts over the bitstream's
pub(crate) fn vpcc_record_in_colour(
    mut record: [u8; VPCC_RECORD_LEN],
    caps_colorimetry: Colorimetry,
) -> [u8; VPCC_RECORD_LEN] {
    const RANGE_AT: usize = 2;
    const FULL_RANGE_FLAG: u8 = 1;
    const CODEPOINTS_AT: usize = 3;
    match caps_colorimetry.range {
        ColorRange::Full => record[RANGE_AT] |= FULL_RANGE_FLAG,
        ColorRange::Limited => record[RANGE_AT] &= !FULL_RANGE_FLAG,
        _ => {}
    }
    for (coded, codepoint) in record[CODEPOINTS_AT..]
        .iter_mut()
        .zip(cicp_codepoints(caps_colorimetry))
    {
        if codepoint != CICP_UNSPECIFIED {
            *coded = codepoint;
        }
    }
    record
}

// VP9 4:4:0 has no vpcC chroma code
pub(crate) fn vp9_vpcc_record(
    color: crate::vp9parse::Vp9ColorConfig,
) -> Result<[u8; VPCC_RECORD_LEN], G2gError> {
    let chroma = match (color.subsampling_x, color.subsampling_y) {
        (true, true) => VPCC_CHROMA_420_COLOCATED,
        (true, false) => VPCC_CHROMA_422,
        (false, false) => VPCC_CHROMA_444,
        (false, true) => return Err(G2gError::CapsMismatch),
    };
    let matrix = crate::vp9parse::color_space_cicp(color.color_space)
        .map_or(CICP_UNSPECIFIED, |[_, _, matrix]| matrix);
    Ok([
        color.profile,
        0,
        (color.bit_depth << 4) | (chroma << 1) | u8::from(color.full_range),
        CICP_UNSPECIFIED,
        CICP_UNSPECIFIED,
        matrix,
        0,
        0,
    ])
}

// the boxes the AV2 draft requires in an av02 sample entry: av2C, pixi and colr
pub(crate) fn av2_config_boxes(
    config: &crate::av2container::DecoderConfig,
    caps_colorimetry: Colorimetry,
) -> Vec<u8> {
    use crate::av2obu::ChromaFormat;
    const HAS_CHANNEL_DESCRIPTIONS: u32 = 1;
    const IS_SUBSAMPLED: u8 = 1 << 1;
    let channel = |channel_number: u8| channel_number << 5;
    let sequence_header = config.sequence_header;
    let chroma_subsampling = match sequence_header.chroma_format {
        ChromaFormat::Monochrome => None,
        ChromaFormat::Yuv444 => Some(0),
        ChromaFormat::Yuv422 => Some(1),
        ChromaFormat::Yuv420 => Some(2),
    };
    let channels: u8 = if chroma_subsampling.is_some() { 3 } else { 1 };
    let mut pixi = Vec::from([channels]);
    pixi.resize(1 + usize::from(channels), sequence_header.bit_depth);
    pixi.push(channel(2));
    if let Some(subsampling) = chroma_subsampling {
        for chroma_channel in [3, 4] {
            pixi.extend([channel(chroma_channel) | IS_SUBSAMPLED, subsampling << 4]);
        }
    }

    [
        mp4_box(b"av2C", &config.record),
        full_box(b"pixi", 0, HAS_CHANNEL_DESCRIPTIONS, &pixi),
        nclx_colr(config.colorimetry.unwrap_or(caps_colorimetry)),
    ]
    .concat()
}

fn cicp_codepoints(colorimetry: Colorimetry) -> [u8; 3] {
    [
        colorimetry.primaries.to_cicp(),
        colorimetry.transfer.to_cicp(),
        colorimetry.matrix.to_cicp(),
    ]
}

// empty for caps that state no colour, or limited range alone, which readers assume without a colr box
pub(crate) fn known_colr(colorimetry: Colorimetry) -> Vec<u8> {
    let has_codepoint = cicp_codepoints(colorimetry)
        .iter()
        .any(|codepoint| *codepoint != CICP_UNSPECIFIED);
    if !has_codepoint && colorimetry.range != ColorRange::Full {
        return Vec::new();
    }
    nclx_colr(colorimetry)
}

pub(crate) fn nclx_colr(colorimetry: Colorimetry) -> Vec<u8> {
    let mut colr = b"nclx".to_vec();
    for codepoint in cicp_codepoints(colorimetry) {
        colr.extend(u16::from(codepoint).to_be_bytes());
    }
    colr.push(u8::from(colorimetry.range == ColorRange::Full) << 7);
    mp4_box(b"colr", &colr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annexb::{nalu_type, parameter_sets};
    use alloc::vec;

    #[test]
    fn annexb_splitter_handles_both_start_codes() {
        // 4-byte code, 3-byte code, trailing NALU
        let data = [
            0, 0, 0, 1, 0x67, 0xAA, // SPS
            0, 0, 1, 0x68, 0xBB, // PPS
            0, 0, 0, 1, 0x65, 0xCC, 0xDD, // IDR
        ];
        let nalus = split_annexb(&data);
        assert_eq!(nalus.len(), 3);
        assert_eq!(nalu_type(VideoCodec::H264, nalus[0]), 7);
        assert_eq!(nalu_type(VideoCodec::H264, nalus[1]), 8);
        assert_eq!(nalu_type(VideoCodec::H264, nalus[2]), 5);
        assert_eq!(nalus[2], &[0x65, 0xCC, 0xDD]);
    }

    #[test]
    fn hevc_nal_type_reads_header_bits() {
        // H.265 NAL type is bits 1..6 of byte 0. VPS=32 -> 0x40, IDR_W_RADL=19
        // -> 0x26.
        assert_eq!(nalu_type(VideoCodec::H265, &[0x40, 0x01]), 32);
        assert_eq!(nalu_type(VideoCodec::H265, &[0x26, 0x01]), 19);
    }

    #[test]
    fn hvcc_describes_a_main10_sps_from_its_unescaped_bytes() {
        let stream = include_bytes!("../tests/fixtures/h265_320x192_main10.hevc");
        let nalus = split_annexb(stream);
        let sets = parameter_sets(VideoCodec::H265, &nalus).expect("VPS, SPS and PPS");
        let (vps, sps, pps) = (sets[0], sets[1], sets[2]);
        let escaped_ptl = &sps[3..15];
        let rbsp = crate::annexb::strip_emulation_prevention(&sps[2..]);
        let ptl = &rbsp[1..13];
        assert_ne!(
            escaped_ptl, ptl,
            "the fixture's SPS escapes a byte in its PTL"
        );

        let cfg = hvcc(&sets);
        assert_eq!(&cfg[4..8], b"hvcC");
        let payload = &cfg[8..];
        assert_eq!(payload[0], 1, "configuration version");
        assert_eq!(&payload[1..13], ptl, "general PTL without the escape byte");
        assert_eq!(payload[16] & 0x03, 1, "chroma 4:2:0");
        assert_eq!(payload[17] & 0x07, 2, "luma bit depth 10");
        assert_eq!(payload[18] & 0x07, 2, "chroma bit depth 10");
        assert_eq!(payload[22], 3, "numOfArrays = VPS, SPS, PPS");
        for set in [vps, sps, pps] {
            assert!(cfg.windows(set.len()).any(|w| w == set));
        }
    }

    #[test]
    fn avcc_sample_length_prefixes_every_nalu() {
        let nalus: Vec<&[u8]> = vec![&[0x67, 1, 2], &[0x65, 3]];
        let s = avcc_sample(&nalus);
        assert_eq!(
            s,
            vec![0, 0, 0, 3, 0x67, 1, 2, 0, 0, 0, 2, 0x65, 3],
            "4-byte BE length before each NALU"
        );
    }

    #[test]
    fn avcc_sample_drops_empty_nalus() {
        let nalus: Vec<&[u8]> = vec![&[0x67, 1], &[], &[0x65, 3]];
        assert_eq!(
            avcc_sample(&nalus),
            vec![0, 0, 0, 2, 0x67, 1, 0, 0, 0, 2, 0x65, 3]
        );
    }

    #[test]
    fn boxes_carry_size_and_type() {
        let b = mp4_box(b"mdat", &[1, 2, 3]);
        assert_eq!(&b[..4], &11u32.to_be_bytes());
        assert_eq!(&b[4..8], b"mdat");
        assert_eq!(&b[8..], &[1, 2, 3]);
    }

    #[test]
    fn vp9_vpcc_record_describes_a_10_bit_422_keyframe() {
        let color = crate::vp9parse::Vp9ColorConfig {
            profile: 3,
            bit_depth: 10,
            color_space: 5,
            full_range: true,
            subsampling_x: true,
            subsampling_y: false,
        };
        let bt2020_matrix = 9;
        assert_eq!(
            vp9_vpcc_record(color),
            Ok([
                3,
                0,
                (10 << 4) | (VPCC_CHROMA_422 << 1) | 1,
                2,
                2,
                bt2020_matrix,
                0,
                0
            ])
        );
    }
}
