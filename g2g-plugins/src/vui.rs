// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::caps::framerate_q16_from_fraction;
#[cfg(any(
    all(target_os = "windows", feature = "mf-encode"),
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "android", feature = "mediacodec"),
    all(target_os = "macos", feature = "vtencode")
))]
use g2g_core::{log::Target, Caps, G2gError, HardwareError};
use g2g_core::{AspectRatio, Colorimetry, PixelAspect};
#[cfg(any(
    test,
    all(target_os = "windows", feature = "mf-encode"),
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "android", feature = "mediacodec"),
    all(target_os = "macos", feature = "vtencode")
))]
use {alloc::vec::Vec, g2g_core::VideoCodec};

use crate::annexb::BitReader;
#[cfg(any(
    test,
    all(target_os = "linux", feature = "v4l2"),
    all(target_os = "windows", feature = "mf-encode"),
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "android", feature = "mediacodec"),
    all(target_os = "macos", feature = "vtencode")
))]
use crate::annexb::BitWriter;
use crate::sei::PicTimingContext;
use crate::startcodeparse::sample_aspect;
#[cfg(any(
    test,
    all(target_os = "windows", feature = "mf-encode"),
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "android", feature = "mediacodec"),
    all(target_os = "macos", feature = "vtencode")
))]
use crate::{
    annexb::{strip_emulation_prevention, H265_NAL_HEADER_BYTES},
    h264parse::{parse_h264_sps_head, H264_SPS_FIXED_BYTES},
    h265parse::{parse_h265_sps_head, read_h265_sps_middle, H265SpsMiddle},
    spsrewrite::{replace_rbsp_bits, rewrite_sps},
};

/// CICP codepoint 2, "unspecified", for a colour description the VUI omits.
const UNSPECIFIED_CICP: u8 = 2;

/// `aspect_ratio_idc` that codes `sar_width` / `sar_height` explicitly.
const EXTENDED_SAR: u32 = 255;

/// The last `aspect_ratio_idc` H.264 Table E-1 and H.265 Table E.1 define.
const HIGHEST_DEFINED_ASPECT_RATIO_IDC: u32 = 16;

/// `cpb_cnt_minus1` is 0..=31 by spec, a larger value means a desynced parse.
const MAX_CPB_COUNT_MINUS1: u32 = 31;

/// A reorder bound past the 16-frame DPB ceiling means a desynced parse.
const MAX_REORDER_FRAMES: u32 = 16;

/// The `video_signal_type` colour description, as CICP codepoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VideoSignalType {
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub video_full_range_flag: bool,
}

impl VideoSignalType {
    pub(crate) const UNSPECIFIED: Self = Self {
        color_primaries: UNSPECIFIED_CICP,
        transfer_characteristics: UNSPECIFIED_CICP,
        matrix_coefficients: UNSPECIFIED_CICP,
        video_full_range_flag: false,
    };

    // `None` for a colorimetry with nothing known, which a VUI states by omitting the signal type
    #[cfg(any(
        test,
        all(target_os = "linux", feature = "v4l2"),
        all(target_os = "windows", feature = "mf-encode"),
        all(target_os = "linux", feature = "openh264"),
        all(target_os = "android", feature = "mediacodec"),
        all(target_os = "macos", feature = "vtencode")
    ))]
    pub(crate) fn of(colorimetry: Colorimetry) -> Option<Self> {
        (colorimetry != Colorimetry::UNKNOWN).then(|| Self {
            color_primaries: colorimetry.primaries.to_cicp(),
            transfer_characteristics: colorimetry.transfer.to_cicp(),
            matrix_coefficients: colorimetry.matrix.to_cicp(),
            video_full_range_flag: colorimetry.range == g2g_core::ColorRange::Full,
        })
    }

    pub(crate) fn colorimetry(self) -> Colorimetry {
        Colorimetry::from_cicp(
            self.color_primaries,
            self.transfer_characteristics,
            self.matrix_coefficients,
            self.video_full_range_flag,
        )
    }
}

/// The head of an H.264 / H.265 VUI, laid out the same in both codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VuiHead {
    /// `Any` when the VUI leaves the sample aspect unspecified.
    pub pixel_aspect: PixelAspect,
    /// `None` when the VUI carries no `video_signal_type`.
    pub signal_type: Option<VideoSignalType>,
}

impl VuiHead {
    pub(crate) const ABSENT: Self = Self {
        pixel_aspect: PixelAspect::Any,
        signal_type: None,
    };

    pub(crate) fn colorimetry(self) -> Colorimetry {
        self.signal_type
            .map_or(Colorimetry::UNKNOWN, VideoSignalType::colorimetry)
    }
}

/// Read the head of an H.264 / H.265 VUI: aspect ratio, overscan, then
/// `video_signal_type`. Reads from just after `vui_parameters_present_flag`.
/// `None` on truncation.
pub(crate) fn read_vui_head(br: &mut BitReader) -> Option<VuiHead> {
    // aspect_ratio_info_present_flag
    let pixel_aspect = if br.read_bit()? == 1 {
        read_sample_aspect(br)?
    } else {
        PixelAspect::Any
    };
    // overscan_info_present_flag
    if br.read_bit()? == 1 {
        br.read_bit()?; // overscan_appropriate_flag
    }
    // video_signal_type_present_flag
    if br.read_bit()? == 0 {
        return Some(VuiHead {
            pixel_aspect,
            signal_type: None,
        });
    }
    br.read_bits(3)?; // video_format
    let mut signal = VideoSignalType {
        video_full_range_flag: br.read_bit()? == 1,
        ..VideoSignalType::UNSPECIFIED
    };
    // colour_description_present_flag
    if br.read_bit()? == 1 {
        signal.color_primaries = br.read_bits(8)? as u8;
        signal.transfer_characteristics = br.read_bits(8)? as u8;
        signal.matrix_coefficients = br.read_bits(8)? as u8;
    }
    Some(VuiHead {
        pixel_aspect,
        signal_type: Some(signal),
    })
}

pub(crate) fn read_sample_aspect(br: &mut BitReader) -> Option<PixelAspect> {
    let aspect_ratio_idc = br.read_bits(8)?;
    let ratio = if aspect_ratio_idc == EXTENDED_SAR {
        let sar_width = br.read_bits(16)?;
        let sar_height = br.read_bits(16)?;
        AspectRatio::new(sar_width, sar_height)
    } else {
        sample_aspect(aspect_ratio_idc, HIGHEST_DEFINED_ASPECT_RATIO_IDC)
    };
    Some(ratio.map_or(PixelAspect::Any, PixelAspect::Exact))
}

// H.264 Table E-2 and H.265 Table E.2
#[cfg(any(
    test,
    all(target_os = "linux", feature = "v4l2"),
    all(target_os = "windows", feature = "mf-encode"),
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "android", feature = "mediacodec"),
    all(target_os = "macos", feature = "vtencode")
))]
const UNSPECIFIED_VIDEO_FORMAT: u32 = 5;

// the inverse of `read_vui_head`, `None` for a sample aspect wider than the 16-bit SAR fields
#[cfg(any(
    test,
    all(target_os = "linux", feature = "v4l2"),
    all(target_os = "windows", feature = "mf-encode"),
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "android", feature = "mediacodec"),
    all(target_os = "macos", feature = "vtencode")
))]
pub(crate) fn write_vui_head(w: &mut BitWriter, head: &VuiHead) -> Option<()> {
    match head.pixel_aspect {
        PixelAspect::Exact(ratio) => {
            let sar_width = u16::try_from(ratio.numerator()).ok()?;
            let sar_height = u16::try_from(ratio.denominator()).ok()?;
            w.write_bit(1); // aspect_ratio_info_present_flag
            w.write_bits(EXTENDED_SAR, 8);
            w.write_bits(u32::from(sar_width), 16);
            w.write_bits(u32::from(sar_height), 16);
        }
        PixelAspect::Any => w.write_bit(0),
    }
    w.write_bit(0); // overscan_info_present_flag
    let Some(signal) = head.signal_type else {
        w.write_bit(0); // video_signal_type_present_flag
        return Some(());
    };
    w.write_bit(1);
    w.write_bits(UNSPECIFIED_VIDEO_FORMAT, 3);
    w.write_bit(u32::from(signal.video_full_range_flag));
    w.write_bit(1); // colour_description_present_flag
    w.write_bits(u32::from(signal.color_primaries), 8);
    w.write_bits(u32::from(signal.transfer_characteristics), 8);
    w.write_bits(u32::from(signal.matrix_coefficients), 8);
    Some(())
}

// writes the known caps fields into the VUI of every SPS, a field left unknown keeps the coded one
#[cfg(any(
    test,
    all(target_os = "windows", feature = "mf-encode"),
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "android", feature = "mediacodec"),
    all(target_os = "macos", feature = "vtencode")
))]
pub(crate) fn sps_with_vui_head(
    codec: VideoCodec,
    access_unit: &[u8],
    colorimetry: Colorimetry,
    pixel_aspect: PixelAspect,
) -> Option<Vec<u8>> {
    let wanted = VuiHead {
        pixel_aspect,
        signal_type: VideoSignalType::of(colorimetry),
    };
    if wanted == VuiHead::ABSENT {
        return Some(access_unit.to_vec());
    }
    rewrite_sps(codec, access_unit, |nal| {
        replace_vui_head(codec, nal, wanted)
    })
}

#[cfg(any(
    all(target_os = "windows", feature = "mf-encode"),
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "android", feature = "mediacodec"),
    all(target_os = "macos", feature = "vtencode")
))]
// `coded_caps` are the encoder's output caps, `encoder` the log category
pub(crate) fn with_caps_in_vui(
    encoder: &'static str,
    access_unit: &[u8],
    coded_caps: &Caps,
) -> Result<Vec<u8>, G2gError> {
    let Caps::CompressedVideo {
        codec,
        colorimetry,
        pixel_aspect,
        ..
    } = coded_caps
    else {
        return Err(G2gError::CapsMismatch);
    };
    sps_with_vui_head(*codec, access_unit, *colorimetry, *pixel_aspect).ok_or_else(|| {
        g2g_core::g2g_error!(
            Target::category(encoder),
            "cannot write {colorimetry:?} and {pixel_aspect:?} into the encoded SPS"
        );
        G2gError::Hardware(HardwareError::Other)
    })
}

#[cfg(any(
    test,
    all(target_os = "windows", feature = "mf-encode"),
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "android", feature = "mediacodec"),
    all(target_os = "macos", feature = "vtencode")
))]
fn replace_vui_head(codec: VideoCodec, nal: &[u8], wanted: VuiHead) -> Option<Vec<u8>> {
    const H264_NAL_HEADER_BYTES: usize = 1;
    // H.264 E.1.1 and H.265 E.2.1, the flags from chroma_loc_info_present_flag to bitstream_restriction_flag
    const H264_VUI_TAIL_FLAGS: u32 = 6;
    const H265_VUI_TAIL_FLAGS: u32 = 7;

    let (header_bytes, tail_flags) = match codec {
        VideoCodec::H265 => (H265_NAL_HEADER_BYTES, H265_VUI_TAIL_FLAGS),
        _ => (H264_NAL_HEADER_BYTES, H264_VUI_TAIL_FLAGS),
    };
    let rbsp = strip_emulation_prevention(nal.get(header_bytes..)?);
    let vui_flag_bit = vui_parameters_present_flag_bit(codec, &rbsp)?;
    let mut reader = BitReader::new(&rbsp);
    reader.skip_bits(vui_flag_bit)?;
    let has_vui = reader.read_bit()? == 1;
    let coded = if has_vui {
        read_vui_head(&mut reader)?
    } else {
        VuiHead::ABSENT
    };
    let head = VuiHead {
        pixel_aspect: match wanted.pixel_aspect {
            PixelAspect::Any => coded.pixel_aspect,
            exact => exact,
        },
        signal_type: wanted.signal_type.or(coded.signal_type),
    };
    let rewritten = replace_rbsp_bits(&rbsp, vui_flag_bit..reader.bit_pos(), |writer| {
        writer.write_bit(1);
        write_vui_head(writer, &head)?;
        if !has_vui {
            writer.write_bits(0, tail_flags);
        }
        Some(())
    })?;
    Some([&nal[..header_bytes], &rewritten].concat())
}

#[cfg(any(
    test,
    all(target_os = "windows", feature = "mf-encode"),
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "android", feature = "mediacodec"),
    all(target_os = "macos", feature = "vtencode")
))]
fn vui_parameters_present_flag_bit(codec: VideoCodec, rbsp: &[u8]) -> Option<usize> {
    if codec == VideoCodec::H265 {
        let (head, mut reader) = parse_h265_sps_head(rbsp)?;
        read_h265_sps_middle(
            &mut reader,
            u32::from(head.sps_max_sub_layers_minus1),
            &mut H265SpsMiddle::default(),
        )?;
        return Some(reader.bit_pos());
    }
    let (_, reader) = parse_h264_sps_head(rbsp)?;
    Some(H264_SPS_FIXED_BYTES * 8 + reader.bit_pos())
}

/// Walk an H.264 `hrd_parameters()` (E.1.2), returning the three delay bit
/// widths a `pic_timing` SEI is sized by: `(cpb_removal_delay_length,
/// dpb_output_delay_length, time_offset_length)`.
pub(crate) fn read_h264_hrd(br: &mut BitReader) -> Option<(u8, u8, u8)> {
    let cpb_cnt_minus1 = br.read_ue()?;
    if cpb_cnt_minus1 > MAX_CPB_COUNT_MINUS1 {
        return None;
    }
    br.read_bits(4)?; // bit_rate_scale
    br.read_bits(4)?; // cpb_size_scale
    for _ in 0..=cpb_cnt_minus1 {
        br.read_ue()?; // bit_rate_value_minus1
        br.read_ue()?; // cpb_size_value_minus1
        br.read_bit()?; // cbr_flag
    }
    br.read_bits(5)?; // initial_cpb_removal_delay_length_minus1
    let cpb_removal = br.read_bits(5)? as u8 + 1;
    let dpb_output = br.read_bits(5)? as u8 + 1;
    let time_offset = br.read_bits(5)? as u8;
    Some((cpb_removal, dpb_output, time_offset))
}

/// What the rest of an H.264 VUI yields after [`read_vui_head`]. A VUI
/// that ends early keeps whatever was read before the truncation.
#[derive(Debug, Default)]
pub(crate) struct H264VuiTail {
    /// `time_scale / (2 * num_units_in_tick)` as Q16 fixed-point fps.
    pub framerate: Option<u32>,
    pub pic_timing: Option<PicTimingContext>,
    /// `bitstream_restriction` `max_num_reorder_frames`.
    pub max_num_reorder_frames: Option<u8>,
    pub max_dec_frame_buffering: Option<u8>,
}

/// Walk an H.264 VUI from where [`read_vui_head`] stopped.
pub(crate) fn read_h264_vui_tail(br: &mut BitReader) -> H264VuiTail {
    let mut tail = H264VuiTail::default();
    let _ = walk_h264_vui_tail(br, &mut tail);
    tail
}

fn walk_h264_vui_tail(br: &mut BitReader, tail: &mut H264VuiTail) -> Option<()> {
    // chroma_loc_info_present_flag
    if br.read_bit()? == 1 {
        br.read_ue()?; // chroma_sample_loc_type_top_field
        br.read_ue()?; // chroma_sample_loc_type_bottom_field
    }
    // timing_info_present_flag
    if br.read_bit()? == 1 {
        let num_units_in_tick = br.read_bits(32)?;
        let time_scale = br.read_bits(32)?;
        br.read_bit()?; // fixed_frame_rate_flag
                        // H.264 counts field ticks, two per frame
        tail.framerate = num_units_in_tick
            .checked_mul(2)
            .and_then(|frame_ticks| framerate_q16_from_fraction(time_scale, frame_ticks))
            .filter(|&q16| q16 > 0);
    }
    // Either HRD block sizes the pic_timing delays and sets CpbDpbDelaysPresentFlag.
    let mut pic_timing = PicTimingContext::default();
    let nal_hrd = br.read_bit()? == 1;
    if nal_hrd {
        let (cpb, dpb, offset) = read_h264_hrd(br)?;
        pic_timing.cpb_removal_delay_length = cpb;
        pic_timing.dpb_output_delay_length = dpb;
        pic_timing.time_offset_length = offset;
    }
    let vcl_hrd = br.read_bit()? == 1;
    if vcl_hrd {
        let (cpb, dpb, offset) = read_h264_hrd(br)?;
        pic_timing.cpb_removal_delay_length = cpb;
        pic_timing.dpb_output_delay_length = dpb;
        pic_timing.time_offset_length = offset;
    }
    pic_timing.cpb_dpb_delays_present = nal_hrd || vcl_hrd;
    if pic_timing.cpb_dpb_delays_present {
        br.read_bit()?; // low_delay_hrd_flag
    }
    pic_timing.pic_struct_present = br.read_bit()? == 1;
    tail.pic_timing = Some(pic_timing);
    // bitstream_restriction_flag
    if br.read_bit()? == 0 {
        return None;
    }
    br.read_bit()?; // motion_vectors_over_pic_boundaries_flag
    br.read_ue()?; // max_bytes_per_pic_denom
    br.read_ue()?; // max_bits_per_mb_denom
    br.read_ue()?; // log2_max_mv_length_horizontal
    br.read_ue()?; // log2_max_mv_length_vertical
    let reorder = br.read_ue()?;
    if reorder <= MAX_REORDER_FRAMES {
        tail.max_num_reorder_frames = Some(reorder as u8);
    }
    let dec_frame_buffering = br.read_ue()?;
    if dec_frame_buffering <= MAX_REORDER_FRAMES {
        tail.max_dec_frame_buffering = Some(dec_frame_buffering as u8);
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264parse::H264Codec;
    use crate::h265parse::H265Codec;
    use crate::nalparse::{NalCodec, SpsGeometry};

    fn round_trip(head: &VuiHead) -> Option<VuiHead> {
        let mut writer = BitWriter::default();
        write_vui_head(&mut writer, head)?;
        let bytes = writer.into_bytes();
        read_vui_head(&mut BitReader::new(&bytes))
    }

    #[test]
    fn a_written_vui_head_reads_back_the_same() {
        let signal = VideoSignalType {
            color_primaries: 1,
            transfer_characteristics: 1,
            matrix_coefficients: 1,
            video_full_range_flag: true,
        };
        let heads = [
            VuiHead::ABSENT,
            VuiHead {
                pixel_aspect: PixelAspect::Exact(AspectRatio::new(64, 45).unwrap()),
                signal_type: Some(signal),
            },
        ];
        for head in heads {
            assert_eq!(round_trip(&head), Some(head));
        }
    }

    const TAGGED: Colorimetry = Colorimetry::BT2100_PQ;
    const H264_CLIP: &[u8] = include_bytes!("../tests/fixtures/h264_640x480_bt709.h264");
    const H265_CLIP: &[u8] = include_bytes!("../tests/fixtures/h265_640x480_hlg.hevc");

    fn wide_pixels() -> PixelAspect {
        PixelAspect::Exact(AspectRatio::new(64, 45).unwrap())
    }

    fn sps_info(codec: VideoCodec, access_unit: &[u8]) -> SpsGeometry {
        let nals: Vec<&[u8]> = crate::annexb::nal_units(access_unit).collect();
        match codec {
            VideoCodec::H265 => H265Codec::sps_info(&nals),
            _ => H264Codec::sps_info(&nals),
        }
        .expect("the SPS parses")
    }

    fn rewrite(codec: VideoCodec, access_unit: &[u8], colorimetry: Colorimetry) -> Vec<u8> {
        sps_with_vui_head(codec, access_unit, colorimetry, wide_pixels()).unwrap()
    }

    fn assert_described(codec: VideoCodec, original: &[u8], rewritten: &[u8]) {
        let (before, after) = (sps_info(codec, original), sps_info(codec, rewritten));
        assert_ne!(before.colorimetry, TAGGED);
        assert_eq!(after.colorimetry, TAGGED);
        assert_eq!(after.pixel_aspect, wide_pixels());
        assert_eq!((after.width, after.height), (before.width, before.height));
        assert_eq!(after.framerate, before.framerate, "the VUI timing stays");
    }

    #[test]
    fn a_coded_vui_takes_the_caps_colorimetry_and_pixel_aspect() {
        for (codec, clip) in [(VideoCodec::H264, H264_CLIP), (VideoCodec::H265, H265_CLIP)] {
            assert!(sps_info(codec, clip).framerate.is_some());
            assert_described(codec, clip, &rewrite(codec, clip, TAGGED));
        }
    }

    #[test]
    fn an_sps_without_a_vui_gets_one() {
        for (codec, clip, header_bytes, bits_after_vui) in [
            (VideoCodec::H264, H264_CLIP, 1, 0),
            (VideoCodec::H265, H265_CLIP, H265_NAL_HEADER_BYTES, 1),
        ] {
            let bare = rewrite_sps(codec, clip, |nal| {
                let rbsp = strip_emulation_prevention(&nal[header_bytes..]);
                let vui_flag = vui_parameters_present_flag_bit(codec, &rbsp)?;
                let stop = crate::spsrewrite::rbsp_stop_bit(&rbsp)?;
                let payload = replace_rbsp_bits(&rbsp, vui_flag..stop, |writer| {
                    writer.write_bits(0, 1 + bits_after_vui);
                    Some(())
                })?;
                Some([&nal[..header_bytes], &payload].concat())
            })
            .unwrap();
            assert_eq!(sps_info(codec, &bare).pixel_aspect, PixelAspect::Any);
            assert_described(codec, &bare, &rewrite(codec, &bare, TAGGED));
        }
    }

    #[test]
    fn a_field_the_caps_leave_unknown_stays_as_coded() {
        let untouched = sps_with_vui_head(
            VideoCodec::H264,
            H264_CLIP,
            Colorimetry::UNKNOWN,
            PixelAspect::Any,
        );
        assert_eq!(untouched.as_deref(), Some(H264_CLIP));
        let aspect_only = rewrite(VideoCodec::H264, H264_CLIP, Colorimetry::UNKNOWN);
        assert_eq!(
            sps_info(VideoCodec::H264, &aspect_only).colorimetry,
            Colorimetry::BT709
        );
    }

    #[test]
    fn a_sample_aspect_past_sixteen_bits_is_refused() {
        let head = VuiHead {
            pixel_aspect: PixelAspect::Exact(AspectRatio::new(65_537, 1).unwrap()),
            signal_type: None,
        };
        assert_eq!(round_trip(&head), None);
    }
}
