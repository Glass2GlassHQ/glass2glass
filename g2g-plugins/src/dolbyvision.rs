// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::time::NANOS_PER_SECOND;
use g2g_core::{
    ColorPrimaries, ColorRange, Colorimetry, MatrixCoefficients, PropError, PropKind, PropValue,
    PropertySpec, TransferCharacteristics, VideoCodec,
};

use crate::annexb::{h264_nal_type, h265_nal_type, split_annexb};
use crate::fmp4mux::VideoGeometry;
use crate::h264parse::H264Codec;
use crate::h265parse::H265Codec;
use crate::mp4box::{find_entry_child, mp4_box};
use crate::nalparse::NalCodec;

// the NAL types, unspecified in the codec's standard, that hold Dolby Vision data
#[derive(Debug, Clone, Copy)]
struct LayerNalTypes {
    rpu: u8,
    enhancement: u8,
}

const H264_LAYERS: LayerNalTypes = LayerNalTypes {
    rpu: 28,
    enhancement: 30,
};
const H265_LAYERS: LayerNalTypes = LayerNalTypes {
    rpu: 62,
    enhancement: 63,
};

// Dolby's AV1 RPU rides an ITU-T T.35 metadata OBU: country 0xB5, provider 0x003B, provider oriented code 0x00000800
const AV1_RPU_T35_PREFIX: [u8; 7] = [0xB5, 0x00, 0x3B, 0x00, 0x00, 0x08, 0x00];

// the dvcC / dvvC / dvwC payload is four bytes of fields and twenty reserved
const RECORD_LEN: usize = 24;
const RECORD_VERSION_MAJOR: u8 = 1;
const CONFIG_BOXES: [&[u8; 4]; 3] = [b"dvcC", b"dvvC", b"dvwC"];

pub(crate) const PROFILE_OF_ANOTHER_CODEC: &str =
    "dolby-vision-profile names a profile defined for another codec";

// the level of 3840x2160 at 60 fps
const UHD_60_LEVEL: u8 = 9;

const HDR10_COMPATIBLE: u8 = 1;
const SDR_COMPATIBLE: u8 = 2;
const HLG_COMPATIBLE: u8 = 4;
const BLU_RAY_COMPATIBLE: u8 = 6;

pub(crate) const ENHANCEMENT_LAYER_NEEDS_A_BASE: &str =
    "a Dolby Vision enhancement layer needs exactly one H.265 input without RPUs, its base layer";

const DUAL_LAYER_SDR_PROFILE: u8 = 4;
const DUAL_LAYER_BLU_RAY_PROFILE: u8 = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DolbyVisionConfig {
    pub(crate) profile: u8,
    pub(crate) level: u8,
    pub(crate) rpu_present: bool,
    pub(crate) enhancement_layer_present: bool,
    pub(crate) base_layer_present: bool,
    pub(crate) compatibility_id: u8,
}

impl DolbyVisionConfig {
    pub(crate) fn record(&self) -> [u8; RECORD_LEN] {
        let mut record = [0u8; RECORD_LEN];
        record[0] = RECORD_VERSION_MAJOR;
        let fields = (u16::from(self.profile) << 9)
            | (u16::from(self.level & 0x3F) << 3)
            | (u16::from(self.rpu_present) << 2)
            | (u16::from(self.enhancement_layer_present) << 1)
            | u16::from(self.base_layer_present);
        record[2..4].copy_from_slice(&fields.to_be_bytes());
        record[4] = self.compatibility_id << 4;
        record
    }

    fn from_record(record: &[u8]) -> Option<Self> {
        let fields = crate::bereader::be_u16(record, 2)?;
        Some(Self {
            profile: (fields >> 9) as u8,
            level: ((fields >> 3) & 0x3F) as u8,
            rpu_present: fields & 0b100 != 0,
            enhancement_layer_present: fields & 0b10 != 0,
            base_layer_present: fields & 1 != 0,
            compatibility_id: record.get(4)? >> 4,
        })
    }

    // the record of a visual sample entry's child boxes, `None` when it has none
    pub(crate) fn from_sample_entry_children(children: &[u8]) -> Option<Self> {
        CONFIG_BOXES
            .iter()
            .find_map(|kind| find_entry_child(children, kind))
            .and_then(Self::from_record)
    }

    // the base layer's transfer, and PQ for a stream that only a Dolby Vision decoder reads
    pub(crate) fn transfer(&self) -> TransferCharacteristics {
        match self.compatibility_id {
            HLG_COMPATIBLE => TransferCharacteristics::Hlg,
            SDR_COMPATIBLE => TransferCharacteristics::Bt709,
            _ => TransferCharacteristics::Pq,
        }
    }

    pub(crate) fn has_compatible_base_layer(&self) -> bool {
        self.compatibility_id != 0
    }

    // the ftyp brands of a file with this stream, whose base layer has `transfer`
    pub(crate) fn brands(
        &self,
        transfer: TransferCharacteristics,
        cmaf: bool,
    ) -> Vec<&'static [u8; 4]> {
        let mut brands: Vec<&'static [u8; 4]> = Vec::from([b"dby1"]);
        // Annex A of Dolby's ISO-BMFF spec 2.7.1, by what the base layer is compatible with
        match (self.compatibility_id, transfer) {
            (HDR10_COMPATIBLE, _) => brands.push(b"db1p"),
            (SDR_COMPATIBLE, _) => brands.push(b"db2g"),
            (HLG_COMPATIBLE, TransferCharacteristics::Hlg) => brands.push(b"db4h"),
            (HLG_COMPATIBLE, TransferCharacteristics::Bt2020) => brands.push(b"db4g"),
            _ => {}
        }
        if !cmaf {
            return brands;
        }
        // the CMAF media profiles MP4RA registers for Dolby Vision
        match self.profile {
            5 | 8 => brands.push(b"dv58"),
            9 => brands.push(b"dv09"),
            10 => brands.push(b"dv10"),
            _ => {}
        }
        // CMAF gives a base layer above 60 fps in UHD other profiles, chd2 and clg2
        if self.profile == 8 && self.level <= UHD_60_LEVEL {
            match self.compatibility_id {
                HDR10_COMPATIBLE => brands.push(b"chd1"),
                HLG_COMPATIBLE => brands.push(b"clg1"),
                _ => {}
            }
        }
        brands
    }

    // an enhancement layer and its RPUs, apart from the base layer they complete
    pub(crate) fn is_enhancement_track(&self) -> bool {
        !self.base_layer_present
    }

    // the level counts the pixels of the picture both layers make, which has the base layer's size
    pub(crate) fn at_level_of(self, base: &VideoGeometry, frame_ns: u64) -> Self {
        Self {
            level: level(base, frame_ns),
            ..self
        }
    }

    // the MPEG-TS DOVI_video_stream_descriptor fields, `base_pid` for an enhancement layer on its own PID
    pub(crate) fn stream_descriptor_fields(&self, base_pid: Option<u16>) -> Vec<u8> {
        let record = self.record();
        let (up_to_flags, compatibility) = record.split_at(4);
        let mut fields = up_to_flags.to_vec();
        if let Some(pid) = base_pid {
            fields.extend((pid << 3).to_be_bytes());
        }
        fields.push(compatibility[0]);
        fields
    }

    // Dolby's ISO-BMFF spec names the box by profile range, and Matroska its BlockAddIDType
    pub(crate) fn config_fourcc(&self) -> &'static [u8; 4] {
        let [up_to_profile_7, up_to_profile_10, above] = CONFIG_BOXES;
        match self.profile {
            0..=7 => up_to_profile_7,
            8..=10 => up_to_profile_10,
            _ => above,
        }
    }

    pub(crate) fn config_box(&self) -> Vec<u8> {
        mp4_box(self.config_fourcc(), &self.record())
    }

    // a track without a base layer other decoders read gets a Dolby Vision sample entry
    pub(crate) fn sample_entry(&self, base: &'static [u8; 4]) -> &'static [u8; 4] {
        let readable = self.has_compatible_base_layer() && self.base_layer_present;
        match dolby_vision_sample_entry(base) {
            Some(entry) if !readable => entry,
            _ => base,
        }
    }

    // `sample_entry` is the Dolby Vision fourcc, `dvh1.08.06` style
    pub(crate) fn codec_string(&self, sample_entry: &[u8; 4]) -> String {
        alloc::format!(
            "{}.{:02}.{:02}",
            sample_entry.escape_ascii(),
            self.profile,
            self.level
        )
    }

    // what a Dolby Vision player decodes a backward-compatible `base` entry as, the HLS and DASH supplemental codec
    pub(crate) fn supplemental_codec(&self, base: &[u8; 4]) -> Option<SupplementalCodec> {
        let brand = match self.compatibility_id {
            HDR10_COMPATIBLE => "db1p",
            SDR_COMPATIBLE => "db2g",
            HLG_COMPATIBLE => "db4h",
            _ => return None,
        };
        Some(SupplementalCodec {
            codec: self.codec_string(dolby_vision_sample_entry(base)?),
            brand,
        })
    }
}

// a codec a player may decode in place of the stream's own, and the brand naming what its base layer stays compatible with
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SupplementalCodec {
    pub(crate) codec: String,
    pub(crate) brand: &'static str,
}

impl SupplementalCodec {
    // HLS SUPPLEMENTAL-CODECS joins the two, `dvh1.08.06/db1p`
    pub(crate) fn hls_attribute(&self) -> String {
        alloc::format!("{}/{}", self.codec, self.brand)
    }
}

// the Dolby Vision fourcc that stands for a base layer's sample entry
fn dolby_vision_sample_entry(base: &[u8; 4]) -> Option<&'static [u8; 4]> {
    match base {
        b"hvc1" => Some(b"dvh1"),
        b"hev1" => Some(b"dvhe"),
        b"av01" => Some(b"dav1"),
        b"avc1" => Some(b"dva1"),
        b"avc3" => Some(b"dvav"),
        _ => None,
    }
}

// Dolby's level table: the highest pixel rate each level decodes, GPAC's `gf_dolby_vision_level`
fn level(geometry: &VideoGeometry, frame_ns: u64) -> u8 {
    const LEVEL_PIXEL_RATES: [(u8, u64); 9] = [
        (1, 1280 * 720 * 24),
        (2, 1280 * 720 * 30),
        (3, 1920 * 1080 * 24),
        (4, 1920 * 1080 * 30),
        (5, 1920 * 1080 * 60),
        (6, 3840 * 2160 * 24),
        (7, 3840 * 2160 * 30),
        (8, 3840 * 2160 * 48),
        (9, 3840 * 2160 * 60),
    ];
    const EIGHT_K_WIDTH: u32 = 7680;
    // whole frames per second, so 29.97 counts as 29 as in GPAC
    let frames_per_second = NANOS_PER_SECOND / frame_ns;
    let pixel_rate = u64::from(geometry.width)
        .saturating_mul(u64::from(geometry.height))
        .saturating_mul(frames_per_second);
    if let Some((level, _)) = LEVEL_PIXEL_RATES
        .iter()
        .find(|(_, max_rate)| pixel_rate <= *max_rate)
    {
        return *level;
    }
    if pixel_rate <= 3840 * 2160 * 120 {
        return if geometry.width == EIGHT_K_WIDTH {
            11
        } else {
            10
        };
    }
    if pixel_rate <= 7680 * 4320 * 60 {
        return 12;
    }
    13
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Layers {
    rpu: bool,
    enhancement: bool,
}

fn nal_layers(
    access_unit: &[u8],
    nal_type: fn(&[u8]) -> Option<u8>,
    layer_types: LayerNalTypes,
) -> Layers {
    let mut layers = Layers::default();
    for nal_type in split_annexb(access_unit)
        .iter()
        .filter_map(|nal| nal_type(nal))
    {
        layers.rpu |= nal_type == layer_types.rpu;
        layers.enhancement |= nal_type == layer_types.enhancement;
    }
    layers
}

fn av1_layers(temporal_unit: &[u8]) -> Layers {
    let rpu = crate::av1parse::obus(temporal_unit).iter().any(|obu| {
        if obu.obu_type != crate::av1parse::OBU_METADATA {
            return false;
        }
        let mut at = 0;
        crate::av1parse::read_leb128(obu.payload, &mut at)
            == Some(crate::av1parse::METADATA_TYPE_ITUT_T35)
            && obu
                .payload
                .get(at..)
                .is_some_and(|t35| t35.starts_with(&AV1_RPU_T35_PREFIX))
    });
    Layers {
        rpu,
        enhancement: false,
    }
}

// the base layer's cross-compatibility id from its colour description, as GPAC's NAL reframer derives it
fn compatibility_id_for(colorimetry: Colorimetry) -> u8 {
    let limited_bt2020 = colorimetry.range == ColorRange::Limited
        && colorimetry.primaries == ColorPrimaries::Bt2020
        && colorimetry.matrix == MatrixCoefficients::Bt2020Ncl;
    let limited_bt709 = colorimetry.range == ColorRange::Limited
        && colorimetry.primaries == ColorPrimaries::Bt709
        && colorimetry.matrix == MatrixCoefficients::Bt709
        && colorimetry.transfer == TransferCharacteristics::Bt709;
    match colorimetry.transfer {
        TransferCharacteristics::Pq if limited_bt2020 => HDR10_COMPATIBLE,
        TransferCharacteristics::Hlg | TransferCharacteristics::Bt2020 if limited_bt2020 => {
            HLG_COMPATIBLE
        }
        _ if limited_bt709 => SDR_COMPATIBLE,
        _ => 0,
    }
}

// a profile a stream of `codec` can carry, with the compatibility ids it allows
fn profile_compatibility_ids(codec: VideoCodec, profile: u8) -> Option<&'static [u8]> {
    match (codec, profile) {
        (VideoCodec::H264, 9) => Some(&[SDR_COMPATIBLE]),
        (VideoCodec::H265, DUAL_LAYER_SDR_PROFILE) => Some(&[SDR_COMPATIBLE]),
        (VideoCodec::H265, 5) => Some(&[0]),
        (VideoCodec::H265, DUAL_LAYER_BLU_RAY_PROFILE) => Some(&[BLU_RAY_COMPATIBLE]),
        (VideoCodec::H265, 8) => Some(&[HDR10_COMPATIBLE, SDR_COMPATIBLE, HLG_COMPATIBLE]),
        (VideoCodec::Av1, 10) => Some(&[0, HDR10_COMPATIBLE, SDR_COMPATIBLE, HLG_COMPATIBLE]),
        _ => None,
    }
}

// what a muxer signals for a stream's Dolby Vision, the `dolby-vision-profile` property
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum DolbyVisionSignalling {
    // signal it when the keyframe carries an RPU, deriving the profile from its colour description
    #[default]
    Auto,
    Off,
    Profile {
        profile: u8,
        compatibility_id: u8,
    },
}

impl DolbyVisionSignalling {
    pub(crate) const SPEC: PropertySpec = PropertySpec::new(
        "dolby-vision-profile",
        PropKind::Str,
        "Dolby Vision signalling, as MP4Box's dvp: auto (when the keyframe carries an RPU), none, or a profile and base-layer compatibility id (4.2, 5, 7.6, 8.1, 8.2, 8.4, 9.2, 10.0, 10.1, 10.2, 10.4). With 4.2 or 7.6 an H.265 input that has RPUs and no base layer is the enhancement layer of the other H.265 input",
    )
    .with_default("auto");

    pub(crate) fn from_property(value: &PropValue) -> Result<Self, PropError> {
        Self::parse(value.as_str().ok_or(PropError::Type)?).ok_or(PropError::Value)
    }

    // `auto`, `none`, or a profile with an optional compatibility id as MP4Box's `dvp=` takes them: `8.1`, `5`, `10.4`
    pub(crate) fn parse(text: &str) -> Option<Self> {
        match text {
            "auto" => return Some(Self::Auto),
            "none" => return Some(Self::Off),
            _ => {}
        }
        let (profile, compatibility_id) = match text.split_once('.') {
            Some((profile, compatibility_id)) => {
                (profile.parse().ok()?, compatibility_id.parse().ok()?)
            }
            None => (text.parse().ok()?, 0),
        };
        let valid = [VideoCodec::H264, VideoCodec::H265, VideoCodec::Av1]
            .iter()
            .any(|codec| {
                profile_compatibility_ids(*codec, profile)
                    .is_some_and(|ids| ids.contains(&compatibility_id))
            });
        valid.then_some(Self::Profile {
            profile,
            compatibility_id,
        })
    }

    pub(crate) fn name(&self) -> String {
        match self {
            Self::Auto => String::from("auto"),
            Self::Off => String::from("none"),
            Self::Profile {
                profile,
                compatibility_id: 0,
            } => alloc::format!("{profile}"),
            Self::Profile {
                profile,
                compatibility_id,
            } => alloc::format!("{profile}.{compatibility_id}"),
        }
    }

    // an explicit profile only fits the codec it is defined for
    pub(crate) fn fits(&self, codec: VideoCodec) -> bool {
        match self {
            Self::Profile { profile, .. } => profile_compatibility_ids(codec, *profile).is_some(),
            Self::Auto | Self::Off => true,
        }
    }

    // the configuration record for a track whose keyframe is `keyframe`, `None` when it carries no Dolby Vision
    pub(crate) fn stream_config(
        &self,
        codec: VideoCodec,
        keyframe: &[u8],
        geometry: &VideoGeometry,
        frame_ns: u64,
    ) -> Option<DolbyVisionConfig> {
        let layers = match codec {
            VideoCodec::H264 => nal_layers(keyframe, h264_nal_type, H264_LAYERS),
            VideoCodec::H265 => nal_layers(keyframe, h265_nal_type, H265_LAYERS),
            VideoCodec::Av1 => av1_layers(keyframe),
            _ => return None,
        };
        let (profile, compatibility_id) = match *self {
            Self::Off => return None,
            Self::Profile {
                profile,
                compatibility_id,
            } => (profile, compatibility_id),
            Self::Auto if !layers.rpu => return None,
            Self::Auto => {
                let colorimetry = keyframe_colorimetry(codec, keyframe)?;
                let compatibility_id = compatibility_id_for(colorimetry);
                match (codec, compatibility_id) {
                    (VideoCodec::H264, SDR_COMPATIBLE) => (9, SDR_COMPATIBLE),
                    // Dolby makes the colour description of a BT.709 base layer optional
                    (VideoCodec::H264, _) if colorimetry == Colorimetry::UNKNOWN => {
                        (9, SDR_COMPATIBLE)
                    }
                    (VideoCodec::H264, _) => return None,
                    (VideoCodec::H265, HDR10_COMPATIBLE) if layers.enhancement => {
                        (DUAL_LAYER_BLU_RAY_PROFILE, BLU_RAY_COMPATIBLE)
                    }
                    (VideoCodec::H265, SDR_COMPATIBLE) if layers.enhancement => {
                        (DUAL_LAYER_SDR_PROFILE, SDR_COMPATIBLE)
                    }
                    (VideoCodec::H265, _) if layers.enhancement => return None,
                    (VideoCodec::Av1, _) => (10, compatibility_id),
                    (_, 0) => (5, 0),
                    _ => (8, compatibility_id),
                }
            }
        };
        let dual_layer = matches!(profile, DUAL_LAYER_SDR_PROFILE | DUAL_LAYER_BLU_RAY_PROFILE);
        if dual_layer && !layers.rpu {
            // the base layer of an enhancement layer on another input
            return None;
        }
        Some(DolbyVisionConfig {
            profile,
            level: level(geometry, frame_ns),
            // Dolby's ISO-BMFF spec 2.6 requires the flag set whatever the stream
            rpu_present: true,
            enhancement_layer_present: layers.enhancement || dual_layer,
            base_layer_present: layers.enhancement || !dual_layer,
            compatibility_id,
        })
    }
}

pub(crate) fn keyframe_colorimetry(codec: VideoCodec, keyframe: &[u8]) -> Option<Colorimetry> {
    match codec {
        VideoCodec::H264 => H264Codec::extract_sps_info(keyframe).map(|sps| sps.colorimetry),
        VideoCodec::H265 => H265Codec::extract_sps_info(keyframe).map(|sps| sps.colorimetry),
        _ => crate::av1parse::extract_seq_header(keyframe).map(|seq| seq.colorimetry),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_matches_the_dvvc_gpac_writes_for_profile_8_1() {
        // GPAC 26.07's dvvC for a 320x240 24 fps profile 8.1 stream
        let gpac = [
            0x01, 0x00, 0x10, 0x0d, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let config = DolbyVisionConfig {
            profile: 8,
            level: 1,
            rpu_present: true,
            enhancement_layer_present: false,
            base_layer_present: true,
            compatibility_id: 1,
        };
        assert_eq!(config.record(), gpac);
        assert_eq!(DolbyVisionConfig::from_record(&gpac), Some(config));
    }

    #[test]
    fn brands_name_the_hlg_kind_and_stop_at_60_fps() {
        let hlg = DolbyVisionConfig {
            profile: 8,
            level: 9,
            rpu_present: true,
            enhancement_layer_present: false,
            base_layer_present: true,
            compatibility_id: 4,
        };
        assert_eq!(
            hlg.brands(TransferCharacteristics::Hlg, true),
            [b"dby1", b"db4h", b"dv58", b"clg1"]
        );
        let high_frame_rate = DolbyVisionConfig { level: 10, ..hlg };
        assert_eq!(
            high_frame_rate.brands(TransferCharacteristics::Bt2020, true),
            [b"dby1", b"db4g", b"dv58"]
        );
    }

    #[test]
    fn level_follows_the_pixel_rate() {
        let geometry = |width, height| VideoGeometry {
            width,
            height,
            ..VideoGeometry::default()
        };
        let frame_ns = |fps: u64| NANOS_PER_SECOND / fps;
        assert_eq!(level(&geometry(1920, 1080), frame_ns(24)), 3);
        assert_eq!(level(&geometry(1920, 1080), frame_ns(30)), 4);
        assert_eq!(
            level(&geometry(1920, 1080), 1_001 * NANOS_PER_SECOND / 30_000),
            4
        );
        assert_eq!(level(&geometry(3840, 2160), frame_ns(60)), 9);
        assert_eq!(level(&geometry(7680, 4320), frame_ns(30)), 11);
    }

    #[test]
    fn an_enhancement_layer_has_the_level_of_its_base_layer() {
        let enhancement = DolbyVisionConfig {
            profile: 7,
            level: 5,
            rpu_present: true,
            enhancement_layer_present: true,
            base_layer_present: false,
            compatibility_id: 6,
        };
        let base = VideoGeometry {
            width: 3840,
            height: 2160,
            ..VideoGeometry::default()
        };
        let leveled = enhancement.at_level_of(&base, NANOS_PER_SECOND / 60);
        assert_eq!(leveled.level, 9);
        assert_eq!(leveled.sample_entry(b"hvc1"), b"dvh1");
    }

    #[test]
    fn profile_setting_takes_mp4box_dvp_values() {
        assert_eq!(
            DolbyVisionSignalling::parse("8.1"),
            Some(DolbyVisionSignalling::Profile {
                profile: 8,
                compatibility_id: 1
            })
        );
        assert_eq!(
            DolbyVisionSignalling::parse("5").map(|signalling| signalling.name()),
            Some(String::from("5"))
        );
        // profile 8 must name what its base layer is compatible with
        assert_eq!(DolbyVisionSignalling::parse("8"), None);
        assert_eq!(DolbyVisionSignalling::parse("5.1"), None);
        assert_eq!(DolbyVisionSignalling::parse("7.1"), None);
        assert_eq!(DolbyVisionSignalling::parse("8.6"), None);
    }
}
