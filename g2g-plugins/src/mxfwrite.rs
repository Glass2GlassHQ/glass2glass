// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::caps::{framerate_q16_from_fraction, framerate_q16_to_fraction};
use g2g_core::{
    AudioFormat, ColorPrimaries, ColorRange, Colorimetry, G2gError, MatrixCoefficients,
    TransferCharacteristics,
};

use crate::klv::push_ber_length;
use crate::mxf::*;
use crate::mxfd10::{
    d10_sound_element, push_alignment, D10Format, D10_ALIGNMENT, D10_PICTURE_ELEMENT,
    D10_SOUND_ELEMENT,
};

const PREFACE: u8 = 0x2f;
const IDENTIFICATION: u8 = 0x30;
const CONTENT_STORAGE: u8 = 0x18;
const MATERIAL_PACKAGE: u8 = 0x36;
const SOURCE_CLIP: u8 = 0x11;
const TIMECODE_COMPONENT: u8 = 0x14;
const MPEG2_VIDEO_DESCRIPTOR: u8 = 0x51;
const AVC_SUB_DESCRIPTOR: u8 = 0x6e;
const JPEG2000_SUB_DESCRIPTOR: u8 = 0x5a;

const DATA_DEFINITION_TAG: u16 = 0x0201;
const STRUCTURAL_COMPONENTS_TAG: u16 = 0x1001;
const SOURCE_PACKAGE_UID_TAG: u16 = 0x1101;
const SOURCE_TRACK_ID_TAG: u16 = 0x1102;
const START_POSITION_TAG: u16 = 0x1201;
const START_TIMECODE_TAG: u16 = 0x1501;
const ROUNDED_TIMECODE_BASE_TAG: u16 = 0x1502;
const DROP_FRAME_TAG: u16 = 0x1503;
const PACKAGES_TAG: u16 = 0x1901;
const ESSENCE_CONTAINER_DATA_SETS_TAG: u16 = 0x1902;
const SAMPLE_RATE_TAG: u16 = 0x3001;
const SAMPLED_HEIGHT_TAG: u16 = 0x3204;
const SAMPLED_WIDTH_TAG: u16 = 0x3205;
const DISPLAY_Y_OFFSET_TAG: u16 = 0x320b;
const VIDEO_LINE_MAP_TAG: u16 = 0x320d;
const ASPECT_RATIO_TAG: u16 = 0x320e;
const TRANSFER_CHARACTERISTIC_TAG: u16 = 0x3210;
const FIELD_DOMINANCE_TAG: u16 = 0x3212;
const SIGNAL_STANDARD_TAG: u16 = 0x3215;
const COLOR_PRIMARIES_TAG: u16 = 0x3219;
const CODING_EQUATIONS_TAG: u16 = 0x321a;
const BLACK_LEVEL_TAG: u16 = 0x3304;
const WHITE_LEVEL_TAG: u16 = 0x3305;
const CHROMA_LEVELS_TAG: u16 = 0x3306;
const LAST_MODIFIED_DATE_TAG: u16 = 0x3b02;
const CONTENT_STORAGE_TAG: u16 = 0x3b03;
const PREFACE_VERSION_TAG: u16 = 0x3b05;
const IDENTIFICATIONS_TAG: u16 = 0x3b06;
const OPERATIONAL_PATTERN_TAG: u16 = 0x3b09;
const ESSENCE_CONTAINERS_TAG: u16 = 0x3b0a;
const DESCRIPTIVE_SCHEMES_TAG: u16 = 0x3b0b;
const COMPANY_NAME_TAG: u16 = 0x3c01;
const PRODUCT_NAME_TAG: u16 = 0x3c02;
const VERSION_STRING_TAG: u16 = 0x3c04;
const PRODUCT_UID_TAG: u16 = 0x3c05;
const MODIFICATION_DATE_TAG: u16 = 0x3c06;
const THIS_GENERATION_UID_TAG: u16 = 0x3c09;
const LOCKED_TAG: u16 = 0x3d02;
const SOUND_CODING_TAG: u16 = 0x3d06;
const AVERAGE_BYTES_PER_SECOND_TAG: u16 = 0x3d09;
const BLOCK_ALIGN_TAG: u16 = 0x3d0a;
const INDEX_SID_TAG: u16 = 0x3f06;
const SLICE_COUNT_TAG: u16 = 0x3f08;
const DELTA_ENTRY_ARRAY_TAG: u16 = 0x3f09;
const PACKAGE_MODIFIED_DATE_TAG: u16 = 0x4404;
const PACKAGE_CREATION_DATE_TAG: u16 = 0x4405;
const ORIGIN_TAG: u16 = 0x4b02;
const DESCRIPTOR_SUB_DESCRIPTORS_TAG: u16 = 0x8100;
const AVC_DECODING_DELAY_TAG: u16 = 0x8200;
const AVC_PROFILE_TAG: u16 = 0x8201;
const AVC_LEVEL_TAG: u16 = 0x8202;
const JPEG2000_CAPABILITIES_TAG: u16 = 0x8401;
// the reference grid, the image and the tiles on it, in the order of the size marker segment
const JPEG2000_GRID_TAGS: [u16; 8] = [
    0x8402, 0x8403, 0x8404, 0x8405, 0x8406, 0x8407, 0x8408, 0x8409,
];
const JPEG2000_COMPONENT_COUNT_TAG: u16 = 0x840a;
const JPEG2000_COMPONENTS_TAG: u16 = 0x840b;

// the registry version and designator that end each local tag's label
const PRIMER_ENTRIES: [(u16, u8, u64); 94] = [
    (DATA_DEFINITION_TAG, 0x02, 0x0407_0100_0000_0000),
    (COMPONENT_DURATION_TAG, 0x02, 0x0702_0201_0103_0000),
    (STRUCTURAL_COMPONENTS_TAG, 0x02, 0x0601_0104_0609_0000),
    (SOURCE_PACKAGE_UID_TAG, 0x02, 0x0601_0103_0100_0000),
    (SOURCE_TRACK_ID_TAG, 0x02, 0x0601_0103_0200_0000),
    (START_POSITION_TAG, 0x02, 0x0702_0103_0104_0000),
    (START_TIMECODE_TAG, 0x02, 0x0702_0103_0105_0000),
    (ROUNDED_TIMECODE_BASE_TAG, 0x02, 0x0404_0101_0206_0000),
    (DROP_FRAME_TAG, 0x01, 0x0404_0101_0500_0000),
    (PACKAGES_TAG, 0x02, 0x0601_0104_0501_0000),
    (ESSENCE_CONTAINER_DATA_SETS_TAG, 0x02, 0x0601_0104_0502_0000),
    (LINKED_PACKAGE_UID_TAG, 0x02, 0x0601_0106_0100_0000),
    (SAMPLE_RATE_TAG, 0x01, 0x0406_0101_0000_0000),
    (ESSENCE_CONTAINER_TAG, 0x02, 0x0601_0104_0102_0000),
    (LINKED_TRACK_ID_TAG, 0x05, 0x0601_0103_0500_0000),
    (PICTURE_CODING_TAG, 0x02, 0x0401_0601_0000_0000),
    (STORED_HEIGHT_TAG, 0x01, 0x0401_0502_0100_0000),
    (STORED_WIDTH_TAG, 0x01, 0x0401_0502_0200_0000),
    (SAMPLED_HEIGHT_TAG, 0x01, 0x0401_0501_0700_0000),
    (SAMPLED_WIDTH_TAG, 0x01, 0x0401_0501_0800_0000),
    (DISPLAY_HEIGHT_TAG, 0x01, 0x0401_0501_0b00_0000),
    (DISPLAY_WIDTH_TAG, 0x01, 0x0401_0501_0c00_0000),
    (DISPLAY_Y_OFFSET_TAG, 0x01, 0x0401_0501_0e00_0000),
    (TRANSFER_CHARACTERISTIC_TAG, 0x02, 0x0401_0201_0101_0200),
    (CODING_EQUATIONS_TAG, 0x02, 0x0401_0201_0103_0100),
    (COLOR_PRIMARIES_TAG, 0x09, 0x0401_0201_0106_0100),
    (SIGNAL_STANDARD_TAG, 0x05, 0x0405_0113_0000_0000),
    (FRAME_LAYOUT_TAG, 0x01, 0x0401_0301_0400_0000),
    (VIDEO_LINE_MAP_TAG, 0x02, 0x0401_0302_0500_0000),
    (ASPECT_RATIO_TAG, 0x01, 0x0401_0101_0100_0000),
    (FIELD_DOMINANCE_TAG, 0x02, 0x0401_0301_0600_0000),
    (COMPONENT_DEPTH_TAG, 0x02, 0x0401_0503_0a00_0000),
    (HORIZONTAL_SUBSAMPLING_TAG, 0x01, 0x0401_0501_0500_0000),
    (VERTICAL_SUBSAMPLING_TAG, 0x02, 0x0401_0501_1000_0000),
    (LAST_MODIFIED_DATE_TAG, 0x02, 0x0702_0110_0204_0000),
    (CONTENT_STORAGE_TAG, 0x02, 0x0601_0104_0201_0000),
    (PREFACE_VERSION_TAG, 0x02, 0x0301_0201_0500_0000),
    (IDENTIFICATIONS_TAG, 0x02, 0x0601_0104_0604_0000),
    (OPERATIONAL_PATTERN_TAG, 0x05, 0x0102_0203_0000_0000),
    (ESSENCE_CONTAINERS_TAG, 0x05, 0x0102_0210_0201_0000),
    (DESCRIPTIVE_SCHEMES_TAG, 0x05, 0x0102_0210_0202_0000),
    (COMPANY_NAME_TAG, 0x02, 0x0520_0701_0201_0000),
    (PRODUCT_NAME_TAG, 0x02, 0x0520_0701_0301_0000),
    (VERSION_STRING_TAG, 0x02, 0x0520_0701_0501_0000),
    (PRODUCT_UID_TAG, 0x02, 0x0520_0701_0700_0000),
    (MODIFICATION_DATE_TAG, 0x02, 0x0702_0110_0203_0000),
    (THIS_GENERATION_UID_TAG, 0x02, 0x0520_0701_0100_0000),
    (INSTANCE_UID_TAG, 0x01, 0x0101_1502_0000_0000),
    (QUANTIZATION_BITS_TAG, 0x04, 0x0402_0303_0400_0000),
    (LOCKED_TAG, 0x04, 0x0402_0301_0400_0000),
    (SOUND_CODING_TAG, 0x02, 0x0402_0402_0000_0000),
    (AUDIO_SAMPLING_RATE_TAG, 0x05, 0x0402_0301_0101_0000),
    (CHANNEL_COUNT_TAG, 0x05, 0x0402_0101_0400_0000),
    (AVERAGE_BYTES_PER_SECOND_TAG, 0x05, 0x0402_0303_0500_0000),
    (BLOCK_ALIGN_TAG, 0x05, 0x0402_0302_0100_0000),
    (SUB_DESCRIPTORS_TAG, 0x04, 0x0601_0104_060b_0000),
    (EDIT_UNIT_BYTE_COUNT_TAG, 0x04, 0x0406_0201_0000_0000),
    (INDEX_SID_TAG, 0x04, 0x0103_0405_0000_0000),
    (INDEX_BODY_SID_TAG, 0x04, 0x0103_0404_0000_0000),
    (SLICE_COUNT_TAG, 0x04, 0x0404_0401_0100_0000),
    (DELTA_ENTRY_ARRAY_TAG, 0x05, 0x0404_0401_0600_0000),
    (INDEX_ENTRY_ARRAY_TAG, 0x05, 0x0404_0402_0500_0000),
    (INDEX_EDIT_RATE_TAG, 0x05, 0x0530_0406_0000_0000),
    (INDEX_START_TAG, 0x05, 0x0702_0103_010a_0000),
    (INDEX_DURATION_TAG, 0x05, 0x0702_0201_0102_0000),
    (PACKAGE_UID_TAG, 0x01, 0x0101_1510_0000_0000),
    (PACKAGE_TRACKS_TAG, 0x02, 0x0601_0104_0605_0000),
    (PACKAGE_MODIFIED_DATE_TAG, 0x02, 0x0702_0110_0205_0000),
    (PACKAGE_CREATION_DATE_TAG, 0x02, 0x0702_0110_0103_0000),
    (PACKAGE_DESCRIPTOR_TAG, 0x02, 0x0601_0104_0203_0000),
    (TRACK_ID_TAG, 0x02, 0x0107_0101_0000_0000),
    (TRACK_SEQUENCE_TAG, 0x02, 0x0601_0104_0204_0000),
    (TRACK_NUMBER_TAG, 0x02, 0x0104_0103_0000_0000),
    (EDIT_RATE_TAG, 0x02, 0x0530_0405_0000_0000),
    (ORIGIN_TAG, 0x02, 0x0702_0103_0103_0000),
    (DESCRIPTOR_SUB_DESCRIPTORS_TAG, 0x09, 0x0601_0104_0610_0000),
    (AVC_DECODING_DELAY_TAG, 0x0e, 0x0401_0606_010e_0000),
    (AVC_PROFILE_TAG, 0x0e, 0x0401_0606_010a_0000),
    (AVC_LEVEL_TAG, 0x0e, 0x0401_0606_010d_0000),
    (BLACK_LEVEL_TAG, 0x01, 0x0401_0503_0300_0000),
    (WHITE_LEVEL_TAG, 0x01, 0x0401_0503_0400_0000),
    (CHROMA_LEVELS_TAG, 0x02, 0x0401_0503_0500_0000),
    (PIXEL_LAYOUT_TAG, 0x02, 0x0401_0503_0600_0000),
    (JPEG2000_CAPABILITIES_TAG, 0x0a, 0x0401_0603_0100_0000),
    (JPEG2000_GRID_TAGS[0], 0x0a, 0x0401_0603_0200_0000),
    (JPEG2000_GRID_TAGS[1], 0x0a, 0x0401_0603_0300_0000),
    (JPEG2000_GRID_TAGS[2], 0x0a, 0x0401_0603_0400_0000),
    (JPEG2000_GRID_TAGS[3], 0x0a, 0x0401_0603_0500_0000),
    (JPEG2000_GRID_TAGS[4], 0x0a, 0x0401_0603_0600_0000),
    (JPEG2000_GRID_TAGS[5], 0x0a, 0x0401_0603_0700_0000),
    (JPEG2000_GRID_TAGS[6], 0x0a, 0x0401_0603_0800_0000),
    (JPEG2000_GRID_TAGS[7], 0x0a, 0x0401_0603_0900_0000),
    (JPEG2000_COMPONENT_COUNT_TAG, 0x0a, 0x0401_0603_0a00_0000),
    (JPEG2000_COMPONENTS_TAG, 0x0a, 0x0401_0603_0b00_0000),
];

const ALAW_CODING: Label = [
    0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x03, 0x04, 0x02, 0x02, 0x02, 0x03, 0x01, 0x01, 0x00,
];
const LABEL_START: [u8; 7] = [0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01];
const TIMECODE_DATA: [u8; 2] = [1, 1];
const PICTURE_DATA: [u8; 2] = [2, 1];
const SOUND_DATA: [u8; 2] = [2, 2];
const MULTIPLE_WRAPPINGS_MAPPING: u8 = 0x7f;
// smpte st 379-2 element types, one klv per edit unit
const MPEG_PICTURE_ELEMENT: u32 = 0x1501_0501;
const JPEG2000_PICTURE_ELEMENT: u32 = 0x1501_0801;
const VC3_PICTURE_ELEMENT: u32 = 0x1501_0c01;
const PRORES_PICTURE_ELEMENT: u32 = 0x1501_1701;
const SOUND_ELEMENT: u32 = 0x1600_0000;

const BODY_SID: u32 = 1;
const INDEX_SID: u32 = 2;
const TIMECODE_TRACK_ID: u32 = 1;
const FIRST_ESSENCE_TRACK_ID: u32 = 2;

const COMPANY_NAME: &str = "g2g";
const PRODUCT_NAME: &str = "g2g mxfmux";
// random, and the same in every file this writer makes
const PRODUCT_UID: InstanceUid = [
    0x5d, 0x1c, 0x0b, 0x8e, 0x47, 0x3a, 0x4f, 0x21, 0x9a, 0x65, 0x32, 0xe7, 0xc8, 0x14, 0xd0, 0x6b,
];

#[derive(Debug, Clone)]
pub(crate) struct PictureEssence {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) aspect_ratio: (u32, u32),
    pub(crate) coding_label: CodingLabel,
    pub(crate) colorimetry: Colorimetry,
    pub(crate) components: PictureComponents,
    pub(crate) scan: PictureScan,
    pub(crate) coding: PictureCoding,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CodingLabel {
    pub(crate) version: u8,
    // bytes 12 to 15 of the picture coding label
    pub(crate) coding: [u8; 4],
}

#[derive(Debug, Clone)]
pub(crate) enum PictureComponents {
    LumaAndChroma {
        depth: u32,
        subsampling: ChromaSubsampling,
    },
    // each component's letter then its bit depth
    PixelLayout(Vec<u8>),
}

#[derive(Debug, Clone)]
pub(crate) enum PictureCoding {
    Mpeg2,
    Avc(AvcProfile),
    // the codestream's size marker segment from Rsiz on
    Jpeg2000 { image_size: Vec<u8> },
    ProRes,
    D10(D10Format),
    Vc3 { raster: Vc3Raster },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Vc3Raster {
    HighDefinition,
    ResolutionIndependent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PictureScan {
    Progressive,
    Interlaced,
    // smpte st 377-1 numbers the field shown first from 1
    FieldsFrom(u8),
}

struct PictureMapping {
    element: u32,
    container: Label,
    // the stored size is a multiple of this
    block: u32,
}

impl PictureCoding {
    // every frame is a keyframe
    pub(crate) fn is_intra_only(&self) -> bool {
        matches!(
            self,
            Self::Jpeg2000 { .. } | Self::ProRes | Self::D10(_) | Self::Vc3 { .. }
        )
    }

    fn mapping(&self) -> PictureMapping {
        const VIDEO_STREAM: u8 = 0x60;
        const FRAME_WRAPPED: u8 = 0x01;
        const MACROBLOCK: u32 = 16;
        match self {
            Self::Mpeg2 => PictureMapping {
                element: MPEG_PICTURE_ELEMENT,
                container: container_label(0x02, MPEG_ES_MAPPING, VIDEO_STREAM, FRAME_WRAPPED),
                block: MACROBLOCK,
            },
            Self::Avc(_) => PictureMapping {
                element: MPEG_PICTURE_ELEMENT,
                container: container_label(0x0a, AVC_MAPPING, VIDEO_STREAM, FRAME_WRAPPED),
                block: MACROBLOCK,
            },
            Self::Jpeg2000 { .. } => PictureMapping {
                element: JPEG2000_PICTURE_ELEMENT,
                container: container_label(0x07, JPEG2000_MAPPING, FRAME_WRAPPED, 0x00),
                block: 1,
            },
            Self::ProRes => PictureMapping {
                element: PRORES_PICTURE_ELEMENT,
                container: container_label(0x0d, PRORES_MAPPING, FRAME_WRAPPED, 0x00),
                block: 1,
            },
            Self::Vc3 { raster } => PictureMapping {
                element: VC3_PICTURE_ELEMENT,
                container: container_label(0x0a, VC3_MAPPING, FRAME_WRAPPED, 0x00),
                block: match raster {
                    Vc3Raster::HighDefinition => 1,
                    Vc3Raster::ResolutionIndependent => MACROBLOCK,
                },
            },
            Self::D10(format) => PictureMapping {
                element: D10_PICTURE_ELEMENT,
                container: d10_container(*format),
                block: MACROBLOCK,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ChromaSubsampling {
    pub(crate) horizontal: u32,
    pub(crate) vertical: u32,
}

impl ChromaSubsampling {
    // the numbering h.264 and mpeg-2 share: 1 is 4:2:0, 2 is 4:2:2, 3 is 4:4:4
    pub(crate) fn of_chroma_format(chroma_format: u32) -> Self {
        Self {
            horizontal: if chroma_format == 3 { 1 } else { 2 },
            vertical: if chroma_format < 2 { 2 } else { 1 },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AvcProfile {
    pub(crate) profile: u8,
    pub(crate) level: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SoundMapping {
    // smpte st 382
    Wave,
    Aes3,
    // smpte st 388
    Alaw,
    // smpte st 386, beside a D-10 picture
    D10(D10Format),
}

impl SoundMapping {
    fn frame_wrapped_element(self) -> SoundElement {
        match self {
            Self::Wave => SoundElement::Generic(0x01),
            Self::Aes3 => SoundElement::Generic(0x03),
            Self::Alaw => SoundElement::Generic(0x08),
            Self::D10(_) => SoundElement::OnlyOne(D10_SOUND_ELEMENT),
        }
    }

    fn container(self) -> Label {
        match self {
            Self::Wave => container_label(0x01, PCM_MAPPING, 0x01, 0x00),
            Self::Aes3 => container_label(0x01, PCM_MAPPING, 0x03, 0x00),
            Self::Alaw => container_label(0x03, ALAW_MAPPING, 0x01, 0x00),
            Self::D10(format) => d10_container(format),
        }
    }

    fn descriptor(self) -> u8 {
        match self {
            Self::Wave => WAVE_DESCRIPTOR,
            Self::Aes3 => AES3_DESCRIPTOR,
            Self::Alaw | Self::D10(_) => GENERIC_SOUND_DESCRIPTOR,
        }
    }

    pub(crate) fn silence(self) -> u8 {
        const ALAW_ZERO: u8 = 0xd5;
        match self {
            Self::Wave | Self::Aes3 | Self::D10(_) => 0,
            Self::Alaw => ALAW_ZERO,
        }
    }
}

enum SoundElement {
    // byte 15 of a generic container key, whose bytes around it count the sounds
    Generic(u8),
    // the last four bytes of the key of the one sound a mapping has
    OnlyOne(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SoundEssence {
    pub(crate) mapping: SoundMapping,
    pub(crate) sample_bytes: usize,
    pub(crate) channels: u8,
    pub(crate) sample_rate: u32,
}

impl SoundEssence {
    pub(crate) fn new(format: AudioFormat, channels: u8, sample_rate: u32) -> Option<Self> {
        let is_pcm = QUANTIZATION_FORMATS
            .iter()
            .any(|(_, known)| *known == format);
        let mapping = match format {
            AudioFormat::Alaw => SoundMapping::Alaw,
            _ if is_pcm => SoundMapping::Wave,
            _ => return None,
        };
        (channels > 0 && sample_rate > 0).then_some(Self {
            mapping,
            sample_bytes: format.bytes_per_sample()?,
            channels,
            sample_rate,
        })
    }

    pub(crate) fn block_bytes(&self) -> usize {
        self.sample_bytes * usize::from(self.channels)
    }
}

// the exact rate a Q16 one was rounded from: whole, or a thousandth below whole
pub(crate) fn edit_rate(framerate_q16: u32) -> Option<Rational> {
    // containers that store a rounded frame duration move an ntsc rate by a few 65536ths
    const ROUNDING_Q16: u32 = 8;
    const Q16_ONE: u32 = 1 << 16;
    let whole = framerate_q16.checked_add(Q16_ONE / 2)? / Q16_ONE;
    let near = |numerator: u32, denominator: u32| {
        framerate_q16_from_fraction(numerator, denominator)
            .is_some_and(|q16| q16.abs_diff(framerate_q16) <= ROUNDING_Q16)
    };
    let ntsc = whole.checked_mul(1000)?;
    let (numerator, denominator) = if near(whole, 1) {
        (whole, 1)
    } else if near(ntsc, 1001) {
        (ntsc, 1001)
    } else {
        framerate_q16_to_fraction(framerate_q16)
    };
    (numerator > 0).then_some(Rational {
        numerator,
        denominator,
    })
}

#[derive(Debug)]
struct EditUnit {
    pts_ns: Option<u64>,
    keyframe: bool,
    stream_offset: u64,
    // where each sound element starts, from the edit unit's first byte
    sound_offsets: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FileIdentity {
    pub(crate) material_number: [u8; 16],
    pub(crate) created: [u8; 8],
}

pub(crate) struct ContentPackage<'a> {
    pub(crate) picture: Option<&'a [u8]>,
    pub(crate) sounds: Vec<Vec<u8>>,
    pub(crate) pts_ns: Option<u64>,
    pub(crate) keyframe: bool,
}

pub(crate) struct Ending {
    pub(crate) footer: Vec<u8>,
    // replaces the header at the file's start: it has the durations and the footer's place
    pub(crate) header: Vec<u8>,
}

#[derive(Debug)]
pub(crate) struct MxfWriter {
    identity: FileIdentity,
    edit_rate: Rational,
    picture: Option<PictureEssence>,
    sounds: Vec<SoundEssence>,
    units: Vec<EditUnit>,
    header_len: u64,
    body_pack_len: u64,
    essence_len: u64,
}

impl MxfWriter {
    pub(crate) fn new(
        identity: FileIdentity,
        edit_rate: Rational,
        picture: Option<PictureEssence>,
        sounds: Vec<SoundEssence>,
    ) -> Self {
        Self {
            identity,
            edit_rate,
            picture,
            sounds,
            units: Vec::new(),
            header_len: 0,
            body_pack_len: 0,
            essence_len: 0,
        }
    }

    pub(crate) fn is_intra_only(&self) -> bool {
        self.picture
            .as_ref()
            .is_some_and(|picture| picture.coding.is_intra_only())
    }

    pub(crate) fn units(&self) -> u64 {
        self.units.len() as u64
    }

    // rounding spreads a rate like 1601.6 samples a unit evenly
    pub(crate) fn first_sample(&self, sound: usize, unit: u64) -> u64 {
        let numerator = u128::from(self.edit_rate.numerator);
        let samples = u128::from(unit)
            * u128::from(self.sounds[sound].sample_rate)
            * u128::from(self.edit_rate.denominator);
        ((2 * samples + numerator) / (2 * numerator)) as u64
    }

    pub(crate) fn opening(&mut self) -> Vec<u8> {
        let mut file = self.header_partition(None);
        self.header_len = file.len() as u64;
        let mut body_pack = self.partition_pack(&Partition {
            kind: PartitionKind::Body,
            closed: true,
            at: self.header_len,
            previous: 0,
            footer: None,
            header_byte_count: 0,
            index_byte_count: 0,
        });
        self.align(&mut body_pack);
        self.body_pack_len = body_pack.len() as u64;
        file.extend(body_pack);
        file
    }

    // `None` unless the picture is D-10
    pub(crate) fn d10(&self) -> Option<D10Format> {
        match self.picture.as_ref()?.coding {
            PictureCoding::D10(format) => Some(format),
            _ => None,
        }
    }

    fn align(&self, bytes: &mut Vec<u8>) {
        if self.d10().is_some() {
            push_alignment(bytes);
        }
    }

    fn d10_content_package(&self, format: D10Format, package: &ContentPackage<'_>) -> Vec<u8> {
        let unit = self.units();
        let sound = self
            .sounds
            .iter()
            .zip(&package.sounds)
            .map(|(sound, pcm)| {
                d10_sound_element(pcm, sound.channels, sound.sample_bytes, &format, unit)
            })
            .next();
        let picture = package.picture.unwrap_or_default();
        format.content_package(&d10_container(format), unit, picture, sound)
    }

    pub(crate) fn content_package(&mut self, package: ContentPackage<'_>) -> Vec<u8> {
        if let Some(format) = self.d10() {
            let bytes = self.d10_content_package(format, &package);
            self.push_unit(&package, Vec::new(), bytes.len());
            return bytes;
        }
        let mut bytes = Vec::new();
        if let (Some(bytes_of_picture), Some(picture)) = (package.picture, &self.picture) {
            let key = essence_key(picture.coding.mapping().element);
            bytes = klv(&key, bytes_of_picture);
        }
        let mut sound_offsets = Vec::with_capacity(package.sounds.len());
        for (sound, samples) in package.sounds.iter().enumerate() {
            sound_offsets.push(bytes.len() as u32);
            bytes.extend(klv(&essence_key(self.sound_track_number(sound)), samples));
        }
        self.push_unit(&package, sound_offsets, bytes.len());
        bytes
    }

    fn push_unit(&mut self, package: &ContentPackage<'_>, sound_offsets: Vec<u32>, bytes: usize) {
        self.units.push(EditUnit {
            pts_ns: package.pts_ns,
            keyframe: package.keyframe,
            stream_offset: self.essence_len,
            sound_offsets,
        });
        self.essence_len += bytes as u64;
    }

    pub(crate) fn ending(&self) -> Result<Ending, G2gError> {
        let footer_at = self.header_len + self.body_pack_len + self.essence_len;
        let mut metadata = self.header_metadata(Some(self.units()));
        self.align(&mut metadata);
        let index = match self.d10() {
            Some(format) => self.constant_index_segment(format),
            None => self.index_segments()?,
        };
        let mut footer = self.partition_pack(&Partition {
            kind: PartitionKind::Footer,
            closed: true,
            at: footer_at,
            previous: self.header_len,
            footer: Some(footer_at),
            header_byte_count: metadata.len() as u64,
            index_byte_count: index.len() as u64,
        });
        self.align(&mut footer);
        footer.extend(metadata);
        footer.extend(index);
        footer.extend(partition_index(&[
            (0, 0),
            (BODY_SID, self.header_len),
            (0, footer_at),
        ]));
        Ok(Ending {
            footer,
            header: self.header_partition(Some(footer_at)),
        })
    }

    fn header_partition(&self, footer: Option<u64>) -> Vec<u8> {
        let mut metadata = self.header_metadata(footer.map(|_| self.units()));
        self.align(&mut metadata);
        // smpte st 386 6.2 puts the index of its constant edit units in the header
        let index = self
            .d10()
            .map(|format| self.constant_index_segment(format))
            .unwrap_or_default();
        let mut partition = self.partition_pack(&Partition {
            kind: PartitionKind::Header,
            closed: footer.is_some(),
            at: 0,
            previous: 0,
            footer,
            header_byte_count: metadata.len() as u64,
            index_byte_count: index.len() as u64,
        });
        self.align(&mut partition);
        partition.extend(metadata);
        partition.extend(index);
        partition
    }

    // smpte st 377-1 table 4
    fn partition_pack(&self, partition: &Partition) -> Vec<u8> {
        const VERSION: [u16; 2] = [1, 3];
        const UNALIGNED: u32 = 1;
        let alignment = match self.d10() {
            Some(_) => D10_ALIGNMENT as u32,
            None => UNALIGNED,
        };
        const OPEN_INCOMPLETE: u8 = 0x01;
        const CLOSED_COMPLETE: u8 = 0x04;
        const BODY_OFFSET: u64 = 0;
        let (kind, body_sid) = match partition.kind {
            PartitionKind::Header => (0x02, 0),
            PartitionKind::Body => (0x03, BODY_SID),
            PartitionKind::Footer => (0x04, 0),
        };
        let index_sid = match partition.index_byte_count {
            0 => 0,
            _ => INDEX_SID,
        };
        let mut value = Vec::new();
        for part in VERSION {
            value.extend_from_slice(&part.to_be_bytes());
        }
        value.extend_from_slice(&alignment.to_be_bytes());
        for offset in [
            partition.at,
            partition.previous,
            partition.footer.unwrap_or(0),
            partition.header_byte_count,
            partition.index_byte_count,
        ] {
            value.extend_from_slice(&offset.to_be_bytes());
        }
        value.extend_from_slice(&index_sid.to_be_bytes());
        value.extend_from_slice(&BODY_OFFSET.to_be_bytes());
        value.extend_from_slice(&body_sid.to_be_bytes());
        value.extend_from_slice(&self.operational_pattern());
        value.extend(label_batch(&self.essence_containers()));
        let status = match partition.closed {
            true => CLOSED_COMPLETE,
            false => OPEN_INCOMPLETE,
        };
        klv(&pack_key(kind, status), &value)
    }

    fn essence_count(&self) -> usize {
        usize::from(self.picture.is_some()) + self.sounds.len()
    }

    // OP1a, streamable and with its essence inside the file
    fn operational_pattern(&self) -> Label {
        const ONE_TRACK: u8 = 0x01;
        const SEVERAL_TRACKS: u8 = 0x09;
        let qualifiers = match self.essence_count() {
            1 => ONE_TRACK,
            _ => SEVERAL_TRACKS,
        };
        [
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01, 0x01,
            qualifiers, 0x00,
        ]
    }

    fn essence_containers(&self) -> Vec<Label> {
        let mut labels = Vec::new();
        labels.extend(
            self.picture
                .as_ref()
                .map(|picture| picture.coding.mapping().container),
        );
        for sound in &self.sounds {
            let label = sound.mapping.container();
            if !labels.contains(&label) {
                labels.push(label);
            }
        }
        if labels.len() > 1 {
            labels.push(multiple_wrappings());
        }
        labels
    }

    fn sound_track_number(&self, sound: usize) -> u32 {
        match self.sounds[sound].mapping.frame_wrapped_element() {
            SoundElement::Generic(element_type) => {
                let count = self.sounds.len() as u32;
                SOUND_ELEMENT | count << 16 | u32::from(element_type) << 8 | (sound as u32 + 1)
            }
            SoundElement::OnlyOne(element) => element,
        }
    }

    fn uid(&self, set: u16) -> InstanceUid {
        let mut uid = self.identity.material_number;
        uid[14..].copy_from_slice(&set.to_be_bytes());
        uid
    }

    fn package_id(&self, package: Package) -> [u8; 32] {
        const START: [u8; 13] = [
            0x06, 0x0a, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x01, 0x0d, 0x00, 0x13,
        ];
        let mut id = [0; 32];
        id[..START.len()].copy_from_slice(&START);
        id[16..].copy_from_slice(&self.uid(package as u16));
        id
    }

    // `None` writes the unknown duration of a file that is still open
    fn header_metadata(&self, duration: Option<u64>) -> Vec<u8> {
        let duration = duration.map_or(-1, |units| units as i64);
        let created = &self.identity.created;
        let packages = [Package::Material, Package::Source];
        let mut out = primer_pack();
        out.extend(
            self.set(PREFACE, SET_PREFACE)
                .item(LAST_MODIFIED_DATE_TAG, created)
                .item(PREFACE_VERSION_TAG, &[1, 3])
                .item(
                    IDENTIFICATIONS_TAG,
                    &label_batch(&[self.uid(SET_IDENTIFICATION)]),
                )
                .item(CONTENT_STORAGE_TAG, &self.uid(SET_CONTENT_STORAGE))
                .item(OPERATIONAL_PATTERN_TAG, &self.operational_pattern())
                .item(
                    ESSENCE_CONTAINERS_TAG,
                    &label_batch(&self.essence_containers()),
                )
                .item(DESCRIPTIVE_SCHEMES_TAG, &label_batch(&[]))
                .finish(),
        );
        out.extend(
            self.set(IDENTIFICATION, SET_IDENTIFICATION)
                .item(THIS_GENERATION_UID_TAG, &self.uid(SET_GENERATION))
                .text(COMPANY_NAME_TAG, COMPANY_NAME)
                .text(PRODUCT_NAME_TAG, PRODUCT_NAME)
                .text(VERSION_STRING_TAG, env!("CARGO_PKG_VERSION"))
                .item(PRODUCT_UID_TAG, &PRODUCT_UID)
                .item(MODIFICATION_DATE_TAG, created)
                .finish(),
        );
        out.extend(
            self.set(CONTENT_STORAGE, SET_CONTENT_STORAGE)
                .item(
                    PACKAGES_TAG,
                    &label_batch(&packages.map(|package| self.uid(package as u16))),
                )
                .item(
                    ESSENCE_CONTAINER_DATA_SETS_TAG,
                    &label_batch(&[self.uid(SET_CONTAINER_DATA)]),
                )
                .finish(),
        );
        out.extend(
            self.set(ESSENCE_CONTAINER_DATA, SET_CONTAINER_DATA)
                .item(LINKED_PACKAGE_UID_TAG, &self.package_id(Package::Source))
                .u32(INDEX_BODY_SID_TAG, BODY_SID)
                .u32(INDEX_SID_TAG, INDEX_SID)
                .finish(),
        );
        for package in packages {
            self.write_package(package, duration, &mut out);
        }
        self.write_descriptors(&mut out);
        out
    }

    fn write_package(&self, package: Package, duration: i64, out: &mut Vec<u8>) {
        let created = &self.identity.created;
        let track_ids = TIMECODE_TRACK_ID..FIRST_ESSENCE_TRACK_ID + self.essence_count() as u32;
        let tracks: Vec<InstanceUid> = track_ids
            .clone()
            .map(|id| self.uid(package.track_set(id, TRACK)))
            .collect();
        let kind = match package {
            Package::Material => MATERIAL_PACKAGE,
            Package::Source => SOURCE_PACKAGE,
        };
        let mut set = self
            .set(kind, package as u16)
            .item(PACKAGE_UID_TAG, &self.package_id(package))
            .item(PACKAGE_CREATION_DATE_TAG, created)
            .item(PACKAGE_MODIFIED_DATE_TAG, created)
            .item(PACKAGE_TRACKS_TAG, &label_batch(&tracks));
        if package == Package::Source {
            set = set.item(PACKAGE_DESCRIPTOR_TAG, &self.uid(self.top_descriptor()));
        }
        out.extend(set.finish());
        for id in track_ids {
            self.write_track(package, id, duration, out);
        }
    }

    fn write_track(&self, package: Package, id: u32, duration: i64, out: &mut Vec<u8>) {
        let first_sound_id = FIRST_ESSENCE_TRACK_ID + u32::from(self.picture.is_some());
        let (data, element) = match (id, &self.picture) {
            (TIMECODE_TRACK_ID, _) => (TIMECODE_DATA, 0),
            (FIRST_ESSENCE_TRACK_ID, Some(picture)) => {
                (PICTURE_DATA, picture.coding.mapping().element)
            }
            (id, _) => (
                SOUND_DATA,
                self.sound_track_number((id - first_sound_id) as usize),
            ),
        };
        // the source package is where the chain of source clips ends, and only its tracks have essence elements
        let (track_number, source_package, source_track) = match package {
            Package::Material => (0, self.package_id(Package::Source), id),
            Package::Source => (element, [0; 32], 0),
        };
        let data = data_definition(data);
        let sequence = package.track_set(id, TRACK_SEQUENCE);
        let component = package.track_set(id, TRACK_COMPONENT);
        out.extend(
            self.set(TIMELINE_TRACK, package.track_set(id, TRACK))
                .u32(TRACK_ID_TAG, id)
                .u32(TRACK_NUMBER_TAG, track_number)
                .rational(EDIT_RATE_TAG, self.edit_rate)
                .i64(ORIGIN_TAG, 0)
                .item(TRACK_SEQUENCE_TAG, &self.uid(sequence))
                .finish(),
        );
        out.extend(
            self.set(SEQUENCE, sequence)
                .item(DATA_DEFINITION_TAG, &data)
                .i64(COMPONENT_DURATION_TAG, duration)
                .item(
                    STRUCTURAL_COMPONENTS_TAG,
                    &label_batch(&[self.uid(component)]),
                )
                .finish(),
        );
        if id == TIMECODE_TRACK_ID {
            let rate = self.edit_rate;
            let frames_per_second = rate.numerator.div_ceil(rate.denominator);
            out.extend(
                self.set(TIMECODE_COMPONENT, component)
                    .item(DATA_DEFINITION_TAG, &data)
                    .i64(COMPONENT_DURATION_TAG, duration)
                    .i64(START_TIMECODE_TAG, 0)
                    .u16(ROUNDED_TIMECODE_BASE_TAG, frames_per_second as u16)
                    .u8(DROP_FRAME_TAG, 0)
                    .finish(),
            );
            return;
        }
        out.extend(
            self.set(SOURCE_CLIP, component)
                .item(DATA_DEFINITION_TAG, &data)
                .i64(COMPONENT_DURATION_TAG, duration)
                .i64(START_POSITION_TAG, 0)
                .item(SOURCE_PACKAGE_UID_TAG, &source_package)
                .u32(SOURCE_TRACK_ID_TAG, source_track)
                .finish(),
        );
    }

    fn top_descriptor(&self) -> u16 {
        match self.essence_count() {
            1 => SET_FIRST_DESCRIPTOR,
            _ => SET_MULTIPLE_DESCRIPTOR,
        }
    }

    fn write_descriptors(&self, out: &mut Vec<u8>) {
        let count = self.essence_count() as u16;
        if count > 1 {
            let descriptors: Vec<InstanceUid> = (0..count)
                .map(|essence| self.uid(SET_FIRST_DESCRIPTOR + essence))
                .collect();
            let container = match self.essence_containers()[..] {
                [only] => only,
                _ => multiple_wrappings(),
            };
            out.extend(
                self.set(MULTIPLE_DESCRIPTOR, SET_MULTIPLE_DESCRIPTOR)
                    .rational(SAMPLE_RATE_TAG, self.edit_rate)
                    .item(ESSENCE_CONTAINER_TAG, &container)
                    .item(SUB_DESCRIPTORS_TAG, &label_batch(&descriptors))
                    .finish(),
            );
        }
        if let Some(picture) = &self.picture {
            self.write_picture_descriptor(picture, out);
        }
        let first_sound = u16::from(self.picture.is_some());
        for (essence, sound) in (first_sound..).zip(&self.sounds) {
            let block_bytes = sound.block_bytes() as u32;
            // smpte st 386 annex a: a D-10 sound has the picture's rate and four or eight channels
            let (unit_rate, channels) = match sound.mapping {
                SoundMapping::D10(_) => (self.edit_rate, D10Format::sound_channels(sound.channels)),
                _ => (whole(sound.sample_rate), sound.channels),
            };
            let descriptor = self
                .set(sound.mapping.descriptor(), SET_FIRST_DESCRIPTOR + essence)
                .u32(
                    LINKED_TRACK_ID_TAG,
                    FIRST_ESSENCE_TRACK_ID + u32::from(essence),
                )
                .rational(SAMPLE_RATE_TAG, unit_rate)
                .item(ESSENCE_CONTAINER_TAG, &sound.mapping.container())
                .rational(AUDIO_SAMPLING_RATE_TAG, whole(sound.sample_rate))
                .u8(LOCKED_TAG, 1)
                .u32(CHANNEL_COUNT_TAG, u32::from(channels))
                .u32(QUANTIZATION_BITS_TAG, sound.sample_bytes as u32 * 8);
            let descriptor = match sound.mapping {
                SoundMapping::Wave | SoundMapping::Aes3 => {
                    descriptor.u16(BLOCK_ALIGN_TAG, block_bytes as u16).u32(
                        AVERAGE_BYTES_PER_SECOND_TAG,
                        block_bytes.saturating_mul(sound.sample_rate),
                    )
                }
                SoundMapping::Alaw => descriptor.item(SOUND_CODING_TAG, &ALAW_CODING),
                SoundMapping::D10(_) => descriptor,
            };
            out.extend(descriptor.finish());
        }
    }

    fn write_picture_descriptor(&self, picture: &PictureEssence, out: &mut Vec<u8>) {
        const FULL_FRAME: u8 = 0;
        let mapping = picture.coding.mapping();
        // a separate fields layout states the height of one field
        let (frame_layout, fields) = match picture.scan {
            PictureScan::Progressive => (FULL_FRAME, 1),
            _ => (SEPARATE_FIELDS, 2),
        };
        let sampled_height = picture.height / fields;
        let blanking_lines = self.d10().map_or(0, |format| format.blanking_lines()) / fields;
        let display_height = sampled_height - blanking_lines;
        let stored_height = picture.height.next_multiple_of(mapping.block * fields) / fields;
        let mut line_map = Vec::from([0, 0, 0, 2, 0, 0, 0, 4]);
        for line in first_lines(picture) {
            line_map.extend_from_slice(&line.to_be_bytes());
        }
        let kind = match (&picture.components, &picture.coding) {
            (PictureComponents::PixelLayout(_), _) => RGBA_DESCRIPTOR,
            (_, PictureCoding::Mpeg2) => MPEG2_VIDEO_DESCRIPTOR,
            _ => CDCI_DESCRIPTOR,
        };
        let mut coding: Label = [0; 16];
        coding[..12].copy_from_slice(&PICTURE_CODING);
        coding[7] = picture.coding_label.version;
        coding[12..].copy_from_slice(&picture.coding_label.coding);
        let (aspect_width, aspect_height) = picture.aspect_ratio;
        let mut descriptor = self
            .set(kind, SET_FIRST_DESCRIPTOR)
            .u32(LINKED_TRACK_ID_TAG, FIRST_ESSENCE_TRACK_ID)
            .rational(SAMPLE_RATE_TAG, self.edit_rate)
            .item(ESSENCE_CONTAINER_TAG, &mapping.container)
            .u32(
                STORED_WIDTH_TAG,
                picture.width.next_multiple_of(mapping.block),
            )
            .u32(STORED_HEIGHT_TAG, stored_height)
            .u32(SAMPLED_WIDTH_TAG, picture.width)
            .u32(SAMPLED_HEIGHT_TAG, sampled_height)
            .u32(DISPLAY_WIDTH_TAG, picture.width)
            .u32(DISPLAY_HEIGHT_TAG, display_height)
            .u8(FRAME_LAYOUT_TAG, frame_layout)
            .item(VIDEO_LINE_MAP_TAG, &line_map)
            .rational(
                ASPECT_RATIO_TAG,
                Rational {
                    numerator: aspect_width,
                    denominator: aspect_height,
                },
            )
            .item(PICTURE_CODING_TAG, &coding);
        descriptor = match &picture.components {
            PictureComponents::LumaAndChroma { depth, subsampling } => {
                descriptor = descriptor
                    .u32(COMPONENT_DEPTH_TAG, *depth)
                    .u32(HORIZONTAL_SUBSAMPLING_TAG, subsampling.horizontal)
                    .u32(VERTICAL_SUBSAMPLING_TAG, subsampling.vertical);
                match reference_levels(picture.colorimetry.range, *depth) {
                    Some([black, white, chroma]) => descriptor
                        .u32(BLACK_LEVEL_TAG, black)
                        .u32(WHITE_LEVEL_TAG, white)
                        .u32(CHROMA_LEVELS_TAG, chroma),
                    None => descriptor,
                }
            }
            PictureComponents::PixelLayout(components) => {
                const PIXEL_LAYOUT_BYTES: usize = 16;
                let mut layout = components.clone();
                layout.resize(PIXEL_LAYOUT_BYTES, 0);
                descriptor.item(PIXEL_LAYOUT_TAG, &layout)
            }
        };
        for (tag, label) in color_labels(picture.colorimetry) {
            if let Some(label) = label {
                descriptor = descriptor.item(tag, &label);
            }
        }
        if self.d10().is_some() {
            const STANDARD_DEFINITION: u8 = 1;
            descriptor = descriptor
                .u32(DISPLAY_Y_OFFSET_TAG, blanking_lines)
                .u8(SIGNAL_STANDARD_TAG, STANDARD_DEFINITION);
        }
        if let PictureScan::FieldsFrom(first) = picture.scan {
            descriptor = descriptor.u8(FIELD_DOMINANCE_TAG, first);
        }
        let sub_descriptor = self.picture_sub_descriptor(&picture.coding);
        if sub_descriptor.is_some() {
            descriptor = descriptor.item(
                DESCRIPTOR_SUB_DESCRIPTORS_TAG,
                &label_batch(&[self.uid(SET_PICTURE_SUB_DESCRIPTOR)]),
            );
        }
        out.extend(descriptor.finish());
        out.extend(sub_descriptor.into_iter().flatten());
    }

    fn picture_sub_descriptor(&self, coding: &PictureCoding) -> Option<Vec<u8>> {
        match coding {
            PictureCoding::Mpeg2
            | PictureCoding::ProRes
            | PictureCoding::D10(_)
            | PictureCoding::Vc3 { .. } => None,
            PictureCoding::Avc(avc) => {
                const UNKNOWN_DELAY: u8 = 0xff;
                let set = self
                    .set(AVC_SUB_DESCRIPTOR, SET_PICTURE_SUB_DESCRIPTOR)
                    .u8(AVC_DECODING_DELAY_TAG, UNKNOWN_DELAY)
                    .u8(AVC_PROFILE_TAG, avc.profile)
                    .u8(AVC_LEVEL_TAG, avc.level);
                Some(set.finish())
            }
            PictureCoding::Jpeg2000 { image_size } => {
                const CAPABILITIES_BYTES: usize = 2;
                const GRID_BYTES: usize = 4 * JPEG2000_GRID_TAGS.len();
                const COMPONENT_BYTES: usize = 3;
                let (capabilities, rest) = image_size.split_at_checked(CAPABILITIES_BYTES)?;
                let (grid, rest) = rest.split_at_checked(GRID_BYTES)?;
                let (count, components) = rest.split_at_checked(2)?;
                let mut set = self
                    .set(JPEG2000_SUB_DESCRIPTOR, SET_PICTURE_SUB_DESCRIPTOR)
                    .item(JPEG2000_CAPABILITIES_TAG, capabilities);
                for (tag, field) in JPEG2000_GRID_TAGS.into_iter().zip(grid.as_chunks::<4>().0) {
                    set = set.item(tag, field);
                }
                let set = set.item(JPEG2000_COMPONENT_COUNT_TAG, count).item(
                    JPEG2000_COMPONENTS_TAG,
                    &batch(
                        components.len() / COMPONENT_BYTES,
                        COMPONENT_BYTES,
                        components,
                    ),
                );
                Some(set.finish())
            }
        }
    }

    fn set(&self, kind: u8, set: u16) -> SetWriter {
        let mut key = [0; 16];
        key[..HEADER_SET.len()].copy_from_slice(&HEADER_SET);
        key[14] = kind;
        SetWriter::new(key).item(INSTANCE_UID_TAG, &self.uid(set))
    }

    // the stored position of each frame, in the order the frames are shown
    fn stored_of_display(&self) -> Vec<usize> {
        let mut stored: Vec<usize> = (0..self.units.len()).collect();
        if self.units.iter().all(|unit| unit.pts_ns.is_some()) {
            stored.sort_by_key(|&at| self.units[at].pts_ns);
        }
        stored
    }

    fn index_segments(&self) -> Result<Vec<u8>, G2gError> {
        const PREDICTED: u8 = 0x20;
        const BIDIRECTIONAL: u8 = 0x30;
        const BATCH_HEADER_BYTES: usize = 8;
        // the temporal offset, the key frame offset, the flags and the stream offset
        const FIXED_ENTRY_BYTES: usize = 11;
        const SLICE_OFFSET_BYTES: usize = 4;
        // a local set item's length has 16 bits
        const MAX_ENTRY_ARRAY_BYTES: usize = u16::MAX as usize - BATCH_HEADER_BYTES;
        const DELTA_ENTRY_BYTES: usize = 6;
        let sounds = self.sounds.len();
        let entry_bytes = FIXED_ENTRY_BYTES + SLICE_OFFSET_BYTES * sounds;
        let units_per_segment = MAX_ENTRY_ARRAY_BYTES / entry_bytes;
        let stored_of_display = self.stored_of_display();

        let key = index_segment_key();
        let deltas = self.delta_entries(!stored_of_display.is_sorted());
        let mut out = Vec::new();
        let mut keyframe_at = 0;
        let mut latest_shown = None;
        for (segment, units) in self.units.chunks(units_per_segment).enumerate() {
            let start = segment * units_per_segment;
            let mut entries = Vec::with_capacity(units.len() * entry_bytes);
            for (at, unit) in (start..).zip(units) {
                let temporal_offset = stored_of_display[at] as i64 - at as i64;
                let temporal_offset =
                    i8::try_from(temporal_offset).map_err(|_| G2gError::CapsMismatch)?;
                if unit.keyframe {
                    keyframe_at = at;
                }
                let key_frame_offset = (keyframe_at as i64 - at as i64).max(i64::from(i8::MIN));
                let shown_before_an_earlier_frame = unit.pts_ns < latest_shown;
                latest_shown = latest_shown.max(unit.pts_ns);
                let flags = match (unit.keyframe, shown_before_an_earlier_frame) {
                    (true, _) => RANDOM_ACCESS_FLAG,
                    (false, true) => BIDIRECTIONAL,
                    (false, false) => PREDICTED,
                };
                entries.extend_from_slice(&temporal_offset.to_be_bytes());
                entries.extend_from_slice(&(key_frame_offset as i8).to_be_bytes());
                entries.push(flags);
                entries.extend_from_slice(&unit.stream_offset.to_be_bytes());
                for offset in &unit.sound_offsets {
                    entries.extend_from_slice(&offset.to_be_bytes());
                }
            }
            out.extend(
                SetWriter::new(key)
                    .item(
                        INSTANCE_UID_TAG,
                        &self.uid(SET_FIRST_INDEX_SEGMENT + segment as u16),
                    )
                    .rational(INDEX_EDIT_RATE_TAG, self.edit_rate)
                    .i64(INDEX_START_TAG, start as i64)
                    .i64(INDEX_DURATION_TAG, units.len() as i64)
                    .u32(EDIT_UNIT_BYTE_COUNT_TAG, 0)
                    .u32(INDEX_SID_TAG, INDEX_SID)
                    .u32(INDEX_BODY_SID_TAG, BODY_SID)
                    .u8(SLICE_COUNT_TAG, sounds as u8)
                    .item(
                        DELTA_ENTRY_ARRAY_TAG,
                        &batch(self.essence_count(), DELTA_ENTRY_BYTES, &deltas),
                    )
                    .item(
                        INDEX_ENTRY_ARRAY_TAG,
                        &batch(units.len(), entry_bytes, &entries),
                    )
                    .finish(),
            );
        }
        Ok(out)
    }

    fn constant_index_segment(&self, format: D10Format) -> Vec<u8> {
        const DELTA_ENTRY_BYTES: usize = 6;
        // smpte st 377-1: duration 0 stands for the whole essence
        const WHOLE_ESSENCE: i64 = 0;
        let offsets = format.element_offsets(!self.sounds.is_empty());
        let (elements, unit_bytes) = (&offsets[..offsets.len() - 1], offsets[offsets.len() - 1]);
        let mut deltas = Vec::with_capacity(elements.len() * DELTA_ENTRY_BYTES);
        for &offset in elements {
            // not reordered, and in slice 0
            deltas.extend_from_slice(&[0, 0]);
            deltas.extend_from_slice(&(offset as u32).to_be_bytes());
        }
        let mut segment = SetWriter::new(index_segment_key())
            .item(INSTANCE_UID_TAG, &self.uid(SET_FIRST_INDEX_SEGMENT))
            .rational(INDEX_EDIT_RATE_TAG, self.edit_rate)
            .i64(INDEX_START_TAG, 0)
            .i64(INDEX_DURATION_TAG, WHOLE_ESSENCE)
            .u32(EDIT_UNIT_BYTE_COUNT_TAG, unit_bytes as u32)
            .u32(INDEX_SID_TAG, INDEX_SID)
            .u32(INDEX_BODY_SID_TAG, BODY_SID)
            .u8(SLICE_COUNT_TAG, 0)
            .item(
                DELTA_ENTRY_ARRAY_TAG,
                &batch(elements.len(), DELTA_ENTRY_BYTES, &deltas),
            )
            .finish();
        self.align(&mut segment);
        segment
    }

    // where an edit unit's elements start: each sound opens a slice, since the element ahead has no fixed size
    fn delta_entries(&self, reordered: bool) -> Vec<u8> {
        const REORDERED: u8 = 0xff;
        const DELTA: [u8; 4] = [0; 4];
        let mut entries = Vec::new();
        if self.picture.is_some() {
            entries.extend_from_slice(&[if reordered { REORDERED } else { 0 }, 0]);
            entries.extend_from_slice(&DELTA);
        }
        for slice in 1..=self.sounds.len() {
            entries.extend_from_slice(&[0, slice as u8]);
            entries.extend_from_slice(&DELTA);
        }
        entries
    }
}

struct Partition {
    kind: PartitionKind,
    closed: bool,
    at: u64,
    previous: u64,
    footer: Option<u64>,
    header_byte_count: u64,
    index_byte_count: u64,
}

// the numbers that make each set's instance uid unique in the file
const SET_PREFACE: u16 = 1;
const SET_IDENTIFICATION: u16 = 2;
const SET_GENERATION: u16 = 3;
const SET_CONTENT_STORAGE: u16 = 4;
const SET_CONTAINER_DATA: u16 = 5;
const SET_MULTIPLE_DESCRIPTOR: u16 = 6;
const SET_PICTURE_SUB_DESCRIPTOR: u16 = 7;
const SET_FIRST_DESCRIPTOR: u16 = 0x0100;
const SET_FIRST_INDEX_SEGMENT: u16 = 0x4000;
const TRACK: u16 = 0;
const TRACK_SEQUENCE: u16 = 1;
const TRACK_COMPONENT: u16 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Package {
    Material = 0x1000,
    Source = 0x2000,
}

impl Package {
    fn track_set(self, track_id: u32, part: u16) -> u16 {
        const SETS_PER_TRACK: u16 = 4;
        self as u16 + track_id as u16 * SETS_PER_TRACK + part
    }
}

struct SetWriter {
    key: Label,
    items: Vec<u8>,
}

impl SetWriter {
    fn new(key: Label) -> Self {
        Self {
            key,
            items: Vec::new(),
        }
    }

    fn item(mut self, tag: u16, value: &[u8]) -> Self {
        self.items.extend_from_slice(&tag.to_be_bytes());
        self.items
            .extend_from_slice(&(value.len() as u16).to_be_bytes());
        self.items.extend_from_slice(value);
        self
    }

    fn u8(self, tag: u16, value: u8) -> Self {
        self.item(tag, &[value])
    }

    fn u16(self, tag: u16, value: u16) -> Self {
        self.item(tag, &value.to_be_bytes())
    }

    fn u32(self, tag: u16, value: u32) -> Self {
        self.item(tag, &value.to_be_bytes())
    }

    fn i64(self, tag: u16, value: i64) -> Self {
        self.item(tag, &value.to_be_bytes())
    }

    fn rational(self, tag: u16, value: Rational) -> Self {
        let parts = [value.numerator, value.denominator].map(u32::to_be_bytes);
        self.item(tag, parts.as_flattened())
    }

    fn text(self, tag: u16, value: &str) -> Self {
        let units: Vec<u8> = value.encode_utf16().flat_map(u16::to_be_bytes).collect();
        self.item(tag, &units)
    }

    fn finish(self) -> Vec<u8> {
        klv(&self.key, &self.items)
    }
}

fn klv(key: &Label, value: &[u8]) -> Vec<u8> {
    const MAX_LENGTH_BYTES: usize = 5;
    let mut out = Vec::with_capacity(key.len() + MAX_LENGTH_BYTES + value.len());
    out.extend_from_slice(key);
    push_ber_length(&mut out, value.len());
    out.extend_from_slice(value);
    out
}

fn pack_key(kind: u8, status: u8) -> Label {
    let mut key = [0; 16];
    key[..PARTITION_PACK.len()].copy_from_slice(&PARTITION_PACK);
    key[13..15].copy_from_slice(&[kind, status]);
    key
}

fn index_segment_key() -> Label {
    let mut key = [0; 16];
    key[..INDEX_SEGMENT.len()].copy_from_slice(&INDEX_SEGMENT);
    key[13..15].copy_from_slice(&[INDEX_SEGMENT_KIND, 0x01]);
    key
}

pub(crate) fn essence_key(track_number: u32) -> Label {
    let mut key = [0; 16];
    key[..ESSENCE_ELEMENT.len()].copy_from_slice(&ESSENCE_ELEMENT);
    key[12..].copy_from_slice(&track_number.to_be_bytes());
    key
}

fn batch(count: usize, item_bytes: usize, items: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + items.len());
    out.extend_from_slice(&(count as u32).to_be_bytes());
    out.extend_from_slice(&(item_bytes as u32).to_be_bytes());
    out.extend_from_slice(items);
    out
}

fn label_batch(items: &[Label]) -> Vec<u8> {
    batch(
        items.len(),
        core::mem::size_of::<Label>(),
        items.as_flattened(),
    )
}

fn primer_pack() -> Vec<u8> {
    let mut entries = Vec::with_capacity(PRIMER_ENTRIES.len() * PRIMER_ENTRY_LEN);
    for (tag, version, designator) in PRIMER_ENTRIES {
        entries.extend_from_slice(&tag.to_be_bytes());
        entries.extend_from_slice(&LABEL_START);
        entries.push(version);
        entries.extend_from_slice(&designator.to_be_bytes());
    }
    klv(
        &pack_key(PRIMER_PACK_KIND, 0x01),
        &batch(PRIMER_ENTRIES.len(), PRIMER_ENTRY_LEN, &entries),
    )
}

// the random index pack, from the body sid and file offset of each partition
fn partition_index(partitions: &[(u32, u64)]) -> Vec<u8> {
    let mut value = Vec::new();
    for (body_sid, at) in partitions {
        value.extend_from_slice(&body_sid.to_be_bytes());
        value.extend_from_slice(&at.to_be_bytes());
    }
    // the last field is the length of the whole pack, itself included
    const LENGTH_FIELD: usize = 4;
    value.extend_from_slice(&[0; LENGTH_FIELD]);
    let mut pack = klv(&pack_key(RANDOM_INDEX_PACK_KIND, 0x01), &value);
    let length = (pack.len() as u32).to_be_bytes();
    let at = pack.len() - LENGTH_FIELD;
    pack[at..].copy_from_slice(&length);
    pack
}

fn container_label(version: u8, mapping: u8, stream: u8, wrapping: u8) -> Label {
    let mut label = [0; 16];
    label[..CONTAINER_LABEL.len()].copy_from_slice(&CONTAINER_LABEL);
    label[7] = version;
    label[13..].copy_from_slice(&[mapping, stream, wrapping]);
    label
}

fn d10_container(format: D10Format) -> Label {
    const DEFINED_TEMPLATE: u8 = 0x01;
    container_label(0x01, D10_MAPPING, format.number, DEFINED_TEMPLATE)
}

fn multiple_wrappings() -> Label {
    container_label(0x03, MULTIPLE_WRAPPINGS_MAPPING, 0x01, 0x00)
}

// the smpte labels register's names for each colour, with the register version that added them
fn color_labels(colorimetry: Colorimetry) -> [(u16, Option<Label>); 3] {
    let label = |version: u8, kind: u8, value: u8| {
        Some([
            0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, version, 0x04, 0x01, 0x01, 0x01, kind, value,
            0x00, 0x00,
        ])
    };
    let transfer = |version, value| label(version, 0x01, value);
    let equations = |version, value| label(version, 0x02, value);
    let primaries = |version, value| label(version, 0x03, value);
    let transfer = match colorimetry.transfer {
        // BT.601 and BT.709 have one curve
        TransferCharacteristics::Bt601 | TransferCharacteristics::Bt709 => transfer(0x01, 0x02),
        TransferCharacteristics::Srgb => transfer(0x0d, 0x0d),
        TransferCharacteristics::Bt2020 => transfer(0x0e, 0x09),
        TransferCharacteristics::Pq => transfer(0x0d, 0x0a),
        TransferCharacteristics::Hlg => transfer(0x0d, 0x0b),
        _ => None,
    };
    let equations = match colorimetry.matrix {
        MatrixCoefficients::Bt601 => equations(0x01, 0x01),
        MatrixCoefficients::Bt709 => equations(0x01, 0x02),
        MatrixCoefficients::Identity => equations(0x0d, 0x05),
        MatrixCoefficients::Bt2020Ncl => equations(0x0d, 0x06),
        _ => None,
    };
    let primaries = match colorimetry.primaries {
        ColorPrimaries::Smpte170m => primaries(0x06, 0x01),
        ColorPrimaries::Bt470bg => primaries(0x06, 0x02),
        ColorPrimaries::Bt709 => primaries(0x06, 0x03),
        ColorPrimaries::Bt2020 => primaries(0x0d, 0x04),
        _ => None,
    };
    [
        (TRANSFER_CHARACTERISTIC_TAG, transfer),
        (CODING_EQUATIONS_TAG, equations),
        (COLOR_PRIMARIES_TAG, primaries),
    ]
}

// the black and white level and the number of chroma levels
fn reference_levels(range: ColorRange, depth: u32) -> Option<[u32; 3]> {
    if !(8..=16).contains(&depth) {
        return None;
    }
    match range {
        ColorRange::Limited => Some([
            16 << (depth - 8),
            235 << (depth - 8),
            (224 << (depth - 8)) + 1,
        ]),
        ColorRange::Full => Some([0, (1 << depth) - 1, 1 << depth]),
        _ => None,
    }
}

fn data_definition(kind: [u8; 2]) -> Label {
    let mut label = [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x01, 0x03, 0x02, 0, 0, 0, 0, 0,
    ];
    label[11..13].copy_from_slice(&kind);
    label
}

fn whole(number: u32) -> Rational {
    Rational {
        numerator: number,
        denominator: 1,
    }
}

// the first active line of each field of the standard rasters, or of a progressive frame and 0
fn first_lines(picture: &PictureEssence) -> [u32; 2] {
    match picture.coding {
        PictureCoding::D10(format) => return format.first_lines(),
        PictureCoding::Vc3 {
            raster: Vc3Raster::ResolutionIndependent,
        } => return [0, 0],
        _ => {}
    }
    let fields = match picture.height {
        1080 => [21, 584],
        576 => [23, 336],
        480 => [20, 283],
        720 => return [26, 0],
        _ => [0, 0],
    };
    match picture.scan {
        PictureScan::Progressive => [fields[0] * 2, 0],
        _ => fields,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_rates_give_the_exact_edit_rate() {
        let rate = |numerator, denominator| {
            edit_rate(framerate_q16_from_fraction(numerator, denominator).unwrap())
                .map(|rate| (rate.numerator, rate.denominator))
        };
        assert_eq!(rate(25, 1), Some((25, 1)));
        assert_eq!(rate(30_000, 1001), Some((30_000, 1001)));
        assert_eq!(rate(2997, 100), Some((30_000, 1001)));
        assert_eq!(rate(24_000, 1001), Some((24_000, 1001)));
        assert_eq!(rate(25, 2), Some((25, 2)));
        assert_eq!(edit_rate(0), None);
    }

    #[test]
    fn a_long_file_splits_its_index_and_reads_back() {
        let identity = FileIdentity {
            material_number: [7; 16],
            created: [0; 8],
        };
        let sound = SoundEssence::new(AudioFormat::PcmS16Le, 1, 48_000).unwrap();
        let mut writer = MxfWriter::new(identity, whole(25), None, Vec::from([sound; 2]));
        writer.opening();
        const UNITS: u64 = 4000;
        for _ in 0..UNITS {
            writer.content_package(ContentPackage {
                picture: None,
                sounds: Vec::from([Vec::from([0; 4]), Vec::from([0; 4])]),
                pts_ns: None,
                keyframe: true,
            });
        }
        let segments: Vec<IndexSegment> = klvs(&writer.index_segments().unwrap())
            .map(|(_, value)| index_segment(value).unwrap())
            .collect();
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[1].start, segments[0].duration);
        assert_eq!(segments[0].duration + segments[1].duration, UNITS);
        let unit_bytes = 2 * (16 + 1 + 4);
        let entry = segments[1].entries[10];
        assert_eq!(entry.stream_offset, (segments[1].start + 10) * unit_bytes);
        assert_eq!(entry.key_frame_offset, 0);
    }
}
