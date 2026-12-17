// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::{Colorimetry, G2gError};

use crate::annexb::BitReader;
use crate::av2obu::{
    obus, Obu, SequenceHeader, CLOSED_LOOP_KEY, SEQUENCE_HEADER, TEMPORAL_DELIMITER,
    TEMPORAL_DELIMITER_UNIT,
};

const LAYER_CONFIGURATION: u8 = 16;
const ATLAS_SEGMENT: u8 = 17;
const OPERATING_POINT_SET: u8 = 18;
const MULTI_STREAM_DECODER_OPERATION: u8 = 20;
const CONTENT_INTERPRETATION: u8 = 24;
const PADDING: u8 = 25;

// the types an MP4 track header has in place of its samples
fn is_decoder_config(obu: &Obu<'_>) -> bool {
    matches!(
        obu.obu_type,
        SEQUENCE_HEADER
            | LAYER_CONFIGURATION
            | ATLAS_SEGMENT
            | OPERATING_POINT_SET
            | MULTI_STREAM_DECODER_OPERATION
    )
}

// None when the OBU has no colour description
fn content_colorimetry(payload: &[u8]) -> Option<Colorimetry> {
    let mut bits = BitReader::new(payload);
    let _scan_type = bits.read_bits(2)?;
    let has_color_description = bits.read_bit()? == 1;
    if !has_color_description {
        return None;
    }
    // the chroma position, pixel aspect and timing flags, then two reserved bits
    bits.skip_bits(5)?;
    let mut preset = 0;
    while bits.read_bit()? == 1 {
        preset += 1;
    }
    let preset = (preset << 2) | bits.read_bits(2)?;
    // the colour primaries, transfer characteristics and matrix coefficients codepoints
    let [primaries, transfer, matrix] = match preset {
        0 => [
            bits.read_bits(8)? as u8,
            bits.read_bits(8)? as u8,
            bits.read_bits(8)? as u8,
        ],
        1 => [1, 1, 1],
        2 => [9, 16, 9],
        3 => [9, 18, 9],
        4 => [1, 13, 0],
        5 => [1, 13, 5],
        _ => return None,
    };
    let is_full_range = bits.read_bit()? == 1;
    Some(Colorimetry::from_cicp(
        primaries,
        transfer,
        matrix,
        is_full_range,
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecoderConfig {
    pub(crate) sequence_header: SequenceHeader,
    pub(crate) colorimetry: Option<Colorimetry>,
    // the body of an av2C box
    pub(crate) record: Vec<u8>,
}

impl DecoderConfig {
    // None until a closed loop keyframe with its sequence header
    pub(crate) fn from_keyframe(unit: &[u8]) -> Option<Self> {
        const VERSION_0: u8 = 0;
        let obus = obus(unit)?;
        if !is_sync_sample(&obus) {
            return None;
        }
        let sequence_header = obus
            .iter()
            .find(|obu| obu.obu_type == SEQUENCE_HEADER)
            .and_then(|obu| SequenceHeader::parse(obu.payload))?;
        let config_obus = obus.iter().filter(|obu| is_decoder_config(obu));
        let last_obu_number = u8::try_from(config_obus.clone().count() - 1).ok()?;
        let mut record = Vec::from([VERSION_0, last_obu_number]);
        for obu in config_obus {
            record.extend_from_slice(&unit[obu.start..obu.end]);
        }
        Some(Self {
            sequence_header,
            colorimetry: obus
                .iter()
                .find(|obu| obu.obu_type == CONTENT_INTERPRETATION)
                .and_then(|obu| content_colorimetry(obu.payload)),
            record,
        })
    }
}

// open loop keyframes have leading pictures that need the pictures before them, so only closed ones are sync samples
fn is_sync_sample(obus: &[Obu<'_>]) -> bool {
    obus.iter()
        .find(|obu| obu.has_frame_header())
        .is_some_and(|obu| obu.obu_type == CLOSED_LOOP_KEY)
}

// the unit as the MP4 muxer stores it, without what the MP4 boxes have, and whether it is a sync sample
pub(crate) fn container_sample(unit: &[u8]) -> (Vec<u8>, bool) {
    let Some(obus) = obus(unit) else {
        return (unit.to_vec(), false);
    };
    let mut sample = Vec::with_capacity(unit.len());
    for obu in &obus {
        let is_redundant = is_decoder_config(obu)
            || matches!(
                obu.obu_type,
                TEMPORAL_DELIMITER | CONTENT_INTERPRETATION | PADDING
            );
        if !is_redundant {
            sample.extend_from_slice(&unit[obu.start..obu.end]);
        }
    }
    (sample, is_sync_sample(&obus))
}

pub(crate) fn unit_from_container_sample(sample: &[u8]) -> Vec<u8> {
    if sample.starts_with(&TEMPORAL_DELIMITER_UNIT) {
        return sample.to_vec();
    }
    [TEMPORAL_DELIMITER_UNIT.as_slice(), sample].concat()
}

// the config OBUs of an av2C body, each with its size
pub(crate) fn parse_decoder_config_record(record: &[u8]) -> Result<Vec<Vec<u8>>, G2gError> {
    let [version_and_unused, last_obu_number, config @ ..] = record else {
        return Err(G2gError::CapsMismatch);
    };
    let is_version_0 = version_and_unused >> 4 == 0;
    let config_obus = obus(config)
        .filter(|obus| is_version_0 && obus.len() == usize::from(*last_obu_number) + 1)
        .ok_or(G2gError::CapsMismatch)?;
    Ok(config_obus
        .iter()
        .map(|obu| config[obu.start..obu.end].to_vec())
        .collect())
}
