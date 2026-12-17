// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::Colorimetry;

use crate::av2obu::{
    content_colorimetry, is_sync_sample, obus, Obu, SequenceHeader, CONTENT_INTERPRETATION,
    SEQUENCE_HEADER, TEMPORAL_DELIMITER,
};

const LAYER_CONFIGURATION: u8 = 16;
const ATLAS_SEGMENT: u8 = 17;
const OPERATING_POINT_SET: u8 = 18;
const MULTI_STREAM_DECODER_OPERATION: u8 = 20;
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
