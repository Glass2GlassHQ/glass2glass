// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::PipelinePacket;
use g2g_core::{AsyncElement, VideoCodec};
use g2g_plugins::h265parse::H265Parse;
use g2g_plugins::typefind::elementary_video_caps;

#[path = "common/annexb.rs"]
mod annexb;
#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::{feed_in_chunks, CollectSink};

const H265: &[u8] = include_bytes!("fixtures/h265_320x180.hevc");
const START_CODE: [u8; 4] = [0, 0, 0, 1];
// the low five bits of nuh_layer_id sit above nuh_temporal_id_plus1
const LAYER_ONE: u8 = 1 << 3;
const NAL_TYPE_SEI_PREFIX: u8 = 39;

// each base layer NAL unit of a picture, then the same units again as layer 1
fn two_layer_access_unit(base: &[u8]) -> Vec<u8> {
    let base_nals: Vec<Vec<u8>> = annexb::nal_payloads(base)
        .into_iter()
        .filter(|nal| (nal[0] >> 1) & 0x3F != NAL_TYPE_SEI_PREFIX)
        .collect();
    let second_layer = base_nals.iter().map(|nal| {
        let mut nal = nal.clone();
        nal[1] |= LAYER_ONE;
        nal
    });
    base_nals
        .iter()
        .cloned()
        .chain(second_layer)
        .flat_map(|nal| [&START_CODE[..], &nal].concat())
        .collect()
}

#[tokio::test]
async fn a_second_layer_stays_in_the_access_unit_of_its_picture() {
    let expected: Vec<Vec<u8>> = annexb::access_units_h265(H265)
        .iter()
        .map(|access_unit| two_layer_access_unit(access_unit))
        .collect();
    assert!(expected.len() > 5);
    let mut parser = H265Parse::reframing();
    parser
        .configure_pipeline(&elementary_video_caps(VideoCodec::H265))
        .expect("configure");
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut parser, &expected.concat(), &mut sink).await;
    let parsed: Vec<Vec<u8>> = sink
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                Some(frame.domain.as_system_slice().expect("system").to_vec())
            }
            _ => None,
        })
        .collect();
    assert_eq!(parsed.len(), expected.len());
    assert_eq!(parsed, expected);
}
