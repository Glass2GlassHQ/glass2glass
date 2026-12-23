// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::frame::PipelinePacket;
use g2g_core::{AsyncElement, PropValue};
use g2g_plugins::mpeghdec::MpeghDec;

use crate::collect_sink::CollectSink;
use crate::mpegh_fixtures::{data_frames, first_caps};

pub(crate) const CICP_STEREO: i64 = 2;

pub(crate) async fn decode_mpegh(
    packets: &[PipelinePacket],
    target_layout: i64,
) -> Vec<PipelinePacket> {
    let mut decoder = MpeghDec::new();
    decoder
        .set_property("target-layout", PropValue::Int(target_layout))
        .expect("a CICP layout");
    decoder
        .configure_pipeline(&first_caps(packets).expect("the demuxer announces caps"))
        .expect("MPEG-H caps");
    let mut sink = CollectSink::default();
    for packet in packets {
        decoder
            .process(packet.share(), &mut sink)
            .await
            .expect("decode");
    }
    decoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("drain");
    sink.packets
}

pub(crate) fn pcm_bytes(packets: &[PipelinePacket]) -> Vec<u8> {
    data_frames(packets)
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect()
}
