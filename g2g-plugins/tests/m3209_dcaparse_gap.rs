// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/raw_convert.rs"]
mod raw_convert;

use collect_sink::CollectSink;
use g2g_core::{AsyncElement, AudioFormat, Frame, FrameTiming, PipelinePacket};
use g2g_plugins::dcaparse::DcaParse;
use g2g_plugins::typefind::elementary_audio_caps;
use raw_convert::read_fixture;

#[tokio::test]
async fn the_held_frame_goes_out_ahead_of_a_gap() {
    let stream = read_fixture("dts_stereo_48000.dts");
    let mut parser = DcaParse::new();
    parser
        .configure_pipeline(&elementary_audio_caps(AudioFormat::Dts))
        .expect("configure");
    let mut sink = CollectSink::default();
    let gap = PipelinePacket::Gap {
        pts_ns: 0,
        duration_ns: 1,
    };
    let frame = Frame::from_system_bytes(stream.clone(), FrameTiming::default(), 0);
    for packet in [PipelinePacket::DataFrame(frame), gap] {
        parser.process(packet, &mut sink).await.expect("process");
    }
    assert!(matches!(
        sink.packets.pop(),
        Some(PipelinePacket::Gap { .. })
    ));
    let sent: Vec<u8> = sink
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
            _ => None,
        })
        .flatten()
        .copied()
        .collect();
    assert!(sent == stream, "{} of {} bytes", sent.len(), stream.len());
}
