// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{AudioFormat, Caps, MultiInputElement};
use g2g_launch::written_bytes;
use g2g_plugins::tsmuxn::TsMux;
use hls_mux_fixture::{frame, CaptureSink};

const FRAME_NS: u64 = 40_000_000;
// an 'AC-4' registration_descriptor, then the DVB AC-4_descriptor of Dolby's streams
const AC4_ES_INFO: [u8; 10] = [0x05, 4, b'A', b'C', b'-', b'4', 0x7F, 2, 0x15, 0x00];

// ETSI TS 103 190-2 annex C: the sync word, a 16-bit frame size, then the raw frame
fn sync_frame(fill: u8) -> Vec<u8> {
    const RAW_FRAME_LEN: u16 = 427;
    let mut frame = vec![0xAC, 0x40];
    frame.extend(RAW_FRAME_LEN.to_be_bytes());
    frame.resize(frame.len() + usize::from(RAW_FRAME_LEN), fill);
    frame
}

#[tokio::test]
async fn ac4_sync_frames_survive_a_transport_stream() {
    let caps = Caps::Audio {
        format: AudioFormat::Ac4,
        channels: 0,
        sample_rate: 0,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    };
    assert_eq!(caps.to_gst_string(), "audio/x-ac4");
    let mut mux = TsMux::new(1);
    mux.configure_pipeline(0, &caps).unwrap();
    let mut sink = CaptureSink::default();
    let frames: Vec<Vec<u8>> = (0..5).map(sync_frame).collect();
    for (index, bytes) in frames.iter().enumerate() {
        let pts_ns = index as u64 * FRAME_NS;
        let timing = FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            ..FrameTiming::default()
        };
        mux.process(0, frame(bytes.clone(), timing), &mut sink)
            .await
            .unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    let ts: Vec<u8> = sink
        .frames
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect();
    assert!(ts.windows(AC4_ES_INFO.len()).any(|w| w == AC4_ES_INFO));

    let path = format!("{}/m2951.ts", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&path, ts).unwrap();
    let demuxed = written_bytes(
        &format!("filesrc location={path} ! tsdemux stream=ac4"),
        "m2951.ac4",
    );
    assert!(demuxed == frames.concat());
}
