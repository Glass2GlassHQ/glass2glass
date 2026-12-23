// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::{AsyncElement, ByteStreamEncoding, Caps, PipelinePacket, Segment};
use g2g_plugins::mp4demux::Mp4Demux;

// ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25 -frames:v 1 -c:v libx264 -bf 0 -bsf:v setts=pts=PTS:dts=PTS-5*DURATION
const ONE_PICTURE: &[u8] = include_bytes!("fixtures/mp4_long_composition_offset.mp4");
const PICTURE_TICKS: u32 = 512;
const COMPOSITION_OFFSET_TICKS: u32 = 5 * PICTURE_TICKS;

// Dolby's muxer counts the composition offset in the mdhd duration, ffmpeg leaves it out
fn with_media_duration(ticks: u32) -> Vec<u8> {
    const DURATION_AFTER_FOURCC: usize = 4 + 16;
    let mut file = ONE_PICTURE.to_vec();
    let at = file
        .windows(4)
        .position(|window| window == b"mdhd")
        .expect("an mdhd")
        + DURATION_AFTER_FOURCC;
    assert_eq!(file[at..at + 4], PICTURE_TICKS.to_be_bytes());
    file[at..at + 4].copy_from_slice(&ticks.to_be_bytes());
    file
}

#[tokio::test]
async fn a_composition_offset_inside_the_media_duration_is_applied() {
    let file = with_media_duration(COMPOSITION_OFFSET_TICKS + PICTURE_TICKS);
    let mut demux = Mp4Demux::new();
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Mp4,
        })
        .expect("mp4 input");
    let mut out = CollectSink::default();
    feed_in_chunks(&mut demux, &file, &mut out).await;
    let mut segment = Segment::new();
    let mut presented = Vec::new();
    for packet in out.packets {
        match packet {
            PipelinePacket::Segment(next) => segment = next,
            PipelinePacket::DataFrame(frame) => {
                presented.push(segment.to_running_time(frame.timing.pts_ns));
            }
            _ => {}
        }
    }
    assert_eq!(presented, [Some(0)]);
}
