// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, Dim, FrameTiming, PipelinePacket, VideoCodec,
};
use g2g_plugins::mp4demux::Mp4Demux;

// written by tools/avc-intra-mov-fixtures.sh
const FILE: &[u8] = include_bytes!("fixtures/avc_intra_50_720p.mov");
const FILE_FOURCC: &[u8; 4] = b"ai5q";
const FOURCCS: [&[u8; 4]; 12] = [
    b"ai12", b"ai13", b"ai15", b"ai16", b"ai1p", b"ai1q", b"ai52", b"ai53", b"ai55", b"ai56",
    b"ai5p", b"ai5q",
];

fn find(kind: &[u8; 4]) -> usize {
    FILE.windows(4).position(|bytes| bytes == kind).unwrap()
}

// the file's one sample, which gst's qtdemux and ffmpeg both send on as it is stored
fn stored_sample() -> &'static [u8] {
    let kind_at = find(b"mdat");
    let size = u32::from_be_bytes(FILE[kind_at - 4..kind_at].try_into().unwrap());
    &FILE[kind_at + 4..kind_at - 4 + size as usize]
}

#[tokio::test]
async fn every_avc_intra_sample_entry_gives_the_stored_byte_stream() {
    let fourcc_at = find(FILE_FOURCC);
    for fourcc in FOURCCS {
        let mut file = FILE.to_vec();
        file[fourcc_at..fourcc_at + 4].copy_from_slice(fourcc);
        let mut demux = Mp4Demux::new();
        demux
            .configure_pipeline(&Caps::ByteStream {
                encoding: ByteStreamEncoding::Mp4,
            })
            .unwrap();
        let mut sink = CollectSink::default();
        feed_in_chunks(&mut demux, &file, &mut sink).await;
        let caps = sink.packets.iter().find_map(|packet| match packet {
            PipelinePacket::CapsChanged(caps) => Some(caps),
            _ => None,
        });
        assert!(
            matches!(
                caps,
                Some(Caps::CompressedVideo {
                    codec: VideoCodec::H264,
                    width: Dim::Fixed(960),
                    height: Dim::Fixed(720),
                    ..
                })
            ),
            "{caps:?}"
        );
        let frames: Vec<(&[u8], FrameTiming)> = sink
            .packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => {
                    Some((frame.domain.as_system_slice().unwrap(), frame.timing))
                }
                _ => None,
            })
            .collect();
        let [(sample, timing)] = frames[..] else {
            panic!("{} frames", frames.len());
        };
        assert!(sample == stored_sample());
        assert!(timing.keyframe);
    }
}
