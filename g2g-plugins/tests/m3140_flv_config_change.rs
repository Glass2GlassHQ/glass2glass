// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::{AsyncElement, ByteStreamEncoding, Caps, PipelinePacket};
use g2g_plugins::flvdemux::{FlvDemux, FlvStream};

// two libx264 and AAC files of ffmpeg's, 64x48 with 44.1 kHz mono then 128x96 with 48 kHz stereo,
// the tags of the second behind those of the first, as ffmpeg and gst's flvmux write a config change
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/flv_config_change.flv"
);
const PICTURES_PER_FILE: usize = 25;
const SPS: u8 = 7;
// so one buffer has the units before and after the change, and another run has them apart
const CHUNK_LENS: [usize; 2] = [usize::MAX, 512];

async fn demux(stream: FlvStream, chunk_len: usize) -> Vec<PipelinePacket> {
    let mut demux = FlvDemux::new().with_stream(stream);
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Flv,
        })
        .unwrap();
    let mut sink = CollectSink::default();
    let file = std::fs::read(FIXTURE).unwrap();
    for chunk in file.chunks(chunk_len) {
        let frame = Frame::from_system_bytes(chunk.to_vec(), FrameTiming::default(), 0);
        demux
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
    }
    demux.process(PipelinePacket::Eos, &mut sink).await.unwrap();
    sink.packets
}

fn payload(packet: &PipelinePacket) -> Option<&[u8]> {
    match packet {
        PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
        _ => None,
    }
}

fn sps(access_unit: &[u8]) -> Option<&[u8]> {
    let starts: Vec<usize> = access_unit
        .windows(4)
        .enumerate()
        .filter(|(_, window)| *window == [0, 0, 0, 1])
        .map(|(at, _)| at + 4)
        .collect();
    starts.iter().enumerate().find_map(|(index, &start)| {
        let end = starts
            .get(index + 1)
            .map_or(access_unit.len(), |next| next - 4);
        (access_unit[start] & 0x1F == SPS).then(|| &access_unit[start..end])
    })
}

#[tokio::test]
async fn each_picture_size_starts_with_its_parameter_sets() {
    for chunk_len in CHUNK_LENS {
        let packets = demux(FlvStream::H264, chunk_len).await;
        let pictures: Vec<&[u8]> = packets.iter().filter_map(payload).collect();
        assert_eq!(pictures.len(), 2 * PICTURES_PER_FILE);
        let with_sps: Vec<usize> = (0..pictures.len())
            .filter(|&picture| sps(pictures[picture]).is_some())
            .collect();
        assert_eq!(with_sps, [0, PICTURES_PER_FILE], "chunks of {chunk_len}");
        assert_ne!(sps(pictures[0]), sps(pictures[PICTURES_PER_FILE]));
    }
}

#[tokio::test]
async fn each_sound_format_has_its_caps_and_adts_headers() {
    for chunk_len in CHUNK_LENS {
        let packets = demux(FlvStream::Aac, chunk_len).await;
        let mut formats = Vec::new();
        for packet in &packets {
            if let PipelinePacket::CapsChanged(Caps::Audio {
                channels,
                sample_rate,
                ..
            }) = packet
            {
                formats.push((*sample_rate, *channels));
            }
            let Some(adts) = payload(packet) else {
                continue;
            };
            let sample_rate = match adts[2] >> 2 & 0x0F {
                3 => 48_000,
                4 => 44_100,
                other => panic!("sampling frequency index {other}"),
            };
            let channels = (adts[2] & 1) << 2 | adts[3] >> 6;
            assert_eq!(formats.last(), Some(&(sample_rate, channels)));
        }
        assert_eq!(formats, [(44_100, 1), (48_000, 2)], "chunks of {chunk_len}");
    }
}
