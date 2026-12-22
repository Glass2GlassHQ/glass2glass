// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "aac-decode")]

#[path = "common/audio_mp4.rs"]
mod audio_mp4;
#[path = "common/collect_sink.rs"]
mod collect_sink;

use std::path::PathBuf;

use audio_mp4::{full_box, mp4_box};
use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::PipelinePacket;
use g2g_core::time::ticks_to_ns;
use g2g_core::{AsyncElement, AudioFormat, ByteStreamEncoding, Caps, PropValue, ANY_CHANNELS};
use g2g_plugins::mp4demux::Mp4Demux;
use g2g_plugins::symphoniadec::AacDec;

// 16 AAC frames, its moov after its mdat and one media edit past the priming
const FIXTURE: &str = "tests/fixtures/audio_aac_48000.m4a";
const SAMPLE_RATE: u32 = 48_000;
const PRIMING_SAMPLES: u32 = 1024;
const SAMPLES_PER_MS: u32 = SAMPLE_RATE / 1000;
// mono s16
const BYTES_PER_SAMPLE_FRAME: usize = 2;
const EMPTY_EDIT: u32 = u32::MAX;
const NORMAL_RATE: u32 = 0x0001_0000;
const MS: u64 = 1_000_000;

fn fixture() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    std::fs::read(path).expect("the fixture is checked in")
}

fn box_at(file: &[u8], kind: &[u8; 4]) -> std::ops::Range<usize> {
    let kind_at = file.windows(4).position(|window| window == kind);
    let start = kind_at.expect("the fixture has the box") - 4;
    let size = u32::from_be_bytes(file[start..start + 4].try_into().unwrap());
    start..start + size as usize
}

// the movie timescale is in milliseconds
fn with_delayed_edit(delay_ms: u32, media_time: u32, duration_ms: u32) -> Vec<u8> {
    let mut file = fixture();
    let entries: Vec<u8> = [
        2,
        delay_ms,
        EMPTY_EDIT,
        NORMAL_RATE,
        duration_ms,
        media_time,
        NORMAL_RATE,
    ]
    .iter()
    .flat_map(|value: &u32| value.to_be_bytes())
    .collect();
    let edts = mp4_box(b"edts", &full_box(b"elst", &entries));
    let old = box_at(&file, b"edts");
    let grown = (edts.len() - old.len()) as u32;
    for parent in [b"moov", b"trak"] {
        let at = box_at(&file, parent);
        let size = (at.len() as u32 + grown).to_be_bytes();
        file[at.start..at.start + 4].copy_from_slice(&size);
    }
    file.splice(old, edts);
    file
}

struct Decoded {
    pcm: Vec<u8>,
    first_pts_ns: u64,
}

async fn decode(file: &[u8]) -> Decoded {
    let mut demux = Mp4Demux::new();
    demux
        .set_property("stream", PropValue::Str("aac".into()))
        .expect("stream=aac");
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Mp4,
        })
        .expect("configure the demuxer");
    let mut demuxed = CollectSink::default();
    feed_in_chunks(&mut demux, file, &mut demuxed).await;

    let mut decoder = AacDec::new();
    decoder
        .configure_pipeline(&Caps::Audio {
            format: AudioFormat::Aac,
            channels: ANY_CHANNELS,
            sample_rate: 0,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        })
        .expect("configure the decoder");
    let mut decoded = CollectSink::default();
    for packet in demuxed.packets {
        decoder.process(packet, &mut decoded).await.expect("decode");
    }
    decoder
        .process(PipelinePacket::Eos, &mut decoded)
        .await
        .expect("eos");

    let frames = || {
        decoded.packets.iter().filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
    };
    Decoded {
        pcm: frames()
            .flat_map(|frame| frame.domain.require_system_slice("test").expect("pcm"))
            .copied()
            .collect(),
        first_pts_ns: frames().next().expect("decoded audio").timing.pts_ns,
    }
}

#[tokio::test]
async fn a_delayed_edit_starts_at_its_own_sample() {
    const INTO_FRAME_SAMPLES: u32 = 300;
    const MEDIA_TIME: u32 = PRIMING_SAMPLES + INTO_FRAME_SAMPLES;
    const PRESENTED_MS: u32 = 150;
    let undelayed = decode(&with_delayed_edit(0, MEDIA_TIME, PRESENTED_MS)).await;
    assert_eq!(
        undelayed.first_pts_ns,
        ticks_to_ns(MEDIA_TIME.into(), SAMPLE_RATE)
    );
    assert_eq!(
        undelayed.pcm.len(),
        PRESENTED_MS as usize * SAMPLES_PER_MS as usize * BYTES_PER_SAMPLE_FRAME
    );
    // shorter and longer than the audio the first frame has ahead of the edit
    for delay_ms in [2, 100] {
        let delayed = decode(&with_delayed_edit(delay_ms, MEDIA_TIME, PRESENTED_MS)).await;
        assert!(delayed.pcm == undelayed.pcm, "delay {delay_ms} ms");
        assert_eq!(
            delayed.first_pts_ns,
            undelayed.first_pts_ns + u64::from(delay_ms) * MS
        );
    }
}
