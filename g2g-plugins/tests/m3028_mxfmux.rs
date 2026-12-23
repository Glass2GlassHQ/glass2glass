// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::path::PathBuf;
use std::task::{Context, Poll};

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    AudioFormat, Caps, ChannelLayout, Frame, FrameTiming, G2gError, MultiInputElement, OutputSink,
    PipelineClock, PipelinePacket, PushOutcome,
};
use g2g_plugins::mxfdemux::forwardable_tracks;
use g2g_plugins::mxfmux::MxfMux;
use g2g_plugins::registry::default_registry;

const VIDEO: &str = "h264_640x480_bframes.h264";
const VIDEO_FRAMES: usize = 12;
const SOUND: &str = "sine_8k_stereo_s16le.wav";
// ffmpeg writes a LIST chunk ahead of the samples
const WAV_HEADER_BYTES: usize = 78;
const SOUND_BLOCK_BYTES: usize = 4;
const PARTITION_KEY: [u8; 13] = [
    0x06, 0x0e, 0x2b, 0x34, 0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01,
];
const PICTURE_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x15, 0x01, 0x05, 0x01,
];
const SOUND_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x16, 0x01, 0x01, 0x01,
];

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("g2g-m3028-{}-{name}", std::process::id()))
}

async fn run(line: &str) -> Result<(), String> {
    let graph = parse_launch(&default_registry(), line).map_err(|e| format!("{line}: {e}"))?;
    let ran = run_graph(graph, &ZeroClock, 4).await;
    ran.map(|_| ()).map_err(|e| format!("{line}: {e:?}"))
}

fn take(path: &PathBuf) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap();
    std::fs::remove_file(path).ok();
    bytes
}

fn video_and_sound() -> String {
    format!(
        "filesrc location={} ! h264parse ! m.  filesrc location={} ! wavparse ! m. ",
        fixture(VIDEO),
        fixture(SOUND)
    )
}

async fn muxed(name: &str, sources: &str) -> Vec<u8> {
    let path = temp_path(name);
    run(&format!(
        "{sources} mxfmux name=m ! filesink location={}",
        path.display()
    ))
    .await
    .unwrap();
    take(&path)
}

// each klv's file offset, key and value
fn klvs(file: &[u8]) -> Vec<(usize, &[u8], &[u8])> {
    let mut found = Vec::new();
    let mut at = 0;
    while at < file.len() {
        let first = file[at + 16];
        let length_bytes = if first < 0x80 {
            0
        } else {
            usize::from(first & 0x7F)
        };
        let value_at = at + 17 + length_bytes;
        let len = match length_bytes {
            0 => usize::from(first),
            _ => file[at + 17..value_at]
                .iter()
                .fold(0, |len, &byte| len << 8 | usize::from(byte)),
        };
        found.push((at, &file[at..at + 16], &file[value_at..value_at + len]));
        at = value_at + len;
    }
    found
}

fn u64_at(value: &[u8], at: usize) -> u64 {
    u64::from_be_bytes(value[at..at + 8].try_into().unwrap())
}

#[tokio::test]
async fn each_edit_unit_has_a_picture_and_its_samples() {
    let file = muxed("units.mxf", &video_and_sound()).await;
    let klvs = klvs(&file);

    let partitions: Vec<_> = klvs
        .iter()
        .filter(|(_, key, _)| key.starts_with(&PARTITION_KEY) && matches!(key[13], 2..=4))
        .collect();
    let kinds: Vec<[u8; 2]> = partitions
        .iter()
        .map(|(_, key, _)| [key[13], key[14]])
        .collect();
    // the header was written open, and closed and complete once the durations were known
    assert_eq!(kinds, [[2, 4], [3, 4], [4, 4]]);
    let footer_at = partitions[2].0 as u64;
    assert_eq!(u64_at(partitions[0].2, 24), footer_at);
    let (_, _, random_index) = klvs.last().unwrap();
    let listed: Vec<u64> = (0..3)
        .map(|entry| u64_at(random_index, entry * 12 + 4))
        .collect();
    let places: Vec<u64> = partitions.iter().map(|(at, _, _)| *at as u64).collect();
    assert_eq!(listed, places);

    let pictures: Vec<u8> = klvs
        .iter()
        .filter(|(_, key, _)| *key == PICTURE_KEY)
        .flat_map(|(_, _, value)| value.to_vec())
        .collect();
    assert_eq!(pictures, std::fs::read(fixture(VIDEO)).unwrap());

    let sounds: Vec<&[u8]> = klvs
        .iter()
        .filter(|(_, key, _)| *key == SOUND_KEY)
        .map(|(_, _, value)| *value)
        .collect();
    // 8000 Hz at 30 frames a second is 266.67 samples a frame
    let samples: Vec<usize> = sounds
        .iter()
        .map(|value| value.len() / SOUND_BLOCK_BYTES)
        .collect();
    assert_eq!(samples, [267, 266, 267].repeat(VIDEO_FRAMES / 3));
    let written = sounds.concat();
    let source = &std::fs::read(fixture(SOUND)).unwrap()[WAV_HEADER_BYTES..];
    let shared = written.len().min(source.len());
    assert!(shared > 0 && written[..shared] == source[..shared]);
    assert!(written[shared..].iter().all(|&byte| byte == 0));
}

#[tokio::test]
async fn mxfdemux_reads_the_file_back() {
    let mxf = temp_path("back.mxf");
    std::fs::write(&mxf, muxed("source.mxf", &video_and_sound()).await).unwrap();
    let tracks = forwardable_tracks(&std::fs::read(&mxf).unwrap());
    let streams: Vec<&str> = tracks.iter().map(|track| track.stream_name()).collect();
    assert_eq!(streams, ["h264", "S16LE"]);

    let remuxed = temp_path("again.mxf");
    run(&format!(
        "filesrc location={} ! mxfdemux name=d  d.video_0 ! queue ! m.  d.audio_0 ! queue ! m.  \
         mxfmux name=m ! filesink location={}",
        mxf.display(),
        remuxed.display()
    ))
    .await
    .unwrap();
    let (first, second) = (take(&mxf), take(&remuxed));
    let essence = |file: &[u8]| -> Vec<u8> {
        klvs(file)
            .iter()
            .filter(|(_, key, _)| *key == PICTURE_KEY || *key == SOUND_KEY)
            .flat_map(|(_, _, value)| value.to_vec())
            .collect()
    };
    assert!(essence(&first) == essence(&second));
    // the index segment's items after its instance uid, reordering included, survive the round trip
    let index = |file: &[u8]| -> Vec<u8> {
        klvs(file)
            .iter()
            .find(|(_, key, _)| key[4..6] == [0x02, 0x53] && key[13] == 0x10)
            .map(|(_, _, value)| value[20..].to_vec())
            .unwrap()
    };
    assert_eq!(index(&first), index(&second));
}

#[tokio::test]
async fn sound_alone_is_written_whole() {
    let source = format!("filesrc location={} ! wavparse !", fixture(SOUND));
    let file = muxed("sound.mxf", &source).await;
    let written: Vec<u8> = klvs(&file)
        .iter()
        .filter(|(_, key, _)| *key == SOUND_KEY)
        .flat_map(|(_, _, value)| value.to_vec())
        .collect();
    assert!(written == std::fs::read(fixture(SOUND)).unwrap()[WAV_HEADER_BYTES..]);
}

#[tokio::test]
async fn essences_without_a_mapping_are_refused() {
    let line = format!(
        "filesrc location={} ! aacparse ! mxfmux ! fakesink",
        fixture("aac_stereo_44100_adts.aac")
    );
    assert!(run(&line).await.is_err());
    let video = format!("filesrc location={} ! h264parse ! m. ", fixture(VIDEO));
    let two_pictures = format!("{video} {video} mxfmux name=m ! fakesink");
    assert!(run(&two_pictures).await.is_err());
}

#[derive(Default)]
struct Written(Vec<u8>);

impl OutputSink for Written {
    fn poll_push(
        &mut self,
        _cx: &mut Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            self.0.extend(frame.domain.as_system_slice().unwrap());
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

#[tokio::test]
async fn a_timestamp_days_ahead_writes_no_silence() {
    const PIECE_NS: u64 = 100_000_000;
    const PIECE_BYTES: usize = 4800 * 2;
    const DAY_NS: u64 = 24 * 3600 * 1_000_000_000;
    let mut mux = MxfMux::new(1);
    let caps = Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 1,
        sample_rate: 48_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    mux.configure_pipeline(0, &caps).unwrap();
    let mut written = Written::default();
    let timestamps = [0, PIECE_NS, 3 * DAY_NS, 3 * DAY_NS + PIECE_NS, 4 * PIECE_NS];
    for (piece, pts_ns) in timestamps.into_iter().enumerate() {
        let timing = FrameTiming {
            pts_ns,
            duration_ns: PIECE_NS,
            ..FrameTiming::default()
        };
        let samples = vec![piece as u8 + 1; PIECE_BYTES];
        let frame = Frame::from_system_bytes(samples, timing, piece as u64);
        mux.process(0, PipelinePacket::DataFrame(frame), &mut written)
            .await
            .unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut written)
        .await
        .unwrap();
    let sound: Vec<u8> = klvs(&written.0)
        .iter()
        .filter(|(_, key, _)| *key == SOUND_KEY)
        .flat_map(|(_, _, value)| value.to_vec())
        .collect();
    let expected: Vec<u8> = (1..=5).flat_map(|piece| vec![piece; PIECE_BYTES]).collect();
    assert!(sound == expected, "{} bytes of sound", sound.len());
}
