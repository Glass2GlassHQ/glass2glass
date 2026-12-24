// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "opus", feature = "vorbis"))]

use g2g_core::time::ns_to_ticks;
use g2g_core::{Seek, SeekFlags, SeekType};

#[path = "common/seek_passes.rs"]
mod seek_passes;
use seek_passes::{fixture, passes_of, Pass};

const MS: u64 = 1_000_000;
const SAMPLE_RATE: u32 = 48_000;
// mono s16
const BYTES_PER_SAMPLE: usize = 2;

// ffmpeg -f lavfi -i "aevalsrc=0.4*sin(2*PI*(200+150*t)*t)+0.2*(random(0)-0.5):s=48000:d=3" -ac 1 -c:a libopus -application lowdelay -b:a 32k,
//   the others with -c copy, and the second set with -c:a libvorbis -q:a 0
const OPUS: [&str; 4] = [
    "preroll/opus.ogg",
    "preroll/opus.mkv",
    "preroll/opus.webm",
    "preroll/opus.mp4",
];
const VORBIS: [&str; 4] = [
    "preroll/vorbis.ogg",
    "preroll/vorbis.mov",
    "preroll/vorbis.mkv",
    "preroll/vorbis.webm",
];

fn line(name: &str) -> String {
    let (demux, decoder) = match name {
        "preroll/opus.ogg" => ("oggdemux", "opusdec"),
        "preroll/opus.mp4" => ("qtdemux stream=opus", "opusdec"),
        "preroll/vorbis.ogg" => ("oggdemux", "vorbisdec"),
        "preroll/vorbis.mov" => ("qtdemux stream=vorbis", "vorbisdec"),
        name if name.starts_with("preroll/opus") => ("matroskademux stream=opus", "opusdec"),
        _ => ("matroskademux stream=vorbis", "vorbisdec"),
    };
    format!(
        "filesrc location={} blocksize=2048 ! {demux} ! {decoder} ! {{sink}}",
        fixture(name)
    )
}

fn sample_at(time_ns: u64) -> usize {
    ns_to_ticks(time_ns, SAMPLE_RATE) as usize
}

fn samples(pass: &Pass) -> Vec<i16> {
    let bytes = pass.bytes();
    let samples = bytes.as_chunks::<BYTES_PER_SAMPLE>().0.iter();
    samples.map(|&sample| i16::from_le_bytes(sample)).collect()
}

fn same_samples(whole: &[i16], pcm: &[i16]) -> bool {
    // libopus rounds the last bits apart, vorbis has none apart
    const ROUNDING: u16 = 2;
    let pairs = whole.iter().zip(pcm);
    whole.len() >= pcm.len() && pairs.into_iter().all(|(a, b)| a.abs_diff(*b) <= ROUNDING)
}

// a pass starts at its segment start and goes on without a hole, with the samples of the whole decode
fn assert_matches(name: &str, whole: &Pass, pass: &Pass) {
    // Matroska counts in milliseconds
    const TIMESTAMP_ROUNDING_NS: u64 = MS;
    let first_pts_ns = pass.frames[0].0;
    assert!(
        first_pts_ns.abs_diff(pass.segment.start) <= TIMESTAMP_ROUNDING_NS,
        "{name}: starts at {first_pts_ns}, {:?}",
        pass.segment
    );
    let place = sample_at(first_pts_ns - whole.frames[0].0);
    let pcm = samples(pass);
    let whole = samples(whole);
    let slack = sample_at(TIMESTAMP_ROUNDING_NS);
    let mut places = place.saturating_sub(slack)..=place + slack;
    let matched = places.any(|at| whole.get(at..).is_some_and(|rest| same_samples(rest, &pcm)));
    assert!(matched, "{name}: the samples differ from the whole decode");
}

#[tokio::test]
async fn a_seek_decodes_the_same_samples_as_the_whole_file() {
    for name in OPUS.into_iter().chain(VORBIS) {
        let line = line(name);
        let whole = passes_of(&line, &[]).await.unwrap().remove(0);
        for target_ns in [200 * MS, 1_310 * MS, 2_005 * MS] {
            let seek = Seek::flush_to(target_ns);
            // the second one lands with the anchors and the index the first pass read
            for seeks in [&[seek][..], &[Seek::flush_to(0), seek]] {
                let passes = passes_of(&line, seeks).await.unwrap();
                let name = format!("{name} {target_ns} {}", seeks.len());
                assert_matches(&name, &whole, passes.last().unwrap());
            }
        }
    }
}

#[tokio::test]
async fn each_turn_of_a_loop_has_every_sample() {
    const LOOPS: usize = 3;
    let turn = |flags| Seek {
        flags,
        stop_type: SeekType::Set,
        stop: 1_500 * MS,
        ..Seek::flush_to(1_200 * MS)
    };
    let mut seeks = vec![turn(SeekFlags::SEGMENT); LOOPS];
    seeks[0] = turn(SeekFlags::FLUSH | SeekFlags::SEGMENT);
    for name in OPUS.into_iter().chain(VORBIS) {
        let line = line(name);
        let whole = passes_of(&line, &[]).await.unwrap().remove(0);
        let passes = passes_of(&line, &seeks).await.unwrap();
        assert_eq!(passes.len(), LOOPS, "{name}");
        for (index, pass) in passes.iter().enumerate() {
            assert_matches(&format!("{name} turn {index}"), &whole, pass);
        }
    }
}
