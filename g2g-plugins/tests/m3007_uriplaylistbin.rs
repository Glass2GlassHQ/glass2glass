// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::path::{Path, PathBuf};
use std::task::{Context, Poll};

use g2g_core::fanout::DynMultiOutputSource;
use g2g_core::runtime::{parse_launch, run_graph, UriFanoutHead};
use g2g_core::stream::StreamType;
use g2g_core::{G2gError, MultiOutputSink, PipelineClock, PipelinePacket, PushOutcome, Segment};
use g2g_plugins::registry::default_registry;
use g2g_plugins::uriplaylist::uri_playlist_fanout;

// one second of 16-bit mono at 8 kHz
const WAV_SAMPLE_BYTES: usize = 16_000;
const LONGEST_FRAME_NS: i64 = 66_666_667;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn file_uri(path: &Path) -> String {
    let path = path.to_str().unwrap().replace('\\', "/");
    format!("file:///{}", path.trim_start_matches('/'))
}

struct RecordedPort {
    stream_type: StreamType,
    // running time and presentation time of each frame
    frames: Vec<(i64, i64)>,
    segments: Vec<Segment>,
    ends: usize,
}

struct RecordingPorts(Vec<RecordedPort>);

impl MultiOutputSink for RecordingPorts {
    fn poll_push_to(
        &mut self,
        _cx: &mut Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        let port = &mut self.0[port];
        match packet.take().expect("poll_push without a packet") {
            PipelinePacket::DataFrame(frame) => {
                let segment = port.segments.last().copied().unwrap_or_default();
                let pts = frame.timing.pts_ns as i64;
                let running = pts - segment.start as i64 + segment.base as i64;
                port.frames.push((running, pts));
            }
            PipelinePacket::Segment(segment) => port.segments.push(segment),
            PipelinePacket::Eos => port.ends += 1,
            _ => {}
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        self.0.len()
    }
}

async fn play(uris: &[String], iterations: u32) -> (RecordingPorts, Result<u64, G2gError>) {
    let fanout = uri_playlist_fanout(uris, iterations).expect("the first item opens");
    let mut ports = RecordingPorts(
        fanout
            .ports
            .iter()
            .map(|port| RecordedPort {
                stream_type: port.stream_type,
                frames: Vec::new(),
                segments: Vec::new(),
                ends: 0,
            })
            .collect(),
    );
    let UriFanoutHead::FanoutSource { mut source, .. } = fanout.head else {
        panic!("a playlist is a source with a pad per stream");
    };
    let result = DynMultiOutputSource::run(&mut *source, &mut ports).await;
    (ports, result)
}

fn zip_shifts<'a>(
    first_pass: &'a [(i64, i64)],
    second_pass: &'a [(i64, i64)],
    value: impl Fn(&(i64, i64)) -> i64 + 'a,
) -> impl Iterator<Item = i64> + 'a {
    first_pass
        .iter()
        .zip(second_pass)
        .map(move |(first, second)| value(second) - value(first))
}

async fn assert_second_pass_follows_the_first(name: &str) {
    let uris = [file_uri(&fixture(name))];
    let (once, played) = play(&uris, 1).await;
    played.unwrap();
    let (twice, played) = play(&uris, 2).await;
    let frames = played.unwrap() as usize;

    let frames_once: usize = once.0.iter().map(|port| port.frames.len()).sum();
    assert_eq!(frames, 2 * frames_once);
    let mut shifts = Vec::new();
    for (single, double) in once.0.iter().zip(&twice.0) {
        let (first_pass, second_pass) = double.frames.split_at(single.frames.len());
        assert_eq!(first_pass, single.frames, "{name}: the first pass moved");
        shifts.extend(zip_shifts(first_pass, second_pass, |frame| frame.0));
        shifts.extend(zip_shifts(first_pass, second_pass, |frame| frame.1));
        // a decoder with reordered pictures checks the last of one item against the segment of the next
        let first_picture = double.frames[0].1 as u64;
        assert!(
            double.stream_type != StreamType::Video
                || double
                    .segments
                    .iter()
                    .all(|segment| segment.start <= first_picture),
            "{name}: a segment cuts off pictures of the item before it"
        );
        assert_eq!(double.ends, 1, "{name}: one end of stream per pad");
    }
    assert!(
        shifts.iter().all(|shift| *shift == shifts[0]),
        "{name}: audio and video moved apart: {shifts:?}"
    );
    let latest = once
        .0
        .iter()
        .flat_map(|port| port.frames.iter().map(|frame| frame.0))
        .max()
        .unwrap();
    let gap = shifts[0] - latest;
    assert!(
        (1..=LONGEST_FRAME_NS).contains(&gap),
        "{name}: the second pass starts {gap} ns after the last frame"
    );
}

#[tokio::test]
async fn a_repeated_file_carries_on_the_timeline_of_every_stream() {
    assert_second_pass_follows_the_first("av_h264_aac.mp4").await;
    // this file starts at a nonzero timestamp and declares no frame durations
    assert_second_pass_follows_the_first("av_h264_aac44100.ts").await;
}

#[tokio::test]
async fn an_item_that_does_not_open_ends_the_run_after_the_items_before_it() {
    let good = file_uri(&fixture("av_h264_aac.mp4"));
    let missing = file_uri(&fixture("no_such_file.mp4"));
    let (alone, _) = play(std::slice::from_ref(&good), 1).await;
    let (ports, result) = play(&[good, missing.clone()], 1).await;
    assert!(result.is_err());
    for (played, alone) in ports.0.iter().zip(&alone.0) {
        assert_eq!(played.frames, alone.frames);
    }

    let line = format!("uriplaylistbin uris={missing} ! fakesink");
    let Err(error) = parse_launch(&default_registry(), &line) else {
        panic!("a playlist whose first item is missing parsed");
    };
    assert!(error.to_string().contains("no_such_file.mp4"), "{error}");
}

#[tokio::test]
async fn a_launch_line_plays_the_list_the_given_number_of_times() {
    let mono = fixture("sine_8k_mono_s16le.wav");
    let file = std::fs::read(&mono).unwrap();
    let samples = &file[file.len() - WAV_SAMPLE_BYTES..];
    let output = std::env::temp_dir().join(format!("g2g-m3007-{}.pcm", std::process::id()));
    let uri = file_uri(&mono);
    for uris in [format!("\"{uri} {uri}\""), format!("\"<{uri}, {uri}>\"")] {
        let line = format!(
            "uriplaylistbin uris={uris} iterations=2 ! filesink location={}",
            output.to_str().unwrap().replace('\\', "/")
        );
        let graph = parse_launch(&default_registry(), &line).expect("the line parses");
        run_graph(graph, &ZeroClock, 2).await.expect("it plays");
        assert!(
            std::fs::read(&output).unwrap() == samples.repeat(4),
            "{line} wrote other samples"
        );
    }
    std::fs::remove_file(&output).unwrap();
}
