// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::ops::RangeInclusive;

use g2g_core::frame::{Frame, PipelinePacket};
use g2g_core::runtime::{
    attach_seek, block_on, parse_launch, run_graph_with_bus, GraphNode, SeekController,
    SeekOutcome, SourceLoop,
};
use g2g_core::{Bus, BusMessage, G2gError, Graph, OutputSink, PushOutcome, Seek, SeekType};
use g2g_plugins::clock::WallClock;
use g2g_plugins::mp4src::Mp4Src;
use g2g_plugins::registry::default_registry;

// ffmpeg -f lavfi -i testsrc=size=64x48:rate=25:duration=2.5 -f lavfi -i sine=frequency=440:sample_rate=48000:duration=2.5
//   -ac 1 -c:v libx264 -bf 8 -x264-params b-adapt=0:b-pyramid=normal:bframes=8 -g 50 -c:a aac, the others with -c copy
const FIXTURES: [(&str, &str); 4] = [
    ("h264_8_bframes_aac.mp4", "qtdemux"),
    ("h264_8_bframes_aac.mkv", "matroskademux"),
    ("h264_8_bframes_aac.flv", "flvdemux"),
    ("h264_8_bframes_aac.ts", "tsdemux"),
];
// the picture shown at 1.48 s decodes after the ones shown at 1.6 s and 1.8 s
const STOP_NS: u64 = 1_500_000_000;
// gst's qtdemux gives this many pictures up to the stop
const PICTURES_BEFORE_STOP: usize = 38;
// eight B frames between two others
const MOST_REORDERED: usize = 8;
const LINK_CAPACITY: usize = 4;
const BUS_CAPACITY: usize = 512;

#[derive(Debug, Default)]
struct PortPts {
    video: Vec<u64>,
    audio: Vec<u64>,
}

fn fixture_path(fixture: &str) -> String {
    format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"))
}

fn fixture_graph(fixture: &str, demux: &str) -> Graph<GraphNode> {
    let line = format!(
        "filesrc location={} ! {demux} name=d \
         d.video_0 ! checksumsink name=video  d.audio_0 ! checksumsink name=audio",
        fixture_path(fixture)
    );
    parse_launch(&default_registry(), &line)
        .unwrap_or_else(|error| panic!("{fixture}: the line does not build: {error}"))
}

async fn run_to_end(graph: Graph<GraphNode>) -> PortPts {
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    let clock = WallClock::new();
    run_graph_with_bus(graph, &clock, LINK_CAPACITY, &handle)
        .await
        .expect("the graph runs");
    let mut ports = PortPts::default();
    while let Some(message) = bus.try_recv() {
        let BusMessage::Checksum {
            element, pts_ns, ..
        } = message
        else {
            continue;
        };
        match element.as_str() {
            "video" => ports.video.push(pts_ns),
            _ => ports.audio.push(pts_ns),
        }
    }
    ports
}

fn seek_to_stop() -> Seek {
    Seek {
        stop_type: SeekType::Set,
        stop: STOP_NS,
        ..Seek::flush_to(0)
    }
}

fn shown_in(pts: &[u64], range: RangeInclusive<u64>) -> Vec<u64> {
    let mut pts: Vec<u64> = pts
        .iter()
        .copied()
        .filter(|pts_ns| range.contains(pts_ns))
        .collect();
    pts.sort_unstable();
    pts.dedup();
    pts
}

#[tokio::test]
async fn every_port_goes_on_to_the_stop() {
    for (fixture, demux) in FIXTURES {
        let whole = run_to_end(fixture_graph(fixture, demux)).await;
        let first = |pts: &[u64]| *pts.iter().min().unwrap();
        let stop_pts_ns = STOP_NS + first(&whole.video).min(first(&whole.audio));

        let mut graph = fixture_graph(fixture, demux);
        let (_app, ticket) = attach_seek(&mut graph, seek_to_stop())
            .unwrap_or_else(|error| panic!("{fixture}: {error}"));
        let played = run_to_end(graph).await;
        assert_eq!(ticket.outcome(), Some(SeekOutcome::Served), "{fixture}");

        for (port, played, whole) in [
            ("video", &played.video, &whole.video),
            ("audio", &played.audio, &whole.audio),
        ] {
            // flvdemux counts the seek from its first tag, and this file's sound starts a frame ahead of it
            let shown = first(played)..=stop_pts_ns;
            assert_eq!(
                shown_in(played, shown.clone()),
                shown_in(whole, shown),
                "{fixture}: {port}"
            );
        }
        let past_stop = |pts: &[u64]| pts.iter().filter(|&&pts_ns| pts_ns > stop_pts_ns).count();
        assert!(
            past_stop(&played.video) <= MOST_REORDERED && past_stop(&played.audio) <= 1,
            "{fixture}: the stream ends at the stop"
        );
    }
}

#[derive(Default)]
struct Frames(Vec<Frame>);

impl OutputSink for Frames {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            self.0.push(frame);
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

#[test]
fn mp4src_goes_on_to_the_stop() {
    let seek = SeekController::new();
    seek.seek(seek_to_stop());
    let mut source = Mp4Src::new(fixture_path("h264_8_bframes_aac.mp4")).with_seek(seek);
    let mut frames = Frames::default();
    block_on(async {
        let caps = source.intercept_caps().await.unwrap();
        source.configure_pipeline(&caps).unwrap();
        source.run(&mut frames).await.unwrap();
    });
    let pts: Vec<u64> = frames.0.iter().map(|frame| frame.timing.pts_ns).collect();
    let stop_pts_ns = STOP_NS + pts.iter().min().unwrap();
    assert_eq!(shown_in(&pts, 0..=stop_pts_ns).len(), PICTURES_BEFORE_STOP);
    assert!(pts.len() <= PICTURES_BEFORE_STOP + MOST_REORDERED);
}
