// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(unix, feature = "ipcpipeline"))]

use std::io::{Read, Write};
use std::os::fd::{IntoRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::time::Duration;

use g2g_core::runtime::{
    attach_seek, attach_seek_controller, parse_launch, GraphNode, RunBuilder, RunStats,
    SeekOutcome, SeekRefusal, SourceLoop, StateController,
};
use g2g_core::{
    Bus, BusMessage, Caps, Colorimetry, Dim, G2gError, Graph, Interlace, NetworkFailure,
    PipelinePacket, PipelineState, PixelAspect, PropValue, Rate, RawVideoFormat, Seek, SeekType,
};
use g2g_plugins::clock::WallClock;
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::ipcpipelinesink::IpcPipelineSink;
use g2g_plugins::registry::default_registry;
use g2g_plugins::videotestsrc::VideoTestSrc;

// ffmpeg -f lavfi -i testsrc=size=64x48:rate=25:duration=3 -c:v libx264 -g 10 -keyint_min 10 -sc_threshold 0 -bf 0
const MP4_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h264_64x48_25fps_gop10.mp4"
);
const FRAME_COUNT: usize = 75;
const SEEK_NS: u64 = 1_000_000_000;
const STOP_NS: u64 = 1_500_000_000;
// -g 10 at 25 fps puts a keyframe every 400 ms, the one at or before the target is at 800 ms
const KEYFRAME_BEFORE_SEEK_NS: u64 = 800_000_000;
const FRAME_PERIOD_NS: u64 = 40_000_000;

const LINK_CAPACITY: usize = 4;
const BUS_CAPACITY: usize = 4 * FRAME_COUNT;
const RUN_TIMEOUT: Duration = Duration::from_secs(10);

// the ipcpipeline message tags, written by hand to play a peer that breaks the protocol
const DATA_TAG: u8 = 0;
const SEEK_TAG: u8 = 4;
const SEEK_ANSWER_TAG: u8 = 5;
const SERVED: u8 = 0;

fn socket_pair() -> (RawFd, RawFd) {
    let (ours, theirs) = UnixStream::pair().expect("socketpair");
    (ours.into_raw_fd(), theirs.into_raw_fd())
}

fn graph(line: &str) -> Graph<GraphNode> {
    parse_launch(&default_registry(), line).expect("the line negotiates")
}

fn seek_with_stop() -> Seek {
    Seek {
        stop_type: SeekType::Set,
        stop: STOP_NS,
        ..Seek::flush_to(SEEK_NS)
    }
}

fn frames_after_the_seek() -> Vec<u64> {
    (KEYFRAME_BEFORE_SEEK_NS..=STOP_NS)
        .step_by(FRAME_PERIOD_NS as usize)
        .collect()
}

fn checksum_pts(bus: &Bus) -> Vec<u64> {
    let mut pts_ns = Vec::new();
    while let Some(message) = bus.try_recv() {
        if let BusMessage::Checksum { pts_ns: pts, .. } = message {
            pts_ns.push(pts);
        }
    }
    pts_ns
}

fn assert_played_from_the_seek(pts_ns: &[u64]) {
    let expected = frames_after_the_seek();
    assert!(pts_ns.len() < FRAME_COUNT, "{pts_ns:?}");
    assert!(pts_ns.ends_with(&expected), "{pts_ns:?}");
}

async fn run_pair(
    parent: RunBuilder<'_, '_, WallClock>,
    child: RunBuilder<'_, '_, WallClock>,
) -> (Result<RunStats, G2gError>, Result<RunStats, G2gError>) {
    tokio::time::timeout(RUN_TIMEOUT, async {
        tokio::join!(parent.run(), child.run())
    })
    .await
    .expect("both runs finish")
}

#[tokio::test]
async fn a_seek_in_the_parent_repositions_an_upstream_child() {
    let (parent_fd, child_fd) = socket_pair();
    let mut child = graph(&format!(
        "filesrc location={MP4_FIXTURE} ! qtdemux ! ipcpipelinesink fdin={child_fd} fdout={child_fd}"
    ));
    let child_seeks = attach_seek_controller(&mut child).expect("qtdemux takes seeks");
    let mut parent = graph(&format!(
        "ipcpipelinesrc fdin={parent_fd} fdout={parent_fd} ! checksumsink"
    ));
    let (_, ticket) = attach_seek(&mut parent, seek_with_stop()).expect("ipcpipelinesrc seeks");
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    let clock = WallClock::new();
    let child_state = StateController::externally_driven(PipelineState::Ready);

    let (parent_run, child_run) = run_pair(
        RunBuilder::new(parent, &clock, LINK_CAPACITY).with_bus(&handle),
        RunBuilder::new(child, &clock, LINK_CAPACITY)
            .with_state(&child_state)
            .with_seek_controller(&child_seeks),
    )
    .await;

    child_run.expect("child run");
    parent_run.expect("parent run");
    assert_eq!(ticket.outcome(), Some(SeekOutcome::Served));
    assert_played_from_the_seek(&checksum_pts(&bus));
}

#[tokio::test]
async fn a_child_with_nothing_seekable_refuses_the_parent_seek() {
    let (parent_fd, child_fd) = socket_pair();
    let child = graph(&format!(
        "videotestsrc num-buffers=8 ! ipcpipelinesink fdin={child_fd} fdout={child_fd}"
    ));
    let mut parent = graph(&format!(
        "ipcpipelinesrc fdin={parent_fd} fdout={parent_fd} ! fakesink"
    ));
    let (_, ticket) = attach_seek(&mut parent, seek_with_stop()).expect("ipcpipelinesrc seeks");
    let clock = WallClock::new();
    let child_state = StateController::externally_driven(PipelineState::Ready);

    let (parent_run, child_run) = run_pair(
        RunBuilder::new(parent, &clock, LINK_CAPACITY),
        RunBuilder::new(child, &clock, LINK_CAPACITY).with_state(&child_state),
    )
    .await;

    child_run.expect("child run");
    parent_run.expect("parent run");
    assert_eq!(
        ticket.outcome(),
        Some(SeekOutcome::Refused(SeekRefusal::NothingSeekable))
    );
}

#[tokio::test]
async fn a_seek_in_the_parent_reaches_a_downstream_child() {
    let (parent_fd, child_fd) = socket_pair();
    let mut parent = graph(&format!(
        "filesrc location={MP4_FIXTURE} ! qtdemux ! ipcpipelinesink fdin={parent_fd} fdout={parent_fd}"
    ));
    let (_, ticket) = attach_seek(&mut parent, seek_with_stop()).expect("qtdemux takes seeks");
    let child = graph(&format!(
        "ipcpipelinesrc fdin={child_fd} fdout={child_fd} ! checksumsink"
    ));
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    let clock = WallClock::new();
    let child_state = StateController::externally_driven(PipelineState::Ready);

    let (parent_run, child_run) = run_pair(
        RunBuilder::new(parent, &clock, LINK_CAPACITY),
        RunBuilder::new(child, &clock, LINK_CAPACITY)
            .with_state(&child_state)
            .with_bus(&handle),
    )
    .await;

    child_run.expect("child run");
    parent_run.expect("parent run");
    assert_eq!(ticket.outcome(), Some(SeekOutcome::Served));
    assert_played_from_the_seek(&checksum_pts(&bus));
}

fn live_test_source() -> VideoTestSrc {
    let mut source = VideoTestSrc::new(16, 16, 30, 4);
    source
        .set_property("is-live", PropValue::Bool(true))
        .expect("is-live");
    source
}

#[tokio::test]
async fn a_live_child_makes_the_parent_path_live() {
    let (parent_fd, child_fd) = socket_pair();
    let mut child = Graph::new();
    let source = child.add_source(GraphNode::source(live_test_source()));
    let sink = child.add_sink(GraphNode::element(IpcPipelineSink::new(child_fd, child_fd)));
    child.link(source, sink).unwrap();
    let mut parent = Graph::new();
    let source = parent.add_source(GraphNode::source(
        g2g_plugins::ipcpipelinesrc::IpcPipelineSrc::new(parent_fd, parent_fd),
    ));
    let sink = parent.add_sink(GraphNode::element(FakeSink::new()));
    parent.link(source, sink).unwrap();
    let clock = WallClock::new();
    let child_state = StateController::externally_driven(PipelineState::Ready);

    let (parent_run, child_run) = run_pair(
        RunBuilder::new(parent, &clock, LINK_CAPACITY),
        RunBuilder::new(child, &clock, LINK_CAPACITY).with_state(&child_state),
    )
    .await;

    child_run.expect("child run");
    let parent_latency = parent_run.expect("parent run").latency;
    assert!(parent_latency.live);
    assert_eq!(parent_latency, SourceLoop::latency(&live_test_source()));
}

fn framed(tag: u8, payload: &[u8]) -> Vec<u8> {
    let length = u32::try_from(payload.len() + 1).unwrap();
    let mut message = length.to_le_bytes().to_vec();
    message.push(tag);
    message.extend_from_slice(payload);
    message
}

fn is_protocol_failure(error: &G2gError) -> bool {
    matches!(
        error,
        G2gError::Network(NetworkFailure::Stream) | G2gError::Network(NetworkFailure::Connect)
    )
}

#[tokio::test]
async fn an_answer_to_a_seek_never_sent_fails_the_parent() {
    let (parent_fd, peer_fd) = socket_pair();
    // SAFETY: socket_pair handed this test the descriptor and nothing else uses it
    let mut peer = unsafe { <UnixStream as std::os::fd::FromRawFd>::from_raw_fd(peer_fd) };
    let caps = PipelinePacket::CapsChanged(Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(16),
        height: Dim::Fixed(16),
        framerate: Rate::Fixed(30 << 16),
        interlace: Interlace::Progressive,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::SQUARE,
    });
    peer.write_all(&framed(
        DATA_TAG,
        &g2g_core::wire::encode_packet(&caps).unwrap(),
    ))
    .unwrap();
    let mut answer = 7u32.to_le_bytes().to_vec();
    answer.push(SERVED);
    peer.write_all(&framed(SEEK_ANSWER_TAG, &answer)).unwrap();
    let parent = graph(&format!(
        "ipcpipelinesrc fdin={parent_fd} fdout={parent_fd} ! fakesink"
    ));
    let clock = WallClock::new();

    let result = tokio::time::timeout(
        RUN_TIMEOUT,
        RunBuilder::new(parent, &clock, LINK_CAPACITY).run(),
    )
    .await
    .expect("the run ends");
    drop(peer);

    let error = result.expect_err("the parent refuses the answer");
    assert!(is_protocol_failure(&error), "{error:?}");
}

#[tokio::test]
async fn a_child_may_not_seek_the_parent() {
    let (parent_fd, peer_fd) = socket_pair();
    // SAFETY: socket_pair handed this test the descriptor and nothing else uses it
    let mut peer = unsafe { <UnixStream as std::os::fd::FromRawFd>::from_raw_fd(peer_fd) };
    let mut seek = 1u32.to_le_bytes().to_vec();
    seek.extend_from_slice(&g2g_core::wire::encode_seek(&Seek::flush_to(SEEK_NS)));
    peer.write_all(&framed(SEEK_TAG, &seek)).unwrap();
    // keeps the parent's writes flowing until it notices the seek
    let drain = std::thread::spawn(move || {
        let mut sink = Vec::new();
        peer.read_to_end(&mut sink).ok();
    });
    let parent = graph(&format!(
        "videotestsrc ! ipcpipelinesink fdin={parent_fd} fdout={parent_fd}"
    ));
    let clock = WallClock::new();

    let result = tokio::time::timeout(
        RUN_TIMEOUT,
        RunBuilder::new(parent, &clock, LINK_CAPACITY).run(),
    )
    .await
    .expect("the run ends");
    drain.join().unwrap();

    let error = result.expect_err("the parent refuses the seek");
    assert!(is_protocol_failure(&error), "{error:?}");
}
