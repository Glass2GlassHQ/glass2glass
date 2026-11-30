// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(unix, feature = "ipcpipeline"))]

use std::io::Write;
use std::os::fd::{FromRawFd, IntoRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::time::Duration;

use g2g_core::runtime::{
    parse_launch, GraphNode, PipelineProgress, RunBuilder, RunStats, StateController,
};
use g2g_core::{
    Bus, BusMessage, Caps, Colorimetry, Dim, G2gError, Graph, Interlace, NetworkFailure,
    PipelinePacket, PipelineState, PixelAspect, Rate, RawVideoFormat,
};
use g2g_plugins::clock::WallClock;
use g2g_plugins::ipcpipelinesink::IpcPipelineSink;
use g2g_plugins::mp4src::Mp4Src;
use g2g_plugins::registry::default_registry;

// ffmpeg -f lavfi -i testsrc=size=64x48:rate=25:duration=3 -c:v libx264 -g 10 -keyint_min 10 -sc_threshold 0 -bf 0
const MP4_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h264_64x48_25fps_gop10.mp4"
);
const FRAMES: usize = 8;
// audiotestsrc sends 10 ms buffers and level posts every 100 ms, so five posts
const AUDIO_BUFFERS: usize = 50;

const LINK_CAPACITY: usize = 4;
const BUS_CAPACITY: usize = 256;
const RUN_TIMEOUT: Duration = Duration::from_secs(10);

// the ipcpipeline message tags, written by hand to play a peer that breaks the protocol
const DATA_TAG: u8 = 0;
const BUS_TAG: u8 = 6;
const POSITION_TAG: u8 = 7;
// a buffering message, which g2g_core::wire tags 5, claiming 101 percent
const BUFFERING_OVER_FULL: [u8; 7] = [5, 101, 0, 0, 0, 0, 0];

fn socket_pair() -> (RawFd, RawFd) {
    let (ours, theirs) = UnixStream::pair().expect("socketpair");
    (ours.into_raw_fd(), theirs.into_raw_fd())
}

fn graph(line: &str) -> Graph<GraphNode> {
    parse_launch(&default_registry(), line).expect("the line negotiates")
}

fn drain(bus: &Bus) -> Vec<BusMessage> {
    std::iter::from_fn(|| bus.try_recv()).collect()
}

fn follower() -> StateController {
    StateController::externally_driven(PipelineState::Ready)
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
async fn a_downstream_follower_sends_its_bus_messages_and_position() {
    let (parent_fd, child_fd) = socket_pair();
    let parent = graph(&format!(
        "videotestsrc num-buffers={FRAMES} ! ipcpipelinesink fdin={parent_fd} fdout={parent_fd}"
    ));
    let child = graph(&format!(
        "ipcpipelinesrc fdin={child_fd} fdout={child_fd} ! checksumsink"
    ));
    let (parent_bus, parent_handle) = Bus::new(BUS_CAPACITY);
    let (child_bus, child_handle) = Bus::new(BUS_CAPACITY);
    let parent_progress = PipelineProgress::new();
    let child_progress = PipelineProgress::new();
    let child_state = follower();

    let (parent_run, child_run) = run_pair(
        RunBuilder::new(parent, &WallClock::new(), LINK_CAPACITY)
            .with_bus(&parent_handle)
            .with_progress(&parent_progress),
        RunBuilder::new(child, &WallClock::new(), LINK_CAPACITY)
            .with_bus(&child_handle)
            .with_progress(&child_progress)
            .with_state(&child_state),
    )
    .await;

    child_run.expect("child run");
    parent_run.expect("parent run");
    let checksums = |messages: Vec<BusMessage>| -> Vec<BusMessage> {
        messages
            .into_iter()
            .filter(|message| matches!(message, BusMessage::Checksum { .. }))
            .collect()
    };
    let parent_messages = drain(&parent_bus);
    assert!(
        !parent_messages
            .iter()
            .any(|message| matches!(message, BusMessage::StateChanged { .. })),
        "{parent_messages:?}"
    );
    let forwarded = checksums(parent_messages);
    assert_eq!(forwarded.len(), FRAMES);
    assert_eq!(forwarded, checksums(drain(&child_bus)));
    assert!(child_progress.position().is_some());
    assert_eq!(parent_progress.position(), child_progress.position());
}

#[tokio::test]
async fn an_upstream_follower_sends_its_bus_messages_before_the_end_of_stream() {
    let (parent_fd, child_fd) = socket_pair();
    let parent = graph(&format!(
        "ipcpipelinesrc fdin={parent_fd} fdout={parent_fd} ! fakesink"
    ));
    let child = graph(&format!(
        "audiotestsrc num-buffers={AUDIO_BUFFERS} ! level ! ipcpipelinesink fdin={child_fd} fdout={child_fd}"
    ));
    let (parent_bus, parent_handle) = Bus::new(BUS_CAPACITY);
    let (child_bus, child_handle) = Bus::new(BUS_CAPACITY);
    let child_state = follower();

    let (parent_run, child_run) = run_pair(
        RunBuilder::new(parent, &WallClock::new(), LINK_CAPACITY).with_bus(&parent_handle),
        RunBuilder::new(child, &WallClock::new(), LINK_CAPACITY)
            .with_bus(&child_handle)
            .with_state(&child_state),
    )
    .await;

    child_run.expect("child run");
    parent_run.expect("parent run");
    let levels = |messages: Vec<BusMessage>| -> Vec<BusMessage> {
        messages
            .into_iter()
            .filter(|message| matches!(message, BusMessage::Level { .. }))
            .collect()
    };
    let posted = levels(drain(&child_bus));
    assert!(!posted.is_empty());
    assert_eq!(levels(drain(&parent_bus)), posted);
}

#[tokio::test]
async fn an_upstream_follower_reports_the_duration_of_its_stream() {
    let (parent_fd, child_fd) = socket_pair();
    let parent = graph(&format!(
        "ipcpipelinesrc fdin={parent_fd} fdout={parent_fd} ! fakesink"
    ));
    let mut child = Graph::new();
    let source = child.add_source(GraphNode::source(Mp4Src::new(MP4_FIXTURE)));
    let sink = child.add_sink(GraphNode::element(IpcPipelineSink::new(child_fd, child_fd)));
    child.link(source, sink).unwrap();
    let (parent_bus, parent_handle) = Bus::new(BUS_CAPACITY);
    let parent_progress = PipelineProgress::new();
    let child_progress = PipelineProgress::new();
    let child_state = follower();

    let (parent_run, child_run) = run_pair(
        RunBuilder::new(parent, &WallClock::new(), LINK_CAPACITY)
            .with_bus(&parent_handle)
            .with_progress(&parent_progress),
        RunBuilder::new(child, &WallClock::new(), LINK_CAPACITY)
            .with_progress(&child_progress)
            .with_state(&child_state),
    )
    .await;

    child_run.expect("child run");
    parent_run.expect("parent run");
    let duration_ns = child_progress.duration().expect("mp4src knows the length");
    assert_eq!(parent_progress.duration(), Some(duration_ns));
    assert!(drain(&parent_bus).contains(&BusMessage::DurationChanged { duration_ns }));
}

fn framed(tag: u8, payload: &[u8]) -> Vec<u8> {
    let length = u32::try_from(payload.len() + 1).unwrap();
    let mut message = length.to_le_bytes().to_vec();
    message.push(tag);
    message.extend_from_slice(payload);
    message
}

async fn parent_source_run_against(tag: u8, payload: &[u8]) -> G2gError {
    let (parent_fd, peer_fd) = socket_pair();
    // SAFETY: socket_pair handed this test the descriptor and nothing else uses it
    let mut peer = unsafe { UnixStream::from_raw_fd(peer_fd) };
    let caps = PipelinePacket::CapsChanged(Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(16),
        height: Dim::Fixed(16),
        framerate: Rate::Fixed(30 << 16),
        interlace: Interlace::Progressive,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::SQUARE,
    });
    let mut messages = framed(DATA_TAG, &g2g_core::wire::encode_packet(&caps).unwrap());
    messages.extend_from_slice(&framed(tag, payload));
    peer.write_all(&messages).unwrap();
    let parent = graph(&format!(
        "ipcpipelinesrc fdin={parent_fd} fdout={parent_fd} ! fakesink"
    ));

    let result = tokio::time::timeout(
        RUN_TIMEOUT,
        RunBuilder::new(parent, &WallClock::new(), LINK_CAPACITY).run(),
    )
    .await
    .expect("the run ends");
    drop(peer);
    result.expect_err("the parent refuses the message")
}

#[tokio::test]
async fn a_position_sent_to_a_source_fails_the_parent() {
    let error = parent_source_run_against(POSITION_TAG, &0u64.to_le_bytes()).await;
    assert_eq!(error, G2gError::Network(NetworkFailure::Stream));
}

#[tokio::test]
async fn a_malformed_bus_message_fails_the_parent() {
    let error = parent_source_run_against(BUS_TAG, &BUFFERING_OVER_FULL).await;
    assert_eq!(error, G2gError::Network(NetworkFailure::Stream));
}
