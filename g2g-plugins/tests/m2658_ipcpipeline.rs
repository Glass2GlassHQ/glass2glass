// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(unix, feature = "ipcpipeline"))]

use std::io::Write;
use std::os::fd::{AsRawFd, IntoRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::time::Duration;

use g2g_core::graph::Graph;
use g2g_core::runtime::{run_graph, run_graph_stateful, GraphNode, StateController};
use g2g_core::wire::encode_packet;
use g2g_core::{
    Caps, Colorimetry, Dim, Frame, FrameTiming, G2gError, Interlace, NetworkFailure, PipelineClock,
    PipelinePacket, PipelineState, PixelAspect, Rate, RawVideoFormat,
};
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::ipcpipelinesink::IpcPipelineSink;
use g2g_plugins::ipcpipelinesrc::IpcPipelineSrc;
use g2g_plugins::videotestsrc::VideoTestSrc;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

const FRAMES: u64 = 8;
const LINK_CAPACITY: usize = 4;

// the ipcpipeline message tags, written by hand to play a peer that breaks the protocol
const DATA_TAG: u8 = 0;
const STATE_TAG: u8 = 1;
const ERROR_TAG: u8 = 2;

fn socket_pair() -> (RawFd, UnixStream) {
    let (ours, theirs) = UnixStream::pair().expect("socketpair");
    (ours.into_raw_fd(), theirs)
}

fn sending_graph(fd: RawFd) -> Graph<GraphNode> {
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(VideoTestSrc::new(16, 16, 30, FRAMES)));
    let sink = graph.add_sink(GraphNode::element(IpcPipelineSink::new(fd, fd)));
    graph.link(source, sink).unwrap();
    graph
}

fn receiving_graph(fd: RawFd) -> Graph<GraphNode> {
    let mut graph = Graph::new();
    let source = graph.add_source(GraphNode::source(IpcPipelineSrc::new(fd, fd)));
    let sink = graph.add_sink(GraphNode::element(FakeSink::new()));
    graph.link(source, sink).unwrap();
    graph
}

fn rgba(width: u32, height: u32) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Fixed(30 << 16),
        interlace: Interlace::Progressive,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::SQUARE,
    }
}

fn framed(tag: u8, payload: &[u8]) -> Vec<u8> {
    let length = u32::try_from(payload.len() + 1).unwrap();
    let mut message = length.to_le_bytes().to_vec();
    message.push(tag);
    message.extend_from_slice(payload);
    message
}

fn data(packet: &PipelinePacket) -> Vec<u8> {
    framed(DATA_TAG, &encode_packet(packet).unwrap())
}

fn frame_of(bytes: usize) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        vec![0; bytes],
        FrameTiming::default(),
        0,
    ))
}

#[tokio::test]
async fn a_downstream_follower_waits_for_the_controller_then_receives_every_frame() {
    let (parent_fd, child_end) = socket_pair();
    let child_fd = child_end.into_raw_fd();
    let parent_state = StateController::new(PipelineState::Ready);
    let child_state = StateController::externally_driven(PipelineState::Ready);
    let parent = run_graph_stateful(
        sending_graph(parent_fd),
        &ZeroClock,
        LINK_CAPACITY,
        &parent_state,
    );
    let child = run_graph_stateful(
        receiving_graph(child_fd),
        &ZeroClock,
        LINK_CAPACITY,
        &child_state,
    );
    let control = async {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let held = child_state.state();
        parent_state.set_state(PipelineState::Playing);
        held
    };
    let (parent, child, held) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(parent, child, control)
    })
    .await
    .expect("both runs finish");

    assert_eq!(held, PipelineState::Ready);
    parent.expect("parent run");
    assert_eq!(child.expect("child run").frames_consumed, FRAMES);
    assert_eq!(child_state.state(), PipelineState::Playing);
}

#[tokio::test]
async fn an_upstream_follower_sends_every_frame_to_the_controller() {
    let (parent_fd, child_end) = socket_pair();
    let child_fd = child_end.into_raw_fd();
    let child_state = StateController::externally_driven(PipelineState::Ready);
    let parent = run_graph(receiving_graph(parent_fd), &ZeroClock, LINK_CAPACITY);
    let child = run_graph_stateful(
        sending_graph(child_fd),
        &ZeroClock,
        LINK_CAPACITY,
        &child_state,
    );
    let (parent, child) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(parent, child)
    })
    .await
    .expect("both runs finish");

    assert_eq!(parent.expect("parent run").frames_consumed, FRAMES);
    child.expect("child run");
}

async fn controller_run_against(messages: &[Vec<u8>], keep_peer_open: bool) -> G2gError {
    let (parent_fd, mut peer) = socket_pair();
    for message in messages {
        peer.write_all(message).expect("write to the parent");
    }
    let kept = keep_peer_open.then_some(peer);
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        run_graph(receiving_graph(parent_fd), &ZeroClock, LINK_CAPACITY),
    )
    .await
    .expect("the run ends");
    drop(kept);
    result.expect_err("the parent refuses the peer")
}

fn is_protocol_failure(error: &G2gError) -> bool {
    matches!(
        error,
        G2gError::Network(NetworkFailure::Stream) | G2gError::Network(NetworkFailure::Connect)
    )
}

#[tokio::test]
async fn caps_beyond_the_size_limit_fail_the_parent() {
    let messages = [data(&PipelinePacket::CapsChanged(rgba(20_000, 16)))];
    let error = controller_run_against(&messages, true).await;
    assert!(is_protocol_failure(&error), "{error:?}");
}

#[tokio::test]
async fn a_frame_smaller_than_its_caps_fails_the_parent() {
    let messages = [
        data(&PipelinePacket::CapsChanged(rgba(64, 64))),
        data(&frame_of(10)),
    ];
    let error = controller_run_against(&messages, true).await;
    assert!(is_protocol_failure(&error), "{error:?}");
}

#[tokio::test]
async fn a_child_may_not_change_the_parent_state() {
    let messages = [
        data(&PipelinePacket::CapsChanged(rgba(16, 16))),
        framed(STATE_TAG, &[PipelineState::Null.as_u8()]),
    ];
    let error = controller_run_against(&messages, true).await;
    assert!(is_protocol_failure(&error), "{error:?}");
}

#[tokio::test]
async fn error_text_beyond_the_size_limit_fails_the_parent() {
    let messages = [
        data(&PipelinePacket::CapsChanged(rgba(16, 16))),
        framed(ERROR_TAG, &vec![b'x'; 5000]),
    ];
    let error = controller_run_against(&messages, true).await;
    assert!(is_protocol_failure(&error), "{error:?}");
}

#[tokio::test]
async fn an_unknown_message_tag_fails_the_parent() {
    let error = controller_run_against(&[framed(9, &[])], true).await;
    assert!(is_protocol_failure(&error), "{error:?}");
}

#[tokio::test]
async fn a_child_that_closes_without_an_end_of_stream_fails_the_parent() {
    let messages = [
        data(&PipelinePacket::CapsChanged(rgba(16, 16))),
        data(&frame_of(16 * 16 * 4)),
    ];
    let error = controller_run_against(&messages, false).await;
    assert!(is_protocol_failure(&error), "{error:?}");
}

#[tokio::test]
async fn a_child_error_fails_the_parent() {
    let messages = [
        data(&PipelinePacket::CapsChanged(rgba(16, 16))),
        framed(ERROR_TAG, b"decoder crashed"),
    ];
    let error = controller_run_against(&messages, true).await;
    assert!(is_protocol_failure(&error), "{error:?}");
}

#[tokio::test]
async fn a_flood_of_control_messages_fails_the_follower() {
    let (child_fd, mut controller) = socket_pair();
    // linux charges each unix socket write about a kilobyte of send buffer, so 300 small writes block
    let flood = framed(STATE_TAG, &[PipelineState::Ready.as_u8()]).repeat(300);
    controller.write_all(&flood).expect("write to the follower");
    let child_state = StateController::externally_driven(PipelineState::Ready);
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        run_graph_stateful(
            receiving_graph(child_fd),
            &ZeroClock,
            LINK_CAPACITY,
            &child_state,
        ),
    )
    .await
    .expect("the run ends");
    drop(controller);
    let error = result.expect_err("the follower refuses the flood");
    assert!(is_protocol_failure(&error), "{error:?}");
}

#[tokio::test]
async fn a_follower_in_another_process_receives_the_stream() {
    let (parent_end, child_end) = UnixStream::pair().expect("socketpair");
    let child_fd = child_end.as_raw_fd();
    // SAFETY: fcntl clears close-on-exec on a descriptor this test owns, so the child inherits it
    let cleared = unsafe { libc::fcntl(child_fd, libc::F_SETFD, 0) };
    assert_eq!(cleared, 0);
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_g2g-launch"))
        .arg("-q")
        .arg("--ipc-follower")
        .arg(format!(
            "ipcpipelinesrc fdin={child_fd} fdout={child_fd} ! fakesink"
        ))
        .spawn()
        .expect("spawn g2g-launch");
    drop(child_end);

    let parent = tokio::time::timeout(
        Duration::from_secs(20),
        run_graph(
            sending_graph(parent_end.into_raw_fd()),
            &ZeroClock,
            LINK_CAPACITY,
        ),
    )
    .await
    .expect("the parent run ends");
    parent.expect("parent run");
    let status = tokio::task::spawn_blocking(move || child.wait())
        .await
        .unwrap()
        .expect("child exit status");
    assert!(status.success(), "{status:?}");
}
