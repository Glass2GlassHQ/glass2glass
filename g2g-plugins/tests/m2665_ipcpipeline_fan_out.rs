// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(unix, feature = "ipcpipeline"))]

use std::os::fd::{IntoRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::time::Duration;

use g2g_core::runtime::{
    attach_seek, attach_seek_controller, parse_launch, GraphNode, PipelineProgress, RunBuilder,
    SeekOutcome, StateController,
};
use g2g_core::{Bus, BusMessage, Graph, PipelineState, Seek};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::default_registry;

// ffmpeg -f lavfi -i testsrc=size=64x48:rate=25:duration=3 -c:v libx264 -g 10 -keyint_min 10 -sc_threshold 0 -bf 0
const MP4_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h264_64x48_25fps_gop10.mp4"
);
const FRAMES: usize = 8;
const LINK_CAPACITY: usize = 4;
const BUS_CAPACITY: usize = 256;
const RUN_TIMEOUT: Duration = Duration::from_secs(10);
const SEEK_NS: u64 = 1_000_000_000;
// -g 10 at 25 fps puts a keyframe every 400 ms, the one at or before the target is at 800 ms
const KEYFRAME_BEFORE_SEEK_NS: u64 = 800_000_000;

fn socket_pair() -> (RawFd, RawFd) {
    let (ours, theirs) = UnixStream::pair().expect("socketpair");
    (ours.into_raw_fd(), theirs.into_raw_fd())
}

fn graph(line: &str) -> Graph<GraphNode> {
    parse_launch(&default_registry(), line).expect("the line negotiates")
}

fn checksums(bus: &Bus) -> usize {
    std::iter::from_fn(|| bus.try_recv())
        .filter(|message| matches!(message, BusMessage::Checksum { .. }))
        .count()
}

fn first_pts_by_sink(bus: &Bus) -> Vec<(String, u64)> {
    let mut first_pts: Vec<(String, u64)> = Vec::new();
    while let Some(message) = bus.try_recv() {
        let BusMessage::Checksum {
            element, pts_ns, ..
        } = message
        else {
            continue;
        };
        if !first_pts.iter().any(|(seen, _)| *seen == element) {
            first_pts.push((element, pts_ns));
        }
    }
    first_pts.sort();
    first_pts
}

fn follower() -> StateController {
    StateController::externally_driven(PipelineState::Ready)
}

async fn run_three(
    parent: RunBuilder<'_, '_, WallClock>,
    first: RunBuilder<'_, '_, WallClock>,
    second: RunBuilder<'_, '_, WallClock>,
) {
    let (parent, first, second) = tokio::time::timeout(RUN_TIMEOUT, async {
        tokio::join!(parent.run(), first.run(), second.run())
    })
    .await
    .expect("every run finishes");
    first.expect("first child run");
    second.expect("second child run");
    parent.expect("parent run");
}

async fn run_pair(parent: RunBuilder<'_, '_, WallClock>, child: RunBuilder<'_, '_, WallClock>) {
    let (parent, child) = tokio::time::timeout(RUN_TIMEOUT, async {
        tokio::join!(parent.run(), child.run())
    })
    .await
    .expect("both runs finish");
    child.expect("child run");
    parent.expect("parent run");
}

#[tokio::test]
async fn one_controller_feeds_two_followers() {
    let (first_parent, first_child) = socket_pair();
    let (second_parent, second_child) = socket_pair();
    let parent = graph(&format!(
        "videotestsrc num-buffers={FRAMES} ! tee name=t \
         t. ! ipcpipelinesink fdin={first_parent} fdout={first_parent} \
         t. ! ipcpipelinesink fdin={second_parent} fdout={second_parent}"
    ));
    let children = [first_child, second_child].map(|fd| {
        graph(&format!(
            "ipcpipelinesrc fdin={fd} fdout={fd} ! checksumsink"
        ))
    });
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    let child_buses = [Bus::new(BUS_CAPACITY), Bus::new(BUS_CAPACITY)];
    let progress = PipelineProgress::new();
    let child_progress = [PipelineProgress::new(), PipelineProgress::new()];
    let states = [follower(), follower()];
    let clock = WallClock::new();

    let [first, second] = children;
    run_three(
        RunBuilder::new(parent, &clock, LINK_CAPACITY)
            .with_bus(&handle)
            .with_progress(&progress),
        RunBuilder::new(first, &clock, LINK_CAPACITY)
            .with_state(&states[0])
            .with_bus(&child_buses[0].1)
            .with_progress(&child_progress[0]),
        RunBuilder::new(second, &clock, LINK_CAPACITY)
            .with_state(&states[1])
            .with_bus(&child_buses[1].1)
            .with_progress(&child_progress[1]),
    )
    .await;

    assert_eq!(checksums(&bus), 2 * FRAMES);
    assert!(progress.position().is_some());
}

#[tokio::test]
async fn one_controller_takes_two_followers_and_seeks_both() {
    let (first_parent, first_child) = socket_pair();
    let (second_parent, second_child) = socket_pair();
    let mut parent = graph(&format!(
        "ipcpipelinesrc fdin={first_parent} fdout={first_parent} ! checksumsink name=first \
         ipcpipelinesrc fdin={second_parent} fdout={second_parent} ! checksumsink name=second"
    ));
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    let (_, ticket) = attach_seek(&mut parent, Seek::flush_to(SEEK_NS)).expect("both seek");
    let mut children = [first_child, second_child].map(|fd| {
        graph(&format!(
            "filesrc location={MP4_FIXTURE} ! qtdemux ! ipcpipelinesink fdin={fd} fdout={fd}"
        ))
    });
    let child_seeks = children
        .each_mut()
        .map(|child| attach_seek_controller(child).expect("qtdemux takes seeks"));
    let states = [follower(), follower()];
    let clock = WallClock::new();

    let [first, second] = children;
    run_three(
        RunBuilder::new(parent, &clock, LINK_CAPACITY).with_bus(&handle),
        RunBuilder::new(first, &clock, LINK_CAPACITY)
            .with_state(&states[0])
            .with_seek_controller(&child_seeks[0]),
        RunBuilder::new(second, &clock, LINK_CAPACITY)
            .with_state(&states[1])
            .with_seek_controller(&child_seeks[1]),
    )
    .await;

    assert_eq!(ticket.outcome(), Some(SeekOutcome::Served));
    assert_eq!(
        first_pts_by_sink(&bus),
        Vec::from([
            ("first".into(), KEYFRAME_BEFORE_SEEK_NS),
            ("second".into(), KEYFRAME_BEFORE_SEEK_NS)
        ])
    );
}

#[tokio::test]
async fn two_controller_sinks_feed_one_follower() {
    let (video_parent, video_child) = socket_pair();
    let (audio_parent, audio_child) = socket_pair();
    let parent = graph(&format!(
        "videotestsrc num-buffers={FRAMES} ! ipcpipelinesink fdin={video_parent} fdout={video_parent} \
         audiotestsrc num-buffers={FRAMES} ! ipcpipelinesink fdin={audio_parent} fdout={audio_parent}"
    ));
    let child = graph(&format!(
        "ipcpipelinesrc fdin={video_child} fdout={video_child} ! checksumsink \
         ipcpipelinesrc fdin={audio_child} fdout={audio_child} ! checksumsink"
    ));
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    let (_child_bus, child_handle) = Bus::new(BUS_CAPACITY);
    let state = follower();
    let clock = WallClock::new();

    run_pair(
        RunBuilder::new(parent, &clock, LINK_CAPACITY).with_bus(&handle),
        RunBuilder::new(child, &clock, LINK_CAPACITY)
            .with_state(&state)
            .with_bus(&child_handle),
    )
    .await;

    assert_eq!(checksums(&bus), 2 * FRAMES);
}

#[tokio::test]
async fn one_follower_feeds_two_controller_sources() {
    let (video_parent, video_child) = socket_pair();
    let (audio_parent, audio_child) = socket_pair();
    let parent = graph(&format!(
        "ipcpipelinesrc fdin={video_parent} fdout={video_parent} ! checksumsink \
         ipcpipelinesrc fdin={audio_parent} fdout={audio_parent} ! checksumsink"
    ));
    let child = graph(&format!(
        "videotestsrc num-buffers={FRAMES} ! ipcpipelinesink fdin={video_child} fdout={video_child} \
         audiotestsrc num-buffers={FRAMES} ! ipcpipelinesink fdin={audio_child} fdout={audio_child}"
    ));
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    let state = follower();
    let clock = WallClock::new();

    run_pair(
        RunBuilder::new(parent, &clock, LINK_CAPACITY).with_bus(&handle),
        RunBuilder::new(child, &clock, LINK_CAPACITY).with_state(&state),
    )
    .await;

    assert_eq!(checksums(&bus), 2 * FRAMES);
}
