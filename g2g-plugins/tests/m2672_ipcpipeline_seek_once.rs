// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(unix, feature = "ipcpipeline"))]

use std::os::fd::{IntoRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::time::Duration;

use g2g_core::runtime::{
    attach_seek, attach_seek_controller, parse_launch, GraphNode, RunBuilder, SeekOutcome,
    StateController,
};
use g2g_core::{Bus, BusMessage, Graph, PipelineState, Seek};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::default_registry;

// ffmpeg -f lavfi -i testsrc=size=64x48:rate=25:duration=3 -c:v libx264 -g 10 -keyint_min 10 -sc_threshold 0 -bf 0
const MP4_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h264_64x48_25fps_gop10.mp4"
);
const LINK_CAPACITY: usize = 4;
const BUS_CAPACITY: usize = 512;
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

fn pts_by_sink(bus: &Bus) -> [Vec<u64>; 2] {
    let mut pts = [Vec::new(), Vec::new()];
    while let Some(message) = bus.try_recv() {
        let BusMessage::Checksum {
            element, pts_ns, ..
        } = message
        else {
            continue;
        };
        let sink = usize::from(element == "second");
        pts[sink].push(pts_ns);
    }
    pts
}

#[tokio::test]
async fn a_follower_feeding_two_controller_sources_seeks_once() {
    let (first_parent, first_child) = socket_pair();
    let (second_parent, second_child) = socket_pair();
    let mut parent = graph(&format!(
        "ipcpipelinesrc fdin={first_parent} fdout={first_parent} ! checksumsink name=first \
         ipcpipelinesrc fdin={second_parent} fdout={second_parent} ! checksumsink name=second"
    ));
    let (bus, handle) = Bus::new(BUS_CAPACITY);
    let (_, ticket) = attach_seek(&mut parent, Seek::flush_to(SEEK_NS)).expect("both seek");
    let mut child = graph(&format!(
        "filesrc location={MP4_FIXTURE} ! qtdemux ! tee name=t \
         t. ! ipcpipelinesink fdin={first_child} fdout={first_child} \
         t. ! ipcpipelinesink fdin={second_child} fdout={second_child}"
    ));
    let child_seeks = attach_seek_controller(&mut child).expect("qtdemux takes seeks");
    let state = StateController::externally_driven(PipelineState::Ready);
    let clock = WallClock::new();

    let (parent_run, child_run) = tokio::time::timeout(RUN_TIMEOUT, async {
        tokio::join!(
            RunBuilder::new(parent, &clock, LINK_CAPACITY)
                .with_bus(&handle)
                .run(),
            RunBuilder::new(child, &clock, LINK_CAPACITY)
                .with_state(&state)
                .with_seek_controller(&child_seeks)
                .run()
        )
    })
    .await
    .expect("both runs finish");

    child_run.expect("child run");
    parent_run.expect("parent run");
    assert_eq!(ticket.outcome(), Some(SeekOutcome::Served));
    for pts in pts_by_sink(&bus) {
        assert_eq!(pts.first(), Some(&KEYFRAME_BEFORE_SEEK_NS), "{pts:?}");
        // a second seek to the same point plays the frames after it again
        assert!(pts.is_sorted(), "{pts:?}");
    }
}
