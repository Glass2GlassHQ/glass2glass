// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a subset

use std::collections::BTreeMap;
use std::net::UdpSocket;
use std::time::Duration;

use g2g_core::frame::Frame;
use g2g_core::runtime::{parse_launch, run_graph, RunStats};
use g2g_core::{G2gError, PipelineClock};
use g2g_plugins::appsink::{register_appsink_pull, AppSinkPull, Pull};
use g2g_plugins::appsrc::AppSrcFeed;
use g2g_plugins::registry::default_registry;

const LINK_CAPACITY: usize = 4;
pub(crate) const SESSION_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const PUSH_INTERVAL: Duration = Duration::from_millis(20);
pub(crate) const VIDEO_CAPS: &str = "video/x-raw,format=RGBA,width=4,height=2,framerate=50/1";
const VIDEO_FRAME_LEN: usize = 4 * 2 * 4;

struct ZeroClock;

impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

pub(crate) fn free_udp_port() -> u16 {
    UdpSocket::bind("127.0.0.1:0")
        .and_then(|socket| socket.local_addr())
        .expect("a free port")
        .port()
}

pub(crate) async fn run_line(line: &str) -> Result<RunStats, G2gError> {
    let registry = default_registry();
    let graph = parse_launch(&registry, line).expect("the line parses");
    tokio::time::timeout(SESSION_TIMEOUT, run_graph(graph, &ZeroClock, LINK_CAPACITY))
        .await
        .expect("the graph finishes in time")
}

pub(crate) fn indexed_frame(index: u64) -> [u8; VIDEO_FRAME_LEN] {
    let mut bytes = [0; VIDEO_FRAME_LEN];
    bytes[..size_of::<u64>()].copy_from_slice(&index.to_le_bytes());
    bytes
}

fn index_of(frame: &Frame) -> u64 {
    let bytes = frame.domain.as_system_slice().expect("system memory");
    let index = bytes[..size_of::<u64>()].try_into().expect("eight bytes");
    u64::from_le_bytes(index)
}

pub(crate) struct Received {
    pub(crate) pull: AppSinkPull,
    pub(crate) pts_by_index: BTreeMap<u64, u64>,
}

impl Received {
    pub(crate) fn on(channel: &str) -> Self {
        Self {
            pull: register_appsink_pull(channel),
            pts_by_index: BTreeMap::new(),
        }
    }

    pub(crate) fn pull_queued(&mut self) {
        while let Pull::Frame(frame) = self.pull.try_pull() {
            self.pts_by_index
                .insert(index_of(&frame), frame.timing.pts_ns);
        }
    }

    pub(crate) async fn pull_to_end(&mut self) {
        while let Some(frame) = self.pull.pull().await {
            self.pts_by_index
                .insert(index_of(&frame), frame.timing.pts_ns);
        }
    }
}

pub(crate) async fn end(feed: AppSrcFeed) {
    while !feed.end_of_stream() {
        tokio::time::sleep(PUSH_INTERVAL).await;
    }
}
