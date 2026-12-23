// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::channel;
use std::sync::Arc;
use std::time::Duration;

use g2g_core::runtime::{block_on, parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::appsrc::{register_appsrc, AppSrcFeed};
use g2g_plugins::registry::default_registry;

const RATE: u64 = 48_000;
const BYTES_PER_FRAME: u64 = 4;
const BUFFER_MS: u64 = 20;
const BUFFERS: u64 = 500;
// the second `audiomixer` reads one input ahead of the other
const BUFFERS_IN_THE_LIMIT: u64 = 1_000 / BUFFER_MS;
const LINK_CAPACITY: usize = 4;
const BLOCKED: Duration = Duration::from_millis(500);
const TIME_LIMIT: Duration = Duration::from_secs(60);

struct ZeroClock;

impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn silence() -> Vec<u8> {
    vec![0; (RATE * BUFFER_MS / 1_000 * BYTES_PER_FRAME) as usize]
}

fn push_all(feed: &AppSrcFeed, pushed: &AtomicU64) {
    for index in 0..BUFFERS {
        assert!(feed.push_blocking(&silence(), index * BUFFER_MS * 1_000_000));
        pushed.fetch_add(1, Ordering::SeqCst);
    }
    assert!(feed.end_of_stream_blocking());
}

// a thread that feeds both inputs in turn never gets to the second one here
#[test]
fn a_blocked_feed_goes_on_once_another_thread_feeds_the_other_input() {
    let caps = "caps=audio/x-raw,format=S16LE,rate=48000,channels=2";
    let line = format!(
        "appsrc channel=m3183-first {caps} ! mix. appsrc channel=m3183-second {caps} ! mix. \
         audiomixer name=mix ! fakesink"
    );
    let first = register_appsrc("m3183-first");
    let second = register_appsrc("m3183-second");
    let (finished, wait_finished) = channel();
    let run_finished = finished.clone();
    std::thread::spawn(move || {
        let graph = parse_launch(&default_registry(), &line).unwrap();
        block_on(run_graph(graph, &ZeroClock, LINK_CAPACITY)).unwrap();
        run_finished.send("run").unwrap();
    });
    let pushed = Arc::new(AtomicU64::new(0));
    let (feed, count) = (first.clone(), pushed.clone());
    std::thread::spawn(move || {
        push_all(&feed, &count);
        finished.send("first feed").unwrap();
    });

    let mut before = 0;
    let blocked_at = loop {
        std::thread::sleep(BLOCKED);
        let now = pushed.load(Ordering::SeqCst);
        if now == before && now >= BUFFERS_IN_THE_LIMIT {
            break now;
        }
        before = now;
    };
    assert!(blocked_at < BUFFERS / 2, "blocks after {blocked_at}");
    assert!(
        !first.push(&silence(), 0),
        "a full feed refuses a push that does not wait"
    );

    push_all(&second, &AtomicU64::new(0));
    for _ in 0..2 {
        wait_finished
            .recv_timeout(TIME_LIMIT)
            .expect("the run and the first feed end");
    }
}
