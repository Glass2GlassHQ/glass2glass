// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::sync::atomic::{AtomicU64, Ordering};

const IDLE_TURNS: usize = 50;

pub(crate) async fn turn() {
    let mut yielded = false;
    std::future::poll_fn(|context| {
        if std::mem::replace(&mut yielded, true) {
            return std::task::Poll::Ready(());
        }
        context.waker().wake_by_ref();
        std::task::Poll::Pending
    })
    .await;
}

// the last count of packets another source has pushed, once that source waits
pub(crate) async fn until_idle(pushed: &AtomicU64) -> u64 {
    let mut last = pushed.load(Ordering::SeqCst);
    let mut idle_turns = 0;
    while idle_turns < IDLE_TURNS {
        turn().await;
        let now = pushed.load(Ordering::SeqCst);
        idle_turns = if now == last { idle_turns + 1 } else { 0 };
        last = now;
    }
    last
}
