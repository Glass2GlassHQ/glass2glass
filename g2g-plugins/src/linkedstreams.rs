// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};

use std::sync::{Mutex, MutexGuard};

use tokio::sync::Notify;

/// The parse a group name was read in, and the name.
type GroupKey = (u64, String);

/// The groups that elements of one kind join by name. A launch factory builds
/// its element from a plain `fn`, so a name is the only way two elements in a
/// text pipeline can find the same group. Keyed by the parse as well, so two
/// pipelines that pick the same name do not join up. Weak, so a group
/// disappears with its last member.
#[derive(Debug)]
pub(crate) struct NamedGroups<T> {
    groups: Mutex<BTreeMap<GroupKey, Weak<T>>>,
}

impl<T> NamedGroups<T> {
    pub(crate) const fn new() -> Self {
        Self {
            groups: Mutex::new(BTreeMap::new()),
        }
    }

    pub(crate) fn join(&self, name: &str, create: impl FnOnce() -> Arc<T>) -> Arc<T> {
        let parse = g2g_core::runtime::current_parse_id();
        let mut groups = self.groups.lock().unwrap();
        groups.retain(|_, weak| weak.strong_count() > 0);
        // An application asks from outside every parse and has only the name, so it
        // reaches whichever parse took that name first. Inside a parse the lookup
        // never leaves it.
        let existing = if parse == 0 {
            groups
                .iter()
                .find(|((_, existing), _)| existing == name)
                .and_then(|(_, weak)| weak.upgrade())
        } else {
            groups
                .get(&(parse, name.to_string()))
                .and_then(Weak::upgrade)
        };
        if let Some(group) = existing {
            return group;
        }
        let group = create();
        groups.insert((parse, name.to_string()), Arc::downgrade(&group));
        group
    }
}

// links hold a few frames each, unless a `queue max-size-buffers` is set to more
const MOST_FRAMES_BEFORE_OWN_FLUSH: u32 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinkedStream {
    Deciding,
    Following,
}

#[derive(Debug)]
pub(crate) enum Step<T> {
    Go(T),
    // the other stream has ended, and only a flush can continue it
    OtherEnded,
}

impl<T> Step<T> {
    pub(crate) fn map<R>(self, decide: impl FnOnce(T) -> R) -> Step<R> {
        match self {
            Step::Go(decision) => Step::Go(decide(decision)),
            Step::OtherEnded => Step::OtherEnded,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum FollowingFrame {
    Decidable,
    FromBeforeTheFlush,
}

// seeks flush both streams, and the two flushes arrive at different times
#[derive(Debug, Default)]
pub(crate) struct FlushPair {
    deciding_flushes: u64,
    following_flushes: u64,
    // counted above although no flush had arrived, so a late one is not counted again
    assumed_deciding_flushes: u64,
    assumed_following_flushes: u64,
    // of the stream with fewer flushes, since the other one flushed
    frames_since_other_flushed: u32,
}

impl FlushPair {
    pub(crate) fn flush(&mut self, stream: LinkedStream) {
        let (flushes, assumed, other_assumed) = match stream {
            LinkedStream::Deciding => (
                &mut self.deciding_flushes,
                &mut self.assumed_deciding_flushes,
                &mut self.assumed_following_flushes,
            ),
            LinkedStream::Following => (
                &mut self.following_flushes,
                &mut self.assumed_following_flushes,
                &mut self.assumed_deciding_flushes,
            ),
        };
        *other_assumed = 0;
        if *assumed > 0 {
            *assumed -= 1;
        } else {
            *flushes += 1;
        }
        self.frames_since_other_flushed = 0;
    }

    pub(crate) fn arrive(&mut self, stream: LinkedStream) {
        if self.awaits_flush_of(stream) {
            self.frames_since_other_flushed += 1;
        }
    }

    pub(crate) fn awaits_flush_of(&self, stream: LinkedStream) -> bool {
        match stream {
            LinkedStream::Deciding => self.deciding_flushes < self.following_flushes,
            LinkedStream::Following => self.following_flushes < self.deciding_flushes,
        }
    }

    pub(crate) fn other_was_not_flushed(&self) -> bool {
        self.frames_since_other_flushed > MOST_FRAMES_BEFORE_OWN_FLUSH
    }

    fn take_flush_as_one_sided(&mut self) {
        let flushes = self.deciding_flushes.max(self.following_flushes);
        self.assumed_deciding_flushes += flushes - self.deciding_flushes;
        self.assumed_following_flushes += flushes - self.following_flushes;
        self.deciding_flushes = flushes;
        self.following_flushes = flushes;
        self.frames_since_other_flushed = 0;
    }

    // `None` while the frame has to wait. `covered` is whether the deciding stream has passed its end
    pub(crate) fn following_step(
        &mut self,
        covered: bool,
        deciding_ended: bool,
    ) -> Option<Step<FollowingFrame>> {
        if self.awaits_flush_of(LinkedStream::Deciding) {
            if deciding_ended {
                return Some(Step::OtherEnded);
            }
            if !self.other_was_not_flushed() {
                return None;
            }
            self.take_flush_as_one_sided();
        }
        if self.awaits_flush_of(LinkedStream::Following) {
            if !covered {
                return Some(Step::Go(FollowingFrame::FromBeforeTheFlush));
            }
            if self.other_was_not_flushed() {
                self.take_flush_as_one_sided();
            }
        }
        (covered || deciding_ended).then_some(Step::Go(FollowingFrame::Decidable))
    }
}

/// State that the elements of one group share, each running in its own arm.
#[derive(Debug, Default)]
pub(crate) struct SharedState<S> {
    state: Mutex<S>,
    changed: Notify,
}

impl<S> SharedState<S> {
    pub(crate) fn new(state: S) -> Self {
        Self {
            state: Mutex::new(state),
            changed: Notify::new(),
        }
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, S> {
        self.state.lock().unwrap()
    }

    pub(crate) fn update<R>(&self, change: impl FnOnce(&mut S) -> R) -> R {
        let result = change(&mut self.lock());
        self.changed.notify_waiters();
        result
    }

    async fn wait_for<R>(&self, mut ready: impl FnMut(&mut S) -> Option<R>) -> R {
        loop {
            let notified = self.changed.notified();
            let mut notified = core::pin::pin!(notified);
            // tokio: a notify_waiters call before `enable` does not wake this waiter
            notified.as_mut().enable();
            let result = ready(&mut self.lock());
            if let Some(result) = result {
                return result;
            }
            notified.await;
        }
    }

    pub(crate) async fn wait_for_step<T>(
        &self,
        flushes: impl Fn(&mut S) -> &mut FlushPair,
        mut step: impl FnMut(&mut S) -> Option<Step<T>>,
    ) -> T {
        let mut yields = 0;
        loop {
            match self.wait_for(&mut step).await {
                Step::Go(decision) => return decision,
                Step::OtherEnded if yields < MOST_FRAMES_BEFORE_OWN_FLUSH => {
                    yields += 1;
                    tokio::task::yield_now().await;
                }
                Step::OtherEnded => {
                    self.update(|state| flushes(state).take_flush_as_one_sided());
                }
            }
        }
    }
}
