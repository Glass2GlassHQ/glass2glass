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

    pub(crate) async fn wait_for<R>(&self, mut ready: impl FnMut(&mut S) -> Option<R>) -> R {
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
}
