// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::fmt;
use std::sync::{Arc, Mutex};

use tokio::sync::watch;

use crate::{Shared, VideoSize};

type Report = Box<dyn FnOnce(&Shared) + Send>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Held,
    Active,
    Closed,
}

// what a run reports to the player, held back while another entry is still playing
pub(crate) struct RunReports {
    shared: Arc<Shared>,
    held: Mutex<Vec<Report>>,
    phase: watch::Sender<Phase>,
    source_size: watch::Sender<Option<VideoSize>>,
}

impl fmt::Debug for RunReports {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunReports")
            .field("phase", &*self.phase.borrow())
            .finish_non_exhaustive()
    }
}

impl RunReports {
    pub(crate) fn held(shared: Arc<Shared>) -> Arc<Self> {
        Arc::new(Self {
            shared,
            held: Mutex::default(),
            phase: watch::Sender::new(Phase::Held),
            source_size: watch::Sender::new(None),
        })
    }

    pub(crate) fn send(&self, report: impl FnOnce(&Shared) + Send + 'static) {
        let mut held = self.held.lock().expect("held reports lock");
        let phase = *self.phase.borrow();
        match phase {
            Phase::Held => held.push(Box::new(report)),
            Phase::Active => {
                drop(held);
                report(&self.shared);
            }
            Phase::Closed => {}
        }
    }

    pub(crate) fn activate(&self) {
        loop {
            let held = {
                let mut held = self.held.lock().expect("held reports lock");
                if held.is_empty() {
                    self.phase.send_replace(Phase::Active);
                    return;
                }
                core::mem::take(&mut *held)
            };
            for report in held {
                report(&self.shared);
            }
        }
    }

    pub(crate) fn close(&self) {
        let mut held = self.held.lock().expect("held reports lock");
        held.clear();
        self.phase.send_replace(Phase::Closed);
    }

    pub(crate) fn is_held(&self) -> bool {
        *self.phase.borrow() == Phase::Held
    }

    pub(crate) fn active(&self) -> Option<&Shared> {
        (*self.phase.borrow() == Phase::Active).then_some(&*self.shared)
    }

    // None once the run was closed
    pub(crate) async fn activated(&self) -> Option<&Shared> {
        self.phase
            .subscribe()
            .wait_for(|phase| *phase != Phase::Held)
            .await
            .expect("self has the sender");
        self.active()
    }

    pub(crate) fn set_demux_size(&self, size: VideoSize) {
        self.source_size
            .send_if_modified(|last| last.replace(size) != Some(size));
        self.send(move |shared| shared.set_demux_size(Some(size)));
    }

    pub(crate) fn source_size(&self) -> watch::Receiver<Option<VideoSize>> {
        self.source_size.subscribe()
    }
}
