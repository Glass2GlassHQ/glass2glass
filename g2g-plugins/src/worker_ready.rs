// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Window startup state shared by the platform display sinks (`D3d11Sink`,
//! `WaylandSink`, `CudaGlSink`, `GlSink`, `WgpuPresentSink`): the render worker
//! calls [`Handshake::notify`] once its window is up, and each frame passes
//! [`admit_frame`] before it is presented.

use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use alloc::string::String;

use g2g_core::log::Target;
use g2g_core::{g2g_error, ClockSync, G2gError, HardwareError, PresentationPacer};

// a hung compositor fails the pipeline after this instead of blocking it forever
const WINDOW_READY_TIMEOUT: Duration = Duration::from_secs(5);

const WINDOW_NEVER_CONFIGURED: &str = "the compositor never configured the window";

#[derive(Debug)]
enum WindowState {
    Opening,
    Up,
    Failed(String),
}

#[derive(Debug)]
pub(crate) struct Handshake {
    state: Mutex<WindowState>,
    changed: Condvar,
    deadline: Instant,
}

impl Handshake {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(WindowState::Opening),
            changed: Condvar::new(),
            deadline: Instant::now() + WINDOW_READY_TIMEOUT,
        }
    }

    pub(crate) fn notify(&self) {
        self.set(WindowState::Up);
    }

    pub(crate) fn fail(&self, reason: String) {
        self.set(WindowState::Failed(reason));
    }

    fn set(&self, state: WindowState) {
        *self.state.lock().unwrap() = state;
        self.changed.notify_all();
    }

    fn wait_until_up(&self) -> Result<(), String> {
        let state = self.state.lock().unwrap();
        let timeout = self.deadline.saturating_duration_since(Instant::now());
        let (state, _) = self
            .changed
            .wait_timeout_while(state, timeout, |state| {
                matches!(state, WindowState::Opening)
            })
            .unwrap();
        match &*state {
            WindowState::Up => Ok(()),
            WindowState::Failed(reason) => Err(reason.clone()),
            WindowState::Opening => Err(String::from(WINDOW_NEVER_CONFIGURED)),
        }
    }

    fn is_up(&self) -> Result<bool, String> {
        match &*self.state.lock().unwrap() {
            WindowState::Up => Ok(true),
            WindowState::Failed(reason) => Err(reason.clone()),
            WindowState::Opening if Instant::now() >= self.deadline => {
                Err(String::from(WINDOW_NEVER_CONFIGURED))
            }
            WindowState::Opening => Ok(false),
        }
    }
}

pub(crate) fn admit_frame(
    window: &mut Option<Arc<Handshake>>,
    pacer: &PresentationPacer,
    log_tag: &'static str,
) -> Result<bool, G2gError> {
    let Some(startup) = window else {
        return Ok(true);
    };
    let live = pacer.clock_sync().is_some_and(ClockSync::path_live);
    // live frames that arrive while the window opens are late anyway, and waiting stalls the decoder behind them
    let up = if live {
        startup.is_up()
    } else {
        startup.wait_until_up().map(|()| true)
    };
    match up {
        Ok(true) => {
            *window = None;
            Ok(true)
        }
        Ok(false) => Ok(false),
        Err(reason) => {
            g2g_error!(
                Target::category(log_tag),
                "cannot open a window to present on: {reason}"
            );
            Err(G2gError::Hardware(HardwareError::Other))
        }
    }
}

pub(crate) fn worker_gone(window_closed: &AtomicBool) -> G2gError {
    if window_closed.load(Ordering::Acquire) {
        G2gError::WindowClosed
    } else {
        G2gError::Hardware(HardwareError::Other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::query::LatencyReport;
    use g2g_core::MonotonicClock;

    const LOG_TAG: &str = "worker_ready test";

    fn pacer_on(path: LatencyReport) -> PresentationPacer {
        let mut pacer = PresentationPacer::for_video_sink();
        pacer.set_clock_sync(ClockSync::new(Arc::new(MonotonicClock), 0).with_path_latency(path));
        pacer
    }

    #[test]
    fn a_live_path_drops_frames_until_the_window_is_up() {
        let pacer = pacer_on(LatencyReport::live(0, None));
        let startup = Arc::new(Handshake::new());
        let mut window = Some(Arc::clone(&startup));

        let started = Instant::now();
        assert!(!admit_frame(&mut window, &pacer, LOG_TAG).unwrap());
        assert!(
            started.elapsed() < Duration::from_millis(100),
            "dropped without waiting, took {:?}",
            started.elapsed()
        );

        startup.notify();
        assert!(admit_frame(&mut window, &pacer, LOG_TAG).unwrap());
        assert!(window.is_none());
    }

    #[test]
    fn a_path_that_is_not_live_waits_for_the_window() {
        let pacer = pacer_on(LatencyReport::default());
        let startup = Arc::new(Handshake::new());
        let mut window = Some(Arc::clone(&startup));
        let notifier = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            startup.notify();
        });

        assert!(admit_frame(&mut window, &pacer, LOG_TAG).unwrap());
        assert!(window.is_none());
        notifier.join().unwrap();
    }

    #[test]
    fn a_worker_that_cannot_start_reports_at_once() {
        let pacer = pacer_on(LatencyReport::default());
        let startup = Arc::new(Handshake::new());
        startup.fail(String::from(
            "no GPU adapter here can present to this Wayland display",
        ));
        let mut window = Some(Arc::clone(&startup));

        let started = Instant::now();
        assert!(admit_frame(&mut window, &pacer, LOG_TAG).is_err());
        assert!(
            started.elapsed() < WINDOW_READY_TIMEOUT,
            "reported without waiting out the timeout, took {:?}",
            started.elapsed()
        );
        assert_eq!(
            startup.wait_until_up(),
            Err(String::from(
                "no GPU adapter here can present to this Wayland display"
            ))
        );
    }

    #[test]
    fn a_window_past_its_deadline_fails_on_every_path() {
        let startup = Handshake {
            deadline: Instant::now(),
            ..Handshake::new()
        };
        assert_eq!(startup.is_up(), Err(String::from(WINDOW_NEVER_CONFIGURED)));
        assert_eq!(
            startup.wait_until_up(),
            Err(String::from(WINDOW_NEVER_CONFIGURED))
        );
    }
}
