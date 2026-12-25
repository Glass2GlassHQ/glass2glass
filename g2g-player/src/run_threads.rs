// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::cell::Cell;
use std::ptr;
use std::sync::Arc;

use g2g_core::element::BoxFuture;
use g2g_core::runtime::{GraphSpawner, LocalArmFuture};
use g2g_core::G2gError;
use g2g_plugins::TokioThreadSpawner;

use crate::Shared;

thread_local! {
    static PLAYS_FOR: Cell<*const Shared> = const { Cell::new(ptr::null()) };
}

// one thread per element, so a decoder that waits on the GPU does not delay the sinks
pub(crate) struct RunThreads(Arc<Shared>);

impl RunThreads {
    pub(crate) fn started_by_current(shared: &Arc<Shared>) -> Self {
        PLAYS_FOR.set(Arc::as_ptr(shared));
        Self(shared.clone())
    }
}

impl GraphSpawner for RunThreads {
    fn spawn_arm(
        &self,
        build: Box<dyn FnOnce() -> LocalArmFuture + Send>,
    ) -> BoxFuture<'static, Result<u64, G2gError>> {
        let shared = self.0.clone();
        TokioThreadSpawner.spawn_arm(Box::new(move || {
            PLAYS_FOR.set(Arc::as_ptr(&shared));
            build()
        }))
    }
}

pub(crate) fn current_plays_for(shared: &Arc<Shared>) -> bool {
    ptr::eq(PLAYS_FOR.get(), Arc::as_ptr(shared))
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    use g2g_core::runtime::LaunchFactory;
    use g2g_core::{AsyncElement, Caps, ConfigureOutcome, OutputSink, PadTemplate, PipelinePacket};
    use g2g_plugins::glnv12::accepted_caps;
    use g2g_plugins::registry::default_registry;

    use crate::videosink::{PlayerVideoSink, SYSTEM_FRAMES};
    use crate::{unconnected_reports, EndFile, Event, LoadOptions, Media, Player};

    use super::*;

    const TIMEOUT: Duration = Duration::from_secs(10);
    const FRAMES_AHEAD: usize = 3;

    static SHOWN: Mutex<usize> = Mutex::new(0);
    static ONE_MORE_SHOWN: Condvar = Condvar::new();

    #[derive(Debug, Default)]
    struct BlocksUntilShown {
        passed: usize,
    }

    impl AsyncElement for BlocksUntilShown {
        type ProcessFuture<'a>
            = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
        where
            Self: 'a;

        fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
            Ok(upstream_caps.clone())
        }

        fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
            Ok(ConfigureOutcome::Accepted)
        }

        fn process<'a>(
            &'a mut self,
            packet: PipelinePacket,
            out: &'a mut dyn OutputSink,
        ) -> Self::ProcessFuture<'a> {
            Box::pin(async move {
                if matches!(packet, PipelinePacket::DataFrame(_)) {
                    if self.passed == FRAMES_AHEAD {
                        let shown = SHOWN.lock().unwrap();
                        let waited = ONE_MORE_SHOWN
                            .wait_timeout_while(shown, TIMEOUT, |shown| *shown < FRAMES_AHEAD)
                            .unwrap()
                            .1;
                        if waited.timed_out() {
                            return Err(G2gError::Shutdown);
                        }
                    }
                    self.passed += 1;
                }
                out.push(packet).await?;
                Ok(())
            })
        }
    }

    #[test]
    fn queued_pictures_are_shown_while_an_element_blocks() {
        let mut registry = default_registry();
        registry.register_launch(LaunchFactory::new(
            "blocksuntilshown",
            vec![
                PadTemplate::sink(accepted_caps()),
                PadTemplate::source(accepted_caps()),
            ],
            || Box::new(BlocksUntilShown::default()),
        ));
        let player = Player::with_video_sink(
            registry,
            || Box::new(PlayerVideoSink::new(unconnected_reports(), SYSTEM_FRAMES)),
            #[cfg(feature = "vulkan-video")]
            None,
        );
        player.set_update_callback(|| {
            *SHOWN.lock().unwrap() += 1;
            ONE_MORE_SHOWN.notify_all();
        });
        let line = "videotestsrc num-buffers=6 ! blocksuntilshown ! playervideosink";
        player
            .load(Media::LaunchLine(line), LoadOptions::default())
            .unwrap();
        let end = loop {
            if let Event::EndFile(end) = player.wait_event(2 * TIMEOUT).expect("the clip ends") {
                break end;
            }
        };
        assert_eq!(end, EndFile::Eof);
    }
}
