// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::ops::{Deref, DerefMut};

use g2g_core::runtime::TimelineTracker;
use g2g_core::{AsyncElement, Caps, ConfigureOutcome, G2gError, OutputSink, PipelinePacket};

// calls an element in the order the graph runner does
#[derive(Debug)]
pub(crate) struct RunnerOrder<E> {
    element: E,
    timeline: Option<TimelineTracker>,
}

impl<E: AsyncElement> RunnerOrder<E> {
    pub(crate) fn new(element: E) -> Self {
        Self {
            element,
            timeline: None,
        }
    }

    pub(crate) fn configure_pipeline(&mut self, caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.timeline = Some(TimelineTracker::new(caps.clone()));
        self.element.configure_pipeline(caps)
    }

    pub(crate) async fn process(
        &mut self,
        packet: PipelinePacket,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let timeline = self.timeline.as_mut().expect("configured first");
        timeline.before(&mut self.element, &packet, out).await?;
        if let PipelinePacket::CapsChanged(caps) = &packet {
            self.element.configure_pipeline(caps)?;
        }
        self.element.process(packet, out).await
    }
}

impl<E> Deref for RunnerOrder<E> {
    type Target = E;

    fn deref(&self) -> &E {
        &self.element
    }
}

impl<E> DerefMut for RunnerOrder<E> {
    fn deref_mut(&mut self) -> &mut E {
        &mut self.element
    }
}
