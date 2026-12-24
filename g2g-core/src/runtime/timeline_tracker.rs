// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::caps::Caps;
use crate::element::{AsyncElement, OutputSink};
use crate::error::G2gError;
use crate::frame::PipelinePacket;
use crate::segment::Segment;

/// Finishes and resets an [`AsyncElement`]'s timeline ahead of the packets that end it.
#[derive(Debug)]
pub struct TimelineTracker {
    caps: Caps,
    segment: Option<Segment>,
}

impl TimelineTracker {
    pub fn new(input_caps: Caps) -> Self {
        Self {
            caps: input_caps,
            segment: None,
        }
    }

    pub(crate) fn input_caps(&self) -> &Caps {
        &self.caps
    }

    // called before `configure_pipeline` and `process` get the packet
    pub async fn before<E: AsyncElement>(
        &mut self,
        element: &mut E,
        packet: &PipelinePacket,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let ends_timeline = match packet {
            PipelinePacket::CapsChanged(caps) => {
                core::mem::replace(&mut self.caps, caps.clone()) != *caps
            }
            PipelinePacket::Segment(segment) => !self
                .segment
                .replace(*segment)
                .is_some_and(|last| segment.lowers_start_of(&last)),
            PipelinePacket::Flush => {
                self.segment = None;
                element.reset_timeline();
                false
            }
            _ => false,
        };
        if ends_timeline {
            if let Some(finished) = element.finish_timeline(out) {
                finished.await?;
            }
            element.reset_timeline();
        }
        Ok(())
    }
}
