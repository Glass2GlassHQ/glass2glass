// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use crate::caps::Caps;
use crate::frame::PipelinePacket;
use crate::segment::Segment;
use crate::tag::StreamTags;

// gst's sticky events: the packets that apply to every later frame on a link
#[derive(Debug, Clone, Default)]
pub(crate) struct StickyPackets {
    pub(crate) caps: Option<Caps>,
    pub(crate) segment: Option<Segment>,
    tags: StreamTags,
}

impl StickyPackets {
    pub(crate) fn of_caps(caps: &Caps) -> Self {
        Self {
            caps: Some(caps.clone()),
            ..Self::default()
        }
    }

    pub(crate) fn note(&mut self, packet: &PipelinePacket) {
        match packet {
            PipelinePacket::CapsChanged(caps) => self.caps = Some(caps.clone()),
            PipelinePacket::Segment(segment) => self.segment = Some(*segment),
            PipelinePacket::Tags { tags, scope } => self.tags.note(tags, *scope),
            PipelinePacket::Flush => self.segment = None,
            _ => {}
        }
    }

    pub(crate) fn is_repeated_by(&self, packet: &PipelinePacket) -> bool {
        match packet {
            PipelinePacket::Segment(segment) => self.segment == Some(*segment),
            PipelinePacket::Tags { tags, scope } => {
                let mut noted = self.tags.clone();
                noted.note(tags, *scope);
                noted == self.tags
            }
            _ => false,
        }
    }

    // what a consumer that was given `known` still has to get, in gst's order
    pub(crate) fn missing_from(&self, known: &Self) -> Vec<PipelinePacket> {
        let mut missing = Vec::new();
        if let Some(caps) = self.caps.as_ref().filter(|_| self.caps != known.caps) {
            missing.push(PipelinePacket::CapsChanged(caps.clone()));
        }
        if let Some(segment) = self.segment.filter(|_| self.segment != known.segment) {
            missing.push(PipelinePacket::Segment(segment));
        }
        if self.tags != known.tags {
            missing.extend(self.tags.packets());
        }
        missing
    }
}
