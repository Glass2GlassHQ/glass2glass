// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::{resolve_tags, G2gError, OutputSink, PipelinePacket, TagList, TagScope};

// the tags one stream carried so far, for an element that sends them again
#[derive(Debug, Clone, Default)]
pub(crate) struct StreamTags {
    global: TagList,
    stream: TagList,
}

impl StreamTags {
    pub(crate) fn note(&mut self, tags: &TagList, scope: TagScope) {
        let known = match scope {
            TagScope::Global => &mut self.global,
            TagScope::Stream => &mut self.stream,
        };
        *known = resolve_tags(known, tags);
    }

    pub(crate) fn packets(&self) -> impl Iterator<Item = PipelinePacket> + '_ {
        [
            (&self.global, TagScope::Global),
            (&self.stream, TagScope::Stream),
        ]
        .into_iter()
        .filter_map(|(tags, scope)| tags_packet(tags.clone(), scope))
    }
}

// `None` for an empty list, which gst sends no event for
pub(crate) fn tags_packet(tags: TagList, scope: TagScope) -> Option<PipelinePacket> {
    (!tags.is_empty()).then_some(PipelinePacket::Tags { tags, scope })
}

// for an element that sends on one of its inputs at a time: gst sends an input's sticky TAG events again when it becomes the active one
#[derive(Debug)]
pub(crate) struct SwitchedTags {
    inputs: Vec<StreamTags>,
    // the input whose tags downstream has
    sent_input: usize,
}

impl SwitchedTags {
    pub(crate) fn new(inputs: usize, active: usize) -> Self {
        Self {
            inputs: alloc::vec![StreamTags::default(); inputs],
            sent_input: active,
        }
    }

    pub(crate) fn note(&mut self, input: usize, packet: &PipelinePacket) {
        if let PipelinePacket::Tags { tags, scope } = packet {
            self.inputs[input].note(tags, *scope);
        }
    }

    pub(crate) async fn send_after_switch(
        &mut self,
        active: usize,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if self.sent_input == active {
            return Ok(());
        }
        self.sent_input = active;
        for packet in self.inputs[active].packets() {
            out.push(packet).await?;
        }
        Ok(())
    }
}
