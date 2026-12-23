// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::{
    resolve_tags, BusHandle, BusMessage, G2gError, MultiOutputSink, OutputSink, PipelinePacket,
    Segment, TagList, TagScope,
};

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

    // the tags that apply to the stream, `set` being those set on the element itself, which win
    pub(crate) fn under(&self, set: &TagList) -> TagList {
        resolve_tags(&resolve_tags(&self.global, &self.stream), set)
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

// posts the tags of a whole file on the bus, and returns the packet that takes them downstream
pub(crate) fn announced(
    tags: TagList,
    scope: TagScope,
    bus: Option<&BusHandle>,
) -> Option<PipelinePacket> {
    if let Some(bus) = bus.filter(|_| !tags.is_empty()) {
        bus.try_post(BusMessage::Tag {
            tags: tags.clone(),
            program: None,
        });
    }
    tags_packet(tags, scope)
}

// the tags a muxer read from its inputs
#[derive(Debug)]
pub(crate) struct MuxerTags {
    inputs: Vec<StreamTags>,
}

impl MuxerTags {
    pub(crate) fn new(inputs: usize) -> Self {
        Self {
            inputs: alloc::vec![StreamTags::default(); inputs],
        }
    }

    pub(crate) fn note(&mut self, input: usize, tags: &TagList, scope: TagScope) {
        self.inputs[input].note(tags, scope);
    }

    // the file's own tags: a key in `set` wins, then the first of `inputs` that has it, as gst's GST_TAG_MERGE_KEEP
    pub(crate) fn global_of(&self, inputs: impl Iterator<Item = usize>, set: &TagList) -> TagList {
        inputs.fold(set.clone(), |known, input| {
            resolve_tags(&self.inputs[input].global, &known)
        })
    }

    pub(crate) fn of_input(&self, input: usize, set: &TagList) -> TagList {
        resolve_tags(&self.inputs[input].stream, set)
    }

    // the tags the file gets and those each track gets, under the ones set on the muxer
    #[cfg(feature = "std")]
    pub(crate) fn split(
        &self,
        set_global: &TagList,
        set_per_input: &[TagList],
    ) -> (TagList, Vec<TagList>) {
        let global = self.global_of(0..self.inputs.len(), set_global);
        let per_input: Vec<TagList> = set_per_input
            .iter()
            .enumerate()
            .map(|(input, set)| self.of_input(input, set))
            .collect();
        g2g_core::split_tags(&global, &per_input)
    }

    // for a container with one list of tags
    pub(crate) fn merged(&self, set: &TagList) -> TagList {
        self.inputs
            .iter()
            .fold(set.clone(), |known, input| input.under(&known))
    }
}

// tags read ahead of the caps, which go out first as gst's do: a muxer pins an input's format at the first frame of any input
#[derive(Debug)]
pub(crate) struct HeldTags {
    ports: Vec<Vec<PipelinePacket>>,
}

impl HeldTags {
    pub(crate) fn new(ports: usize) -> Self {
        Self {
            ports: (0..ports).map(|_| Vec::new()).collect(),
        }
    }

    pub(crate) fn hold(&mut self, port: usize, tags: Option<PipelinePacket>) {
        self.ports[port].extend(tags);
    }

    pub(crate) fn hold_for_every_port(&mut self, tags: Option<PipelinePacket>) {
        for held in &mut self.ports {
            held.extend(tags.as_ref().map(PipelinePacket::share));
        }
    }

    pub(crate) async fn send(
        &mut self,
        port: usize,
        out: &mut dyn MultiOutputSink,
    ) -> Result<(), G2gError> {
        for tags in self.ports[port].drain(..) {
            out.push_to(port, tags).await?;
        }
        Ok(())
    }
}

pub(crate) async fn send_held(
    held: &mut Vec<PipelinePacket>,
    out: &mut dyn OutputSink,
) -> Result<(), G2gError> {
    for tags in held.drain(..) {
        out.push(tags).await?;
    }
    Ok(())
}

// for an element that sends on one of its inputs at a time: gst sends an input's sticky SEGMENT and TAG events again when it becomes the active one
#[derive(Debug)]
pub(crate) struct SwitchedStickyPackets {
    segments: Vec<Segment>,
    tags: Vec<StreamTags>,
    // the input whose tags downstream has
    sent_input: usize,
}

impl SwitchedStickyPackets {
    pub(crate) fn new(inputs: usize, active: usize) -> Self {
        Self {
            segments: alloc::vec![Segment::new(); inputs],
            tags: alloc::vec![StreamTags::default(); inputs],
            sent_input: active,
        }
    }

    pub(crate) fn note(&mut self, input: usize, packet: &PipelinePacket) {
        match packet {
            PipelinePacket::Tags { tags, scope } => self.tags[input].note(tags, *scope),
            PipelinePacket::Segment(segment) => self.segments[input] = *segment,
            _ => {}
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
        if self.segments.iter().any(|known| *known != Segment::new()) {
            out.push(PipelinePacket::Segment(self.segments[active]))
                .await?;
        }
        for packet in self.tags[active].packets() {
            out.push(packet).await?;
        }
        Ok(())
    }
}
