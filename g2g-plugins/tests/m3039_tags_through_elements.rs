// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::task::{Context, Poll};

use g2g_core::{
    G2gError, MultiInputElement, MultiOutputElement, MultiOutputSink, OutputSink, PipelinePacket,
    PropValue, PushOutcome, Tag, TagList, TagScope,
};
use g2g_plugins::registry::default_registry;

#[path = "common/registered_elements.rs"]
mod registered_elements;
use registered_elements::{candidate_caps, registered_transforms, takes};

fn title(text: &str) -> PipelinePacket {
    PipelinePacket::Tags {
        tags: [Tag::Title(text.into())].into_iter().collect(),
        scope: TagScope::Stream,
    }
}

#[derive(Default)]
struct TagSink {
    received: Vec<(usize, TagList)>,
}

impl TagSink {
    fn take(&mut self, port: usize, packet: &mut Option<PipelinePacket>) {
        if let Some(PipelinePacket::Tags { tags, .. }) = packet.take() {
            self.received.push((port, tags));
        }
    }
}

impl OutputSink for TagSink {
    fn poll_push(
        &mut self,
        _: &mut Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        self.take(0, packet);
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

struct TwoPorts(TagSink);

impl MultiOutputSink for TwoPorts {
    fn poll_push_to(
        &mut self,
        _: &mut Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        self.0.take(port, packet);
        Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        2
    }
}

// these write the tags into the bytes they send, or start a stream of their own
const TAG_CONSUMERS: &[&str] = &["id3v2mux", "apev2mux"];

#[tokio::test]
async fn no_registered_transform_drops_tags() {
    let registry = default_registry();
    let mut checked = 0;
    let mut dropping = Vec::new();
    for name in registered_transforms(&registry) {
        if TAG_CONSUMERS.contains(&name) {
            continue;
        }
        let mut element = registry.make_element(name).expect("a registered element");
        if !candidate_caps()
            .iter()
            .any(|caps| takes(element.as_mut(), caps))
        {
            continue;
        }
        let mut sink = TagSink::default();
        match element.process(title("song"), &mut sink).await {
            Err(G2gError::NotConfigured) => continue,
            outcome => outcome.unwrap_or_else(|error| panic!("{name}: {error:?}")),
        }
        checked += 1;
        if sink.received.is_empty() {
            dropping.push(name);
        }
    }
    assert!(dropping.is_empty(), "{dropping:?} dropped the tags");
    assert!(checked > 100, "only {checked} elements were checked");
}

async fn ports_with_tags(mut element: impl MultiOutputElement) -> Vec<usize> {
    let mut sink = TwoPorts(TagSink::default());
    element.process(title("song"), &mut sink).await.unwrap();
    sink.0.received.iter().map(|(port, _)| *port).collect()
}

#[tokio::test]
async fn fan_out_elements_send_tags_to_every_port() {
    use g2g_plugins::mkvdemux::{MkvDemuxN, MkvStream};
    use g2g_plugins::tsdemux::{TsDemuxN, TsStream};
    let elements = [
        (
            "mkvdemux",
            ports_with_tags(MkvDemuxN::new(vec![MkvStream::H264, MkvStream::Aac])).await,
        ),
        (
            "tsdemux",
            ports_with_tags(TsDemuxN::new(vec![TsStream::H264, TsStream::Aac])).await,
        ),
        (
            "outputselector",
            ports_with_tags(g2g_plugins::outputselector::OutputSelector::new(2)).await,
        ),
        (
            "roundrobin",
            ports_with_tags(g2g_plugins::roundrobin::RoundRobin::new(2)).await,
        ),
    ];
    for (name, ports) in elements {
        assert_eq!(ports, [0, 1], "{name}");
    }
}

#[tokio::test]
async fn an_input_selector_sends_the_tags_of_the_input_it_switches_to() {
    let mut selector = g2g_plugins::inputselector::InputSelector::new(2);
    let mut sink = TagSink::default();
    selector
        .process(0, title("first"), &mut sink)
        .await
        .unwrap();
    selector
        .process(1, title("second"), &mut sink)
        .await
        .unwrap();
    let titles = |sink: &TagSink| -> Vec<String> {
        sink.received
            .iter()
            .map(|(_, tags)| tags.tags()[0].value_string().into_owned())
            .collect()
    };
    assert_eq!(titles(&sink), ["first"]);
    selector
        .set_property("active-pad", PropValue::Uint(1))
        .unwrap();
    for _ in 0..2 {
        selector
            .process(1, PipelinePacket::Flush, &mut sink)
            .await
            .unwrap();
    }
    assert_eq!(titles(&sink), ["first", "second"]);
}
