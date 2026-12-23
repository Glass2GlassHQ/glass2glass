// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "runtime"))]

use core::future::Future;
use core::pin::Pin;
use std::sync::{Arc, Mutex};

use g2g_core::frame::Frame;
use g2g_core::memory::MemoryDomainKind;
use g2g_core::runtime::{block_on, run_graph, GraphNode, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, ConfigureOutcome, FrameTiming, G2gError, Graph, OutputSink, PipelineClock,
    PipelinePacket, Router, Tag, TagList, TagScope, TextFormat,
};

const CAPS: Caps = Caps::Text {
    format: TextFormat::Utf8,
};

struct NullClock;
impl PipelineClock for NullClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn frame(sequence: u64) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        vec![sequence as u8],
        FrameTiming::default(),
        sequence,
    ))
}

fn title(text: &str) -> TagList {
    [Tag::Title(text.into())].into_iter().collect()
}

struct TaggedSource;

impl SourceLoop for TaggedSource {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = core::future::Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        core::future::ready(Ok(CAPS))
    }

    fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let album = PipelinePacket::Tags {
                tags: title("album"),
                scope: TagScope::Global,
            };
            let song = PipelinePacket::Tags {
                tags: title("song"),
                scope: TagScope::Stream,
            };
            for packet in [album, frame(0), song, frame(1), PipelinePacket::Eos] {
                out.push(packet).await?;
            }
            Ok(2)
        })
    }
}

#[derive(Debug, PartialEq, Clone)]
enum Received {
    Frame(u64),
    Tags(TagList, TagScope),
}

#[derive(Default)]
struct RecordingSink {
    received: Arc<Mutex<Vec<Received>>>,
}

impl AsyncElement for RecordingSink {
    type ProcessFuture<'a> = core::future::Ready<Result<(), G2gError>>;

    fn intercept_caps(&self, upstream: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream.clone())
    }

    fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(MemoryDomainKind::System)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        match packet {
            PipelinePacket::DataFrame(frame) => self
                .received
                .lock()
                .unwrap()
                .push(Received::Frame(frame.sequence)),
            PipelinePacket::Tags { tags, scope } => self
                .received
                .lock()
                .unwrap()
                .push(Received::Tags(tags, scope)),
            _ => {}
        }
        core::future::ready(Ok(()))
    }
}

fn everything_sent() -> Vec<Received> {
    vec![
        Received::Tags(title("album"), TagScope::Global),
        Received::Frame(0),
        Received::Tags(title("song"), TagScope::Stream),
        Received::Frame(1),
    ]
}

#[test]
fn a_tee_sends_tags_to_every_branch_between_the_same_frames() {
    let sinks = [RecordingSink::default(), RecordingSink::default()];
    let logs = sinks.each_ref().map(|sink| sink.received.clone());
    let mut graph = Graph::<GraphNode>::new();
    let source = graph.add_source(GraphNode::source(TaggedSource));
    let tee = graph.add_tee(2);
    graph.link(source, tee.input()).unwrap();
    for (port, sink) in sinks.into_iter().enumerate() {
        let node = graph.add_sink(GraphNode::element(sink));
        graph.link(tee.out(port as u8), node).unwrap();
    }
    block_on(run_graph(graph, &NullClock, 2)).unwrap();
    for log in logs {
        assert_eq!(*log.lock().unwrap(), everything_sent());
    }
}

#[test]
fn a_router_sends_tags_to_every_port() {
    let sinks = [RecordingSink::default(), RecordingSink::default()];
    let logs = sinks.each_ref().map(|sink| sink.received.clone());
    let mut graph = Graph::<GraphNode>::new();
    let source = graph.add_source(GraphNode::source(TaggedSource));
    let router = graph.add_demux(GraphNode::demux(Router::new(2)), 2);
    graph.link(source, router.input()).unwrap();
    for (port, sink) in sinks.into_iter().enumerate() {
        let node = graph.add_sink(GraphNode::element(sink));
        graph.link(router.out(port as u8), node).unwrap();
    }
    block_on(run_graph(graph, &NullClock, 2)).unwrap();
    assert_eq!(*logs[0].lock().unwrap(), everything_sent());
    let without_frames: Vec<Received> = everything_sent()
        .into_iter()
        .filter(|received| matches!(received, Received::Tags(..)))
        .collect();
    assert_eq!(*logs[1].lock().unwrap(), without_frames);
}
