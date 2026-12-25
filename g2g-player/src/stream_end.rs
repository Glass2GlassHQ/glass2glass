// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use g2g_core::caps::framerate_q16_period_ns;
use g2g_core::graph::{Graph, NodeId, NodeKind};
use g2g_core::runtime::{GraphNode, GraphNodeRef};
use g2g_core::segment::Segment;
use g2g_core::{
    AsyncElement, Caps, ConfigureOutcome, ElementMetadata, Frame, G2gError, OutputSink,
    PipelinePacket, Rate,
};
use tokio::sync::watch;

// by sink, the running time its last frame ends at, None until the stream's Eos
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct StreamEnds(Vec<Option<u64>>);

impl StreamEnds {
    pub(crate) fn running_time_ns(&self) -> Option<u64> {
        let ends: Option<Vec<u64>> = self.0.iter().copied().collect();
        ends?.into_iter().max()
    }
}

pub(crate) fn insert_end_probes(graph: &mut Graph<GraphNode>) -> watch::Receiver<StreamEnds> {
    let sinks: Vec<NodeId> = (0..graph.node_count() as u32)
        .map(NodeId)
        .filter(|&node| graph.node_kind(node) == Some(NodeKind::Sink))
        .collect();
    let ends = Arc::new(watch::Sender::new(StreamEnds(vec![None; sinks.len()])));
    for (slot, sink) in sinks.into_iter().enumerate() {
        let into_sink = graph
            .edges()
            .iter()
            .position(|edge| edge.dst.node == sink)
            .expect("parse_launch links every sink");
        graph.insert_on_edge(
            into_sink,
            GraphNodeRef::element(EndProbe {
                ends: ends.clone(),
                slot,
                caps: None,
                segment: None,
                end_ns: 0,
            }),
        );
    }
    ends.subscribe()
}

#[derive(Debug)]
struct EndProbe {
    ends: Arc<watch::Sender<StreamEnds>>,
    slot: usize,
    caps: Option<Caps>,
    segment: Option<Segment>,
    end_ns: u64,
}

fn pcm_duration_ns(caps: &Caps, bytes: usize) -> Option<u64> {
    let Caps::Audio {
        format,
        channels,
        sample_rate,
        ..
    } = caps
    else {
        return None;
    };
    let frame_bytes = format.bytes_per_sample()? * usize::from(*channels);
    let samples = bytes.checked_div(frame_bytes)? as u64;
    (samples * 1_000_000_000).checked_div(u64::from(*sample_rate))
}

fn frame_period_ns(caps: &Caps) -> Option<u64> {
    match caps.framerate() {
        Rate::Fixed(framerate_q16) => framerate_q16_period_ns(framerate_q16),
        _ => None,
    }
}

fn running_time_ns(segment: Option<&Segment>, pts_ns: u64) -> u64 {
    let Some(segment) = segment else {
        return pts_ns;
    };
    let span = segment
        .stop
        .map_or(pts_ns, |stop| pts_ns.min(stop))
        .saturating_sub(segment.start);
    segment.base + (span as f64 / segment.rate.abs()) as u64
}

impl EndProbe {
    fn passed(&mut self, frame: &Frame) {
        let Some(pts_ns) = frame.timing.pts() else {
            return;
        };
        let bytes = frame.domain.as_system_slice().map_or(0, <[u8]>::len);
        let duration_ns = self
            .caps
            .as_ref()
            .and_then(|caps| pcm_duration_ns(caps, bytes))
            .or_else(|| (frame.timing.duration_ns != 0).then_some(frame.timing.duration_ns))
            .or_else(|| self.caps.as_ref().and_then(frame_period_ns))
            .unwrap_or_default();
        let end_ns = running_time_ns(self.segment.as_ref(), pts_ns.saturating_add(duration_ns));
        self.end_ns = self.end_ns.max(end_ns);
    }

    fn report(&self, end: Option<u64>) {
        self.ends.send_if_modified(|ends| {
            let last = &mut ends.0[self.slot];
            core::mem::replace(last, end) != end
        });
    }
}

impl AsyncElement for EndProbe {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Player stream end probe",
            "Filter",
            "Reports the running time a sink's last frame ends at to the g2g-player run",
            "Aaron Boxer <boxerab@protonmail.com>",
        )
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.caps = Some(absolute_caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_domain_follows_input(&self) -> bool {
        true
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match &packet {
                PipelinePacket::CapsChanged(caps) => self.caps = Some(caps.clone()),
                PipelinePacket::Segment(segment) => self.segment = Some(*segment),
                PipelinePacket::DataFrame(frame) => self.passed(frame),
                PipelinePacket::Flush => {
                    self.end_ns = 0;
                    self.report(None);
                }
                PipelinePacket::Eos => self.report(Some(self.end_ns)),
                _ => {}
            }
            out.push(packet).await?;
            Ok(())
        })
    }
}
