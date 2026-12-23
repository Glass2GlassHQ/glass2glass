// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::{ready, Ready};

use g2g_core::element::BoxFuture;
use g2g_core::runtime::{run_source_transform_sink, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, ConfigureOutcome, G2gError, OutputSink, PipelineClock, PipelinePacket,
};

use crate::collect_sink::CollectSink;

#[derive(Debug)]
struct ScriptedSource {
    caps: Caps,
    packets: Vec<PipelinePacket>,
}

impl SourceLoop for ScriptedSource {
    type RunFuture<'a> = BoxFuture<'a, Result<u64, G2gError>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(self.caps.clone()))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let packets = core::mem::take(&mut self.packets);
            let count = packets.len() as u64;
            for packet in packets {
                out.push(packet).await?;
            }
            Ok(count)
        })
    }
}

const LINK_CAPACITY: usize = 4;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// what an element sends in a running graph
pub(crate) async fn sent_in_a_graph(
    mut element: impl AsyncElement,
    caps: &Caps,
    packets: Vec<PipelinePacket>,
) -> Vec<PipelinePacket> {
    let caps = caps.clone();
    let mut source = ScriptedSource { caps, packets };
    let mut sink = CollectSink::default();
    run_source_transform_sink(
        &mut source,
        &mut element,
        &mut sink,
        &ZeroClock,
        LINK_CAPACITY,
    )
    .await
    .unwrap();
    sink.packets
}
