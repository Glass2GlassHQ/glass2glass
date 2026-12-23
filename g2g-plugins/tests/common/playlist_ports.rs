// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::task::{Context, Poll};

use g2g_core::fanout::DynMultiOutputSource;
use g2g_core::runtime::{Registry, UriFanoutHead};
use g2g_core::{G2gError, MultiOutputSink, PipelinePacket, PushOutcome, Segment};
use g2g_plugins::uriplaylist::uri_playlist_fanout;

pub(crate) struct RecordedPort {
    // running time and presentation time of each frame
    pub(crate) frames: Vec<(i64, i64)>,
    segment: Segment,
    pub(crate) ends: usize,
}

pub(crate) struct RecordingPorts(pub(crate) Vec<RecordedPort>);

impl MultiOutputSink for RecordingPorts {
    fn poll_push_to(
        &mut self,
        _cx: &mut Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        let port = &mut self.0[port];
        match packet.take().expect("poll_push without a packet") {
            PipelinePacket::DataFrame(frame) => {
                let segment = port.segment;
                let pts = frame.timing.pts_ns as i64;
                let running = pts - segment.start as i64 + segment.base as i64;
                port.frames.push((running, pts));
            }
            PipelinePacket::Segment(segment) => port.segment = segment,
            PipelinePacket::Eos => port.ends += 1,
            _ => {}
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        self.0.len()
    }
}

pub(crate) async fn play(
    registry: &Registry,
    uris: &[String],
    iterations: u32,
) -> (RecordingPorts, Result<u64, G2gError>) {
    let fanout = uri_playlist_fanout(registry, uris, iterations).expect("the first item opens");
    let mut ports = RecordingPorts(
        fanout
            .ports
            .iter()
            .map(|_| RecordedPort {
                frames: Vec::new(),
                segment: Segment::new(),
                ends: 0,
            })
            .collect(),
    );
    let UriFanoutHead::FanoutSource { mut source, .. } = fanout.head else {
        panic!("a playlist is a source with a pad per stream");
    };
    let result = DynMultiOutputSource::run(&mut *source, &mut ports).await;
    (ports, result)
}
