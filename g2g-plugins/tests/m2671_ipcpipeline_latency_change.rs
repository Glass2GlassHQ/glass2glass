// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(unix, feature = "ipcpipeline"))]

use core::future::Future;
use core::pin::Pin;
use std::os::fd::{IntoRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Notify;

use g2g_core::memory::{MemoryDomain, SystemSlice};
use g2g_core::query::LatencyReport;
use g2g_core::runtime::{GraphNode, RunBuilder, SourceLoop, StateController};
use g2g_core::{
    AsyncElement, Caps, Colorimetry, ConfigureOutcome, Dim, Frame, FrameTiming, G2gError, Graph,
    Interlace, OutputSink, PipelinePacket, PipelineState, PixelAspect, Rate, RawVideoFormat,
};
use g2g_plugins::clock::WallClock;
use g2g_plugins::ipcpipelinesink::IpcPipelineSink;
use g2g_plugins::ipcpipelinesrc::IpcPipelineSrc;

const FRAME_COUNT: u64 = 8;
const FRAME_PERIOD_NS: u64 = 33_000_000;
const SIDE: u32 = 4;
const LINK_CAPACITY: usize = 4;
const RUN_TIMEOUT: Duration = Duration::from_secs(10);
const STARTING_LATENCY: LatencyReport = LatencyReport::live(5_000_000, Some(5_000_000));
const CHANGED_LATENCY: LatencyReport = LatencyReport::live(40_000_000, Some(40_000_000));

fn caps() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(SIDE),
        height: Dim::Fixed(SIDE),
        framerate: Rate::Fixed(30 << 16),
        interlace: Interlace::Progressive,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::SQUARE,
    }
}

fn frame(sequence: u64) -> PipelinePacket {
    let bytes = vec![0u8; (SIDE * SIDE * 4) as usize].into_boxed_slice();
    PipelinePacket::DataFrame(Frame::new(
        MemoryDomain::System(SystemSlice::from_boxed(bytes)),
        FrameTiming {
            pts_ns: sequence * FRAME_PERIOD_NS,
            ..FrameTiming::default()
        },
        sequence,
    ))
}

struct LatencyChangingSource {
    parent_received_a_frame: Arc<Notify>,
}

impl SourceLoop for LatencyChangingSource {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;
    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        core::future::ready(Ok(caps()))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn latency(&self) -> LatencyReport {
        STARTING_LATENCY
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            out.push(frame(0)).await?;
            // the first frame crossed with the starting latency, so the change has to cross on its own
            self.parent_received_a_frame.notified().await;
            out.latency_changed(CHANGED_LATENCY);
            for sequence in 1..FRAME_COUNT {
                out.push(frame(sequence)).await?;
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(FRAME_COUNT)
        })
    }
}

struct FirstFrameSignal {
    first_frame_arrived: Arc<Notify>,
}

impl AsyncElement for FirstFrameSignal {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream.clone())
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if matches!(packet, PipelinePacket::DataFrame(_)) {
                self.first_frame_arrived.notify_one();
            }
            Ok(())
        })
    }
}

fn socket_pair() -> (RawFd, RawFd) {
    let (ours, theirs) = UnixStream::pair().expect("socketpair");
    (ours.into_raw_fd(), theirs.into_raw_fd())
}

#[tokio::test]
async fn a_latency_change_in_the_child_reaches_the_parent_mid_run() {
    let (parent_fd, child_fd) = socket_pair();
    let mut child = Graph::new();
    let first_frame_arrived = Arc::new(Notify::new());
    let source = child.add_source(GraphNode::source(LatencyChangingSource {
        parent_received_a_frame: Arc::clone(&first_frame_arrived),
    }));
    let sink = child.add_sink(GraphNode::element(IpcPipelineSink::new(child_fd, child_fd)));
    child.link(source, sink).unwrap();
    let mut parent = Graph::new();
    let source = parent.add_source(GraphNode::source(IpcPipelineSrc::new(parent_fd, parent_fd)));
    let sink = parent.add_sink(GraphNode::element(FirstFrameSignal {
        first_frame_arrived,
    }));
    parent.link(source, sink).unwrap();
    let clock = WallClock::new();
    let child_state = StateController::externally_driven(PipelineState::Ready);

    let (parent_run, child_run) = tokio::time::timeout(RUN_TIMEOUT, async {
        tokio::join!(
            RunBuilder::new(parent, &clock, LINK_CAPACITY).run(),
            RunBuilder::new(child, &clock, LINK_CAPACITY)
                .with_state(&child_state)
                .run()
        )
    })
    .await
    .expect("both runs finish");

    child_run.expect("child run");
    let parent_run = parent_run.expect("parent run");
    assert_eq!(parent_run.frames_consumed, FRAME_COUNT);
    assert_eq!(parent_run.latency, CHANGED_LATENCY);
}
