// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use core::future::{ready, Future, Ready};
use core::pin::Pin;

use g2g_core::frame::Frame;
use g2g_core::runtime::{run_aggregator_dynamic, run_muxer_sink_dynamic, SourceLoop};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, ConfigureOutcome, Dim, FrameTiming,
    G2gError, MultiInputElement, OutputSink, PipelinePacket, Rate, RawVideoFormat,
};

const LINK_CAPACITY: usize = 4;

fn caps(width: u32) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(width),
        height: Dim::Fixed(16),
        framerate: Rate::Fixed(25 << 16),
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

const PLACEHOLDER_WIDTH: u32 = 16;
const STREAM_WIDTH: u32 = 320;

fn merged_caps() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::Matroska,
    }
}

struct RefiningSource;

impl SourceLoop for RefiningSource {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(caps(PLACEHOLDER_WIDTH)))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            out.push(PipelinePacket::CapsChanged(caps(STREAM_WIDTH)))
                .await?;
            let frame = Frame::from_system_bytes(vec![0; 4], FrameTiming::default(), 0);
            out.push(PipelinePacket::DataFrame(frame)).await?;
            out.push(PipelinePacket::Eos).await?;
            Ok(1)
        })
    }
}

#[derive(Default)]
struct RecordingMuxer {
    configured: Option<Caps>,
    caps_at_the_frame: Option<Caps>,
}

impl MultiInputElement for RecordingMuxer {
    type ProcessFuture<'a> = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>;

    fn input_count(&self) -> usize {
        1
    }

    fn intercept_caps(&self, _input: usize, caps: &Caps) -> Result<Caps, G2gError> {
        Ok(caps.clone())
    }

    fn configure_pipeline(
        &mut self,
        _input: usize,
        caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        self.configured = Some(caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(merged_caps())
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn process<'a>(
        &'a mut self,
        _input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if matches!(packet, PipelinePacket::DataFrame(_)) {
                self.caps_at_the_frame = self.configured.clone();
            }
            if !matches!(packet, PipelinePacket::Eos) {
                out.push(packet).await?;
            }
            Ok(())
        })
    }
}

#[derive(Default)]
struct CapsSink {
    configured: Vec<Caps>,
}

impl AsyncElement for CapsSink {
    type ProcessFuture<'a> = Ready<Result<(), G2gError>>;

    fn intercept_caps(&self, caps: &Caps) -> Result<Caps, G2gError> {
        Ok(caps.clone())
    }

    fn configure_pipeline(&mut self, caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured.push(caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        _packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        ready(Ok(()))
    }
}

#[tokio::test]
async fn a_dynamic_muxer_is_configured_for_the_caps_its_input_refines_to() {
    let (mut muxer, mut sink) = (RecordingMuxer::default(), CapsSink::default());
    let (handle, run) = run_muxer_sink_dynamic(&mut muxer, &mut sink, LINK_CAPACITY);
    handle.add_input(Box::new(RefiningSource)).unwrap();
    drop(handle);
    run.await.expect("the run succeeds");
    assert_eq!(muxer.caps_at_the_frame, Some(caps(STREAM_WIDTH)));
    assert_eq!(sink.configured, [merged_caps()]);
}

#[tokio::test]
async fn a_dynamic_aggregator_is_configured_for_the_caps_its_input_refines_to() {
    let mut aggregator = RecordingMuxer::default();
    let (handle, run) = run_aggregator_dynamic(&mut aggregator, LINK_CAPACITY);
    handle.add_input(Box::new(RefiningSource)).unwrap();
    drop(handle);
    run.await.expect("the run succeeds");
    assert_eq!(aggregator.caps_at_the_frame, Some(caps(STREAM_WIDTH)));
}
