// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // not every test file uses every item here

use std::future::Future;
use std::ops::Range;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::runtime::{run_graph, GraphNode, GraphNodeRef, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, ConfigureOutcome, Dim, G2gError, Graph, OutputSink, PipelineClock,
    PipelinePacket, PixelAspect, Rate, RawVideoFormat, TextFormat,
};
use g2g_plugins::textoverlay::TextOverlayN;

pub(crate) const WIDTH: u32 = 64;
pub(crate) const HEIGHT: u32 = 48;
pub(crate) const LIT_CHANNEL: u8 = 200;
pub(crate) const LINK_CAPACITY: usize = 4;
pub(crate) const SECOND_NS: u64 = 1_000_000_000;
pub(crate) const PICTURE_NS: u64 = SECOND_NS / 5;

pub(crate) struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

pub(crate) fn rgba() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed(5 << 16),
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

pub(crate) fn black_picture(pts_ns: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        duration_ns: PICTURE_NS,
        ..FrameTiming::default()
    };
    let black = vec![0; (WIDTH * HEIGHT * 4) as usize];
    PipelinePacket::DataFrame(Frame::from_system_bytes(black, timing, 0))
}

pub(crate) fn at(picture: usize) -> u64 {
    picture as u64 * PICTURE_NS
}

pub(crate) fn cue(pictures: Range<usize>) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: at(pictures.start),
        duration_ns: at(pictures.len()),
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(b"CUE".to_vec(), timing, 0))
}

pub(crate) fn has_text(frame: &Frame) -> bool {
    let pixels = frame.domain.as_system_slice().unwrap();
    pixels.iter().any(|channel| *channel > LIT_CHANNEL)
}

// sends one packet after another, each once the given number of pictures has been shown
struct Scripted {
    caps: Caps,
    packets: Vec<(usize, PipelinePacket)>,
    shown: Arc<Mutex<Vec<bool>>>,
}

impl SourceLoop for Scripted {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = core::future::Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        core::future::ready(Ok(self.caps.clone()))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let packets = std::mem::take(&mut self.packets);
            let sent = packets.len() as u64;
            for (pictures, packet) in packets {
                while self.shown.lock().unwrap().len() < pictures {
                    tokio::task::yield_now().await;
                }
                out.push(packet).await?;
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(sent)
        })
    }
}

struct LitPictures(Arc<Mutex<Vec<bool>>>);

impl AsyncElement for LitPictures {
    type ProcessFuture<'a> = core::future::Ready<Result<(), G2gError>>;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        if let PipelinePacket::DataFrame(frame) = packet {
            self.0.lock().unwrap().push(has_text(&frame));
        }
        core::future::ready(Ok(()))
    }
}

// whether each picture of `video` has text on it behind a `TextOverlayN`. A packet goes out once
// the number of pictures next to it has been shown.
pub(crate) async fn overlay(
    video: Vec<(usize, PipelinePacket)>,
    text: Vec<(usize, PipelinePacket)>,
) -> Vec<bool> {
    overlay_by(&ZeroClock, video, text).await
}

pub(crate) async fn overlay_by(
    clock: &impl PipelineClock,
    video: Vec<(usize, PipelinePacket)>,
    text: Vec<(usize, PipelinePacket)>,
) -> Vec<bool> {
    let shown = Arc::new(Mutex::new(Vec::new()));
    let scripted = |caps: Caps, packets: Vec<(usize, PipelinePacket)>| {
        GraphNodeRef::Source(Box::new(Scripted {
            caps,
            packets,
            shown: shown.clone(),
        }))
    };
    let utf8 = Caps::Text {
        format: TextFormat::Utf8,
    };
    let mut graph: Graph<GraphNode> = Graph::new();
    let video = graph.add_source(scripted(rgba(), video));
    let text = graph.add_source(scripted(utf8, text));
    let overlay = graph.add_muxer(GraphNodeRef::muxer(TextOverlayN::new()), 2);
    let screen = graph.add_sink(GraphNodeRef::element(LitPictures(shown.clone())));
    graph.link(video, overlay.input(0)).unwrap();
    graph.link(text, overlay.input(1)).unwrap();
    graph.link(overlay.output(), screen).unwrap();
    run_graph(graph, clock, LINK_CAPACITY).await.unwrap();
    let shown = shown.lock().unwrap();
    shown.clone()
}
