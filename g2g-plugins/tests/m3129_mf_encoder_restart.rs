// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-encode"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use core::future::{ready, Future, Ready};
use core::pin::Pin;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use g2g_core::runtime::{run_graph, GraphNode, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, Colorimetry, ConfigureOutcome, Dim, Frame, FrameTiming,
    G2gError, Graph, Interlace, OutputSink, PipelineClock, PipelinePacket, PixelAspect, Rate,
    RawVideoFormat, VideoCodec,
};
use g2g_plugins::mfencode::MfEncode;

type Size = (u32, u32);

// shorter than a hardware encode, so the encoder still has pictures when the stream breaks
const FAST: u32 = 1000;
const FRAME_DURATION_NS: u64 = 1_000_000;
const FRAMES: u64 = 8;
// a blocked encoder call never returns, so the test waits for it on another thread
const HANG_TIMEOUT: Duration = Duration::from_secs(180);

#[derive(Clone, Copy)]
struct EncoderCase {
    new_encoder: fn() -> MfEncode,
    first: Size,
    second: Size,
    frames_per_second: u32,
}

const FULL_HD: Size = (1920, 1080);
const HD: Size = (1280, 720);

const ENCODERS: [EncoderCase; 3] = [
    EncoderCase {
        new_encoder: MfEncode::new,
        first: (320, 240),
        second: (160, 120),
        // the software encoder refuses higher rates
        frames_per_second: 30,
    },
    EncoderCase {
        new_encoder: || MfEncode::new().with_hardware(),
        first: FULL_HD,
        second: HD,
        frames_per_second: FAST,
    },
    EncoderCase {
        new_encoder: || MfEncode::new().with_codec(VideoCodec::H265),
        first: FULL_HD,
        second: HD,
        frames_per_second: FAST,
    },
];

fn nv12_caps((width, height): Size, frames_per_second: u32) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Nv12,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Fixed(frames_per_second << 16),
        interlace: Interlace::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

fn pictures((width, height): Size, first: u64) -> impl Iterator<Item = PipelinePacket> {
    let bytes = width * height * 3 / 2;
    (first..first + FRAMES).map(move |index| {
        let pixels = (0..bytes).map(|i| (i + index as u32 * 8) as u8).collect();
        let timing = FrameTiming {
            pts_ns: index * FRAME_DURATION_NS,
            duration_ns: FRAME_DURATION_NS,
            ..FrameTiming::default()
        };
        PipelinePacket::DataFrame(Frame::from_system_bytes(pixels, timing, index))
    })
}

fn within_the_timeout<R: Send + 'static>(run: impl FnOnce() -> R + Send + 'static) -> R {
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || done.send(run()));
    finished
        .recv_timeout(HANG_TIMEOUT)
        .expect("the encoder returns")
}

fn block_on<F: Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(future)
}

fn exists(case: EncoderCase) -> bool {
    let mut encoder = (case.new_encoder)();
    let configured = encoder.configure_pipeline(&nv12_caps(case.first, case.frames_per_second));
    if let Err(error) = &configured {
        eprintln!(
            "skipping: no usable {:?} encoder MFT, {error:?}",
            encoder.codec()
        );
    }
    configured.is_ok()
}

fn encoded(packets: &[PipelinePacket]) -> Vec<(u64, bool)> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some((
                frame.timing.pts_ns / FRAME_DURATION_NS,
                frame.timing.keyframe,
            )),
            _ => None,
        })
        .collect()
}

// what comes out after `restart` when a second run of pictures follows it
fn encoded_after(case: EncoderCase, restart: PipelinePacket) -> Vec<(u64, bool)> {
    let mut encoder = (case.new_encoder)();
    let mut sink = CollectSink::default();
    encoder
        .configure_pipeline(&nv12_caps(case.first, case.frames_per_second))
        .unwrap();
    block_on(async {
        for packet in pictures(case.first, 0).chain([restart]) {
            encoder.process(packet, &mut sink).await.unwrap();
        }
        let before = encoded(&sink.packets).len();
        for packet in pictures(case.first, 0).chain([PipelinePacket::Eos]) {
            encoder.process(packet, &mut sink).await.unwrap();
        }
        encoded(&sink.packets).split_off(before)
    })
}

fn assert_encodes_again_after(restart: fn() -> PipelinePacket) {
    for case in ENCODERS {
        if !exists(case) {
            continue;
        }
        let encoded = within_the_timeout(move || encoded_after(case, restart()));
        let timestamps: Vec<u64> = encoded.iter().map(|(pts, _)| *pts).collect();
        assert_eq!(timestamps, (0..FRAMES).collect::<Vec<_>>());
        assert!(encoded[0].1, "a stream that starts again opens on an IDR");
    }
}

#[test]
fn an_encoder_takes_pictures_after_a_flush() {
    assert_encodes_again_after(|| PipelinePacket::Flush);
}

#[test]
fn an_encoder_takes_pictures_after_the_end_of_the_stream() {
    assert_encodes_again_after(|| PipelinePacket::Eos);
}

struct NullClock;
impl PipelineClock for NullClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

struct ResizedPictures(EncoderCase);

impl SourceLoop for ResizedPictures {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(nv12_caps(self.0.first, self.0.frames_per_second)))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let EncoderCase {
                first,
                second,
                frames_per_second,
                ..
            } = self.0;
            for packet in pictures(first, 0)
                .chain([PipelinePacket::CapsChanged(nv12_caps(
                    second,
                    frames_per_second,
                ))])
                .chain(pictures(second, FRAMES))
                .chain([PipelinePacket::Eos])
            {
                out.push(packet).await?;
            }
            Ok(2 * FRAMES)
        })
    }
}

#[derive(Clone, Default)]
struct SharedSink(Arc<Mutex<Vec<PipelinePacket>>>);

impl AsyncElement for SharedSink {
    type ProcessFuture<'a> = Ready<Result<(), G2gError>>;

    fn intercept_caps(&self, caps: &Caps) -> Result<Caps, G2gError> {
        Ok(caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        self.0.lock().unwrap().push(packet);
        ready(Ok(()))
    }
}

fn encoded_across_a_new_size(case: EncoderCase) -> Vec<PipelinePacket> {
    let sink = SharedSink::default();
    let mut graph: Graph<GraphNode> = Graph::new();
    let source = graph.add_source(GraphNode::source(ResizedPictures(case)));
    let encode = graph.add_transform(GraphNode::element((case.new_encoder)()));
    let end = graph.add_sink(GraphNode::element(sink.clone()));
    graph.link(source, encode).unwrap();
    graph.link(encode, end).unwrap();
    block_on(run_graph(graph, &NullClock, 4)).unwrap();
    let packets = core::mem::take(&mut *sink.0.lock().unwrap());
    packets
}

#[test]
fn every_picture_before_a_new_size_is_encoded_at_the_old_one() {
    for case in ENCODERS {
        if !exists(case) {
            continue;
        }
        let packets = within_the_timeout(move || encoded_across_a_new_size(case));
        let timestamps: Vec<u64> = encoded(&packets).iter().map(|(pts, _)| *pts).collect();
        assert_eq!(timestamps, (0..2 * FRAMES).collect::<Vec<_>>());
        let resized = packets
            .iter()
            .position(|packet| {
                matches!(
                    packet,
                    PipelinePacket::CapsChanged(Caps::CompressedVideo { width, .. })
                        if *width == Dim::Fixed(case.second.0)
                )
            })
            .expect("the new size is announced");
        assert_eq!(encoded(&packets[..resized]).len() as u64, FRAMES);
    }
}
