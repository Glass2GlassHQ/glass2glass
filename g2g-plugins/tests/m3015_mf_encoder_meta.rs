// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-encode", feature = "metadata"))]

use core::future::{ready, Future, Ready};
use core::pin::Pin;
use std::sync::{Arc, Mutex};

use g2g_core::meta::{AnalyticsMeta, CaptionMeta, Hdr10PlusMeta};
use g2g_core::runtime::{run_graph, GraphNode, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, Colorimetry, ConfigureOutcome, Dim, Frame, FrameTiming,
    G2gError, Graph, Interlace, OutputSink, PipelineClock, PipelinePacket, PixelAspect, Rate,
    RawVideoFormat, VideoCodec,
};
use g2g_plugins::cea::{extract_cc_data, CcTriple};
use g2g_plugins::codecccinserter::{H264CcInserter, H265CcInserter};
use g2g_plugins::mfencode::MfEncode;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
// shorter than a hardware encode, so a frame comes out while a later one goes in
const FRAMES_PER_SECOND: u32 = 1000;
const FRAME_DURATION_NS: u64 = 1_000_000;
const FRAMES: u64 = 12;
const CAPTIONED_FRAMES: [u64; 2] = [3, FRAMES - 1];
const HDR10_PLUS_FRAME: u64 = 6;
const HDR10_PLUS_PAYLOAD: [u8; 4] = [0, 0x3c, 0, 1];
const CAPTION: CcTriple = CcTriple {
    cc_type: 0,
    b0: 0xc8,
    b1: 0xc5,
};

struct NullClock;
impl PipelineClock for NullClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn nv12_caps() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Nv12,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed(FRAMES_PER_SECOND << 16),
        interlace: Interlace::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

struct DescribedPictures;

impl SourceLoop for DescribedPictures {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(nv12_caps()))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            for index in 0..FRAMES {
                let bytes = u64::from(WIDTH * HEIGHT * 3 / 2);
                let mut frame = Frame::from_system_bytes(
                    (0..bytes).map(|i| (i + index * 8) as u8).collect(),
                    FrameTiming {
                        pts_ns: index * FRAME_DURATION_NS,
                        duration_ns: FRAME_DURATION_NS,
                        ..FrameTiming::default()
                    },
                    index,
                );
                frame.meta.attach(AnalyticsMeta::new());
                if CAPTIONED_FRAMES.contains(&index) {
                    let mut captions = CaptionMeta::new();
                    captions.push(CAPTION.into());
                    frame.meta.attach(captions);
                }
                if index == HDR10_PLUS_FRAME {
                    let data = HDR10_PLUS_PAYLOAD.to_vec();
                    frame.meta.attach(Hdr10PlusMeta { data });
                }
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(FRAMES)
        })
    }
}

#[derive(Clone, Default)]
struct EncodedFrames(Arc<Mutex<Vec<Frame>>>);

impl AsyncElement for EncodedFrames {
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
        if let PipelinePacket::DataFrame(frame) = packet {
            self.0.lock().unwrap().push(frame);
        }
        ready(Ok(()))
    }
}

async fn check_encoder(new_encoder: fn() -> MfEncode) {
    let codec = new_encoder().codec();
    if let Err(G2gError::Hardware(_)) = new_encoder().configure_pipeline(&nv12_caps()) {
        eprintln!("skipping: no usable {codec:?} encoder MFT on this host");
        return;
    }
    let encoded = EncodedFrames::default();
    let mut graph: Graph<GraphNode> = Graph::new();
    let source = graph.add_source(GraphNode::source(DescribedPictures));
    let encode = graph.add_transform(GraphNode::element(new_encoder()));
    let inserter = match codec {
        VideoCodec::H265 => GraphNode::element(H265CcInserter::new()),
        _ => GraphNode::element(H264CcInserter::new()),
    };
    let insert = graph.add_transform(inserter);
    let sink = graph.add_sink(GraphNode::element(encoded.clone()));
    graph.link(source, encode).unwrap();
    graph.link(encode, insert).unwrap();
    graph.link(insert, sink).unwrap();
    run_graph(graph, &NullClock, 4)
        .await
        .expect("the graph runs");

    let encoded = encoded.0.lock().unwrap();
    let frames_with = |has: &dyn Fn(&Frame) -> bool| -> Vec<u64> {
        encoded
            .iter()
            .filter(|frame| has(frame))
            .map(|frame| frame.timing.pts_ns / FRAME_DURATION_NS)
            .collect()
    };
    assert_eq!(encoded.len() as u64, FRAMES);
    assert_eq!(
        frames_with(&|frame| {
            let access_unit = frame.domain.as_system_slice().unwrap();
            extract_cc_data(access_unit, codec).contains(&CAPTION)
        }),
        CAPTIONED_FRAMES
    );
    assert_eq!(
        frames_with(&|frame| frame.meta.get::<Hdr10PlusMeta>().is_some()),
        [HDR10_PLUS_FRAME]
    );
    assert_eq!(
        frames_with(&|frame| frame.meta.get::<AnalyticsMeta>().is_some()),
        [0u64; 0]
    );
}

#[tokio::test]
async fn the_software_encoder_keeps_captions_on_their_picture() {
    check_encoder(MfEncode::new).await;
}

#[tokio::test]
async fn a_hardware_encoder_keeps_captions_on_their_picture() {
    check_encoder(|| MfEncode::new().with_hardware()).await;
}

#[tokio::test]
async fn an_h265_encoder_keeps_captions_on_their_picture() {
    check_encoder(|| MfEncode::new().with_codec(VideoCodec::H265)).await;
}
