// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-decode"))]

use core::future::{ready, Ready};
use std::sync::{Arc, Mutex};

use g2g_core::runtime::{run_graph, GraphNode};
use g2g_core::{
    AsyncElement, BitstreamAlignment, Caps, CapsConstraint, Colorimetry, ConfigureOutcome, Dim,
    G2gError, Graph, OutputSink, PipelineClock, PipelinePacket, PixelAspect, Rate, VideoCodec,
};
use g2g_plugins::filesrc::FileSrc;
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::mfdecode::MfDecode;

struct NullClock;
impl PipelineClock for NullClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// the colorimetry in effect at each decoded picture
#[derive(Clone, Default)]
struct PictureColorimetry {
    current: Option<Colorimetry>,
    pictures: Arc<Mutex<Vec<Option<Colorimetry>>>>,
}

impl AsyncElement for PictureColorimetry {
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
        match packet {
            PipelinePacket::CapsChanged(Caps::RawVideo { colorimetry, .. }) => {
                self.current = Some(colorimetry);
            }
            PipelinePacket::DataFrame(_) => self.pictures.lock().unwrap().push(self.current),
            _ => {}
        }
        ready(Ok(()))
    }
}

async fn assert_decoded_colorimetry(clip: &str, expected: Colorimetry) {
    let path = format!("{}/tests/fixtures/{clip}", env!("CARGO_MANIFEST_DIR"));
    let bitstream_caps = Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(640),
        height: Dim::Fixed(480),
        framerate: Rate::Fixed(30 << 16),
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    };
    let sink = PictureColorimetry::default();
    let mut graph: Graph<GraphNode> = Graph::new();
    let source = graph.add_source(GraphNode::source(FileSrc::new(path, bitstream_caps)));
    let parse = graph.add_transform(GraphNode::element(H264Parse::new()));
    let decode = graph.add_transform(GraphNode::element(MfDecode::new()));
    let record = graph.add_sink(GraphNode::element(sink.clone()));
    graph.link(source, parse).unwrap();
    graph.link(parse, decode).unwrap();
    graph.link(decode, record).unwrap();
    run_graph(graph, &NullClock, 4).await.unwrap();

    let pictures = sink.pictures.lock().unwrap();
    assert!(!pictures.is_empty());
    assert!(
        pictures.iter().all(|picture| *picture == Some(expected)),
        "{clip}: {pictures:?}"
    );
}

#[tokio::test]
async fn decoded_pictures_have_the_colorimetry_of_the_stream() {
    assert_decoded_colorimetry("h264_640x480_bt709.h264", Colorimetry::BT709).await;
    assert_decoded_colorimetry("h264_640x480.h264", Colorimetry::UNKNOWN).await;
}
