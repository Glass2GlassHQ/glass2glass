// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::{ready, Ready};
use std::sync::{Arc, Mutex};

use g2g_core::runtime::{run_graph, GraphNode};
use g2g_core::{
    AsyncElement, BitstreamAlignment, Caps, CapsConstraint, Colorimetry, ConfigureOutcome, Dim,
    G2gError, Graph, OutputSink, PipelineClock, PipelinePacket, PixelAspect, Rate, VideoCodec,
};
use g2g_plugins::filesrc::FileSrc;

struct NullClock;
impl PipelineClock for NullClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Picture {
    // the one in effect when the picture arrived
    pub(crate) colorimetry: Option<Colorimetry>,
    pub(crate) bytes: Vec<u8>,
}

#[derive(Clone, Default)]
struct PictureSink {
    colorimetry: Option<Colorimetry>,
    pictures: Arc<Mutex<Vec<Picture>>>,
}

impl AsyncElement for PictureSink {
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
                self.colorimetry = Some(colorimetry);
            }
            PipelinePacket::DataFrame(frame) => {
                let bytes = frame.domain.as_system_slice().unwrap().to_vec();
                self.pictures.lock().unwrap().push(Picture {
                    colorimetry: self.colorimetry,
                    bytes,
                });
            }
            _ => {}
        }
        ready(Ok(()))
    }
}

// runs an H.264 fixture through `elements`, a parser first and a decoder last
pub(crate) async fn decoded_pictures(
    clip: &str,
    (width, height): (u32, u32),
    elements: Vec<GraphNode>,
) -> Vec<Picture> {
    let path = format!("{}/tests/fixtures/{clip}", env!("CARGO_MANIFEST_DIR"));
    let bitstream_caps = Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Fixed(30 << 16),
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    };
    let sink = PictureSink::default();
    let mut graph: Graph<GraphNode> = Graph::new();
    let source = graph.add_source(GraphNode::source(FileSrc::new(path, bitstream_caps)));
    let elements: Vec<_> = elements
        .into_iter()
        .map(|element| graph.add_transform(element))
        .collect();
    graph.link(source, elements[0]).unwrap();
    for pair in elements.windows(2) {
        graph.link(pair[0], pair[1]).unwrap();
    }
    let record = graph.add_sink(GraphNode::element(sink.clone()));
    graph.link(elements[elements.len() - 1], record).unwrap();
    run_graph(graph, &NullClock, 4).await.unwrap();
    let pictures = sink.pictures.lock().unwrap();
    assert!(!pictures.is_empty());
    pictures.clone()
}

pub(crate) async fn assert_decoded_colorimetry(
    clip: &str,
    size: (u32, u32),
    elements: Vec<GraphNode>,
    expected: Colorimetry,
) {
    for picture in decoded_pictures(clip, size, elements).await {
        assert_eq!(picture.colorimetry, Some(expected), "{clip}");
        assert!(!picture.bytes.is_empty());
    }
}
