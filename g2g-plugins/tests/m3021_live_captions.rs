// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::runtime::{run_graph, GraphNode, GraphNodeRef, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, G2gError, Graph,
    OutputSink, PipelineClock, PipelinePacket, PixelAspect, Rate, RawVideoFormat, VideoCodec,
};
use g2g_plugins::ccextract::CcExtract;
use g2g_plugins::cea::{build_cc_sei, Cc708Enc, CcSource, CcTriple, CEA608_FIELD_1};
use g2g_plugins::subparse::{Cue, CueSettings};
use g2g_plugins::textoverlay::TextOverlayN;

use collect_sink::CollectSink;

const PICTURE_NS: u64 = 40_000_000;
const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const LIT_CHANNEL: u8 = 200;
const LINK_CAPACITY: usize = 4;
const PICTURE_WAIT: Duration = Duration::from_secs(5);

const RESUME_CAPTION_LOADING: [u8; 2] = [0x14, 0x20];
const ROLL_UP_2: [u8; 2] = [0x14, 0x25];
const RESUME_DIRECT_CAPTIONING: [u8; 2] = [0x14, 0x29];
const ERASE_DISPLAYED_MEMORY: [u8; 2] = [0x14, 0x2C];
const CARRIAGE_RETURN: [u8; 2] = [0x14, 0x2D];
const END_OF_CAPTION: [u8; 2] = [0x14, 0x2F];
const BOTTOM_ROW: [u8; 2] = [0x14, 0x70];
const PADDING: [u8; 2] = [0, 0];

// the byte pair each picture carries, and the text on screen from that picture on
const POP_ON: &[([u8; 2], &str)] = &[
    (RESUME_CAPTION_LOADING, ""),
    (BOTTOM_ROW, ""),
    (*b"HI", ""),
    (END_OF_CAPTION, "HI"),
    (PADDING, "HI"),
    (RESUME_CAPTION_LOADING, "HI"),
    (*b"YO", "HI"),
    (END_OF_CAPTION, "YO"),
    (PADDING, "YO"),
    (ERASE_DISPLAYED_MEMORY, ""),
    (PADDING, ""),
];
const ROLL_UP: &[([u8; 2], &str)] = &[
    (ROLL_UP_2, ""),
    (*b"HI", "HI"),
    (CARRIAGE_RETURN, "HI"),
    (*b"YO", "HI\nYO"),
    (CARRIAGE_RETURN, "YO"),
    (ERASE_DISPLAYED_MEMORY, ""),
    (PADDING, ""),
];
const PAINT_ON: &[([u8; 2], &str)] = &[
    (RESUME_DIRECT_CAPTIONING, ""),
    (*b"HI", "HI"),
    (*b"YO", "HIYO"),
    (PADDING, "HIYO"),
    (ERASE_DISPLAYED_MEMORY, ""),
    (PADDING, ""),
];

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn h264() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed(25 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

fn rgba() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed(25 << 16),
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

fn picture(index: usize, bytes: Vec<u8>) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: index as u64 * PICTURE_NS,
        duration_ns: PICTURE_NS,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, index as u64))
}

fn access_units(mode: &[([u8; 2], &str)]) -> Vec<Vec<u8>> {
    mode.iter()
        .map(|([b0, b1], _)| {
            let triple = CcTriple {
                cc_type: CEA608_FIELD_1,
                b0: *b0,
                b1: *b1,
            };
            build_cc_sei(&[triple], VideoCodec::H264)
        })
        .collect()
}

// whether each picture that reached the sink has text on it
type Shown = Arc<Mutex<Vec<bool>>>;

// a live encoder: it sends no picture before the last one has been shown
struct LiveCamera {
    access_units: Vec<Vec<u8>>,
    shown: Shown,
}

impl SourceLoop for LiveCamera {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = core::future::Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        core::future::ready(Ok(h264()))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            for (index, access_unit) in self.access_units.iter().enumerate() {
                out.push(picture(index, access_unit.clone())).await?;
                tokio::time::timeout(PICTURE_WAIT, async {
                    while self.shown.lock().unwrap().len() <= index {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .unwrap_or_else(|_| panic!("picture {index} is not shown"));
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(self.access_units.len() as u64)
        })
    }
}

struct BlackPictures;

impl AsyncElement for BlackPictures {
    type ProcessFuture<'a> = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>;

    fn intercept_caps(&self, _upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(rgba())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|_| CapsSet::one(rgba())))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if let PipelinePacket::DataFrame(frame) = packet {
                let index = frame.sequence as usize;
                let black = vec![0; (WIDTH * HEIGHT * 4) as usize];
                out.push(picture(index, black)).await?;
            }
            Ok(())
        })
    }
}

struct Screen(Shown);

impl AsyncElement for Screen {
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
            let pixels = frame.domain.as_system_slice().unwrap();
            let is_lit = pixels.iter().any(|channel| *channel > LIT_CHANNEL);
            self.0.lock().unwrap().push(is_lit);
        }
        core::future::ready(Ok(()))
    }
}

async fn play_live(access_units: Vec<Vec<u8>>, source: CcSource) -> Vec<bool> {
    let shown = Shown::default();
    let camera = LiveCamera {
        access_units,
        shown: shown.clone(),
    };
    let mut graph: Graph<GraphNode> = Graph::new();
    let camera = graph.add_source(GraphNodeRef::Source(Box::new(camera)));
    let tee = graph.add_tee(2);
    let decoder = graph.add_transform(GraphNodeRef::element(BlackPictures));
    let extractor = CcExtract::for_source(source).with_open_ended(true);
    let extractor = graph.add_transform(GraphNodeRef::element(extractor));
    let overlay = graph.add_muxer(GraphNodeRef::muxer(TextOverlayN::new()), 2);
    let screen = graph.add_sink(GraphNodeRef::element(Screen(shown.clone())));
    graph.link(camera, tee.input()).unwrap();
    graph.link(tee.out(0), decoder).unwrap();
    graph.link(tee.out(1), extractor).unwrap();
    graph.link(decoder, overlay.input(0)).unwrap();
    graph.link(extractor, overlay.input(1)).unwrap();
    graph.link(overlay.output(), screen).unwrap();
    run_graph(graph, &ZeroClock, LINK_CAPACITY).await.unwrap();
    let shown = shown.lock().unwrap();
    shown.clone()
}

// the text on screen at each picture, from the frames an open-ended extractor sends
async fn text_at_each_picture(access_units: &[Vec<u8>]) -> Vec<String> {
    let mut extractor = CcExtract::new().with_open_ended(true);
    extractor.configure_pipeline(&h264()).unwrap();
    let mut on_screen = String::new();
    let mut texts = Vec::new();
    for (index, access_unit) in access_units.iter().enumerate() {
        let mut sent = CollectSink::default();
        extractor
            .process(picture(index, access_unit.clone()), &mut sent)
            .await
            .unwrap();
        for packet in sent.packets {
            if let PipelinePacket::DataFrame(frame) = packet {
                assert_eq!(frame.timing.pts_ns, index as u64 * PICTURE_NS);
                assert_eq!(frame.timing.duration_ns, 0);
                let text = frame.domain.as_system_slice().unwrap();
                on_screen = String::from_utf8(text.to_vec()).unwrap();
            }
        }
        texts.push(on_screen.clone());
    }
    texts
}

#[tokio::test]
async fn a_live_608_caption_is_drawn_from_its_first_picture_until_it_is_erased() {
    for (name, mode) in [
        ("pop-on", POP_ON),
        ("roll-up", ROLL_UP),
        ("paint-on", PAINT_ON),
    ] {
        let texts: Vec<&str> = mode.iter().map(|(_, text)| *text).collect();
        assert_eq!(
            text_at_each_picture(&access_units(mode)).await,
            texts,
            "{name}"
        );
        let has_text: Vec<bool> = texts.iter().map(|text| !text.is_empty()).collect();
        let shown = play_live(access_units(mode), CcSource::default()).await;
        assert_eq!(shown, has_text, "{name}");
    }
}

#[tokio::test]
async fn a_live_708_caption_is_drawn_once_its_commands_are_in_until_it_is_erased() {
    const PICTURES_HELD: usize = 5;
    let mut encoder = Cc708Enc::new();
    let mut access_units = Vec::new();
    // sends every queued triple, one for each picture
    let mut transmit = |encoder: &mut Cc708Enc, least_pictures: usize| {
        let start = access_units.len();
        while encoder.pending() || access_units.len() < start + least_pictures {
            let (cc_type, b0, b1) = encoder.next_triple();
            access_units.push(build_cc_sei(
                &[CcTriple { cc_type, b0, b1 }],
                VideoCodec::H264,
            ));
        }
        access_units.len()
    };
    encoder.push_cue(&Cue {
        start_ns: 0,
        end_ns: 0,
        text: "HELLO".into(),
        settings: CueSettings::default(),
    });
    let first = transmit(&mut encoder, 0) - 1;
    transmit(&mut encoder, PICTURES_HELD);
    encoder.erase();
    let erased = transmit(&mut encoder, 0) - 1;
    let pictures = transmit(&mut encoder, PICTURES_HELD);
    let has_text: Vec<bool> = (0..pictures)
        .map(|index| (first..erased).contains(&index))
        .collect();
    let shown = play_live(access_units, CcSource::Cea708(1)).await;
    assert_eq!(shown, has_text);
}
