// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use core::future::{ready, Future, Ready};
use core::pin::Pin;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{run_source_transform_sink, SourceLoop};
use g2g_core::{
    AspectRatio, AsyncElement, Caps, Colorimetry, ConfigureOutcome, Dim, G2gError, Interlace,
    OutputSink, PipelineClock, PixelAspect, PropValue, Rate, RawVideoFormat, Segment,
};
use g2g_plugins::videorate::VideoRate;

const WIDTH: u32 = 16;
const HEIGHT: u32 = 16;
const INPUT_FPS: u32 = 25;
const FRAME_NS: u64 = 40_000_000;
const PASS_FRAMES: u64 = 25;

fn wide_aspect() -> PixelAspect {
    PixelAspect::Exact(AspectRatio::new(64, 45).unwrap())
}

fn pal_caps(pixel_aspect: PixelAspect, fps: u32) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate: Rate::Fixed(fps << 16),
        interlace: Interlace::Interleaved,
        colorimetry: Colorimetry::BT601,
        pixel_aspect,
    }
}

fn picture(index: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: index * FRAME_NS,
        duration_ns: FRAME_NS,
        ..FrameTiming::default()
    };
    let pixels = vec![index as u8; (WIDTH * HEIGHT * 3 / 2) as usize];
    PipelinePacket::DataFrame(Frame::from_system_bytes(pixels, timing, index))
}

fn segment(base: u64) -> PipelinePacket {
    PipelinePacket::Segment(Segment {
        base,
        ..Segment::new()
    })
}

async fn retimed(drop_only: bool, fps: i32, packets: Vec<PipelinePacket>) -> Vec<PipelinePacket> {
    let mut element = VideoRate::auto();
    for (name, value) in [
        ("framerate", PropValue::Fraction(fps, 1)),
        ("drop-only", PropValue::Bool(drop_only)),
    ] {
        element.set_property(name, value).unwrap();
    }
    element
        .configure_pipeline(&pal_caps(wide_aspect(), INPUT_FPS))
        .unwrap();
    let mut out = CollectSink::default();
    for packet in packets {
        element.process(packet, &mut out).await.unwrap();
    }
    out.packets
}

fn timestamps(packets: &[PipelinePacket]) -> Vec<u64> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns),
            _ => None,
        })
        .collect()
}

// a seek with the segment flag plays the clip again without a flush
#[tokio::test]
async fn drop_only_thins_the_second_pass_of_a_segment_loop() {
    let pass = |base| core::iter::once(segment(base)).chain((0..PASS_FRAMES).map(picture));
    let once = retimed(true, 5, pass(0).collect()).await;
    let twice = retimed(true, 5, pass(0).chain(pass(1_000_000_000)).collect()).await;
    let first = timestamps(&once);
    assert!(first.len() > 1);
    assert_eq!(timestamps(&twice), first.repeat(2));
}

#[tokio::test]
async fn only_the_frame_rate_of_the_caps_changes() {
    for drop_only in [false, true] {
        let packets = (0..5).map(picture).collect();
        let out = retimed(drop_only, 5, packets).await;
        let Some(PipelinePacket::CapsChanged(caps)) = out.first() else {
            panic!("caps come before the first frame");
        };
        assert_eq!(*caps, pal_caps(wide_aspect(), 5));
    }
}

struct NullClock;
impl PipelineClock for NullClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

struct ScriptedSource {
    caps: Caps,
    packets: Vec<PipelinePacket>,
}

impl SourceLoop for ScriptedSource {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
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

// the caps in force at each picture that leaves `videorate` in a running graph
async fn caps_of_each_picture(caps: Caps, fps: i32, packets: Vec<PipelinePacket>) -> Vec<Caps> {
    let mut source = ScriptedSource { caps, packets };
    let mut element = VideoRate::auto();
    element
        .set_property("framerate", PropValue::Fraction(fps, 1))
        .unwrap();
    let mut sink = CollectSink::default();
    run_source_transform_sink(&mut source, &mut element, &mut sink, &NullClock, 4)
        .await
        .unwrap();
    let mut in_force = None;
    let mut shown = Vec::new();
    for packet in &sink.packets {
        match packet {
            PipelinePacket::CapsChanged(caps) => in_force = Some(caps.clone()),
            PipelinePacket::DataFrame(_) => shown.push(
                in_force
                    .clone()
                    .expect("caps come before the first picture"),
            ),
            _ => {}
        }
    }
    shown
}

// decoders learn the aspect ratio from the stream, after the graph has started
#[tokio::test]
async fn an_aspect_found_in_the_stream_goes_through() {
    let mut packets = vec![PipelinePacket::CapsChanged(pal_caps(
        wide_aspect(),
        INPUT_FPS,
    ))];
    packets.extend((0..PASS_FRAMES).map(picture));
    packets.push(PipelinePacket::Eos);
    let unknown = pal_caps(PixelAspect::Any, INPUT_FPS);
    let shown = caps_of_each_picture(unknown, 5, packets).await;
    assert!(!shown.is_empty());
    assert_eq!(shown, vec![pal_caps(wide_aspect(), 5); shown.len()]);
}

#[tokio::test]
async fn a_held_frame_keeps_the_aspect_it_arrived_with() {
    let packets = vec![
        picture(0),
        picture(1),
        PipelinePacket::CapsChanged(pal_caps(PixelAspect::SQUARE, INPUT_FPS)),
        picture(2),
        PipelinePacket::Eos,
    ];
    let wide = pal_caps(wide_aspect(), INPUT_FPS);
    let shown = caps_of_each_picture(wide.clone(), INPUT_FPS as i32, packets).await;
    let square = pal_caps(PixelAspect::SQUARE, INPUT_FPS);
    assert_eq!(shown, [wide.clone(), wide, square]);
}
