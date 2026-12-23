// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/text_overlay.rs"]
mod text_overlay;

use std::future::Future;
use std::ops::Range;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Mutex;

use g2g_core::runtime::{attach_seek, parse_launch, run_graph, GraphNode, LaunchFactory, Registry};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, G2gError, Graph, OutputSink,
    PipelinePacket, Seek,
};
use g2g_plugins::mpegts::{TeletextService, TsMuxer, STREAM_TYPE_H264, STREAM_TYPE_PRIVATE_PES};
use g2g_plugins::registry::default_registry;
use g2g_plugins::teletext::{encode_payload, DataUnit};

use text_overlay::{
    at, black_picture, cue, has_text, overlay, rgba, ZeroClock, LINK_CAPACITY, PICTURE_NS,
    SECOND_NS,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const PICTURES: usize = 150;
// 115 pictures lie between the cues
const FIRST_CUE_NS: Range<u64> = SECOND_NS..2 * SECOND_NS;
const SECOND_CUE_NS: Range<u64> = 25 * SECOND_NS..26 * SECOND_NS;

#[derive(Debug, Default)]
struct Played {
    decoded: usize,
    // each picture that reached the sink, and whether it has text on it
    shown: Vec<(u64, bool)>,
    most_held: usize,
}

static PLAYED: Mutex<Played> = Mutex::new(Played {
    decoded: 0,
    shown: Vec::new(),
    most_held: 0,
});
static ONE_RUN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// a decoder that puts out the pictures of a stream in presentation order, all black
#[derive(Default)]
struct BlackPictures {
    waiting: Vec<u64>,
}

// libx264 reorders by two pictures here
const REORDERED_PICTURES: usize = 2;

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
            let kept = match packet {
                PipelinePacket::DataFrame(frame) => {
                    self.waiting.push(frame.timing.pts_ns);
                    REORDERED_PICTURES
                }
                PipelinePacket::Eos => 0,
                PipelinePacket::Flush => {
                    self.waiting.clear();
                    out.push(PipelinePacket::Flush).await?;
                    return Ok(());
                }
                PipelinePacket::Segment(segment) => {
                    out.push(PipelinePacket::Segment(segment)).await?;
                    return Ok(());
                }
                _ => return Ok(()),
            };
            self.waiting.sort_unstable();
            let ready = self.waiting.len().saturating_sub(kept);
            for pts_ns in self.waiting.drain(..ready).collect::<Vec<_>>() {
                {
                    let mut played = PLAYED.lock().unwrap();
                    played.decoded += 1;
                    played.most_held = played.most_held.max(played.decoded - played.shown.len());
                }
                out.push(black_picture(pts_ns)).await?;
            }
            Ok(())
        })
    }
}

struct Screen;

impl AsyncElement for Screen {
    type ProcessFuture<'a> = core::future::Ready<Result<(), G2gError>>;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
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
            let shown = (frame.timing.pts_ns, has_text(&frame));
            PLAYED.lock().unwrap().shown.push(shown);
        }
        core::future::ready(Ok(()))
    }
}

fn graph(line: &str) -> Graph<GraphNode> {
    let mut registry: Registry = default_registry();
    registry.register_launch(LaunchFactory::new("blackpictures", Vec::new(), || {
        Box::new(BlackPictures::default())
    }));
    registry.register_launch(LaunchFactory::new("screen", Vec::new(), || {
        Box::new(Screen)
    }));
    parse_launch(&registry, line).unwrap_or_else(|error| panic!("{line}: {error}"))
}

async fn play(graph: Graph<GraphNode>) -> Played {
    *PLAYED.lock().unwrap() = Played::default();
    run_graph(graph, &ZeroClock, LINK_CAPACITY).await.unwrap();
    std::mem::take(&mut PLAYED.lock().unwrap())
}

// reads a few pictures at a time, as a live source sends them
fn overlaid(file: &str, demux: &str, text: &str) -> String {
    format!(
        "filesrc location={file} blocksize=188 ! {demux} name=d \
         d.video_0 ! blackpictures ! o.video  {text} ! o.text  textoverlay name=o ! screen"
    )
}

fn assert_cues_drawn(played: &Played, name: &str) {
    assert_eq!(played.shown.len(), PICTURES, "{name}");
    let start_ns = played.shown[0].0;
    for (pts_ns, lit) in &played.shown {
        let position_ns = pts_ns - start_ns;
        let in_cue = FIRST_CUE_NS.contains(&position_ns) || SECOND_CUE_NS.contains(&position_ns);
        assert_eq!(*lit, in_cue, "{name} at {position_ns} ns");
    }
}

#[tokio::test]
async fn pictures_do_not_wait_for_a_cue_that_is_far_ahead() {
    let _one_run = ONE_RUN.lock().await;
    let fixture = |file: &str| format!("{FIXTURES}/{file}");
    // the text lag of the format, two pictures in reorder and what the links take
    const HELD: usize = 16;
    // a fragment here is two seconds long, and the text of one can follow in the next
    const HELD_FRAGMENTED: usize = 32;
    for (file, demux, held) in [
        ("silent_text.mkv", "matroskademux", HELD),
        ("silent_text.mp4", "qtdemux", HELD),
        ("silent_text_fragmented.mp4", "qtdemux", HELD_FRAGMENTED),
    ] {
        let played = play(graph(&overlaid(&fixture(file), demux, "d.text_0"))).await;
        assert_cues_drawn(&played, file);
        assert!(
            played.most_held <= held,
            "{file}: {} held",
            played.most_held
        );
    }

    let external = format!("filesrc location={} ! subparse", fixture("silent_text.srt"));
    let line = overlaid(&fixture("silent_text.mkv"), "matroskademux", &external);
    let played = play(graph(&line)).await;
    assert_cues_drawn(&played, "external file");
    assert!(
        played.most_held <= HELD,
        "external file: {} held",
        played.most_held
    );
}

// a program clock 0.7 s behind the video, as ffmpeg and gst write
const DECODER_DELAY_NS: u64 = 700_000_000;

fn teletext_ts() -> PathBuf {
    const PAGE: u16 = 888;
    const MAGAZINE: u8 = 8;
    const SUBTITLE_ROW: u8 = 20;
    let ticks = |ns: u64| Some(ns * 9 / 100_000);
    let mut mux = TsMuxer::with_streams(&[STREAM_TYPE_H264, STREAM_TYPE_PRIVATE_PES]);
    mux.set_stream_teletext(
        1,
        TeletextService {
            language: *b"eng",
            teletext_type: 0x02,
            magazine: MAGAZINE,
            page: 0x88,
        },
    );
    let page = |text: Option<&str>| {
        let mut units = vec![DataUnit::page_header(PAGE, 0, true)];
        units.extend(text.map(|text| DataUnit::text_row(MAGAZINE, SUBTITLE_ROW, text)));
        encode_payload(&units)
    };
    let pages = [
        (FIRST_CUE_NS.start, page(Some("FIRST"))),
        (FIRST_CUE_NS.end, page(None)),
        (SECOND_CUE_NS.start, page(Some("SECOND"))),
        (SECOND_CUE_NS.end, page(None)),
    ];
    const IDR: [u8; 8] = [0, 0, 0, 1, 0x65, 0x88, 0x84, 0];
    let mut ts = Vec::new();
    for index in 0..PICTURES as u64 {
        let position_ns = index * PICTURE_NS;
        ts.extend(mux.push_au_on(
            0,
            &IDR,
            ticks(position_ns + DECODER_DELAY_NS),
            ticks(position_ns),
            true,
        ));
        // a page is stored when it goes up, after the pictures the delay puts ahead of it
        for (pts_ns, page) in &pages {
            if (position_ns..position_ns + PICTURE_NS).contains(pts_ns) {
                let pts = ticks(pts_ns + DECODER_DELAY_NS);
                ts.extend(mux.push_au_on(1, page, pts, None, false));
            }
        }
    }
    let path = std::env::temp_dir().join(format!("g2g-m3044-{}.ts", std::process::id()));
    std::fs::write(&path, ts).unwrap();
    path
}

#[tokio::test]
async fn pictures_do_not_wait_for_a_teletext_page_that_is_far_ahead() {
    let _one_run = ONE_RUN.lock().await;
    let path = teletext_ts();
    // 1.5 s behind the pictures the program clock lets text through
    const HELD: usize = 19;
    const PAGE_PICTURES: usize = 5;
    for (decoder, held) in [
        ("teletextdec", HELD + PAGE_PICTURES),
        ("teletextdec open-ended=true", HELD),
    ] {
        let line = overlaid(
            &path.display().to_string(),
            "tsdemux",
            &format!("d.text_0 ! {decoder}"),
        );
        let played = play(graph(&line)).await;
        assert_cues_drawn(&played, decoder);
        assert!(
            played.most_held <= held,
            "{decoder}: {} held",
            played.most_held
        );
    }
    std::fs::remove_file(path).unwrap();
}

#[tokio::test]
async fn a_seek_into_a_cue_draws_it_from_the_target() {
    let _one_run = ONE_RUN.lock().await;
    const TARGET_NS: u64 = 25_400_000_000;
    // the reordered video starts two pictures in, in both files
    const START_NS: u64 = 2 * PICTURE_NS;
    for (file, demux) in [
        ("silent_text.mkv", "matroskademux"),
        ("silent_text.mp4", "qtdemux"),
    ] {
        let line = overlaid(&format!("{FIXTURES}/{file}"), demux, "d.text_0");
        let mut graph = graph(&line);
        let _seek = attach_seek(&mut graph, Seek::flush_to(TARGET_NS)).unwrap();
        let played = play(graph).await;
        let from_target: Vec<(u64, bool)> = played
            .shown
            .iter()
            .map(|(pts_ns, lit)| (pts_ns - START_NS, *lit))
            .filter(|(position_ns, _)| *position_ns >= TARGET_NS)
            .collect();
        assert_eq!(from_target[0], (TARGET_NS, true), "{file}");
        assert!(!from_target.last().unwrap().1, "{file} after the cue");
    }
}

#[tokio::test]
async fn a_seek_into_a_teletext_page_draws_it_until_it_is_erased() {
    let _one_run = ONE_RUN.lock().await;
    const TARGET_NS: u64 = 25_400_000_000;
    let path = teletext_ts();
    let line = overlaid(
        &path.display().to_string(),
        "tsdemux",
        "d.text_0 ! teletextdec open-ended=true",
    );
    let mut graph = graph(&line);
    let _seek = attach_seek(&mut graph, Seek::flush_to(TARGET_NS)).unwrap();
    let played = play(graph).await;
    std::fs::remove_file(path).unwrap();
    // `TsMuxer` starts its timestamps 0.1 s behind the program clock
    const START_NS: u64 = DECODER_DELAY_NS + 100_000_000;
    let from_target: Vec<(u64, bool)> = played
        .shown
        .iter()
        .map(|(pts_ns, lit)| (pts_ns - START_NS, *lit))
        .filter(|(position_ns, _)| *position_ns >= TARGET_NS)
        .collect();
    assert_eq!(from_target[0].0, TARGET_NS);
    for (position_ns, lit) in from_target {
        assert_eq!(lit, SECOND_CUE_NS.contains(&position_ns), "{position_ns}");
    }
}

#[tokio::test]
async fn a_cue_behind_a_gap_is_drawn_from_its_arrival_to_its_end() {
    const GAP_PICTURES: usize = 10;
    const CUE_PICTURES: Range<usize> = 5..15;
    const ALL_PICTURES: usize = 20;
    let gap = PipelinePacket::Gap {
        pts_ns: 0,
        duration_ns: at(GAP_PICTURES),
    };
    let video = (0..ALL_PICTURES)
        .map(|picture| (0, black_picture(at(picture))))
        .collect();
    let text = vec![(0, gap), (GAP_PICTURES, cue(CUE_PICTURES))];
    let expected: Vec<bool> = (0..ALL_PICTURES)
        .map(|picture| (GAP_PICTURES..CUE_PICTURES.end).contains(&picture))
        .collect();
    assert_eq!(overlay(video, text).await, expected);
}
