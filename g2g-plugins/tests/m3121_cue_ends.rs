// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/text_overlay.rs"]
mod text_overlay;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{Caps, MultiInputElement, TextFormat, VideoCodec};
use g2g_plugins::ccinsert::CcInsert;
use g2g_plugins::cea::{extract_cc_data, Cea608};
use g2g_plugins::textoverlay::TextOverlayN;
use g2g_plugins::typefind::elementary_video_caps;
use text_overlay::{at, black_picture, cue, has_text, rgba};

const VIDEO: usize = 0;
const TEXT: usize = 1;
const UTF8: Caps = Caps::Text {
    format: TextFormat::Utf8,
};
const FRAME_NS: u64 = 40_000_000;

fn text(picture: u64, pictures: u64, text: &str) -> (usize, PipelinePacket) {
    let timing = FrameTiming {
        pts_ns: picture * FRAME_NS,
        duration_ns: pictures * FRAME_NS,
        ..FrameTiming::default()
    };
    let frame = Frame::from_system_bytes(text.as_bytes().to_vec(), timing, 0);
    (TEXT, PipelinePacket::DataFrame(frame))
}

fn coded_picture(picture: u64) -> (usize, PipelinePacket) {
    const IDR_SLICE: [u8; 8] = [0, 0, 0, 1, 0x65, 0x88, 0x84, 0];
    let timing = FrameTiming {
        pts_ns: picture * FRAME_NS,
        duration_ns: FRAME_NS,
        ..FrameTiming::default()
    };
    let frame = Frame::from_system_bytes(IDR_SLICE.to_vec(), timing, 0);
    (VIDEO, PipelinePacket::DataFrame(frame))
}

// the captions in 100 pictures that `cues` were inserted in, with their first and last picture
async fn inserted(cues: Vec<(usize, PipelinePacket)>) -> Vec<(u64, u64, String)> {
    let mut inserter = CcInsert::new();
    inserter
        .configure_pipeline(VIDEO, &elementary_video_caps(VideoCodec::H264))
        .unwrap();
    inserter.configure_pipeline(TEXT, &UTF8).unwrap();
    let mut sink = CollectSink::default();
    let end = (VIDEO, PipelinePacket::Eos);
    for (input, packet) in cues
        .into_iter()
        .chain((0..100).map(coded_picture))
        .chain([end])
    {
        inserter.process(input, packet, &mut sink).await.unwrap();
    }
    let mut decoder = Cea608::new();
    for (index, packet) in (0..).zip(&sink.packets) {
        let PipelinePacket::DataFrame(frame) = packet else {
            panic!("{packet:?}");
        };
        for triple in extract_cc_data(frame.domain.as_system_slice().unwrap(), VideoCodec::H264) {
            decoder.push_pair(triple.b0, triple.b1, index);
        }
    }
    decoder.flush(100);
    let cues = decoder.take_cues().into_iter();
    cues.map(|cue| (cue.start_ns, cue.end_ns, cue.text))
        .collect()
}

#[tokio::test]
async fn ccinsert_keeps_a_cue_without_a_duration_until_the_next_text() {
    let shown = inserted(vec![
        text(0, 0, "OPEN"),
        text(40, 0, "NEXT"),
        text(80, 0, ""),
    ])
    .await;
    // six pictures carry the commands and the four letters, the seventh the end of caption
    assert_eq!(
        shown,
        [(6, 46, "OPEN".to_string()), (46, 80, "NEXT".to_string())]
    );
}

#[tokio::test]
async fn ccinsert_still_erases_a_cue_at_the_end_of_its_duration() {
    let shown = inserted(vec![text(0, 20, "TIMED"), text(60, 0, "OPEN")]).await;
    assert_eq!(
        shown,
        [(7, 20, "TIMED".to_string()), (66, 100, "OPEN".to_string())]
    );
}

fn overlay(live: bool) -> TextOverlayN {
    let mut overlay = TextOverlayN::new();
    overlay.configure_pipeline(VIDEO, &rgba()).unwrap();
    overlay.configure_pipeline(TEXT, &UTF8).unwrap();
    overlay.configure_liveness(live);
    overlay
}

// whether each picture has text on it
async fn draw(overlay: &mut TextOverlayN, packets: Vec<(usize, PipelinePacket)>) -> Vec<bool> {
    let mut sink = CollectSink::default();
    for (input, packet) in packets {
        overlay.process(input, packet, &mut sink).await.unwrap();
    }
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(has_text(frame)),
            _ => None,
        })
        .collect()
}

fn picture(index: usize) -> (usize, PipelinePacket) {
    (VIDEO, black_picture(at(index)))
}

#[tokio::test]
async fn a_live_overlay_drops_the_cues_that_are_over() {
    let mut overlay = overlay(true);
    for index in 0..1000 {
        let packets = vec![(TEXT, cue(index * 2..index * 2 + 1)), picture(index * 2)];
        assert_eq!(draw(&mut overlay, packets).await, [true]);
        assert_eq!(
            draw(&mut overlay, vec![picture(index * 2 + 1)]).await,
            [false]
        );
        assert_eq!(overlay.cue_count(), 0);
    }
}

#[tokio::test]
async fn a_live_overlay_draws_a_cue_sent_again_after_a_seek_back() {
    for text_first in [false, true] {
        let mut overlay = overlay(true);
        let played = vec![(TEXT, cue(1..2)), picture(1), picture(2)];
        assert_eq!(draw(&mut overlay, played).await, [true, false]);
        let mut flushes = [VIDEO, TEXT].map(|input| (input, PipelinePacket::Flush));
        if text_first {
            flushes.reverse();
        }
        draw(&mut overlay, flushes.into()).await;
        let replayed = vec![(TEXT, cue(1..2)), picture(1), picture(2)];
        assert_eq!(draw(&mut overlay, replayed).await, [true, false]);
    }
}

// a subtitle file next to the video is read once and has no seek of its own
#[tokio::test]
async fn an_overlay_on_a_file_draws_a_finished_cue_again_when_the_video_seeks_back() {
    let mut overlay = overlay(false);
    let played = vec![(TEXT, cue(1..2)), picture(1), picture(2)];
    assert_eq!(draw(&mut overlay, played).await, [true, false]);
    let replayed = vec![(VIDEO, PipelinePacket::Flush), picture(1), picture(2)];
    assert_eq!(draw(&mut overlay, replayed).await, [true, false]);
}
