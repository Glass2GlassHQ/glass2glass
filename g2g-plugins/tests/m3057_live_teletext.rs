// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/text_overlay.rs"]
mod text_overlay;

use std::time::Duration;

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{AsyncElement, Caps, PipelinePacket, PropValue, TextFormat};
use g2g_plugins::mpegts::{TeletextService, TsMuxer, STREAM_TYPE_PRIVATE_PES};
use g2g_plugins::registry::default_registry;
use g2g_plugins::teletext::{encode_payload, DataUnit};
use g2g_plugins::teletextdec::TeletextDec;

use collect_sink::CollectSink;
use text_overlay::{at, black_picture, overlay, ZeroClock, LINK_CAPACITY, PICTURE_NS, SECOND_NS};

const PAGE: u16 = 888;
const MAGAZINE: u8 = 8;
const SUBTITLE_ROW: u8 = 20;
const PICTURES: usize = 30;
// the text on screen from each of these pictures on
const PAGES: [(usize, &str); 4] = [(5, "FIRST"), (12, "SECOND"), (20, ""), (25, "THIRD")];
// longer than any run here takes
const RUN_LIMIT: Duration = Duration::from_secs(20);

fn page(text: &str) -> Vec<u8> {
    let mut units = vec![DataUnit::page_header(PAGE, 0, true)];
    if !text.is_empty() {
        units.push(DataUnit::text_row(MAGAZINE, SUBTITLE_ROW, text));
    }
    encode_payload(&units)
}

fn payload(picture: usize, text: &str) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: at(picture),
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(page(text), timing, 0))
}

fn text_at(picture: usize) -> &'static str {
    PAGES
        .iter()
        .rfind(|(from, _)| *from <= picture)
        .map_or("", |(_, text)| *text)
}

// what an open-ended decoder sends for each packet, next to the picture the packet came in with
async fn decoded(packets: Vec<(usize, PipelinePacket)>) -> Vec<(usize, PipelinePacket)> {
    let mut decoder = TeletextDec::new();
    decoder
        .set_property("open-ended", PropValue::Bool(true))
        .unwrap();
    decoder
        .configure_pipeline(&Caps::Text {
            format: TextFormat::Teletext,
        })
        .unwrap();
    let mut sent = Vec::new();
    for (picture, packet) in packets {
        let mut sink = CollectSink::default();
        decoder.process(packet, &mut sink).await.unwrap();
        sent.extend(sink.packets.into_iter().map(|packet| (picture, packet)));
    }
    sent
}

// a broadcaster that repeats its page with every picture
fn repeated_pages() -> Vec<(usize, PipelinePacket)> {
    (0..PICTURES)
        .map(|picture| (picture, payload(picture, text_at(picture))))
        .collect()
}

// a broadcaster that sends a page once, with the `Gap`s a demuxer sends for the time after it
fn changed_pages() -> Vec<(usize, PipelinePacket)> {
    (0..PICTURES)
        .flat_map(|picture| {
            let gap = PipelinePacket::Gap {
                pts_ns: at(picture),
                duration_ns: PICTURE_NS,
            };
            let changed = PAGES.iter().find(|(from, _)| *from == picture);
            changed
                .map(|(_, text)| payload(picture, text))
                .into_iter()
                .chain([gap])
                .map(move |packet| (picture, packet))
        })
        .collect()
}

#[tokio::test]
async fn an_open_ended_page_goes_out_when_the_text_on_screen_changes() {
    for packets in [repeated_pages(), changed_pages()] {
        let cues: Vec<(usize, u64, u64, String)> = decoded(packets)
            .await
            .into_iter()
            .filter_map(|(picture, packet)| {
                let PipelinePacket::DataFrame(frame) = packet else {
                    return None;
                };
                let text = frame.domain.as_system_slice().unwrap().to_vec();
                let text = String::from_utf8(text).unwrap();
                Some((picture, frame.timing.pts_ns, frame.timing.duration_ns, text))
            })
            .collect();
        let expected: Vec<(usize, u64, u64, String)> = PAGES
            .iter()
            .map(|(picture, text)| (*picture, at(*picture), 0, text.to_string()))
            .collect();
        assert_eq!(cues, expected);
    }
}

// each payload arrives once the pictures before it are shown, so a picture that waits for a page to end stops the run
#[tokio::test]
async fn pictures_do_not_wait_for_the_page_on_screen_to_end() {
    let has_text: Vec<bool> = (0..PICTURES)
        .map(|picture| !text_at(picture).is_empty())
        .collect();
    for (name, packets) in [
        ("repeated pages", repeated_pages()),
        ("changed pages", changed_pages()),
    ] {
        let video = (0..PICTURES)
            .map(|picture| (0, black_picture(at(picture))))
            .collect();
        let text = decoded(packets).await;
        let shown = tokio::time::timeout(RUN_LIMIT, overlay(video, text))
            .await
            .unwrap_or_else(|_| panic!("{name}: a picture waits for the page to end"));
        assert_eq!(shown, has_text, "{name}");
    }
}

fn teletext_ts() -> Vec<u8> {
    let mut mux = TsMuxer::with_streams(&[STREAM_TYPE_PRIVATE_PES]);
    mux.set_stream_teletext(
        0,
        TeletextService {
            language: *b"eng",
            teletext_type: 0x02,
            magazine: MAGAZINE,
            page: 0x88,
        },
    );
    [(0, "")]
        .into_iter()
        .chain(PAGES)
        .flat_map(|(picture, text)| {
            let ticks = at(picture) * 90_000 / SECOND_NS;
            mux.push_au_on(0, &page(text), Some(ticks), None, false)
        })
        .collect()
}

#[tokio::test]
async fn a_subtitle_file_has_the_time_each_page_ends() {
    let path = |extension: &str| {
        std::env::temp_dir().join(format!("g2g-m3057-{}.{extension}", std::process::id()))
    };
    let ts = path("ts");
    std::fs::write(&ts, teletext_ts()).unwrap();
    // `TsMuxer` starts its timestamps 0.1 s behind the program clock
    for (encoder, extension, times) in [
        (
            "srtenc",
            "srt",
            [
                "00:00:01,100 --> 00:00:02,500",
                "00:00:02,500 --> 00:00:04,100",
            ],
        ),
        (
            "webvttenc",
            "vtt",
            [
                "00:00:01.100 --> 00:00:02.500",
                "00:00:02.500 --> 00:00:04.100",
            ],
        ),
    ] {
        let subtitles = path(extension);
        let line = format!(
            "filesrc location={} ! tsdemux stream=teletext ! teletextdec ! {encoder} ! filesink location={}",
            ts.display(),
            subtitles.display()
        );
        let graph = parse_launch(&default_registry(), &line).unwrap();
        run_graph(graph, &ZeroClock, LINK_CAPACITY).await.unwrap();
        let written = std::fs::read_to_string(&subtitles).unwrap();
        std::fs::remove_file(subtitles).unwrap();
        for (time, text) in times.into_iter().zip(["FIRST", "SECOND"]) {
            assert!(
                written.contains(&format!("{time}\n{text}\n")),
                "{encoder}: {written}"
            );
        }
    }
    std::fs::remove_file(ts).unwrap();
}
