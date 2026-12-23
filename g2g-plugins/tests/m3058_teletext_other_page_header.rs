// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::{AsyncElement, Caps, PipelinePacket, PropValue, TextFormat};
use g2g_plugins::teletext::{encode_payload, ham84, DataUnit};
use g2g_plugins::teletextdec::TeletextDec;

use collect_sink::CollectSink;

const PAGE: u16 = 888;
const OTHER_PAGE: u16 = 801;
const MAGAZINE: u8 = 8;
const PAGE_UP_NS: u64 = 1_000_000_000;
const OTHER_PAGE_NS: u64 = 2_000_000_000;
const PAGE_ERASED_NS: u64 = 4_000_000_000;

async fn cues(open_ended: bool, payloads: Vec<(u64, Vec<DataUnit>)>) -> Vec<(u64, u64, String)> {
    let mut decoder = TeletextDec::new().with_page(PAGE);
    decoder
        .set_property("open-ended", PropValue::Bool(open_ended))
        .unwrap();
    decoder
        .configure_pipeline(&Caps::Text {
            format: TextFormat::Teletext,
        })
        .unwrap();
    let mut sink = CollectSink::default();
    for (pts_ns, units) in payloads {
        let timing = FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(encode_payload(&units), timing, 0);
        decoder
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
    }
    sink.packets
        .into_iter()
        .filter_map(|packet| {
            let PipelinePacket::DataFrame(frame) = packet else {
                return None;
            };
            let text = frame.domain.as_system_slice().unwrap().to_vec();
            Some((
                frame.timing.pts_ns,
                frame.timing.duration_ns,
                String::from_utf8(text).unwrap(),
            ))
        })
        .collect()
}

#[tokio::test]
async fn a_page_stays_up_behind_the_header_of_another_page() {
    let payloads = || {
        vec![
            (
                PAGE_UP_NS,
                vec![
                    DataUnit::page_header(PAGE, 0, true),
                    DataUnit::text_row(MAGAZINE, 20, "SUBTITLE"),
                    DataUnit::page_header(OTHER_PAGE, 0, true),
                    DataUnit::text_row(MAGAZINE, 21, "NEWS"),
                ],
            ),
            (
                OTHER_PAGE_NS,
                vec![
                    DataUnit::page_header(OTHER_PAGE, 0, true),
                    DataUnit::text_row(MAGAZINE, 20, "WEATHER"),
                ],
            ),
            (PAGE_ERASED_NS, vec![DataUnit::page_header(PAGE, 0, true)]),
        ]
    };
    let subtitle = String::from("SUBTITLE");
    assert_eq!(
        cues(false, payloads()).await,
        [(PAGE_UP_NS, PAGE_ERASED_NS - PAGE_UP_NS, subtitle.clone())]
    );
    assert_eq!(
        cues(true, payloads()).await,
        [
            (PAGE_UP_NS, 0, subtitle),
            (PAGE_ERASED_NS, 0, String::new())
        ]
    );
}

// a sub-page header of page 888, the low nibble of its subcode is hamming coded in byte 2
fn subpage_header(subcode: u8) -> DataUnit {
    let mut header = DataUnit::page_header(PAGE, 0, false);
    header.data[2] = ham84(subcode);
    header
}

// gst's teletextdec shows both rows for the first two payloads
#[tokio::test]
async fn a_header_without_the_erase_bit_keeps_the_rows_on_screen() {
    const SECOND_ROW_NS: u64 = 2_000_000_000;
    const ROW_REPLACED_NS: u64 = 3_000_000_000;
    let payloads = || {
        vec![
            (
                PAGE_UP_NS,
                vec![
                    DataUnit::page_header(PAGE, 0, true),
                    DataUnit::text_row(MAGAZINE, 20, "FIRST"),
                ],
            ),
            (
                SECOND_ROW_NS,
                vec![
                    DataUnit::page_header(PAGE, 0, false),
                    DataUnit::text_row(MAGAZINE, 22, "SECOND"),
                ],
            ),
            (
                ROW_REPLACED_NS,
                vec![
                    DataUnit::page_header(PAGE, 0, false),
                    DataUnit::text_row(MAGAZINE, 20, "THIRD"),
                ],
            ),
            (PAGE_ERASED_NS, vec![DataUnit::page_header(PAGE, 0, true)]),
        ]
    };
    let shown = [
        (PAGE_UP_NS, SECOND_ROW_NS, "FIRST"),
        (SECOND_ROW_NS, ROW_REPLACED_NS, "FIRST\nSECOND"),
        (ROW_REPLACED_NS, PAGE_ERASED_NS, "THIRD\nSECOND"),
    ];
    let timed: Vec<_> = shown
        .iter()
        .map(|(start, end, text)| (*start, end - start, text.to_string()))
        .collect();
    assert_eq!(cues(false, payloads()).await, timed);
    let open: Vec<_> = shown
        .iter()
        .map(|(start, _, text)| (*start, 0, text.to_string()))
        .chain([(PAGE_ERASED_NS, 0, String::new())])
        .collect();
    assert_eq!(cues(true, payloads()).await, open);
}

#[tokio::test]
async fn the_rows_of_one_sub_page_stay_off_the_next() {
    let payloads = vec![
        (
            PAGE_UP_NS,
            vec![subpage_header(1), DataUnit::text_row(MAGAZINE, 20, "ONE")],
        ),
        (
            OTHER_PAGE_NS,
            vec![subpage_header(2), DataUnit::text_row(MAGAZINE, 22, "TWO")],
        ),
        (PAGE_ERASED_NS, vec![DataUnit::page_header(PAGE, 0, true)]),
    ];
    let texts: Vec<String> = cues(false, payloads)
        .await
        .into_iter()
        .map(|(_, _, text)| text)
        .collect();
    assert_eq!(texts, ["ONE", "TWO"]);
}
