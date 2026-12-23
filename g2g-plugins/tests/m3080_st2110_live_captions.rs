// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "st2110")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::runtime::{block_on, SourceLoop};
use g2g_core::{AsyncElement, Caps, Dim, PipelinePacket, PixelAspect, PropValue, Rate, VideoCodec};
use g2g_plugins::cea::{build_cc_sei, CcTriple, CEA608_FIELD_1};
use g2g_plugins::st2110ancrtp::{St2110AncSink, St2110AncSrc};

use collect_sink::CollectSink;

const PICTURE_NS: u64 = 40_000_000;
const IDLE_TIMEOUT_NS: u64 = 300_000_000;

const RESUME_CAPTION_LOADING: [u8; 2] = [0x14, 0x20];
const ERASE_DISPLAYED_MEMORY: [u8; 2] = [0x14, 0x2C];
const END_OF_CAPTION: [u8; 2] = [0x14, 0x2F];
const PADDING: [u8; 2] = [0, 0];

const PICTURES: [[u8; 2]; 6] = [
    RESUME_CAPTION_LOADING,
    *b"HI",
    END_OF_CAPTION,
    PADDING,
    ERASE_DISPLAYED_MEMORY,
    PADDING,
];
const SHOWN_AT_NS: u64 = 2 * PICTURE_NS;
const ERASED_AT_NS: u64 = 4 * PICTURE_NS;

#[derive(Debug, PartialEq)]
enum Received {
    Cue {
        pts_ns: u64,
        duration_ns: u64,
        text: String,
    },
    CoveredThrough(u64),
}

fn received_captions(open_ended: bool) -> Vec<Received> {
    let caps = Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(64),
        height: Dim::Fixed(48),
        framerate: Rate::Fixed(25 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    };
    let mut sink = St2110AncSink::new();
    let mut session = sink.sdp();
    session.port = 0;

    let mut source = St2110AncSrc::new();
    assert!(source.apply_sdp(&session));
    source
        .set_property("idle-timeout", PropValue::Uint(IDLE_TIMEOUT_NS))
        .unwrap();
    source
        .set_property("open-ended", PropValue::Bool(open_ended))
        .unwrap();
    source.configure_pipeline(&caps).unwrap();
    let port = source.local_port().unwrap();
    sink.set_property("port", PropValue::Uint(u64::from(port)))
        .unwrap();
    sink.configure_pipeline(&caps).unwrap();

    for (index, [b0, b1]) in PICTURES.into_iter().enumerate() {
        let triple = CcTriple {
            cc_type: CEA608_FIELD_1,
            b0,
            b1,
        };
        let timing = FrameTiming {
            pts_ns: index as u64 * PICTURE_NS,
            ..FrameTiming::default()
        };
        let access_unit = build_cc_sei(&[triple], VideoCodec::H264);
        let frame = Frame::from_system_bytes(access_unit, timing, index as u64);
        block_on(sink.process(
            PipelinePacket::DataFrame(frame),
            &mut CollectSink::default(),
        ))
        .unwrap();
    }

    let mut out = CollectSink::default();
    block_on(source.run(&mut out)).unwrap();
    out.packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(Received::Cue {
                pts_ns: frame.timing.pts_ns,
                duration_ns: frame.timing.duration_ns,
                text: String::from_utf8(frame.domain.as_system_slice().unwrap().to_vec()).unwrap(),
            }),
            PipelinePacket::Gap {
                pts_ns,
                duration_ns,
            } => Some(Received::CoveredThrough(pts_ns + duration_ns - 1)),
            _ => None,
        })
        .collect()
}

fn cue(pts_ns: u64, duration_ns: u64, text: &str) -> Received {
    Received::Cue {
        pts_ns,
        duration_ns,
        text: text.into(),
    }
}

#[test]
fn an_open_ended_caption_is_sent_with_the_picture_it_appears_on() {
    let mut expected = Vec::new();
    for index in 0..PICTURES.len() as u64 {
        let pts_ns = index * PICTURE_NS;
        if pts_ns == SHOWN_AT_NS {
            expected.push(cue(pts_ns, 0, "HI"));
        }
        if pts_ns == ERASED_AT_NS {
            expected.push(cue(pts_ns, 0, ""));
        }
        expected.push(Received::CoveredThrough(pts_ns));
    }
    let mut received = received_captions(true);
    // the end of the stream repeats the time of the last picture
    received.dedup();
    assert_eq!(received, expected);
}

#[test]
fn a_caption_has_its_duration_by_default() {
    assert_eq!(
        received_captions(false),
        [cue(SHOWN_AT_NS, ERASED_AT_NS - SHOWN_AT_NS, "HI")]
    );
}
