// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::Frame;
use g2g_core::time::ticks_to_ns;
use g2g_core::{AsyncElement, AudioFormat, FrameTiming, PipelinePacket, Segment};
use g2g_plugins::aacparse::AacParse;
use g2g_plugins::ac3parse::Ac3Parse;
use g2g_plugins::amrparse::AmrParse;
use g2g_plugins::typefind::{elementary_audio_caps, sniff_caps};

mod adts_common;
mod ffprobe;
mod parserfeed;
use ffprobe::fixture_path;
use parserfeed::collect_sink::CollectSink;
use parserfeed::{feed, Captured};

const AC3_SAMPLES_PER_FRAME: u64 = 1_536;
const AC3_FRAME_NS: u64 = 32_000_000;
const TEN_SECONDS_NS: u64 = 10_000_000_000;

fn starts(out: &Captured) -> Vec<u64> {
    out.frames.iter().map(|frame| frame.timing.pts_ns).collect()
}

#[tokio::test]
async fn times_carry_on_across_a_sample_rate_change() {
    const FRAMES_PER_RATE: u64 = 20;
    const SAMPLES_PER_FRAME: u64 = 1_024;
    let frame_at = |sampling_index: u8| {
        const SAMPLING_INDEX_MASK: u8 = 0x3C;
        let mut frame = adts_common::adts_au(&[0x21; 40]);
        frame[2] = frame[2] & !SAMPLING_INDEX_MASK | sampling_index << 2;
        frame
    };
    // sampling indexes 3 and 4 are 48 kHz and 44.1 kHz
    for (first, first_rate, second, second_rate) in [(3, 48_000, 4, 44_100), (4, 44_100, 3, 48_000)]
    {
        let mut stream = frame_at(first).repeat(FRAMES_PER_RATE as usize);
        stream.extend(frame_at(second).repeat(FRAMES_PER_RATE as usize));
        let out = feed(&mut AacParse::new(), AudioFormat::Aac, &stream).await;
        let change_ns = ticks_to_ns(FRAMES_PER_RATE * SAMPLES_PER_FRAME, first_rate);
        let expected: Vec<u64> = (0..FRAMES_PER_RATE)
            .map(|frame| ticks_to_ns(frame * SAMPLES_PER_FRAME, first_rate))
            .chain(
                (0..FRAMES_PER_RATE)
                    .map(|frame| change_ns + ticks_to_ns(frame * SAMPLES_PER_FRAME, second_rate)),
            )
            .collect();
        assert_eq!(starts(&out), expected);
    }
}

fn timed(bytes: &[u8], pts_ns: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes.to_vec(), timing, 0))
}

async fn parse_ac3(packets: Vec<PipelinePacket>) -> Captured {
    let mut parser = Ac3Parse::new();
    parser
        .configure_pipeline(&elementary_audio_caps(AudioFormat::Ac3))
        .unwrap();
    let mut out = CollectSink::default();
    for packet in packets {
        parser.process(packet, &mut out).await.unwrap();
    }
    out.into()
}

fn ac3_frames() -> Vec<Vec<u8>> {
    const FRAME_LEN: usize = 768;
    std::fs::read(fixture_path("ac3_stereo_48000.ac3"))
        .unwrap()
        .as_chunks::<FRAME_LEN>()
        .0
        .iter()
        .take(4)
        .map(|frame| frame.to_vec())
        .collect()
}

#[tokio::test]
async fn a_loop_back_to_zero_restarts_the_times_and_a_lowered_start_does_not() {
    let opening = Segment::new();
    let looped = Segment {
        base: TEN_SECONDS_NS,
        ..opening
    };
    let later = Segment {
        start: AC3_FRAME_NS,
        position: AC3_FRAME_NS,
        time: AC3_FRAME_NS as i64,
        ..opening
    };
    let frames = ac3_frames();
    for (first, second, first_pts_ns, second_starts) in [
        (opening, looped, TEN_SECONDS_NS, [0, AC3_FRAME_NS]),
        // an unstamped chunk after a lowered start carries the count on
        (
            later,
            opening,
            AC3_FRAME_NS,
            [3 * AC3_FRAME_NS, 4 * AC3_FRAME_NS],
        ),
    ] {
        let out = parse_ac3(vec![
            PipelinePacket::Segment(first),
            timed(&frames[..2].concat(), first_pts_ns),
            PipelinePacket::Segment(second),
            timed(&frames[2..].concat(), 0),
            PipelinePacket::Eos,
        ])
        .await;
        let frame_ns = ticks_to_ns(AC3_SAMPLES_PER_FRAME, 48_000);
        assert_eq!(frame_ns, AC3_FRAME_NS);
        assert_eq!(starts(&out)[..2], [first_pts_ns, first_pts_ns + frame_ns]);
        assert_eq!(starts(&out)[2..], second_starts);
    }
}

#[tokio::test]
async fn amrparse_sends_its_last_frame_ahead_of_a_loop_and_restarts_the_times() {
    const MAGIC: &[u8] = b"#!AMR\n";
    const FRAMES: u64 = 11;
    const FRAME_NS: u64 = 20_000_000;
    let file = std::fs::read(fixture_path("amr_nb_440hz_11frames.amr")).unwrap();
    let mut parser = AmrParse::new();
    parser
        .configure_pipeline(&sniff_caps(&file).unwrap())
        .unwrap();
    let mut out = CollectSink::default();
    let looped = Segment {
        base: TEN_SECONDS_NS,
        ..Segment::new()
    };
    for packet in [
        PipelinePacket::Segment(Segment::new()),
        timed(&file, TEN_SECONDS_NS),
        PipelinePacket::Segment(looped),
        timed(&file[MAGIC.len()..], 0),
        PipelinePacket::Eos,
    ] {
        parser.process(packet, &mut out).await.unwrap();
    }
    let loop_at = out
        .packets
        .iter()
        .position(|packet| matches!(packet, PipelinePacket::Segment(s) if *s == looped))
        .unwrap();
    let second_pass = Captured::from(CollectSink {
        packets: out.packets.split_off(loop_at),
    });
    let pass_from = |start_ns: u64| -> Vec<u64> {
        (0..FRAMES)
            .map(|frame| start_ns + frame * FRAME_NS)
            .collect()
    };
    // the sample entry goes out ahead of the first frame
    assert_eq!(starts(&out.into())[1..], pass_from(TEN_SECONDS_NS));
    assert_eq!(starts(&second_pass), pass_from(0));
}
