// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// the timestamps in the bytes, which `m3147` does not look at. The expected values are what gst 1.28 `rtpopuspay` sends
#![cfg(all(feature = "std", feature = "udp-egress"))]

use g2g_core::rtp::RtpHeader;
use g2g_core::{Caps, Segment};
use g2g_plugins::registry::default_registry;

#[path = "common/raw_convert.rs"]
mod raw_convert;
#[path = "common/registered_elements.rs"]
mod registered_elements;
mod stream_events;

use stream_events::jobs::block_on;
use stream_events::media::{all_media, Media, Unit};
use stream_events::run::{run_transform, Step};
use stream_events::scenario::{later, port_frames};

// with the stream each takes and its RTP clock rate
const PAYLOADERS: [(&str, &str, u128); 4] = [
    ("rtph264pay", "h264", 90_000),
    ("rtph265pay", "h265", 90_000),
    ("rtpopuspay", "opus", 48_000),
    ("rtpmp4gpay", "aac", 44_100),
];
const LATE_START_NS: u64 = 5_000_000_000;

// one per frame, in clock ticks after the first
fn sent_ticks(payloader: &str, caps: &Caps, steps: &[Step]) -> Vec<i64> {
    let element = default_registry()
        .make_element(payloader)
        .expect("a registered payloader");
    let events = block_on(run_transform(element, caps, steps)).expect("the payloader runs");
    let mut timestamps: Vec<u32> = port_frames(&events)
        .iter()
        .map(|frame| {
            let packet = frame.bytes.as_ref().expect("a packet in system memory");
            RtpHeader::parse(packet)
                .expect("an RTP packet")
                .header
                .timestamp
        })
        .collect();
    timestamps.dedup();
    let first = timestamps[0];
    timestamps
        .into_iter()
        .map(|timestamp| i64::from(timestamp.wrapping_sub(first) as i32))
        .collect()
}

fn units(units: &[Unit]) -> impl Iterator<Item = Step> + '_ {
    units.iter().cloned().map(Step::Unit)
}

fn check_every_payloader(
    second_pass_starts_ns: u64,
    between: impl Fn(&Media) -> Vec<Step>,
    expected: impl Fn(&[i64], i64) -> Vec<i64>,
) {
    let media = block_on(all_media(&default_registry()));
    for (payloader, stream, clock_hz) in PAYLOADERS {
        let media = media
            .iter()
            .find(|media| media.name == stream)
            .expect(stream);
        let mut plain_steps: Vec<Step> = units(&media.units).collect();
        plain_steps.push(Step::Eos);
        let plain = sent_ticks(payloader, &media.caps, &plain_steps);
        assert!(plain.len() > 2, "{payloader} sent {plain:?}");

        let mut steps: Vec<Step> = units(&media.units).collect();
        steps.extend(between(media));
        steps.extend(units(&later(&media.units, second_pass_starts_ns)));
        steps.push(Step::Eos);
        let sent = sent_ticks(payloader, &media.caps, &steps);
        let pass_ticks = (u128::from(media.end_ns()) * clock_hz + 500_000_000) / 1_000_000_000;
        let expected = expected(&plain, pass_ticks as i64);
        assert_eq!(sent.len(), expected.len(), "{payloader}");
        for (sent, expected) in sent.iter().zip(&expected) {
            assert!(
                sent.abs_diff(*expected) <= 1,
                "{payloader} sent {sent}, expected {expected}"
            );
        }
    }
}

#[test]
fn rtp_timestamps_go_on_over_a_loop() {
    check_every_payloader(
        0,
        |media| {
            vec![Step::Segment(Segment {
                base: media.end_ns(),
                ..Segment::new()
            })]
        },
        |plain, pass_ticks| {
            let second = plain.iter().map(|ticks| ticks + pass_ticks);
            plain.iter().copied().chain(second).collect()
        },
    );
}

#[test]
fn rtp_timestamps_go_on_at_a_segment_from_a_later_position() {
    check_every_payloader(
        LATE_START_NS,
        |media| {
            vec![Step::Segment(Segment {
                base: media.end_ns(),
                start: LATE_START_NS,
                ..Segment::new()
            })]
        },
        |plain, pass_ticks| {
            let second = plain.iter().map(|ticks| ticks + pass_ticks);
            plain.iter().copied().chain(second).collect()
        },
    );
}

#[test]
fn rtp_timestamps_start_over_at_a_flushing_seek() {
    check_every_payloader(
        LATE_START_NS,
        |_| {
            vec![
                Step::Flush,
                Step::Segment(Segment {
                    start: LATE_START_NS,
                    ..Segment::new()
                }),
            ]
        },
        |plain, _| plain.iter().chain(plain).copied().collect(),
    );
}
