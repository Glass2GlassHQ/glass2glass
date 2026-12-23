// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// reads what tools/mpegh-fixtures.sh fetches, and skips without it
#![cfg(feature = "mpegh")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/mpegh_decode.rs"]
mod mpegh_decode;
#[path = "common/mpegh_fixtures.rs"]
mod mpegh_fixtures;

use g2g_core::frame::{FrameTiming, PipelinePacket};

use mpegh_decode::{decode_mpegh, pcm_bytes, CICP_STEREO};
use mpegh_fixtures::{
    data_frames, demux_mp4_audio, demux_ts_mpegh, mpegh_fixture, MHA1_MP4, STEREO_MP4,
};

// one nanosecond for each access unit of these short streams
const ROUNDING_NS: u64 = 1_000;

struct Decoded {
    samples: Vec<u8>,
    start_times_ns: Vec<u64>,
}

async fn decode(demuxed: &[PipelinePacket], timed: impl Fn(usize) -> bool) -> Decoded {
    let mut packets: Vec<PipelinePacket> = demuxed
        .iter()
        .filter(|packet| !matches!(packet, PipelinePacket::Segment(_)))
        .map(PipelinePacket::share)
        .collect();
    let frames = packets.iter_mut().filter_map(|packet| match packet {
        PipelinePacket::DataFrame(frame) => Some(frame),
        _ => None,
    });
    for (index, frame) in frames.enumerate() {
        if !timed(index) {
            frame.timing.pts_ns = FrameTiming::PTS_NONE;
            frame.timing.dts_ns = FrameTiming::PTS_NONE;
        }
    }
    let decoded = decode_mpegh(&packets, CICP_STEREO).await;
    Decoded {
        start_times_ns: data_frames(&decoded)
            .iter()
            .map(|(_, timing)| timing.pts_ns)
            .collect(),
        samples: pcm_bytes(&decoded),
    }
}

fn assert_same_sound(untimed: &Decoded, timed: &Decoded, tolerance_ns: u64, file: &str) {
    assert!(!timed.samples.is_empty());
    assert!(
        untimed.samples == timed.samples,
        "{file}: {} bytes decoded, {} with timestamps",
        untimed.samples.len(),
        timed.samples.len()
    );
    assert_eq!(untimed.start_times_ns.len(), timed.start_times_ns.len());
    let first_timed_ns = timed.start_times_ns[0];
    for (untimed_ns, timed_ns) in untimed.start_times_ns.iter().zip(&timed.start_times_ns) {
        assert!(
            untimed_ns.abs_diff(timed_ns - first_timed_ns) <= tolerance_ns,
            "{file}: {untimed_ns} ns, {timed_ns} ns with timestamps from {first_timed_ns} ns"
        );
    }
}

#[tokio::test]
async fn access_units_without_timestamps_decode_one_after_the_other() {
    // two frames ahead of the stamped one: the mhaC box of a raw stream, and an access unit
    const ONLY_STAMPED_FRAME: usize = 2;
    for (file, stream) in [(STEREO_MP4, "mpegh"), (MHA1_MP4, "mpegh-raw")] {
        let Some(mp4) = mpegh_fixture(file) else {
            continue;
        };
        let demuxed = demux_mp4_audio(mp4, stream).await;
        let timed = decode(&demuxed, |_| true).await;
        for untimed in [
            decode(&demuxed, |_| false).await,
            decode(&demuxed, |index| index == ONLY_STAMPED_FRAME).await,
        ] {
            assert_same_sound(&untimed, &timed, ROUNDING_NS, file);
        }
    }
}

#[tokio::test]
async fn access_units_cut_across_untimed_buffers_decode_one_after_the_other() {
    // 90 kHz
    const TS_CLOCK_TICK_NS: u64 = 11_112;
    const STEREO_TS: &str = "mpegh_cicp_02_baseline_32kbps_cont_2000.ts";
    let Some(ts) = mpegh_fixture(STEREO_TS) else {
        return;
    };
    let demuxed = demux_ts_mpegh(&ts).await;
    let timed = decode(&demuxed, |_| true).await;
    let untimed = decode(&demuxed, |_| false).await;
    assert_same_sound(&untimed, &timed, TS_CLOCK_TICK_NS, STEREO_TS);
}
