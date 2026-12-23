// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use collect_sink::{feed_in_chunks, CollectSink};
use dash_fixture::{aac_caps, audio_access_units, concat, mux};
use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, ByteStreamEncoding, Caps, PropValue};
use g2g_plugins::mp4demux::Mp4Demux;
use g2g_plugins::mp4muxn::Mp4MuxN;
use hls_mux_fixture::{h264_caps, synthetic_aus};

type AccessUnits = Vec<(Vec<u8>, FrameTiming)>;

const MS: u64 = 1_000_000;
const SAMPLE_RATE: u64 = 48_000;
const AAC_FRAME_SAMPLES: u64 = 1024;
const AAC_FRAME_NS: u64 = AAC_FRAME_SAMPLES * 1_000_000_000 / SAMPLE_RATE;
// a tick of the 48 kHz and 90 kHz timescales, rounded up
const TICK_NS: u64 = 21_000;

fn layouts() -> [(&'static str, Mp4MuxN); 5] {
    let cmaf = || {
        Mp4MuxN::new(1)
            .with_cmaf(true)
            .with_fragment_duration_ms(500)
    };
    [
        ("progressive", Mp4MuxN::new(1).with_fragmented(false)),
        ("one fragment per frame", Mp4MuxN::new(1)),
        ("batched", Mp4MuxN::new(1).with_fragment_duration_ms(500)),
        ("cmaf", cmaf()),
        ("cmaf chunks", cmaf().with_chunk_duration_ms(100)),
    ]
}

fn timed(units: AccessUnits, timing_of: impl Fn(u64) -> (u64, u64)) -> AccessUnits {
    (0u64..)
        .zip(units)
        .map(|(index, (bytes, timing))| {
            let (pts_ns, duration_ns) = timing_of(index);
            let timing = FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                duration_ns,
                ..timing
            };
            (bytes, timing)
        })
        .collect()
}

async fn read_back(file: &[u8], stream: &str) -> Vec<FrameTiming> {
    let mut demux = Mp4Demux::new();
    demux
        .set_property("stream", PropValue::Str(stream.into()))
        .unwrap();
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Mp4,
        })
        .unwrap();
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut demux, file, &mut sink).await;
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing),
            _ => None,
        })
        .collect()
}

async fn written(
    caps: &Caps,
    stream: &str,
    units: &AccessUnits,
    mux_: Mp4MuxN,
) -> Vec<FrameTiming> {
    let file = concat(&mux(mux_, caps, units).await);
    read_back(&file, stream).await
}

fn assert_same_times(layout: &str, read: &[FrameTiming], units: &AccessUnits, tolerance_ns: u64) {
    assert_eq!(read.len(), units.len(), "{layout}");
    for (index, (read, (_, sent))) in read.iter().zip(units).enumerate() {
        assert!(
            read.pts_ns.abs_diff(sent.pts_ns) <= tolerance_ns,
            "{layout}: frame {index} is written at {} ns and was sent at {} ns",
            read.pts_ns,
            sent.pts_ns
        );
    }
}

// aacparse gives every frame its nominal duration, and the frames after lost data a later pts
#[tokio::test]
async fn sound_after_lost_frames_keeps_its_time() {
    const LOST_AFTER: u64 = 40;
    const LOST_FRAMES: u64 = 95;
    let units = timed(audio_access_units(80), |index| {
        let lost = if index < LOST_AFTER { 0 } else { LOST_FRAMES };
        let samples = (index + lost) * AAC_FRAME_SAMPLES;
        (samples * 1_000_000_000 / SAMPLE_RATE, AAC_FRAME_NS)
    });
    for (layout, mux) in layouts() {
        let read = written(&aac_caps(), "aac", &units, mux).await;
        assert_same_times(layout, &read, &units, 2 * TICK_NS);
        assert!(
            read.last().unwrap().duration_ns.abs_diff(AAC_FRAME_NS) <= TICK_NS,
            "{layout}: the last frame keeps the duration it came with"
        );
    }
}

#[tokio::test]
async fn pictures_after_dropped_ones_keep_their_time() {
    // every fourth picture of a 25 fps stream is dropped
    let units = timed(synthetic_aus(3), |index| {
        ((index + index / 3) * 40 * MS, 40 * MS)
    });
    for (layout, mux) in layouts() {
        let read = written(&h264_caps(), "h264", &units, mux).await;
        assert_same_times(layout, &read, &units, 2 * TICK_NS);
    }
}

#[tokio::test]
async fn pictures_closer_than_their_duration_do_not_drift() {
    let units = timed(synthetic_aus(3), |index| (index * 38 * MS, 40 * MS));
    for (layout, mux) in layouts() {
        let read = written(&h264_caps(), "h264", &units, mux).await;
        // the first pictures stay within the grain of a millisecond timestamp
        assert_same_times(layout, &read, &units, MS + TICK_NS);
    }
}

#[tokio::test]
async fn millisecond_timestamps_leave_even_durations() {
    let units = timed(audio_access_units(200), |index| {
        let exact_ns = index * AAC_FRAME_NS;
        (exact_ns / MS * MS, AAC_FRAME_NS)
    });
    for (layout, mux) in layouts() {
        let read = written(&aac_caps(), "aac", &units, mux).await;
        assert_same_times(layout, &read, &units, MS + TICK_NS);
        assert!(
            read.iter()
                .all(|frame| frame.duration_ns.abs_diff(AAC_FRAME_NS) <= TICK_NS),
            "{layout}: every frame lasts 1024 samples"
        );
    }
}
