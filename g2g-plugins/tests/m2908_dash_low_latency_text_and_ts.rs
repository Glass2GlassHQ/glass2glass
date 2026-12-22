// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "dash", feature = "http-server"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, h264_caps, synthetic_aus, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{
    aac_caps, audio_access_units, cmaf_mux, concat, end_inputs, listed_bytes, mux, read_mpd,
    template, text_cues,
};
#[path = "common/ts_av_fixture.rs"]
mod ts_av_fixture;
use ts_av_fixture::{mux_av_ts, with_parameter_sets};
#[path = "common/low_latency_dash.rs"]
mod low_latency_dash;
use low_latency_dash::{
    aac_access_units, feed_interleaved, low_latency_sink, CHUNK_DURATION_MS, TARGET_DURATION_SECS,
};
#[path = "common/http_client.rs"]
mod http_client;
use http_client::{dechunk, request, send_request, split_response};

use core::time::Duration;
use std::path::PathBuf;

use g2g_core::{ByteStreamEncoding, Caps, MultiInputElement, PropValue, TextFormat};
use g2g_plugins::tsmuxn::TsMux;
use tokio::io::AsyncReadExt;

const WAIT: Duration = Duration::from_secs(5);
const TS_CLOCK_HZ: u64 = 90_000;
// what tsmux adds to every timestamp it writes at a variable bit rate
const DECODER_DELAY_TICKS: u64 = 9_000;

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2908", name)
}

#[tokio::test]
async fn each_cue_is_listed_as_soon_as_it_arrives() {
    let dir = work_dir("text");
    let chunked = || cmaf_mux().with_chunk_duration_ms(CHUNK_DURATION_MS);
    let video = mux(chunked(), &h264_caps(), &synthetic_aus(4)).await;
    let cues = Caps::Text {
        format: TextFormat::Utf8,
    };
    // cues of half a second at 0, 1, 2 and 3 s, with an empty sample in each gap
    let text = mux(chunked(), &cues, &text_cues(4)).await;
    let (mut sink, port) = low_latency_sink(&dir, 2);
    sink.set_property("minimum-update-period", PropValue::Uint(500))
        .unwrap();
    for input in 0..2 {
        sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
    }
    feed_interleaved(&mut sink, &[video, text.clone()]).await;

    let live = read_mpd(&dir);
    assert!(live.dynamic);
    assert_eq!(live.time_shift_buffer_depth_secs, Some(3.0));
    let sets = &live.periods[0].adaptation_sets;
    assert!(template(&sets[0].representations[0]).timeline.is_empty());
    let text_representation = &sets[1].representations[0];
    let addressing = template(text_representation);
    assert!(addressing.availability_time_complete);
    assert_eq!(addressing.availability_time_offset, Some(0.5));
    let timescale = u64::from(addressing.timescale);
    let listed: Vec<u64> = addressing.segments(0.0).iter().map(|s| s.time).collect();
    let half_seconds = |count: u64| {
        (0..count)
            .map(|half| half * timescale / 2)
            .collect::<Vec<_>>()
    };
    assert_eq!(listed, half_seconds(7));
    assert_eq!(
        listed_bytes(&dir, &live, text_representation),
        concat(&text)
    );
    let (head, _) = request(port, "GET", "/text_1_00007.m4s").await;
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    end_inputs(&mut sink, 2).await;

    let (mut sink, _) = low_latency_sink(&work_dir("text-without-updates"), 1);
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let (bytes, timing) = text[0].clone();
    let packet = hls_mux_fixture::frame(bytes, timing);
    let pushed = sink
        .process(0, packet, &mut hls_mux_fixture::NullSink)
        .await;
    assert!(pushed.is_err(), "players find cues by reloading the MPD");
}

#[tokio::test]
async fn a_transport_stream_segment_is_served_frame_by_frame() {
    let dir = work_dir("ts");
    // a video frame, then an audio frame of the same length
    const FRAMES: usize = 2 * GOP;
    let video = with_parameter_sets(synthetic_aus(3));
    let ts = mux_av_ts(&video, &audio_access_units(3 * GOP)).await;
    let (mut sink, port) = low_latency_sink(&dir, 1);
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    feed_interleaved(&mut sink, &[ts[..=FRAMES].to_vec()]).await;

    let live = read_mpd(&dir);
    let addressing = template(&live.periods[0].adaptation_sets[0].representations[0]);
    assert_eq!(addressing.media, "$RepresentationID$_$Number%05d$.ts");
    assert_eq!(addressing.duration, TARGET_DURATION_SECS * TS_CLOCK_HZ);
    assert_eq!(addressing.presentation_time_offset, DECODER_DELAY_TICKS);
    // one 25 fps frame short of the segment
    assert_eq!(addressing.availability_time_offset, Some(0.96));
    assert!(!addressing.availability_time_complete);

    let mut client = send_request(port, "GET", "/video_0_00002.ts").await;
    let mut response = Vec::new();
    let first_frame_arrives = async {
        while !response.ends_with(&[ts[FRAMES].0.as_slice(), b"\r\n"].concat()) {
            assert_ne!(client.read_buf(&mut response).await.unwrap(), 0);
        }
    };
    tokio::time::timeout(WAIT, first_frame_arrives)
        .await
        .unwrap();
    feed_interleaved(&mut sink, &[ts[FRAMES + 1..].to_vec()]).await;
    client.read_to_end(&mut response).await.unwrap();
    let (_, body) = split_response(&response);
    assert_eq!(dechunk(&body), concat(&ts[FRAMES..2 * FRAMES]));

    end_inputs(&mut sink, 1).await;
    let ended = read_mpd(&dir);
    let addressing = template(&ended.periods[0].adaptation_sets[0].representations[0]);
    assert_eq!(addressing.segments(ended.duration_secs).len(), 3);
}

#[tokio::test]
async fn aac_in_a_transport_stream_stays_on_schedule() {
    const SECONDS: u64 = 300;
    let dir = work_dir("ts-audio");
    let ts = mux(TsMux::new(1), &aac_caps(), &aac_access_units(0, SECONDS)).await;
    let (mut sink, _) = low_latency_sink(&dir, 1);
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    feed_interleaved(&mut sink, &[ts]).await;
    let live = read_mpd(&dir);
    end_inputs(&mut sink, 1).await;
    let ended = read_mpd(&dir);
    let computed = template(&live.periods[0].adaptation_sets[0].representations[0]);
    let actual = template(&ended.periods[0].adaptation_sets[0].representations[0]);
    let segments = actual.segments(ended.duration_secs);
    assert!(segments.len() > 280);
    let frame_ticks = 1024 * TS_CLOCK_HZ / 48_000;
    for segment in segments {
        let expected = DECODER_DELAY_TICKS + (segment.number - 1) * computed.duration;
        assert!(segment.time.abs_diff(expected) <= frame_ticks);
    }
}
