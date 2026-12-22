// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "dash", feature = "http-server"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{
    aac_caps, cmaf_mux, concat, dash_sink, end_inputs, feed, mux, read_mpd, template, ADTS_FRAME,
};
#[path = "common/http_client.rs"]
mod http_client;
use http_client::{dechunk, request, send_request, split_response, LOOPBACK};

use core::time::Duration;
use std::path::{Path, PathBuf};

use g2g_core::frame::FrameTiming;
use g2g_core::{ByteStreamEncoding, G2gError, MultiInputElement, PropValue};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::mp4muxn::Mp4MuxN;
use tokio::io::AsyncReadExt;
use tokio::net::TcpStream;

const TARGET_DURATION_SECS: u64 = 1;
const CHUNK_DURATION_MS: u64 = 200;
const CHUNKS_PER_SEGMENT: usize = 5;
const WAIT: Duration = Duration::from_secs(5);

type MuxedFrames = Vec<(Vec<u8>, FrameTiming)>;

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2849", name)
}

async fn chunked_track(access_units: &[(Vec<u8>, FrameTiming)]) -> MuxedFrames {
    let muxer = cmaf_mux().with_chunk_duration_ms(CHUNK_DURATION_MS);
    mux(muxer, &h264_caps(), access_units).await
}

fn low_latency_sink(dir: &Path, inputs: usize) -> (DashSink, u16) {
    let port = std::net::TcpListener::bind((LOOPBACK, 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut sink = dash_sink(dir, inputs, TARGET_DURATION_SECS);
    for (name, value) in [
        ("dynamic", PropValue::Bool(true)),
        ("low-latency", PropValue::Bool(true)),
        ("http-address", PropValue::Str(LOOPBACK.into())),
        ("http-port", PropValue::Uint(u64::from(port))),
    ] {
        sink.set_property(name, value).unwrap();
    }
    (sink, port)
}

async fn push(sink: &mut DashSink, frames: &[(Vec<u8>, FrameTiming)]) -> Result<(), G2gError> {
    for (bytes, timing) in frames {
        sink.process(0, frame(bytes.clone(), *timing), &mut NullSink)
            .await?;
    }
    Ok(())
}

async fn read_until(stream: &mut TcpStream, response: &mut Vec<u8>, expected: &[u8]) {
    let arrives = async {
        while !response.ends_with(expected) {
            assert_ne!(stream.read_buf(response).await.unwrap(), 0, "body ended");
        }
    };
    tokio::time::timeout(WAIT, arrives).await.unwrap();
}

#[tokio::test]
async fn a_client_receives_each_chunk_before_the_segment_is_whole() {
    let dir = work_dir("chunks");
    let track = chunked_track(&synthetic_aus(4)).await;
    assert_eq!(track.len(), 4 * CHUNKS_PER_SEGMENT);
    let (mut sink, port) = low_latency_sink(&dir, 1);
    // the first segment is whole and the first chunk of the second is in
    let second = &track[CHUNKS_PER_SEGMENT..2 * CHUNKS_PER_SEGMENT];
    feed(
        &mut sink,
        std::slice::from_ref(&track[..=CHUNKS_PER_SEGMENT].to_vec()),
    )
    .await;

    let mpd = read_mpd(&dir);
    let addressing = template(&mpd.periods[0].adaptation_sets[0].representations[0]);
    assert!(mpd.dynamic && addressing.timeline.is_empty());
    assert_eq!(addressing.start_number, 1);
    assert_eq!(
        addressing.duration,
        TARGET_DURATION_SECS * u64::from(addressing.timescale)
    );
    assert_eq!(addressing.availability_time_offset, Some(0.8));
    assert_eq!(
        mpd.time_shift_buffer_depth_secs,
        Some(TARGET_DURATION_SECS as f64)
    );
    assert!(!addressing.availability_time_complete);

    let mut client = send_request(port, "GET", "/video_0_00002.m4s").await;
    let mut response = Vec::new();
    let http_chunk_end = |chunk: &[u8]| [chunk, b"\r\n"].concat();
    read_until(&mut client, &mut response, &http_chunk_end(&second[0].0)).await;
    for chunk in &second[1..] {
        push(&mut sink, std::slice::from_ref(chunk)).await.unwrap();
        read_until(&mut client, &mut response, &http_chunk_end(&chunk.0)).await;
    }

    // the third segment does not exist yet, so its request is held and one further ahead is refused
    let third = tokio::spawn(async move { request(port, "GET", "/video_0_00003.m4s").await });
    let (far_head, _) = request(port, "GET", "/video_0_00004.m4s").await;
    assert!(far_head.starts_with("HTTP/1.1 404"), "{far_head}");
    assert!(!third.is_finished());

    push(&mut sink, &track[2 * CHUNKS_PER_SEGMENT..])
        .await
        .unwrap();
    client.read_to_end(&mut response).await.unwrap();
    let (head, body) = split_response(&response);
    assert!(head.contains("Transfer-Encoding: chunked"), "{head}");
    assert_eq!(dechunk(&body), concat(second));
    let (head, _) = tokio::time::timeout(WAIT, third).await.unwrap().unwrap();
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    let (head, whole) = request(port, "GET", "/video_0_00002.m4s").await;
    assert!(
        head.contains(&format!("Content-Length: {}", whole.len())),
        "{head}"
    );
    assert_eq!(whole, concat(second));

    let past_the_end =
        tokio::spawn(async move { request(port, "GET", "/video_0_00005.m4s").await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!past_the_end.is_finished());
    end_inputs(&mut sink, 1).await;
    let (head, _) = tokio::time::timeout(WAIT, past_the_end)
        .await
        .unwrap()
        .unwrap();
    assert!(head.starts_with("HTTP/1.1 404"), "{head}");
    let ended = read_mpd(&dir);
    let addressing = template(&ended.periods[0].adaptation_sets[0].representations[0]);
    assert!(!ended.dynamic && addressing.availability_time_complete);
    assert_eq!(addressing.segments(ended.duration_secs).len(), 4);
}

#[tokio::test]
async fn what_low_latency_cannot_serve_is_refused() {
    let mut early_keyframe = synthetic_aus(4);
    // the keyframes of the last two groups move from 2 s and 3 s to 2.6 s and 3.6 s
    let late = GOP * 3 / 5;
    for group in [2, 3] {
        let at = group * GOP;
        let (keyframe, delta) = (
            early_keyframe[at].0.clone(),
            early_keyframe[at + 1].0.clone(),
        );
        early_keyframe[at].0 = delta;
        early_keyframe[at].1.keyframe = false;
        early_keyframe[at + late].0 = keyframe;
        early_keyframe[at + late].1.keyframe = true;
    }
    let uneven = chunked_track(&early_keyframe).await;
    let unchunked = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(4)).await;
    for (name, track) in [("uneven", uneven), ("unchunked", unchunked)] {
        let (mut sink, _) = low_latency_sink(&work_dir(name), 1);
        sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
        assert_eq!(
            push(&mut sink, &track).await,
            Err(G2gError::CapsMismatch),
            "{name}"
        );
    }

    for (name, value, encoding) in [
        (
            "splice-periods",
            PropValue::Bool(true),
            ByteStreamEncoding::IsoBmff,
        ),
        (
            "scte-35",
            PropValue::Str("inband".into()),
            ByteStreamEncoding::IsoBmff,
        ),
        (
            "splice-periods",
            PropValue::Bool(false),
            ByteStreamEncoding::MpegTs,
        ),
    ] {
        let (mut sink, _) = low_latency_sink(&work_dir("refused"), 1);
        sink.set_property(name, value).unwrap();
        assert!(
            sink.configure_pipeline(0, &bytestream(encoding)).is_err(),
            "{name} {encoding:?}"
        );
    }

    let mut unserved = dash_sink(&work_dir("unserved"), 1, TARGET_DURATION_SECS);
    unserved
        .set_property("low-latency", PropValue::Bool(true))
        .unwrap();
    assert!(unserved
        .configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .is_err());
}

fn aac_access_units(first_pts_ns: u64, seconds: u64) -> MuxedFrames {
    const SAMPLES_PER_FRAME: u64 = 1024;
    const SAMPLE_RATE: u64 = 48_000;
    let start_ns = |index: u64| index * SAMPLES_PER_FRAME * 1_000_000_000 / SAMPLE_RATE;
    (0..seconds * SAMPLE_RATE / SAMPLES_PER_FRAME)
        .map(|index| {
            let pts_ns = first_pts_ns + start_ns(index);
            let timing = FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                duration_ns: start_ns(index + 1) - start_ns(index),
                keyframe: true,
                ..FrameTiming::default()
            };
            (ADTS_FRAME.to_vec(), timing)
        })
        .collect()
}

#[tokio::test]
async fn aac_beside_video_stays_on_schedule_for_ten_minutes() {
    const SECONDS: usize = 620;
    const AUDIO_START_NS: u64 = 100_000_000;
    // AAC fragments longer than a segment, so segments cut from the last cut alone would vary in length
    let audio_mux = Mp4MuxN::new(1)
        .with_cmaf(true)
        .with_fragment_duration_ms(2000)
        .with_chunk_duration_ms(CHUNK_DURATION_MS);
    let audio_units = aac_access_units(AUDIO_START_NS, SECONDS as u64);
    let tracks = [
        chunked_track(&synthetic_aus(SECONDS)).await,
        mux(audio_mux, &aac_caps(), &audio_units).await,
    ];
    let dir = work_dir("audio-video");
    let (mut sink, _) = low_latency_sink(&dir, tracks.len());
    let mut chunks = Vec::new();
    for (input, track) in tracks.iter().enumerate() {
        sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
        chunks.extend(track.iter().map(|chunk| (input, chunk)));
    }
    chunks.sort_by_key(|(_, (_, timing))| timing.pts_ns);
    for (input, (bytes, timing)) in chunks {
        sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
            .await
            .unwrap();
    }
    let live = read_mpd(&dir);
    end_inputs(&mut sink, tracks.len()).await;
    let ended = read_mpd(&dir);

    assert_eq!(live.periods[0].adaptation_sets.len(), tracks.len());
    let sets = live.periods[0]
        .adaptation_sets
        .iter()
        .zip(&ended.periods[0].adaptation_sets);
    for (live_set, ended_set) in sets {
        let computed = template(&live_set.representations[0]);
        let actual = template(&ended_set.representations[0]);
        // the video starts first, at zero, and both Representations count from there
        assert_eq!(computed.presentation_time_offset, 0);
        let id = &live_set.representations[0].id;
        let half_chunk_ticks = u64::from(computed.timescale) * CHUNK_DURATION_MS / 1000 / 2 + 1024;
        let segments = actual.segments(ended.duration_secs);
        assert!(segments.len() * computed.duration as usize / computed.timescale as usize > 600);
        let first_ticks = segments[0].time;
        for segment in segments {
            let expected = first_ticks + (segment.number - 1) * computed.duration;
            assert!(
                segment.time.abs_diff(expected) <= half_chunk_ticks,
                "{id} segment {} starts at {}, not {expected}",
                segment.number,
                segment.time
            );
        }
    }
}
