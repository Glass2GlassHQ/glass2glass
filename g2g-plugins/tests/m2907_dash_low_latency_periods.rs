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
    aac_caps, audio_access_units, cmaf_mux, concat, end_inputs, listed_bytes, mux, read_mpd,
    template, Body,
};
#[path = "common/low_latency_dash.rs"]
mod low_latency_dash;
use low_latency_dash::{feed_interleaved, low_latency_sink, CHUNK_DURATION_MS};
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{splice_insert, splice_packet, Break};

use core::time::Duration;
use std::path::PathBuf;

use g2g_core::frame::FrameTiming;
use g2g_core::runtime::SourceLoop;
use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::mpd::Mpd;

type Frames = Vec<(Vec<u8>, FrameTiming)>;

const VIDEO: usize = 0;
const AUDIO: usize = 1;
const FRAMES_PER_SECOND: usize = GOP;

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2907", name)
}

fn updating_sink(dir: &std::path::Path, inputs: usize) -> (DashSink, u16) {
    let (mut sink, port) = low_latency_sink(dir, inputs);
    sink.set_property("minimum-update-period", PropValue::Uint(1000))
        .unwrap();
    for input in 0..inputs {
        sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
    }
    (sink, port)
}

// `seconds` of video with keyframes at exactly these frames
fn video_with_keyframes(seconds: usize, keyframes: &[usize]) -> Frames {
    let template = synthetic_aus(1);
    synthetic_aus(seconds)
        .into_iter()
        .enumerate()
        .map(|(index, (_, mut timing))| {
            timing.keyframe = keyframes.contains(&index);
            let bytes = &template[usize::from(!timing.keyframe)].0;
            (bytes.clone(), timing)
        })
        .collect()
}

async fn chunked_video(access_units: &Frames) -> Frames {
    let muxer = cmaf_mux().with_chunk_duration_ms(CHUNK_DURATION_MS);
    mux(muxer, &h264_caps(), access_units).await
}

async fn chunked_audio(seconds: usize) -> Frames {
    let muxer = cmaf_mux().with_chunk_duration_ms(CHUNK_DURATION_MS);
    let units = audio_access_units(seconds * FRAMES_PER_SECOND);
    mux(muxer, &aac_caps(), &units).await
}

fn period_starts(mpd: &Mpd) -> Vec<f64> {
    mpd.periods.iter().map(|period| period.start_secs).collect()
}

fn segment_seconds(mpd: &Mpd, period: usize, set: usize) -> Vec<f64> {
    let listed = template(&mpd.periods[period].adaptation_sets[set].representations[0]);
    listed
        .segments(0.0)
        .iter()
        .map(|segment| segment.duration as f64 / f64::from(listed.timescale))
        .collect()
}

#[tokio::test]
async fn a_late_keyframe_starts_a_period_in_every_track() {
    let dir = work_dir("late-keyframe");
    // one second apart, but 1.6 s from the second to the third
    let video = chunked_video(&video_with_keyframes(6, &[0, 25, 65, 90, 115, 140])).await;
    let audio = chunked_audio(6).await;
    let (mut sink, _) = updating_sink(&dir, 2);
    feed_interleaved(&mut sink, &[video.clone(), audio]).await;

    let live = read_mpd(&dir);
    assert!(live.dynamic);
    assert_eq!(period_starts(&live), [0.0, 2.6]);
    assert_eq!(segment_seconds(&live, 0, VIDEO), [1.0, 1.6]);
    let open = template(&live.periods[1].adaptation_sets[VIDEO].representations[0]);
    assert!(open.timeline.is_empty() && !open.availability_time_complete);
    assert_eq!((open.start_number, open.duration), (3, 90_000));
    assert_eq!(open.presentation_time_offset, 234_000);
    let open_audio = template(&live.periods[1].adaptation_sets[AUDIO].representations[0]);
    assert_eq!(open_audio.presentation_time_offset, 124_800);

    end_inputs(&mut sink, 2).await;
    let ended = read_mpd(&dir);
    assert_eq!(period_starts(&ended), [0.0, 2.6]);
    for set in [VIDEO, AUDIO] {
        let first: f64 = segment_seconds(&ended, 0, set).iter().sum();
        assert!((first - 2.6).abs() < 0.001, "set {set} ends at {first}");
    }
    let representation = &ended.periods[1].adaptation_sets[VIDEO].representations[0];
    let init = std::fs::read(dir.join("video_0_init.mp4")).unwrap();
    let packaged = listed_bytes(&dir, &ended, representation);
    assert!(concat(&video).ends_with(&packaged[init.len()..]));
}

#[tokio::test]
async fn a_splice_starts_a_period_whatever_the_segment_length() {
    let dir = work_dir("splice");
    // the encoder restarts its one second interval at the splice
    let keyframes = [0, 25, 50, 60, 85, 110, 135, 160];
    let video = chunked_video(&video_with_keyframes(7, &keyframes)).await;
    let audio = chunked_audio(7).await;
    let (mut sink, _) = low_latency_sink(&dir, 2);
    sink.set_property("splice-periods", PropValue::Bool(true))
        .unwrap();
    assert!(
        sink.configure_pipeline(VIDEO, &bytestream(ByteStreamEncoding::IsoBmff))
            .is_err(),
        "players never reload an MPD without a minimumUpdatePeriod"
    );
    let (mut sink, _) = updating_sink(&dir, 2);
    sink.set_property("splice-periods", PropValue::Bool(true))
        .unwrap();
    let ad_break = Break {
        secs: 2.0,
        auto_return: true,
    };
    let cue = splice_insert(7, 2.4, Some(ad_break));
    sink.process(VIDEO, splice_packet(cue, 0), &mut NullSink)
        .await
        .unwrap();
    feed_interleaved(&mut sink, &[video, audio]).await;

    let live = read_mpd(&dir);
    assert_eq!(period_starts(&live), [0.0, 2.4, 4.4]);
    assert_eq!(segment_seconds(&live, 0, VIDEO), [1.0, 1.0, 0.4]);
    assert_eq!(segment_seconds(&live, 1, VIDEO), [1.0, 1.0]);
    let open = template(&live.periods[2].adaptation_sets[VIDEO].representations[0]);
    assert_eq!((open.start_number, open.duration), (6, 90_000));
    end_inputs(&mut sink, 2).await;
}

#[tokio::test]
async fn dashsrc_plays_each_chunk_once_across_a_new_period() {
    let dir = work_dir("playback");
    let video = chunked_video(&video_with_keyframes(7, &[0, 25, 65, 90, 115, 140, 165])).await;
    let (mut sink, port) = updating_sink(&dir, 1);
    sink.set_property("suggested-presentation-delay", PropValue::Uint(1000))
        .unwrap();

    let start = tokio::time::Instant::now();
    // the first MPD needs the first segment, which the chunk after it closes
    let (joined, live) = video.split_at(6);
    feed_interleaved(&mut sink, &[joined.to_vec()]).await;
    let mut body = Body::default();
    let player = async {
        let mut src = DashSrc::new(format!("http://127.0.0.1:{port}/dash.mpd")).with_low_latency();
        src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
        src.run(&mut body).await.unwrap();
    };
    let encoder = async {
        for (index, (bytes, timing)) in live.iter().enumerate() {
            let at = Duration::from_millis(CHUNK_DURATION_MS) * (index as u32 + 1);
            tokio::time::sleep_until(start + at).await;
            sink.process(VIDEO, frame(bytes.clone(), *timing), &mut NullSink)
                .await
                .unwrap();
        }
        end_inputs(&mut sink, 1).await;
    };
    tokio::time::timeout(Duration::from_secs(30), async {
        tokio::join!(player, encoder)
    })
    .await
    .unwrap();

    // the init segment goes out once more when the Period changes
    let init = std::fs::read(dir.join("video_0_init.mp4")).unwrap();
    // the muxer sends the init segment with its first chunk
    let chunks: Vec<&[u8]> = video
        .iter()
        .map(|(bytes, _)| bytes.strip_prefix(init.as_slice()).unwrap_or(bytes))
        .collect();
    let mut played = Vec::new();
    let mut rest = body.0.as_slice();
    while !rest.is_empty() {
        if let Some(after_init) = rest.strip_prefix(init.as_slice()) {
            rest = after_init;
            continue;
        }
        let chunk = chunks
            .iter()
            .position(|bytes| rest.starts_with(bytes))
            .expect("a whole chunk");
        played.push(chunk);
        rest = &rest[chunks[chunk].len()..];
    }
    let joined_at = played[0];
    assert!(joined_at <= joined.len(), "joined at chunk {joined_at}");
    assert_eq!(played, (joined_at..video.len()).collect::<Vec<_>>());
}
