// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "linux", feature = "decklink"))]

use std::sync::Arc;
use std::time::Duration;

use g2g_core::graph::Graph;
use g2g_core::runtime::{run_graph, GraphNodeRef, SourceLoop};
use g2g_core::{
    AudioFormat, ClockSync, Frame, G2gError, MonotonicClock, PipelinePacket, PropError, PropValue,
    RawVideoFormat,
};
use g2g_plugins::capsfilter::CapsFilter;
use g2g_plugins::decklink::{AudioConnection, CapturedAudioPacket, InputEvent};
use g2g_plugins::decklinkaudiosrc::DeckLinkAudioSrc;
use g2g_plugins::decklinkvideosrc::DeckLinkVideoSrc;
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::registry::default_registry;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;
#[path = "common/decklink_board.rs"]
mod decklink_board;
use decklink_board::{
    captured, manual_board_time, mock_input_opener, mode, pcm_caps, send_from_board, EnabledAudio,
    ManualClock, SharedInputLog, BOARD_START_NS,
};

const TIMEOUT: Duration = Duration::from_secs(5);
const SAMPLE_FRAMES: u32 = 480;
const PACKET_DURATION_NS: u64 = 10_000_000;

fn video_on_mock(device: u32) -> (DeckLinkVideoSrc, SharedInputLog) {
    let log = SharedInputLog::default();
    let video = DeckLinkVideoSrc::with_opener(
        device,
        mock_input_opener(log.clone(), manual_board_time(&Arc::default())),
    );
    (video, log)
}

fn audio_on(device: u32) -> DeckLinkAudioSrc {
    let mut audio = DeckLinkAudioSrc::new();
    audio
        .set_property("device-number", PropValue::Int(i64::from(device)))
        .unwrap();
    audio
}

fn audio_packet(layout: (AudioFormat, u8), pts: u64, value: u8, no_signal: bool) -> InputEvent {
    let (format, channels) = layout;
    let byte_count =
        format.bytes_per_sample().unwrap() * usize::from(channels) * SAMPLE_FRAMES as usize;
    InputEvent::Audio(CapturedAudioPacket {
        samples: vec![value; byte_count],
        sample_frames: SAMPLE_FRAMES,
        hardware_time_ns: pts,
        no_signal,
    })
}

fn frames(sink: &CollectSink) -> Vec<&Frame> {
    assert!(matches!(sink.packets.last(), Some(PipelinePacket::Eos)));
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn registered_source_negotiates_s16_when_its_branch_is_first() {
    const DEVICE: u32 = 264101;
    const LAYOUT: (AudioFormat, u8) = (AudioFormat::PcmS16Le, 8);

    let (mut video, log) = video_on_mock(DEVICE);
    let display = mode("720p50");
    video
        .set_property("mode", PropValue::Str(display.name.into()))
        .unwrap();
    video
        .set_property("num-buffers", PropValue::Int(1))
        .unwrap();

    let registry = default_registry();
    let mut audio = registry
        .make_source("decklinkaudiosrc")
        .expect("audio source in registry");
    audio
        .set_property("device-number", PropValue::Int(i64::from(DEVICE)))
        .unwrap();
    audio
        .set_property("channels", PropValue::Uint(u64::from(LAYOUT.1)))
        .unwrap();
    audio
        .set_property("num-buffers", PropValue::Int(1))
        .unwrap();
    audio
        .set_property("connection", PropValue::Str("embedded".into()))
        .unwrap();

    let mut graph = Graph::new();
    let audio = graph.add_source(GraphNodeRef::Source(audio));
    let filter = graph.add_transform(GraphNodeRef::element(CapsFilter::new(pcm_caps(
        LAYOUT.0, LAYOUT.1,
    ))));
    let audio_sink = graph.add_sink(GraphNodeRef::element(FakeSink::new()));
    let video = graph.add_source(GraphNodeRef::Source(Box::new(video)));
    let video_sink = graph.add_sink(GraphNodeRef::element(FakeSink::new()));
    graph.link(audio, filter).unwrap();
    graph.link(filter, audio_sink).unwrap();
    graph.link(video, video_sink).unwrap();

    let events = vec![
        audio_packet(LAYOUT, BOARD_START_NS, 42, false),
        captured(display, RawVideoFormat::Uyvy, BOARD_START_NS, false),
    ];
    let (result, ()) = tokio::time::timeout(TIMEOUT, async {
        tokio::join!(
            run_graph(graph, &MonotonicClock, 4),
            send_from_board(&log, events)
        )
    })
    .await
    .expect("both branches finish");
    assert_eq!(result.unwrap().frames_consumed, 2);

    let log = log.lock().unwrap();
    assert_eq!((log.opens, log.starts, log.closes), (1, 1, 1));
    assert_eq!(
        log.audio,
        [EnabledAudio {
            format: LAYOUT.0,
            channels: LAYOUT.1,
            connection: Some(AudioConnection::Embedded),
            after_start: false,
        }]
    );
}

#[tokio::test]
async fn auto_video_shares_its_running_board_and_pts_with_audio() {
    const DEVICE: u32 = 264102;
    const LAYOUT: (AudioFormat, u8) = (AudioFormat::PcmS32Le, 2);

    let (mut video, log) = video_on_mock(DEVICE);
    video
        .set_property("connection", PropValue::Str("sdi".into()))
        .unwrap();
    video
        .set_property("drop-no-signal-frames", PropValue::Bool(true))
        .unwrap();
    video
        .set_property("num-buffers", PropValue::Int(2))
        .unwrap();
    let display = mode("ntsc");
    let frame_period = display.frame_duration_ns();
    let format = RawVideoFormat::Uyvy;
    let first = captured(display, format, BOARD_START_NS, false);
    let (caps, ()) = tokio::time::timeout(TIMEOUT, async {
        tokio::join!(video.intercept_caps(), send_from_board(&log, vec![first]))
    })
    .await
    .expect("video learns its mode");
    video.configure_pipeline(&caps.unwrap()).unwrap();

    let mut audio = audio_on(DEVICE);
    // Overflowing audio must not evict the video frame or a newer audio packet.
    audio
        .set_property("buffer-size", PropValue::Uint(1))
        .unwrap();
    audio
        .set_property("num-buffers", PropValue::Int(1))
        .unwrap();
    let caps = audio.intercept_caps().await.unwrap();
    audio.configure_pipeline(&caps).unwrap();

    let clock = Arc::new(ManualClock::default());
    const BASE_NS: u64 = 30_000_000;
    clock.set(BASE_NS + 100_000_000);
    let sync = ClockSync::new(clock, BASE_NS);
    video.set_clock_sync(sync.clone());
    audio.set_clock_sync(sync);

    let events = vec![
        audio_packet(LAYOUT, BOARD_START_NS, 1, false),
        audio_packet(LAYOUT, BOARD_START_NS + frame_period, 2, false),
        audio_packet(LAYOUT, BOARD_START_NS + frame_period * 2, 3, true),
        captured(display, format, BOARD_START_NS + frame_period, false),
    ];
    let mut video_sink = CollectSink::default();
    let mut audio_sink = CollectSink::default();
    let (audio_count, video_count, ()) = tokio::time::timeout(TIMEOUT, async {
        tokio::join!(
            audio.run(&mut audio_sink),
            video.run(&mut video_sink),
            send_from_board(&log, events)
        )
    })
    .await
    .expect("both branches finish");
    assert_eq!(audio_count, Ok(1));
    assert_eq!(video_count, Ok(2));

    let video = frames(&video_sink);
    let audio = frames(&audio_sink);
    assert_eq!(audio[0].timing.pts_ns, video[1].timing.pts_ns);
    assert_eq!(audio[0].timing.capture_ns, video[1].timing.capture_ns);
    assert_eq!(
        video[1].timing.pts_ns - video[0].timing.pts_ns,
        frame_period
    );
    assert_eq!(audio[0].timing.duration_ns, PACKET_DURATION_NS);
    assert_eq!(audio[0].sequence, 0);
    assert_eq!(
        audio[0].domain.require_system_slice("audio").unwrap(),
        vec![2; SAMPLE_FRAMES as usize * 8],
    );

    let log = log.lock().unwrap();
    assert_eq!((log.opens, log.starts, log.closes), (1, 1, 1));
    assert_eq!(
        log.audio,
        [EnabledAudio {
            format: LAYOUT.0,
            channels: LAYOUT.1,
            connection: Some(AudioConnection::Embedded),
            after_start: true,
        }]
    );
}

#[tokio::test]
async fn rejects_invalid_layout_and_missing_or_duplicate_companion() {
    const DEVICE: u32 = 264103;
    let mut audio = audio_on(DEVICE);
    assert_eq!(
        audio.set_property("channels", PropValue::Uint(6)),
        Err(PropError::Value)
    );
    assert!(matches!(
        audio.configure_pipeline(&pcm_caps(AudioFormat::PcmS16Le, 8)),
        Err(G2gError::CapsMismatch)
    ));
    let caps = audio.intercept_caps().await.unwrap();
    assert!(matches!(
        audio.configure_pipeline(&caps),
        Err(G2gError::NotConfigured)
    ));

    let (mut video, log) = video_on_mock(DEVICE);
    video
        .set_property("mode", PropValue::Str("720p50".into()))
        .unwrap();
    video.intercept_caps().await.unwrap();
    audio.configure_pipeline(&caps).unwrap();
    let mut duplicate = audio_on(DEVICE);
    assert!(matches!(
        duplicate.configure_pipeline(&caps),
        Err(G2gError::Hardware(_))
    ));
    drop(audio);
    duplicate.configure_pipeline(&caps).unwrap();
    assert_eq!(log.lock().unwrap().opens, 0);
}

#[tokio::test]
async fn audio_failure_and_release_leave_video_running() {
    const DEVICE: u32 = 264104;
    const STEREO: (AudioFormat, u8) = (AudioFormat::PcmS32Le, 2);
    const EIGHT: (AudioFormat, u8) = (AudioFormat::PcmS32Le, 8);

    let (mut video, log) = video_on_mock(DEVICE);
    let display = mode("720p50");
    video
        .set_property("mode", PropValue::Str(display.name.into()))
        .unwrap();
    video
        .set_property("num-buffers", PropValue::Int(1))
        .unwrap();
    let caps = video.intercept_caps().await.unwrap();
    video.configure_pipeline(&caps).unwrap();

    let mut failing = audio_on(DEVICE);
    failing
        .configure_pipeline(&pcm_caps(STEREO.0, STEREO.1))
        .unwrap();
    let failure = InputEvent::AudioFailed(G2gError::Hardware(g2g_core::HardwareError::Other));
    let mut sink = CollectSink::default();
    let (result, ()) = tokio::time::timeout(TIMEOUT, async {
        tokio::join!(failing.run(&mut sink), send_from_board(&log, vec![failure]))
    })
    .await
    .expect("the audio source ends");
    assert!(matches!(result, Err(G2gError::Hardware(_))));
    drop(failing);
    assert_eq!(log.lock().unwrap().audio_disables, 1);

    let mut replacement = audio_on(DEVICE);
    replacement
        .set_property("channels", PropValue::Uint(u64::from(EIGHT.1)))
        .unwrap();
    replacement
        .set_property("num-buffers", PropValue::Int(1))
        .unwrap();
    replacement
        .configure_pipeline(&pcm_caps(EIGHT.0, EIGHT.1))
        .unwrap();
    let events = vec![
        audio_packet(EIGHT, BOARD_START_NS, 7, false),
        captured(display, RawVideoFormat::Uyvy, BOARD_START_NS, false),
    ];
    let mut audio_sink = CollectSink::default();
    let mut video_sink = CollectSink::default();
    let (audio_count, video_count, ()) = tokio::time::timeout(TIMEOUT, async {
        tokio::join!(
            replacement.run(&mut audio_sink),
            video.run(&mut video_sink),
            send_from_board(&log, events)
        )
    })
    .await
    .expect("both branches finish");
    assert_eq!(audio_count, Ok(1));
    assert_eq!(video_count, Ok(1));
    let log = log.lock().unwrap();
    assert_eq!((log.opens, log.starts), (1, 1));
    assert_eq!(
        log.audio
            .iter()
            .map(|audio| audio.channels)
            .collect::<Vec<_>>(),
        [STEREO.1, EIGHT.1]
    );
}

#[tokio::test]
async fn audio_latency_follows_the_detected_video_mode() {
    const DEVICE: u32 = 264105;
    let (mut video, log) = video_on_mock(DEVICE);
    let detected = mode("1080p50");
    let format = RawVideoFormat::Uyvy;
    let events = vec![
        InputEvent::FormatChanged {
            mode: Some(detected),
            format: Some(format),
        },
        captured(detected, format, BOARD_START_NS, false),
    ];
    let (caps, ()) = tokio::time::timeout(TIMEOUT, async {
        tokio::join!(video.intercept_caps(), send_from_board(&log, events))
    })
    .await
    .expect("video learns its mode");
    video.configure_pipeline(&caps.unwrap()).unwrap();

    let mut audio = audio_on(DEVICE);
    let caps = audio.intercept_caps().await.unwrap();
    audio.configure_pipeline(&caps).unwrap();
    assert_eq!(audio.latency().min_ns, detected.frame_duration_ns());
    assert_eq!(video.latency().min_ns, detected.frame_duration_ns());
}
