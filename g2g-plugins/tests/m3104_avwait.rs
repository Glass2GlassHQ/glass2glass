// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    AsyncElement, AudioFormat, Bus, BusMessage, Caps, ChannelLayout, Dim, G2gError, Interlace,
    PipelineClock, PixelAspect, PropValue, Rate, RawVideoFormat, Segment, TimecodeMeta,
};
use g2g_plugins::avwait::{AvWait, WaitGroup};
use g2g_plugins::registry::default_registry;

const MILLISECOND: u64 = 1_000_000;
const VIDEO_FRAME_NS: u64 = 40 * MILLISECOND;
const VIDEO_FRAMES: u64 = 25;
const AUDIO_RATE: u32 = 8000;
const AUDIO_BUFFER_NS: u64 = 100 * MILLISECOND;
const AUDIO_BUFFER_SAMPLES: usize = 800;
const AUDIO_BUFFERS: u64 = 10;

fn video_caps() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Gray8,
        width: Dim::Fixed(1),
        height: Dim::Fixed(1),
        framerate: Rate::Fixed(25 << 16),
        interlace: Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

fn audio_caps() -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 1,
        sample_rate: AUDIO_RATE,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

fn video_frame(index: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: index * VIDEO_FRAME_NS,
        duration_ns: VIDEO_FRAME_NS,
        ..Default::default()
    };
    let mut frame = Frame::from_system_bytes(vec![index as u8], timing, index);
    frame.meta.attach(TimecodeMeta {
        frames: index as u16,
        ..Default::default()
    });
    PipelinePacket::DataFrame(frame)
}

// each sample is its own index in the stream
fn audio_frame(index: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns: index * AUDIO_BUFFER_NS,
        duration_ns: AUDIO_BUFFER_NS,
        ..Default::default()
    };
    let first = index as usize * AUDIO_BUFFER_SAMPLES;
    let pcm: Vec<u8> = (first..first + AUDIO_BUFFER_SAMPLES)
        .flat_map(|sample| (sample as i16).to_le_bytes())
        .collect();
    PipelinePacket::DataFrame(Frame::from_system_bytes(pcm, timing, index))
}

struct Outcome {
    video: Vec<u64>,
    // pts in milliseconds, and the first and last sample
    audio: Vec<(u64, i16, i16)>,
    // whether it is dropping from there on, and the running time in milliseconds
    statuses: Vec<(bool, u64)>,
}

fn frames(sink: &CollectSink) -> impl Iterator<Item = &Frame> {
    sink.packets.iter().filter_map(|packet| match packet {
        PipelinePacket::DataFrame(frame) => Some(frame),
        _ => None,
    })
}

// `recording` changes ahead of the video frames named in `toggles`
async fn waited(
    properties: &[(&str, PropValue)],
    first_audio_buffer: u64,
    toggles: &[(u64, bool)],
) -> Outcome {
    let group = WaitGroup::new();
    let (bus, handle) = Bus::new(16);
    let mut video = AvWait::new(group.clone());
    let mut audio = AvWait::new(group.clone());
    video.set_bus(handle);
    for (name, value) in properties {
        video.set_property(name, value.clone()).unwrap();
        assert_eq!(audio.get_property(name).as_ref(), Some(value), "{name}");
    }
    video.configure_pipeline(&video_caps()).unwrap();
    audio.configure_pipeline(&audio_caps()).unwrap();
    let (mut video_out, mut audio_out) = (CollectSink::default(), CollectSink::default());
    let video_arm = async {
        for index in 0..VIDEO_FRAMES {
            if let Some((_, recording)) = toggles.iter().find(|(frame, _)| *frame == index) {
                group.set_recording(*recording);
            }
            video
                .process(video_frame(index), &mut video_out)
                .await
                .unwrap();
            tokio::task::yield_now().await;
        }
        video
            .process(PipelinePacket::Eos, &mut video_out)
            .await
            .unwrap();
    };
    let audio_arm = async {
        for index in first_audio_buffer..AUDIO_BUFFERS {
            audio
                .process(audio_frame(index), &mut audio_out)
                .await
                .unwrap();
        }
        audio
            .process(PipelinePacket::Eos, &mut audio_out)
            .await
            .unwrap();
    };
    tokio::join!(video_arm, audio_arm);
    let mut statuses = Vec::new();
    while let Some(message) = bus.try_recv() {
        if let BusMessage::AvWaitStatus {
            dropping,
            running_time_ns,
            ..
        } = message
        {
            statuses.push((dropping, running_time_ns / MILLISECOND));
        }
    }
    Outcome {
        video: frames(&video_out).map(|frame| frame.sequence).collect(),
        audio: frames(&audio_out)
            .map(|frame| {
                let bytes = frame.domain.as_system_slice().unwrap();
                let sample = |at: usize| i16::from_le_bytes([bytes[at], bytes[at + 1]]);
                let pts_ms = frame.timing.pts_ns / MILLISECOND;
                (pts_ms, sample(0), sample(bytes.len() - 2))
            })
            .collect(),
        statuses,
    }
}

fn running_time(target_ms: u64, end_ms: u64) -> [(&'static str, PropValue); 3] {
    [
        ("mode", PropValue::Str("running-time".into())),
        (
            "target-running-time",
            PropValue::Uint(target_ms * MILLISECOND),
        ),
        ("end-running-time", PropValue::Uint(end_ms * MILLISECOND)),
    ]
}

// the messages, timestamps and sizes gst-launch-1.0 1.28 `avwait` gives for these streams
#[tokio::test]
async fn a_running_time_span_is_cut_where_gstreamer_cuts_it() {
    let outcome = waited(&running_time(250, 610), 0, &[]).await;
    assert_eq!(outcome.video, (7..16).collect::<Vec<u64>>());
    assert_eq!(
        outcome.audio,
        [
            (280, 2240, 2399),
            (300, 2400, 3199),
            (400, 3200, 3999),
            (500, 4000, 4799),
            (600, 4800, 5119),
        ]
    );
    assert_eq!(outcome.statuses, [(false, 280), (true, 640)]);
}

#[tokio::test]
async fn timecodes_start_and_stop_both_streams() {
    let properties = [
        ("target-timecode", PropValue::Str("00:00:00:05".into())),
        ("end-timecode", PropValue::Str("00:00:00:10".into())),
    ];
    let outcome = waited(&properties, 0, &[]).await;
    assert_eq!(outcome.video, [5, 6, 7, 8, 9]);
    assert_eq!(outcome.audio, [(200, 1600, 2399), (300, 2400, 3199)]);
    assert_eq!(outcome.statuses, [(false, 200), (true, 400)]);
}

#[tokio::test]
async fn video_first_holds_video_until_the_audio_starts() {
    let properties = [("mode", PropValue::Str("video-first".into()))];
    let outcome = waited(&properties, 3, &[]).await;
    assert_eq!(outcome.video, (8..VIDEO_FRAMES).collect::<Vec<u64>>());
    assert_eq!(outcome.audio[0], (320, 2560, 3199));
    assert_eq!(outcome.audio.last(), Some(&(900, 7200, 7999)));
    assert_eq!(outcome.statuses, [(false, 320), (true, 1000)]);
}

#[tokio::test]
async fn recording_cuts_a_gap_out_of_both_streams() {
    let properties = [("mode", PropValue::Str("running-time".into()))];
    let outcome = waited(&properties, 0, &[(3, false), (4, true)]).await;
    let kept: Vec<u64> = (0..VIDEO_FRAMES).filter(|&index| index != 3).collect();
    assert_eq!(outcome.video, kept);
    assert_eq!(
        outcome.audio[..3],
        [(0, 0, 799), (100, 800, 959), (160, 1280, 1599)]
    );
    assert_eq!(
        outcome.statuses,
        [(false, 0), (true, 120), (false, 160), (true, 1000)]
    );
}

fn buffers(range: std::ops::Range<u64>) -> Vec<PipelinePacket> {
    range.map(audio_frame).collect()
}

fn pictures(range: std::ops::Range<u64>) -> Vec<PipelinePacket> {
    range.map(video_frame).collect()
}

// runs the first parts one after the other, then the last video and audio parts side by side
async fn after_a_flush(
    mode: &str,
    before: [Vec<PipelinePacket>; 2],
    video_packets: Vec<PipelinePacket>,
    audio_packets: Vec<PipelinePacket>,
    record_after_video_flush: bool,
) -> Vec<u64> {
    let group = WaitGroup::new();
    let mut video = AvWait::new(group.clone());
    let mut audio = AvWait::new(group.clone());
    video
        .set_property("mode", PropValue::Str(mode.into()))
        .unwrap();
    video.configure_pipeline(&video_caps()).unwrap();
    audio.configure_pipeline(&audio_caps()).unwrap();
    let (mut video_out, mut audio_out) = (CollectSink::default(), CollectSink::default());
    let [video_before, audio_before] = before;
    let earlier_video = async {
        for packet in video_before {
            video.process(packet, &mut video_out).await.unwrap();
        }
    };
    let earlier_audio = async {
        for packet in audio_before {
            audio.process(packet, &mut audio_out).await.unwrap();
        }
    };
    tokio::join!(earlier_video, earlier_audio);
    audio_out.packets.clear();
    let audio_arm = async {
        // slower than the video, so the video gets ahead of audio it starts behind
        for packet in audio_packets {
            audio.process(packet, &mut audio_out).await.unwrap();
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
        }
    };
    let video_arm = async {
        for packet in video_packets {
            tokio::task::yield_now().await;
            if matches!(packet, PipelinePacket::Flush) {
                group.set_recording(record_after_video_flush);
            }
            video.process(packet, &mut video_out).await.unwrap();
        }
    };
    let both = async { tokio::join!(audio_arm, video_arm) };
    tokio::time::timeout(std::time::Duration::from_secs(5), both)
        .await
        .expect("neither stream waits for good");
    frames(&audio_out)
        .map(|frame| frame.timing.pts_ns / MILLISECOND)
        .collect()
}

#[tokio::test]
async fn audio_parked_when_the_video_flushes_first_is_dropped() {
    for mode in ["running-time", "video-first"] {
        let before = [pictures(0..5), buffers(0..2)];
        let video = [vec![PipelinePacket::Flush], pictures(0..10)]
            .into_iter()
            .flatten()
            .collect();
        let audio = [buffers(60..63), vec![PipelinePacket::Flush], buffers(0..3)]
            .into_iter()
            .flatten()
            .collect();
        let passed = after_a_flush(mode, before, video, audio, true).await;
        assert_eq!(passed, [0, 100, 200], "{mode}");
    }
}

#[tokio::test]
async fn audio_that_flushes_first_waits_for_the_flushed_video() {
    for (record, expected) in [(true, vec![0, 100]), (false, vec![])] {
        for mode in ["running-time", "video-first"] {
            let before = [pictures(0..25), buffers(0..2)];
            let video = [
                pictures(25..28),
                vec![PipelinePacket::Flush],
                pictures(0..10),
            ]
            .into_iter()
            .flatten()
            .collect();
            let audio = [vec![PipelinePacket::Flush], buffers(0..2)]
                .into_iter()
                .flatten()
                .collect();
            let passed = after_a_flush(mode, before, video, audio, record).await;
            assert_eq!(passed, expected, "{mode} recording {record}");
        }
    }
}

#[tokio::test]
async fn a_seek_after_the_end_waits_for_the_flush_of_the_ended_video() {
    let before = [
        [pictures(0..25), vec![PipelinePacket::Eos]]
            .into_iter()
            .flatten()
            .collect(),
        [buffers(0..10), vec![PipelinePacket::Eos]]
            .into_iter()
            .flatten()
            .collect(),
    ];
    let video = [vec![PipelinePacket::Flush], pictures(0..10)]
        .into_iter()
        .flatten()
        .collect();
    let audio = [vec![PipelinePacket::Flush], buffers(0..2)]
        .into_iter()
        .flatten()
        .collect();
    let passed = after_a_flush("running-time", before, video, audio, false).await;
    assert!(passed.is_empty(), "{passed:?}");
}

#[tokio::test]
async fn a_flush_of_one_stream_stalls_neither() {
    for mode in ["running-time", "video-first"] {
        let before = || [pictures(0..5), buffers(0..2)];
        let flushed_audio = [vec![PipelinePacket::Flush], buffers(0..3)]
            .into_iter()
            .flatten()
            .collect();
        let passed = after_a_flush(mode, before(), pictures(5..200), flushed_audio, true).await;
        assert_eq!(passed, [0, 100, 200], "{mode}, audio flushed");

        let flushed_video = [vec![PipelinePacket::Flush], pictures(0..500)]
            .into_iter()
            .flatten()
            .collect();
        let passed = after_a_flush(mode, before(), flushed_video, buffers(2..200), true).await;
        assert_eq!(passed.last(), Some(&19_900), "{mode}, video flushed");

        let ended = [
            [pictures(0..5), vec![PipelinePacket::Eos]]
                .into_iter()
                .flatten()
                .collect(),
            buffers(0..2),
        ];
        let flushed_audio = [vec![PipelinePacket::Flush], buffers(0..1)]
            .into_iter()
            .flatten()
            .collect();
        let passed = after_a_flush(mode, ended, Vec::new(), flushed_audio, true).await;
        assert_eq!(passed, [0], "{mode}, audio flushed after the video ended");
    }
}

#[tokio::test]
async fn a_flush_later_than_the_frame_limit_is_not_a_second_seek() {
    for mode in ["running-time", "video-first"] {
        let before = || [pictures(0..5), buffers(0..2)];
        let video = [vec![PipelinePacket::Flush], pictures(250..280)]
            .into_iter()
            .flatten()
            .collect();
        let audio = [
            buffers(2..80),
            vec![PipelinePacket::Flush],
            buffers(100..103),
        ]
        .into_iter()
        .flatten()
        .collect();
        let passed = after_a_flush(mode, before(), video, audio, true).await;
        assert_eq!(passed, [10_000, 10_100, 10_200], "{mode}, audio late");

        let video = [
            pictures(5..80),
            vec![PipelinePacket::Flush],
            pictures(0..30),
        ]
        .into_iter()
        .flatten()
        .collect();
        let audio = [vec![PipelinePacket::Flush], buffers(0..12)]
            .into_iter()
            .flatten()
            .collect();
        let passed = after_a_flush(mode, before(), video, audio, true).await;
        let every_buffer: Vec<u64> = (0..12).map(|index| index * 100).collect();
        assert_eq!(passed, every_buffer, "{mode}, video late");
    }
}

#[tokio::test]
async fn a_target_in_the_second_loop_of_a_segment_starts_both_streams_there() {
    const LOOP_NS: u64 = 400 * MILLISECOND;
    let looped = |packets: fn(std::ops::Range<u64>) -> Vec<PipelinePacket>, count: u64| {
        let segment = |base| {
            PipelinePacket::Segment(Segment {
                base,
                stop: Some(LOOP_NS),
                ..Segment::new()
            })
        };
        [0, LOOP_NS]
            .into_iter()
            .flat_map(|base| core::iter::once(segment(base)).chain(packets(0..count)))
            .collect::<Vec<PipelinePacket>>()
    };
    let group = WaitGroup::new();
    let mut video = AvWait::new(group.clone());
    let mut audio = AvWait::new(group);
    for (name, value) in running_time(600, 760) {
        video.set_property(name, value).unwrap();
    }
    video.configure_pipeline(&video_caps()).unwrap();
    audio.configure_pipeline(&audio_caps()).unwrap();
    let (mut video_out, mut audio_out) = (CollectSink::default(), CollectSink::default());
    let audio_arm = async {
        for packet in looped(buffers, 4) {
            audio.process(packet, &mut audio_out).await.unwrap();
        }
    };
    let video_arm = async {
        for packet in looped(pictures, 10) {
            video.process(packet, &mut video_out).await.unwrap();
            tokio::task::yield_now().await;
        }
    };
    let both = async { tokio::join!(audio_arm, video_arm) };
    tokio::time::timeout(std::time::Duration::from_secs(5), both)
        .await
        .expect("neither stream waits for good");
    let pts_ms = |sink: &CollectSink| -> Vec<u64> {
        frames(sink)
            .map(|frame| frame.timing.pts_ns / MILLISECOND)
            .collect()
    };
    assert_eq!(pts_ms(&video_out), [200, 240, 280, 320]);
    assert_eq!(pts_ms(&audio_out), [200, 300]);
}

#[test]
fn an_end_before_the_target_and_bad_timecodes_are_refused() {
    let mut element = AvWait::new(WaitGroup::new());
    for (name, value) in running_time(500, 500) {
        element.set_property(name, value).unwrap();
    }
    let configured = element.configure_pipeline(&video_caps());
    assert!(matches!(configured, Err(G2gError::CapsMismatch)));
    for text in ["1:2:3", "00:60:00:00", "a:b:c:d", "0:0:0:0:0"] {
        let set = element.set_property("target-timecode", PropValue::Str(text.into()));
        assert!(set.is_err(), "{text}");
    }
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn launch_lines_link_the_second_stream_as_gstreamer_lines_do() {
    let folder = std::env::temp_dir();
    let path = |stream: &str| {
        let file = folder.join(format!("m3104-{}-{stream}", std::process::id()));
        file.to_str().unwrap().replace('\\', "/")
    };
    let (audio_path, video_path) = (path("audio"), path("video"));
    let audio = "audiotestsrc num-buffers=10 samplesperbuffer=800 samplerate=8000 channels=1";
    let video = "videotestsrc num-buffers=25 \
                 ! video/x-raw,format=I420,width=16,height=16,framerate=25/1";
    let wait = "avwait name=w mode=running-time target-running-time=250000000 \
                end-running-time=610000000";
    let (audio_sink, video_sink) = (
        format!("filesink location={audio_path}"),
        format!("filesink location={video_path}"),
    );
    for line in [
        format!("{audio} ! {wait} ! {audio_sink} {video} ! w. w. ! {video_sink}"),
        format!("{video} ! {wait} ! {video_sink} {audio} ! w.asink w.asrc ! {audio_sink}"),
        format!(
            "{wait} {audio} ! w.asink {video} ! w.vsink w.asrc ! {audio_sink} w.vsrc ! {video_sink}"
        ),
    ] {
        let graph = parse_launch(&default_registry(), &line).unwrap();
        run_graph(graph, &ZeroClock, 16).await.unwrap();
        let length = |path: &str| {
            let length = std::fs::metadata(path).unwrap().len();
            std::fs::remove_file(path).unwrap();
            length
        };
        assert_eq!(length(&video_path), 9 * 16 * 16 * 3 / 2, "{line}");
        assert_eq!(length(&audio_path), 360 * 8 * 2, "{line}");
    }
    for line in [
        format!("{video} ! {wait} ! fakesink {audio} ! w.asink"),
        format!("{video} ! {wait} ! fakesink {audio} ! w.sink_1 w.src_1 ! fakesink"),
    ] {
        assert!(parse_launch(&default_registry(), &line).is_err(), "{line}");
    }
}
