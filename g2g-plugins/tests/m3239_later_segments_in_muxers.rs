// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls"))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/flv_tags.rs"]
mod flv_tags;
#[path = "common/hls_discontinuity.rs"]
mod hls_discontinuity;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use std::path::Path;

use collect_sink::CollectSink;
use dash_fixture::{aac_caps, concat, work_dir, ADTS_FRAME};
use flv_tags::{flv_tags, TAG_AUDIO, TAG_VIDEO};
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::DynMultiInputElement;
use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{AsyncElement, AudioFormat, Caps, ChannelLayout, PropValue, Segment, TextFormat};
use g2g_plugins::hlssink::HlsSink;
use g2g_plugins::mpegts::{TsDemuxer, STREAM_TYPE_H264, TS_PACKET_LEN};
use g2g_plugins::registry::default_registry;
use g2g_plugins::scte35::{shift_pts_adjustment, splice_null};
use g2g_plugins::splitmuxsink::SplitMuxSink;
use hls_discontinuity::{
    assert_plays_segments, complete_playlist, AUDIO_FRAMES, DISCONTINUITY, MAIN, OTHER_PIDS,
    VIDEO_FRAMES,
};
use hls_mux_fixture::{frame, h264_caps, synthetic_aus, CaptureSink, NullSink, FRAME_25FPS_NS};
use launch::launch_path;
use separate_audio::{presented_frames, FirstFrame};

const SECOND_NS: u64 = 1_000_000_000;
const AAC_FRAME_NS: u64 = 1024 * SECOND_NS / 48_000;
const AAC_FRAMES: u64 = 48;

type Units = Vec<(Vec<u8>, FrameTiming)>;

fn audio(count: u64) -> Units {
    (0..count)
        .map(|index| {
            let timing = FrameTiming {
                pts_ns: ticks_to_ns(index * 1024, 48_000),
                duration_ns: AAC_FRAME_NS,
                keyframe: true,
                ..FrameTiming::default()
            };
            (ADTS_FRAME.to_vec(), timing)
        })
        .collect()
}

fn later(units: &Units, by_ns: u64) -> Units {
    let mut units = units.clone();
    for (_, timing) in &mut units {
        timing.pts_ns += by_ns;
        timing.map_dts(|dts_ns| dts_ns + by_ns);
    }
    units
}

fn with_decode_lead(mut units: Units, lead_ns: u64) -> Units {
    for (_, timing) in &mut units {
        timing.dts_ns = timing.pts_ns - lead_ns;
    }
    units
}

// what every input gets, each on the timestamps of the input's own media
struct Pass {
    segment: Segment,
    inputs: Vec<Units>,
}

fn pass(start: u64, base: u64, inputs: &[Units]) -> Pass {
    Pass {
        segment: Segment {
            start,
            base,
            ..Segment::new()
        },
        inputs: inputs.iter().map(|units| later(units, start)).collect(),
    }
}

async fn feed(mux: &mut dyn DynMultiInputElement, passes: Vec<Pass>, out: &mut CaptureSink) {
    let inputs = passes[0].inputs.len();
    for Pass { segment, inputs } in passes {
        for (input, units) in inputs.into_iter().enumerate() {
            let segment = PipelinePacket::Segment(segment);
            mux.process(input, segment, out).await.unwrap();
            for (bytes, timing) in units {
                mux.process(input, frame(bytes, timing), out).await.unwrap();
            }
        }
    }
    for input in 0..inputs {
        mux.process(input, PipelinePacket::Eos, out).await.unwrap();
    }
}

async fn muxed(name: &str, caps: &[Caps], passes: Vec<Pass>) -> Vec<u8> {
    let mut mux = default_registry().make_muxer(name, caps.len()).unwrap();
    for (input, caps) in caps.iter().enumerate() {
        mux.configure_pipeline(input, caps).unwrap();
    }
    let mut out = CaptureSink::default();
    feed(mux.as_mut(), passes, &mut out).await;
    concat(&out.frames)
}

async fn read_back(dir: &Path, bytes: &[u8], demuxer: &str, stream: &str) -> Vec<FirstFrame> {
    let path = dir.join("muxed");
    std::fs::write(&path, bytes).unwrap();
    let location = launch_path(&path);
    let line = format!("filesrc location={location} ! {demuxer} stream={stream} ! {{sink}}");
    let presented = presented_frames(&line).await;
    presented.into_values().next().expect("a stream")
}

const STREAM_MUXERS: [(&str, &str); 5] = [
    ("mpegtsmux", "tsdemux"),
    ("matroskamux", "matroskademux"),
    ("flvmux", "flvdemux"),
    ("mp4mux", "qtdemux"),
    ("mp4mux fragment-duration=200", "qtdemux"),
];

#[tokio::test]
async fn a_recorded_hls_stream_plays_on_over_its_discontinuities() {
    let dir = work_dir("m3239", "hls");
    let entries = [MAIN, DISCONTINUITY, OTHER_PIDS, DISCONTINUITY, MAIN];
    let uri = complete_playlist(&dir, &entries);
    let recorded = launch_path(&dir.join("recorded"));
    for (muxer, demuxer) in STREAM_MUXERS {
        let line = format!(
            "hlssrc location={uri} ! tsdemux name=d \
             d. ! h264parse ! {muxer} name=m ! filesink location={recorded} \
             d. ! aacparse ! m."
        );
        launch::try_run(&launch::registry(), &line).await.unwrap();
        for (stream, kind, count) in [
            ("h264", "video", VIDEO_FRAMES),
            ("aac", "audio", AUDIO_FRAMES),
        ] {
            let line =
                format!("filesrc location={recorded} ! {demuxer} stream={stream} ! {{sink}}");
            let presented = presented_frames(&line).await;
            println!("{muxer} {stream}");
            assert_plays_segments(&presented[kind], &[0, 1, 2], count);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// the audio of each pass is longer than the pass, so the first frames of the next one overlap it
#[tokio::test]
async fn audio_and_video_stay_in_step_behind_a_later_segment() {
    let dir = work_dir("m3239", "step");
    const LEAD_NS: u64 = 2 * FRAME_25FPS_NS;
    let video = synthetic_aus(1);
    let inputs = [video, audio(AAC_FRAMES)];
    let passes = || {
        [
            (1000 * SECOND_NS, 0),
            (5 * SECOND_NS, SECOND_NS),
            (1000 * SECOND_NS, 2 * SECOND_NS),
        ]
        .map(|(start, base)| {
            let mut pass = pass(start, base, &inputs);
            pass.inputs[0] = with_decode_lead(pass.inputs[0].clone(), LEAD_NS);
            pass
        })
        .into()
    };
    let last_video_ns = 3 * SECOND_NS - FRAME_25FPS_NS;
    let last_audio_ns = 2 * SECOND_NS + ticks_to_ns((AAC_FRAMES - 1) * 1024, 48_000);
    let muxers = STREAM_MUXERS
        .into_iter()
        .chain([("mpegpsmux", "mpegpsdemux")]);
    for (muxer, demuxer) in muxers.filter(|(muxer, _)| !muxer.contains(' ')) {
        let file = muxed(muxer, &[h264_caps(), aac_caps()], passes()).await;
        let video = read_back(&dir, &file, demuxer, "h264").await;
        let audio = read_back(&dir, &file, demuxer, "aac").await;
        assert_eq!(video.len(), 75, "{muxer}");
        assert_eq!(audio.len() as u64, 3 * AAC_FRAMES, "{muxer}");
        for (kind, frames, expected_ns) in [
            ("video", &video, last_video_ns),
            ("audio", &audio, last_audio_ns),
        ] {
            let last_ns = frames.last().unwrap().pts_ns - frames[0].pts_ns;
            assert!(
                last_ns.abs_diff(expected_ns) <= 1_000_000,
                "{muxer}: the last {kind} frame is at {last_ns}, not {expected_ns}"
            );
        }
        for pass in [1, 2] {
            let first_ns = video[pass * 25].pts_ns - video[0].pts_ns;
            assert_eq!(first_ns / 1_000_000, pass as u64 * 1_000, "{muxer}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn times_of_a_later_segment_never_go_back() {
    const SHORT_NS: u64 = 900_000_000;
    let passes = |lead_ns: u64| -> Vec<Pass> {
        let inputs = [synthetic_aus(1), audio(AAC_FRAMES)];
        [(1000 * SECOND_NS, 0), (5 * SECOND_NS, SHORT_NS)]
            .map(|(start, base)| {
                let mut pass = pass(start, base, &inputs);
                pass.inputs[0] = with_decode_lead(pass.inputs[0].clone(), lead_ns);
                pass
            })
            .into()
    };
    let caps = [h264_caps(), aac_caps()];
    let flv = muxed("flvmux", &caps, passes(0)).await;
    let tags = flv_tags(&flv);
    for (tag_type, count) in [(TAG_VIDEO, 50), (TAG_AUDIO, 2 * AAC_FRAMES as usize)] {
        let mut times: Vec<u32> = tags
            .iter()
            // a sequence header has packet type 0
            .filter(|tag| tag.tag_type == tag_type && tag.body[1] != 0)
            .map(|tag| tag.timestamp_ms)
            .collect();
        assert_eq!(times.len(), count);
        assert!(times.is_sorted(), "{times:?}");
        times.dedup();
        assert!(times.len() > count - 10, "{times:?}");
    }

    let ts = muxed("mpegtsmux", &caps, passes(3 * FRAME_25FPS_NS)).await;
    let mut demuxer = TsDemuxer::new();
    for packet in ts.chunks(TS_PACKET_LEN) {
        demuxer.push_packet(packet);
    }
    demuxer.flush();
    let decoded: Vec<u64> = demuxer
        .take_units()
        .iter()
        .filter(|unit| unit.stream_type == STREAM_TYPE_H264)
        .filter_map(|unit| unit.dts_90khz.or(unit.pts_90khz))
        .collect();
    assert_eq!(decoded.len(), 50);
    assert!(decoded.is_sorted(), "{decoded:?}");
}

#[tokio::test]
async fn frames_ahead_of_a_later_segment_are_dropped() {
    let dir = work_dir("m3239", "ahead");
    const AHEAD_FRAMES: u64 = 5;
    for (muxer, demuxer) in [
        ("mpegtsmux", "tsdemux"),
        ("matroskamux", "matroskademux"),
        ("mp4mux", "qtdemux"),
        ("avimux", "avidemux"),
    ] {
        let mut second = pass(0, SECOND_NS, &[synthetic_aus(1)]);
        second.segment.start = AHEAD_FRAMES * FRAME_25FPS_NS;
        let passes = vec![pass(0, 0, &[synthetic_aus(1)]), second];
        let file = muxed(muxer, &[h264_caps()], passes).await;
        let video = read_back(&dir, &file, demuxer, "h264").await;
        assert_eq!(video.len() as u64, 50 - AHEAD_FRAMES, "{muxer}");
        let last_ns = video.last().unwrap().pts_ns - video[0].pts_ns;
        assert_eq!(last_ns / 1_000_000, 1_760, "{muxer}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn avimux_keeps_the_frame_rate_over_a_later_segment() {
    let dir = work_dir("m3239", "avi");
    let video = [synthetic_aus(1)];
    let passes = vec![
        pass(5 * SECOND_NS, 0, &video),
        pass(1000 * SECOND_NS, SECOND_NS, &video),
    ];
    let file = muxed("avimux", &[h264_caps()], passes).await;
    let frames = read_back(&dir, &file, "avidemux", "h264").await;
    assert_eq!(frames.len(), 50);
    let last_ns = frames.last().unwrap().pts_ns;
    assert_eq!(last_ns, 2 * SECOND_NS - FRAME_25FPS_NS);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn mxfmux_writes_no_silence_at_a_later_segment() {
    const RATE: u32 = 48_000;
    let caps = Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 1,
        sample_rate: RATE,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    let sound: Units = (0..25)
        .map(|index| {
            let timing = FrameTiming {
                pts_ns: index * FRAME_25FPS_NS,
                duration_ns: FRAME_25FPS_NS,
                ..FrameTiming::default()
            };
            let samples = ns_to_ticks(FRAME_25FPS_NS, RATE) as usize;
            (vec![0x11; samples * 2], timing)
        })
        .collect();
    let sound = [sound];
    let file = |second_start: u64| {
        let passes = vec![pass(0, 0, &sound), pass(second_start, SECOND_NS, &sound)];
        muxed("mxfmux", std::slice::from_ref(&caps), passes)
    };
    let continued = file(SECOND_NS).await;
    let jumped = file(9 * SECOND_NS).await;
    assert_eq!(jumped.len(), continued.len());
}

// the serial of every page, in file order
fn ogg_serials(file: &[u8]) -> Vec<u32> {
    const SERIAL_AT: usize = 14;
    let pages = file.windows(4).enumerate();
    pages
        .filter(|(_, window)| *window == b"OggS")
        .map(|(at, _)| {
            let serial = &file[at + SERIAL_AT..at + SERIAL_AT + 4];
            u32::from_le_bytes(serial.try_into().unwrap())
        })
        .collect()
}

// only the first input gets a second segment, with far later timestamps than the other input has
#[tokio::test]
async fn oggmux_interleaves_by_running_time() {
    const PACKET_NS: u64 = 20_000_000;
    const PACKETS: u64 = 400;
    // a 20 ms CELT frame, long enough that a few packets fill a page
    let mut packet = vec![0; 1000];
    packet[0] = 0xf8;
    let packets = |count: u64| -> Units {
        (0..count)
            .map(|index| {
                let timing = FrameTiming {
                    pts_ns: index * PACKET_NS,
                    duration_ns: PACKET_NS,
                    ..FrameTiming::default()
                };
                (packet.clone(), timing)
            })
            .collect()
    };
    let caps = Caps::Audio {
        format: AudioFormat::Opus,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    let half = packets(PACKETS / 2);
    let passes = vec![
        pass(0, 0, std::slice::from_ref(&half)),
        pass(1000 * SECOND_NS, PACKETS / 2 * PACKET_NS, &[half]),
    ];
    let mut mux = default_registry().make_muxer("oggmux", 2).unwrap();
    for input in 0..2 {
        mux.configure_pipeline(input, &caps).unwrap();
    }
    let mut out = CaptureSink::default();
    for (bytes, timing) in packets(PACKETS) {
        mux.process(1, frame(bytes, timing), &mut out)
            .await
            .unwrap();
    }
    feed(mux.as_mut(), passes, &mut out).await;
    mux.process(1, PipelinePacket::Eos, &mut out).await.unwrap();
    let serials = ogg_serials(&concat(&out.frames));
    let first_input = serials[0];
    let last_quarter = &serials[serials.len() * 3 / 4..];
    let of_first = last_quarter
        .iter()
        .filter(|serial| **serial == first_input)
        .count();
    let half = last_quarter.len() / 2;
    assert!(of_first.abs_diff(half) <= 1, "{serials:?}");
}

#[tokio::test]
async fn splitmuxsink_splits_by_running_time() {
    let dir = work_dir("m3239", "split");
    let location = launch_path(&dir.join("part%d.mp4"));
    let mut sink = SplitMuxSink::new(location).with_max_size_time(SECOND_NS);
    AsyncElement::configure_pipeline(&mut sink, &h264_caps()).unwrap();
    for (start, base) in [(1000 * SECOND_NS, 0), (5 * SECOND_NS, SECOND_NS)] {
        let Pass { segment, inputs } = pass(start, base, &[synthetic_aus(1)]);
        let segment = PipelinePacket::Segment(segment);
        AsyncElement::process(&mut sink, segment, &mut NullSink)
            .await
            .unwrap();
        for (bytes, timing) in inputs.into_iter().flatten() {
            AsyncElement::process(&mut sink, frame(bytes, timing), &mut NullSink)
                .await
                .unwrap();
        }
    }
    AsyncElement::process(&mut sink, PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();
    assert_eq!(sink.files_written(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn hlssink_times_cues_by_running_time() {
    let dir = work_dir("m3239", "cues");
    let mut sink = HlsSink::new(launch_path(&dir.join("cues%d.vtt")))
        .with_playlist_location(launch_path(&dir.join("cues.m3u8")));
    let caps = Caps::Text {
        format: TextFormat::Utf8,
    };
    AsyncElement::configure_pipeline(&mut sink, &caps).unwrap();
    for (start, base) in [(1000 * SECOND_NS, 0), (5 * SECOND_NS, 2 * SECOND_NS)] {
        let segment = Segment {
            start,
            base,
            ..Segment::new()
        };
        let timing = FrameTiming {
            pts_ns: start + SECOND_NS / 2,
            duration_ns: SECOND_NS,
            ..FrameTiming::default()
        };
        for packet in [
            PipelinePacket::Segment(segment),
            frame(b"cue".to_vec(), timing),
        ] {
            AsyncElement::process(&mut sink, packet, &mut NullSink)
                .await
                .unwrap();
        }
    }
    AsyncElement::process(&mut sink, PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();
    let text = std::fs::read_to_string(dir.join("cues0.vtt")).unwrap();
    for cue in [
        "00:00:00.500 --> 00:00:01.500",
        "00:00:02.500 --> 00:00:03.500",
    ] {
        assert!(text.contains(cue), "{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn mpegtsmux_moves_a_splice_behind_a_later_segment() {
    const START_NS: u64 = 1000 * SECOND_NS;
    let mut mux = default_registry().make_muxer("mpegtsmux", 1).unwrap();
    mux.set_property("scte-35-pid", PropValue::Uint(500))
        .unwrap();
    mux.configure_pipeline(0, &h264_caps()).unwrap();
    let mut out = CollectSink::default();
    for (start, base) in [(0, 0), (START_NS, SECOND_NS)] {
        let Pass { segment, inputs } = pass(start, base, &[synthetic_aus(1)]);
        mux.process(0, PipelinePacket::Segment(segment), &mut out)
            .await
            .unwrap();
        for (bytes, timing) in inputs.into_iter().flatten() {
            mux.process(0, frame(bytes, timing), &mut out)
                .await
                .unwrap();
        }
    }
    let timing = FrameTiming {
        pts_ns: START_NS + SECOND_NS / 2,
        ..FrameTiming::default()
    };
    let cue = Frame::from_system_bytes(splice_null(), timing, 0);
    mux.process(0, PipelinePacket::SpliceInfo(cue), &mut out)
        .await
        .unwrap();
    let Some(PipelinePacket::SpliceInfo(moved)) = out.packets.last() else {
        panic!("no cue behind the muxer");
    };
    assert_eq!(moved.timing.pts_ns, SECOND_NS + SECOND_NS / 2);
    let ticks = ns_to_ticks(START_NS - SECOND_NS, 90_000) as i64;
    assert_eq!(
        moved.domain.as_system_slice(),
        shift_pts_adjustment(&splice_null(), -ticks).as_deref()
    );
}
