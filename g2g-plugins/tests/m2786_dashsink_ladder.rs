// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// the dashsrc round trip builds file URLs from unix paths
#![cfg(all(unix, feature = "dash"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, h264_caps, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{
    aac_caps, audio_access_units, cmaf_mux, concat, feed, ffmpeg_encode, listed_bytes, mux,
    package, read_mpd, split_access_units, Body,
};
#[path = "common/ffprobe_tool.rs"]
mod ffprobe_tool;
use ffprobe_tool::have_ffprobe;

use std::path::PathBuf;
use std::process::Command;

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::{ByteStreamEncoding, Caps, MultiInputElement, Tag, TagList, TextFormat};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::dashsrc::DashSrc;

const TARGET_DURATION_SECS: u64 = 2;
const GOPS: usize = 6;
const HIGH_PADDING_BYTES: usize = 4000;

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2786", name)
}

fn dash_sink(dir: &std::path::Path, inputs: usize) -> DashSink {
    dash_fixture::dash_sink(dir, inputs, TARGET_DURATION_SECS)
}

// the same pictures with every access unit padded, so the rendition's bit rate is higher
fn padded(access_units: &[(Vec<u8>, FrameTiming)]) -> Vec<(Vec<u8>, FrameTiming)> {
    access_units
        .iter()
        .map(|(bytes, timing)| {
            let mut bytes = bytes.clone();
            bytes.extend(core::iter::repeat_n(0xAB, HIGH_PADDING_BYTES));
            (bytes, *timing)
        })
        .collect()
}

// the same frames with a keyframe every `interval` instead of every GOP
fn with_keyframe_interval(
    access_units: &[(Vec<u8>, FrameTiming)],
    interval: usize,
) -> Vec<(Vec<u8>, FrameTiming)> {
    let (keyframe, inter) = (&access_units[0].0, &access_units[1].0);
    access_units
        .iter()
        .enumerate()
        .map(|(index, (_, timing))| {
            let is_keyframe = index % interval == 0;
            let bytes = if is_keyframe { keyframe } else { inter };
            let timing = FrameTiming {
                keyframe: is_keyframe,
                ..*timing
            };
            (bytes.clone(), timing)
        })
        .collect()
}

#[tokio::test]
async fn renditions_with_shared_keyframes_share_one_adaptation_set() {
    let dir = work_dir("ladder");
    let low_units = synthetic_aus(GOPS);
    let low = mux(cmaf_mux(), &h264_caps(), &low_units).await;
    let high = mux(cmaf_mux(), &h264_caps(), &padded(&low_units)).await;
    let audio = mux(cmaf_mux(), &aac_caps(), &audio_access_units(GOPS * GOP)).await;
    let mut sink = dash_sink(&dir, 3);
    package(&mut sink, &[high.clone(), low.clone(), audio]).await;

    let mpd = read_mpd(&dir);
    let sets = &mpd.periods[0].adaptation_sets;
    assert_eq!(sets.len(), 2);
    let video = &sets[0];
    assert_eq!(video.content_type.as_deref(), Some("video"));
    assert!(video.segment_alignment);
    let ids: Vec<&str> = video
        .representations
        .iter()
        .map(|r| r.id.as_str())
        .collect();
    assert_eq!(ids, ["video_0", "video_1"]);
    let (high_rep, low_rep) = (&video.representations[0], &video.representations[1]);
    assert!(high_rep.bandwidth > low_rep.bandwidth);
    assert_eq!(listed_bytes(&dir, &mpd, high_rep), concat(&high));
    assert_eq!(listed_bytes(&dir, &mpd, low_rep), concat(&low));
    assert_eq!(sets[1].content_type.as_deref(), Some("audio"));
    assert!(
        !sets[1].segment_alignment,
        "a lone Representation claims nothing"
    );

    // a bandwidth cap between the two picks the lower rendition
    let mut src = DashSrc::new(format!("file://{}", dir.join("dash.mpd").display()))
        .with_max_bandwidth((high_rep.bandwidth + low_rep.bandwidth) / 2);
    src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut body = Body::default();
    src.run(&mut body).await.unwrap();
    assert_eq!(body.0, concat(&low));
}

#[tokio::test]
async fn renditions_whose_keyframes_differ_fail() {
    let dir = work_dir("misaligned");
    let units = synthetic_aus(GOPS);
    let first = mux(cmaf_mux(), &h264_caps(), &units).await;
    let second = mux(
        cmaf_mux(),
        &h264_caps(),
        &with_keyframe_interval(&units, GOP + GOP / 2),
    )
    .await;
    let mut sink = dash_sink(&dir, 2);
    feed(&mut sink, &[first, second]).await;
    sink.process(0, PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();
    assert!(
        sink.process(1, PipelinePacket::Eos, &mut NullSink)
            .await
            .is_err(),
        "the MPD would claim segments line up when they don't"
    );
}

async fn audio_in(language: &str) -> Vec<(Vec<u8>, FrameTiming)> {
    let tags: TagList = [Tag::Language(language.into())].into_iter().collect();
    let muxer = cmaf_mux().with_track_tags(0, tags);
    mux(muxer, &aac_caps(), &audio_access_units(GOPS * GOP)).await
}

#[tokio::test]
async fn each_language_gets_its_own_adaptation_set() {
    let dir = work_dir("languages");
    let mut sink = dash_sink(&dir, 2);
    package(&mut sink, &[audio_in("eng").await, audio_in("fra").await]).await;
    let mpd = read_mpd(&dir);
    let languages: Vec<Option<&str>> = mpd.periods[0]
        .adaptation_sets
        .iter()
        .map(|set| set.lang.as_deref())
        .collect();
    assert_eq!(languages, [Some("eng"), Some("fra")]);
}

fn cues() -> Vec<(Vec<u8>, FrameTiming)> {
    (0..GOPS as u64)
        .map(|second| {
            (
                format!("cue {second}").into_bytes(),
                FrameTiming {
                    pts_ns: second * 1_000_000_000,
                    dts_ns: second * 1_000_000_000,
                    duration_ns: 500_000_000,
                    ..FrameTiming::default()
                },
            )
        })
        .collect()
}

#[tokio::test]
async fn a_webvtt_track_gets_a_text_adaptation_set() {
    let dir = work_dir("text");
    let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
    let text_caps = Caps::Text {
        format: TextFormat::Utf8,
    };
    let text = mux(cmaf_mux(), &text_caps, &cues()).await;
    let mut sink = dash_sink(&dir, 2);
    package(&mut sink, &[video, text.clone()]).await;

    let mpd = read_mpd(&dir);
    let text_set = &mpd.periods[0].adaptation_sets[1];
    assert_eq!(text_set.content_type.as_deref(), Some("text"));
    let representation = &text_set.representations[0];
    assert_eq!(representation.id, "text_1");
    assert_eq!(representation.codecs.as_deref(), Some("wvtt"));
    assert_eq!(representation.mime_type.as_deref(), Some("application/mp4"));
    assert_eq!(listed_bytes(&dir, &mpd, representation), concat(&text));
}

// CI runners have no ffmpeg or ffprobe, so this skips there
#[tokio::test]
async fn ffprobe_lists_every_rendition_of_the_ladder() {
    if !have_ffprobe() {
        eprintln!("skipping: no ffprobe");
        return;
    }
    let dir = work_dir("ffprobe");
    const FRAME_NS: u64 = 1_000_000_000 / 30;
    let mut renditions = Vec::new();
    for (width, height) in [(320u32, 240u32), (160, 120)] {
        let h264 = ffmpeg_encode(
            &dir,
            &format!("source_{width}.h264"),
            &[
                "-f",
                "lavfi",
                "-i",
                &format!("testsrc2=size={width}x{height}:rate=30:duration=4"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-bf",
                "0",
                "-g",
                "30",
                "-sc_threshold",
                "0",
                "-x264-params",
                "aud=1",
                "-f",
                "h264",
            ],
        );
        let caps = Caps::CompressedVideo {
            codec: g2g_core::VideoCodec::H264,
            width: g2g_core::Dim::Fixed(width),
            height: g2g_core::Dim::Fixed(height),
            framerate: g2g_core::Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        renditions.push(mux(cmaf_mux(), &caps, &split_access_units(&h264, FRAME_NS)).await);
    }
    let mut sink = dash_sink(&dir, 2);
    package(&mut sink, &renditions).await;
    assert_eq!(read_mpd(&dir).periods[0].adaptation_sets.len(), 1);

    let output = Command::new("ffprobe")
        .args(["-v", "error", "-show_entries"])
        .args(["stream=codec_name,width,height", "-of", "csv=p=0"])
        .arg(dir.join("dash.mpd"))
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let report = String::from_utf8(output.stdout).unwrap();
    // the dash demuxer lists each stream again under its program
    let mut streams: Vec<&str> = report.lines().filter(|line| !line.is_empty()).collect();
    streams.sort_unstable();
    streams.dedup();
    assert_eq!(streams, ["h264,160,120", "h264,320,240"]);
}
