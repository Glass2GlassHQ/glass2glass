// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// the dashsrc round trip builds file URLs from unix paths
#![cfg(all(unix, feature = "dash"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, h264_caps, synthetic_aus, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{
    aac_caps, audio_access_units, cmaf_mux, concat, ffmpeg_encode, mux, package, read_mpd,
    split_access_units, Body,
};
#[path = "common/ffprobe_tool.rs"]
mod ffprobe_tool;
use ffprobe_tool::have_ffprobe;

use std::path::{Path, PathBuf};
use std::process::Command;

use g2g_core::runtime::SourceLoop;
use g2g_core::{ByteStreamEncoding, Caps, MultiInputElement, PropValue};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::mpd::{parse_sidx, SegmentSource};

const TARGET_DURATION_SECS: u64 = 2;
const GOPS: usize = 6;
const ON_DEMAND_PROFILE: &str = "urn:mpeg:dash:profile:isoff-on-demand:2011";

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2787", name)
}

fn on_demand_sink(dir: &Path, inputs: usize) -> DashSink {
    let mut sink = dash_fixture::dash_sink(dir, inputs, TARGET_DURATION_SECS);
    sink.set_property("profile", PropValue::Str(String::from("on-demand")))
        .unwrap();
    sink
}

#[tokio::test]
async fn each_representation_is_one_indexed_file() {
    let dir = work_dir("layout");
    let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
    let audio = mux(cmaf_mux(), &aac_caps(), &audio_access_units(GOPS * GOP)).await;
    let mut sink = on_demand_sink(&dir, 2);
    package(&mut sink, &[video.clone(), audio]).await;

    let mpd_text = std::fs::read_to_string(dir.join("dash.mpd")).unwrap();
    assert!(mpd_text.contains(ON_DEMAND_PROFILE), "{mpd_text}");
    let mpd = read_mpd(&dir);
    for set in &mpd.periods[0].adaptation_sets {
        let representation = &set.representations[0];
        let file_name = format!("{}.mp4", representation.id);
        assert_eq!(representation.base_url.as_deref(), Some(file_name.as_str()));
        let SegmentSource::Base(base) = &representation.source else {
            panic!("on-demand addresses media through SegmentBase");
        };
        let file = std::fs::read(dir.join(&file_name)).unwrap();
        let index_at = base.index_range.offset as usize;
        let index_end = index_at + base.index_range.length as usize;
        assert_eq!(base.init_range.unwrap().length as usize, index_at);
        let sidx = parse_sidx(&file[index_at..index_end]).unwrap();
        assert_eq!(sidx.box_size as usize, index_end - index_at);
        let referenced: u64 = sidx.entries.iter().map(|entry| entry.size).sum();
        assert_eq!(referenced as usize, file.len() - index_end);
        assert!(!dir.join(format!("{file_name}.part")).exists());
    }
    assert!(
        !std::fs::read_dir(&dir).unwrap().any(|entry| entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".m4s")),
        "no per-segment files"
    );

    let mut src = DashSrc::new(format!("file://{}", dir.join("dash.mpd").display()));
    src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut body = Body::default();
    src.run(&mut body).await.unwrap();
    assert_eq!(body.0, concat(&video));
}

#[test]
fn on_demand_refuses_a_live_mpd() {
    let dir = work_dir("dynamic");
    let mut sink = on_demand_sink(&dir, 1);
    sink.set_property("dynamic", PropValue::Bool(true)).unwrap();
    assert!(sink
        .configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .is_err());
}

// CI runners have no ffmpeg or ffprobe, so this skips there
#[tokio::test]
async fn ffprobe_counts_every_frame_of_the_indexed_file() {
    if !have_ffprobe() {
        eprintln!("skipping: no ffprobe");
        return;
    }
    let dir = work_dir("ffprobe");
    const FRAMES: usize = 120;
    let h264 = ffmpeg_encode(
        &dir,
        "source.h264",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=30:duration=4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-bf",
            "0",
            "-g",
            "30",
            "-x264-params",
            "aud=1",
            "-f",
            "h264",
        ],
    );
    let caps = Caps::CompressedVideo {
        codec: g2g_core::VideoCodec::H264,
        width: g2g_core::Dim::Fixed(320),
        height: g2g_core::Dim::Fixed(240),
        framerate: g2g_core::Rate::Fixed(30 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    };
    let units = split_access_units(&h264, 1_000_000_000 / 30);
    let video = mux(cmaf_mux(), &caps, &units).await;
    let mut sink = on_demand_sink(&dir, 1);
    package(&mut sink, &[video]).await;

    for target in [dir.join("video_0.mp4"), dir.join("dash.mpd")] {
        let output = Command::new("ffprobe")
            .args(["-v", "error", "-count_frames", "-show_entries"])
            .args(["stream=nb_read_frames", "-of", "csv=p=0"])
            .arg(&target)
            .output()
            .unwrap();
        assert!(output.status.success(), "{target:?}: {output:?}");
        let report = String::from_utf8(output.stdout).unwrap();
        // the dash demuxer lists each stream again under its program
        let mut counts: Vec<&str> = report.lines().filter(|line| !line.is_empty()).collect();
        counts.dedup();
        assert_eq!(counts, [FRAMES.to_string()], "{target:?}");
    }
}
