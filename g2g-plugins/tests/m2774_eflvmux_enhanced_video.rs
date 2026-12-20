// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;
#[path = "common/gstreamer_tool.rs"]
mod gstreamer_tool;

use std::path::{Path, PathBuf};
use std::process::Command;

use ffmpeg_tool::have_ffmpeg;
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;
use gstreamer_tool::have_gstreamer_elements;
use md5::{Digest, Md5};

const TWO_TRACKS: &str = "flv_two_video_tracks_gst.flv";

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn output(name: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("m2774");
    std::fs::create_dir_all(&directory).expect("scratch directory");
    directory.join(name)
}

async fn run(line: &str) {
    let graph =
        parse_launch(&default_registry(), line).unwrap_or_else(|e| panic!("parses `{line}`: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("runs `{line}`: {e:?}"));
}

// the hash column of ffmpeg's framemd5 lines: `stream, dts, pts, duration, size, hash`
fn sidecar_md5s(name: &str) -> Vec<String> {
    std::fs::read_to_string(fixture(name))
        .expect("framemd5 sidecar")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.rsplit(',').next().expect("hash").trim().to_string())
        .collect()
}

fn ffmpeg_md5s(path: &Path, stream: usize) -> Vec<String> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", &format!("0:{stream}"), "-pix_fmt", "yuv420p"])
        .args(["-f", "framemd5", "-"])
        .output()
        .expect("ffmpeg starts");
    assert!(
        out.status.success(),
        "ffmpeg reads {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.rsplit(',').next().expect("hash").trim().to_string())
        .collect()
}

#[tokio::test]
async fn ffmpeg_decodes_eflvmux_enhanced_video() {
    if !have_ffmpeg() {
        eprintln!("skipping: no ffmpeg");
        return;
    }
    for (name, stream) in [("hvc1", "h265"), ("av01", "av1"), ("vp09", "vp9")] {
        let source = fixture(&format!("flv_{name}_128x96.flv"));
        let remux = output(&format!("{name}.flv"));
        run(&format!(
            "filesrc location={} ! flvdemux stream={stream} ! eflvmux ! filesink location={}",
            source.display(),
            remux.display()
        ))
        .await;
        assert_eq!(
            ffmpeg_md5s(&remux, 0),
            sidecar_md5s(&format!("flv_{name}_128x96.flv.framemd5")),
            "{name}"
        );
    }
}

#[tokio::test]
async fn ffmpeg_and_gst_decode_each_eflvmux_video_track() {
    if !have_ffmpeg() {
        eprintln!("skipping: no ffmpeg");
        return;
    }
    let remux = output("two_tracks.flv");
    run(&format!(
        "filesrc location={} ! flvdemux name=d d.video_0 ! m.video d.video_1 ! m.video_1 \
         eflvmux name=m ! filesink location={}",
        fixture(TWO_TRACKS).display(),
        remux.display()
    ))
    .await;
    for track in [0, 1] {
        assert_eq!(
            ffmpeg_md5s(&remux, track),
            sidecar_md5s(&format!("{TWO_TRACKS}.track{track}.framemd5")),
            "track {track}"
        );
    }

    if !have_gstreamer_elements(&["flvdemux", "h265parse", "avdec_h265", "videoconvert"]) {
        eprintln!("skipping the gst half: no gst flvdemux or avdec_h265");
        return;
    }
    let yuv = output("track1.yuv");
    let status = Command::new("gst-launch-1.0")
        .args(["-q", "filesrc"])
        .arg(format!("location={}", remux.display()))
        .args([
            "!",
            "flvdemux",
            "name=d",
            "d.video_1",
            "!",
            "h265parse",
            "!",
        ])
        .args([
            "avdec_h265",
            "!",
            "videoconvert",
            "!",
            "video/x-raw,format=I420",
        ])
        .args(["!", "filesink"])
        .arg(format!("location={}", yuv.display()))
        .status()
        .expect("gst-launch starts");
    assert!(status.success(), "gst decodes track 1");
    let frame_size = 128 * 96 * 3 / 2;
    let gst_md5s: Vec<String> = std::fs::read(&yuv)
        .expect("decoded yuv")
        .chunks(frame_size)
        .map(|frame| {
            Md5::digest(frame)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        })
        .collect();
    assert_eq!(
        gst_md5s,
        sidecar_md5s(&format!("{TWO_TRACKS}.track1.framemd5"))
    );
}
