// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "linux", feature = "ffmpeg-long-tail"))]

#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;
#[path = "common/launch.rs"]
mod launch;

use std::path::Path;
use std::process::Command;

use launch::{launch, launch_path};

fn ffmpeg(arguments: &[&str], output: &Path) {
    // libx265 prints its settings whatever the log level is
    let run = Command::new("ffmpeg")
        .args(["-v", "error", "-y"])
        .args(arguments)
        .arg(output)
        .output()
        .unwrap();
    assert!(run.status.success(), "ffmpeg {arguments:?}");
}

#[tokio::test]
async fn rgb_streams_decode_to_the_rgb_ffmpeg_decodes() {
    if !ffmpeg_tool::have_ffmpeg() {
        eprintln!("skipping: ffmpeg is not on PATH");
        return;
    }
    let directory = std::env::temp_dir().join(format!("g2g-m3377-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for (name, codec) in [
        ("h264.mp4", ["libx264rgb", "rgb24"]),
        ("h265.mp4", ["libx265", "gbrp"]),
        ("vp9.mkv", ["libvpx-vp9", "gbrp"]),
    ] {
        let file = directory.join(name);
        let [encoder, pixel_format] = codec;
        let source = "testsrc2=s=64x48:r=25:d=0.2";
        ffmpeg(
            &[
                "-f",
                "lavfi",
                "-i",
                source,
                "-c:v",
                encoder,
                "-pix_fmt",
                pixel_format,
            ],
            &file,
        );
        let reference = directory.join("reference.rgb");
        ffmpeg(
            &[
                "-i",
                file.to_str().unwrap(),
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
            ],
            &reference,
        );
        let reference = std::fs::read(&reference).unwrap();
        for decoder in ["decodebin", "{demux} ! ffmpegdec"] {
            let demuxer = if name.ends_with("mp4") {
                "qtdemux"
            } else {
                "matroskademux"
            };
            let decoder = decoder.replace("{demux}", demuxer);
            let decoded = launch(&format!(
                "filesrc location={} ! {decoder}",
                launch_path(&file)
            ))
            .await;
            assert_eq!(decoded.len(), 5, "{name} {decoder}");
            assert!(decoded.concat() == reference, "{name} {decoder}");
        }
    }
    std::fs::remove_dir_all(&directory).ok();
}
