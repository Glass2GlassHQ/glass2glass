// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "linux", feature = "ffmpeg-long-tail"))]

#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;
#[path = "common/launch.rs"]
mod launch;

use std::process::Command;

use launch::{launch, launch_path};

const WIDTH: usize = 64;
const HEIGHT: usize = 48;
const GREYS: [u8; 8] = [0, 16, 64, 128, 200, 235, 255, 100];
const MAX_ERROR: u8 = 2;

#[tokio::test]
async fn monochrome_h265_keeps_its_greys_in_both_ranges() {
    if !ffmpeg_tool::have_ffmpeg() {
        eprintln!("skipping: ffmpeg is not on PATH");
        return;
    }
    let directory = std::env::temp_dir().join(format!("g2g-m3379-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let bar_width = WIDTH / GREYS.len();
    let row: Vec<u8> = (0..WIDTH).map(|column| GREYS[column / bar_width]).collect();
    let raw = directory.join("bars.gray");
    std::fs::write(&raw, row.repeat(HEIGHT)).unwrap();
    for pixel_format in ["gray", "gray10le"] {
        for full_range in ["0", "1"] {
            let file = directory.join(format!("{pixel_format}-{full_range}.hevc"));
            let encode = Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray"])
                .args(["-s", &format!("{WIDTH}x{HEIGHT}"), "-i"])
                .arg(&raw)
                .args(["-c:v", "libx265", "-x265-params", "lossless=1"])
                .args(["-pix_fmt", pixel_format, "-bsf:v"])
                .arg(format!("hevc_metadata=video_full_range_flag={full_range}"))
                .arg(&file)
                .output()
                .unwrap();
            assert!(encode.status.success(), "{pixel_format}");
            let pictures = launch(&format!(
                "filesrc location={} ! h265parse ! ffmpegdec ! videoconvert \
                 ! video/x-raw,format=RGBA",
                launch_path(&file)
            ))
            .await;
            assert_eq!(pictures.len(), 1, "{pixel_format} {full_range}");
            // libswscale takes monochrome as full range whatever the stream says
            for (column, expected) in row.iter().enumerate() {
                let red = pictures[0][column * 4];
                assert!(
                    red.abs_diff(*expected) <= MAX_ERROR,
                    "{pixel_format}, full range {full_range}, column {column}: {red}, not {expected}"
                );
            }
        }
    }
    std::fs::remove_dir_all(&directory).ok();
}
