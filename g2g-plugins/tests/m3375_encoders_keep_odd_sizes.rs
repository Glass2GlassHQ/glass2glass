// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    target_os = "linux",
    feature = "ffmpeg",
    feature = "mjpeg",
    feature = "mjpeg-encode",
    feature = "vpx"
))]

#[path = "common/launch.rs"]
mod launch;
use launch::{launch, launch_path};

const FRAMES: usize = 3;
const MAX_MEAN_ERROR: f64 = 3.0;

// luma rises along the rows, U along the rows and V down the columns
fn gradient(width: usize, height: usize) -> Vec<u8> {
    let (chroma_width, chroma_height) = (width.div_ceil(2), height.div_ceil(2));
    let ramp = |at: usize, count: usize| (100 + 60 * at / count) as u8;
    let plane = |columns: usize, rows: usize, sample: &dyn Fn(usize, usize) -> u8| -> Vec<u8> {
        (0..rows)
            .flat_map(|row| (0..columns).map(move |column| (row, column)))
            .map(|(row, column)| sample(row, column))
            .collect()
    };
    [
        plane(width, height, &|_, column| ramp(column, width)),
        plane(chroma_width, chroma_height, &|_, column| {
            ramp(column, chroma_width)
        }),
        plane(chroma_width, chroma_height, &|row, _| {
            ramp(row, chroma_height)
        }),
    ]
    .concat()
}

#[tokio::test]
async fn an_odd_picture_comes_back_at_its_size() {
    for (width, height) in [(65, 49), (64, 49), (65, 48), (17, 9)] {
        let picture = gradient(width, height);
        let file = std::env::temp_dir().join(format!(
            "g2g-m3375-{width}x{height}-{}.yuv",
            std::process::id()
        ));
        std::fs::write(&file, picture.repeat(FRAMES)).unwrap();
        for codec in [
            "vp8enc ! ffmpegdec",
            "vp9enc ! ffmpegdec",
            "mjpegenc quality=95 ! mjpegdec",
        ] {
            let decoded = launch(&format!(
                "filesrc location={} bytestream-format=raw ! rawvideoparse format=I420 \
                 width={width} height={height} framerate=25/1 ! {codec} ! videoconvert \
                 ! video/x-raw,format=I420",
                launch_path(&file)
            ))
            .await;
            assert_eq!(decoded.len(), FRAMES, "{codec} {width}x{height}");
            for frame in decoded {
                assert_eq!(frame.len(), picture.len(), "{codec} {width}x{height}");
                let total: u64 = frame
                    .iter()
                    .zip(&picture)
                    .map(|(decoded, source)| u64::from(decoded.abs_diff(*source)))
                    .sum();
                let mean_error = total as f64 / picture.len() as f64;
                assert!(
                    mean_error <= MAX_MEAN_ERROR,
                    "{codec} {width}x{height}: mean error {mean_error}"
                );
            }
        }
        std::fs::remove_file(&file).ok();
    }
}
