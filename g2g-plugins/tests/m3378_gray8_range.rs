// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;
use launch::{launch, launch_path};

const WIDTH: usize = 8;
const HEIGHT: usize = 4;
const GREYS: [u8; WIDTH] = [0, 16, 64, 128, 200, 235, 254, 255];

// what the first row of `picture` becomes through `videoconvert ! <caps>` for each of `steps`
async fn first_row(format: &str, picture: &[u8], steps: &[&str]) -> Vec<u8> {
    let file = std::env::temp_dir().join(format!(
        "g2g-m3378-{format}-{}-{}.raw",
        steps.join("-").replace([',', '/', '='], "_"),
        std::process::id()
    ));
    std::fs::write(&file, picture).unwrap();
    let steps: String = steps
        .iter()
        .map(|caps| format!(" ! videoconvert ! video/x-raw,{caps}"))
        .collect();
    let converted = launch(&format!(
        "filesrc location={} bytestream-format=raw ! rawvideoparse format={format} \
         width={WIDTH} height={HEIGHT} framerate=25/1{steps}",
        launch_path(&file)
    ))
    .await;
    std::fs::remove_file(&file).ok();
    let row_bytes = converted[0].len() / HEIGHT;
    converted[0][..row_bytes].to_vec()
}

fn rgba_row() -> Vec<u8> {
    GREYS
        .iter()
        .flat_map(|&grey| [grey, grey, grey, u8::MAX])
        .collect()
}

// GStreamer 1.28 and ffmpeg 8 give these values for untagged GRAY8
#[tokio::test]
async fn untagged_gray8_is_full_range() {
    let gray = GREYS.repeat(HEIGHT);
    assert_eq!(
        first_row("GRAY8", &gray, &["format=RGBA"]).await,
        rgba_row()
    );
    let rgba = rgba_row().repeat(HEIGHT);
    assert_eq!(first_row("RGBA", &rgba, &["format=GRAY8"]).await, GREYS);
}

#[tokio::test]
async fn gray8_keeps_its_greys_through_another_yuv_format() {
    let gray = GREYS.repeat(HEIGHT);
    // 4:2:0 cannot follow a picture that changes in each column, but a grey one has flat chroma
    for format in ["format=I420", "format=NV12", "format=Y444", "format=YUY2"] {
        assert_eq!(
            first_row("GRAY8", &gray, &[format, "format=RGBA"]).await,
            rgba_row(),
            "{format}"
        );
    }
}

#[tokio::test]
async fn limited_range_luma_stays_limited_in_gray8() {
    let luma = [16u8, 235, 16, 235, 16, 235, 16, 235].repeat(HEIGHT);
    let picture = [luma, vec![128; WIDTH * HEIGHT / 2]].concat();
    let black_and_white: Vec<u8> = [0u8, 255, 0, 255, 0, 255, 0, 255]
        .iter()
        .flat_map(|&grey| [grey, grey, grey, u8::MAX])
        .collect();
    assert_eq!(
        first_row("I420", &picture, &["format=GRAY8", "format=RGBA"]).await,
        black_and_white
    );
}
