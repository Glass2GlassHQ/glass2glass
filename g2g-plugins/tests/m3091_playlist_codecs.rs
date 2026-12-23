// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;

use std::path::Path;

use launch::{file_uri, fixture, launch, launch_path};

fn uri(name: &str) -> String {
    file_uri(Path::new(&fixture(name)))
}

async fn play_list(items: &[&str], iterations: usize) -> Vec<u8> {
    let uris: Vec<String> = items.iter().map(|item| uri(item)).collect();
    let uris = uris.join(" ");
    launch(&format!(
        "uriplaylistbin uris=\"{uris}\" iterations={iterations}"
    ))
    .await
    .concat()
}

#[tokio::test]
async fn wav_items_of_three_codecs_play_in_turn() {
    let references = [
        "sine_8k_mono_alaw_decoded.s16le",
        "sine_8k_mono_imaadpcm_decoded.s16le",
        "sine_8k_mono_mulaw_decoded.s16le",
    ];
    let once: Vec<u8> = references
        .iter()
        .flat_map(|name| std::fs::read(fixture(name)).unwrap())
        .collect();
    let items = [
        "sine_8k_mono_alaw.wav",
        "sine_8k_mono_imaadpcm.wav",
        "sine_8k_mono_mulaw.wav",
    ];
    assert!(play_list(&items, 2).await == once.repeat(2));
}

#[tokio::test]
async fn an_item_without_a_stream_of_the_kind_ends_the_run() {
    let picture = launch_path(Path::new(&fixture("avi_y800_7x5.avi")));
    let line = format!(
        "uriplaylistbin uris=\"{} file:///{}\"",
        uri("sine_8k_mono_alaw.wav"),
        picture.trim_start_matches('/')
    );
    assert!(launch::try_launch(&line).await.is_err());
}

#[cfg(all(feature = "aac-decode", feature = "mpeg-audio-decode"))]
#[tokio::test]
async fn aac_mp3_and_pcm_sound_play_in_turn() {
    let items = [
        "aac_stereo_44100_adts.aac",
        "sine_8k_stereo_s16le.wav",
        "mp3_stereo_44100_id3v2.mp3",
    ];
    let mut alone = Vec::new();
    for item in items {
        let line = format!(
            "uridecodebin uri={} ! audioconvert ! audio/x-raw,format=S16LE",
            uri(item)
        );
        alone.extend(launch(&line).await.concat());
    }
    assert!(play_list(&items, 1).await == alone);
}

#[cfg(all(feature = "mjpeg", feature = "rav1d"))]
#[tokio::test]
async fn av1_pictures_take_the_format_of_the_jpeg_item_before_them() {
    let items = [
        "avi_mjpeg_dropped_frames.avi",
        "av1_321x181_24fps.mp4",
        "avi_mjpeg_dropped_frames.avi",
    ];
    let jpeg = launch(&format!("uridecodebin uri={}", uri(items[0]))).await;
    let av1 = launch(&format!(
        "uridecodebin uri={} ! videoconvert ! video/x-raw,format=RGBA",
        uri(items[1])
    ))
    .await;
    assert!(!av1.is_empty());
    let expected = [jpeg.concat(), av1.concat(), jpeg.concat()].concat();
    assert!(play_list(&items, 1).await == expected);
}

#[cfg(all(feature = "mjpeg", feature = "rav1d"))]
#[tokio::test]
async fn jpeg_pictures_and_their_caps_take_the_format_of_the_av1_item_before_them() {
    let items = ["av1_321x181_24fps.mp4", "avi_mjpeg_dropped_frames.avi"].map(uri);
    let i420 = "video/x-raw,format=I420";
    let av1 = launch(&format!("uridecodebin uri={}", items[0])).await;
    let jpeg = launch(&format!(
        "uridecodebin uri={} ! videoconvert ! {i420}",
        items[1]
    ))
    .await;
    assert!(!jpeg.is_empty());
    let played = launch(&format!(
        "uriplaylistbin uris=\"{}\" ! {i420}",
        items.join(" ")
    ))
    .await;
    assert!(played.concat() == [av1.concat(), jpeg.concat()].concat());
}
