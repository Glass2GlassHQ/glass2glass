// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "mp4-cenc",
    feature = "dash",
    feature = "hls",
    feature = "aac-decode",
    any(
        all(target_os = "linux", feature = "openh264"),
        all(target_os = "windows", feature = "mf-decode")
    )
))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/separate_audio.rs"]
mod separate_audio;

use g2g_core::runtime::SourceLoop;
use g2g_core::{ByteStreamEncoding, StreamType};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::mp4src::Mp4Src;

use cenc_fixture::{demux, mux};
use dash_fixture::work_dir;
use hls_mux_fixture::{bytestream, CaptureSink};
use launch::{launch, launch_path};
use separate_audio::late_video_tracks;

#[tokio::test]
async fn the_video_of_a_file_whose_first_fragment_is_audio_plays() {
    let tracks = late_video_tracks().await;
    let dir = work_dir("m2916", "audio-first");
    let path = launch_path(&dir.join("audio_first.mp4"));
    let file = mux(Mp4MuxN::new(2), &tracks).await.unwrap();
    let file = file.concat();
    std::fs::write(&path, &file).unwrap();
    let video: Vec<Vec<u8>> = demux(&file, &[])
        .await
        .into_iter()
        .find(|track| StreamType::of(&track.caps) == StreamType::Video)
        .map(|track| track.frames.into_iter().map(|(bytes, _)| bytes).collect())
        .unwrap();
    assert_eq!(video.len(), tracks[0].frames.len());

    let mut source = Mp4Src::new(&path);
    source
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut played = CaptureSink::default();
    source.run(&mut played).await.unwrap();
    let played: Vec<Vec<u8>> = played.frames.into_iter().map(|(bytes, _)| bytes).collect();
    assert!(played == video, "Mp4Src");

    let demuxed = launch(&format!("filesrc location={path} ! fmp4demux")).await;
    assert!(demuxed == video, "fmp4demux");
    let _ = std::fs::remove_dir_all(&dir);
}
