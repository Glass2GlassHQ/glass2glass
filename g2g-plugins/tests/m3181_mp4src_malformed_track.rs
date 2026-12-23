// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::runtime::SourceLoop;
use g2g_core::{Bus, BusMessage, G2gError, PipelinePacket, StreamType};
use g2g_plugins::mp4src::Mp4Src;

// its first track is the video, its second the sound
const VIDEO_THEN_SOUND: &str = "h264_8_bframes_aac.mp4";
// ffprobe's packet count of its video track
const PICTURES: usize = 63;

#[tokio::test]
async fn mp4src_plays_the_video_beside_a_malformed_sound_track() {
    let fixture = format!(
        "{}/tests/fixtures/{VIDEO_THEN_SOUND}",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut file = std::fs::read(fixture).unwrap();
    let sound_media_header = file.windows(4).rposition(|kind| kind == b"mdhd").unwrap();
    file[sound_media_header..][..4].copy_from_slice(b"free");
    let path = std::env::temp_dir().join(format!("g2g_m3181_{}.mp4", std::process::id()));
    std::fs::write(&path, file).unwrap();

    let (bus, handle) = Bus::new(8);
    let mut source = Mp4Src::new(&path).with_bus(handle);
    let caps = source.intercept_caps().await.unwrap();
    source.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    source.run(&mut sink).await.unwrap();
    std::fs::remove_file(&path).unwrap();

    let pictures = sink
        .packets
        .iter()
        .filter(|packet| matches!(packet, PipelinePacket::DataFrame(_)))
        .count();
    assert_eq!(pictures, PICTURES);
    let listed = core::iter::from_fn(|| bus.try_recv())
        .find_map(|message| match message {
            BusMessage::StreamCollection(collection) => Some(collection),
            _ => None,
        })
        .unwrap();
    let kinds: Vec<StreamType> = listed
        .streams
        .iter()
        .map(|stream| stream.stream_type)
        .collect();
    assert_eq!(kinds, [StreamType::Video]);
}

#[tokio::test]
async fn fragments_of_a_track_the_moov_lacks_are_an_error() {
    let fixture = format!(
        "{}/tests/fixtures/h264_64x48_negative_cts_frag.mp4",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut file = std::fs::read(fixture).unwrap();
    // the kind, then version and flags, then the track_ID
    let headers: Vec<usize> = file
        .windows(4)
        .enumerate()
        .filter_map(|(at, kind)| (kind == b"tfhd").then_some(at))
        .collect();
    assert!(!headers.is_empty());
    for header in headers {
        file[header + 8..][..4].copy_from_slice(&9u32.to_be_bytes());
    }
    let path = std::env::temp_dir().join(format!("g2g_m3181_track_{}.mp4", std::process::id()));
    std::fs::write(&path, file).unwrap();

    let mut source = Mp4Src::new(&path);
    let caps = source.intercept_caps().await.unwrap();
    source.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    let played = source.run(&mut sink).await;
    std::fs::remove_file(&path).unwrap();
    assert_eq!(played, Err(G2gError::CapsMismatch));
}
