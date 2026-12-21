// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "http-server", feature = "hls", feature = "dash"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, NullSink};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{concat, mux, Body};
#[path = "common/http_client.rs"]
mod http_client;
use http_client::{request, LOOPBACK};

use std::path::{Path, PathBuf};

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::{AsyncElement, ByteStreamEncoding, PropValue};
use g2g_plugins::hls::{parse, MediaPlaylist, Playlist};
use g2g_plugins::hlssink::HlsSink;
use g2g_plugins::hlssrc::HlsSrc;
use g2g_plugins::mp4muxn::Mp4MuxN;

const GOPS: usize = 12;
const PART_TARGET_MS: u64 = 500;
// 25 fps, so 400 ms chunks stay under the part target
const CHUNK_DURATION_MS: u64 = 400;

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2789", name)
}

async fn chunked_track() -> Vec<(Vec<u8>, FrameTiming)> {
    let muxer = Mp4MuxN::new(1)
        .with_cmaf(true)
        .with_fragment_duration_ms(1000)
        .with_chunk_duration_ms(CHUNK_DURATION_MS);
    mux(muxer, &h264_caps(), &synthetic_aus(GOPS)).await
}

fn ll_sink(dir: &Path) -> HlsSink {
    let mut sink = HlsSink::new(dir.join("seg%05d.m4s").to_string_lossy())
        .with_playlist_location(dir.join("ll.m3u8").to_string_lossy())
        .with_init_location(dir.join("init.mp4").to_string_lossy())
        .with_target_duration(2)
        .with_playlist_length(0)
        .with_max_files(0);
    sink.set_property("part-target", PropValue::Uint(PART_TARGET_MS))
        .unwrap();
    sink
}

fn read_playlist(dir: &Path) -> MediaPlaylist {
    let text = std::fs::read_to_string(dir.join("ll.m3u8")).unwrap();
    let Playlist::Media(playlist) = parse(&text).unwrap() else {
        panic!("a media playlist: {text}");
    };
    playlist
}

async fn push(sink: &mut HlsSink, frames: &[(Vec<u8>, FrameTiming)]) {
    for (bytes, timing) in frames {
        sink.process(frame(bytes.clone(), *timing), &mut NullSink)
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn parts_are_listed_for_the_newest_segments_and_the_one_being_written() {
    let dir = work_dir("parts");
    let track = chunked_track().await;
    let mut sink = ll_sink(&dir);
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    push(&mut sink, &track[..track.len() - 1]).await;

    let live = read_playlist(&dir);
    assert!(live.low_latency());
    assert_eq!(live.part_target_ms, Some(PART_TARGET_MS as u32));
    assert!(live.preload_hint_uri.is_some());
    let open = live.segments.last().unwrap();
    assert!(open.incomplete() && !open.parts.is_empty());
    let complete: Vec<_> = live.segments.iter().filter(|s| !s.incomplete()).collect();
    assert!(complete.len() > 3, "{} whole segments", complete.len());
    let (older, newest) = complete.split_at(complete.len() - 3);
    assert!(older.iter().all(|segment| segment.parts.is_empty()));
    for segment in newest {
        assert!(segment.parts[0].independent);
        let parts: Vec<u8> = segment
            .parts
            .iter()
            .flat_map(|part| std::fs::read(dir.join(&part.uri)).unwrap())
            .collect();
        assert_eq!(parts, std::fs::read(dir.join(&segment.uri)).unwrap());
    }

    push(&mut sink, &track[track.len() - 1..]).await;
    sink.process(PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();
    let ended = read_playlist(&dir);
    assert!(ended.end_list && ended.preload_hint_uri.is_none());
    assert!(ended.segments.iter().all(|segment| !segment.incomplete()));
}

#[tokio::test]
async fn blocking_requests_wait_for_the_part_they_name() {
    let dir = work_dir("blocking");
    let track = chunked_track().await;
    let mut sink = ll_sink(&dir).with_http_server(LOOPBACK, 0);
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let port = sink.http_port().unwrap();
    push(&mut sink, &track[..4]).await;

    let live = read_playlist(&dir);
    let next_msn =
        live.media_sequence + live.segments.iter().filter(|s| !s.incomplete()).count() as u64;
    let next_part = live
        .segments
        .last()
        .filter(|s| s.incomplete())
        .map_or(0, |s| s.parts.len());
    let hint = live.preload_hint_uri.clone().unwrap();
    let held = |path: String| tokio::spawn(async move { request(port, "GET", &path).await });
    let reload = held(format!(
        "/ll.m3u8?_HLS_msn={next_msn}&_HLS_part={next_part}"
    ));
    let hinted = held(format!("/{hint}"));
    tokio::time::sleep(core::time::Duration::from_millis(200)).await;
    assert!(!reload.is_finished() && !hinted.is_finished());

    let (far_head, _) = request(port, "GET", &format!("/ll.m3u8?_HLS_msn={}", next_msn + 3)).await;
    assert!(far_head.starts_with("HTTP/1.1 400"), "{far_head}");

    push(&mut sink, &track[4..5]).await;
    let wait = core::time::Duration::from_secs(5);
    let (head, body) = tokio::time::timeout(wait, reload).await.unwrap().unwrap();
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    assert!(String::from_utf8(body).unwrap().contains(&hint));
    let (head, body) = tokio::time::timeout(wait, hinted).await.unwrap().unwrap();
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    assert_eq!(body, std::fs::read(dir.join(&hint)).unwrap());
}

#[tokio::test]
async fn hlssrc_plays_the_parts_as_they_are_published() {
    let dir = work_dir("hlssrc");
    let track = chunked_track().await;
    let mut sink = ll_sink(&dir).with_http_server(LOOPBACK, 0);
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let port = sink.http_port().unwrap();
    push(&mut sink, &track[..2]).await;

    let player = async {
        let mut src = HlsSrc::new(format!("http://{LOOPBACK}:{port}/ll.m3u8"));
        src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
        let mut body = Body::default();
        src.run(&mut body).await.unwrap();
        body.0
    };
    let feeder = async {
        for chunk in &track[2..] {
            tokio::time::sleep(core::time::Duration::from_millis(20)).await;
            push(&mut sink, std::slice::from_ref(chunk)).await;
        }
        sink.process(PipelinePacket::Eos, &mut NullSink)
            .await
            .unwrap();
    };
    let (played, ()) = tokio::time::timeout(core::time::Duration::from_secs(20), async {
        tokio::join!(player, feeder)
    })
    .await
    .unwrap();

    let muxed = concat(&track);
    let init_len = std::fs::read(dir.join("init.mp4")).unwrap().len();
    assert!(played.len() > init_len, "parts followed the init segment");
    assert_eq!(played[..init_len], muxed[..init_len]);
    assert!(muxed.ends_with(&played[init_len..]));
}
