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

use std::path::Path;

use g2g_core::runtime::{is_raw_audio, is_raw_video, run_graph, GraphNode};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, Graph, MonotonicClock, PropValue, StreamType,
};
use g2g_plugins::gaplesssrc::gapless_playbin;
use g2g_plugins::textencoding::hex_decode;

use cenc_fixture::Track;
use dash_fixture::work_dir;
use drm_fixture::{encrypting_mux, hls_sink, package_hls, KEY, KID};
use launch::registry;
use separate_audio::{
    package, playbin_line, presented_by, presented_frames, source_tracks, write_dash,
    FirstFrameClock, CONTAINERS,
};

const MASTER_PLAYLIST: &str = "master.m3u8";
const MEDIA_PLAYLIST: &str = "stream_0.m3u8";
const KEY_FILE: &str = "k.key";
const LINK_CAPACITY: usize = 4;
const MAX_DEPTH: usize = 6;

fn raw_target(kind: StreamType) -> fn(&Caps) -> bool {
    match kind {
        StreamType::Audio => is_raw_audio,
        _ => is_raw_video,
    }
}

#[tokio::test]
async fn gapless_playbin_plays_a_one_stream_playlist_or_mpd() {
    for track in source_tracks().await {
        let kind = StreamType::of(&track.caps);
        for encoding in CONTAINERS {
            let dir = work_dir("m3225", &format!("{encoding:?}{}", kind.name()));
            let tracks = std::slice::from_ref(&track);
            let mpd = package(&dir, encoding, tracks, &[]).await;
            let master = separate_audio::package_hls(&dir, encoding, tracks, &[]).await;
            let media = master.replace(MASTER_PLAYLIST, MEDIA_PLAYLIST);
            for uri in [mpd, master, media] {
                let (graph, controller) = gapless_playbin(
                    &registry(),
                    &[&uri],
                    FirstFrameClock::default(),
                    &raw_target(kind),
                    MAX_DEPTH,
                )
                .unwrap_or_else(|error| panic!("{uri}: {error:?}"));
                controller.finish();
                assert_eq!(play(&uri, graph).await, [kind.name()], "{uri}");
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

async fn encrypted(track: &Track, scheme: &str) -> Vec<(Vec<u8>, g2g_core::frame::FrameTiming)> {
    dash_fixture::mux(encrypting_mux(scheme, &[]), &track.caps, &track.frames).await
}

async fn play(uri: &str, graph: Graph<GraphNode>) -> Vec<&'static str> {
    let presented = presented_by(async {
        run_graph(graph, &MonotonicClock, LINK_CAPACITY)
            .await
            .unwrap_or_else(|error| panic!("{uri}: {error:?}"));
    })
    .await;
    presented.into_keys().collect()
}

// a playlist whose EXT-X-KEY has the URI of the key, beside a master playlist for it
async fn encrypted_playlists(dir: &Path, track: &Track, scheme: &str) -> [String; 2] {
    let mut sink = hls_sink(dir);

    sink.set_property("key-uri", PropValue::Str(KEY_FILE.into()))
        .unwrap();
    package_hls(&mut sink, &encrypted(track, scheme).await)
        .await
        .unwrap();
    std::fs::write(dir.join(KEY_FILE), hex_decode(KEY).unwrap()).unwrap();
    let codecs = match StreamType::of(&track.caps) {
        StreamType::Audio => "mp4a.40.2",
        _ => "avc1.64000a",
    };
    let master =
        format!("#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=100000,CODECS=\"{codecs}\"\nindex.m3u8\n");
    std::fs::write(dir.join(MASTER_PLAYLIST), master).unwrap();
    ["index.m3u8", MASTER_PLAYLIST].map(|playlist| launch::file_uri(&dir.join(playlist)))
}

#[tokio::test]
async fn an_encrypted_fmp4_playlist_or_mpd_plays_in_every_uri_element() {
    for track in source_tracks().await {
        let stream_type = StreamType::of(&track.caps);
        let kind = stream_type.name();
        for scheme in ["cenc", "cbcs"] {
            let dir = work_dir("m3225", &format!("{scheme}{kind}"));
            let playlists = encrypted_playlists(&dir, &track, scheme).await;
            let mpd = write_dash(
                &dir,
                ByteStreamEncoding::IsoBmff,
                &[encrypted(&track, scheme).await],
            )
            .await;
            let keys = format!("decryption-keys={KID}:{KEY}");
            let mut lines = vec![
                format!("uridecodebin uri={mpd} {keys} ! {{sink}}"),
                format!("{} {keys}", playbin_line(&mpd)),
            ];
            for uri in &playlists {
                lines.extend([
                    playbin_line(uri),
                    format!("uridecodebin uri={uri} ! {{sink}}"),
                    format!("uridecodebin uri={uri} {keys} ! {{sink}}"),
                    format!("uriplaylistbin uris={uri} iterations=2 ! {{sink}}"),
                ]);
            }
            for line in lines {
                let presented = presented_frames(&line).await;
                let kinds: Vec<_> = presented.into_keys().collect();
                assert_eq!(kinds, [kind], "{line}");
            }
            for uri in &playlists {
                let sink = FirstFrameClock::default();
                let graph = registry()
                    .build_uridecodebin(uri, sink, &raw_target(stream_type), MAX_DEPTH)
                    .unwrap_or_else(|error| panic!("{uri}: {error:?}"));
                assert_eq!(play(uri, graph).await, [kind], "{uri}");
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

#[tokio::test]
async fn an_encrypted_playlist_item_with_separate_sound_plays() {
    let dir = work_dir("m3225", "separate");
    for track in source_tracks().await {
        let track_dir = dir.join(StreamType::of(&track.caps).name());
        std::fs::create_dir_all(&track_dir).unwrap();
        encrypted_playlists(&track_dir, &track, "cbcs").await;
    }
    let master = dir.join(MASTER_PLAYLIST);
    let playlist = "#EXTM3U
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"sound\",NAME=\"en\",DEFAULT=YES,URI=\"audio/index.m3u8\"
#EXT-X-STREAM-INF:BANDWIDTH=100000,CODECS=\"avc1.64000a,mp4a.40.2\",AUDIO=\"sound\"
video/index.m3u8
";
    std::fs::write(&master, playlist).unwrap();
    let uri = launch::file_uri(&master);
    let line = format!("uriplaylistbin name=p uris={uri} p. ! {{sink}} p. ! {{sink}}");
    let presented = presented_frames(&line).await;
    let kinds: Vec<_> = presented.into_keys().collect();
    assert_eq!(kinds, ["audio", "video"], "{line}");
    let _ = std::fs::remove_dir_all(&dir);
}
