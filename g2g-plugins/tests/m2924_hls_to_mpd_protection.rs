// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "hls", feature = "dash"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/launch.rs"]
mod launch;

use std::path::{Path, PathBuf};

use g2g_core::frame::FrameTiming;
use g2g_core::{AsyncElement, MultiInputElement, PropValue};
use g2g_plugins::hlstompd::{mpd_from_hls, HlsToMpdFailure};
use g2g_plugins::mpd::{
    parse, write_mpd, AdaptationSet, ContentProtection, Mpd, MP4_PROTECTION_SCHEME,
};
use g2g_plugins::textencoding::{base64_encode, uuid_text};

use dash_fixture::mux;
use drm_fixture::{
    encrypting_mux, hls_sink, package_hls, playready_pssh, rotating_track, video_source,
    widevine_pssh, KEY, KID, KID_BYTES, PLAYREADY_URN, SECOND_KID, WIDEVINE_SYSTEM_ID,
    WIDEVINE_URN,
};
use launch::{file_uri, launch as run_line, try_launch};

const TRICK_MODE_SCHEME: &str = "http://dashif.org/guidelines/trickmode";
const SET_SWITCHING_SCHEME: &str = "urn:mpeg:dash:adaptation-set-switching:2016";

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2924", name)
}

// the MPD a player reads: converted, written and parsed back
async fn convert(playlist: &Path) -> Result<Mpd, HlsToMpdFailure> {
    let mpd = mpd_from_hls(playlist.to_str().unwrap())
        .await
        .map_err(|error| error.reason)?;
    let text = write_mpd(&mpd).unwrap();
    std::fs::write(playlist.with_extension("mpd"), &text).unwrap();
    assert_eq!(parse(&text).unwrap(), mpd);
    Ok(mpd)
}

fn protection<'a>(set: &'a AdaptationSet, scheme: &str) -> &'a ContentProtection {
    set.content_protections
        .iter()
        .find(|protection| protection.scheme_id_uri == scheme)
        .unwrap_or_else(|| panic!("no {scheme} in {:?}", set.content_protections))
}

async fn encrypted_video(scheme: &str, kid: &str, pssh: &[u8]) -> Vec<(Vec<u8>, FrameTiming)> {
    let (caps, access_units) = video_source().await;
    let mut muxer = encrypting_mux(scheme, pssh);
    muxer
        .set_property("encryption-kid", PropValue::Str(kid.into()))
        .unwrap();
    mux(muxer, &caps, &access_units).await
}

async fn package_with_key_uri(dir: &Path, track: &[(Vec<u8>, FrameTiming)]) -> PathBuf {
    let mut sink = hls_sink(dir);
    sink.set_property("key-uri", PropValue::Str("k.key".into()))
        .unwrap();
    package_hls(&mut sink, track).await.unwrap();
    dir.join("index.m3u8")
}

#[tokio::test]
async fn a_sample_aes_playlist_names_its_scheme_key_id_and_drm_systems() {
    let (_, access_units) = video_source().await;
    let source: Vec<Vec<u8>> = access_units.into_iter().map(|(bytes, _)| bytes).collect();
    let pssh = [widevine_pssh(), playready_pssh()].concat();
    for scheme in ["cenc", "cbcs"] {
        let dir = work_dir(scheme);
        let track = encrypted_video(scheme, KID, &pssh).await;
        let playlist = package_with_key_uri(&dir, &track).await;
        let mpd = convert(&playlist).await.unwrap();
        let set = &mpd.periods[0].adaptation_sets[0];
        let mp4 = protection(set, MP4_PROTECTION_SCHEME);
        assert_eq!(mp4.value.as_deref(), Some(scheme));
        assert_eq!(mp4.default_kid, Some(uuid_text(&KID_BYTES)));
        assert_eq!(
            protection(set, WIDEVINE_URN).pssh,
            Some(base64_encode(&widevine_pssh()))
        );
        assert!(protection(set, PLAYREADY_URN).playready_object.is_some());

        let line = format!(
            "dashsrc location={} ! fmp4demux",
            file_uri(&playlist.with_extension("mpd"))
        );
        assert!(try_launch(&line).await.is_err());
        let played = run_line(&format!("{line} decryption-key={KEY}")).await;
        assert_eq!(played, source, "{scheme}");
    }
}

#[tokio::test]
async fn drm_data_only_the_playlist_has_is_described() {
    let dir = work_dir("playlist-pssh");
    let track = encrypted_video("cbcs", KID, &[]).await;
    let playlist = package_with_key_uri(&dir, &track).await;
    let text = std::fs::read_to_string(&playlist).unwrap();
    let key_line = text
        .lines()
        .find(|line| line.starts_with("#EXT-X-KEY"))
        .unwrap();
    let playready_object = "AAECAw==";
    let with_drm = format!(
        "#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"data:text/plain;base64,{}\",KEYFORMAT=\"{WIDEVINE_URN}\"\n\
         #EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"data:text/plain;charset=UTF-16;base64,{playready_object}\",KEYFORMAT=\"com.microsoft.playready\"\n\
         #EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"skd://key\",KEYFORMAT=\"com.apple.streamingkeydelivery\"",
        base64_encode(&widevine_pssh())
    );
    std::fs::write(&playlist, text.replace(key_line, &with_drm)).unwrap();
    let mpd = convert(&playlist).await.unwrap();
    let set = &mpd.periods[0].adaptation_sets[0];
    assert_eq!(
        protection(set, WIDEVINE_URN).pssh,
        Some(base64_encode(&widevine_pssh()))
    );
    let playready = protection(set, PLAYREADY_URN);
    assert_eq!(
        playready.playready_object.as_deref(),
        Some(playready_object)
    );
}

#[tokio::test]
async fn a_rotating_playlist_names_no_key() {
    let dir = work_dir("rotating");
    package_hls(&mut hls_sink(&dir), &rotating_track("cbcs").await)
        .await
        .unwrap();
    let mpd = convert(&dir.join("index.m3u8")).await.unwrap();
    let set = &mpd.periods[0].adaptation_sets[0];
    assert_eq!(protection(set, MP4_PROTECTION_SCHEME).default_kid, None);
    let widevine = format!("urn:uuid:{}", uuid_text(&WIDEVINE_SYSTEM_ID));
    assert_eq!(protection(set, &widevine).pssh, None);
}

#[tokio::test]
async fn variants_under_different_keys_are_sets_a_player_can_switch_between() {
    let dir = work_dir("two-keys");
    let second_kid = g2g_plugins::textencoding::hex_encode(&SECOND_KID);
    for (name, kid) in [("low", KID), ("high", &second_kid)] {
        let variant = dir.join(name);
        std::fs::create_dir_all(&variant).unwrap();
        package_with_key_uri(&variant, &encrypted_video("cenc", kid, &[]).await).await;
    }
    let playlist = dir.join("ladder.m3u8");
    std::fs::write(
        &playlist,
        "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1000\nlow/index.m3u8\n\
         #EXT-X-STREAM-INF:BANDWIDTH=2000\nhigh/index.m3u8\n",
    )
    .unwrap();
    let mpd = convert(&playlist).await.unwrap();
    let described: Vec<_> = mpd.periods[0]
        .adaptation_sets
        .iter()
        .map(|set| {
            let [switching] = &set.supplemental_properties[..] else {
                panic!("one property: {set:?}");
            };
            assert_eq!(switching.scheme_id_uri, SET_SWITCHING_SCHEME);
            (
                protection(set, MP4_PROTECTION_SCHEME).default_kid.clone(),
                set.id.unwrap(),
                switching.value.clone().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        described,
        [
            (Some(uuid_text(&KID_BYTES)), 1, "2".into()),
            (Some(uuid_text(&SECOND_KID)), 2, "1".into()),
        ]
    );
}

#[tokio::test]
async fn keys_dash_cannot_describe_are_refused() {
    let dir = work_dir("refused");
    let track = encrypted_video("cbcs", KID, &[]).await;
    let playlist = package_with_key_uri(&dir, &track).await;
    let text = std::fs::read_to_string(&playlist).unwrap();
    let segment = text.lines().find(|line| line.ends_with(".m4s")).unwrap();
    let extinf = text
        .lines()
        .find(|line| line.starts_with("#EXTINF"))
        .unwrap();
    let another_key = format!(
        "#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"other.key\"\n{extinf}\n{segment}\n#EXT-X-ENDLIST"
    );
    let cases = [
        (
            text.replace("SAMPLE-AES", "AES-128"),
            HlsToMpdFailure::Encrypted,
        ),
        (
            text.replace("#EXT-X-ENDLIST", &another_key),
            HlsToMpdFailure::KeyChange,
        ),
    ];
    for (text, reason) in cases {
        std::fs::write(&playlist, &text).unwrap();
        assert_eq!(convert(&playlist).await, Err(reason), "{text}");
    }
}

// three one-second GOPs with an I-frame playlist, in fragments of `chunk_ms`, 0 for one per GOP
async fn i_frame_presentation(dir: &Path, chunk_ms: u64) -> PathBuf {
    let access_units = hls_mux_fixture::synthetic_aus(3);
    let muxer = dash_fixture::cmaf_mux().with_chunk_duration_ms(chunk_ms);
    let track = mux(muxer, &hls_mux_fixture::h264_caps(), &access_units).await;
    let mut sink = hls_sink(dir);
    sink.set_property(
        "i-frame-playlist-location",
        PropValue::Str(dir.join("iframes.m3u8").to_str().unwrap().into()),
    )
    .unwrap();
    package_hls(&mut sink, &track).await.unwrap();
    let playlist = dir.join("master.m3u8");
    std::fs::write(
        &playlist,
        "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=9000\nindex.m3u8\n\
         #EXT-X-I-FRAME-STREAM-INF:BANDWIDTH=700,URI=\"iframes.m3u8\"\n",
    )
    .unwrap();
    playlist
}

#[tokio::test]
async fn an_i_frame_playlist_becomes_the_trick_mode_set_of_its_video() {
    const PICTURE_MS: u64 = 40;
    const GOPS: usize = 3;
    let dir = work_dir("trick-mode");
    let playlist = i_frame_presentation(&dir, PICTURE_MS).await;
    let mpd = convert(&playlist).await.unwrap();
    assert_eq!(mpd.duration_secs, GOPS as f64);
    let [video, trick_mode] = &mpd.periods[0].adaptation_sets[..] else {
        panic!("two sets: {mpd:?}");
    };
    assert!(video.essential_properties.is_empty());
    let [property] = &trick_mode.essential_properties[..] else {
        panic!("one property: {trick_mode:?}");
    };
    assert_eq!(property.scheme_id_uri, TRICK_MODE_SCHEME);
    assert_eq!(property.value, video.id.map(|id| id.to_string()));
    let representation = &trick_mode.representations[0];
    assert_eq!(representation.bandwidth, 700);
    assert_eq!(representation.coding_dependency, Some(false));
    let segments = representation.resolved_segments(mpd.duration_secs);
    assert_eq!(segments.len(), GOPS);
    assert!(segments.iter().all(|segment| segment.byte_range.is_some()));
}

#[tokio::test]
async fn i_frame_ranges_that_cut_a_fragment_are_left_out() {
    const FRAGMENT_PER_GOP: u64 = 0;
    let playlist = i_frame_presentation(&work_dir("cut-fragments"), FRAGMENT_PER_GOP).await;
    let mpd = convert(&playlist).await.unwrap();
    let [video] = &mpd.periods[0].adaptation_sets[..] else {
        panic!("one set: {mpd:?}");
    };
    assert!(video.essential_properties.is_empty());
}
