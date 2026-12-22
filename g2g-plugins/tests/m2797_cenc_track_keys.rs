// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "mp4-cenc")]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use g2g_core::{MultiInputElement, PropValue};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::textencoding::hex_encode;

use cenc_fixture::{av_source, demux, frame_bytes, mux, try_demux, Track};

const SCHEMES: [&str; 2] = ["cenc", "cbcs"];
const VIDEO_KEY: [u8; 16] = [0x11; 16];
const VIDEO_KID: [u8; 16] = [0xa1; 16];
const AUDIO_KEY: [u8; 16] = [0x22; 16];
const AUDIO_KID: [u8; 16] = [0xb2; 16];
// av_h264_aac.mp4 demuxes to video on input 0 and audio on input 1
const VIDEO_INPUT: usize = 0;
const AUDIO_INPUT: usize = 1;

fn set(mux: &mut Mp4MuxN, name: &str, value: &str) {
    mux.set_property(name, PropValue::Str(value.into()))
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
}

fn set_track_key(mux: &mut Mp4MuxN, input: usize, kid: [u8; 16], key: [u8; 16]) {
    set(
        mux,
        &format!("sink{input}-encryption-kid"),
        &hex_encode(&kid),
    );
    set(
        mux,
        &format!("sink{input}-encryption-key"),
        &hex_encode(&key),
    );
}

fn scheme_mux(scheme: &str) -> Mp4MuxN {
    let mut mux = Mp4MuxN::new(2);
    set(&mut mux, "encryption-scheme", scheme);
    mux
}

// every track keyed on its own pad
fn track_keyed_mux(scheme: &str) -> Mp4MuxN {
    let mut mux = scheme_mux(scheme);
    set_track_key(&mut mux, VIDEO_INPUT, VIDEO_KID, VIDEO_KEY);
    set_track_key(&mut mux, AUDIO_INPUT, AUDIO_KID, AUDIO_KEY);
    mux
}

// the element key for video, the audio pad's own key for audio
fn overriding_mux(scheme: &str) -> Mp4MuxN {
    let mut mux = scheme_mux(scheme);
    set(&mut mux, "encryption-kid", &hex_encode(&VIDEO_KID));
    set(&mut mux, "encryption-key", &hex_encode(&VIDEO_KEY));
    set_track_key(&mut mux, AUDIO_INPUT, AUDIO_KID, AUDIO_KEY);
    mux
}

async fn file(mux_with_keys: Mp4MuxN, source: &[Track]) -> Vec<u8> {
    mux(mux_with_keys, source).await.unwrap().concat()
}

fn moov(file: &[u8]) -> &[u8] {
    let mut at = 0;
    loop {
        let size = u32::from_be_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        if &file[at + 4..at + 8] == b"moov" {
            return &file[at..at + size];
        }
        at += size;
    }
}

// every box of this type in the moov, found by its fourcc
fn boxes_named<'a>(file: &'a [u8], kind: &[u8; 4]) -> Vec<&'a [u8]> {
    let file = moov(file);
    file.windows(4)
        .enumerate()
        .filter(|(_, window)| window == kind)
        .map(|(at, _)| {
            let size = u32::from_be_bytes(file[at - 4..at].try_into().unwrap()) as usize;
            &file[at + 4..at - 4 + size]
        })
        .collect()
}

// tenc: version and flags, a reserved byte, the pattern, isProtected, the IV size, then the KID
fn tenc_kids(file: &[u8]) -> Vec<[u8; 16]> {
    const KID_AT: usize = 8;
    boxes_named(file, b"tenc")
        .into_iter()
        .map(|tenc| tenc[KID_AT..KID_AT + 16].try_into().unwrap())
        .collect()
}

// pssh version 1: version and flags, the SystemID, the KID count, then the KIDs
fn pssh_kids(file: &[u8]) -> Vec<[u8; 16]> {
    const COUNT_AT: usize = 20;
    let pssh = boxes_named(file, b"pssh")[0];
    let count = u32::from_be_bytes(pssh[COUNT_AT..COUNT_AT + 4].try_into().unwrap()) as usize;
    pssh[COUNT_AT + 4..COUNT_AT + 4 + count * 16]
        .as_chunks::<16>()
        .0
        .to_vec()
}

#[tokio::test]
async fn each_track_decrypts_only_with_its_own_key() {
    let source = av_source().await;
    let clear = frame_bytes(&demux(&file(Mp4MuxN::new(2), &source).await, &[]).await);
    for scheme in SCHEMES {
        for (shape, mux) in [
            ("track keys", track_keyed_mux(scheme)),
            ("element key and a track key", overriding_mux(scheme)),
        ] {
            let encrypted = file(mux, &source).await;
            assert_eq!(
                tenc_kids(&encrypted),
                [VIDEO_KID, AUDIO_KID],
                "{scheme} {shape}"
            );
            assert_eq!(
                pssh_kids(&encrypted),
                [VIDEO_KID, AUDIO_KID],
                "{scheme} {shape}"
            );
            let both = [(VIDEO_KID, VIDEO_KEY), (AUDIO_KID, AUDIO_KEY)];
            assert_eq!(
                frame_bytes(&demux(&encrypted, &both).await),
                clear,
                "{scheme} {shape}"
            );
            let swapped = [(VIDEO_KID, AUDIO_KEY), (AUDIO_KID, VIDEO_KEY)];
            assert_ne!(
                frame_bytes(&demux(&encrypted, &swapped).await),
                clear,
                "{scheme} {shape}"
            );
            let video_only = [(VIDEO_KID, VIDEO_KEY)];
            assert!(
                try_demux(&encrypted, &video_only).await.is_err(),
                "{scheme} {shape}: the audio track needs its own key"
            );
        }
    }
}

#[tokio::test]
async fn a_track_key_reads_back_its_kid_only() {
    let mux = track_keyed_mux("cenc");
    assert_eq!(
        mux.get_property("sink1-encryption-kid"),
        Some(PropValue::Str(hex_encode(&AUDIO_KID)))
    );
    assert_eq!(mux.get_property("sink1-encryption-key"), None);
}

#[tokio::test]
async fn bad_track_keys_fail() {
    let source = av_source().await;
    let audio_caps = &source[AUDIO_INPUT].caps;

    let mut mux = scheme_mux("cenc");
    assert!(mux
        .set_property(
            "sink2-encryption-kid",
            PropValue::Str(hex_encode(&AUDIO_KID))
        )
        .is_err());

    let kid_without_key = {
        let mut mux = scheme_mux("cenc");
        set(&mut mux, "sink1-encryption-kid", &hex_encode(&AUDIO_KID));
        mux
    };
    let audio_without_any_key = {
        let mut mux = scheme_mux("cbcs");
        set_track_key(&mut mux, VIDEO_INPUT, VIDEO_KID, VIDEO_KEY);
        mux
    };
    let track_keys_under_rotation = {
        let mut mux = scheme_mux("cenc");
        set(
            &mut mux,
            "encryption-keys",
            &format!("{}:{}", hex_encode(&VIDEO_KID), hex_encode(&VIDEO_KEY)),
        );
        mux.set_property("crypto-period-duration", PropValue::Uint(1000))
            .unwrap();
        set_track_key(&mut mux, AUDIO_INPUT, AUDIO_KID, AUDIO_KEY);
        mux
    };
    let one_kid_two_keys = {
        let mut mux = scheme_mux("cenc");
        set_track_key(&mut mux, VIDEO_INPUT, VIDEO_KID, VIDEO_KEY);
        set_track_key(&mut mux, AUDIO_INPUT, VIDEO_KID, AUDIO_KEY);
        mux
    };
    for (name, mut mux) in [
        ("kid without key", kid_without_key),
        ("audio without any key", audio_without_any_key),
        ("track keys under rotation", track_keys_under_rotation),
        ("one kid, two keys", one_kid_two_keys),
    ] {
        assert!(
            mux.configure_pipeline(AUDIO_INPUT, audio_caps).is_err(),
            "{name}"
        );
    }
}
