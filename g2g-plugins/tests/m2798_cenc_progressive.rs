// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "mp4-cenc")]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use g2g_core::{MultiInputElement, PropValue};
use g2g_plugins::mp4muxn::Mp4MuxN;

use cenc_fixture::{av_source, demux, frame_bytes, mux, try_demux, Track};
use ffmpeg_tool::{framemd5, have_ffmpeg};

const KEY: &str = "00112233445566778899aabbccddeeff";
const KID: &str = "102132435465768798a9bacbdcedfe0f";
const KEY_BYTES: [u8; 16] = [
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
];
const KID_BYTES: [u8; 16] = [
    0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f,
];
const SCHEMES: [&str; 2] = ["cenc", "cbcs"];
// senc's entries follow its header, version, flags and sample count
const SENC_ENTRIES_AT: usize = 16;
// saio version 1: header, version, flags and entry count, then a 64-bit offset
const SAIO_OFFSET_AT: usize = 16;

fn progressive_mux(scheme: &str, faststart: bool) -> Mp4MuxN {
    let mut mux = Mp4MuxN::new(2)
        .with_fragmented(false)
        .with_faststart(faststart);
    for (name, value) in [
        ("encryption-scheme", scheme),
        ("encryption-key", KEY),
        ("encryption-kid", KID),
    ] {
        mux.set_property(name, PropValue::Str(value.into()))
            .unwrap();
    }
    mux
}

async fn file(mux_with_keys: Mp4MuxN, source: &[Track]) -> Vec<u8> {
    mux(mux_with_keys, source).await.unwrap().concat()
}

// the absolute position of each box of this type, found by its fourcc
fn box_starts(file: &[u8], kind: &[u8; 4]) -> Vec<usize> {
    file.windows(4)
        .enumerate()
        .filter(|(_, window)| window == kind)
        .map(|(at, _)| at - 4)
        .collect()
}

#[tokio::test]
async fn progressive_files_decrypt_back_to_the_clear_frames() {
    let source = av_source().await;
    let clear_mux = Mp4MuxN::new(2).with_fragmented(false);
    let clear = frame_bytes(&demux(&file(clear_mux, &source).await, &[]).await);
    assert!(clear.iter().all(|track| !track.is_empty()));
    for scheme in SCHEMES {
        for faststart in [false, true] {
            let encrypted = file(progressive_mux(scheme, faststart), &source).await;
            let decrypted = frame_bytes(&demux(&encrypted, &[(KID_BYTES, KEY_BYTES)]).await);
            assert_eq!(decrypted, clear, "{scheme} faststart={faststart}");
            let garbled = frame_bytes(&demux(&encrypted, &[(KID_BYTES, [0; 16])]).await);
            assert_ne!(garbled, clear, "{scheme} faststart={faststart}");
            assert!(
                try_demux(&encrypted, &[]).await.is_err(),
                "{scheme} faststart={faststart}: an encrypted track without a key fails"
            );
        }
    }
}

#[tokio::test]
async fn saio_points_at_the_senc_entries() {
    let source = av_source().await;
    for scheme in SCHEMES {
        for faststart in [false, true] {
            let encrypted = file(progressive_mux(scheme, faststart), &source).await;
            let saios = box_starts(&encrypted, b"saio");
            let sencs = box_starts(&encrypted, b"senc");
            // cbcs audio takes the constant IV whole, so only video carries aux info
            let expected_tracks = if scheme == "cenc" { 2 } else { 1 };
            assert_eq!(saios.len(), expected_tracks, "{scheme}");
            assert_eq!(sencs.len(), expected_tracks, "{scheme}");
            for (saio, senc) in saios.into_iter().zip(sencs) {
                assert_eq!(encrypted[saio + 8], 1, "saio version 1");
                let offset = u64::from_be_bytes(
                    encrypted[saio + SAIO_OFFSET_AT..saio + SAIO_OFFSET_AT + 8]
                        .try_into()
                        .unwrap(),
                ) as usize;
                assert_eq!(
                    offset,
                    senc + SENC_ENTRIES_AT,
                    "{scheme} faststart={faststart}"
                );
            }
        }
    }
}

#[tokio::test]
async fn key_rotation_stays_fragmented() {
    let source = av_source().await;
    let mut mux = Mp4MuxN::new(2).with_fragmented(false);
    for (name, value) in [
        ("encryption-scheme", "cenc"),
        ("encryption-keys", &format!("{KID}:{KEY}")[..]),
    ] {
        mux.set_property(name, PropValue::Str(value.into()))
            .unwrap();
    }
    mux.set_property("crypto-period-duration", PropValue::Uint(1000))
        .unwrap();
    assert!(mux.configure_pipeline(0, &source[0].caps).is_err());
}

// CI runners have no ffmpeg
#[tokio::test]
async fn ffmpeg_decrypts_progressive_files_to_the_clear_packets() {
    if !have_ffmpeg() {
        return;
    }
    let source = av_source().await;
    let dir = std::env::temp_dir().join(format!("g2g-m2798-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let clear_path = dir.join("clear.mp4");
    let clear_mux = Mp4MuxN::new(2).with_fragmented(false);
    std::fs::write(&clear_path, file(clear_mux, &source).await).unwrap();
    let expected = framemd5(&clear_path, None);
    for scheme in SCHEMES {
        for faststart in [false, true] {
            let path = dir.join(format!("{scheme}-{faststart}.mp4"));
            std::fs::write(
                &path,
                file(progressive_mux(scheme, faststart), &source).await,
            )
            .unwrap();
            assert_eq!(
                framemd5(&path, Some(KEY)),
                expected,
                "{scheme} faststart={faststart}"
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
