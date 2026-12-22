// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "mp4-cenc")]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;

use g2g_core::{Caps, Dim, MultiInputElement, PropValue, Rate, VideoCodec};
use g2g_plugins::mp4muxn::Mp4MuxN;

use cenc_fixture::{av_source, demux, fixture, frame_bytes, mux, Track};
use ffmpeg_tool::{framemd5, have_ffmpeg};
use parsed_access_units::parsed_access_units;

const KEY: &str = "00112233445566778899aabbccddeeff";
const KID: &str = "102132435465768798a9bacbdcedfe0f";
const KEY_BYTES: [u8; 16] = [
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
];
const KID_BYTES: [u8; 16] = [
    0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f,
];
const SCHEMES: [&str; 2] = ["cenc", "cbcs"];
const AVCC_LENGTH_SIZE: usize = 4;
// av_h264_aac.mp4 carries video on its first track
const VIDEO_TRACK_ID: u32 = 1;

fn encrypting_mux(inputs: usize, scheme: &str) -> Mp4MuxN {
    let mut mux = Mp4MuxN::new(inputs);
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

async fn h265_source() -> Vec<Track> {
    let frames = parsed_access_units(VideoCodec::H265, &fixture("h265_640x480_bframes.h265"))
        .await
        .into_iter()
        .map(|frame| {
            (
                frame.domain.as_system_slice().unwrap().to_vec(),
                frame.timing,
            )
        })
        .collect();
    let caps = Caps::CompressedVideo {
        codec: VideoCodec::H265,
        width: Dim::Fixed(640),
        height: Dim::Fixed(480),
        framerate: Rate::Fixed(30 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    };
    vec![Track { caps, frames }]
}

// the payload of the first top-level box of this type
fn top_level_box<'a>(fragment: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    let mut at = 0;
    while at + 8 <= fragment.len() {
        let size = u32::from_be_bytes(fragment[at..at + 4].try_into().unwrap()) as usize;
        if &fragment[at + 4..at + 8] == kind {
            return Some(&fragment[at + 8..at + size]);
        }
        at += size;
    }
    None
}

// the tfhd track_ID of a fragment's first traf
fn track_id(fragment: &[u8]) -> u32 {
    let traf = top_level_box(top_level_box(fragment, b"moof").unwrap(), b"traf").unwrap();
    let tfhd = top_level_box(traf, b"tfhd").unwrap();
    u32::from_be_bytes(tfhd[4..8].try_into().unwrap())
}

#[tokio::test]
async fn each_scheme_decrypts_back_to_the_clear_access_units() {
    for (source, codec) in [
        (av_source().await, "h264+aac"),
        (h265_source().await, "h265"),
    ] {
        let clear = mux(Mp4MuxN::new(source.len()), &source)
            .await
            .unwrap()
            .concat();
        let clear_units = frame_bytes(&demux(&clear, &[]).await);
        assert!(clear_units.iter().all(|units| !units.is_empty()), "{codec}");
        for scheme in SCHEMES {
            let encrypted = mux(encrypting_mux(source.len(), scheme), &source)
                .await
                .unwrap()
                .concat();
            let decrypted = frame_bytes(&demux(&encrypted, &[(KID_BYTES, KEY_BYTES)]).await);
            assert_eq!(decrypted, clear_units, "{codec} {scheme}");
            let wrong_key = frame_bytes(&demux(&encrypted, &[(KID_BYTES, [0; 16])]).await);
            assert_ne!(wrong_key, clear_units, "{codec} {scheme}");
        }
    }
}

#[tokio::test]
async fn ciphertext_keeps_nal_lengths_and_headers_clear() {
    let source = av_source().await;
    let clear = mux(Mp4MuxN::new(source.len()), &source).await.unwrap();
    for scheme in SCHEMES {
        let encrypted = mux(encrypting_mux(source.len(), scheme), &source)
            .await
            .unwrap();
        let moov = top_level_box(&encrypted[0], b"moov").unwrap();
        for (protected, original) in [(b"encv", b"avc1"), (b"enca", b"mp4a")] {
            assert!(moov.windows(4).any(|w| w == protected), "{scheme}");
            let frma = [b"frma".as_slice(), original].concat();
            assert!(moov.windows(8).any(|w| w == frma), "{scheme}");
        }
        assert!(moov.windows(4).any(|w| w == b"pssh"), "{scheme}");
        assert_eq!(encrypted.len(), clear.len());
        let mut changed_samples = 0;
        for (encrypted, clear) in encrypted.iter().zip(&clear) {
            let sample = top_level_box(encrypted, b"mdat").unwrap();
            let clear_sample = top_level_box(clear, b"mdat").unwrap();
            assert_eq!(sample.len(), clear_sample.len());
            changed_samples += usize::from(sample != clear_sample);
            if track_id(clear) != VIDEO_TRACK_ID {
                continue;
            }
            let mut at = 0;
            while at < clear_sample.len() {
                let nal_len =
                    u32::from_be_bytes(clear_sample[at..at + AVCC_LENGTH_SIZE].try_into().unwrap())
                        as usize;
                let header_end = at + AVCC_LENGTH_SIZE + 1;
                assert_eq!(sample[at..header_end], clear_sample[at..header_end]);
                at += AVCC_LENGTH_SIZE + nal_len;
            }
        }
        assert!(changed_samples > clear.len() / 2, "{scheme}");
    }
}

#[tokio::test]
async fn bad_encryption_settings_fail_configure() {
    let source = av_source().await;
    let video_caps = &source[0].caps;
    let missing_key = {
        let mut mux = Mp4MuxN::new(1);
        mux.set_property("encryption-scheme", PropValue::Str("cenc".into()))
            .unwrap();
        mux.set_property("encryption-kid", PropValue::Str(KID.into()))
            .unwrap();
        mux
    };
    let missing_kid = {
        let mut mux = Mp4MuxN::new(1);
        mux.set_property("encryption-scheme", PropValue::Str("cbcs".into()))
            .unwrap();
        mux.set_property("encryption-key", PropValue::Str(KEY.into()))
            .unwrap();
        mux
    };
    let progressive = encrypting_mux(1, "cenc").with_fragmented(false);
    let cbcs_with_a_cenc_iv = {
        let mut mux = encrypting_mux(1, "cbcs");
        mux.set_property("encryption-iv", PropValue::Str("0011223344556677".into()))
            .unwrap();
        mux
    };
    for (name, mut mux) in [
        ("missing key", missing_key),
        ("missing kid", missing_kid),
        ("progressive", progressive),
        ("cbcs with an 8-byte iv", cbcs_with_a_cenc_iv),
    ] {
        assert!(mux.configure_pipeline(0, video_caps).is_err(), "{name}");
    }
    let vp8 = Caps::CompressedVideo {
        codec: VideoCodec::Vp8,
        width: Dim::Fixed(64),
        height: Dim::Fixed(48),
        framerate: Rate::Fixed(25 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    };
    assert!(encrypting_mux(1, "cenc")
        .configure_pipeline(0, &vp8)
        .is_err());

    let mut mux = Mp4MuxN::new(1);
    for (name, value) in [
        ("encryption-scheme", "cens"),
        ("encryption-key", "0011"),
        ("encryption-kid", "not hex at all, 32 characters!!!"),
        ("encryption-iv", "00112233"),
    ] {
        assert!(
            mux.set_property(name, PropValue::Str(value.into()))
                .is_err(),
            "{name}"
        );
    }
}

// CI runners have no ffmpeg
#[tokio::test]
async fn ffmpeg_decrypts_both_schemes_to_the_clear_packets() {
    if !have_ffmpeg() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("g2g-m2783-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (source, codec) in [(av_source().await, "h264"), (h265_source().await, "h265")] {
        let clear_path = dir.join(format!("{codec}-clear.mp4"));
        let clear = mux(Mp4MuxN::new(source.len()), &source)
            .await
            .unwrap()
            .concat();
        std::fs::write(&clear_path, clear).unwrap();
        let expected = framemd5(&clear_path, None);
        for scheme in SCHEMES {
            let path = dir.join(format!("{codec}-{scheme}.mp4"));
            let encrypted = mux(encrypting_mux(source.len(), scheme), &source)
                .await
                .unwrap()
                .concat();
            std::fs::write(&path, encrypted).unwrap();
            assert_eq!(framemd5(&path, Some(KEY)), expected, "{codec} {scheme}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
