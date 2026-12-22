// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/ivf.rs"]
mod ivf;
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;

use g2g_core::frame::FrameTiming;
use g2g_core::{Caps, Dim, MultiInputElement, PropValue, Rate, VideoCodec};
use g2g_plugins::cenc::{new_key_handle, CencKeyHandle};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::textencoding::hex_decode;

use drm_fixture::{demux_first_stream, KEY, KID, KID_BYTES};
use hls_mux_fixture::FRAME_25FPS_NS;
use ivf::ivf_frames;
use parsed_access_units::parsed_access_units;

const SCHEMES: [&str; 2] = ["cenc", "cbcs"];
const AES_BLOCK: usize = 16;
// RFC 6386 9.1
const VP8_KEY_FRAME_HEADER_LEN: usize = 10;
const VP8_INTER_FRAME_HEADER_LEN: usize = 3;

// tools/cenc-codec-fixtures.sh writes these
const VP8: &str = "vp8_160x120.ivf";
const VP9: &str = "vp9_320x240.ivf";
const AV1_DECODER_MODEL: &str = "av1_320x180_decoder_model.obu";
const AV1_FRAME_IDS: &str = "av1_320x180_decoder_model_frame_ids.obu";

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn keys(key: [u8; 16]) -> CencKeyHandle {
    let keys = new_key_handle();
    keys.lock().unwrap().insert_kid(KID_BYTES, key);
    keys
}

fn key_bytes() -> [u8; 16] {
    hex_decode(KEY).unwrap().try_into().unwrap()
}

fn video_caps(codec: VideoCodec, width: u32, height: u32) -> Caps {
    Caps::CompressedVideo {
        codec,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Fixed(25 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

fn timed(frames: Vec<Vec<u8>>) -> Vec<(Vec<u8>, FrameTiming)> {
    frames
        .into_iter()
        .zip(0u64..)
        .map(|(bytes, index)| {
            let timing = FrameTiming {
                pts_ns: index * FRAME_25FPS_NS,
                dts_ns: index * FRAME_25FPS_NS,
                duration_ns: FRAME_25FPS_NS,
                ..FrameTiming::default()
            };
            (bytes, timing)
        })
        .collect()
}

fn ivf_units(name: &str) -> Vec<Vec<u8>> {
    let file = fixture(name);
    ivf_frames(&file).into_iter().map(<[u8]>::to_vec).collect()
}

async fn av1_units(name: &str) -> Vec<Vec<u8>> {
    parsed_access_units(VideoCodec::Av1, &fixture(name))
        .await
        .iter()
        .map(|frame| frame.domain.as_system_slice().unwrap().to_vec())
        .collect()
}

fn encrypting_mux(scheme: &str) -> Mp4MuxN {
    let mut mux = Mp4MuxN::new(1);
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

// one fragment per access unit
async fn mux(mux: Mp4MuxN, caps: &Caps, units: &[Vec<u8>]) -> Vec<(Vec<u8>, FrameTiming)> {
    dash_fixture::mux(mux, caps, &timed(units.to_vec())).await
}

async fn assert_round_trip(name: &str, caps: Caps, units: &[Vec<u8>]) {
    let clear_file = dash_fixture::concat(&mux(Mp4MuxN::new(1), &caps, units).await);
    let clear = demux_first_stream(&clear_file, None).await;
    assert_eq!(clear.len(), units.len(), "{name}");
    for scheme in SCHEMES {
        let file = dash_fixture::concat(&mux(encrypting_mux(scheme), &caps, units).await);
        let decrypted = demux_first_stream(&file, Some(keys(key_bytes()))).await;
        assert_eq!(decrypted, clear, "{name} {scheme}");
        let garbled = demux_first_stream(&file, Some(keys([0; 16]))).await;
        assert_ne!(garbled, clear, "{name} {scheme}");
    }
}

fn mdat(fragment: &[u8]) -> &[u8] {
    let at = fragment
        .windows(4)
        .position(|window| window == b"mdat")
        .expect("a fragment has an mdat");
    &fragment[at + 4..]
}

#[tokio::test]
async fn vp8_and_av1_with_timed_headers_decrypt_back_to_the_clear_frames() {
    assert_round_trip(VP8, video_caps(VideoCodec::Vp8, 160, 120), &ivf_units(VP8)).await;
    for name in [AV1_DECODER_MODEL, AV1_FRAME_IDS] {
        let caps = video_caps(VideoCodec::Av1, 320, 180);
        assert_round_trip(name, caps, &av1_units(name).await).await;
    }
}

#[tokio::test]
async fn vp8_keeps_the_uncompressed_header_clear_and_aligns_the_rest() {
    let units = ivf_units(VP8);
    let caps = video_caps(VideoCodec::Vp8, 160, 120);
    let fragments = mux(encrypting_mux("cenc"), &caps, &units).await;
    assert_eq!(fragments.len(), units.len());
    let mut key_frames = 0;
    for ((fragment, _), unit) in fragments.iter().zip(&units) {
        let is_key_frame = unit[0] & 1 == 0;
        key_frames += usize::from(is_key_frame);
        let header_len = if is_key_frame {
            VP8_KEY_FRAME_HEADER_LEN
        } else {
            VP8_INTER_FRAME_HEADER_LEN
        };
        let clear_len = header_len + (unit.len() - header_len) % AES_BLOCK;
        let sample = mdat(fragment);
        assert_eq!(sample.len(), unit.len());
        assert_eq!(sample[..clear_len], unit[..clear_len]);
        assert_ne!(
            sample[clear_len..clear_len + AES_BLOCK],
            unit[clear_len..clear_len + AES_BLOCK]
        );
    }
    assert_eq!(key_frames, 2);
}

// a demuxer that has not read its file yet configures the mux for its first codec
#[tokio::test]
async fn the_subsample_rule_follows_a_codec_change_before_the_first_frame() {
    let units = ivf_units(VP9);
    let caps = video_caps(VideoCodec::Vp9, 320, 240);
    let direct = dash_fixture::concat(&mux(fixed_iv_mux(), &caps, &units).await);
    let mut placeholder = fixed_iv_mux();
    placeholder
        .configure_pipeline(0, &video_caps(VideoCodec::Vp8, 16, 16))
        .unwrap();
    let corrected = dash_fixture::concat(&mux(placeholder, &caps, &units).await);
    assert_eq!(corrected, direct);
}

fn fixed_iv_mux() -> Mp4MuxN {
    let mut mux = encrypting_mux("cenc");
    mux.set_property("encryption-iv", PropValue::Str("0a610676cb88f302".into()))
        .unwrap();
    mux
}
