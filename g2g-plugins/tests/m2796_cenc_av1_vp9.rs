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
#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/ivf.rs"]
mod ivf;
#[path = "common/parsed_access_units.rs"]
mod parsed_access_units;

use g2g_core::frame::FrameTiming;
use g2g_core::{AudioFormat, Caps, Dim, MultiInputElement, PropValue, Rate, VideoCodec};
use g2g_plugins::cenc::{new_key_handle, CencKeyHandle};
use g2g_plugins::mp4muxn::Mp4MuxN;

use dash_fixture::concat;
use drm_fixture::{demux_first_stream, KEY, KID, KID_BYTES};
use ffmpeg_tool::{framemd5, have_ffmpeg};
use hls_mux_fixture::FRAME_25FPS_NS;
use ivf::ivf_frames;
use parsed_access_units::parsed_access_units;

const SCHEMES: [&str; 2] = ["cenc", "cbcs"];
const AES_BLOCK: u32 = 16;
const CENC_IV_SIZE: usize = 8;
// senc flag 2: each entry carries a subsample map
const SENC_SUBSAMPLES: u32 = 2;
// av1_640x480_tiles2x2.obu codes each frame in a two by two tile grid
const TILES_PER_FRAME: usize = 4;
// the VP9 superframe marker byte: 0b110 in the top bits
const SUPERFRAME_MARKER: u8 = 0b1100_0000;

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn key_bytes() -> [u8; 16] {
    g2g_plugins::textencoding::hex_decode(KEY)
        .unwrap()
        .try_into()
        .unwrap()
}

fn keys(key: [u8; 16]) -> CencKeyHandle {
    let keys = new_key_handle();
    keys.lock().unwrap().insert_kid(KID_BYTES, key);
    keys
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

struct Source {
    name: &'static str,
    caps: Caps,
    access_units: Vec<(Vec<u8>, FrameTiming)>,
}

fn timed(frames: impl IntoIterator<Item = Vec<u8>>) -> Vec<(Vec<u8>, FrameTiming)> {
    frames
        .into_iter()
        .zip(0u64..)
        .map(|(bytes, index)| {
            let pts_ns = index * FRAME_25FPS_NS;
            let timing = FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                duration_ns: FRAME_25FPS_NS,
                ..FrameTiming::default()
            };
            (bytes, timing)
        })
        .collect()
}

async fn av1(name: &'static str, width: u32, height: u32) -> Source {
    let units = parsed_access_units(VideoCodec::Av1, &fixture(name)).await;
    Source {
        name,
        caps: video_caps(VideoCodec::Av1, width, height),
        access_units: timed(
            units
                .iter()
                .map(|frame| frame.domain.as_system_slice().unwrap().to_vec()),
        ),
    }
}

fn vp9(name: &'static str, width: u32, height: u32) -> Source {
    let file = fixture(name);
    Source {
        name,
        caps: video_caps(VideoCodec::Vp9, width, height),
        access_units: timed(ivf_frames(&file).into_iter().map(<[u8]>::to_vec)),
    }
}

async fn sources() -> Vec<Source> {
    vec![
        av1("av1_640x480_tiles2x2.obu", 640, 480).await,
        av1("av1_640x480_showexisting.obu", 640, 480).await,
        vp9("vp9_320x240.ivf", 320, 240),
        vp9("vp90-2-10-show-existing-frame2.ivf", 352, 288),
        vp9("vp90-2-22-svc_1280x720_3_1packet.ivf", 1280, 720),
    ]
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

// one fragment per access unit, so fragment i carries sample i
async fn fragments(mux: Mp4MuxN, source: &Source) -> Vec<Vec<u8>> {
    dash_fixture::mux(mux, &source.caps, &source.access_units)
        .await
        .into_iter()
        .map(|(bytes, _)| bytes)
        .collect()
}

async fn concat_fragments(mux: Mp4MuxN, source: &Source) -> Vec<u8> {
    concat(&dash_fixture::mux(mux, &source.caps, &source.access_units).await)
}

fn child<'a>(container: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    let mut at = 0;
    while at + 8 <= container.len() {
        let size = u32::from_be_bytes(container[at..at + 4].try_into().unwrap()) as usize;
        if &container[at + 4..at + 8] == kind {
            return Some(&container[at + 8..at + size]);
        }
        at += size;
    }
    None
}

// the (clear, protected) pairs of a one-sample fragment's senc
fn subsample_map(fragment: &[u8], iv_size: usize) -> Vec<(u16, u32)> {
    let traf = child(child(fragment, b"moof").unwrap(), b"traf").unwrap();
    let senc = child(traf, b"senc").unwrap();
    let flags = u32::from_be_bytes(senc[..4].try_into().unwrap()) & 0xFF_FFFF;
    assert_eq!(flags & SENC_SUBSAMPLES, SENC_SUBSAMPLES);
    let mut at = 8 + iv_size;
    let count = u16::from_be_bytes(senc[at..at + 2].try_into().unwrap());
    at += 2;
    (0..count)
        .map(|_| {
            let clear = u16::from_be_bytes(senc[at..at + 2].try_into().unwrap());
            let protected = u32::from_be_bytes(senc[at + 2..at + 6].try_into().unwrap());
            at += 6;
            (clear, protected)
        })
        .collect()
}

fn iv_size(scheme: &str) -> usize {
    if scheme == "cenc" {
        CENC_IV_SIZE
    } else {
        0
    }
}

#[tokio::test]
async fn av1_and_vp9_decrypt_back_to_the_clear_frames() {
    for source in sources().await {
        let clear =
            demux_first_stream(&concat_fragments(Mp4MuxN::new(1), &source).await, None).await;
        assert_eq!(clear.len(), source.access_units.len(), "{}", source.name);
        for scheme in SCHEMES {
            let file = concat_fragments(encrypting_mux(scheme), &source).await;
            let decrypted = demux_first_stream(&file, Some(keys(key_bytes()))).await;
            assert_eq!(decrypted, clear, "{} {scheme}", source.name);
            let garbled = demux_first_stream(&file, Some(keys([0; 16]))).await;
            assert_ne!(garbled, clear, "{} {scheme}", source.name);
        }
    }
}

#[tokio::test]
async fn subsamples_follow_each_codec_binding() {
    for source in sources().await {
        let is_vp9 = matches!(
            source.caps,
            Caps::CompressedVideo {
                codec: VideoCodec::Vp9,
                ..
            }
        );
        let clear = fragments(Mp4MuxN::new(1), &source).await;
        for scheme in SCHEMES {
            let encrypted = fragments(encrypting_mux(scheme), &source).await;
            let mut most_protected_ranges = 0;
            for (fragment, clear_fragment) in encrypted.iter().zip(&clear) {
                let map = subsample_map(fragment, iv_size(scheme));
                let sample = child(fragment, b"mdat").unwrap();
                let clear_sample = child(clear_fragment, b"mdat").unwrap();
                let mapped: usize = map
                    .iter()
                    .map(|&(clear, protected)| usize::from(clear) + protected as usize)
                    .sum();
                assert_eq!(mapped, sample.len(), "{} {scheme}", source.name);
                // every OBU header and VP9 frame marker leads a sample, and stays clear
                assert!(map[0].0 > 0, "{} {scheme}", source.name);
                assert_eq!(sample[0], clear_sample[0], "{} {scheme}", source.name);
                if scheme == "cenc" || is_vp9 {
                    assert!(
                        map.iter().all(|&(_, protected)| protected % AES_BLOCK == 0),
                        "{} {scheme}: {map:?}",
                        source.name
                    );
                }
                let last = *clear_sample.last().unwrap();
                if is_vp9 && last & 0b1110_0000 == SUPERFRAME_MARKER {
                    let frames = usize::from(last & 0b111) + 1;
                    let index_len = 2 + frames * (usize::from((last >> 3) & 0b11) + 1);
                    let tail = sample.len() - index_len;
                    assert_eq!(sample[tail..], clear_sample[tail..], "{}", source.name);
                    assert_eq!(map.last().unwrap().1, 0, "{} {scheme}", source.name);
                }
                most_protected_ranges = most_protected_ranges
                    .max(map.iter().filter(|&&(_, protected)| protected > 0).count());
            }
            if source.name == "av1_640x480_tiles2x2.obu" && scheme == "cbcs" {
                // cbcs gives every tile its own subsample
                assert!(most_protected_ranges >= TILES_PER_FRAME, "{scheme}");
            }
            assert!(most_protected_ranges > 0, "{} {scheme}", source.name);
        }
    }
}

#[tokio::test]
async fn codecs_without_a_subsample_rule_fail_configure() {
    let audio = |format| Caps::Audio {
        format,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    };
    for caps in [
        video_caps(VideoCodec::Vp8, 64, 48),
        video_caps(VideoCodec::Av2, 64, 48),
        video_caps(VideoCodec::Mpeg4Part2, 64, 48),
        audio(AudioFormat::Mp3),
        audio(AudioFormat::Alac),
    ] {
        assert!(
            encrypting_mux("cenc").configure_pipeline(0, &caps).is_err(),
            "{caps:?}"
        );
    }
}

// CI runners have no ffmpeg
#[tokio::test]
async fn ffmpeg_decrypts_av1_and_vp9_to_the_clear_packets() {
    if !have_ffmpeg() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("g2g-m2796-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for source in sources().await {
        let clear_path = dir.join(format!("{}-clear.mp4", source.name));
        std::fs::write(
            &clear_path,
            concat_fragments(Mp4MuxN::new(1), &source).await,
        )
        .unwrap();
        let expected = framemd5(&clear_path, None);
        for scheme in SCHEMES {
            let path = dir.join(format!("{}-{scheme}.mp4", source.name));
            std::fs::write(
                &path,
                concat_fragments(encrypting_mux(scheme), &source).await,
            )
            .unwrap();
            assert_eq!(
                framemd5(&path, Some(KEY)),
                expected,
                "{} {scheme}",
                source.name
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
