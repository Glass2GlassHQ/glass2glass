// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "speke")]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/speke_server.rs"]
mod speke_server;

use g2g_core::frame::FrameTiming;
use g2g_core::{
    BitstreamAlignment, Caps, Colorimetry, Dim, G2gError, MultiInputElement, PropValue, Rate,
    TransferCharacteristics, VideoCodec,
};
use g2g_plugins::mp4muxn::Mp4MuxN;

use cenc_fixture::{av_source, fixture, mux, Track};
use speke_server::{serve, Answer, CpixRequest, CONTENT_ID, WIDEVINE_SYSTEM_UUID};

// SPEKE v2 encryption contract, example 8
const BY_RESOLUTION_RATE_AND_RANGE: &str = "SD+HD:video:maxPixels=442368:maxFps=30:hdr=false+video:minPixels=442369:maxPixels=2073600:maxFps=30:hdr=false,HDR+HFR+UHD:video:hdr=true+video:minFps=30+video:minPixels=2073601,AUDIO:audio";
const STANDARD_KEY: usize = 0;
const PREMIUM_KEY: usize = 1;
const FPS_25: Rate = Rate::Fixed(25 << 16);
const WIDEVINE_PSSH: [u8; 32] = [
    0, 0, 0, 32, b'p', b's', b's', b'h', 0, 0, 0, 0, 0xed, 0xef, 0x8b, 0xa9, 0x79, 0xd6, 0x4a,
    0xce, 0xa3, 0xc8, 0x27, 0xdc, 0xd5, 0x1d, 0x21, 0xed, 0, 0, 0, 0,
];

fn rule_mux(inputs: usize, url: &str, rules: &str) -> Mp4MuxN {
    let mut mux = Mp4MuxN::new(inputs);
    for (name, value) in [
        ("encryption-scheme", "cenc"),
        ("key-server-url", url),
        ("content-id", CONTENT_ID),
        ("drm-system-ids", WIDEVINE_SYSTEM_UUID),
        ("key-usage-rules", rules),
    ] {
        mux.set_property(name, PropValue::Str(value.into()))
            .unwrap();
    }
    mux
}

async fn encrypt(tracks: &[Track], rules: &str) -> Result<(Vec<u8>, CpixRequest), G2gError> {
    let (url, requests) = serve(WIDEVINE_PSSH.to_vec(), |_| Answer::Key);
    let file = mux(rule_mux(tracks.len(), &url, rules), tracks)
        .await?
        .concat();
    let request = requests.lock().unwrap()[0].clone();
    Ok((file, request))
}

fn names_key(file: &[u8], request: &CpixRequest, key: usize) -> bool {
    let kid = request.keys[key].kid;
    file.windows(kid.len()).any(|window| window == kid)
}

async fn video_with(rate: Rate, size: (u32, u32), transfer: TransferCharacteristics) -> Vec<Track> {
    let mut video = av_source().await.remove(0);
    let Caps::CompressedVideo {
        width,
        height,
        framerate,
        colorimetry,
        ..
    } = &mut video.caps
    else {
        panic!("the fixture's first track is video");
    };
    (*width, *height) = (Dim::Fixed(size.0), Dim::Fixed(size.1));
    *framerate = rate;
    colorimetry.transfer = transfer;
    vec![video]
}

#[tokio::test]
async fn frame_rate_range_and_size_pick_the_key() {
    const SD: (u32, u32) = (640, 480);
    const HD: (u32, u32) = (1920, 1080);
    const UHD: (u32, u32) = (3840, 2160);
    let unknown = TransferCharacteristics::Unknown;
    let cases = [
        (FPS_25, SD, unknown, STANDARD_KEY),
        (FPS_25, HD, TransferCharacteristics::Bt709, STANDARD_KEY),
        // maxFps includes its value and minFps does not
        (Rate::Fixed(30 << 16), HD, unknown, STANDARD_KEY),
        (Rate::Fixed(50 << 16), HD, unknown, PREMIUM_KEY),
        (FPS_25, UHD, unknown, PREMIUM_KEY),
        (FPS_25, SD, TransferCharacteristics::Pq, PREMIUM_KEY),
        (FPS_25, SD, TransferCharacteristics::Hlg, PREMIUM_KEY),
    ];
    for (rate, size, transfer, expected) in cases {
        let context = format!("{rate:?} {size:?} {transfer:?}");
        let video = video_with(rate, size, transfer).await;
        let (file, request) = encrypt(&video, BY_RESOLUTION_RATE_AND_RANGE).await.unwrap();
        for key in [STANDARD_KEY, PREMIUM_KEY] {
            assert_eq!(
                names_key(&file, &request, key),
                key == expected,
                "{context}"
            );
        }
    }
}

#[tokio::test]
async fn the_request_has_a_filter_per_track_type() {
    let video = video_with(FPS_25, (640, 480), TransferCharacteristics::Unknown).await;
    let (_, request) = encrypt(&video, BY_RESOLUTION_RATE_AND_RANGE).await.unwrap();
    let rules: Vec<_> = request
        .keys
        .iter()
        .map(|key| (&key.track_type[..], &key.filters[..]))
        .collect();
    assert_eq!(
        rules,
        [
            (
                "SD+HD",
                r#"<cpix:VideoFilter hdr="false" maxFps="30" maxPixels="442368"/><cpix:VideoFilter hdr="false" maxFps="30" maxPixels="2073600" minPixels="442369"/>"#
            ),
            (
                "HDR+HFR+UHD",
                r#"<cpix:VideoFilter hdr="true"/><cpix:VideoFilter minFps="30"/><cpix:VideoFilter minPixels="2073601"/>"#
            ),
            ("AUDIO", "<cpix:AudioFilter/>"),
        ]
    );
}

#[tokio::test]
async fn a_transfer_only_the_parameter_sets_name_is_read() {
    for name in ["h265_640x480_pq.hevc", "h265_640x480_hlg.hevc"] {
        let track = Track {
            caps: Caps::CompressedVideo {
                codec: VideoCodec::H265,
                width: Dim::Fixed(640),
                height: Dim::Fixed(480),
                framerate: FPS_25,
                colorimetry: Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::SQUARE,
                alignment: BitstreamAlignment::AccessUnit,
            },
            frames: vec![(
                fixture(name),
                FrameTiming {
                    keyframe: true,
                    ..FrameTiming::default()
                },
            )],
        };
        let (file, request) = encrypt(&[track], BY_RESOLUTION_RATE_AND_RANGE)
            .await
            .unwrap();
        assert!(names_key(&file, &request, PREMIUM_KEY), "{name}");
        assert!(!names_key(&file, &request, STANDARD_KEY), "{name}");
    }
}

#[tokio::test]
async fn a_frame_rate_limit_needs_a_frame_rate_unless_another_limit_decides() {
    let video = video_with(Rate::Any, (640, 480), TransferCharacteristics::Unknown).await;
    for rules in ["HFR:video:minFps=30", "ANY:video,HFR:video:minFps=30"] {
        assert!(encrypt(&video, rules).await.is_err(), "{rules}");
    }
    let hd_only = "SD:video,HFR_HD:video:minPixels=442369:minFps=30";
    let (file, request) = encrypt(&video, hd_only).await.unwrap();
    assert!(names_key(&file, &request, 0));
}

#[test]
fn filters_and_track_types_have_to_pair_up() {
    let mut mux = rule_mux(1, "http://127.0.0.1:9/", BY_RESOLUTION_RATE_AND_RANGE);
    assert_eq!(
        mux.get_property("key-usage-rules"),
        Some(PropValue::Str(BY_RESOLUTION_RATE_AND_RANGE.into()))
    );
    for rules in [
        "SD+HD:video",
        "SD:video+video:minPixels=5",
        "SD+:video+video",
        "SD+ALL:video+audio",
        "HDR:video:hdr=yes",
        "HFR:video:minFps=29.97",
        "HDR:audio:hdr=true",
        "HDR:video:hdr=true:hdr=false",
    ] {
        let refused = mux.set_property("key-usage-rules", PropValue::Str(rules.into()));
        assert!(refused.is_err(), "{rules}");
    }
}
