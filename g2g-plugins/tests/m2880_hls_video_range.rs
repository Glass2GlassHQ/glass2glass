// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "hls", feature = "dash"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/g2g_launch.rs"]
mod g2g_launch;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use std::path::Path;

use dash_fixture::{aac_caps, audio_access_units, cmaf_mux, mux};
use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};
use g2g_plugins::hls::{parse, MasterPlaylist, Playlist, VideoRange};
use g2g_plugins::hlsmultivariantsink::HlsMultivariantSink;
use hls_mux_fixture::{bytestream, frame, h264_caps, mux_ts, synthetic_aus, NullSink};

const SPS_STREAM: &[u8] = include_bytes!("fixtures/h264_320x192.h264");

fn read_master(path: &Path) -> MasterPlaylist {
    let text = std::fs::read_to_string(path).unwrap();
    let Playlist::Master(master) = parse(&text).unwrap() else {
        panic!("a multivariant playlist: {text}");
    };
    master
}

fn package_fixture(name: &str, elements: &str) -> MasterPlaylist {
    let dir = dash_fixture::work_dir("m2880", &format!("{name}-{}", elements.len()));
    let location = dir.join("multivariant.m3u8");
    let output = g2g_launch::launch(
        &[],
        &format!(
            "filesrc location={}/tests/fixtures/{name} ! {elements} ! hlsmultivariantsink \
             sink0-i-frame-uri=iframes.m3u8 multivariant-playlist-location={}",
            env!("CARGO_MANIFEST_DIR"),
            location.display()
        ),
    );
    assert!(
        output.status.success(),
        "{name} fails: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    read_master(&location)
}

#[test]
fn the_colour_description_names_the_video_range_in_both_containers() {
    // ffprobe's color_transfer of each fixture
    let fixtures = [
        ("h265_640x480_pq.hevc", VideoRange::Pq),
        ("h265_640x480_hlg.hevc", VideoRange::Hlg),
        ("h265_640x480.h265", VideoRange::Sdr),
    ];
    for (name, range) in fixtures {
        for muxer in ["mp4mux cmaf=true", "mpegtsmux"] {
            let master = package_fixture(name, &format!("h265parse ! {muxer}"));
            assert_eq!(
                master.variants[0].video_range,
                Some(range),
                "{name} {muxer}"
            );
            assert_eq!(master.i_frame_variants[0].video_range, Some(range));
        }
    }
}

#[test]
fn dolby_vision_without_a_compatible_base_layer_is_pq() {
    // its SPS has no colour description, only the dvcC record tells
    let master = package_fixture(
        "h265_dolby_vision_5.hevc",
        "h265parse ! mp4mux cmaf=true dolby-vision-profile=5",
    );
    assert_eq!(master.variants[0].video_range, Some(VideoRange::Pq));
}

#[test]
fn reordered_frames_in_mpeg_ts_keep_their_frame_rate() {
    let master = package_fixture(
        "h264_64x48_25fps_gop10_bframes_offset.mp4",
        "qtdemux ! h264parse ! mpegtsmux",
    );
    assert_eq!(master.variants[0].frame_rate_millihertz, Some(25_000));
}

// 24000/1001 fps, whose 3753.75-tick frames last 3753 or 3754 ticks at 90 kHz
fn film_rate_access_units() -> Vec<(Vec<u8>, FrameTiming)> {
    let frame_start_ns = |index: u64| index * 1_001_000_000_000 / 24_000;
    synthetic_aus(4)
        .into_iter()
        .enumerate()
        .map(|(index, (bytes, timing))| {
            let start_ns = frame_start_ns(index as u64);
            let bytes = if timing.keyframe {
                SPS_STREAM.to_vec()
            } else {
                bytes
            };
            let timing = FrameTiming {
                pts_ns: start_ns,
                dts_ns: start_ns,
                duration_ns: frame_start_ns(index as u64 + 1) - start_ns,
                ..timing
            };
            (bytes, timing)
        })
        .collect()
}

async fn package_with_audio(
    name: &str,
    encoding: ByteStreamEncoding,
    video: Vec<(Vec<u8>, FrameTiming)>,
) -> String {
    let dir = dash_fixture::work_dir("m2880", name);
    let location = dir.join("multivariant.m3u8");
    let mut sink = HlsMultivariantSink::new(2);
    let text = |value: &str| PropValue::Str(String::from(value));
    for (name, value) in [
        (
            "multivariant-playlist-location",
            text(location.to_str().unwrap()),
        ),
        ("target-duration", PropValue::Uint(1)),
        ("sink0-audio-group", text("aud")),
        ("sink1-rendition", text("audio")),
        ("sink1-group-id", text("aud")),
        ("sink1-name", text("English")),
    ] {
        sink.set_property(name, value).unwrap();
    }
    let audio = mux(cmaf_mux(), &aac_caps(), &audio_access_units(100)).await;
    let inputs = [(encoding, video), (ByteStreamEncoding::IsoBmff, audio)];
    for (input, (encoding, frames)) in inputs.into_iter().enumerate() {
        sink.configure_pipeline(input, &bytestream(encoding))
            .unwrap();
        for (bytes, timing) in frames {
            sink.process(input, frame(bytes, timing), &mut NullSink)
                .await
                .unwrap();
        }
        sink.process(input, PipelinePacket::Eos, &mut NullSink)
            .await
            .unwrap();
    }
    std::fs::read_to_string(location).unwrap()
}

#[tokio::test]
async fn a_fractional_frame_rate_is_rounded_to_three_decimals() {
    let units = film_rate_access_units();
    let cmaf = mux(cmaf_mux(), &h264_caps(), &units).await;
    let ts = mux_ts(&units).await;
    for (name, encoding, video) in [
        ("cmaf", ByteStreamEncoding::IsoBmff, cmaf),
        ("ts", ByteStreamEncoding::MpegTs, ts),
    ] {
        let text = package_with_audio(name, encoding, video).await;
        assert!(
            text.contains(",FRAME-RATE=23.976,VIDEO-RANGE=SDR,"),
            "{name}: {text}"
        );
    }
}
