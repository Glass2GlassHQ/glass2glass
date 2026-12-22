// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls"))]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
mod ffprobe;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/hls_ts_fixture.rs"]
mod hls_ts_fixture;
#[path = "common/http_routes.rs"]
mod http_routes;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/sample_aes_fixture.rs"]
mod sample_aes_fixture;

use cenc_fixture::PortCapture;
use ffprobe::fixture_path;
use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::runtime::{DynMultiOutputElement, PadKind, PadRequest};
use g2g_core::{ByteStreamEncoding, Caps};
use g2g_plugins::registry::default_registry;
use hls_mux_fixture::{bytestream, frame};
use hls_ts_fixture::{clear_segments, clear_units, serve_playlist, TsSegment};
use launch::try_launch_sinks;
use sample_aes_fixture::unit_bytes;

async fn played(
    mut demux: Box<dyn DynMultiOutputElement>,
    encoding: ByteStreamEncoding,
    file: &str,
    ports: usize,
) -> Vec<(Option<Caps>, Vec<Vec<u8>>)> {
    demux.configure_pipeline(&bytestream(encoding)).unwrap();
    let mut out = PortCapture::with_ports(ports);
    let bytes = std::fs::read(file).unwrap();
    for packet in [frame(bytes, FrameTiming::default()), PipelinePacket::Eos] {
        demux.process(packet, &mut out).await.unwrap();
    }
    let frames = out.frames.into_iter();
    out.caps
        .into_iter()
        .zip(frames)
        .enumerate()
        .map(|(port, (announced, frames))| {
            let payloads = frames.into_iter().map(|(bytes, _)| bytes).collect();
            (announced.or(demux.port_output_caps(port)), payloads)
        })
        .collect()
}

// a file's streams are probed before the run, a network stream's are known only during it
#[tokio::test]
async fn an_unprobed_demuxer_carries_the_streams_a_probed_one_does() {
    use ByteStreamEncoding::{Flv, Mp4, MpegTs};
    use PadKind::{Audio, Video};
    let registry = default_registry();
    for (demuxer, encoding, name, pads) in [
        ("tsdemux", MpegTs, "h265_3840x2160.ts", vec![(Video, 0)]),
        (
            "tsdemux",
            MpegTs,
            "h264_mp2_audio_first.ts",
            vec![(Video, 0), (Audio, 0)],
        ),
        (
            "tsdemux",
            MpegTs,
            "multitrack_h264_aac.ts",
            vec![(Audio, 1), (Video, 1), (Audio, 0)],
        ),
        (
            "qtdemux",
            Mp4,
            "multitrack_h264_aac.mp4",
            vec![(Audio, 1), (Video, 1), (Audio, 0)],
        ),
        ("qtdemux", Mp4, "av1_321x181_24fps.mp4", vec![(Video, 0)]),
        ("flvdemux", Flv, "flv_hvc1_128x96.flv", vec![(Video, 0)]),
        (
            "flvdemux",
            Flv,
            "flv_two_video_tracks_gst.flv",
            vec![(Video, 1), (Video, 0)],
        ),
        ("flvdemux", Flv, "flv_ac3_48k.flv", vec![(Audio, 0)]),
    ] {
        let file = fixture_path(name).display().to_string();
        let ports = pads.len();
        let pads: Vec<PadRequest> = pads
            .into_iter()
            .map(|(kind, index)| PadRequest { kind, index })
            .collect();
        let probed = registry
            .demux_select_hooks()
            .iter()
            .find_map(|hook| hook(demuxer, &file, &pads))
            .unwrap();
        let unprobed = registry
            .demux_caps_select_hooks()
            .iter()
            .find_map(|hook| hook(demuxer, &vec![None; ports], &pads))
            .unwrap();
        let expected = played(probed, encoding, &file, ports).await;
        assert!(
            expected.iter().all(|(_, frames)| !frames.is_empty()),
            "{name}"
        );
        assert!(
            played(unprobed, encoding, &file, ports).await == expected,
            "{name}"
        );
    }
}

#[tokio::test]
async fn an_h265_playlist_reaches_a_sink_that_takes_any_caps() {
    let bytes = std::fs::read(fixture_path("h265_3840x2160.ts")).unwrap();
    let expected = try_launch_sinks(&format!(
        "filesrc location={} ! tsdemux name=d d.video_0 ! {{sink}}",
        fixture_path("h265_3840x2160.ts").display()
    ))
    .await
    .unwrap();
    assert!(!expected[0].is_empty());
    let origin = serve_playlist(vec![TsSegment {
        tags: String::new(),
        bytes,
    }]);
    let line = format!("hlssrc location={origin}/index.m3u8 ! tsdemux name=d d.video_0 ! {{sink}}");
    assert!(try_launch_sinks(&line).await.unwrap() == expected);
}

#[tokio::test]
async fn named_pads_behind_a_network_source_carry_their_kind_into_an_any_caps_sink() {
    let origin = serve_playlist(clear_segments(1).await);
    let source = format!("hlssrc location={origin}/index.m3u8 ! tsdemux name=d");
    let clear = clear_units();
    let [video, audio] = [&clear.video, &clear.audio].map(|units| unit_bytes(units).concat());

    for (line, expected) in [
        ("d.video_0 ! {sink} d.audio_0 ! {sink}", [&video, &audio]),
        ("d.audio_0 ! {sink} d.video_0 ! {sink}", [&audio, &video]),
        (
            "d.video_0 ! h264parse ! {sink} d.audio_0 ! {sink}",
            [&video, &audio],
        ),
    ] {
        let received = try_launch_sinks(&format!("{source} {line}")).await.unwrap();
        let received: Vec<Vec<u8>> = received.iter().map(|units| units.concat()).collect();
        assert!(
            received.iter().eq(expected),
            "{line}: {:?} bytes",
            received.iter().map(Vec::len).collect::<Vec<_>>()
        );
    }
}
