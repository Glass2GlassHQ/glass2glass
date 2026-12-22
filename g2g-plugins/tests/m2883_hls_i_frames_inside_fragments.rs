// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "hls", feature = "dash"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use dash_fixture::{cmaf_mux, mux, work_dir};
use g2g_core::frame::PipelinePacket;
use g2g_core::{AsyncElement, ByteStreamEncoding, PropValue};
use g2g_plugins::hls::{parse, Playlist};
use g2g_plugins::hlssink::HlsSink;
use hls_mux_fixture::{annexb, bytestream, frame, h264_caps, synthetic_aus, NullSink, GOP};

const GOPS: usize = 6;
const GOPS_PER_FRAGMENT: usize = 3;
const GOP_MS: u32 = 1000;

fn idr_nal(gop: usize) -> [u8; 4] {
    [0x65, 0x88, 0x84, gop as u8 + 1]
}

#[tokio::test]
async fn every_keyframe_of_a_fragment_has_an_entry_that_ends_on_it() {
    let dir = work_dir("m2883", "fragments");
    let mut units = synthetic_aus(GOPS);
    for (gop, (bytes, _)) in units.iter_mut().step_by(GOP).enumerate() {
        *bytes = annexb(&[
            &[0x67, 0x42, 0x00, 0x1e, 0x88],
            &[0x68, 0xce, 0x3c, 0x80],
            &idr_nal(gop),
        ]);
    }
    let muxer = cmaf_mux().with_fragment_duration_ms(GOPS_PER_FRAGMENT as u64 * u64::from(GOP_MS));
    let video = mux(muxer, &h264_caps(), &units).await;

    let at = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let mut sink = HlsSink::new(at("seg%05d.m4s"))
        .with_playlist_location(at("media.m3u8"))
        .with_init_location(at("init.mp4"))
        .with_target_duration(GOPS_PER_FRAGMENT as u64)
        .with_playlist_length(0);
    sink.set_property(
        "i-frame-playlist-location",
        PropValue::Str(at("iframes.m3u8")),
    )
    .unwrap();
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    for (bytes, timing) in video {
        sink.process(frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    sink.process(PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();

    let text = std::fs::read_to_string(dir.join("iframes.m3u8")).unwrap();
    let Playlist::Media(playlist) = parse(&text).unwrap() else {
        panic!("a media playlist: {text}");
    };
    assert_eq!(playlist.segments.len(), GOPS, "{text}");
    for (gop, entry) in playlist.segments.iter().enumerate() {
        assert_eq!(entry.duration_ms, GOP_MS);
        assert_eq!(entry.uri, format!("seg{:05}.m4s", gop / GOPS_PER_FRAGMENT));
        let range = entry.byte_range.unwrap();
        let segment = std::fs::read(dir.join(&entry.uri)).unwrap();
        let start = range.offset as usize;
        let cut = &segment[start..start + range.length as usize];
        assert_eq!(&cut[4..8], b"moof");
        assert!(
            cut.ends_with(&idr_nal(gop)),
            "entry {gop} ends on its keyframe"
        );
    }
}
