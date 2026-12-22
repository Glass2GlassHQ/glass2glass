// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "hls", feature = "dash"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, mux_ts, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{cmaf_mux, mux};

use std::path::{Path, PathBuf};

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, ByteStreamEncoding, MultiInputElement, PropValue};
use g2g_plugins::hls::{parse, MediaPlaylist, Playlist};
use g2g_plugins::hlsmultivariantsink::HlsMultivariantSink;
use g2g_plugins::hlssink::HlsSink;
use g2g_plugins::mpegts::{TsDemuxer, TsPacketSplitter};

const GOPS: usize = 6;
const GOP_MS: u32 = 1000;
const IDR_NAL: [u8; 4] = [0x65, 0x88, 0x84, 0x00];

fn work_dir(name: &str) -> PathBuf {
    dash_fixture::work_dir("m2828", name)
}

fn text(value: &str) -> PropValue {
    PropValue::Str(String::from(value))
}

// two-second segments over one-second GOPs, so every segment holds two keyframes
async fn segment(
    dir: &Path,
    encoding: ByteStreamEncoding,
    frames: &[(Vec<u8>, FrameTiming)],
    single_file: bool,
) {
    let extension = match encoding {
        ByteStreamEncoding::MpegTs => "ts",
        _ => "m4s",
    };
    let mut sink = HlsSink::new(dir.join(format!("seg%05d.{extension}")).to_str().unwrap())
        .with_playlist_location(dir.join("media.m3u8").to_str().unwrap())
        .with_init_location(dir.join("init.mp4").to_str().unwrap())
        .with_target_duration(2)
        .with_playlist_length(0)
        .with_max_files(0);
    if single_file {
        sink = sink.with_single_media_file(dir.join(format!("all.{extension}")).to_str().unwrap());
    }
    let i_frames = dir.join("iframes.m3u8");
    sink.set_property(
        "i-frame-playlist-location",
        text(i_frames.to_str().unwrap()),
    )
    .unwrap();
    sink.configure_pipeline(&bytestream(encoding)).unwrap();
    for (bytes, timing) in frames {
        sink.process(frame(bytes.clone(), *timing), &mut NullSink)
            .await
            .unwrap();
    }
    sink.process(PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();
}

fn read_media(path: &Path) -> MediaPlaylist {
    let text = std::fs::read_to_string(path).unwrap();
    let Playlist::Media(playlist) = parse(&text).unwrap() else {
        panic!("a media playlist: {text}");
    };
    playlist
}

// each listed keyframe as the bytes its byte range cuts out of its segment
fn i_frame_cuts(dir: &Path) -> Vec<Vec<u8>> {
    let playlist = read_media(&dir.join("iframes.m3u8"));
    assert!(playlist.i_frames_only && playlist.end_list);
    assert_eq!(playlist.segments.len(), GOPS);
    playlist
        .segments
        .iter()
        .map(|entry| {
            assert_eq!(entry.duration_ms, GOP_MS);
            let range = entry.byte_range.expect("every I-frame is a byte range");
            let resource = std::fs::read(dir.join(&entry.uri)).unwrap();
            let start = range.offset as usize;
            resource[start..start + range.length as usize].to_vec()
        })
        .collect()
}

fn demuxed_units(ts: &[u8]) -> Vec<Vec<u8>> {
    let mut demuxer = TsDemuxer::new();
    let mut splitter = TsPacketSplitter::new();
    splitter.push(ts, &mut demuxer);
    splitter.finish(&mut demuxer);
    demuxer.flush();
    demuxer
        .take_units()
        .into_iter()
        .map(|unit| unit.data)
        .collect()
}

async fn assert_ts_cuts_demux_to_the_keyframes(single_file: bool) {
    let dir = work_dir(if single_file { "ts-single" } else { "ts" });
    let units = synthetic_aus(GOPS);
    segment(
        &dir,
        ByteStreamEncoding::MpegTs,
        &mux_ts(&units).await,
        single_file,
    )
    .await;
    let keyframes: Vec<&Vec<u8>> = units.iter().step_by(GOP).map(|(bytes, _)| bytes).collect();
    for (cut, keyframe) in i_frame_cuts(&dir).iter().zip(keyframes) {
        // the cut opens on the PAT, so a player can decode it on its own
        let pid = u16::from_be_bytes([cut[1], cut[2]]) & 0x1FFF;
        assert_eq!((cut[0], pid), (0x47, 0));
        assert_eq!(demuxed_units(cut), std::slice::from_ref(keyframe));
    }
}

#[tokio::test]
async fn ts_i_frame_ranges_hold_exactly_one_keyframe_behind_the_pat() {
    assert_ts_cuts_demux_to_the_keyframes(false).await;
}

#[tokio::test]
async fn ts_i_frame_ranges_count_from_the_start_of_a_single_media_file() {
    assert_ts_cuts_demux_to_the_keyframes(true).await;
}

#[tokio::test]
async fn fmp4_i_frame_ranges_run_from_the_moof_to_the_end_of_the_keyframe() {
    let dir = work_dir("fmp4");
    let video = mux(
        cmaf_mux(),
        &hls_mux_fixture::h264_caps(),
        &synthetic_aus(GOPS),
    )
    .await;
    segment(&dir, ByteStreamEncoding::IsoBmff, &video, false).await;
    let playlist = read_media(&dir.join("iframes.m3u8"));
    assert!(playlist.segments.iter().all(|entry| entry.map.is_some()));
    for cut in i_frame_cuts(&dir) {
        assert_eq!(&cut[4..8], b"moof");
        assert!(cut.ends_with(&IDR_NAL), "the range ends on the keyframe");
    }
}

#[tokio::test]
async fn a_variant_with_an_i_frame_playlist_gets_an_i_frame_stream_inf() {
    let dir = work_dir("multivariant");
    let mut sink = HlsMultivariantSink::new(1);
    let location = dir.join("multivariant.m3u8");
    let settings = [
        (
            "multivariant-playlist-location",
            text(location.to_str().unwrap()),
        ),
        ("target-duration", PropValue::Uint(2)),
        ("playlist-length", PropValue::Uint(0)),
        ("sink0-uri", text("video.m3u8")),
        ("sink0-i-frame-uri", text("video_iframes.m3u8")),
    ];
    for (name, value) in settings {
        sink.set_property(name, value).unwrap();
    }
    let video = mux(
        cmaf_mux(),
        &hls_mux_fixture::h264_caps(),
        &synthetic_aus(GOPS),
    )
    .await;
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    for (bytes, timing) in video {
        sink.process(0, frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    sink.process(0, PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();

    let text = std::fs::read_to_string(&location).unwrap();
    let Playlist::Master(master) = parse(&text).unwrap() else {
        panic!("a multivariant playlist: {text}");
    };
    let [i_frame_variant] = master.i_frame_variants.as_slice() else {
        panic!("one I-frame variant: {text}");
    };
    assert_eq!(i_frame_variant.uri, "video_iframes.m3u8");
    assert_eq!(i_frame_variant.codecs, master.variants[0].codecs);
    assert!(i_frame_variant.bandwidth > 0);
    assert!(read_media(&dir.join("video_iframes.m3u8")).i_frames_only);
}

#[test]
fn an_i_frame_playlist_on_a_rendition_fails_configure() {
    let dir = work_dir("rendition");
    let mut sink = HlsMultivariantSink::new(2);
    let location = dir.join("multivariant.m3u8");
    sink.set_property(
        "multivariant-playlist-location",
        text(location.to_str().unwrap()),
    )
    .unwrap();
    for (name, value) in [
        ("sink0-audio-group", "aud"),
        ("sink1-rendition", "audio"),
        ("sink1-group-id", "aud"),
        ("sink1-name", "English"),
        ("sink1-i-frame-uri", "audio_iframes.m3u8"),
    ] {
        sink.set_property(name, text(value)).unwrap();
    }
    assert!(sink
        .configure_pipeline(1, &bytestream(ByteStreamEncoding::IsoBmff))
        .is_err());
}
