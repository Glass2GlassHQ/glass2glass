// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "hls", feature = "dash"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{
    bytestream, frame, h264_caps, mux_ts, synthetic_aus, CaptureSink, NullSink, GOP,
};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{aac_caps, audio_access_units, cmaf_mux, mux, ADTS_FRAME};

use std::path::Path;

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{ByteStreamEncoding, Caps, MultiInputElement, PropValue};
use g2g_plugins::hls::{parse, MasterPlaylist, MediaType, Playlist};
use g2g_plugins::hlsmultivariantsink::HlsMultivariantSink;
use g2g_plugins::tsmuxn::TsMux;

const GOPS: usize = 4;
const FIXTURE: &[u8] = include_bytes!("fixtures/h264_320x192.h264");
// the SPS of the fixture: High profile, level 1.3, 320x192
const FIXTURE_CODECS: &str = "avc1.64000D";
const TS_PACKET_LEN: usize = 188;

type Frames = Vec<(Vec<u8>, FrameTiming)>;

// every keyframe carries the fixture's SPS, so the codec probe has one to read
fn video_access_units() -> Frames {
    synthetic_aus(GOPS)
        .into_iter()
        .map(|(bytes, timing)| match timing.keyframe {
            true => (FIXTURE.to_vec(), timing),
            false => (bytes, timing),
        })
        .collect()
}

// AAC frames of 1024 samples at 48 kHz, which interleave with the 25 fps video at uneven offsets
fn aac_frames(seconds: usize) -> Frames {
    const AAC_FRAME_NS: u64 = 1024 * 1_000_000_000 / 48_000;
    let count = seconds as u64 * 1_000_000_000 / AAC_FRAME_NS;
    (0..count)
        .map(|index| {
            let timing = FrameTiming {
                pts_ns: index * AAC_FRAME_NS,
                duration_ns: AAC_FRAME_NS,
                keyframe: true,
                ..FrameTiming::default()
            };
            (ADTS_FRAME.to_vec(), timing)
        })
        .collect()
}

async fn mux_av_ts(video: &[(Vec<u8>, FrameTiming)], audio: &[(Vec<u8>, FrameTiming)]) -> Frames {
    let mut mux = TsMux::new(2);
    mux.configure_pipeline(0, &h264_caps()).unwrap();
    mux.configure_pipeline(1, &aac_caps()).unwrap();
    let mut sink = CaptureSink::default();
    let mut tagged: Vec<(usize, &(Vec<u8>, FrameTiming))> = video
        .iter()
        .map(|unit| (0, unit))
        .chain(audio.iter().map(|unit| (1, unit)))
        .collect();
    tagged.sort_by_key(|(_, (_, timing))| timing.pts_ns);
    for (input, (bytes, timing)) in tagged {
        mux.process(input, frame(bytes.clone(), *timing), &mut sink)
            .await
            .unwrap();
    }
    for input in 0..2 {
        mux.process(input, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
    }
    sink.frames
}

fn text(value: &str) -> PropValue {
    PropValue::Str(String::from(value))
}

fn sink(dir: &Path, inputs: usize) -> HlsMultivariantSink {
    let mut sink = HlsMultivariantSink::new(inputs);
    let location = dir.join("multivariant.m3u8");
    let settings = [
        (
            "multivariant-playlist-location",
            text(location.to_str().unwrap()),
        ),
        ("target-duration", PropValue::Uint(2)),
        ("playlist-length", PropValue::Uint(0)),
        ("max-files", PropValue::Uint(0)),
    ];
    for (name, value) in settings {
        sink.set_property(name, value).unwrap();
    }
    sink
}

async fn package(sink: &mut HlsMultivariantSink, inputs: &[(ByteStreamEncoding, Frames)]) {
    for (input, (encoding, frames)) in inputs.iter().enumerate() {
        sink.configure_pipeline(input, &bytestream(*encoding))
            .unwrap();
        for (bytes, timing) in frames {
            sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
                .await
                .unwrap();
        }
    }
    for input in 0..inputs.len() {
        sink.process(input, PipelinePacket::Eos, &mut NullSink)
            .await
            .unwrap();
    }
}

fn read_master(dir: &Path) -> MasterPlaylist {
    let text = std::fs::read_to_string(dir.join("multivariant.m3u8")).unwrap();
    let Playlist::Master(master) = parse(&text).unwrap() else {
        panic!("a multivariant playlist: {text}");
    };
    master
}

fn work_dir(name: &str) -> std::path::PathBuf {
    dash_fixture::work_dir("m2827", name)
}

#[tokio::test]
async fn a_muxed_ts_variant_names_both_codecs_and_its_resolution() {
    let dir = work_dir("muxed");
    let ts = mux_av_ts(&video_access_units(), &aac_frames(GOPS)).await;
    let mut sink = sink(&dir, 1);
    package(&mut sink, &[(ByteStreamEncoding::MpegTs, ts)]).await;

    let master = read_master(&dir);
    let variant = &master.variants[0];
    assert_eq!(
        variant.codecs.as_deref(),
        Some(&*format!("{FIXTURE_CODECS},mp4a.40.2"))
    );
    assert_eq!(variant.resolution, Some((320, 192)));
    assert!(variant.bandwidth > 0);

    let media = std::fs::read_to_string(dir.join("stream_0.m3u8")).unwrap();
    let Playlist::Media(media) = parse(&media).unwrap() else {
        panic!("a media playlist");
    };
    assert_eq!(media.segments.len(), GOPS / 2);
    // two one-second GOPs, cut at the keyframe that opens the next segment
    let cut_by_a_keyframe = &media.segments[..media.segments.len() - 1];
    assert!(cut_by_a_keyframe
        .iter()
        .all(|segment| segment.duration_ms == 2000));
    for segment in &media.segments {
        assert!(segment.uri.ends_with(".ts") && segment.map.is_none());
        // tsmux opens every video keyframe with the PAT, so each segment starts with one
        let bytes = std::fs::read(dir.join(&segment.uri)).unwrap();
        let pid = u16::from_be_bytes([bytes[1], bytes[2]]) & 0x1FFF;
        assert_eq!((bytes[0], pid), (0x47, 0), "{}", segment.uri);
        assert_eq!(bytes.len() % TS_PACKET_LEN, 0);
    }
}

#[tokio::test]
async fn a_ts_variant_lists_the_codecs_of_its_cmaf_audio_rendition() {
    let dir = work_dir("rendition");
    let video_ts = mux_ts(&video_access_units()).await;
    let audio = mux(cmaf_mux(), &aac_caps(), &audio_access_units(GOPS * GOP)).await;
    let mut sink = sink(&dir, 2);
    let settings = [
        ("sink0-audio-group", "aud"),
        ("sink1-rendition", "audio"),
        ("sink1-group-id", "aud"),
        ("sink1-name", "English"),
    ];
    for (name, value) in settings {
        sink.set_property(name, text(value)).unwrap();
    }
    package(
        &mut sink,
        &[
            (ByteStreamEncoding::MpegTs, video_ts),
            (ByteStreamEncoding::IsoBmff, audio),
        ],
    )
    .await;

    let master = read_master(&dir);
    assert_eq!(master.variants.len(), 1);
    assert_eq!(
        master.variants[0].codecs.as_deref(),
        Some(&*format!("{FIXTURE_CODECS},mp4a.40.2"))
    );
    assert_eq!(master.renditions_in(MediaType::Audio, "aud").len(), 1);
}

#[tokio::test]
async fn a_ts_stream_with_a_codec_hls_cannot_name_fails() {
    let dir = work_dir("mp2");
    let mut mux = TsMux::new(1);
    let mp2 = Caps::Audio {
        format: g2g_core::AudioFormat::Mp2,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    };
    mux.configure_pipeline(0, &mp2).unwrap();
    let mut captured = CaptureSink::default();
    let mpeg_audio_frame = [0xFF, 0xFD, 0x84, 0x04, 0, 0, 0, 0];
    for (_, timing) in audio_access_units(GOP) {
        mux.process(0, frame(mpeg_audio_frame.to_vec(), timing), &mut captured)
            .await
            .unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut captured)
        .await
        .unwrap();

    let mut sink = sink(&dir, 1);
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    let mut failed = false;
    for (bytes, timing) in captured.frames {
        if sink
            .process(0, frame(bytes, timing), &mut NullSink)
            .await
            .is_err()
        {
            failed = true;
            break;
        }
    }
    assert!(failed, "an MP2 stream has no CODECS name here");
}
