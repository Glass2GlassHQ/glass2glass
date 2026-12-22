// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "hls", feature = "dash"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, NullSink};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{cmaf_mux, concat, listed_bytes, mux, package, read_mpd, text_cues};

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{ByteStreamEncoding, Caps, MultiInputElement, PropValue, TextFormat};
use g2g_plugins::hls::{parse, MediaType, Playlist};
use g2g_plugins::hlsmultivariantsink::HlsMultivariantSink;
use g2g_plugins::subparse::write_cue_block;

const GOPS: usize = 6;
const IMSC1_CODECS: &str = "stpp.ttml.im1t";

async fn stpp_track() -> Vec<(Vec<u8>, FrameTiming)> {
    let documents: Vec<(Vec<u8>, FrameTiming)> = text_cues(GOPS)
        .into_iter()
        .map(|(text, timing)| {
            let document = write_cue_block(
                0,
                timing.pts_ns,
                timing.pts_ns + timing.duration_ns,
                &String::from_utf8(text).unwrap(),
                TextFormat::Ttml,
            );
            (document.into_bytes(), timing)
        })
        .collect();
    let caps = Caps::Text {
        format: TextFormat::Ttml,
    };
    mux(cmaf_mux(), &caps, &documents).await
}

#[tokio::test]
async fn an_imsc1_track_gets_a_text_adaptation_set() {
    let dir = dash_fixture::work_dir("m2813", "dash");
    let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
    let text = stpp_track().await;
    let mut sink = dash_fixture::dash_sink(&dir, 2, 2);
    package(&mut sink, &[video, text.clone()]).await;

    let mpd = read_mpd(&dir);
    let text_set = &mpd.periods[0].adaptation_sets[1];
    assert_eq!(text_set.content_type.as_deref(), Some("text"));
    let representation = &text_set.representations[0];
    assert_eq!(representation.codecs.as_deref(), Some(IMSC1_CODECS));
    assert_eq!(representation.mime_type.as_deref(), Some("application/mp4"));
    assert_eq!(listed_bytes(&dir, &mpd, representation), concat(&text));
}

fn set(sink: &mut HlsMultivariantSink, name: &str, value: &str) {
    sink.set_property(name, PropValue::Str(String::from(value)))
        .unwrap();
}

#[tokio::test]
async fn an_imsc1_subtitle_rendition_writes_fmp4_segments() {
    let dir = dash_fixture::work_dir("m2813", "hls");
    let mut sink = HlsMultivariantSink::new(2);
    let location = dir.join("multivariant.m3u8");
    set(
        &mut sink,
        "multivariant-playlist-location",
        location.to_str().unwrap(),
    );
    sink.set_property("target-duration", PropValue::Uint(2))
        .unwrap();
    sink.set_property("playlist-length", PropValue::Uint(0))
        .unwrap();
    set(&mut sink, "sink0-subtitles-group", "subs");
    set(&mut sink, "sink1-rendition", "subtitles");
    set(&mut sink, "sink1-group-id", "subs");
    set(&mut sink, "sink1-name", "English");

    let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
    for (input, frames) in [video, stpp_track().await].iter().enumerate() {
        sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
        for (bytes, timing) in frames {
            sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
                .await
                .unwrap();
        }
    }
    for input in 0..2 {
        sink.process(input, PipelinePacket::Eos, &mut NullSink)
            .await
            .unwrap();
    }

    let text = std::fs::read_to_string(&location).unwrap();
    let Playlist::Master(master) = parse(&text).unwrap() else {
        panic!("a multivariant playlist: {text}");
    };
    let codecs = master.variants[0].codecs.as_deref().unwrap();
    assert!(
        codecs.starts_with("avc1.") && codecs.ends_with(&format!(",{IMSC1_CODECS}")),
        "{codecs}"
    );
    let subtitles = master.renditions_in(MediaType::Subtitles, "subs");
    let uri = subtitles[0].uri.as_deref().unwrap();
    let Playlist::Media(media) = parse(&std::fs::read_to_string(dir.join(uri)).unwrap()).unwrap()
    else {
        panic!("{uri} is a media playlist");
    };
    assert!(
        media.first_init_segment().is_some(),
        "IMSC1 segments are fMP4 under an EXT-X-MAP"
    );
    assert!(media.segments.iter().all(|s| s.uri.ends_with(".m4s")));
    let durations: u32 = media.segments.iter().map(|s| s.duration_ms).sum();
    assert_eq!(durations, 5_500);
}
