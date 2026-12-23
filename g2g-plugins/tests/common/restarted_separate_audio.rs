// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeMap;

use g2g_core::runtime::{run_graph, LaunchFactory, Registry};
use g2g_core::{AudioFormat, ByteStreamEncoding, VideoCodec};
use g2g_plugins::uridecodebin::{dash_uri_fanout, hls_uri_fanout};

use crate::cenc_fixture::Track;
use crate::fallback_fanout_common::{
    byte_stream, compressed_audio, compressed_video, parsed, registry_without_sinks, StubContainer,
    ZeroClock,
};
use crate::separate_audio::{assert_in_time, first_frames_of_lives, FirstFrame, FirstFrameClock};

pub(crate) const LINK_CAPACITY: usize = 4;
// longer than a run, so the black and silent generators never take over
pub(crate) const NO_FALLBACK: &str = "timeout=60000000000";

pub(crate) fn registry() -> Registry {
    let mut registry = registry_without_sinks(StubContainer {
        fanout: dash_uri_fanout,
        bytes: byte_stream(ByteStreamEncoding::IsoBmff),
        video: compressed_video(VideoCodec::H264),
        audio: compressed_audio(AudioFormat::Aac),
    });
    registry.register_uri_fanout(hls_uri_fanout);
    for sink in ["autovideosink", "autoaudiosink"] {
        registry.register_launch(LaunchFactory::new(sink, Vec::new(), || {
            Box::new(FirstFrameClock::default())
        }));
    }
    registry
}

pub(crate) async fn assert_second_life_follows_the_first(uri: &str, tracks: &[Track; 2]) {
    // the stand-in decoder gives out its pictures in decode order
    let mut first_decoded = tracks.clone();
    for track in &mut first_decoded {
        track.frames.truncate(1);
    }
    let lives = two_lives(uri, tracks).await;
    for life in 0..2 {
        let first = lives
            .iter()
            .map(|(kind, lives)| (*kind, lives[life]))
            .collect();
        assert_in_time(&first, &first_decoded);
    }
}

// the first frame of each life of `tracks` packaged at `uri`, the second life after the last frame of the first
pub(crate) async fn two_lives(
    uri: &str,
    tracks: &[Track; 2],
) -> BTreeMap<&'static str, Vec<FirstFrame>> {
    let [video_frames, audio_frames] = tracks.each_ref().map(|track| track.frames.len());
    let frames_per_life = [("video", video_frames), ("audio", audio_frames)];
    let line = format!("fallbacksrc uri={uri} restart-on-eos=true {NO_FALLBACK}");
    let graph = parsed(&registry(), &line);
    let lives = first_frames_of_lives(&frames_per_life, 2, async {
        run_graph(graph, &ZeroClock, LINK_CAPACITY).await.unwrap();
    })
    .await;
    for (track, (kind, frames)) in tracks.iter().zip(frames_per_life) {
        let [first, second] = lives[kind][..] else {
            panic!("{lives:?}");
        };
        let first_life_ns = track.frames[frames - 1].1.pts_ns - track.frames[0].1.pts_ns;
        assert!(
            second.running_ns > first.running_ns + first_life_ns,
            "{uri} {kind}: {lives:?}"
        );
    }
    lives
}
