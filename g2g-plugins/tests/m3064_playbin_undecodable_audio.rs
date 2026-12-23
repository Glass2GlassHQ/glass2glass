// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::cell::Cell;

use g2g_core::runtime::{
    parse_launch, ElementFactory, LaunchFactory, ParseError, PlaybinSinks, Registry,
};
use g2g_core::{
    AudioFormat, Caps, CapsSet, Dim, Interlace, PadTemplate, Rate, RawVideoFormat, VideoCodec,
};
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::identity::IdentityTransform;
use g2g_plugins::typefind::elementary_audio_caps;
use g2g_plugins::uridecodebin::{
    file_track_playbin, ps_playbin, ts_playbin, PlaybinTrackChoice, PlaybinTrackSelection,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
// ffmpeg wrote both with a video, an AC-3 and a DTS stream
const FILES: [&str; 2] = ["av_h264_ac3_dts.ts", "av_mpeg2_ac3_dts.vob"];

thread_local! {
    static HAS_VIDEO_SINK: Cell<bool> = const { Cell::new(false) };
    static AUDIO_SINKS: Cell<usize> = const { Cell::new(0) };
}

fn coded_video(codec: VideoCodec) -> Caps {
    Caps::CompressedVideo {
        codec,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

fn raw_video() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Nv12,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        interlace: Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

// a registry whose only decoders are the video ones and those of `audio_formats`
fn registry(audio_formats: &[AudioFormat]) -> Registry {
    let mut registry = Registry::new();
    registry.register_playbin(ts_playbin);
    registry.register_playbin(ps_playbin);
    let mut decoder = |name, coded, raw| {
        let pads = vec![
            PadTemplate::sink(CapsSet::one(coded)),
            PadTemplate::source(CapsSet::one(raw)),
        ];
        registry.register(ElementFactory::new(name, pads, |_| {
            Box::new(IdentityTransform::new())
        }));
    };
    decoder("h264stub", coded_video(VideoCodec::H264), raw_video());
    decoder("mpeg2stub", coded_video(VideoCodec::Mpeg2), raw_video());
    for format in audio_formats {
        decoder(
            "audiostub",
            elementary_audio_caps(*format),
            elementary_audio_caps(AudioFormat::PcmS16Le),
        );
    }
    registry.register_launch(LaunchFactory::of::<FakeSink>("autovideosink", || {
        HAS_VIDEO_SINK.set(true);
        Box::new(FakeSink::new())
    }));
    registry.register_launch(LaunchFactory::of::<FakeSink>("autoaudiosink", || {
        AUDIO_SINKS.set(AUDIO_SINKS.get() + 1);
        Box::new(FakeSink::new())
    }));
    registry
}

// whether playbin shows the video of `file`, and how many of its audio streams it plays
fn sinks_built(file: &str, audio_formats: &[AudioFormat]) -> Result<(bool, usize), ParseError> {
    HAS_VIDEO_SINK.set(false);
    AUDIO_SINKS.set(0);
    let line = format!("playbin uri=file://{FIXTURES}/{file}");
    parse_launch(&registry(audio_formats), &line)?;
    Ok((HAS_VIDEO_SINK.get(), AUDIO_SINKS.get()))
}

#[test]
fn playbin_plays_the_streams_it_can_decode() {
    for file in FILES {
        assert_eq!(sinks_built(file, &[AudioFormat::Ac3]).unwrap(), (true, 1));
        assert_eq!(sinks_built(file, &[]).unwrap(), (true, 0));
        let both = [AudioFormat::Ac3, AudioFormat::Dts];
        assert_eq!(sinks_built(file, &both).unwrap(), (true, 2));
    }
}

#[test]
fn a_file_with_nothing_decodable_fails_and_names_its_codec() {
    for file in ["dts_5_1_48000.vob", "dts_stereo_48000.ts"] {
        let error = sinks_built(file, &[]).unwrap_err().to_string();
        assert!(error.contains("audio/x-dts"), "{file}: {error}");
    }
}

#[test]
fn the_automatic_audio_track_is_the_first_one_with_a_decoder() {
    let registry = registry(&[AudioFormat::Dts]);
    let selected_audio = |file: &str, audio: PlaybinTrackChoice| {
        let selection = PlaybinTrackSelection {
            audio,
            ..PlaybinTrackSelection::default()
        };
        let uri = format!("file://{FIXTURES}/{file}");
        let playbin = file_track_playbin(&registry, &PlaybinSinks::AUTO, &uri, selection)?;
        let tracks = playbin.expect("a file with tracks").tracks;
        Ok::<_, ParseError>(
            tracks
                .into_iter()
                .filter(|track| track.selected && matches!(track.caps, Caps::Audio { .. }))
                .map(|track| track.index)
                .collect::<Vec<_>>(),
        )
    };
    for file in FILES {
        assert_eq!(selected_audio(file, PlaybinTrackChoice::Auto).unwrap(), [1]);
        let error = selected_audio(file, PlaybinTrackChoice::Track(0)).unwrap_err();
        assert!(error.to_string().contains("audio/x-ac3"), "{file}: {error}");
    }
}
