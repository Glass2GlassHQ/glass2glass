// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "dash"))]

#[path = "common/hevc_tiles.rs"]
mod hevc_tiles;

use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;

use g2g_core::runtime::{parse_launch, run_graph, ElementFactory, RankOverride, Registry};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, Frame, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, Rate, RawVideoFormat, VideoCodec,
};
use g2g_plugins::registry::default_registry;
use g2g_plugins::typefind::elementary_video_caps;

use hevc_tiles::{fixture, pictures, serve, ZeroClock, TILES};

// tools/h265-tiles-fixture.sh: a 2x2 grid and GPAC's DASH package of it
const SOURCE: &str = "h265_320x192_tiles_2x2.hevc";
const GPAC_PACKAGE: &str = "h265_tiles_dash_gpac";
const TILE_0_SEGMENTS: &str = "/tile_track2_";
const WIDTH: u32 = 320;
const HEIGHT: u32 = 192;
const I420_LEN: usize = (WIDTH * HEIGHT * 3 / 2) as usize;
const INSIDE_TILE_1: &str = "200,10,64,64";
const RECORDER: &str = "h265recorder";

static DECODER_INPUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn raw_caps(width: Dim, height: Dim, framerate: Rate) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width,
        height,
        framerate,
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

// stands in for the H.265 decoder, which a build without a codec feature lacks
struct H265Recorder;

impl AsyncElement for H265Recorder {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::CompressedVideo {
                codec: VideoCodec::H265,
                ..
            } => CapsSet::one(raw_caps(
                Dim::Fixed(WIDTH),
                Dim::Fixed(HEIGHT),
                Rate::Fixed(25 << 16),
            )),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if let PipelinePacket::DataFrame(frame) = packet {
                let access_unit = frame.domain.as_system_slice().unwrap();
                DECODER_INPUT.lock().unwrap().extend(access_unit);
                let picture =
                    Frame::from_system_bytes(vec![0; I420_LEN], frame.timing, frame.sequence);
                out.push(PipelinePacket::DataFrame(picture)).await?;
            }
            Ok(())
        })
    }
}

impl PadTemplates for H265Recorder {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(elementary_video_caps(VideoCodec::H265))),
            PadTemplate::source(CapsSet::one(raw_caps(Dim::Any, Dim::Any, Rate::Any))),
        ])
    }
}

fn registry() -> Registry {
    let mut registry = default_registry();
    registry.register(ElementFactory::of::<H265Recorder>(RECORDER, |_| {
        Box::new(H265Recorder)
    }));
    assert!(registry.override_rank(RECORDER, RankOverride::MAX));
    registry
}

async fn run(line: &str) {
    let graph = parse_launch(&registry(), line).unwrap_or_else(|e| panic!("parses `{line}`: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("runs `{line}`: {e:?}"));
}

#[tokio::test]
async fn a_bare_decodebin_and_the_uri_bins_decode_a_tile_set() {
    let (url, requests) = serve(&fixture(GPAC_PACKAGE), "tiles.mpd", |_| {});
    let source = pictures(&std::fs::read(fixture(SOURCE)).unwrap());
    for line in [
        format!("dashsrc location={url} ! decodebin ! fakesink"),
        format!("dashsrc location={url} ! decodebin name=d d.video_0 ! fakesink"),
        format!("uridecodebin uri={url} ! fakesink"),
        format!("uridecodebin uri={url} name=d d.video_0 ! fakesink"),
        format!("playbin uri={url} video-sink=fakesink"),
    ] {
        run(&line).await;
        let decoder_input = std::mem::take(&mut *DECODER_INPUT.lock().unwrap());
        assert_eq!(pictures(&decoder_input), source, "{line}");
    }

    let tile_0_requests = requests.starting_with(TILE_0_SEGMENTS);
    let line = format!("dashsrc location={url} visible-region={INSIDE_TILE_1} ! decodebin");
    run(&format!("{line} ! fakesink")).await;
    assert_eq!(requests.starting_with(TILE_0_SEGMENTS), tile_0_requests);
    let decoder_input = std::mem::take(&mut *DECODER_INPUT.lock().unwrap());
    let played = pictures(&decoder_input);
    assert_eq!(played.len(), source.len());
    for (played, source) in played.iter().zip(&source) {
        let kept: Vec<usize> = (0..TILES)
            .filter(|&tile| played[tile] == source[tile])
            .collect();
        assert_eq!(kept, [1]);
    }
}

#[tokio::test]
async fn fmp4demux_joins_a_tile_set_as_qtdemux_does() {
    let (url, _) = serve(&fixture(GPAC_PACKAGE), "tiles.mpd", |_| {});
    for region in ["", INSIDE_TILE_1] {
        let mut streams = Vec::new();
        for demuxer in ["qtdemux", "fmp4demux"] {
            let output = std::env::temp_dir()
                .join(format!("g2g-m2899-{}-{demuxer}.hevc", std::process::id()));
            run(&format!(
                "dashsrc location={url} visible-region={region} ! {demuxer} ! h265parse \
                 ! filesink location={}",
                output.display()
            ))
            .await;
            streams.push(std::fs::read(&output).unwrap());
            std::fs::remove_file(&output).unwrap();
        }
        assert!(!pictures(&streams[0]).is_empty());
        assert!(streams[0] == streams[1], "visible-region={region}");
    }
}
