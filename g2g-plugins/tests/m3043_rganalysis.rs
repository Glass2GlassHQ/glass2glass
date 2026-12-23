// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use core::f64::consts::TAU;
use core::future::{ready, Future, Ready};
use core::pin::Pin;

use g2g_core::frame::Frame;
use g2g_core::memory::SystemSlice;
use g2g_core::runtime::{parse_launch, run_graph_with_bus, run_source_transform_sink, SourceLoop};
use g2g_core::{
    AsyncElement, AudioFormat, Bus, BusMessage, Caps, ChannelLayout, ConfigureOutcome, FrameTiming,
    G2gError, MemoryDomain, OutputSink, PipelineClock, PipelinePacket,
};
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::registry::default_registry;
use g2g_plugins::rganalysis::RgAnalysis;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

const BUS_CAPACITY: usize = 64;
const AAC_TRACK: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/aac_stereo_44100_adts.aac.s16le"
);
const MP3_TRACK: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/mp3_stereo_44100_id3v2.mp3.s16le"
);

// GStreamer 1.28.10 rganalysis num-tracks=2 on the two fixtures as WAV files
const GST_AAC_TRACK_GAIN_DB: f64 = 6.21;
const GST_AAC_TRACK_PEAK: f64 = 0.092316;
const GST_MP3_TRACK_GAIN_DB: f64 = 6.71;
const GST_MP3_TRACK_PEAK: f64 = 0.084259;
const GST_ALBUM_GAIN_DB: f64 = 6.22;

// gst writes gains in steps of 0.01 dB
const GAIN_TOLERANCE_DB: f64 = 0.02;
const PEAK_TOLERANCE: f64 = 0.000_002;

struct PcmTrack {
    format: AudioFormat,
    samples: Vec<u8>,
    channels: u8,
    sample_rate: u32,
}

impl PcmTrack {
    fn caps(&self) -> Caps {
        Caps::Audio {
            format: self.format,
            channels: self.channels,
            sample_rate: self.sample_rate,
            channel_layout: ChannelLayout::UNSPECIFIED,
        }
    }
}

impl SourceLoop for PcmTrack {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(self.caps()))
    }

    fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        // 1000 stereo frames do not line up with the 50 ms windows
        const BUFFER_BYTES: usize = 4000;
        Box::pin(async move {
            let mut sequence = 0;
            for buffer in self.samples.chunks(BUFFER_BYTES) {
                out.push(PipelinePacket::DataFrame(Frame {
                    domain: MemoryDomain::System(SystemSlice::from_boxed(buffer.into())),
                    timing: FrameTiming::default(),
                    sequence,
                    meta: Default::default(),
                }))
                .await?;
                sequence += 1;
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(sequence)
        })
    }
}

// key and number of every tag the element posts for one track
async fn analyze(analysis: &mut RgAnalysis, mut track: PcmTrack) -> Vec<(String, f64)> {
    let (messages, bus) = Bus::new(BUS_CAPACITY);
    analysis.set_bus(bus);
    run_source_transform_sink(&mut track, analysis, &mut FakeSink::new(), &ZeroClock, 4)
        .await
        .unwrap();
    posted_numbers(&messages)
}

fn posted_numbers(messages: &Bus) -> Vec<(String, f64)> {
    let mut numbers = Vec::new();
    while let Some(message) = messages.try_recv() {
        if let BusMessage::Tag { tags, .. } = message {
            numbers.extend(tags.tags().iter().map(|tag| {
                let text = tag.value_string();
                let number = text.strip_suffix(" dB").unwrap_or(&text).parse().unwrap();
                (tag.key().into_owned(), number)
            }));
        }
    }
    numbers
}

fn assert_tags(posted: &[(String, f64)], expected: &[(&str, f64)]) {
    let keys: Vec<_> = posted.iter().map(|(key, _)| key.as_str()).collect();
    let expected_keys: Vec<_> = expected.iter().map(|(key, _)| *key).collect();
    assert_eq!(keys, expected_keys);
    for ((key, number), (_, wanted)) in posted.iter().zip(expected) {
        let tolerance = if key.ends_with("PEAK") {
            PEAK_TOLERANCE
        } else {
            GAIN_TOLERANCE_DB
        };
        assert!(
            (number - wanted).abs() <= tolerance,
            "{key}: {number}, expected {wanted}"
        );
    }
}

fn stereo_fixture(path: &str) -> PcmTrack {
    PcmTrack {
        format: AudioFormat::PcmS16Le,
        samples: std::fs::read(path).unwrap(),
        channels: 2,
        sample_rate: 44_100,
    }
}

// four tones whose level rises each second
fn tones(sample_rate: u32) -> PcmTrack {
    let samples = (0..sample_rate * 4)
        .flat_map(|n| {
            let time = f64::from(n) / f64::from(sample_rate);
            let level = 0.05 * f64::from(1 + n / sample_rate);
            let sum: f64 = [100.0, 440.0, 1000.0, 3000.0]
                .iter()
                .map(|frequency| (TAU * frequency * time).sin())
                .sum();
            ((level * sum * f64::from(i16::MAX)).round() as i16).to_le_bytes()
        })
        .collect();
    PcmTrack {
        format: AudioFormat::PcmS16Le,
        samples,
        channels: 1,
        sample_rate,
    }
}

async fn tones_gain_db(sample_rate: u32) -> f64 {
    let posted = analyze(&mut RgAnalysis::new(), tones(sample_rate)).await;
    assert_eq!(posted[0].0, "REPLAYGAIN_TRACK_GAIN");
    posted[0].1
}

#[tokio::test]
async fn a_two_track_album_matches_gst() {
    let mut analysis = RgAnalysis::new().with_num_tracks(2);
    assert_tags(
        &analyze(&mut analysis, stereo_fixture(AAC_TRACK)).await,
        &[
            ("REPLAYGAIN_TRACK_GAIN", GST_AAC_TRACK_GAIN_DB),
            ("REPLAYGAIN_TRACK_PEAK", GST_AAC_TRACK_PEAK),
            ("REPLAYGAIN_REFERENCE_LEVEL", 89.0),
        ],
    );
    assert_tags(
        &analyze(&mut analysis, stereo_fixture(MP3_TRACK)).await,
        &[
            ("REPLAYGAIN_TRACK_GAIN", GST_MP3_TRACK_GAIN_DB),
            ("REPLAYGAIN_TRACK_PEAK", GST_MP3_TRACK_PEAK),
            ("REPLAYGAIN_ALBUM_GAIN", GST_ALBUM_GAIN_DB),
            ("REPLAYGAIN_ALBUM_PEAK", GST_AAC_TRACK_PEAK),
            ("REPLAYGAIN_REFERENCE_LEVEL", 89.0),
        ],
    );
}

#[tokio::test]
async fn gains_match_gst_at_the_rates_the_proposal_designs_a_filter_for() {
    // GStreamer 1.28.10 rganalysis on the same tones
    for (sample_rate, gst_gain_db) in [(48_000, -8.60), (44_100, -8.65), (32_000, -8.63)] {
        let gain_db = tones_gain_db(sample_rate).await;
        assert!(
            (gain_db - gst_gain_db).abs() <= GAIN_TOLERANCE_DB,
            "{sample_rate}: {gain_db}"
        );
    }
}

// the specification: other rates "must be transformed to maintain the same filter response"
#[tokio::test]
async fn a_track_has_the_same_gain_at_every_lower_rate() {
    let gain_at_44100_db = tones_gain_db(44_100).await;
    for sample_rate in [24_000, 22_050, 16_000, 12_000, 11_025, 8_000] {
        let gain_db = tones_gain_db(sample_rate).await;
        assert!(
            (gain_db - gain_at_44100_db).abs() <= 0.1,
            "{sample_rate}: {gain_db}, at 44100: {gain_at_44100_db}"
        );
    }
}

#[tokio::test]
async fn a_track_shorter_than_one_window_has_no_tags() {
    let mut track = tones(48_000);
    track.samples.truncate(48_000 / 20 * 2 - 2);
    assert_eq!(analyze(&mut RgAnalysis::new(), track).await, []);
}

#[tokio::test]
async fn a_nan_sample_leaves_its_track_and_album_without_a_gain() {
    let mut samples = vec![0.25f32; 48_000];
    samples[24_000] = f32::NAN;
    let track = PcmTrack {
        format: AudioFormat::PcmF32Le,
        samples: samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect(),
        channels: 1,
        sample_rate: 48_000,
    };
    let mut analysis = RgAnalysis::new().with_num_tracks(2);
    assert_eq!(analyze(&mut analysis, track).await, []);
    let keys: Vec<_> = analyze(&mut analysis, tones(48_000))
        .await
        .into_iter()
        .map(|(key, _)| key)
        .collect();
    assert_eq!(
        keys,
        [
            "REPLAYGAIN_TRACK_GAIN",
            "REPLAYGAIN_TRACK_PEAK",
            "REPLAYGAIN_REFERENCE_LEVEL"
        ]
    );
}

#[tokio::test]
async fn a_launch_line_posts_gains_for_its_reference_level() {
    let line = format!(
        "filesrc location=\"{}\" ! rawaudioparse format=pcm pcm-format=s16le sample-rate=44100 num-channels=2 ! rganalysis reference-level=83 ! fakesink",
        AAC_TRACK.replace('\\', "/"),
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    let (messages, bus) = Bus::new(BUS_CAPACITY);
    run_graph_with_bus(graph, &ZeroClock, 4, &bus)
        .await
        .unwrap();
    assert_tags(
        &posted_numbers(&messages),
        &[
            ("REPLAYGAIN_TRACK_GAIN", GST_AAC_TRACK_GAIN_DB - 6.0),
            ("REPLAYGAIN_TRACK_PEAK", GST_AAC_TRACK_PEAK),
            ("REPLAYGAIN_REFERENCE_LEVEL", 83.0),
        ],
    );
}

#[test]
fn an_unsupported_rate_fails_negotiation() {
    let track = PcmTrack {
        format: AudioFormat::PcmS16Le,
        samples: Vec::new(),
        channels: 2,
        sample_rate: 96_000,
    };
    assert_eq!(
        RgAnalysis::new().intercept_caps(&track.caps()),
        Err(G2gError::CapsMismatch)
    );
}
