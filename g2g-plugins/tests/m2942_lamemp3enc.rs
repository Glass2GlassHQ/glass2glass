// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2942: `lamemp3enc` over the system libmp3lame. The tests that encode skip on a host without the library.
#![cfg(all(
    any(target_os = "linux", target_os = "macos", windows),
    feature = "mp3-encode"
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/runner_order.rs"]
mod runner_order;

use std::path::PathBuf;

use collect_sink::CollectSink;

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    AsyncElement, AudioFormat, Caps, ChannelLayout, Frame, FrameTiming, G2gError, HardwareError,
    PipelineClock, PipelinePacket, PropError, PropValue,
};
use g2g_plugins::lamemp3enc::{missing_library, LameMp3Enc, LameTarget};
use g2g_plugins::registry::default_registry;
use runner_order::RunnerOrder;

const MP3_RATES: [u32; 9] = [
    8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000,
];

fn pcm_caps(channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

fn library_is_missing() -> bool {
    let missing = missing_library();
    if let Some(library) = missing {
        eprintln!("skipping: {library} is not installed");
    }
    missing.is_some()
}

fn refused(encoder: LameMp3Enc, sample_rate: u32) -> bool {
    let mut encoder = encoder;
    let result = encoder.configure_pipeline(&pcm_caps(2, sample_rate));
    matches!(result, Err(G2gError::CapsMismatch))
}

#[test]
fn bitrates_and_rates_mp3_does_not_have_are_refused() {
    let at = |kbps, cbr| {
        LameMp3Enc::new()
            .with_target(LameTarget::Bitrate)
            .with_cbr(cbr)
            .with_bitrate_kbps(kbps)
    };
    for (kbps, rate) in [
        (144, 44_100),
        (24, 48_000),
        (320, 24_000),
        (100, 44_100),
        (80, 8_000),
    ] {
        assert!(refused(at(kbps, true), rate), "{kbps} kbit/s at {rate}");
    }
    for (kbps, rate) in [(24, 48_000), (192, 24_000), (100, 8_000)] {
        assert!(refused(at(kbps, false), rate), "about {kbps} at {rate}");
    }
    for (kbps, cbr, rate) in [
        (320, true, 32_000),
        (144, true, 22_050),
        (100, false, 44_100),
    ] {
        assert!(!refused(at(kbps, cbr), rate), "{kbps} kbit/s at {rate}");
    }
    // the bitrate has no part in target=quality
    assert!(!refused(LameMp3Enc::new().with_bitrate_kbps(144), 44_100));
    for rate in [0, 8_001, 88_200, 96_000] {
        assert!(refused(LameMp3Enc::new(), rate), "{rate} Hz");
    }
    let mut encoder = LameMp3Enc::new();
    for (name, value) in [
        ("bitrate", PropValue::Int(321)),
        ("bitrate", PropValue::Int(-1)),
        ("quality", PropValue::Double(10.0)),
        ("target", PropValue::Str("size".into())),
        ("encoding-engine-quality", PropValue::Str("best".into())),
    ] {
        assert_eq!(encoder.set_property(name, value), Err(PropError::Value));
    }
}

#[test]
fn a_host_without_the_library_gets_an_error_that_names_it() {
    let Some(library) = missing_library() else {
        eprintln!("skipping: libmp3lame is installed");
        return;
    };
    let result = LameMp3Enc::new().configure_pipeline(&pcm_caps(2, 44_100));
    let expected = G2gError::Hardware(HardwareError::LibraryNotFound(library));
    assert!(matches!(result, Err(error) if error == expected));
    let line = format!("audiotestsrc ! encodebin profile=\"{MP3_PROFILE}\" ! fakesink");
    let error = parse_launch(&default_registry(), &line)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("lamemp3enc") && error.contains(library),
        "{error}"
    );
}

const MP3_PROFILE: &str = "audio/mpeg,mpegversion=1,layer=3";

fn tones(channels: u8, sample_rate: u32, samples: usize) -> Vec<u8> {
    let mut pcm = Vec::new();
    for index in 0..samples {
        for channel in 0..channels {
            let turn = index as f64 / f64::from(sample_rate) * std::f64::consts::TAU;
            let value = (turn * 300.0 * f64::from(channel + 1)).sin() * 9_000.0;
            pcm.extend_from_slice(&(value as i16).to_le_bytes());
        }
    }
    pcm
}

async fn encode(encoder: &mut RunnerOrder<LameMp3Enc>, pcm: &[u8], sink: &mut CollectSink) {
    // not a whole number of samples
    const READ_LEN: usize = 4097;
    for chunk in pcm.chunks(READ_LEN) {
        let frame = Frame::from_system_bytes(chunk.to_vec(), FrameTiming::default(), 0);
        let packet = PipelinePacket::DataFrame(frame);
        encoder.process(packet, sink).await.unwrap();
    }
}

struct CodedFrame {
    bytes: Vec<u8>,
    timing: FrameTiming,
}

impl CodedFrame {
    // from the header's bitrate index and version, ISO 11172-3 2.4.2.3 and 13818-3 2.4.2.3
    fn kbps(&self) -> u32 {
        const MPEG1: [u32; 15] = [
            0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
        ];
        const MPEG2: [u32; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
        let table = if self.bytes[1] >> 3 & 3 == 3 {
            MPEG1
        } else {
            MPEG2
        };
        table[usize::from(self.bytes[2] >> 4)]
    }

    fn is_mono(&self) -> bool {
        self.bytes[3] >> 6 == 3
    }
}

fn coded_frames(packets: &[PipelinePacket]) -> Vec<CodedFrame> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(CodedFrame {
                bytes: frame.domain.as_system_slice().unwrap().to_vec(),
                timing: frame.timing,
            }),
            _ => None,
        })
        .collect()
}

async fn encoded(encoder: LameMp3Enc, channels: u8, sample_rate: u32) -> Vec<CodedFrame> {
    let mut encoder = RunnerOrder::new(encoder);
    encoder
        .configure_pipeline(&pcm_caps(channels, sample_rate))
        .unwrap();
    let mut sink = CollectSink::default();
    let pcm = tones(channels, sample_rate, sample_rate as usize);
    encode(&mut encoder, &pcm, &mut sink).await;
    encoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    coded_frames(&sink.packets)
}

#[tokio::test]
async fn each_rate_encodes_in_each_mode() {
    if library_is_missing() {
        return;
    }
    let at = |kbps, cbr| {
        LameMp3Enc::new()
            .with_target(LameTarget::Bitrate)
            .with_cbr(cbr)
            .with_bitrate_kbps(kbps)
    };
    for rate in MP3_RATES {
        for channels in [1, 2] {
            let constant = encoded(at(64, true), channels, rate).await;
            assert!(constant.iter().all(|frame| frame.kbps() == 64), "{rate}");
            assert!(constant
                .iter()
                .all(|frame| frame.is_mono() == (channels == 1)));
            let average = encoded(at(48, false), channels, rate).await;
            let samples_per_frame = if rate >= 32_000 { 1152 } else { 576 };
            let needed = (rate as usize).div_ceil(samples_per_frame);
            assert!((needed..needed + 3).contains(&average.len()), "{rate}");
            assert!(!encoded(LameMp3Enc::new(), channels, rate).await.is_empty());
        }
    }
}

#[tokio::test]
async fn properties_change_what_is_encoded() {
    if library_is_missing() {
        return;
    }
    let with = |properties: &[(&str, PropValue)]| {
        let mut encoder = LameMp3Enc::new();
        for (name, value) in properties {
            encoder.set_property(name, value.clone()).unwrap();
            assert_eq!(encoder.get_property(name).as_ref(), Some(value));
        }
        encoded(encoder, 2, 44_100)
    };
    let len = |frames: &[CodedFrame]| frames.iter().map(|frame| frame.bytes.len()).sum::<usize>();
    let all = |frames: &[CodedFrame]| {
        frames
            .iter()
            .flat_map(|frame| frame.bytes.clone())
            .collect::<Vec<u8>>()
    };
    let best = with(&[("quality", PropValue::Double(0.0))]).await;
    let smallest = with(&[("quality", PropValue::Double(9.0))]).await;
    assert!(len(&best) > len(&smallest));
    let mono = with(&[("mono", PropValue::Bool(true))]).await;
    assert!(mono.iter().all(CodedFrame::is_mono));
    let engine =
        |quality: &str| with(&[("encoding-engine-quality", PropValue::Str(quality.into()))]);
    assert_ne!(all(&engine("fast").await), all(&engine("high").await));
    let average = with(&[
        ("target", PropValue::Str("bitrate".into())),
        ("bitrate", PropValue::Int(192)),
    ])
    .await;
    assert!(average
        .iter()
        .any(|frame| frame.kbps() != average[0].kbps()));
}

#[tokio::test]
async fn changed_caps_drain_the_encoder_and_start_another() {
    if library_is_missing() {
        return;
    }
    let mut encoder = RunnerOrder::new(LameMp3Enc::new());
    let mut sink = CollectSink::default();
    encoder.configure_pipeline(&pcm_caps(2, 44_100)).unwrap();
    encode(&mut encoder, &tones(2, 44_100, 20_000), &mut sink).await;
    let mono = PipelinePacket::CapsChanged(pcm_caps(1, 22_050));
    encoder.process(mono, &mut sink).await.unwrap();
    encode(&mut encoder, &tones(1, 22_050, 10_000), &mut sink).await;
    encoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    let caps: Vec<usize> = (0..sink.packets.len())
        .filter(|&index| matches!(sink.packets[index], PipelinePacket::CapsChanged(_)))
        .collect();
    let [0, second] = caps[..] else {
        panic!("one caps change for each stream: {caps:?}");
    };
    for (packets, samples, rate, samples_per_frame, mono) in [
        (&sink.packets[..second], 20_000, 44_100, 1152, false),
        (&sink.packets[second..], 10_000, 22_050, 576, true),
    ] {
        let PipelinePacket::Segment(segment) = &packets[1] else {
            panic!("a segment opens each stream");
        };
        let frames = coded_frames(packets);
        assert!(frames.iter().all(|frame| frame.is_mono() == mono));
        let decoded_ns = frames.len() as u64 * samples_per_frame * 1_000_000_000 / rate;
        let discarded_ns = u64::from(frames.last().unwrap().timing.end_discard_ns);
        let presented_ns = decoded_ns - segment.start - discarded_ns;
        let expected_ns = samples * 1_000_000_000 / rate;
        assert!(presented_ns.abs_diff(expected_ns) < 1_000, "{presented_ns}");
    }
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

async fn run(line: &str) {
    let graph = parse_launch(&default_registry(), line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("{line}: {e:?}"));
}

struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("g2g-m2942-{}-{name}", std::process::id())))
    }

    fn launch_path(&self) -> String {
        self.0.to_string_lossy().replace('\\', "/")
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[tokio::test]
async fn an_encoding_profile_that_names_mp3_gets_lamemp3enc() {
    if library_is_missing() {
        return;
    }
    let file = TempFile::new("profile.mp3");
    run(&format!(
        "audiotestsrc num-buffers=20 ! encodebin profile=\"{MP3_PROFILE}\" ! filesink location={}",
        file.launch_path()
    ))
    .await;
    let written = std::fs::read(&file.0).unwrap();
    assert_eq!(written[..2], [0xFF, 0xFB], "MPEG-1 Layer III, no CRC");
}

#[cfg(feature = "ffmpeg")]
#[tokio::test]
async fn a_decoded_file_is_encoded_without_a_capsfilter() {
    const SOURCE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/flac_stereo_48k.mka"
    );
    if library_is_missing() {
        return;
    }
    let file = TempFile::new("decoded.mp3");
    run(&format!(
        "filesrc location={SOURCE} ! decodebin ! audioconvert ! audioresample ! lamemp3enc ! filesink location={}",
        file.launch_path()
    ))
    .await;
    let written = std::fs::read(&file.0).unwrap();
    assert_eq!(written[..2], [0xFF, 0xFB], "MPEG-1 Layer III, no CRC");
}

// how much louder the source is than what decoding changed in it, with the two aligned
#[cfg(feature = "mpeg-audio-decode")]
fn signal_to_noise_db(source: &[u8], decoded: &[u8]) -> f64 {
    let samples = |pcm: &[u8]| -> Vec<f64> {
        pcm.as_chunks::<2>()
            .0
            .iter()
            .map(|bytes| f64::from(i16::from_le_bytes([bytes[0], bytes[1]])))
            .collect()
    };
    let (source, decoded) = (samples(source), samples(decoded));
    let energy =
        |values: &mut dyn Iterator<Item = f64>| values.map(|value| value * value).sum::<f64>();
    let noise = energy(&mut source.iter().zip(&decoded).map(|(a, b)| a - b));
    10.0 * (energy(&mut source.iter().copied()) / noise).log10()
}

#[cfg(feature = "mpeg-audio-decode")]
#[tokio::test]
async fn decoding_gives_the_input_back_without_the_encoder_delay() {
    if library_is_missing() {
        return;
    }
    const RATE: u32 = 44_100;
    // LAME's padding is under a frame for one of these lengths and over a frame for the other
    for samples in [30_000, 31_132] {
        let source = tones(2, RATE, samples);
        let input = TempFile::new("input.raw");
        std::fs::write(&input.0, &source).unwrap();
        let encode = format!(
            "filesrc location={} ! rawaudioparse sample-rate={RATE} num-channels=2 ! lamemp3enc target=bitrate cbr=true bitrate=192",
            input.launch_path()
        );
        let decoded = TempFile::new("decoded.raw");
        let sink = format!("mpegaudiodec ! filesink location={}", decoded.launch_path());
        run(&format!("{encode} ! {sink}")).await;
        let check = |route: &str, extra_samples: usize| {
            let pcm = std::fs::read(&decoded.0).unwrap();
            let expected = source.len()..=source.len() + extra_samples * 4;
            assert!(expected.contains(&pcm.len()), "{route}: {}", pcm.len());
            let decibels = signal_to_noise_db(&source, &pcm);
            assert!(decibels > 20.0, "{route}: {decibels} dB");
        };
        check("straight to the decoder", 0);
        for (muxer, demuxer, extra_samples) in [
            ("xingmux", "mpegaudioparse", 0),
            ("matroskamux", "matroskademux name=d d.audio_0", 0),
            // an MP4 edit list counts whole milliseconds
            (
                "mp4mux",
                "qtdemux name=d d.audio_0",
                RATE.div_ceil(1000) as usize,
            ),
        ] {
            let muxed = TempFile::new("muxed");
            let path = muxed.launch_path();
            run(&format!("{encode} ! {muxer} ! filesink location={path}")).await;
            run(&format!("filesrc location={path} ! {demuxer} ! {sink}")).await;
            check(muxer, extra_samples);
        }
    }
}
