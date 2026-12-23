// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2940: `flacenc` output decodes to its input bit for bit, natively and out of each muxer that takes FLAC.
#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/flac_decode.rs"]
mod flac_decode;
#[path = "common/runner_order.rs"]
mod runner_order;

use std::path::PathBuf;

use collect_sink::CollectSink;
use flac_decode::{decode_flac, pcm_digest, DecodedFlac};

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    AsyncElement, AudioFormat, Caps, ChannelLayout, Frame, FrameTiming, PipelineClock,
    PipelinePacket, PropValue,
};
use g2g_plugins::flacenc::FlacEnc;
use g2g_plugins::registry::default_registry;
use runner_order::RunnerOrder;

const COMMENT_BLOCK: u8 = 4;
const PADDING_BLOCK: u8 = 1;

#[derive(Debug, Clone, Copy)]
enum Signal {
    Tones,
    Noise,
    FullScaleSquare,
    Silence,
    // the low byte of every sample is zero
    PaddedTones,
}

const SIGNALS: [Signal; 5] = [
    Signal::Tones,
    Signal::Noise,
    Signal::FullScaleSquare,
    Signal::Silence,
    Signal::PaddedTones,
];

fn sample_bytes(format: AudioFormat) -> usize {
    format.bytes_per_sample().unwrap()
}

fn pcm(signal: Signal, format: AudioFormat, channels: u8, samples: usize) -> Vec<u8> {
    let bytes = sample_bytes(format);
    let full_scale = (1i64 << (bytes * 8 - 1)) - 1;
    let mut random = 0x2545_F491_4F6C_DD1Du64;
    let mut out = Vec::new();
    for index in 0..samples {
        for channel in 0..channels {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            let noise = random as i64 >> (64 - bytes * 8);
            let turn = index as f64 / 48_000.0 * std::f64::consts::TAU;
            let tones =
                (turn * 440.0).sin() * 0.5 + (turn * 97.0 * f64::from(channel + 1)).sin() * 0.3;
            let tones = (tones * full_scale as f64) as i64 + noise / 512;
            let value = match signal {
                Signal::Tones => tones,
                Signal::Noise => noise,
                Signal::FullScaleSquare if (index / 7 + usize::from(channel)).is_multiple_of(2) => {
                    full_scale
                }
                Signal::FullScaleSquare => -full_scale - 1,
                Signal::Silence => 0,
                Signal::PaddedTones => tones & !0xFF,
            };
            out.extend_from_slice(&value.to_le_bytes()[..bytes]);
        }
    }
    out
}

fn pcm_caps(format: AudioFormat, channels: u8, sample_rate: u32, layout: ChannelLayout) -> Caps {
    Caps::Audio {
        format,
        channels,
        sample_rate,
        channel_layout: layout,
    }
}

fn pcm_frame(bytes: &[u8], pts_ns: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes.to_vec(), timing, 0))
}

fn process(
    encoder: &mut RunnerOrder<FlacEnc>,
    packets: Vec<PipelinePacket>,
    sink: &mut CollectSink,
) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    for packet in packets {
        runtime.block_on(encoder.process(packet, sink)).unwrap();
    }
}

// what `filesink` has on disk after these packets
fn written_file(packets: &[PipelinePacket]) -> Vec<u8> {
    let mut file = Vec::new();
    for packet in packets {
        match packet {
            PipelinePacket::DataFrame(frame) => {
                file.extend_from_slice(frame.domain.as_system_slice().unwrap());
            }
            PipelinePacket::Overwrite { offset, frame } => {
                let bytes = frame.domain.as_system_slice().unwrap();
                file[*offset as usize..][..bytes.len()].copy_from_slice(bytes);
            }
            _ => {}
        }
    }
    file
}

fn encode(encoder: &mut RunnerOrder<FlacEnc>, caps: &Caps, pcm: &[u8]) -> DecodedFlac {
    encoder.configure_pipeline(caps).unwrap();
    // a length no sample or block size divides
    const READ_LEN: usize = 7001;
    let mut packets: Vec<_> = pcm
        .chunks(READ_LEN)
        .map(|chunk| pcm_frame(chunk, 0))
        .collect();
    packets.push(PipelinePacket::Eos);
    let mut sink = CollectSink::default();
    process(encoder, packets, &mut sink);
    decode_flac(&written_file(&sink.packets))
}

fn assert_lossless(decoded: &DecodedFlac, pcm: &[u8], frame_bytes: usize, what: &str) {
    assert!(decoded.pcm == pcm, "{what} decodes to other samples");
    assert_eq!(
        decoded.info.sample_count as usize,
        pcm.len() / frame_bytes,
        "{what}"
    );
    assert_eq!(decoded.info.pcm_digest, pcm_digest(pcm), "{what}");
}

#[test]
fn every_channel_count_depth_and_signal_is_lossless() {
    // two whole blocks and a short one
    const SAMPLES: usize = 4608 * 2 + 1001;
    for format in [AudioFormat::PcmS16Le, AudioFormat::PcmS24Le] {
        for channels in 1..=8 {
            for signal in SIGNALS {
                let pcm = pcm(signal, format, channels, SAMPLES);
                let caps = pcm_caps(format, channels, 48_000, ChannelLayout::UNSPECIFIED);
                let decoded = encode(&mut RunnerOrder::new(FlacEnc::new()), &caps, &pcm);
                let what = format!("{signal:?} {format:?} x{channels}");
                let frame_bytes = sample_bytes(format) * usize::from(channels);
                assert_lossless(&decoded, &pcm, frame_bytes, &what);
                assert_eq!(decoded.info.channels, usize::from(channels));
                assert_eq!(decoded.info.sample_rate, 48_000);
                assert_eq!(
                    decoded.info.bits_per_sample as usize,
                    sample_bytes(format) * 8
                );
            }
        }
    }
}

#[test]
fn every_quality_is_lossless_and_the_slow_ones_are_smaller() {
    const SAMPLES: usize = 48_000;
    let caps = pcm_caps(AudioFormat::PcmS16Le, 2, 96_000, ChannelLayout::UNSPECIFIED);
    let pcm = pcm(Signal::Tones, AudioFormat::PcmS16Le, 2, SAMPLES);
    let coded_len = |quality: usize| {
        let mut encoder = RunnerOrder::new(FlacEnc::new().with_quality(quality));
        encoder
            .set_property("streamable-subset", PropValue::Bool(false))
            .unwrap();
        encoder.configure_pipeline(&caps).unwrap();
        let mut sink = CollectSink::default();
        process(
            &mut encoder,
            vec![pcm_frame(&pcm, 0), PipelinePacket::Eos],
            &mut sink,
        );
        let file = written_file(&sink.packets);
        assert_lossless(&decode_flac(&file), &pcm, 4, &format!("quality {quality}"));
        file.len()
    };
    let lengths: Vec<usize> = (0..=9).map(coded_len).collect();
    assert!(lengths[5] < lengths[0], "{lengths:?}");
    assert!(lengths[8] <= lengths[5], "{lengths:?}");
    assert!(
        lengths[5] < pcm.len() * 3 / 4,
        "{lengths:?} of {}",
        pcm.len()
    );
}

#[test]
fn unusual_rates_and_block_sizes_are_lossless() {
    let sizes = [
        16, 17, 192, 255, 256, 300, 576, 4096, 4608, 5000, 16384, 65535,
    ];
    let rates = [
        1, 8000, 11_025, 12_345, 65_535, 176_400, 384_000, 655_350, 1_048_575,
    ];
    for (size, rate) in sizes
        .iter()
        .flat_map(|size| rates.map(|rate| (*size, rate)))
    {
        let mut encoder = RunnerOrder::new(FlacEnc::new());
        for (name, value) in [
            ("blocksize", PropValue::Uint(size)),
            ("streamable-subset", PropValue::Bool(false)),
            ("max-lpc-order", PropValue::Uint(32)),
            ("max-residual-partition-order", PropValue::Uint(15)),
            ("min-residual-partition-order", PropValue::Uint(0)),
        ] {
            encoder.set_property(name, value).unwrap();
        }
        let pcm = pcm(Signal::Tones, AudioFormat::PcmS16Le, 2, size as usize + 1);
        let caps = pcm_caps(AudioFormat::PcmS16Le, 2, rate, ChannelLayout::UNSPECIFIED);
        let decoded = encode(&mut encoder, &caps, &pcm);
        assert_lossless(&decoded, &pcm, 4, &format!("{size} at {rate} Hz"));
        assert_eq!(u64::from(decoded.info.block_size), size);
        assert_eq!(decoded.info.sample_rate, rate);
    }
}

#[test]
fn frame_numbers_past_one_byte_are_coded() {
    let mut encoder = RunnerOrder::new(FlacEnc::new());
    encoder
        .set_property("blocksize", PropValue::Uint(16))
        .unwrap();
    let pcm = pcm(Signal::Noise, AudioFormat::PcmS16Le, 1, 16 * 70_000);
    let caps = pcm_caps(AudioFormat::PcmS16Le, 1, 8000, ChannelLayout::UNSPECIFIED);
    let decoded = encode(&mut encoder, &caps, &pcm);
    assert_lossless(&decoded, &pcm, 2, "70000 frames");
}

#[test]
fn settings_outside_the_streamable_subset_are_refused() {
    let caps = |rate| pcm_caps(AudioFormat::PcmS16Le, 2, rate, ChannelLayout::UNSPECIFIED);
    assert!(FlacEnc::new().configure_pipeline(&caps(48_000)).is_ok());
    assert!(FlacEnc::new().configure_pipeline(&caps(655_351)).is_err());
    let mut insane = FlacEnc::new().with_quality(9);
    assert!(insane.configure_pipeline(&caps(48_000)).is_err());
    insane
        .set_property("streamable-subset", PropValue::Bool(false))
        .unwrap();
    assert!(insane.configure_pipeline(&caps(48_000)).is_ok());
}

#[test]
fn a_layout_other_than_the_default_is_named_in_the_comments() {
    let side_surround = ChannelLayout::from_mask(0x060F);
    let tag = b"WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x060F";
    let comment = |layout| {
        let pcm = pcm(Signal::Tones, AudioFormat::PcmS16Le, 6, 100);
        let caps = pcm_caps(AudioFormat::PcmS16Le, 6, 48_000, layout);
        let mut encoder = RunnerOrder::new(FlacEnc::new());
        encoder
            .set_property("padding", PropValue::Uint(50))
            .unwrap();
        let blocks = encode(&mut encoder, &caps, &pcm).blocks;
        assert_eq!(blocks[2], (PADDING_BLOCK, vec![0; 50]));
        assert_eq!(blocks[1].0, COMMENT_BLOCK);
        blocks[1].1.clone()
    };
    let has_tag = |body: Vec<u8>| body.windows(tag.len()).any(|window| window == tag);
    assert!(has_tag(comment(side_surround)));
    assert!(!has_tag(comment(ChannelLayout::SURROUND_5_1)));
    assert!(!has_tag(comment(ChannelLayout::UNSPECIFIED)));
}

#[test]
fn changed_caps_finish_the_stream_and_start_another() {
    let stereo = pcm(Signal::Tones, AudioFormat::PcmS16Le, 2, 5000);
    let mono = pcm(Signal::Tones, AudioFormat::PcmS24Le, 1, 6000);
    let mut encoder = RunnerOrder::new(FlacEnc::new());
    let mut sink = CollectSink::default();
    let stereo_caps = pcm_caps(AudioFormat::PcmS16Le, 2, 48_000, ChannelLayout::STEREO);
    encoder.configure_pipeline(&stereo_caps).unwrap();
    process(&mut encoder, vec![pcm_frame(&stereo, 1_000)], &mut sink);
    // the same caps again leave the stream running
    process(
        &mut encoder,
        vec![PipelinePacket::CapsChanged(stereo_caps)],
        &mut sink,
    );
    let before_change = sink.packets.len();
    let mono_caps = pcm_caps(AudioFormat::PcmS24Le, 1, 44_100, ChannelLayout::MONO);
    process(
        &mut encoder,
        vec![
            PipelinePacket::CapsChanged(mono_caps),
            pcm_frame(&mono, 9_000_000_000),
            PipelinePacket::Eos,
        ],
        &mut sink,
    );

    let second_caps = before_change
        + sink.packets[before_change..]
            .iter()
            .position(|packet| matches!(packet, PipelinePacket::CapsChanged(_)))
            .expect("the second stream announces its caps");
    let file = written_file(&sink.packets);
    let first_len = written_file(&sink.packets[..second_caps]).len();
    let first = decode_flac(&file[..first_len]);
    assert_lossless(&first, &stereo, 4, "the stereo stream");
    let second = decode_flac(&file[first_len..]);
    assert_lossless(&second, &mono, 3, "the mono stream");
    assert_eq!(second.info.sample_rate, 44_100);

    let pts: Vec<u64> = sink
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns),
            _ => None,
        })
        .collect();
    let second_block = |rate: u64| (4608 * 1_000_000_000 + rate / 2) / rate;
    assert_eq!(
        pts,
        [
            1_000,
            1_000,
            1_000 + second_block(48_000),
            9_000_000_000,
            9_000_000_000,
            9_000_000_000 + second_block(44_100)
        ]
    );
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn run(line: &str) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let graph =
            parse_launch(&default_registry(), line).unwrap_or_else(|e| panic!("{line}: {e}"));
        run_graph(graph, &ZeroClock, 4)
            .await
            .unwrap_or_else(|e| panic!("{line}: {e:?}"));
    });
}

#[test]
fn an_encoding_profile_that_names_flac_gets_flacenc() {
    let muxed = TempFile::new("profile.mka");
    let native = TempFile::new("profile.flac");
    run(&format!(
        "audiotestsrc num-buffers=20 ! encodebin profile=\"video/x-matroska:audio/x-flac\" ! filesink location={}",
        muxed.launch_path()
    ));
    run(&format!(
        "filesrc location={} ! matroskademux name=d d.audio_0 ! filesink location={}",
        muxed.launch_path(),
        native.launch_path()
    ));
    let decoded = decode_flac(&std::fs::read(&native.0).unwrap());
    assert!(!decoded.pcm.is_empty());
}

struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("g2g-m2940-{}-{name}", std::process::id())))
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

#[test]
fn each_muxer_that_takes_flac_gives_the_same_samples_back() {
    const CHANNELS: u8 = 6;
    let source = pcm(Signal::Tones, AudioFormat::PcmS24Le, CHANNELS, 30_000);
    let input = TempFile::new("input.raw");
    std::fs::write(&input.0, &source).unwrap();
    let encode = format!(
        "filesrc location={} ! rawaudioparse pcm-format=S24LE sample-rate=48000 num-channels={CHANNELS} ! flacenc",
        input.launch_path()
    );
    for (muxer, demuxer) in [
        ("", "flacparse"),
        ("matroskamux !", "matroskademux name=d d.audio_0"),
        ("oggmux !", "oggdemux stream=flac"),
        ("eflvmux !", "flvdemux name=d d.audio_0"),
    ] {
        let muxed = TempFile::new("muxed");
        let native = TempFile::new("native.flac");
        run(&format!(
            "{encode} ! {muxer} filesink location={}",
            muxed.launch_path()
        ));
        run(&format!(
            "filesrc location={} ! {demuxer} ! filesink location={}",
            muxed.launch_path(),
            native.launch_path()
        ));
        let decoded = decode_flac(&std::fs::read(&native.0).unwrap());
        assert!(decoded.pcm == source, "{demuxer} gives other samples");
        assert_eq!(decoded.info.channels, usize::from(CHANNELS));
        assert_eq!(decoded.info.bits_per_sample, 24);
        if muxer.is_empty() {
            assert_eq!(decoded.info.pcm_digest, pcm_digest(&source));
        }
    }
}
