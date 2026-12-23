// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-aac"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::PipelinePacket;
use g2g_core::{AsyncElement, AudioFormat, Caps};
use g2g_plugins::aacparse::AacParse;
use g2g_plugins::mfaacdecode::MfAacDecode;
use g2g_plugins::typefind::elementary_audio_caps;

const SAMPLES_PER_ACCESS_UNIT: usize = 1_024;
// how far Media Foundation's samples are from ffmpeg's, on average
const DECODER_DIFFERENCE: i32 = 2;

struct Stream {
    adts: &'static [u8],
    // ffmpeg's decode of `adts`
    reference_pcm: &'static [u8],
    channels: u8,
    sample_rate: u32,
}

const STREAMS: [Stream; 2] = [
    Stream {
        adts: include_bytes!("fixtures/aac_stereo_44100_adts.aac"),
        reference_pcm: include_bytes!("fixtures/aac_stereo_44100_adts.aac.s16le"),
        channels: 2,
        sample_rate: 44_100,
    },
    Stream {
        adts: include_bytes!("fixtures/aac_mono_48000_adts.aac"),
        reference_pcm: include_bytes!("fixtures/aac_mono_48000_adts.aac.s16le"),
        channels: 1,
        sample_rate: 48_000,
    },
];

fn samples(pcm: &[u8]) -> Vec<i32> {
    pcm.as_chunks::<2>()
        .0
        .iter()
        .map(|&bytes| i32::from(i16::from_le_bytes(bytes)))
        .collect()
}

#[tokio::test]
async fn a_new_adts_configuration_opens_a_new_decoder() {
    let caps = elementary_audio_caps(AudioFormat::Aac);
    let mut parser = AacParse::new();
    parser.configure_pipeline(&caps).expect("the parser");
    let mut parsed = CollectSink::default();
    let joined = STREAMS.map(|stream| stream.adts).concat();
    feed_in_chunks(&mut parser, &joined, &mut parsed).await;

    let mut decoder = MfAacDecode::new();
    decoder.configure_pipeline(&caps).expect("the decoder");
    let mut access_unit_times = Vec::new();
    let mut decoded = CollectSink::default();
    for packet in parsed.packets.into_iter().chain([PipelinePacket::Eos]) {
        if let PipelinePacket::DataFrame(frame) = &packet {
            access_unit_times.push(frame.timing.pts_ns);
        }
        decoder
            .process(packet, &mut decoded)
            .await
            .expect("process");
    }

    let mut times = Vec::new();
    let mut runs: Vec<(u8, u32, Vec<u8>)> = Vec::new();
    for packet in &decoded.packets {
        match packet {
            PipelinePacket::CapsChanged(Caps::Audio {
                channels,
                sample_rate,
                ..
            }) => runs.push((*channels, *sample_rate, Vec::new())),
            PipelinePacket::DataFrame(frame) => {
                times.push(frame.timing.pts_ns);
                let (_, _, pcm) = runs.last_mut().expect("caps come first");
                pcm.extend_from_slice(frame.domain.as_system_slice().expect("system"));
            }
            _ => {}
        }
    }
    assert_eq!(times, access_unit_times);
    assert_eq!(runs.len(), STREAMS.len());
    for ((channels, sample_rate, pcm), stream) in runs.iter().zip(&STREAMS) {
        assert_eq!(
            (*channels, *sample_rate),
            (stream.channels, stream.sample_rate)
        );
        assert_eq!(pcm.len(), stream.reference_pcm.len());
        // the first access unit has no earlier one to overlap with
        let first_unit = SAMPLES_PER_ACCESS_UNIT * usize::from(*channels);
        let difference: i32 = samples(pcm)
            .iter()
            .zip(&samples(stream.reference_pcm))
            .skip(first_unit)
            .map(|(decoded, reference)| (decoded - reference).abs())
            .sum();
        assert!(difference / (pcm.len() / 2) as i32 <= DECODER_DIFFERENCE);
    }
}
