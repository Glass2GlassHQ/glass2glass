// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-aac"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/runner_order.rs"]
mod runner_order;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::{Frame, PipelinePacket};
use g2g_core::{AsyncElement, AudioFormat, Segment};
use g2g_plugins::aacparse::AacParse;
use g2g_plugins::mfaacdecode::MfAacDecode;
use g2g_plugins::typefind::elementary_audio_caps;
use runner_order::RunnerOrder;

const ADTS: &[u8] = include_bytes!("fixtures/aac_stereo_44100_adts.aac");
// ffmpeg's decode of ADTS
const REFERENCE_PCM: &[u8] = include_bytes!("fixtures/aac_stereo_44100_adts.aac.s16le");
const CHANNELS: usize = 2;
const SAMPLES_PER_ACCESS_UNIT: usize = 1_024;
// AAC-LC, 44100 Hz, stereo
const AUDIO_SPECIFIC_CONFIG: [u8; 2] = [0x12, 0x10];
const DECODER_DIFFERENCE: i32 = 2;
const FIRST_START_NS: u64 = 10_000_000_000;
const SECOND_START_NS: u64 = 5_000_000_000;

async fn access_units() -> Vec<Frame> {
    let mut parser = AacParse::new();
    parser
        .configure_pipeline(&elementary_audio_caps(AudioFormat::Aac))
        .expect("configure the parser");
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut parser, ADTS, &mut sink).await;
    frames(sink.packets)
}

fn frames(packets: Vec<PipelinePacket>) -> Vec<Frame> {
    packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

fn at(access_units: &[Frame], start_ns: u64) -> Vec<PipelinePacket> {
    let segment = PipelinePacket::Segment(Segment {
        start: start_ns,
        base: start_ns,
        ..Segment::new()
    });
    let mut packets = vec![segment];
    packets.extend(access_units.iter().map(|access_unit| {
        let mut frame = access_unit.share();
        frame.timing.pts_ns += start_ns;
        PipelinePacket::DataFrame(frame)
    }));
    packets
}

fn samples(pcm: &[u8]) -> Vec<i32> {
    pcm.as_chunks::<2>()
        .0
        .iter()
        .map(|&bytes| i32::from(i16::from_le_bytes(bytes)))
        .collect()
}

fn mean_difference(decoded: &[i32], reference: &[i32]) -> i32 {
    let total: i32 = decoded
        .iter()
        .zip(reference)
        .map(|(decoded, reference)| (decoded - reference).abs())
        .sum();
    total / decoded.len() as i32
}

fn pts(frames: &[Frame], by_ns: u64) -> Vec<u64> {
    frames
        .iter()
        .map(|frame| frame.timing.pts_ns + by_ns)
        .collect()
}

// every access unit's samples at its own pts
fn assert_decodes(frames: &[Frame], access_units: &[Frame], start_ns: u64) {
    assert_eq!(pts(frames, 0), pts(access_units, start_ns));
    let reference = samples(REFERENCE_PCM);
    // the first access unit has no earlier one to overlap with
    for (frame, reference) in frames
        .iter()
        .zip(
            reference
                .as_chunks::<{ SAMPLES_PER_ACCESS_UNIT * CHANNELS }>()
                .0,
        )
        .skip(1)
    {
        let decoded = samples(frame.domain.as_system_slice().expect("system"));
        assert_eq!(decoded.len(), reference.len());
        assert!(mean_difference(&decoded, reference) <= DECODER_DIFFERENCE);
    }
}

#[tokio::test]
async fn pcm_keeps_the_timestamps_of_its_access_units_on_each_side_of_a_segment() {
    let access_units = access_units().await;
    let mut decoder = RunnerOrder::new(MfAacDecode::new());
    decoder
        .configure_pipeline(&elementary_audio_caps(AudioFormat::Aac))
        .expect("configure the decoder");
    let packets = at(&access_units, FIRST_START_NS)
        .into_iter()
        .chain(at(&access_units, SECOND_START_NS))
        .chain([PipelinePacket::Eos]);
    let mut sink = CollectSink::default();
    for packet in packets {
        decoder.process(packet, &mut sink).await.expect("process");
    }
    let changed_at = sink
        .packets
        .iter()
        .rposition(|packet| matches!(packet, PipelinePacket::Segment(_)))
        .expect("the second segment");
    let second = frames(sink.packets.split_off(changed_at));
    let first = frames(sink.packets);
    assert_decodes(&first, &access_units, FIRST_START_NS);
    assert_decodes(&second, &access_units, SECOND_START_NS);
}

#[tokio::test]
async fn new_input_caps_mid_stream_lose_no_access_unit() {
    let access_units = access_units().await;
    let caps = elementary_audio_caps(AudioFormat::Aac);
    let mut decoder = MfAacDecode::new().with_audio_specific_config(AUDIO_SPECIFIC_CONFIG);
    decoder
        .configure_pipeline(&caps)
        .expect("configure the decoder");
    let mut packets = at(&access_units, FIRST_START_NS);
    let last_half = packets.split_off(packets.len() / 2);
    let mut sink = CollectSink::default();
    for packet in packets {
        decoder.process(packet, &mut sink).await.expect("process");
    }
    decoder.configure_pipeline(&caps).expect("configure again");
    let rest = [PipelinePacket::CapsChanged(caps)]
        .into_iter()
        .chain(last_half)
        .chain([PipelinePacket::Eos]);
    for packet in rest {
        decoder.process(packet, &mut sink).await.expect("process");
    }
    assert_decodes(&frames(sink.packets), &access_units, FIRST_START_NS);
}

#[tokio::test]
async fn a_damaged_access_unit_shifts_no_timestamp() {
    let access_units = access_units().await;
    let mut decoder = MfAacDecode::new();
    decoder
        .configure_pipeline(&elementary_audio_caps(AudioFormat::Aac))
        .expect("configure the decoder");
    let middle = &access_units[access_units.len() / 2];
    let mut packets = at(&access_units, FIRST_START_NS);
    let damaged = packets
        .iter_mut()
        .find_map(|packet| match packet {
            PipelinePacket::DataFrame(frame)
                if frame.timing.pts_ns == middle.timing.pts_ns + FIRST_START_NS =>
            {
                Some(frame)
            }
            _ => None,
        })
        .expect("the middle access unit");
    let bytes = middle.domain.as_system_slice().expect("system");
    *damaged = Frame::from_system_bytes(bytes[..bytes.len() / 2].to_vec(), damaged.timing, 0);
    packets.push(PipelinePacket::Eos);
    let mut sink = CollectSink::default();
    for packet in packets {
        decoder.process(packet, &mut sink).await.expect("process");
    }
    assert_eq!(
        pts(&frames(sink.packets), 0),
        pts(&access_units, FIRST_START_NS)
    );
}

#[tokio::test]
async fn a_flush_drops_the_held_access_unit_and_keeps_its_segment() {
    let access_units = access_units().await;
    let mut decoder = MfAacDecode::new();
    decoder
        .configure_pipeline(&elementary_audio_caps(AudioFormat::Aac))
        .expect("configure the decoder");
    let mut sink = CollectSink::default();
    let mut packets = at(&access_units, FIRST_START_NS);
    let resumed = at(&access_units, SECOND_START_NS);
    packets.push(PipelinePacket::Segment(Segment::new()));
    packets.push(PipelinePacket::Flush);
    packets.extend(resumed);
    packets.push(PipelinePacket::Eos);
    for packet in packets {
        decoder.process(packet, &mut sink).await.expect("process");
    }
    let flushed_at = sink
        .packets
        .iter()
        .position(|packet| matches!(packet, PipelinePacket::Flush))
        .expect("the flush");
    assert!(matches!(
        sink.packets[flushed_at - 1],
        PipelinePacket::Segment(segment) if segment == Segment::new()
    ));
    let resumed = frames(sink.packets.split_off(flushed_at));
    assert_decodes(&resumed, &access_units, SECOND_START_NS);
}
