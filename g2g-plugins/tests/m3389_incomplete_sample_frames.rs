// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/registered_elements.rs"]
mod registered_elements;

use collect_sink::CollectSink;
use g2g_core::element::DynAsyncElement;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AudioFormat, MultiInputElement, PropValue};
use g2g_plugins::audiointerleave::AudioInterleave;
use g2g_plugins::registry::default_registry;
use registered_elements::audio_caps;

const RATE: u32 = 48_000;
const CHANNELS: u8 = 2;
const BYTES_PER_FRAME: usize = 4;
const FRAMES: usize = 1_920;

fn samples() -> Vec<u8> {
    (0..(FRAMES * usize::from(CHANNELS)) as i16)
        .flat_map(i16::to_le_bytes)
        .collect()
}

fn payload(sink: &CollectSink) -> Vec<u8> {
    let payloads = sink.packets.iter().filter_map(|packet| match packet {
        PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
        _ => None,
    });
    payloads.flatten().copied().collect()
}

fn push(element: &mut dyn DynAsyncElement, sink: &mut CollectSink, packet: PipelinePacket) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    runtime.block_on(element.process(packet, sink)).unwrap();
}

fn output(name: &str, buffers: &[Vec<u8>]) -> Vec<u8> {
    output_with(name, &[], buffers)
}

fn output_with(name: &str, properties: &[(&str, PropValue)], buffers: &[Vec<u8>]) -> Vec<u8> {
    let mut element = default_registry().make_element(name).expect("registered");
    for (property, value) in properties {
        element.set_property(property, value.clone()).unwrap();
    }
    let caps = audio_caps(AudioFormat::PcmS16Le, CHANNELS, RATE);
    element.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    let mut frames_sent = 0;
    for (sequence, buffer) in buffers.iter().enumerate() {
        let frame = Frame::from_system_bytes(
            buffer.clone(),
            FrameTiming {
                pts_ns: frames_sent * 1_000_000_000 / u64::from(RATE),
                ..FrameTiming::default()
            },
            sequence as u64,
        );
        frames_sent += (buffer.len() / BYTES_PER_FRAME) as u64;
        push(
            element.as_mut(),
            &mut sink,
            PipelinePacket::DataFrame(frame),
        );
    }
    push(element.as_mut(), &mut sink, PipelinePacket::Eos);
    payload(&sink)
}

#[test]
fn an_incomplete_last_frame_of_a_buffer_is_dropped() {
    let whole: Vec<Vec<u8>> = samples().chunks(960).map(<[u8]>::to_vec).collect();
    for extra in 1..BYTES_PER_FRAME {
        let ragged: Vec<Vec<u8>> = whole
            .iter()
            .map(|buffer| [buffer.as_slice(), &[0x55; BYTES_PER_FRAME][..extra]].concat())
            .collect();
        for name in ["audiobuffersplit", "audioreverse"] {
            assert_eq!(output(name, &ragged), output(name, &whole), "{name}");
        }
        #[cfg(feature = "ffmpeg")]
        assert_eq!(output("avenc_aac", &ragged), output("avenc_aac", &whole));
    }
}

#[test]
fn a_sample_split_between_two_buffers_is_whole_in_the_file() {
    let whole = samples();
    for name in ["aiffmux", "avmux_au", "wavenc"] {
        let file = output(name, std::slice::from_ref(&whole));
        for length in [961, 962, 963] {
            let split: Vec<Vec<u8>> = whole.chunks(length).map(<[u8]>::to_vec).collect();
            assert!(
                output(name, &split) == file,
                "{name} in {length} byte buffers"
            );
        }
    }
}

#[test]
fn a_flush_drops_the_sample_that_was_not_finished() {
    let whole = samples();
    let mut element = default_registry().make_element("avmux_au").unwrap();
    let caps = audio_caps(AudioFormat::PcmS16Le, CHANNELS, RATE);
    element.configure_pipeline(&caps).unwrap();
    let data = |bytes: &[u8]| {
        PipelinePacket::DataFrame(Frame::from_system_bytes(
            bytes.to_vec(),
            FrameTiming::default(),
            0,
        ))
    };
    let mut sink = CollectSink::default();
    for packet in [data(&[0x55]), PipelinePacket::Flush, data(&whole)] {
        push(element.as_mut(), &mut sink, packet);
    }
    assert_eq!(payload(&sink), output("avmux_au", &[whole]));
}

#[tokio::test]
async fn audiointerleave_drops_an_incomplete_last_sample() {
    let mut element = AudioInterleave::new(1);
    let caps = audio_caps(AudioFormat::PcmS16Le, 1, RATE);
    element.configure_pipeline(0, &caps).unwrap();
    let whole = samples();
    let ragged = [whole.as_slice(), &[0x55]].concat();
    let mut sink = CollectSink::default();
    let frame = Frame::from_system_bytes(ragged, FrameTiming::default(), 0);
    for packet in [PipelinePacket::DataFrame(frame), PipelinePacket::Eos] {
        element.process(0, packet, &mut sink).await.unwrap();
    }
    assert_eq!(payload(&sink), whole);
}

#[test]
fn audio_elements_drop_an_incomplete_last_frame_and_go_on() {
    let whole: Vec<Vec<u8>> = samples().chunks(960).map(<[u8]>::to_vec).collect();
    let ragged: Vec<Vec<u8>> = whole
        .iter()
        .map(|buffer| [buffer.as_slice(), &[0x55; 3]].concat())
        .collect();
    for (name, property, value) in [
        ("audioresample", "samplerate", PropValue::Uint(44_100)),
        ("audioconvert", "channels", PropValue::Uint(1)),
        ("audiorate", "tolerance", PropValue::Uint(0)),
        ("scaletempo", "stride", PropValue::Uint(30)),
    ] {
        let set = [(property, value)];
        let expected = output_with(name, &set, &whole);
        assert_eq!(output_with(name, &set, &ragged), expected, "{name}");
    }
}
