// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::{
    AsyncElement, AudioFormat, Bus, BusMessage, Caps, ChannelLayout, Frame, FrameTiming,
    PipelinePacket, Segment,
};
use g2g_plugins::aacparse::AacParse;
use g2g_plugins::ac3parse::Ac3Parse;
use g2g_plugins::dcaparse::DcaParse;
use g2g_plugins::mpegaudioparse::MpegAudioParse;
use g2g_plugins::typefind::elementary_audio_caps;

fn frames(packets: &[PipelinePacket]) -> usize {
    packets
        .iter()
        .filter(|packet| matches!(packet, PipelinePacket::DataFrame(_)))
        .count()
}

async fn assert_held_frame_precedes_segment(
    mut parser: impl AsyncElement,
    format: AudioFormat,
    fixture: &str,
) {
    let path = format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(path).unwrap();
    parser
        .configure_pipeline(&Caps::Audio {
            format,
            channels: 0,
            sample_rate: 0,
            channel_layout: ChannelLayout::UNSPECIFIED,
        })
        .unwrap();
    let mut sink = CollectSink::default();
    let frame = Frame::from_system_bytes(bytes, FrameTiming::default(), 0);
    parser
        .process(PipelinePacket::DataFrame(frame), &mut sink)
        .await
        .unwrap();
    let before = frames(&sink.packets);
    parser
        .process(PipelinePacket::Segment(Segment::new()), &mut sink)
        .await
        .unwrap();
    assert!(
        matches!(sink.packets.last(), Some(PipelinePacket::Segment(_))),
        "{fixture}: the segment comes last"
    );
    assert_eq!(
        frames(&sink.packets),
        before + 1,
        "{fixture}: the last frame goes out ahead of the segment"
    );
}

#[tokio::test]
async fn audio_parsers_finish_the_held_frame_before_a_new_segment() {
    assert_held_frame_precedes_segment(AacParse::new(), AudioFormat::Aac, "aac_stereo_44100.adts")
        .await;
    assert_held_frame_precedes_segment(Ac3Parse::new(), AudioFormat::Ac3, "ac3_stereo_48000.ac3")
        .await;
    assert_held_frame_precedes_segment(Ac3Parse::new(), AudioFormat::Eac3, "eac3_5_1_48000.eac3")
        .await;
    assert_held_frame_precedes_segment(DcaParse::new(), AudioFormat::Dts, "dts_stereo_48000.dts")
        .await;
    assert_held_frame_precedes_segment(
        MpegAudioParse::new(),
        AudioFormat::Mp3,
        "mp3_stereo_44100_id3v2.mp3",
    )
    .await;
}

#[tokio::test]
async fn a_segment_ahead_of_the_first_byte_keeps_the_id3_tags() {
    let fixture = "mp3_stereo_44100_id3v2.mp3";
    let path = format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(path).unwrap();
    let (bus, handle) = Bus::new(4);
    let mut parser = MpegAudioParse::new().with_bus(handle);
    parser
        .configure_pipeline(&elementary_audio_caps(AudioFormat::Mp3))
        .unwrap();
    let mut sink = CollectSink::default();
    for packet in [
        PipelinePacket::Segment(Segment::new()),
        PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, FrameTiming::default(), 0)),
    ] {
        parser.process(packet, &mut sink).await.unwrap();
    }
    assert!(matches!(bus.try_recv(), Some(BusMessage::Tag { .. })));
}
