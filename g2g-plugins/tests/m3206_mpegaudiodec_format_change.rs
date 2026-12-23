// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "mpeg-audio-decode"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/raw_convert.rs"]
mod raw_convert;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::{AsyncElement, AudioFormat, ByteStreamEncoding, Caps, PipelinePacket};
use g2g_plugins::avidemux::{AviDemux, AviStreamSelect};
use g2g_plugins::mpegaudioparse::MpegAudioParse;
use g2g_plugins::symphoniadec::MpegAudioDec;
use g2g_plugins::typefind::elementary_audio_caps;
use raw_convert::read_fixture;

const STEREO_44100: &str = "mp3_stereo_44100_id3v2.mp3";
const MONO_44100: &str = "mp3_mono_44100_id3v1.mp3";
const MONO_48000_IN_AVI: &str = "av_seek_h264_mp3.avi";

async fn mp3_packets(
    mut splitter: impl AsyncElement,
    caps: &Caps,
    fixture: &str,
) -> Vec<PipelinePacket> {
    splitter.configure_pipeline(caps).expect("configure");
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut splitter, &read_fixture(fixture), &mut sink).await;
    sink.packets
        .into_iter()
        .filter(|packet| {
            matches!(
                packet,
                PipelinePacket::DataFrame(_) | PipelinePacket::CapsChanged(_)
            )
        })
        .collect()
}

async fn parsed(fixture: &str) -> Vec<PipelinePacket> {
    let caps = elementary_audio_caps(AudioFormat::Mp3);
    mp3_packets(MpegAudioParse::new(), &caps, fixture).await
}

async fn mono_48000() -> Vec<PipelinePacket> {
    let demuxer = AviDemux::new().with_stream(AviStreamSelect::AudioNamed(AudioFormat::Mp3));
    let caps = Caps::ByteStream {
        encoding: ByteStreamEncoding::Avi,
    };
    mp3_packets(demuxer, &caps, MONO_48000_IN_AVI).await
}

#[derive(Debug, PartialEq)]
struct Sound {
    channels: u8,
    sample_rate: u32,
    pcm: Vec<u8>,
}

// what comes out, cut at each new layout
async fn decode(packets: Vec<PipelinePacket>) -> Vec<Sound> {
    let mut decoder = MpegAudioDec::new();
    decoder
        .configure_pipeline(&elementary_audio_caps(AudioFormat::Mp3))
        .expect("configure");
    let mut sink = CollectSink::default();
    for packet in packets {
        decoder.process(packet, &mut sink).await.expect("decode");
    }
    let mut sounds: Vec<Sound> = Vec::new();
    for packet in &sink.packets {
        match packet {
            PipelinePacket::CapsChanged(Caps::Audio {
                channels,
                sample_rate,
                ..
            }) => sounds.push(Sound {
                channels: *channels,
                sample_rate: *sample_rate,
                pcm: Vec::new(),
            }),
            PipelinePacket::DataFrame(frame) => {
                let bytes = frame.domain.as_system_slice().expect("system memory");
                let sound = sounds.last_mut().expect("caps come first");
                sound.pcm.extend_from_slice(bytes);
            }
            _ => {}
        }
    }
    sounds
}

#[tokio::test]
async fn new_channels_and_a_new_rate_decode_as_a_stream_of_their_own() {
    let mut expected = Vec::new();
    let mut joined = Vec::new();
    for (channels, sample_rate, packets) in [
        (
            2,
            44_100,
            [parsed(STEREO_44100).await, parsed(STEREO_44100).await],
        ),
        (
            1,
            44_100,
            [parsed(MONO_44100).await, parsed(MONO_44100).await],
        ),
        (1, 48_000, [mono_48000().await, mono_48000().await]),
    ] {
        let [alone, in_sequence] = packets;
        let sounds = decode(alone).await;
        assert_eq!(sounds.len(), 1);
        assert_eq!(
            (sounds[0].channels, sounds[0].sample_rate),
            (channels, sample_rate)
        );
        assert!(sounds[0].pcm.iter().any(|&byte| byte != 0));
        expected.extend(sounds);
        joined.extend(in_sequence);
    }
    assert!(decode(joined).await == expected);
}
