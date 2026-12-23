// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/runner_order.rs"]
mod runner_order;

use std::future::{ready, Future, Ready};
use std::pin::Pin;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{run_muxer_sink, DynSourceLoop, SourceLoop};
use g2g_core::{
    AudioFormat, Caps, ChannelLayout, ConfigureOutcome, G2gError, MultiInputElement, OutputSink,
    PipelineClock,
};
use g2g_plugins::audiomixer::AudioMixer;
use g2g_plugins::audioresample::AudioResample;
use g2g_plugins::livesync::LiveSync;
use launch::launch;
use runner_order::RunnerOrder;

const RATE: u32 = 48_000;
const NS_PER_SECOND: u64 = 1_000_000_000;

fn s16(channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

fn pcm(pts_ns: u64, bytes: Vec<u8>) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

fn data_bytes(packets: &[PipelinePacket]) -> Vec<u8> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
            _ => None,
        })
        .flatten()
        .copied()
        .collect()
}

fn stamps(packets: &[PipelinePacket]) -> Vec<u64> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns),
            _ => None,
        })
        .collect()
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// mono buffers and then stereo ones, all at once
struct MonoThenStereo;

const CHANGE_BUFFERS: u64 = 3;
const CHANGE_SAMPLES: u64 = 960;

impl SourceLoop for MonoThenStereo {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(s16(1, RATE)))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let mut index = 0;
            for channels in [1, 2] {
                out.push(PipelinePacket::CapsChanged(s16(channels, RATE)))
                    .await?;
                for _ in 0..CHANGE_BUFFERS {
                    let duration_ns = CHANGE_SAMPLES * NS_PER_SECOND / u64::from(RATE);
                    let timing = FrameTiming {
                        pts_ns: index * duration_ns,
                        duration_ns,
                        ..FrameTiming::default()
                    };
                    let bytes = vec![0; CHANGE_SAMPLES as usize * 2 * usize::from(channels)];
                    let frame = Frame::from_system_bytes(bytes, timing, index);
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                    index += 1;
                }
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(index)
        })
    }
}

#[tokio::test]
async fn livesync_sends_the_buffers_it_holds_ahead_of_new_caps() {
    let mut source = MonoThenStereo;
    let sources: Vec<&mut dyn DynSourceLoop> = vec![&mut source];
    let mut sink = CollectSink::default();
    run_muxer_sink(
        sources,
        &mut LiveSync::new().with_sync(true),
        &mut sink,
        &ZeroClock,
        4usize,
    )
    .await
    .expect("runs");
    let mut announced = 1;
    let mut buffers = [0; 2];
    for packet in &sink.packets {
        match packet {
            PipelinePacket::CapsChanged(Caps::Audio { channels, .. }) => announced = *channels,
            PipelinePacket::DataFrame(frame) => {
                let bytes = frame.domain.as_system_slice().expect("system").len();
                assert_eq!(bytes, CHANGE_SAMPLES as usize * 2 * usize::from(announced));
                buffers[usize::from(announced) - 1] += 1;
            }
            _ => {}
        }
    }
    assert_eq!(buffers, [CHANGE_BUFFERS; 2]);
}

// a buffer of a second with no duration, as `tsdemux ! ffmpegaudiodec` sends it
fn second_of_mono(start_second: u64) -> PipelinePacket {
    pcm(start_second * NS_PER_SECOND, vec![1; RATE as usize * 2])
}

#[tokio::test]
async fn livesync_follows_a_seek_and_repeats_nothing_from_before_it() {
    let mut livesync = LiveSync::new();
    livesync
        .configure_pipeline(0, &s16(1, RATE))
        .expect("configure");
    let mut sink = CollectSink::default();
    for packet in [
        second_of_mono(10),
        PipelinePacket::Flush,
        PipelinePacket::Tick,
        second_of_mono(9),
    ] {
        livesync
            .handle(0, packet, 20 * NS_PER_SECOND, &mut sink)
            .await
            .expect("process");
    }
    assert_eq!(
        stamps(&sink.packets),
        [10 * NS_PER_SECOND, 9 * NS_PER_SECOND]
    );
}

#[tokio::test]
async fn livesync_fills_a_stall_of_audio_without_durations() {
    let mut livesync = LiveSync::new();
    livesync
        .configure_pipeline(0, &s16(1, RATE))
        .expect("configure");
    let mut sink = CollectSink::default();
    livesync
        .handle(0, second_of_mono(0), 0, &mut sink)
        .await
        .expect("process");
    livesync
        .handle(0, PipelinePacket::Tick, 2 * NS_PER_SECOND, &mut sink)
        .await
        .expect("tick");
    assert_eq!(stamps(&sink.packets)[..2], [0, NS_PER_SECOND]);
}

#[tokio::test]
async fn audiomixer_leaves_no_gap_for_a_timestamp_rounded_to_a_millisecond() {
    const SAMPLES: usize = 1_024;
    // AAC access units in matroska
    const STAMPS_MS: [u64; 6] = [0, 21, 43, 64, 85, 107];
    let mut mixer = AudioMixer::new(1, s16(1, RATE));
    let mut sink = CollectSink::default();
    for pts_ms in STAMPS_MS {
        let packet = pcm(pts_ms * 1_000_000, vec![1; SAMPLES * 2]);
        mixer.process(0, packet, &mut sink).await.expect("process");
    }
    let mixed = data_bytes(&sink.packets);
    assert_eq!(mixed.len(), STAMPS_MS.len() * SAMPLES * 2);
}

#[tokio::test]
async fn interleave_takes_mono_with_a_declared_speaker() {
    let source = "audiotestsrc num-buffers=3 ! audioconvert \
         ! audio/x-raw,format=S16LE,rate=48000,channels=1,channel-mask=(bitmask)0x4";
    let mono = launch(source).await.concat();
    let stereo = launch(&format!("{source} ! i. {source} ! i. interleave name=i"))
        .await
        .concat();
    assert!(!mono.is_empty());
    assert_eq!(stereo.len(), 2 * mono.len());
}

#[tokio::test]
async fn audioresample_sends_its_last_samples_at_a_rate_change() {
    const INPUT_SAMPLES: usize = 4_410;
    let mut sent = Vec::new();
    for changes_rate in [true, false] {
        let mut resample = RunnerOrder::new(AudioResample::new(RATE));
        let mut sink = CollectSink::default();
        resample
            .configure_pipeline(&s16(1, 44_100))
            .expect("configure");
        resample
            .process(pcm(0, vec![1; INPUT_SAMPLES * 2]), &mut sink)
            .await
            .expect("process");
        let end = if changes_rate {
            PipelinePacket::CapsChanged(s16(1, RATE))
        } else {
            PipelinePacket::Eos
        };
        resample.process(end, &mut sink).await.expect("process");
        sent.push(data_bytes(&sink.packets));
    }
    assert!(sent[0] == sent[1]);
}

#[cfg(feature = "opus")]
#[tokio::test]
async fn opusenc_finishes_its_last_packet_and_announces_new_caps() {
    use g2g_plugins::opusenc::OpusEnc;

    // a frame of 20 ms and half of one
    const SAMPLES: usize = 1_440;
    let mut encoder = RunnerOrder::new(OpusEnc::new());
    let mut sink = CollectSink::default();
    encoder
        .configure_pipeline(&s16(1, RATE))
        .expect("configure");
    for channels in [1, 2] {
        encoder
            .process(PipelinePacket::CapsChanged(s16(channels, RATE)), &mut sink)
            .await
            .expect("caps");
        let bytes = vec![0; SAMPLES * 2 * usize::from(channels)];
        encoder
            .process(pcm(0, bytes), &mut sink)
            .await
            .expect("process");
    }
    encoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("eos");
    let mut announced = 0;
    let mut packets = [0; 2];
    for packet in sink.packets {
        match packet {
            PipelinePacket::CapsChanged(Caps::Audio { channels, .. }) => announced = channels,
            PipelinePacket::DataFrame(_) => packets[usize::from(announced) - 1] += 1,
            _ => {}
        }
    }
    assert_eq!(packets, [2; 2]);
}
