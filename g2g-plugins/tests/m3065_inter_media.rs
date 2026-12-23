// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use core::future::{ready, Future, Ready};
use core::pin::pin;
use core::sync::atomic::{AtomicU64, Ordering};
use core::task::{Context, Poll, Waker};
use std::sync::Arc;

use g2g_core::frame::Frame;
use g2g_core::runtime::{parse_launch, run_graph, SourceLoop};
use g2g_core::{
    AsyncClock, AsyncElement, AudioFormat, Caps, ChannelLayout, ClockSync, Dim, DynAsyncClock,
    FrameTiming, G2gError, OutputSink, PipelineClock, PipelinePacket, PropValue, PushOutcome, Rate,
    RawVideoFormat, TextFormat,
};
use g2g_plugins::appsink::register_appsink_pull;
use g2g_plugins::clock::WallClock;
use g2g_plugins::intermedia::{
    InterAudioSink, InterAudioSrc, InterSubSink, InterSubSrc, InterVideoSink, InterVideoSrc,
};
use g2g_plugins::registry::default_registry;

const MS: u64 = 1_000_000;

// each sleep ends at once, on the deadline
#[derive(Debug, Default)]
struct VirtualClock(AtomicU64);

impl PipelineClock for VirtualClock {
    fn now_ns(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    fn as_ticker(&self) -> Option<&dyn DynAsyncClock> {
        Some(self)
    }
}

impl AsyncClock for VirtualClock {
    type SleepFuture<'a> = Ready<()>;

    fn sleep_until_ns(&self, deadline_ns: u64) -> Ready<()> {
        self.0.fetch_max(deadline_ns, Ordering::AcqRel);
        ready(())
    }
}

// records what the source sends, and runs `after_tick` with the ticks sent so far
struct TickSink<F> {
    packets: Vec<PipelinePacket>,
    ticks: usize,
    after_tick: F,
}

impl<F: FnMut(usize) + Send> OutputSink for TickSink<F> {
    fn poll_push(
        &mut self,
        _cx: &mut Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        let packet = packet_slot.take().expect("poll_push without a packet");
        let is_tick = matches!(
            packet,
            PipelinePacket::DataFrame(_) | PipelinePacket::Gap { .. }
        );
        self.packets.push(packet);
        if is_tick {
            self.ticks += 1;
            (self.after_tick)(self.ticks);
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

async fn run_source(
    mut source: impl SourceLoop,
    caps: &Caps,
    channel: &str,
    num_buffers: i64,
    after_tick: impl FnMut(usize) + Send,
) -> Vec<PipelinePacket> {
    source
        .set_property("channel", PropValue::Str(channel.into()))
        .unwrap();
    source
        .set_property("num-buffers", PropValue::Int(num_buffers))
        .unwrap();
    source.set_clock_sync(ClockSync::new(Arc::new(VirtualClock::default()), 0));
    source.configure_pipeline(caps).unwrap();
    let mut out = TickSink {
        packets: Vec::new(),
        ticks: 0,
        after_tick,
    };
    source.run(&mut out).await.unwrap();
    out.packets
}

// a sink without a clock presents on arrival, so it never waits
fn send(sink: &mut impl AsyncElement, packet: PipelinePacket) {
    let mut out = TickSink {
        packets: Vec::new(),
        ticks: 0,
        after_tick: |_| {},
    };
    let mut sent = pin!(sink.process(packet, &mut out));
    let polled = sent.as_mut().poll(&mut Context::from_waker(Waker::noop()));
    assert_eq!(polled, Poll::Ready(Ok(())));
}

fn send_bytes(sink: &mut impl AsyncElement, bytes: Vec<u8>, duration_ns: u64) {
    let timing = FrameTiming {
        duration_ns,
        ..FrameTiming::default()
    };
    let frame = Frame::from_system_bytes(bytes, timing, 0);
    send(sink, PipelinePacket::DataFrame(frame));
}

fn on_channel<S: AsyncElement>(mut sink: S, channel: &str) -> S {
    sink.set_property("channel", PropValue::Str(channel.into()))
        .unwrap();
    sink
}

fn frames(packets: &[PipelinePacket]) -> Vec<&Frame> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

fn bytes(frame: &Frame) -> &[u8] {
    frame.domain.as_system_slice().unwrap()
}

fn raw_video(format: RawVideoFormat, width: u32, height: u32, fps: u32) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Fixed(fps << 16),
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::SQUARE,
    }
}

#[tokio::test]
async fn video_is_black_then_the_sinks_picture_then_black_after_the_timeout() {
    const CHANNEL: &str = "m3065_video";
    const PICTURE: [u8; 16] = [0x40; 16];
    const BLACK: [u8; 16] = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];
    let mut source = InterVideoSrc::new();
    source
        .set_property("timeout", PropValue::Uint(300 * MS))
        .unwrap();
    let mut sink = on_channel(InterVideoSink::new(), CHANNEL);
    let mut other_media = on_channel(InterSubSink::new(), CHANNEL);
    other_media
        .configure_pipeline(&Caps::Text {
            format: TextFormat::Utf8,
        })
        .unwrap();
    // the source keeps its own 10 fps
    let packets = run_source(
        source,
        &raw_video(RawVideoFormat::I420, 4, 4, 10),
        CHANNEL,
        9,
        |ticks| match ticks {
            2 => {
                let caps = raw_video(RawVideoFormat::Rgba8, 2, 2, 25);
                sink.configure_pipeline(&caps).unwrap();
                send_bytes(&mut sink, vec![0; 16], 0);
                send_bytes(&mut sink, PICTURE.to_vec(), 0);
            }
            4 => send(&mut sink, PipelinePacket::Eos),
            _ => {}
        },
    )
    .await;

    let changes: Vec<usize> = packets
        .iter()
        .enumerate()
        .filter(|(_, packet)| {
            let caps = raw_video(RawVideoFormat::Rgba8, 2, 2, 10);
            matches!(packet, PipelinePacket::CapsChanged(changed) if *changed == caps)
        })
        .map(|(index, _)| index)
        .collect();
    assert_eq!(changes, [2], "the caps follow the sink's once");
    let frames = frames(&packets);
    let times: Vec<u64> = frames.iter().map(|frame| frame.timing.pts_ns).collect();
    let expected: Vec<u64> = (0..9).map(|tick| tick * 100 * MS).collect();
    assert_eq!(times, expected);
    let i420_black = [[16; 16].as_slice(), &[128; 8]].concat();
    assert_eq!(bytes(frames[0]), i420_black);
    assert_eq!(bytes(frames[1]), i420_black);
    for repeated in &frames[2..6] {
        assert_eq!(bytes(repeated), PICTURE);
    }
    for after_timeout in &frames[6..] {
        assert_eq!(bytes(after_timeout), BLACK);
    }
}

#[tokio::test]
async fn a_source_that_starts_late_shows_the_last_picture_at_once() {
    const CHANNEL: &str = "m3065_late";
    let caps = raw_video(RawVideoFormat::Gray8, 2, 2, 10);
    let mut sink = on_channel(InterVideoSink::new(), CHANNEL);
    sink.configure_pipeline(&caps).unwrap();
    send_bytes(&mut sink, vec![9; 4], 0);
    let packets = run_source(InterVideoSrc::new(), &caps, CHANNEL, 1, |_| {}).await;
    assert_eq!(bytes(frames(&packets)[0]), [9; 4]);
}

#[tokio::test]
async fn audio_the_sink_has_not_delivered_is_silence() {
    const CHANNEL: &str = "m3065_audio";
    // 25 ms and 1 s of 8-bit mono at 8 kHz
    const PERIOD: usize = 200;
    const BUFFER: usize = 8_000;
    let caps = Caps::Audio {
        format: AudioFormat::PcmU8,
        channels: 1,
        sample_rate: 8_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    };
    let mut sink = on_channel(InterAudioSink::new(), CHANNEL);
    let packets = run_source(
        InterAudioSrc::new(),
        &caps,
        CHANNEL,
        5,
        |ticks| match ticks {
            1 => {
                sink.configure_pipeline(&caps).unwrap();
                send_bytes(&mut sink, vec![1; PERIOD / 4], 0);
            }
            3 => {
                send_bytes(&mut sink, vec![2; PERIOD], 0);
                send_bytes(&mut sink, vec![3; BUFFER], 0);
            }
            _ => {}
        },
    )
    .await;
    let frames = frames(&packets);
    let silence = [0x80; PERIOD];
    assert_eq!(bytes(frames[0]), silence);
    let late = [&silence[PERIOD / 4..], &[1; PERIOD / 4]].concat();
    assert_eq!(bytes(frames[1]), late);
    assert_eq!(bytes(frames[2]), silence);
    assert_eq!(
        bytes(frames[3]),
        [3; PERIOD],
        "audio past buffer-time drops the oldest period"
    );
    let times: Vec<u64> = frames.iter().map(|frame| frame.timing.pts_ns).collect();
    assert_eq!(times, [0, 25 * MS, 50 * MS, 75 * MS, 100 * MS]);
}

#[tokio::test]
async fn cues_take_the_sources_time_and_the_rest_is_a_gap() {
    const CHANNEL: &str = "m3065_text";
    const TICK_NS: u64 = 20 * MS;
    let caps = Caps::Text {
        format: TextFormat::Utf8,
    };
    let mut sink = on_channel(InterSubSink::new(), CHANNEL);
    sink.configure_pipeline(&caps).unwrap();
    let packets = run_source(InterSubSrc::new(), &caps, CHANNEL, 2, |ticks| {
        if ticks == 2 {
            send_bytes(&mut sink, b"one".to_vec(), 700 * MS);
            send_bytes(&mut sink, b"two".to_vec(), 900 * MS);
        }
    })
    .await;
    let gaps: Vec<u64> = packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::Gap { pts_ns, .. } => Some(*pts_ns),
            _ => None,
        })
        .collect();
    assert_eq!(gaps, [0, TICK_NS]);
    let cues: Vec<_> = frames(&packets)
        .into_iter()
        .map(|cue| (bytes(cue), cue.timing.pts_ns, cue.timing.duration_ns))
        .collect();
    assert_eq!(
        cues,
        [
            (b"one".as_slice(), 2 * TICK_NS, 700 * MS),
            (b"two", 2 * TICK_NS, 900 * MS)
        ]
    );
}

#[tokio::test]
async fn two_launch_lines_are_joined_by_their_channel() {
    let received = register_appsink_pull("m3065_launch");
    let run = |line: &str| {
        let graph = parse_launch(&default_registry(), line).unwrap();
        async { run_graph(graph, &WallClock::new(), 4).await.unwrap() }
    };
    let consumer = run("intervideosrc channel=m3065_launch num-buffers=30 \
         ! video/x-raw,format=GRAY8,width=8,height=8,framerate=100/1 ! appsink channel=m3065_launch");
    let producer = async {
        tokio::time::sleep(core::time::Duration::from_millis(100)).await;
        run("videotestsrc pattern=smpte num-buffers=5 \
             ! video/x-raw,format=GRAY8,width=8,height=8,framerate=50/1 \
             ! intervideosink channel=m3065_launch")
        .await
    };
    let collected = async {
        let mut first_pixels = Vec::new();
        while let Some(frame) = received.pull().await {
            first_pixels.push(bytes(&frame)[0]);
        }
        first_pixels
    };
    let (_, _, first_pixels) = tokio::join!(consumer, producer, collected);
    assert_eq!(first_pixels.len(), 30);
    const BLACK: u8 = 16;
    assert_eq!(first_pixels[0], BLACK, "black until the sink starts");
    assert_ne!(first_pixels[29], BLACK, "the last picture is repeated");
}
