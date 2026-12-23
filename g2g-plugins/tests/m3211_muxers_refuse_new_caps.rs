// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use std::sync::{Arc, Mutex};

use collect_sink::CollectSink;
use g2g_core::log::{short_type_name, LogLevel, LogRecord, LogSink};
use g2g_core::{
    AsyncElement, AudioFormat, Caps, ChannelLayout, Dim, Frame, FrameTiming, G2gError,
    PipelinePacket, Rate, VideoCodec,
};
use g2g_plugins::aiff::AiffMux;
use g2g_plugins::au::AuMux;
use g2g_plugins::avimux::AviMux;
use g2g_plugins::typefind::elementary_video_caps;
use g2g_plugins::wavenc::WavEnc;

const AVI_REASON: &str = "an AVI stream keeps the caps of its first frame";
const AIFF_REASON: &str = "an AIFF file has one format, channel count and rate";
const AU_REASON: &str = "an AU file has one format, channel count and rate";
const WAV_REASON: &str = "a WAV file has one format, channel count and rate";

#[derive(Debug)]
struct ErrorsOf {
    category: &'static str,
    messages: Arc<Mutex<Vec<String>>>,
}

impl LogSink for ErrorsOf {
    fn emit(&self, record: &LogRecord<'_>) {
        if record.level == LogLevel::Error && record.category == self.category {
            self.messages
                .lock()
                .expect("messages")
                .push(record.message.to_string());
        }
    }
}

fn pcm(channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

fn picture(codec: VideoCodec, new_width: u32, new_height: u32) -> Caps {
    let mut caps = elementary_video_caps(codec);
    if let Caps::CompressedVideo {
        width,
        height,
        framerate,
        ..
    } = &mut caps
    {
        *width = Dim::Fixed(new_width);
        *height = Dim::Fixed(new_height);
        *framerate = Rate::Fixed(25 << 16);
    }
    caps
}

async fn send_frame(muxer: &mut impl AsyncElement) {
    let frame = Frame::from_system_bytes(vec![0; 64], FrameTiming::default(), 0);
    muxer
        .process(
            PipelinePacket::DataFrame(frame),
            &mut CollectSink::default(),
        )
        .await
        .expect("process");
}

// `next` is taken ahead of the first frame and refused with `reason` behind it
async fn assert_refused<E: AsyncElement>(new: fn() -> E, first: Caps, next: Caps, reason: &str) {
    let mut before_first_frame = new();
    for caps in [&first, &next] {
        before_first_frame
            .configure_pipeline(caps)
            .expect("configure");
    }
    send_frame(&mut before_first_frame).await;

    let mut muxer = new();
    muxer.configure_pipeline(&first).expect("configure");
    send_frame(&mut muxer).await;
    muxer
        .configure_pipeline(&first)
        .expect("the same caps again");
    let messages = Arc::new(Mutex::new(Vec::new()));
    let sink = g2g_core::log::add_sink(Box::new(ErrorsOf {
        category: short_type_name::<E>(),
        messages: messages.clone(),
    }));
    let outcome = muxer.configure_pipeline(&next);
    g2g_core::log::remove_sink(sink);
    assert_eq!(outcome.err(), Some(G2gError::CapsMismatch));
    let messages = messages.lock().expect("messages");
    assert!(
        messages.iter().any(|message| message.contains(reason)),
        "{messages:?}"
    );
}

#[tokio::test]
async fn caps_the_header_does_not_describe_are_refused_with_the_reason() {
    for next in [pcm(2, 44_100), pcm(1, 48_000)] {
        assert_refused(AviMux::new, pcm(2, 48_000), next.clone(), AVI_REASON).await;
        assert_refused(AiffMux::new, pcm(2, 48_000), next.clone(), AIFF_REASON).await;
        assert_refused(AuMux::new, pcm(2, 48_000), next.clone(), AU_REASON).await;
        assert_refused(WavEnc::new, pcm(2, 48_000), next, WAV_REASON).await;
    }
    assert_refused(
        AviMux::new,
        picture(VideoCodec::Mjpeg, 320, 240),
        picture(VideoCodec::Mjpeg, 160, 120),
        AVI_REASON,
    )
    .await;
}

#[tokio::test]
async fn avimux_takes_a_new_h264_size_which_is_in_the_samples() {
    let mut muxer = AviMux::new();
    muxer
        .configure_pipeline(&picture(VideoCodec::H264, 320, 240))
        .expect("configure");
    send_frame(&mut muxer).await;
    muxer
        .configure_pipeline(&picture(VideoCodec::H264, 160, 120))
        .expect("a new size");
}
