// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M3329: a decoder skips a damaged unit and decodes on, and still fails for a format it does not take.
#![cfg(all(
    feature = "std",
    feature = "opus",
    feature = "vorbis",
    feature = "aac-decode",
    feature = "mpeg-audio-decode",
    feature = "mjpeg",
    feature = "mjpeg-encode"
))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/launch.rs"]
mod launch;

use collect_sink::CollectSink;
use g2g_core::{
    AsyncElement, AudioFormat, Caps, ChannelLayout, Frame, FrameTiming, G2gError, PipelinePacket,
    RawVideoFormat, VideoCodec, ANY_CHANNELS, ANY_SAMPLE_RATE,
};
use g2g_plugins::mjpegdec::MjpegDec;
use g2g_plugins::opusdec::OpusDec;
use g2g_plugins::symphoniadec::AacDec;
use launch::{fixture, launch, try_launch};

// each seed damages other units
const SEEDS: std::ops::RangeInclusive<u32> = 1..=6;

async fn decoded_len(source: &str, damage: &str, decoder: &str) -> usize {
    let line = format!("{source} ! {damage}{decoder}");
    let chunks = try_launch(&line).await.unwrap();
    chunks.iter().map(Vec::len).sum()
}

async fn assert_decodes_on(source: &str, probability: f64, intact_bytes: usize, decoder: &str) {
    let whole = decoded_len(source, "", decoder).await;
    assert!(whole > 0, "{decoder}");
    for seed in SEEDS {
        let damage =
            format!("breakmydata probability={probability} seed={seed} skip={intact_bytes} ! ");
        let damaged = decoded_len(source, &damage, decoder).await;
        assert!(
            damaged > whole / 4,
            "{decoder} seed {seed}: {damaged} of {whole} bytes"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn damaged_opus_packets_are_skipped() {
    const OPUS_HEAD_LEN: usize = 19;
    let source = format!(
        "filesrc location={} ! oggdemux stream=opus",
        fixture("opus_stereo_48k.opus")
    );
    assert_decodes_on(&source, 0.02, OPUS_HEAD_LEN, "opusdec").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn damaged_vorbis_packets_are_skipped() {
    let source = format!(
        "filesrc location={} ! oggdemux stream=vorbis",
        fixture("vorbis_stereo_48k.ogg")
    );
    let packets = launch(&source).await;
    let headers_len = packets[..3].iter().map(Vec::len).sum();
    assert_decodes_on(&source, 0.1, headers_len, "vorbisdec").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn damaged_aac_frames_are_skipped() {
    let source = format!(
        "filesrc location={} ! aacparse",
        fixture("aac_stereo_44100_adts.aac")
    );
    let first_frame_len = launch(&source).await[0].len();
    assert_decodes_on(&source, 0.002, first_frame_len, "aacdec").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn damaged_mp3_frames_are_skipped() {
    let source = format!(
        "filesrc location={} ! mpegaudioparse",
        fixture("mp3_stereo_44100_id3v2.mp3")
    );
    let first_frame_len = launch(&source).await[0].len();
    assert_decodes_on(&source, 0.002, first_frame_len, "mpegaudiodec").await;
}

#[tokio::test(flavor = "multi_thread")]
async fn damaged_jpeg_pictures_are_skipped() {
    let source =
        "videotestsrc num-buffers=20 ! video/x-raw,format=RGBA,width=160,height=120 ! mjpegenc";
    let first_picture_len = launch(source).await[0].len();
    assert_decodes_on(source, 0.002, first_picture_len, "mjpegdec").await;
}

async fn process(
    decoder: &mut impl AsyncElement,
    unit: &[u8],
    sink: &mut CollectSink,
) -> Result<(), G2gError> {
    let frame = Frame::from_system_bytes(unit.to_vec(), FrameTiming::default(), 0);
    decoder
        .process(PipelinePacket::DataFrame(frame), sink)
        .await
}

fn decoded_frames(sink: &CollectSink) -> usize {
    let is_frame = |packet: &&PipelinePacket| matches!(packet, PipelinePacket::DataFrame(_));
    sink.packets.iter().filter(is_frame).count()
}

fn audio(format: AudioFormat, channels: u8) -> Caps {
    Caps::Audio {
        format,
        channels,
        sample_rate: ANY_SAMPLE_RATE,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

#[tokio::test]
async fn an_opus_packet_that_announces_no_frame_is_skipped() {
    const NO_FRAME_COUNT: &[u8] = &[0xff];
    const SILENCE: &[u8] = &[0xfc, 0xff, 0xfe];
    for format in [AudioFormat::PcmS16Le, AudioFormat::PcmF32Le] {
        let mut decoder = OpusDec::new();
        decoder
            .configure_pipeline(&audio(AudioFormat::Opus, 2))
            .unwrap();
        decoder.configure_output(&audio(format, 2)).unwrap();
        let mut sink = CollectSink::default();
        for unit in [NO_FRAME_COUNT, SILENCE] {
            process(&mut decoder, unit, &mut sink).await.unwrap();
        }
        assert_eq!(decoded_frames(&sink), 1, "{format:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn aac_main_fails_before_a_frame_decodes_and_is_skipped_after() {
    const ADTS_PROFILE_BYTE: usize = 2;
    const ADTS_PROFILE_BITS: u8 = 0xC0;
    let path = fixture("aac_stereo_44100_adts.aac");
    let frames = launch(&format!("filesrc location={path} ! aacparse")).await;
    // profile 0 is AAC Main
    let mut main_profile = frames[1].clone();
    main_profile[ADTS_PROFILE_BYTE] &= !ADTS_PROFILE_BITS;

    let mut decoder = AacDec::new();
    let caps = audio(AudioFormat::Aac, ANY_CHANNELS);
    decoder.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    let refused = process(&mut decoder, &main_profile, &mut sink).await;
    assert!(matches!(refused, Err(G2gError::CapsMismatch)));

    for unit in [&frames[0], &main_profile, &frames[1]] {
        process(&mut decoder, unit, &mut sink).await.unwrap();
    }
    assert_eq!(decoded_frames(&sink), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_jpeg_size_i420_cannot_hold_still_fails() {
    let line = |width: u32| {
        format!("videotestsrc num-buffers=1 ! video/x-raw,format=RGBA,width={width},height=48 ! mjpegenc")
    };
    let (even, odd) = (launch(&line(64)).await, launch(&line(63)).await);
    let mut decoder = MjpegDec::new().with_output_format(RawVideoFormat::I420);
    decoder
        .configure_pipeline(&Caps::any_compressed_video(VideoCodec::Mjpeg))
        .unwrap();
    let mut sink = CollectSink::default();
    let refused = process(&mut decoder, &odd[0], &mut sink).await;
    assert!(matches!(refused, Err(G2gError::CapsMismatch)));
    process(&mut decoder, &even[0], &mut sink).await.unwrap();
    assert_eq!(decoded_frames(&sink), 1);
}
