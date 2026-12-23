// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

#[path = "common/runner_order.rs"]
mod runner_order;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, AudioFormat, Caps, ChannelLayout, Segment, VideoCodec};
use g2g_plugins::audiobuffersplit::AudioBufferSplit;
use g2g_plugins::ccextract::CcExtract;
use g2g_plugins::codecccextractor::H264CcExtractor;
use g2g_plugins::gopbuffer::GopBuffer;
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::livesync::LiveSync;
use g2g_plugins::typefind::elementary_video_caps;
use runner_order::RunnerOrder;

// tools/caption-fixtures.py, one byte pair of the caption on each displayed picture
const H264: &[u8] = include_bytes!("fixtures/h264_64x48_25fps_bframes_cea608_gst.h264");
const CAPTION: &str = "B-FRAMES ARE SHOWN IN ORDER";
const PICTURE_NS: u64 = 40_000_000;
const PICTURES: u64 = 50;
const SAMPLE_RATE: u32 = 48_000;
const BUFFER_SAMPLES: u64 = 700;
const BUFFERS: u64 = 5;
const EARLIER_NS: u64 = 1_000;
const LATER_NS: u64 = 3_600_000_000_000;

fn frame(bytes: Vec<u8>, timing: FrameTiming) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

fn segment_at(start: u64) -> Segment {
    Segment {
        start,
        position: start,
        ..Segment::new()
    }
}

fn next_segment_at(start: u64) -> Segment {
    Segment {
        base: 1,
        ..segment_at(start)
    }
}

fn index_of_segment(packets: &[PipelinePacket], wanted: Segment) -> usize {
    packets
        .iter()
        .position(|packet| matches!(packet, PipelinePacket::Segment(segment) if *segment == wanted))
        .expect("the segment is passed on")
}

fn timings(packets: &[PipelinePacket]) -> Vec<FrameTiming> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing),
            _ => None,
        })
        .collect()
}

fn bytes(packets: &[PipelinePacket]) -> Vec<u8> {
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

async fn processed(
    element: &mut RunnerOrder<impl AsyncElement>,
    packets: impl IntoIterator<Item = PipelinePacket>,
) -> Vec<PipelinePacket> {
    let mut sink = CollectSink::default();
    for packet in packets {
        element.process(packet, &mut sink).await.expect("process");
    }
    element
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("eos");
    sink.packets
}

fn audio_caps() -> Caps {
    Caps::Audio {
        format: AudioFormat::PcmS16Le,
        channels: 1,
        sample_rate: SAMPLE_RATE,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

fn audio_ns(samples: u64) -> u64 {
    samples * 1_000_000_000 / u64::from(SAMPLE_RATE)
}

fn audio_buffers(start_ns: u64) -> Vec<PipelinePacket> {
    (0..BUFFERS)
        .map(|index| {
            let first = index * BUFFER_SAMPLES;
            let samples = (first..first + BUFFER_SAMPLES)
                .flat_map(|sample| (sample as i16).to_le_bytes())
                .collect();
            let timing = FrameTiming {
                pts_ns: start_ns + audio_ns(first),
                dts_ns: start_ns + audio_ns(first),
                duration_ns: audio_ns(BUFFER_SAMPLES),
                ..FrameTiming::default()
            };
            frame(samples, timing)
        })
        .collect()
}

fn audio_around(first_start: u64, second_start: u64) -> Vec<PipelinePacket> {
    let mut packets = vec![PipelinePacket::Segment(segment_at(first_start))];
    packets.extend(audio_buffers(first_start));
    packets.push(PipelinePacket::Segment(next_segment_at(second_start)));
    packets.extend(audio_buffers(second_start));
    packets
}

#[tokio::test]
async fn audiobuffersplit_cuts_its_last_buffer_at_a_new_segment() {
    let each_segment = bytes(&audio_buffers(0));
    for (first_start, second_start) in [
        (0, audio_ns(BUFFERS * BUFFER_SAMPLES)),
        (0, LATER_NS),
        (LATER_NS, 0),
    ] {
        let mut split = RunnerOrder::new(AudioBufferSplit::new());
        split.configure_pipeline(&audio_caps()).expect("configure");
        let out = processed(&mut split, audio_around(first_start, second_start)).await;
        let changed_at = index_of_segment(&out, next_segment_at(second_start));
        assert!(bytes(&out[..changed_at]) == each_segment);
        assert!(bytes(&out[changed_at..]) == each_segment);
        assert_eq!(timings(&out[changed_at..])[0].pts_ns, second_start);
    }
}

#[tokio::test]
async fn audiobuffersplit_never_sends_a_short_buffer_when_strict() {
    let mut split = RunnerOrder::new(AudioBufferSplit::new().with_strict_buffer_size(true));
    split.configure_pipeline(&audio_caps()).expect("configure");
    let out = processed(&mut split, audio_around(0, LATER_NS)).await;
    let changed_at = index_of_segment(&out, next_segment_at(LATER_NS));
    let whole_buffer_ns = audio_ns(split.samples_per_buffer());
    for (packets, start) in [(&out[..changed_at], 0), (&out[changed_at..], LATER_NS)] {
        let sent = timings(packets);
        assert_eq!(sent[0].pts_ns, start);
        assert!(sent
            .iter()
            .all(|timing| timing.duration_ns == whole_buffer_ns));
    }
}

#[tokio::test]
async fn livesync_sends_the_buffers_it_paces_ahead_of_a_new_segment() {
    let mut livesync = LiveSync::new().with_sync(true);
    let mut sink = CollectSink::default();
    for packet in audio_around(0, LATER_NS) {
        livesync
            .handle(0, packet, 1, &mut sink)
            .await
            .expect("process");
    }
    let changed_at = index_of_segment(&sink.packets, next_segment_at(LATER_NS));
    assert!(bytes(&sink.packets[..changed_at]) == bytes(&audio_buffers(0)));
}

#[tokio::test]
async fn gopbuffer_keeps_a_segment_between_the_gops_around_it() {
    let picture = |number: u64| {
        let timing = FrameTiming {
            pts_ns: number * PICTURE_NS,
            dts_ns: number * PICTURE_NS,
            duration_ns: PICTURE_NS,
            keyframe: number.is_multiple_of(4),
            ..FrameTiming::default()
        };
        frame(vec![number as u8], timing)
    };
    let middle = segment_at(8 * PICTURE_NS);
    let packets = (0..8)
        .map(picture)
        .chain([PipelinePacket::Segment(middle)])
        .chain((8..16).map(picture));
    let mut buffer = RunnerOrder::new(GopBuffer::new());
    buffer
        .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
        .expect("configure");
    let out = processed(&mut buffer, packets).await;
    let changed_at = index_of_segment(&out, middle);
    assert_eq!(bytes(&out[..changed_at]), (0..8).collect::<Vec<u8>>());
    assert_eq!(bytes(&out[changed_at..]), (8..16).collect::<Vec<u8>>());
}

async fn h264_pictures() -> Vec<Frame> {
    let mut parser = H264Parse::reframing();
    parser
        .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
        .expect("configure");
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut parser, H264, &mut sink).await;
    sink.packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

fn shifted(pictures: &[Frame], by_ns: u64) -> impl Iterator<Item = PipelinePacket> + '_ {
    pictures.iter().map(move |picture| {
        let mut picture = picture.share();
        picture.timing.pts_ns += by_ns;
        picture.timing.dts_ns = FrameTiming::DTS_NONE;
        PipelinePacket::DataFrame(picture)
    })
}

#[tokio::test]
async fn h264ccextractor_sends_every_picture_s_captions_ahead_of_a_new_segment() {
    let pictures = h264_pictures().await;
    assert_eq!(pictures.len() as u64, PICTURES);
    for (first_start, second_start) in [(EARLIER_NS, LATER_NS), (LATER_NS, EARLIER_NS)] {
        let packets = shifted(&pictures, first_start)
            .chain([PipelinePacket::Segment(next_segment_at(second_start))])
            .chain(shifted(&pictures, second_start));
        let mut extractor = RunnerOrder::new(H264CcExtractor::new());
        extractor
            .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
            .expect("configure");
        let out = processed(&mut extractor, packets).await;
        let changed_at = index_of_segment(&out, next_segment_at(second_start));
        for (packets, start) in [
            (&out[..changed_at], first_start),
            (&out[changed_at..], second_start),
        ] {
            let stamps: Vec<u64> = packets
                .iter()
                .filter_map(|packet| match packet {
                    PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns),
                    PipelinePacket::Gap { pts_ns, .. } => Some(*pts_ns),
                    _ => None,
                })
                .collect();
            assert_eq!(stamps.len() as u64, PICTURES);
            assert!(stamps.is_sorted());
            assert_eq!(stamps[0], start);
        }
    }
}

async fn ccextracted(packets: impl IntoIterator<Item = PipelinePacket>) -> Vec<PipelinePacket> {
    let mut extractor = RunnerOrder::new(CcExtract::default());
    extractor
        .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
        .expect("configure");
    processed(&mut extractor, packets).await
}

fn assert_one_caption(packets: &[PipelinePacket]) -> FrameTiming {
    assert_eq!(String::from_utf8(bytes(packets)).unwrap(), CAPTION);
    timings(packets)[0]
}

// the first picture with the caption on screen that every earlier one is shown ahead of, and its pts
fn picture_under_the_caption(pictures: &[Frame], caption: &FrameTiming) -> (usize, u64) {
    let stamps: Vec<u64> = pictures
        .iter()
        .map(|picture| picture.timing.pts_ns)
        .collect();
    (1..stamps.len())
        .find_map(|index| {
            let start = *stamps[index..].iter().min()?;
            let shown = caption.pts_ns + PICTURE_NS..caption.pts_ns + caption.duration_ns;
            let in_order = stamps[..index].iter().all(|&pts_ns| pts_ns < start);
            (in_order && shown.contains(&start)).then_some((index, start))
        })
        .expect("a picture with every earlier one ahead of it")
}

#[tokio::test]
async fn ccextract_ends_the_shown_caption_at_a_jump_in_time() {
    let pictures = h264_pictures().await;
    let alone = assert_one_caption(&ccextracted(shifted(&pictures, 0)).await);
    let (middle, _) = picture_under_the_caption(&pictures, &alone);
    for (first_start, second_start) in [(EARLIER_NS, LATER_NS), (LATER_NS, EARLIER_NS)] {
        let packets = shifted(&pictures[..middle], first_start)
            .chain([PipelinePacket::Segment(next_segment_at(second_start))])
            .chain(shifted(&pictures, second_start));
        let out = ccextracted(packets).await;
        let changed_at = index_of_segment(&out, next_segment_at(second_start));
        let first = assert_one_caption(&out[..changed_at]);
        assert_eq!(first.pts_ns, alone.pts_ns + first_start);
        assert!(first.duration_ns < alone.duration_ns);
        let after = timings(&out[changed_at..]);
        assert!(!after.is_empty());
        for timing in after {
            assert!(timing.pts_ns >= second_start);
            assert!(timing.pts_ns + timing.duration_ns <= second_start + PICTURES * PICTURE_NS);
        }
    }
}

#[tokio::test]
async fn ccextract_shows_a_caption_on_both_sides_of_a_rate_change() {
    let pictures = h264_pictures().await;
    let alone = assert_one_caption(&ccextracted(shifted(&pictures, 0)).await);
    let mut decoded: Vec<PipelinePacket> = shifted(&pictures, 0).collect();
    let (middle, start) = picture_under_the_caption(&pictures, &alone);
    let faster = Segment {
        rate: 1.02,
        ..next_segment_at(start)
    };
    decoded.insert(middle, PipelinePacket::Segment(faster));

    let out = ccextracted(decoded).await;
    let changed_at = index_of_segment(&out, faster);
    let before = assert_one_caption(&out[..changed_at]);
    let after = assert_one_caption(&out[changed_at..]);
    assert_eq!(before.pts_ns, alone.pts_ns);
    assert!(before.pts_ns + before.duration_ns <= after.pts_ns);
    assert_eq!(after.pts_ns, start);
    assert_eq!(
        after.pts_ns + after.duration_ns,
        alone.pts_ns + alone.duration_ns
    );
}

#[tokio::test]
async fn an_open_ended_ccextract_covers_no_time_of_the_segment_before() {
    let pictures = h264_pictures().await;
    let mut extractor = RunnerOrder::new(CcExtract::default().with_open_ended(true));
    extractor
        .configure_pipeline(&elementary_video_caps(VideoCodec::H264))
        .expect("configure");
    let packets = shifted(&pictures, LATER_NS)
        .chain([PipelinePacket::Segment(next_segment_at(EARLIER_NS))])
        .chain(shifted(&pictures, EARLIER_NS));
    let out = processed(&mut extractor, packets).await;
    let changed_at = index_of_segment(&out, next_segment_at(EARLIER_NS));
    let covered = |packets: &[PipelinePacket]| -> Vec<u64> {
        packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::Gap { pts_ns, .. } => Some(*pts_ns),
                _ => None,
            })
            .collect()
    };
    let last_picture_ns = (PICTURES - 1) * PICTURE_NS;
    assert_eq!(
        covered(&out[..changed_at]).last(),
        Some(&(LATER_NS + last_picture_ns))
    );
    assert_eq!(
        covered(&out[changed_at..]).iter().max(),
        Some(&(EARLIER_NS + last_picture_ns))
    );
}
