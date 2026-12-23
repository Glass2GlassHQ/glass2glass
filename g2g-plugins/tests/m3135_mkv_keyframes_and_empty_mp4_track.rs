// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/launch.rs"]
mod launch;

use std::path::Path;
use std::task::{Context, Poll};

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::runtime::SeekController;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, G2gError, MultiOutputElement, MultiOutputSink,
    PipelinePacket, PushOutcome,
};
use g2g_plugins::mkvdemux::{MkvDemux, MkvStream};
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};

// encoded with -g 10
const GOP_FRAMES: usize = 10;
// ffprobe's nb_frames of silent_text.mp4's video
const PICTURES: usize = 150;

#[tokio::test]
async fn matroska_keyframes_are_flagged() {
    let file = std::fs::read(launch::fixture("h264_64x48_25fps_gop10.mkv")).unwrap();
    let mut demux = MkvDemux::new().with_stream(MkvStream::H264);
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska,
        })
        .unwrap();
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut demux, &file, &mut sink).await;
    let keyframes: Vec<bool> = sink
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing.keyframe),
            _ => None,
        })
        .collect();
    let expected: Vec<bool> = (0..keyframes.len())
        .map(|picture| picture.is_multiple_of(GOP_FRAMES))
        .collect();
    assert!(keyframes.len() > GOP_FRAMES);
    assert_eq!(keyframes, expected);
}

// ffmpeg and gst's qtdemux both read every picture of the file this writes
fn with_an_empty_text_track() -> Vec<u8> {
    let mut file = std::fs::read(launch::fixture("silent_text.mp4")).unwrap();
    let find = |file: &[u8], kind: &[u8], from: usize| {
        from + file[from..]
            .windows(kind.len())
            .position(|window| window == kind)
            .unwrap()
    };
    let text_track = find(&file, b"sbtl", 0);
    // past the version and flags, and stsz's default size
    for (table, count_at) in [(b"stts", 8), (b"stsc", 8), (b"stsz", 12), (b"stco", 8)] {
        let count_at = find(&file, table, text_track) + count_at;
        file[count_at..count_at + 4].fill(0);
    }
    file
}

struct FrameCount(usize);

impl MultiOutputSink for FrameCount {
    fn port_count(&self) -> usize {
        1
    }

    fn poll_push_to(
        &mut self,
        _cx: &mut Context<'_>,
        _port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(_)) = packet.take() {
            self.0 += 1;
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

#[tokio::test]
async fn an_mp4_with_an_empty_track_plays_the_others() {
    let file = with_an_empty_text_track();
    let video = forwardable_streams(&file).remove(0);
    let mut demux = Mp4DemuxN::new(vec![Mp4Port {
        track_id: video.track_id,
        caps: video.caps,
    }]);
    // a stream of known length goes out by its sample tables, and those of every track are read
    let upstream = SeekController::new();
    upstream.set_stream_len(file.len() as u64);
    MultiOutputElement::set_seek(&mut demux, SeekController::new(), upstream);
    let mut pictures = FrameCount(0);
    let whole = Frame::from_system_bytes(file, FrameTiming::default(), 0);
    demux
        .process(PipelinePacket::DataFrame(whole), &mut pictures)
        .await
        .unwrap();
    assert_eq!(pictures.0, PICTURES);
}

#[tokio::test]
async fn an_empty_track_of_an_mp4_ends_with_no_sample() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("m3135_empty_text.mp4");
    std::fs::write(&path, with_an_empty_text_track()).unwrap();
    let path = launch::launch_path(&path);
    let received = launch::try_launch_sinks(&format!(
        "filesrc location={path} ! qtdemux name=d d.video_0 ! {{sink}} d.text_0 ! {{sink}}"
    ))
    .await
    .unwrap();
    assert_eq!(received[0].len(), PICTURES);
    assert!(received[1].is_empty());
}
