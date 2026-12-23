// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "ffmpeg")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{ByteStreamEncoding, Caps, G2gError, MultiOutputElement, MultiOutputSink};
use g2g_core::{PushOutcome, Seek};
use g2g_plugins::avidemux::{forwardable_streams, AviDemuxN};

#[path = "common/demux_ports.rs"]
mod demux_ports;
#[path = "common/sink_times.rs"]
mod sink_times;
use sink_times::{fixture, frame_times};

// ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25:duration=0.6 -g 10, with
//   -c:v libx264 -bf 3 -x264-params b-pyramid=normal:b-adapt=0  or  -c:v mpeg4 -bf 2
const REORDERED: [&str; 2] = ["avi_h264_b_frames.avi", "avi_mpeg4_b_frames.avi"];
const FRAME_NS: u64 = 40_000_000;
const FRAMES: u64 = 15;

fn every_frame_time() -> Vec<u64> {
    (0..FRAMES).map(|frame| frame * FRAME_NS).collect()
}

#[tokio::test]
async fn decoded_pictures_follow_each_other() {
    for name in REORDERED {
        let line = format!(
            "filesrc location={} ! decodebin ! video/x-raw ! checksumsink name=pictures",
            fixture(name)
        );
        assert_eq!(
            frame_times(&line, "pictures").await,
            every_frame_time(),
            "{name}"
        );
    }
}

#[derive(Default)]
struct Timings(Vec<FrameTiming>);

impl MultiOutputSink for Timings {
    fn port_count(&self) -> usize {
        1
    }

    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        _port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            self.0.push(frame.timing);
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

async fn demuxed(name: &str) -> Vec<FrameTiming> {
    let file = std::fs::read(fixture(name)).unwrap();
    let mut demux = AviDemuxN::new(forwardable_streams(&file));
    let encoding = ByteStreamEncoding::Avi;
    demux
        .configure_pipeline(&Caps::ByteStream { encoding })
        .unwrap();
    let mut out = Timings::default();
    let frame = Frame::from_system_bytes(file, FrameTiming::default(), 0);
    for packet in [PipelinePacket::DataFrame(frame), PipelinePacket::Eos] {
        demux.process(packet, &mut out).await.unwrap();
    }
    out.0
}

#[tokio::test]
async fn packets_decode_in_order_and_ahead_of_their_presentation() {
    for name in REORDERED {
        let timings = demuxed(name).await;
        let mut pts_ns: Vec<u64> = timings.iter().map(|timing| timing.pts_ns).collect();
        assert!(!pts_ns.is_sorted(), "{name} reorders");
        pts_ns.sort_unstable();
        assert_eq!(pts_ns, every_frame_time(), "{name}");
        let first_timed = timings.iter().position(|timing| timing.dts().is_some());
        let timed = &timings[first_timed.expect("a decode time")..];
        assert!(timed.len() >= timings.len() - 2, "{name}");
        assert!(
            timed.iter().all(|timing| timing.dts_ns <= timing.pts_ns),
            "{name}"
        );
        assert!(timed.is_sorted_by_key(|timing| timing.dts_ns), "{name}");
    }
}

#[tokio::test]
async fn a_seek_sends_the_pictures_at_their_times() {
    const TARGET_NS: u64 = 13 * FRAME_NS;
    for name in REORDERED {
        let file = std::fs::read(fixture(name)).unwrap();
        let demux = AviDemuxN::new(forwardable_streams(&file));
        let seek = Some(Seek::flush_to(TARGET_NS));
        let ports =
            demux_ports::play(demux, ByteStreamEncoding::Avi, &file, seek, file.len() / 2).await;
        assert_eq!(ports[0].segment.start, TARGET_NS, "{name}");
        let whole = demuxed(name).await;
        let sent = &whole[whole.len() - ports[0].pts_ns.len()..];
        let expected: Vec<u64> = sent.iter().map(|timing| timing.pts_ns).collect();
        assert_eq!(ports[0].pts_ns, expected, "{name}");
        assert!(sent[0].keyframe && sent[0].pts_ns <= TARGET_NS, "{name}");
    }
}
