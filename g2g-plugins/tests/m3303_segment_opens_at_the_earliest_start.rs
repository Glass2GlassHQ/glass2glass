// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{ByteStreamEncoding, Caps, G2gError, MultiOutputElement, MultiOutputSink};
use g2g_core::{PushOutcome, Segment};
use g2g_plugins::flvdemux::{forwardable_ports, FlvDemuxN};
use g2g_plugins::matroska::MatroskaDemuxer;
use g2g_plugins::mkvdemux::MkvDemuxN;
use g2g_plugins::mpegts::{TsDemuxer, TsPacketSplitter};
use g2g_plugins::tsdemux::TsDemuxN;

#[path = "common/flv_tags.rs"]
mod flv_tags;
use flv_tags::{flv_tags, FlvTag, TAG_AUDIO, TAG_VIDEO};

// video at 1.423222 s and, after its first four pictures, audio at 1.4 s
const AUDIO_SECOND_TS: &[u8] = include_bytes!("fixtures/hls_discontinuity/main.ts");
const TS_VIDEO_START_NS: u64 = 1_423_222_222;
const TS_AUDIO_START_NS: u64 = 1_400_000_000;
// ffmpeg -f lavfi -i testsrc2=size=64x48:rate=25:duration=0.6 -f lavfi -i sine=440:sample_rate=48000:duration=0.6 -c:v mpeg2video -bf 2 -c:a ac3
const AUDIO_SECOND_MKV: &[u8] = include_bytes!("fixtures/mkv_mpeg2_ac3.mkv");
const AV_FLV: &[u8] = include_bytes!("fixtures/av_seek_h264_aac.flv");
const CHUNK_LEN: usize = 188;

#[derive(Debug, Default)]
struct Port {
    segments: Vec<Segment>,
    presented_ns: Vec<Option<u64>>,
}

#[derive(Debug, Default)]
struct Ports {
    ports: Vec<Port>,
    chunks_before_first_frame: Option<usize>,
    chunks_sent: usize,
}

impl MultiOutputSink for Ports {
    fn port_count(&self) -> usize {
        self.ports.len()
    }

    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        let port = &mut self.ports[port];
        match packet.take().expect("a packet") {
            PipelinePacket::Segment(segment) => port.segments.push(segment),
            PipelinePacket::DataFrame(frame) => {
                self.chunks_before_first_frame
                    .get_or_insert(self.chunks_sent);
                let segment = port.segments.last().expect("a segment ahead of the frame");
                port.presented_ns
                    .push(segment.to_running_time(frame.timing.pts_ns));
            }
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

async fn play(
    mut demux: impl MultiOutputElement,
    encoding: ByteStreamEncoding,
    file: &[u8],
    live: bool,
) -> Ports {
    const PORTS: usize = 2;
    let mut out = Ports {
        ports: (0..PORTS).map(|_| Port::default()).collect(),
        ..Ports::default()
    };
    demux
        .configure_pipeline(&Caps::ByteStream { encoding })
        .unwrap();
    demux.configure_liveness(live);
    for chunk in file.chunks(CHUNK_LEN) {
        out.chunks_sent += 1;
        let frame = Frame::from_system_bytes(chunk.to_vec(), FrameTiming::default(), 0);
        demux
            .process(PipelinePacket::DataFrame(frame), &mut out)
            .await
            .unwrap();
    }
    demux.process(PipelinePacket::Eos, &mut out).await.unwrap();
    out
}

fn ts_demux(file: &[u8]) -> TsDemuxN {
    let mut demux = TsDemuxer::new();
    let mut splitter = TsPacketSplitter::new();
    splitter.push(file, &mut demux);
    TsDemuxN::from_stream_infos(&g2g_plugins::tsdemux::forwardable_streams(&mut demux))
}

fn mkv_demux(file: &[u8]) -> MkvDemuxN {
    let mut demux = MatroskaDemuxer::new();
    demux.push_data(file);
    MkvDemuxN::from_stream_infos(&g2g_plugins::mkvdemux::forwardable_streams(&demux))
}

// the fixture's video starts 21 ms after its audio, and this much later here
const VIDEO_LATE_MS: u32 = 23;
const VIDEO_START_NS: u64 = (21 + VIDEO_LATE_MS as u64) * 1_000_000;

fn flv_with_audio_second() -> Vec<u8> {
    const VIDEO_TAGS_AHEAD: usize = 6;
    let tags = flv_tags(AV_FLV);
    let of_type = |tag_type: u8| tags.iter().filter(move |tag| tag.tag_type == tag_type);
    let mut order: Vec<&FlvTag> = of_type(TAG_VIDEO).take(VIDEO_TAGS_AHEAD).collect();
    order.extend(of_type(TAG_AUDIO));
    order.extend(of_type(TAG_VIDEO).skip(VIDEO_TAGS_AHEAD));
    // the file header and the first previous tag size
    let mut file = AV_FLV[..13].to_vec();
    for tag in order {
        let late_ms = if tag.tag_type == TAG_VIDEO {
            VIDEO_LATE_MS
        } else {
            0
        };
        let timestamp = (tag.timestamp_ms + late_ms).to_be_bytes();
        file.push(tag.tag_type);
        file.extend_from_slice(&(tag.body.len() as u32).to_be_bytes()[1..]);
        file.extend_from_slice(&[timestamp[1], timestamp[2], timestamp[3], timestamp[0]]);
        file.extend_from_slice(&[0; 3]);
        file.extend_from_slice(tag.body);
        file.extend_from_slice(&(tag.body.len() as u32 + 11).to_be_bytes());
    }
    file
}

fn assert_one_segment_per_port(out: &Ports, name: &str) {
    for port in &out.ports {
        assert_eq!(port.segments.len(), 1, "{name}: {:?}", port.segments);
        assert!(port.presented_ns.len() > 1, "{name}");
    }
}

#[tokio::test]
async fn a_track_that_arrives_second_does_not_move_the_pictures_already_out() {
    let out = play(
        ts_demux(AUDIO_SECOND_TS),
        ByteStreamEncoding::MpegTs,
        AUDIO_SECOND_TS,
        false,
    )
    .await;
    assert_one_segment_per_port(&out, "ts");
    let [video, audio] = &out.ports[..] else {
        unreachable!("two ports");
    };
    assert_eq!(video.segments, audio.segments);
    assert_eq!(video.segments[0].start, TS_AUDIO_START_NS);
    assert_eq!(video.segments[0].time, 0);
    assert_eq!(audio.presented_ns[0], Some(0));
    assert_eq!(
        video.presented_ns[0],
        Some(TS_VIDEO_START_NS - TS_AUDIO_START_NS)
    );

    let out = play(
        mkv_demux(AUDIO_SECOND_MKV),
        ByteStreamEncoding::Matroska,
        AUDIO_SECOND_MKV,
        false,
    )
    .await;
    assert_one_segment_per_port(&out, "matroska");

    let flv = flv_with_audio_second();
    let demux = FlvDemuxN::new(&forwardable_ports(&flv));
    let out = play(demux, ByteStreamEncoding::Flv, &flv, false).await;
    assert_one_segment_per_port(&out, "flv");
    let first_ns: Vec<Option<u64>> = out.ports.iter().map(|port| port.presented_ns[0]).collect();
    assert!(first_ns.contains(&Some(0)));
    assert!(first_ns.contains(&Some(VIDEO_START_NS)));
}

#[tokio::test]
async fn a_live_source_gets_its_first_picture_without_waiting_for_the_audio() {
    let first_frame_after = |live| async move {
        let demux = ts_demux(AUDIO_SECOND_TS);
        let out = play(demux, ByteStreamEncoding::MpegTs, AUDIO_SECOND_TS, live).await;
        out.chunks_before_first_frame.expect("a frame")
    };
    assert!(first_frame_after(true).await < first_frame_after(false).await);
}
