// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::task::{Context, Poll};

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::runtime::SeekController;
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    ByteStreamEncoding, Caps, G2gError, MultiOutputElement, MultiOutputSink, PipelinePacket,
    PushOutcome, Seek, SeekType, Segment,
};
use g2g_plugins::mp4demuxn::{forwardable_streams, subtitle_streams, Mp4DemuxN, Mp4Port};

const CHUNK_LEN: usize = 1024;

#[derive(Debug, Default, Clone)]
struct Port {
    segment: Segment,
    // the units sent under `segment`
    pts_ns: Vec<u64>,
}

struct Ports(Vec<Port>);

impl MultiOutputSink for Ports {
    fn port_count(&self) -> usize {
        self.0.len()
    }

    fn poll_push_to(
        &mut self,
        _cx: &mut Context<'_>,
        port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        let port = &mut self.0[port];
        match packet_slot.take().unwrap() {
            PipelinePacket::Segment(segment) => {
                port.segment = segment;
                port.pts_ns.clear();
            }
            PipelinePacket::Flush => *port = Port::default(),
            PipelinePacket::DataFrame(frame) => port.pts_ns.push(frame.timing.pts_ns),
            _ => {}
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

// serves the demuxer's byte seeks as filesrc does, and queues `seek` once `seek_at` bytes are in
async fn play(file: &[u8], seek: Option<Seek>, seek_at: usize) -> Vec<Port> {
    let tracks: Vec<Mp4Port> = [forwardable_streams(file), subtitle_streams(file)]
        .concat()
        .into_iter()
        .map(|stream| Mp4Port {
            track_id: stream.track_id,
            caps: stream.caps,
        })
        .collect();
    let mut ports = Ports(vec![Port::default(); tracks.len()]);
    let mut demux = Mp4DemuxN::new(tracks);
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
        .unwrap();
    let (app, bytes) = (SeekController::new(), SeekController::new());
    bytes.set_stream_len(file.len() as u64);
    demux.set_seek(app.clone(), bytes.clone());
    let mut seek = seek;
    let mut at = 0;
    while at < file.len() {
        if at >= seek_at {
            if let Some(seek) = seek.take() {
                app.seek(seek);
            }
        }
        let chunk = &file[at..file.len().min(at + CHUNK_LEN)];
        at += chunk.len();
        let frame = Frame::from_system_bytes(chunk.to_vec(), FrameTiming::default(), 0);
        demux
            .process(PipelinePacket::DataFrame(frame), &mut ports)
            .await
            .unwrap();
        if let Some(byte_seek) = bytes.take_seek(Ok) {
            at = usize::try_from(byte_seek.start).unwrap();
            demux
                .process(PipelinePacket::Flush, &mut ports)
                .await
                .unwrap();
        }
    }
    demux
        .process(PipelinePacket::Eos, &mut ports)
        .await
        .unwrap();
    ports.0
}

struct EditedFile {
    name: &'static str,
    bytes: &'static [u8],
    // each track's edit-list media time and its timescale
    edit_starts: [(u64, u32); 2],
    target_ns: u64,
    // past the target, before the end of either track
    stop_ns: u64,
}

const FILES: [EditedFile; 5] = [
    EditedFile {
        name: "pictures and text",
        bytes: include_bytes!("fixtures/silent_text.mp4"),
        edit_starts: [(4_096, 10_240), (0, 1_000_000)],
        target_ns: 25_400_000_000,
        stop_ns: 25_800_000_000,
    },
    EditedFile {
        name: "pictures and text in fragments",
        bytes: include_bytes!("fixtures/silent_text_fragmented.mp4"),
        edit_starts: [(4_096, 10_240), (0, 1_000_000)],
        target_ns: 25_400_000_000,
        stop_ns: 25_800_000_000,
    },
    EditedFile {
        name: "pictures and sound",
        bytes: include_bytes!("fixtures/av_seek_h264_aac_faststart.mp4"),
        edit_starts: [(0, 12_800), (1_024, 48_000)],
        target_ns: 1_020_000_000,
        stop_ns: 1_500_000_000,
    },
    EditedFile {
        name: "pictures and sound, the moov last",
        bytes: include_bytes!("fixtures/av_seek_h264_aac.mp4"),
        edit_starts: [(0, 12_800), (1_024, 48_000)],
        target_ns: 1_020_000_000,
        stop_ns: 1_500_000_000,
    },
    EditedFile {
        name: "pictures and sound in fragments",
        bytes: include_bytes!("fixtures/h264_aac_shared_fragment_edit.mp4"),
        edit_starts: [(1_024, 12_800), (1_024, 44_100)],
        target_ns: 1_500_000_000,
        stop_ns: 2_000_000_000,
    },
];

fn edit_start_ns((ticks, timescale): (u64, u32)) -> u64 {
    ticks_to_ns(ticks, timescale)
}

// gst's qtdemux sends these starts for the same files and targets
#[tokio::test]
async fn a_seek_reaches_the_target_on_each_tracks_edit_list() {
    for file in &FILES {
        let opened = play(file.bytes, None, 0).await;
        for (port, edit_start) in opened.iter().zip(file.edit_starts) {
            let start_ns = port.segment.start;
            assert_eq!(start_ns, edit_start_ns(edit_start), "{}", file.name);
        }
        for seek_at in [0, file.bytes.len() / 2] {
            let seek = Seek::flush_to(file.target_ns);
            let ports = play(file.bytes, Some(seek), seek_at).await;
            for (index, port) in ports.iter().enumerate() {
                let at = format!("{} port {index}, sought at {seek_at}", file.name);
                let segment = port.segment;
                let start_ns = edit_start_ns(file.edit_starts[index]) + file.target_ns;
                assert_eq!(segment.start, start_ns, "{at}");
                assert_eq!(
                    segment.to_stream_time(start_ns),
                    Some(file.target_ns),
                    "{at}"
                );
                assert_eq!(segment.to_running_time(start_ns), Some(0), "{at}");
                assert!(port.pts_ns[0] <= start_ns, "{at}: {:?}", port.pts_ns);
            }
        }
    }
}

#[tokio::test]
async fn a_seek_stop_is_on_each_tracks_edit_list() {
    for file in &FILES {
        let seek = Seek {
            stop_type: SeekType::Set,
            stop: file.stop_ns,
            ..Seek::flush_to(file.target_ns)
        };
        let ports = play(file.bytes, Some(seek), 0).await;
        for (port, edit_start) in ports.iter().zip(file.edit_starts) {
            let stop_ns = edit_start_ns(edit_start) + file.stop_ns;
            assert_eq!(port.segment.stop, Some(stop_ns), "{}", file.name);
        }
    }
}
