// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::task::{Context, Poll};

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::runtime::SeekController;
use g2g_core::{
    ByteStreamEncoding, Caps, G2gError, MultiOutputElement, MultiOutputSink, PipelinePacket,
    PushOutcome, Seek, Segment,
};

const CHUNK_LEN: usize = 1024;

#[derive(Debug, Default, Clone)]
pub(crate) struct Port {
    pub(crate) segment: Segment,
    // the units sent under `segment`
    pub(crate) pts_ns: Vec<u64>,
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
pub(crate) async fn play(
    mut demux: impl MultiOutputElement,
    encoding: ByteStreamEncoding,
    file: &[u8],
    seek: Option<Seek>,
    seek_at: usize,
) -> Vec<Port> {
    let port_count = (0..)
        .take_while(|&port| demux.port_output_caps(port).is_some())
        .count();
    let mut ports = Ports(vec![Port::default(); port_count]);
    demux
        .configure_pipeline(&Caps::ByteStream { encoding })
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
