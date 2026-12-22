// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    ByteStreamEncoding, Caps, G2gError, MultiInputElement, MultiOutputElement, MultiOutputSink,
    PushOutcome,
};
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use g2g_plugins::mp4muxn::Mp4MuxN;

use crate::hls_mux_fixture::{frame, CaptureSink};

pub(crate) fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

#[derive(Debug, Clone)]
pub(crate) struct Track {
    pub(crate) caps: Caps,
    pub(crate) frames: Vec<(Vec<u8>, FrameTiming)>,
}

#[derive(Default)]
pub(crate) struct PortCapture {
    pub(crate) caps: Vec<Option<Caps>>,
    pub(crate) frames: Vec<Vec<(Vec<u8>, FrameTiming)>>,
}

impl PortCapture {
    pub(crate) fn with_ports(ports: usize) -> Self {
        Self {
            caps: vec![None; ports],
            frames: vec![Vec::new(); ports],
        }
    }
}

impl MultiOutputSink for PortCapture {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        match packet_slot.take().expect("poll_push without a packet") {
            PipelinePacket::CapsChanged(caps) => self.caps[port] = Some(caps),
            PipelinePacket::DataFrame(frame) => self.frames[port].push((
                frame.domain.require_system_slice("test").unwrap().to_vec(),
                frame.timing,
            )),
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        self.frames.len()
    }
}

pub(crate) async fn try_demux(
    file: &[u8],
    keys: &[([u8; 16], [u8; 16])],
) -> Result<Vec<Track>, G2gError> {
    let ports: Vec<Mp4Port> = forwardable_streams(file)
        .into_iter()
        .map(|stream| Mp4Port {
            track_id: stream.track_id,
            caps: stream.caps,
        })
        .collect();
    let mut demux = Mp4DemuxN::new(ports.clone());
    if !keys.is_empty() {
        demux = demux.with_cenc_keys(keys);
    }
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
        .unwrap();
    let mut out = PortCapture::with_ports(ports.len());
    let bytes = Frame::from_system_bytes(file.to_vec(), FrameTiming::default(), 0);
    demux
        .process(PipelinePacket::DataFrame(bytes), &mut out)
        .await?;
    demux.process(PipelinePacket::Eos, &mut out).await?;
    Ok(out
        .caps
        .into_iter()
        .zip(ports)
        .zip(out.frames)
        .map(|((caps, port), frames)| Track {
            caps: caps.unwrap_or(port.caps),
            frames,
        })
        .collect())
}

pub(crate) async fn demux(file: &[u8], keys: &[([u8; 16], [u8; 16])]) -> Vec<Track> {
    try_demux(file, keys).await.unwrap()
}

// one fragment per access unit, so the muxed frames pair up sample by sample
pub(crate) async fn mux(mut mux: Mp4MuxN, tracks: &[Track]) -> Result<Vec<Vec<u8>>, G2gError> {
    for (input, track) in tracks.iter().enumerate() {
        mux.configure_pipeline(input, &track.caps)?;
    }
    let mut order: Vec<(u64, usize, usize)> = tracks
        .iter()
        .enumerate()
        .flat_map(|(input, track)| {
            track
                .frames
                .iter()
                .enumerate()
                .map(move |(index, (_, timing))| (timing.pts_ns, input, index))
        })
        .collect();
    order.sort();
    let mut sink = CaptureSink::default();
    for (_, input, index) in order {
        let (bytes, timing) = &tracks[input].frames[index];
        mux.process(input, frame(bytes.clone(), *timing), &mut sink)
            .await?;
    }
    for input in 0..tracks.len() {
        mux.process(input, PipelinePacket::Eos, &mut sink).await?;
    }
    Ok(sink.frames.into_iter().map(|(bytes, _)| bytes).collect())
}

pub(crate) async fn av_source() -> Vec<Track> {
    demux(&fixture("av_h264_aac.mp4"), &[]).await
}

pub(crate) fn frame_bytes(tracks: &[Track]) -> Vec<Vec<Vec<u8>>> {
    tracks
        .iter()
        .map(|track| {
            track
                .frames
                .iter()
                .map(|(bytes, _)| bytes.clone())
                .collect()
        })
        .collect()
}
