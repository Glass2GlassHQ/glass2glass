// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::task::{Context, Poll};

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AudioFormat, ByteStreamEncoding, Caps, Dim, G2gError, MultiInputElement, MultiOutputElement,
    MultiOutputSink, OutputSink, PushOutcome, Rate, Tag, TagList, TagScope, VideoCodec,
};
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};

pub(crate) const VIDEO: usize = 0;
pub(crate) const AUDIO: usize = 1;

pub(crate) fn caps_of(port: usize) -> Caps {
    match port {
        VIDEO => Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(320),
            height: Dim::Fixed(240),
            framerate: Rate::Fixed(25 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        },
        _ => Caps::Audio {
            format: AudioFormat::Aac,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        },
    }
}

pub(crate) fn tags(list: &[Tag]) -> TagList {
    list.iter().cloned().collect()
}

pub(crate) fn frame(bytes: Vec<u8>, pts_ns: u64) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        bytes,
        FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            keyframe: true,
            ..FrameTiming::default()
        },
        0,
    ))
}

const FRAMES: u64 = 4;
const FRAME_NS: u64 = 40_000_000;

// an IDR with its parameter sets, or an ADTS AAC frame
pub(crate) fn stream_of(port: usize) -> Vec<PipelinePacket> {
    const IDR: &[u8] = &[
        0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1e, 0x88, 0, 0, 0, 1, 0x68, 0xce, 0x3c, 0x80, 0, 0, 0, 1,
        0x65, 0x88, 0x84, 0x21,
    ];
    const ADTS: &[u8] = &[0xFF, 0xF1, 0x4C, 0x80, 0x01, 0x5F, 0xFC, 0xA1, 0xA2, 0xA3];
    let bytes = if port == VIDEO { IDR } else { ADTS };
    (0..FRAMES)
        .map(|index| frame(bytes.to_vec(), index * FRAME_NS))
        .collect()
}

#[derive(Default)]
pub(crate) struct WrittenFile(pub(crate) Vec<u8>);

impl OutputSink for WrittenFile {
    fn poll_push(
        &mut self,
        _: &mut Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            self.0
                .extend_from_slice(frame.domain.as_system_slice().unwrap());
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

// every input's opening packets first, then the frames in turn
pub(crate) async fn mux(
    mut muxer: impl MultiInputElement,
    streams: Vec<Vec<PipelinePacket>>,
) -> Vec<u8> {
    for port in 0..streams.len() {
        muxer.configure_pipeline(port, &caps_of(port)).unwrap();
    }
    let mut file = WrittenFile::default();
    let mut streams: Vec<_> = streams
        .into_iter()
        .map(|stream| stream.into_iter().peekable())
        .collect();
    for (port, stream) in streams.iter_mut().enumerate() {
        while let Some(packet) =
            stream.next_if(|packet| !matches!(packet, PipelinePacket::DataFrame(_)))
        {
            muxer.process(port, packet, &mut file).await.unwrap();
        }
    }
    loop {
        let mut sent = false;
        for (port, stream) in streams.iter_mut().enumerate() {
            if let Some(packet) = stream.next() {
                muxer.process(port, packet, &mut file).await.unwrap();
                sent = true;
            }
        }
        if !sent {
            break;
        }
    }
    for port in 0..streams.len() {
        muxer
            .process(port, PipelinePacket::Eos, &mut file)
            .await
            .unwrap();
    }
    file.0
}

#[derive(Default)]
pub(crate) struct Ports(pub(crate) [Vec<PipelinePacket>; 2]);

impl MultiOutputSink for Ports {
    fn poll_push_to(
        &mut self,
        _: &mut Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        self.0[port].extend(packet.take());
        Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        2
    }
}

// a one-output element sends to port 0
impl OutputSink for Ports {
    fn poll_push(
        &mut self,
        cx: &mut Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        self.poll_push_to(cx, 0, packet)
    }
}

pub(crate) fn mp4_demuxer(file: &[u8]) -> Mp4DemuxN {
    let ports = forwardable_streams(file)
        .into_iter()
        .map(|stream| Mp4Port {
            track_id: stream.track_id,
            caps: stream.caps,
        })
        .collect();
    Mp4DemuxN::new(ports)
}

pub(crate) async fn demux(
    demuxer: &mut impl MultiOutputElement,
    encoding: ByteStreamEncoding,
    file: Vec<u8>,
) -> [Vec<PipelinePacket>; 2] {
    demuxer
        .configure_pipeline(&Caps::ByteStream { encoding })
        .unwrap();
    let mut ports = Ports::default();
    for packet in [frame(file, 0), PipelinePacket::Eos] {
        demuxer.process(packet, &mut ports).await.unwrap();
    }
    ports.0
}

// the lists sent ahead of the first frame
pub(crate) fn opening_tags(packets: &[PipelinePacket]) -> Vec<(TagList, TagScope)> {
    let first_frame = packets
        .iter()
        .position(|packet| matches!(packet, PipelinePacket::DataFrame(_)))
        .expect("a frame");
    packets[..first_frame]
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::Tags { tags, scope } => Some((tags.clone(), *scope)),
            _ => None,
        })
        .collect()
}
