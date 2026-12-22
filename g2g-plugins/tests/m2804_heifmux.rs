// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2804: heifmux writes one HEVC or AV1 picture as the primary item of a HEIF
// or AVIF file, which qtdemux reads back to the same picture.

#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, BitstreamAlignment, ByteStreamEncoding, Caps, Colorimetry, Dim, G2gError,
    MultiOutputElement, MultiOutputSink, OutputSink, PixelAspect, PushOutcome, Rate, VideoCodec,
};
use g2g_plugins::heif::HeifMux;
use g2g_plugins::mp4demuxn::{Mp4DemuxN, Mp4Port};

#[path = "common/annexb.rs"]
mod annexb;
use annexb::nal_payloads;

const HEVC_STILL: &[u8] = include_bytes!("fixtures/hevc_64x48_still.h265");
const AV1_STILL: &[u8] = include_bytes!("fixtures/av1_64x48_still.obu");
const ITEM_ID: u32 = 1;

fn picture_caps(codec: VideoCodec) -> Caps {
    Caps::CompressedVideo {
        codec,
        width: Dim::Fixed(64),
        height: Dim::Fixed(48),
        framerate: Rate::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::AccessUnit,
    }
}

#[derive(Default)]
struct Captured {
    caps: Vec<Caps>,
    frames: Vec<Vec<u8>>,
}

impl Captured {
    fn take(&mut self, packet: PipelinePacket) {
        match packet {
            PipelinePacket::CapsChanged(caps) => self.caps.push(caps),
            PipelinePacket::DataFrame(frame) => self.frames.push(
                frame
                    .domain
                    .as_system_slice()
                    .expect("system memory")
                    .to_vec(),
            ),
            _ => {}
        }
    }
}

impl OutputSink for Captured {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.take(packet_slot.take().expect("poll_push without a packet"));
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

impl MultiOutputSink for Captured {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        _port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.take(packet_slot.take().expect("poll_push without a packet"));
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        1
    }
}

fn data(bytes: &[u8]) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        bytes.to_vec(),
        FrameTiming::default(),
        0,
    ))
}

async fn mux(codec: VideoCodec, pictures: &[&[u8]]) -> Result<Captured, G2gError> {
    let mut mux = HeifMux::new();
    mux.configure_pipeline(&picture_caps(codec))?;
    let mut out = Captured::default();
    for picture in pictures {
        mux.process(data(picture), &mut out).await?;
    }
    mux.process(PipelinePacket::Eos, &mut out).await?;
    Ok(out)
}

async fn demux(file: &[u8], codec: VideoCodec) -> Captured {
    let port = Mp4Port {
        track_id: ITEM_ID,
        caps: picture_caps(codec),
    };
    let mut demux = Mp4DemuxN::new(vec![port]);
    let container = Caps::ByteStream {
        encoding: ByteStreamEncoding::Mp4,
    };
    demux.configure_pipeline(&container).expect("configure");
    let mut out = Captured::default();
    demux.process(data(file), &mut out).await.expect("demux");
    demux
        .process(PipelinePacket::Eos, &mut out)
        .await
        .expect("demux eos");
    out
}

fn ftyp_brands(file: &[u8]) -> Vec<&[u8]> {
    let size = u32::from_be_bytes(file[..4].try_into().unwrap()) as usize;
    assert_eq!(&file[4..8], b"ftyp");
    // major brand, minor version, then the compatible brands
    let compatible = file[16..size].chunks(4);
    std::iter::once(&file[8..12]).chain(compatible).collect()
}

#[tokio::test]
async fn an_hevc_picture_reads_back_from_its_heic_file() {
    let out = mux(VideoCodec::H265, &[HEVC_STILL]).await.expect("mux");
    assert_eq!(
        out.caps,
        vec![Caps::ByteStream {
            encoding: ByteStreamEncoding::Mp4
        }]
    );
    let file = &out.frames[0];
    // x265 codes a lone intra picture in the format range extensions profile, which heix names
    assert_eq!(ftyp_brands(file), [b"heix", b"mif1", b"heix"]);
    let read = demux(file, VideoCodec::H265).await;
    assert!(read.frames.len() == 1 && nal_payloads(&read.frames[0]) == nal_payloads(HEVC_STILL));
}

#[tokio::test]
async fn an_av1_picture_reads_back_from_its_avif_file() {
    const TEMPORAL_DELIMITER: [u8; 2] = [0x12, 0x00];
    let out = mux(VideoCodec::Av1, &[AV1_STILL]).await.expect("mux");
    let file = &out.frames[0];
    assert_eq!(ftyp_brands(file), [b"avif", b"avif", b"mif1", b"miaf"]);
    let read = demux(file, VideoCodec::Av1).await;
    let obus = AV1_STILL.strip_prefix(&TEMPORAL_DELIMITER).unwrap();
    assert!(read.frames == [obus]);
}

#[tokio::test]
async fn a_second_picture_is_refused() {
    assert!(mux(VideoCodec::H265, &[HEVC_STILL, HEVC_STILL])
        .await
        .is_err());
}
