// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, AudioFormat, ByteStreamEncoding, Caps, G2gError, MultiInputElement, PropValue,
};
use g2g_plugins::mpegts::{
    ticks_90khz_to_ns, ElementaryStream, EsUnit, TsDemuxer, TsPacketSplitter, STREAM_TYPE_AAC,
    STREAM_TYPE_H264,
};
use g2g_plugins::textencoding::hex_encode;
use g2g_plugins::tsdemux::{TsDemux, TsStream};
use g2g_plugins::tsmuxn::TsMux;

use crate::hls_mux_fixture::{bytestream, frame, h264_caps, CaptureSink};

pub(crate) const KEY: [u8; 16] = *b"g2g sample-aes k";
pub(crate) const IV: [u8; 16] = [
    0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF,
];
// ffmpeg's H.264 + ADTS AAC (44.1 kHz mono LC) transport stream
pub(crate) const CLEAR_TS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/av_h264_aac44100.ts"
);
const H264_IDR_NAL_TYPE: u8 = 5;

pub(crate) fn aac_caps() -> Caps {
    Caps::Audio {
        format: AudioFormat::Aac,
        channels: 1,
        sample_rate: 44_100,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

#[derive(Debug)]
pub(crate) struct Demuxed {
    pub(crate) streams: Vec<ElementaryStream>,
    pub(crate) video: Vec<EsUnit>,
    pub(crate) audio: Vec<EsUnit>,
}

pub(crate) fn demux(ts: &[u8]) -> Demuxed {
    let mut demuxer = TsDemuxer::new();
    let mut splitter = TsPacketSplitter::new();
    splitter.push(ts, &mut demuxer);
    splitter.finish(&mut demuxer);
    demuxer.flush();
    let (video, audio) = demuxer
        .take_units()
        .into_iter()
        .partition(|unit| unit.stream_type == STREAM_TYPE_H264);
    Demuxed {
        streams: demuxer.streams().to_vec(),
        video,
        audio,
    }
}

fn opens_idr(access_unit: &[u8]) -> bool {
    access_unit
        .windows(4)
        .any(|w| w[..3] == [0, 0, 1] && w[3] & 0x1F == H264_IDR_NAL_TYPE)
}

fn timing(unit: &EsUnit, keyframe: bool) -> FrameTiming {
    let pts_ns = ticks_90khz_to_ns(unit.pts_90khz.expect("the fixture stamps every PES"));
    FrameTiming {
        pts_ns,
        dts_ns: unit.dts_90khz.map_or(pts_ns, ticks_90khz_to_ns),
        keyframe,
        ..FrameTiming::default()
    }
}

// the clear fixture's access units through a two-pad TsMux encrypting with KEY and IV
pub(crate) async fn encrypting_mux(clear: &Demuxed) -> Vec<(Vec<u8>, FrameTiming)> {
    mux(clear, Some((KEY, IV))).await
}

// `encryption` is the content key and the IV
pub(crate) async fn mux(
    clear: &Demuxed,
    encryption: Option<([u8; 16], [u8; 16])>,
) -> Vec<(Vec<u8>, FrameTiming)> {
    let mut mux = TsMux::new(2);
    if let Some((key, iv)) = encryption {
        for (name, value) in [("encryption-key", key), ("encryption-iv", iv)] {
            mux.set_property(name, PropValue::Str(hex_encode(&value)))
                .unwrap();
        }
    }
    mux.configure_pipeline(0, &h264_caps()).unwrap();
    mux.configure_pipeline(1, &aac_caps()).unwrap();
    let mut sink = CaptureSink::default();
    for unit in &clear.video {
        let packet = frame(unit.data.clone(), timing(unit, opens_idr(&unit.data)));
        mux.process(0, packet, &mut sink).await.unwrap();
    }
    for unit in &clear.audio {
        let packet = frame(unit.data.clone(), timing(unit, true));
        mux.process(1, packet, &mut sink).await.unwrap();
    }
    for input in 0..2 {
        mux.process(input, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
    }
    sink.frames
}

pub(crate) async fn tsdemux(
    demux: TsDemux,
    stream: TsStream,
    ts: &[u8],
) -> Result<Vec<Vec<u8>>, G2gError> {
    let mut demux = demux.with_stream(stream);
    demux.configure_pipeline(&bytestream(ByteStreamEncoding::MpegTs))?;
    let mut sink = CaptureSink::default();
    demux
        .process(frame(ts.to_vec(), FrameTiming::default()), &mut sink)
        .await?;
    demux.process(PipelinePacket::Eos, &mut sink).await?;
    Ok(sink.frames.into_iter().map(|(bytes, _)| bytes).collect())
}

pub(crate) fn keyed_demux() -> TsDemux {
    let mut demux = TsDemux::new();
    for (name, value) in [("decryption-key", KEY), ("decryption-iv", IV)] {
        AsyncElement::set_property(&mut demux, name, PropValue::Str(hex_encode(&value))).unwrap();
    }
    demux
}

pub(crate) fn unit_bytes(units: &[EsUnit]) -> Vec<Vec<u8>> {
    units.iter().map(|unit| unit.data.clone()).collect()
}

pub(crate) fn assert_streams_encrypted(streams: &[ElementaryStream]) {
    let types: Vec<(u8, bool)> = streams
        .iter()
        .map(|stream| (stream.stream_type, stream.sample_aes))
        .collect();
    assert_eq!(
        types,
        [(STREAM_TYPE_H264, true), (STREAM_TYPE_AAC, true)],
        "the PMT lists both streams under their SAMPLE-AES types"
    );
}
