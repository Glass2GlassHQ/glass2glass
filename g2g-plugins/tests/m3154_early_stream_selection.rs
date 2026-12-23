// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use g2g_core::fanout::{MultiOutputElement, MultiOutputSink};
use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::runtime::{parse_launch, ParseError, StreamSelectController};
use g2g_core::{
    AudioFormat, Bus, BusMessage, ByteStreamEncoding, Caps, G2gError, MultiInputElement,
    PushOutcome, StreamType,
};
use g2g_plugins::psdemux::{PsDemuxN, PsStream};
use g2g_plugins::psmux::PsMux;
use g2g_plugins::registry::default_registry;
use g2g_plugins::tsdemux::{TsDemuxN, TsStream};
use g2g_plugins::tsmuxn::TsMux;

use hls_mux_fixture::{bytestream, frame, CaptureSink};

const FRAME_NS: u64 = 40_000_000;
const TS_PACKET_LEN: usize = 188;

#[derive(Default)]
struct PortFrames(Vec<Vec<u8>>);

impl MultiOutputSink for PortFrames {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        _port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            self.0
                .push(frame.domain.as_system_slice().unwrap().to_vec());
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        1
    }
}

fn timing(index: u64) -> FrameTiming {
    FrameTiming {
        pts_ns: index * FRAME_NS,
        dts_ns: index * FRAME_NS,
        keyframe: true,
        ..FrameTiming::default()
    }
}

// one track per entry of `tracks`, each its frames
async fn mux(
    mut mux: impl MultiInputElement,
    format: AudioFormat,
    tracks: &[Vec<Vec<u8>>],
) -> Vec<Vec<u8>> {
    let caps = Caps::Audio {
        format,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    };
    for input in 0..tracks.len() {
        mux.configure_pipeline(input, &caps).unwrap();
    }
    let mut sink = CaptureSink::default();
    for index in 0..tracks[0].len() {
        for (input, frames) in tracks.iter().enumerate() {
            let packet = frame(frames[index].clone(), timing(index as u64));
            mux.process(input, packet, &mut sink).await.unwrap();
        }
    }
    for input in 0..tracks.len() {
        mux.process(input, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
    }
    sink.frames.into_iter().map(|(bytes, _)| bytes).collect()
}

fn ac3_frames() -> Vec<Vec<u8>> {
    const SYNC: [u8; 2] = [0x0B, 0x77];
    let stream = include_bytes!("fixtures/ac3_stereo_48000.ac3");
    let frame_len = 2 + stream[2..].windows(2).position(|w| w == SYNC).unwrap();
    stream.chunks_exact(frame_len).map(<[u8]>::to_vec).collect()
}

fn audio_ids(bus: &Bus) -> Vec<String> {
    let mut ids = Vec::new();
    while let Some(message) = bus.try_recv() {
        if let BusMessage::StreamCollection(collection) = message {
            ids = collection
                .streams_of_type(StreamType::Audio)
                .map(|stream| stream.id.clone())
                .collect();
        }
    }
    ids
}

fn selected_ids(bus: &Bus) -> Vec<Vec<String>> {
    core::iter::from_fn(|| bus.try_recv())
        .filter_map(|message| match message {
            BusMessage::StreamsSelected { ids } => Some(ids),
            _ => None,
        })
        .collect()
}

async fn demux(
    mut element: impl MultiOutputElement,
    encoding: ByteStreamEncoding,
    chunks: impl Iterator<Item = &[u8]>,
) -> Vec<Vec<u8>> {
    element.configure_pipeline(&bytestream(encoding)).unwrap();
    let mut port = PortFrames::default();
    for chunk in chunks {
        let packet = frame(chunk.to_vec(), FrameTiming::default());
        element.process(packet, &mut port).await.unwrap();
    }
    element
        .process(PipelinePacket::Eos, &mut port)
        .await
        .unwrap();
    port.0
}

#[tokio::test]
async fn a_second_ac3_track_selected_ahead_of_the_tables_plays() {
    let frames = ac3_frames();
    let tracks = [frames[..2].to_vec(), frames[2..4].to_vec()];
    assert_ne!(tracks[0], tracks[1]);
    let ts = mux(TsMux::new(2), AudioFormat::Ac3, &tracks).await.concat();
    let demuxer = || TsDemuxN::new(vec![TsStream::Ac3]);

    let (bus, handle) = Bus::new(16);
    let played = demux(
        demuxer().with_bus(handle),
        ByteStreamEncoding::MpegTs,
        ts.chunks(TS_PACKET_LEN),
    )
    .await;
    assert_eq!(played, tracks[0], "the first track is the default");
    let ids = audio_ids(&bus);

    let select = StreamSelectController::new();
    select.select(vec![ids[1].clone()]);
    let (bus, handle) = Bus::new(16);
    let played = demux(
        demuxer().with_bus(handle).with_stream_select(select),
        ByteStreamEncoding::MpegTs,
        ts.chunks(TS_PACKET_LEN),
    )
    .await;
    assert_eq!(played, tracks[1]);
    assert_eq!(selected_ids(&bus), [vec![ids[1].clone()]]);
}

#[tokio::test]
async fn a_program_stream_track_selected_before_it_appears_plays() {
    // MPEG-1 layer III at 128 kb/s and 44.1 kHz
    let mp3_frame = |fill: u8| {
        let mut frame = vec![0xFF, 0xFB, 0x90, 0x00];
        frame.resize(417, fill);
        frame
    };
    let tracks = [[1, 2, 3], [4, 5, 6]].map(|fills| fills.map(mp3_frame).to_vec());
    let packets = mux(PsMux::new(2), AudioFormat::Mp2, &tracks).await;
    let demuxer = || PsDemuxN::new(vec![PsStream::Mp2]);
    let chunks = || packets.iter().map(Vec::as_slice);
    // the collection a real run posts at its first packet names one stream only
    let selected = {
        let (bus, handle) = Bus::new(16);
        demux(
            demuxer().with_bus(handle),
            ByteStreamEncoding::MpegPs,
            core::iter::once(packets.concat().as_slice()),
        )
        .await;
        audio_ids(&bus)[1].clone()
    };

    let select = StreamSelectController::new();
    select.select(vec![selected.clone()]);
    let (bus, handle) = Bus::new(16);
    let played = demux(
        demuxer().with_bus(handle).with_stream_select(select),
        ByteStreamEncoding::MpegPs,
        chunks(),
    )
    .await;
    assert!(played.ends_with(&tracks[1]), "{} frames", played.len());
    assert_eq!(selected_ids(&bus), [vec![selected]]);
}

#[tokio::test]
async fn decodebin_names_an_ac4_track() {
    // ETSI TS 103 190-2 annex C: the sync word, a 16-bit frame size, then the raw frame
    let sync_frame = [vec![0xAC, 0x40, 0x00, 0x40], vec![0; 0x40]].concat();
    let ts = mux(TsMux::new(1), AudioFormat::Ac4, &[vec![sync_frame; 3]])
        .await
        .concat();
    let path = format!("{}/m3154.ts", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&path, ts).unwrap();
    let line = format!("filesrc location={path} ! decodebin ! audioconvert ! fakesink");
    match parse_launch(&default_registry(), &line).map(|_| ()) {
        Err(ParseError::NoStreamDecoder { codecs, .. }) => assert_eq!(codecs, ["ac4"]),
        other => panic!("{other:?}"),
    }
}
