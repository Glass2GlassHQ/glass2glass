// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/mxf_klvs.rs"]
mod mxf_klvs;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::runtime::{block_on, StreamSelectController};
use g2g_core::{
    AsyncElement, AudioFormat, ByteStreamEncoding, Caps, G2gError, MultiOutputElement,
    MultiOutputSink, PipelinePacket, PushOutcome,
};
use g2g_plugins::mkvdemux::{MkvDemux, MkvStream};
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use g2g_plugins::mxfdemux::{forwardable_tracks, MxfDemuxN};
use mxf_klvs::klvs;

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn bytes(bytes: &[u8]) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        bytes.to_vec(),
        FrameTiming::default(),
        0,
    ))
}

struct FrameCounts(Vec<usize>);

impl MultiOutputSink for FrameCounts {
    fn port_count(&self) -> usize {
        self.0.len()
    }

    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(_)) = packet.take() {
            self.0[port] += 1;
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

const MXF_PICTURES: usize = 10;
const SOUND_ELEMENT: [u8; 13] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x02, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x16,
];
const FILL_KEY: [u8; 16] = [
    0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0x02, 0x03, 0x01, 0x02, 0x10, 0x01, 0x00, 0x00, 0x00,
];
const LONG_LENGTH: u8 = 0x83;

// each sound element from edit unit `first` on is empty, with fill where its samples were
fn with_ended_sound(mut file: Vec<u8>, first: usize) -> Vec<u8> {
    let sounds: Vec<(usize, usize)> = klvs(&file)
        .iter()
        .filter(|(_, key, _)| key.starts_with(&SOUND_ELEMENT))
        .map(|(at, _, value)| {
            let value_at = value.as_ptr() as usize - file.as_ptr() as usize;
            (*at, value_at + value.len())
        })
        .collect();
    assert_eq!(sounds.len(), MXF_PICTURES);
    for &(at, end) in &sounds[first..] {
        let fill_at = at + 20;
        file[at + 16..fill_at].copy_from_slice(&[LONG_LENGTH, 0, 0, 0]);
        file[fill_at..fill_at + 16].copy_from_slice(&FILL_KEY);
        let fill_len = (end - fill_at - 20) as u32;
        file[fill_at + 16..fill_at + 20].copy_from_slice(&fill_len.to_be_bytes());
        file[fill_at + 16] = LONG_LENGTH;
    }
    file
}

#[test]
fn pictures_behind_empty_sound_elements_go_out() {
    let file = with_ended_sound(fixture("mxf_mpeg2_pcm.mxf"), 5);
    let tracks = forwardable_tracks(&file);
    let picture_port = tracks.iter().position(|track| track.video).unwrap();
    let mut counts = FrameCounts(vec![0; tracks.len()]);
    let mut demux = MxfDemuxN::new(tracks);
    block_on(async {
        demux.process(bytes(&file), &mut counts).await.unwrap();
        demux
            .process(PipelinePacket::Eos, &mut counts)
            .await
            .unwrap();
    });
    assert_eq!(counts.0[picture_port], MXF_PICTURES);
}

// ffmpeg's aac at 8 kHz, aac at 16 kHz and flac at 8 kHz, tracks 1 to 3
async fn switched_to(id: &str) -> Vec<PipelinePacket> {
    let file = fixture("mkv_aac_aac_flac.mka");
    let select = StreamSelectController::new();
    let mut demux = MkvDemux::new()
        .with_stream(MkvStream::Aac)
        .with_stream_select(select.clone());
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska,
        })
        .unwrap();
    let mut sink = CollectSink::default();
    let (before, after) = file.split_at(file.len() / 2);
    demux.process(bytes(before), &mut sink).await.unwrap();
    assert!(!sink.packets.is_empty());
    sink.packets.clear();
    select.select(vec![id.into()]);
    demux.process(bytes(after), &mut sink).await.unwrap();
    sink.packets
}

fn announced(packets: &[PipelinePacket]) -> Vec<(AudioFormat, u32)> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::CapsChanged(Caps::Audio {
                format,
                sample_rate,
                ..
            }) => Some((*format, *sample_rate)),
            _ => None,
        })
        .collect()
}

fn first_frame(packets: &[PipelinePacket]) -> &[u8] {
    packets
        .iter()
        .find_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
            _ => None,
        })
        .unwrap()
}

#[test]
fn a_selected_matroska_track_opens_with_its_codec_header() {
    let packets = block_on(switched_to("matroska-track-3"));
    assert_eq!(announced(&packets), [(AudioFormat::Flac, 8000)]);
    assert!(first_frame(&packets).starts_with(b"fLaC"));
}

#[test]
fn a_second_matroska_track_of_one_codec_is_the_one_selected() {
    let packets = block_on(switched_to("matroska-track-2"));
    assert_eq!(announced(&packets), [(AudioFormat::Aac, 16_000)]);
}

#[test]
fn a_fragmented_mp4_with_a_corrupt_box_size_fails() {
    let file = fixture("h264_64x48_bframes_frag.mp4");
    let streams = forwardable_streams(&file);
    let mut demux = Mp4DemuxN::new(
        streams
            .into_iter()
            .map(|stream| Mp4Port {
                track_id: stream.track_id,
                caps: stream.caps,
            })
            .collect(),
    );
    let mut counts = FrameCounts(vec![0; demux.port_count()]);
    block_on(async {
        demux.process(bytes(&file), &mut counts).await.unwrap();
        let corrupt = [&7u32.to_be_bytes()[..], b"moof"].concat();
        assert!(demux.process(bytes(&corrupt), &mut counts).await.is_err());
    });
    assert!(counts.0[0] > 0);
}
