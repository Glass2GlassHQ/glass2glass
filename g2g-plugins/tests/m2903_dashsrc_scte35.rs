// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{audio_access_units, cmaf_mux, dash_sink, end_inputs, mux, work_dir};
#[path = "common/ts_av_fixture.rs"]
mod ts_av_fixture;
use ts_av_fixture::{mux_av_ts, with_parameter_sets};
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{splice_insert, splice_packet, splice_ticks, time_signal, Break};

use std::path::Path;

use g2g_core::runtime::{SeekController, SourceLoop};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, G2gError, MultiInputElement, MultiOutputElement,
    MultiOutputSink, OutputSink, PipelinePacket, PropValue, PushOutcome, Seek,
};
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::fmp4demux::Fmp4Demux;
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use g2g_plugins::tsdemux::{TsDemuxN, TsStream};

const GOPS: usize = 6;
const SECOND_NS: u64 = 1_000_000_000;
// the packaged stream's clock, which the media timeline of the MPD does not share
const SOURCE_START_SECS: u64 = 500;
const SPLICE_GOP: usize = 3;

#[derive(Debug, Clone, PartialEq)]
enum Received {
    Cue { splice_ticks: u64 },
    Keyframe { ticks: u64 },
}

#[derive(Default)]
struct Packets(Vec<PipelinePacket>);

impl Packets {
    fn take(&mut self, packet_slot: &mut Option<PipelinePacket>) -> Result<PushOutcome, G2gError> {
        self.0
            .push(packet_slot.take().expect("poll_push without a packet"));
        Ok(PushOutcome::Accepted)
    }

    fn cues_and_keyframes(&self) -> Vec<Received> {
        self.0
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::SpliceInfo(frame) => Some(Received::Cue {
                    splice_ticks: splice_ticks(frame.domain.as_system_slice().unwrap()),
                }),
                PipelinePacket::DataFrame(frame) => {
                    let bytes = frame.domain.as_system_slice().unwrap();
                    let sps = bytes.windows(4).any(|nal| nal == [0, 0, 1, 0x67]);
                    sps.then(|| Received::Keyframe {
                        ticks: (frame.timing.pts_ns * 9 + 50_000) / 100_000,
                    })
                }
                _ => None,
            })
            .collect()
    }
}

impl OutputSink for Packets {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        core::task::Poll::Ready(self.take(packet_slot))
    }
}

impl MultiOutputSink for Packets {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        _port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        core::task::Poll::Ready(self.take(packet_slot))
    }

    fn port_count(&self) -> usize {
        1
    }
}

// a second a fragment, with `section` sent ahead of the second GOP
async fn package(
    dir: &Path,
    encoding: ByteStreamEncoding,
    properties: &[(&str, PropValue)],
    section: &[u8],
) {
    let mut units = with_parameter_sets(synthetic_aus(GOPS));
    let mut audio = audio_access_units(GOPS * GOP);
    for (_, timing) in units.iter_mut().chain(&mut audio) {
        timing.pts_ns += SOURCE_START_SECS * SECOND_NS;
        timing.dts_ns = timing.pts_ns;
    }
    let media = match encoding {
        ByteStreamEncoding::MpegTs => mux_av_ts(&units, &audio).await,
        _ => mux(cmaf_mux(), &h264_caps(), &units).await,
    };
    let mut sink = dash_sink(dir, 1, 1);
    for (name, value) in properties {
        sink.set_property(name, value.clone()).unwrap();
    }
    sink.configure_pipeline(0, &bytestream(encoding)).unwrap();
    let cue_pts_ns = (SOURCE_START_SECS + 1) * SECOND_NS;
    let mut cue = Some(splice_packet(section.to_vec(), cue_pts_ns));
    for (bytes, timing) in media {
        if timing.pts_ns >= cue_pts_ns {
            if let Some(cue) = cue.take() {
                sink.process(0, cue, &mut NullSink).await.unwrap();
            }
        }
        sink.process(0, frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    end_inputs(&mut sink, 1).await;
}

fn source(dir: &Path) -> DashSrc {
    let path = dir.join("dash.mpd").to_string_lossy().replace('\\', "/");
    DashSrc::new(format!("file:///{}", path.trim_start_matches('/')))
}

async fn play(mut source: DashSrc) -> Vec<PipelinePacket> {
    let caps = source.intercept_caps().await.unwrap();
    source.configure_pipeline(&caps).unwrap();
    let mut packets = Packets::default();
    source.run(&mut packets).await.unwrap();
    packets.0
}

async fn demux_with(
    mut demux: impl MultiOutputElement,
    encoding: ByteStreamEncoding,
    packets: &[PipelinePacket],
) -> Vec<Received> {
    demux.configure_pipeline(&bytestream(encoding)).unwrap();
    let mut out = Packets::default();
    for packet in packets.iter().map(share) {
        demux.process(packet, &mut out).await.unwrap();
    }
    out.cues_and_keyframes()
}

fn share(packet: &PipelinePacket) -> PipelinePacket {
    match packet {
        PipelinePacket::DataFrame(frame) => PipelinePacket::DataFrame(frame.share()),
        PipelinePacket::SpliceInfo(frame) => PipelinePacket::SpliceInfo(frame.share()),
        PipelinePacket::Segment(segment) => PipelinePacket::Segment(*segment),
        PipelinePacket::Flush => PipelinePacket::Flush,
        PipelinePacket::Eos => PipelinePacket::Eos,
        other => panic!("unexpected {other:?}"),
    }
}

async fn demux(encoding: ByteStreamEncoding, packets: &[PipelinePacket]) -> Vec<Received> {
    if encoding == ByteStreamEncoding::MpegTs {
        return demux_with(TsDemuxN::new(vec![TsStream::H264]), encoding, packets).await;
    }
    let file: Vec<u8> = packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
            _ => None,
        })
        .flatten()
        .copied()
        .collect();
    let ports = forwardable_streams(&file)
        .into_iter()
        .map(|stream| Mp4Port {
            track_id: stream.track_id,
            caps: stream.caps,
        })
        .collect();
    let through_ports = demux_with(Mp4DemuxN::new(ports), encoding, packets).await;

    let mut single = Fmp4Demux::new();
    single.configure_pipeline(&bytestream(encoding)).unwrap();
    let mut out = Packets::default();
    for packet in packets.iter().map(share) {
        single.process(packet, &mut out).await.unwrap();
    }
    assert_eq!(out.cues_and_keyframes(), through_ports);
    through_ports
}

// one cue, ahead of the keyframe it names
fn assert_cue_names_keyframe(received: &[Received], gop: usize, context: &str) {
    let keyframes: Vec<u64> = received
        .iter()
        .filter_map(|received| match received {
            Received::Keyframe { ticks } => Some(*ticks),
            Received::Cue { .. } => None,
        })
        .collect();
    assert_eq!(keyframes.len(), GOPS, "{context}");
    let cue = Received::Cue {
        splice_ticks: keyframes[gop],
    };
    let cues: Vec<usize> = (0..received.len())
        .filter(|&at| matches!(received[at], Received::Cue { .. }))
        .collect();
    let keyframe_at = received
        .iter()
        .position(|other| {
            *other
                == Received::Keyframe {
                    ticks: keyframes[gop],
                }
        })
        .unwrap();
    assert_eq!(cues.len(), 1, "{context}: {received:?}");
    assert_eq!(received[cues[0]], cue, "{context}");
    assert!(cues[0] < keyframe_at, "{context}: {received:?}");
}

fn splice_secs() -> f64 {
    (SOURCE_START_SECS as usize + SPLICE_GOP) as f64
}

#[tokio::test]
async fn a_packaged_cue_names_the_same_keyframe_after_dashsrc() {
    let ad_break = Break {
        secs: 1.0,
        auto_return: true,
    };
    let sections = [
        time_signal(splice_secs()),
        splice_insert(9, splice_secs(), Some(ad_break)),
    ];
    for (encoding, signalling) in [
        (ByteStreamEncoding::IsoBmff, "xmlbin"),
        (ByteStreamEncoding::IsoBmff, "inband"),
        (ByteStreamEncoding::IsoBmff, "all"),
        (ByteStreamEncoding::MpegTs, "xmlbin"),
        (ByteStreamEncoding::MpegTs, "all"),
    ] {
        for (index, section) in sections.iter().enumerate() {
            let context = format!("{encoding:?}-{signalling}-{index}");
            let dir = work_dir("m2903", &context);
            let properties = [("scte-35", PropValue::Str(signalling.into()))];
            package(&dir, encoding, &properties, section).await;
            let received = demux(encoding, &play(source(&dir)).await).await;
            assert_cue_names_keyframe(&received, SPLICE_GOP, &context);
        }
    }
}

#[tokio::test]
async fn an_event_at_a_period_start_goes_out_ahead_of_the_period() {
    for (encoding, signalling) in [
        (ByteStreamEncoding::IsoBmff, "xmlbin"),
        (ByteStreamEncoding::IsoBmff, "all"),
        (ByteStreamEncoding::MpegTs, "xmlbin"),
        (ByteStreamEncoding::MpegTs, "all"),
    ] {
        let context = format!("periods-{encoding:?}-{signalling}");
        let dir = work_dir("m2903", &context);
        let properties = [
            ("scte-35", PropValue::Str(signalling.into())),
            ("splice-periods", PropValue::Bool(true)),
        ];
        package(&dir, encoding, &properties, &time_signal(splice_secs())).await;
        assert_eq!(dash_fixture::read_mpd(&dir).periods.len(), 2, "{context}");
        let received = demux(encoding, &play(source(&dir)).await).await;
        assert_cue_names_keyframe(&received, SPLICE_GOP, &context);
    }
}

#[tokio::test]
async fn a_version_0_emsg_counts_from_its_segment() {
    let dir = work_dir("m2903", "version-0");
    let section = time_signal(splice_secs());
    package(&dir, ByteStreamEncoding::IsoBmff, &[], &section).await;
    // segment files count from 1, so this one holds the GOP before the splice
    let mut emsg = vec![0, 0, 0, 0, b'e', b'm', b's', b'g', 0, 0, 0, 0];
    emsg.extend_from_slice(b"urn:scte:scte35:2013:bin\0\0");
    for field in [1_000u32, 1_000, u32::MAX, 1] {
        emsg.extend_from_slice(&field.to_be_bytes());
    }
    emsg.extend_from_slice(&section);
    let size = (emsg.len() as u32).to_be_bytes();
    emsg[..4].copy_from_slice(&size);
    let segment = dir.join(format!("video_0_{SPLICE_GOP:05}.m4s"));
    let media = std::fs::read(&segment).unwrap();
    std::fs::write(&segment, [emsg, media].concat()).unwrap();

    let received = demux(ByteStreamEncoding::IsoBmff, &play(source(&dir)).await).await;
    assert_cue_names_keyframe(&received, SPLICE_GOP, "version 0");
}

#[tokio::test]
async fn a_seek_past_an_event_leaves_it_out() {
    let dir = work_dir("m2903", "seek");
    let properties = [("scte-35", PropValue::Str("xmlbin".into()))];
    let section = time_signal(splice_secs());
    package(&dir, ByteStreamEncoding::IsoBmff, &properties, &section).await;
    for (target_secs, cues) in [(1, 1), (5, 0)] {
        let controller = SeekController::new();
        let _ticket = controller.seek(Seek::flush_to(target_secs * SECOND_NS));
        let packets = play(source(&dir).with_seek(controller)).await;
        let sent = packets
            .iter()
            .filter(|packet| matches!(packet, PipelinePacket::SpliceInfo(_)))
            .count();
        assert_eq!(sent, cues, "seek to {target_secs} s");
    }
}
