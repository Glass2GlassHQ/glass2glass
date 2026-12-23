// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/tagged_av.rs"]
mod tagged_av;

use g2g_core::frame::PipelinePacket;
use g2g_core::{
    AsyncElement, AudioFormat, Bus, BusMessage, ByteStreamEncoding, Caps, MultiOutputElement,
    PropValue, Tag, TagScope,
};
use g2g_plugins::flvdemux::{forwardable_ports, FlvDemuxN};
use g2g_plugins::flvmuxn::FlvMuxN;
use g2g_plugins::mkvdemux::{MkvDemuxN, MkvStream};
use g2g_plugins::mkvmuxn::MkvMuxN;
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::rgvolume::RgVolume;
use g2g_plugins::taginject::TagInject;
use g2g_plugins::tsdemux::{TsDemuxN, TsStream};
use g2g_plugins::tsmuxn::TsMux;
use tagged_av::{demux, mp4_demuxer, mux, opening_tags, stream_of, tags, Ports, AUDIO, VIDEO};

fn movie() -> Tag {
    Tag::Title("Movie".into())
}

fn french() -> Tag {
    Tag::Language("fra".into())
}

fn untagged_streams() -> Vec<Vec<PipelinePacket>> {
    vec![stream_of(VIDEO), stream_of(AUDIO)]
}

fn assert_movie_in_french(container: &str, ports: &[Vec<PipelinePacket>; 2]) {
    let global = (tags(&[movie()]), TagScope::Global);
    let stream = (tags(&[french()]), TagScope::Stream);
    let audio = opening_tags(&ports[AUDIO]);
    assert!(
        opening_tags(&ports[VIDEO]).contains(&global),
        "{container}: {:?}",
        opening_tags(&ports[VIDEO])
    );
    assert!(
        audio.contains(&global) && audio.contains(&stream),
        "{container}: {audio:?}"
    );
    // a muxer pins an input's format at the first frame of any input
    for packets in ports {
        let first = |wanted: fn(&PipelinePacket) -> bool| packets.iter().position(wanted);
        let caps = first(|packet| matches!(packet, PipelinePacket::CapsChanged(_)));
        let tags = first(|packet| matches!(packet, PipelinePacket::Tags { .. }));
        assert!(caps < tags, "{container}: the tags come before the caps");
    }
    assert!(
        !opening_tags(&ports[VIDEO]).contains(&stream),
        "{container}: the audio language is on the video port"
    );
}

#[tokio::test]
async fn demuxers_send_the_file_tags_to_every_port_and_a_track_s_to_its_own() {
    let mkv = MkvMuxN::new(2)
        .with_tags(tags(&[movie()]))
        .with_track_tags(AUDIO, tags(&[french()]));
    let mkv = mux(mkv, untagged_streams()).await;
    let mut demuxer = MkvDemuxN::new(vec![MkvStream::H264, MkvStream::Aac]);
    let ports = demux(&mut demuxer, ByteStreamEncoding::Matroska, mkv).await;
    assert_movie_in_french("matroska", &ports);

    let ts = TsMux::new(2)
        .with_tags(tags(&[movie()]))
        .with_track_tags(AUDIO, tags(&[french()]));
    let ts = mux(ts, untagged_streams()).await;
    let mut demuxer = TsDemuxN::new(vec![TsStream::H264, TsStream::Aac]);
    let ports = demux(&mut demuxer, ByteStreamEncoding::MpegTs, ts).await;
    assert_movie_in_french("mpeg-ts", &ports);

    let flv = mux(
        FlvMuxN::new(2).with_tags(tags(&[movie()])),
        untagged_streams(),
    )
    .await;
    let mut demuxer = FlvDemuxN::new(&forwardable_ports(&flv));
    let ports = demux(&mut demuxer, ByteStreamEncoding::Flv, flv).await;
    for port in [VIDEO, AUDIO] {
        assert_eq!(
            opening_tags(&ports[port]),
            [(tags(&[movie()]), TagScope::Global)]
        );
    }
}

#[tokio::test]
async fn the_bus_gets_the_file_tags_once() {
    let mp4 = Mp4MuxN::new(2)
        .with_fragmented(false)
        .with_tags(tags(&[movie()]))
        .with_track_tags(AUDIO, tags(&[french()]));
    let mp4 = mux(mp4, untagged_streams()).await;
    let (bus, handle) = Bus::new(16);
    let mut demuxer = mp4_demuxer(&mp4);
    demuxer.set_bus(handle);
    let ports = demux(&mut demuxer, ByteStreamEncoding::Mp4, mp4).await;
    assert_movie_in_french("mp4", &ports);

    let mut posted = Vec::new();
    while let Some(message) = bus.try_recv() {
        if let BusMessage::Tag { tags, .. } = message {
            posted.push(tags);
        }
    }
    assert_eq!(posted, [tags(&[movie()])]);
}

fn gain(value: &str) -> Tag {
    Tag::from_key_value("REPLAYGAIN_TRACK_GAIN", value)
}

const FULL: f32 = 0.5;

struct Volume {
    element: RgVolume,
    received: Ports,
}

impl Volume {
    fn new(element: RgVolume) -> Self {
        let mut element = element;
        element
            .configure_pipeline(&Caps::Audio {
                format: AudioFormat::PcmF32Le,
                channels: 1,
                sample_rate: 48_000,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            })
            .unwrap();
        Self {
            element,
            received: Ports::default(),
        }
    }

    async fn send(&mut self, packet: PipelinePacket) {
        self.element
            .process(packet, &mut self.received)
            .await
            .unwrap();
    }

    async fn applied_db(&mut self) -> f64 {
        self.send(tagged_av::frame(FULL.to_le_bytes().to_vec(), 0))
            .await;
        let Some(PipelinePacket::DataFrame(frame)) = self.received.0[0].last() else {
            panic!("no frame came out");
        };
        let bytes = frame.domain.as_system_slice().unwrap();
        let sample = f32::from_le_bytes(bytes.try_into().unwrap());
        20.0 * f64::from(sample / FULL).log10()
    }
}

fn is_near(value: f64, expected: f64) -> bool {
    (value - expected).abs() < 0.001
}

#[tokio::test]
async fn rgvolume_applies_the_gain_of_the_stream_and_takes_it_out_of_the_tags() {
    let mut volume = Volume::new(RgVolume::new());
    assert!(is_near(volume.applied_db().await, 0.0));
    volume
        .send(PipelinePacket::Tags {
            tags: tags(&[movie(), gain("-6.50 dB")]),
            scope: TagScope::Stream,
        })
        .await;
    let Some(PipelinePacket::Tags {
        tags: passed_on, ..
    }) = volume.received.0[0].last()
    else {
        panic!("the other tags were dropped");
    };
    assert_eq!(*passed_on, tags(&[movie()]));
    assert!(is_near(volume.applied_db().await, -6.5));

    volume.send(PipelinePacket::Flush).await;
    assert!(is_near(volume.applied_db().await, -6.5));

    // gst's rgvolume forgets the gain at the end of the stream
    volume.send(PipelinePacket::Eos).await;
    assert!(is_near(volume.applied_db().await, 0.0));
}

#[tokio::test]
async fn the_tags_property_of_rgvolume_replaces_the_stream_s_gain() {
    let mut volume = Volume::new(RgVolume::new().with_tags(tags(&[gain("-2 dB")])));
    volume
        .send(PipelinePacket::Tags {
            tags: tags(&[gain("-6.50 dB")]),
            scope: TagScope::Stream,
        })
        .await;
    assert!(is_near(volume.applied_db().await, -2.0));
}

#[tokio::test]
async fn taginject_sends_its_tags_ahead_of_the_first_frame() {
    for (scope, expected) in [(None, TagScope::Stream), (Some("global"), TagScope::Global)] {
        let mut element = TagInject::new();
        element
            .set_property("tags", PropValue::Str("title=Movie".into()))
            .unwrap();
        if let Some(scope) = scope {
            element
                .set_property("scope", PropValue::Str(scope.into()))
                .unwrap();
        }
        element
            .configure_pipeline(&tagged_av::caps_of(VIDEO))
            .unwrap();
        let mut received = Ports::default();
        for packet in stream_of(VIDEO) {
            element.process(packet, &mut received).await.unwrap();
        }
        assert_eq!(opening_tags(&received.0[0]), [(tags(&[movie()]), expected)]);
    }
}
