// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{audio_access_units, dash_sink, end_inputs, read_mpd, work_dir};
#[path = "common/ts_av_fixture.rs"]
mod ts_av_fixture;
use ts_av_fixture::{mux_av_ts, with_parameter_sets};
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{segmentation_descriptor, splice_packet, time_signal, time_signal_with};

use std::path::Path;

use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue};

const GOPS: usize = 6;
const SECOND_NS: u64 = 1_000_000_000;
const INBAND_SCHEME: &str = "urn:scte:scte35:2013:bin";
const PACKET_LEN: usize = 188;
const EVENT_PID: u16 = 0x0004;

// a segment a second, with each cue sent in the segment of its second
async fn package(dir: &Path, signalling: &str, cues: &[(u64, Vec<u8>)]) {
    let units = with_parameter_sets(synthetic_aus(GOPS));
    let media = mux_av_ts(&units, &audio_access_units(GOPS * GOP)).await;
    let mut sink = dash_sink(dir, 1, 1);
    sink.set_property("scte-35", PropValue::Str(signalling.into()))
        .unwrap();
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    let mut cues = cues.iter().peekable();
    for (bytes, timing) in media {
        // half a second into the segment, so the cue is not at its edge
        while let Some((second, section)) =
            cues.next_if(|(second, _)| timing.pts_ns >= second * SECOND_NS + SECOND_NS / 2)
        {
            let cue = splice_packet(section.clone(), second * SECOND_NS + SECOND_NS / 2);
            sink.process(0, cue, &mut NullSink).await.unwrap();
        }
        sink.process(0, frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    end_inputs(&mut sink, 1).await;
}

fn segment(dir: &Path, number: usize) -> Vec<u8> {
    let file = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| {
            path.to_string_lossy()
                .ends_with(&format!("_{number:05}.ts"))
        })
        .unwrap();
    std::fs::read(file).unwrap()
}

fn pid(packet: &[u8]) -> u16 {
    u16::from_be_bytes([packet[1] & 0x1F, packet[2]])
}

fn version_0_emsg(delta: u32, duration: u32, id: u32, section: &[u8]) -> Vec<u8> {
    let mut emsg = b"\0\0\0\0emsg\0\0\0\0".to_vec();
    emsg.extend_from_slice(INBAND_SCHEME.as_bytes());
    emsg.extend_from_slice(b"\0\0");
    for field in [90_000, delta, duration, id] {
        emsg.extend_from_slice(&field.to_be_bytes());
    }
    emsg.extend_from_slice(section);
    let size = (emsg.len() as u32).to_be_bytes();
    emsg[..4].copy_from_slice(&size);
    emsg
}

#[tokio::test]
async fn events_go_in_packets_ahead_of_the_segment_that_was_open() {
    let plain = work_dir("m2905", "none");
    package(&plain, "none", &[]).await;
    let dir = work_dir("m2905", "inband");
    // enough descriptors that the box needs several packets
    let long = time_signal_with(3.0, &vec![segmentation_descriptor(Some(2.0), 0); 12]);
    let short = time_signal(4.25);
    package(&dir, "inband", &[(1, long.clone()), (3, short.clone())]).await;

    let mpd = read_mpd(&dir);
    let set = &mpd.periods[0].adaptation_sets[0];
    assert_eq!(set.inband_event_streams[0].scheme_id_uri, INBAND_SCHEME);
    assert!(mpd.periods[0].event_streams.is_empty());

    let mut counters = Vec::new();
    for number in 1..=GOPS {
        // segment 2 opens at 1 s and segment 4 at 3 s
        let expected = match number {
            2 => version_0_emsg(180_000, 180_000, 1, &long),
            4 => version_0_emsg(112_500, u32::MAX, 2, &short),
            _ => Vec::new(),
        };
        let bytes = segment(&dir, number);
        let packets: Vec<&[u8]> = bytes.chunks(PACKET_LEN).collect();
        let (events, media) = packets.split_at(
            packets
                .iter()
                .position(|packet| pid(packet) != EVENT_PID)
                .unwrap(),
        );
        assert!(
            media.concat() == segment(&plain, number),
            "segment {number}"
        );
        let mut message = Vec::new();
        for (index, packet) in events.iter().enumerate() {
            assert_eq!(packet[1] & 0x40 != 0, index == 0, "payload unit start");
            counters.push(packet[3] & 0x0F);
            let payload_at = match packet[3] & 0x20 {
                0 => 4,
                _ => 5 + usize::from(packet[4]),
            };
            message.extend_from_slice(&packet[payload_at..]);
        }
        assert_eq!(message, expected, "segment {number}");
    }
    assert!(counters.len() > 2, "the first box needs several packets");
    let in_sequence: Vec<u8> = (0..counters.len() as u8).collect();
    assert_eq!(counters, in_sequence);
}
