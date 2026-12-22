// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, CaptureSink};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{aac_caps, audio_access_units, cmaf_mux, concat};

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{
    ByteStreamEncoding, G2gError, MultiInputElement, MultiOutputElement, MultiOutputSink,
    PushOutcome, Segment,
};
use g2g_plugins::mp4demuxn::{Mp4DemuxN, Mp4Port};
use g2g_plugins::mp4muxn::Mp4MuxN;

const MS: u64 = 1_000_000;
// the first PES timestamp tsmux and ffmpeg write
const SEGMENT_START_MS: u64 = 1400;
const VIDEO_LATENESS_MS: u64 = 180;
const REORDER_DELAY_MS: u64 = 80;
const VIDEO_TICKS_PER_MS: u64 = 90;
const EMPTY_EDIT: u32 = u32::MAX;

type AccessUnits = Vec<(Vec<u8>, FrameTiming)>;

fn starting_at(units: AccessUnits, start_ms: u64) -> AccessUnits {
    units
        .into_iter()
        .map(|(bytes, timing)| {
            let pts_ns = timing.pts_ns + start_ms * MS;
            let timing = FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                ..timing
            };
            (bytes, timing)
        })
        .collect()
}

fn late_video() -> AccessUnits {
    starting_at(synthetic_aus(2), SEGMENT_START_MS + VIDEO_LATENESS_MS)
}

async fn mux_tracks(mut mux: Mp4MuxN, video: &AccessUnits, audio: Option<&AccessUnits>) -> Vec<u8> {
    let mut out = CaptureSink::default();
    let inputs: Vec<_> = [(h264_caps(), Some(video)), (aac_caps(), audio)]
        .into_iter()
        .filter_map(|(caps, units)| Some((caps, units?)))
        .collect();
    for (input, (caps, _)) in inputs.iter().enumerate() {
        mux.configure_pipeline(input, caps).unwrap();
        let segment = Segment {
            start: SEGMENT_START_MS * MS,
            ..Segment::new()
        };
        mux.process(input, PipelinePacket::Segment(segment), &mut out)
            .await
            .unwrap();
    }
    for (input, (_, units)) in inputs.iter().enumerate() {
        for (bytes, timing) in units.iter() {
            mux.process(input, frame(bytes.clone(), *timing), &mut out)
                .await
                .unwrap();
        }
    }
    for input in 0..inputs.len() {
        mux.process(input, PipelinePacket::Eos, &mut out)
            .await
            .unwrap();
    }
    concat(&out.frames)
}

fn payloads<'a>(file: &'a [u8], kind: &'a [u8; 4]) -> impl Iterator<Item = &'a [u8]> {
    file.windows(4)
        .enumerate()
        .filter(move |(_, window)| *window == kind)
        .map(|(at, _)| &file[at + 4..])
}

fn be32(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn first_decode_time(file: &[u8], track_id: u32) -> u64 {
    let fragment = payloads(file, b"tfhd")
        .find(|tfhd| be32(tfhd, 4) == track_id)
        .expect("a fragment of the track");
    let tfdt = payloads(fragment, b"tfdt").next().unwrap();
    u64::from_be_bytes(tfdt[4..12].try_into().unwrap())
}

// segment duration and media time of each entry
fn edit_lists(file: &[u8]) -> Vec<Vec<(u32, u32)>> {
    payloads(file, b"elst")
        .map(|elst| {
            (0..be32(elst, 4) as usize)
                .map(|entry| (be32(elst, 8 + 12 * entry), be32(elst, 12 + 12 * entry)))
                .collect()
        })
        .collect()
}

#[tokio::test]
async fn a_cmaf_track_counts_from_its_segment_start() {
    let file = mux_tracks(cmaf_mux(), &late_video(), None).await;
    assert_eq!(
        first_decode_time(&file, 1),
        VIDEO_LATENESS_MS * VIDEO_TICKS_PER_MS
    );
}

#[tokio::test]
async fn a_late_track_in_a_fragmented_file_starts_after_the_first_one() {
    let audio = starting_at(audio_access_units(50), SEGMENT_START_MS);
    let file = mux_tracks(Mp4MuxN::new(2), &late_video(), Some(&audio)).await;
    assert_eq!(
        first_decode_time(&file, 1),
        VIDEO_LATENESS_MS * VIDEO_TICKS_PER_MS
    );
    assert_eq!(first_decode_time(&file, 2), 0);
}

#[tokio::test]
async fn the_lateness_every_track_shares_is_left_out() {
    let audio = starting_at(audio_access_units(50), SEGMENT_START_MS + VIDEO_LATENESS_MS);
    let file = mux_tracks(Mp4MuxN::new(2), &late_video(), Some(&audio)).await;
    assert_eq!(first_decode_time(&file, 1), 0);
    assert_eq!(first_decode_time(&file, 2), 0);
}

#[tokio::test]
async fn a_late_track_in_a_progressive_file_has_an_empty_edit() {
    let video = late_video();
    let audio = starting_at(audio_access_units(50), SEGMENT_START_MS);
    let mux = Mp4MuxN::new(2).with_fragmented(false);
    let file = mux_tracks(mux, &video, Some(&audio)).await;
    let video_ms = (video
        .iter()
        .map(|(_, timing)| timing.duration_ns)
        .sum::<u64>()
        / MS) as u32;
    assert_eq!(
        edit_lists(&file),
        [[(VIDEO_LATENESS_MS as u32, EMPTY_EDIT), (video_ms, 0)]]
    );
    let mvhd = payloads(&file, b"mvhd").next().unwrap();
    assert_eq!(be32(mvhd, 16), VIDEO_LATENESS_MS as u32 + video_ms);
}

fn presented_after_decoding(units: AccessUnits) -> AccessUnits {
    units
        .into_iter()
        .map(|(bytes, timing)| {
            let pts_ns = timing.dts_ns + REORDER_DELAY_MS * MS;
            (bytes, FrameTiming { pts_ns, ..timing })
        })
        .collect()
}

#[tokio::test]
async fn a_late_reordered_track_has_its_reorder_delay_in_the_empty_edit() {
    let video = presented_after_decoding(late_video());
    let audio = starting_at(audio_access_units(50), SEGMENT_START_MS);
    let mux = Mp4MuxN::new(2).with_fragmented(false);
    let file = mux_tracks(mux, &video, Some(&audio)).await;
    let [empty, media] = edit_lists(&file)[0][..] else {
        panic!("an empty edit and a media edit");
    };
    let lateness_ms = VIDEO_LATENESS_MS + REORDER_DELAY_MS;
    assert_eq!(empty, (lateness_ms as u32, EMPTY_EDIT));
    assert_eq!(media.1, (REORDER_DELAY_MS * VIDEO_TICKS_PER_MS) as u32);
    assert_eq!(first_played_ms(file).await, [lateness_ms, 0]);
}

#[tokio::test]
async fn a_lone_reordered_track_starts_at_zero() {
    let video = presented_after_decoding(late_video());
    let mux = Mp4MuxN::new(1).with_fragmented(false);
    let file = mux_tracks(mux, &video, None).await;
    let [media] = edit_lists(&file)[0][..] else {
        panic!("one media edit");
    };
    assert_eq!(media.1, (REORDER_DELAY_MS * VIDEO_TICKS_PER_MS) as u32);
}

#[derive(Default)]
struct FirstRunningTimes([(Segment, Option<u64>); 2]);

impl MultiOutputSink for FirstRunningTimes {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        let (segment, first_ns) = &mut self.0[port];
        match packet_slot.take() {
            Some(PipelinePacket::Segment(next)) => *segment = next,
            Some(PipelinePacket::DataFrame(frame)) => {
                let running_ns = segment.to_running_time(frame.timing.pts_ns);
                first_ns.get_or_insert(running_ns.expect("a frame inside the segment"));
            }
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        self.0.len()
    }
}

async fn first_played_ms(file: Vec<u8>) -> [u64; 2] {
    let mut demux = Mp4DemuxN::new(vec![
        Mp4Port {
            track_id: 1,
            caps: h264_caps(),
        },
        Mp4Port {
            track_id: 2,
            caps: aac_caps(),
        },
    ]);
    demux
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut played = FirstRunningTimes::default();
    for packet in [frame(file, FrameTiming::default()), PipelinePacket::Eos] {
        demux.process(packet, &mut played).await.unwrap();
    }
    played.0.map(|(_, first_ns)| first_ns.unwrap() / MS)
}

#[tokio::test]
async fn the_demuxer_plays_a_late_track_late() {
    let audio = starting_at(audio_access_units(50), SEGMENT_START_MS);
    for fragmented in [false, true] {
        let mux = Mp4MuxN::new(2).with_fragmented(fragmented);
        let file = mux_tracks(mux, &late_video(), Some(&audio)).await;
        let played_ms = first_played_ms(file).await;
        assert_eq!(played_ms, [VIDEO_LATENESS_MS, 0], "fragmented {fragmented}");
    }
}
