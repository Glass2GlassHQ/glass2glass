// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2887: mp4mux's edit list skips the reorder delay of raw B-frame video, and
// dashsink, hlssink and the demuxers count presentation time from after it, as
// GPAC and Shaka Packager write the MPD of a track with an edit list.

#![cfg(all(
    feature = "hls",
    feature = "dash",
    feature = "http-server",
    feature = "mp4-cenc"
))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/splice_cue.rs"]
mod splice_cue;

use std::path::Path;

use dash_fixture::{
    aac_caps, audio_access_units, cmaf_mux, dash_sink, end_inputs, mux, read_mpd, template,
    work_dir,
};
use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, Dim, G2gError, MultiInputElement, MultiOutputElement,
    MultiOutputSink, OutputSink, PropValue, PushOutcome, Rate, Segment, VideoCodec,
};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::fmp4demux::Fmp4Demux;
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::hls::{parse, MediaPlaylist, Playlist};
use g2g_plugins::hlssink::HlsSink;
use g2g_plugins::hlssrc::HlsSrc;
use g2g_plugins::mp4demuxn::{Mp4DemuxN, Mp4Port};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::mpd::{parse_sidx, SegmentSource};
use hls_mux_fixture::{bytestream, frame, CaptureSink, NullSink};
use splice_cue::{splice_packet, time_signal};

type Fragments = Vec<(Vec<u8>, FrameTiming)>;

// one closed GOP of 12 frames at 30 fps, coded with a reorder depth of 2
const GOP: &[u8] = include_bytes!("fixtures/h264_64x48_bframes.h264");
const GOP_NS: u64 = 400_000_000;
const GOP_TICKS: u64 = 36_000;
const GOPS: usize = 8;
const AUDIO_FRAME_NS: u64 = 40_000_000;
const SPLICE_SECS: f64 = 1.6;
const SPLICE_TICKS: u64 = 144_000;
const TICK_NS: u64 = 1_000_000_000 / 90_000 + 1;

fn video_caps() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Fixed(64),
        height: Dim::Fixed(48),
        framerate: Rate::Fixed(30 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

async fn parsed_video() -> Fragments {
    let mut parser = H264Parse::reframing();
    parser.configure_pipeline(&video_caps()).unwrap();
    let mut parsed = CaptureSink::default();
    let stream = GOP.repeat(GOPS);
    for packet in [frame(stream, FrameTiming::default()), PipelinePacket::Eos] {
        parser.process(packet, &mut parsed).await.unwrap();
    }
    assert!(parsed
        .frames
        .windows(2)
        .any(|pair| pair[1].1.pts_ns < pair[0].1.pts_ns));
    parsed.frames
}

fn audio() -> Fragments {
    audio_access_units(GOPS * (GOP_NS / AUDIO_FRAME_NS) as usize)
}

async fn cmaf_tracks() -> [Fragments; 2] {
    [
        mux(cmaf_mux(), &video_caps(), &parsed_video().await).await,
        mux(
            cmaf_mux().with_fragment_duration_ms(300),
            &aac_caps(),
            &audio(),
        )
        .await,
    ]
}

async fn package(dir: &Path, properties: &[(&str, PropValue)], spliced: bool) {
    package_tracks(dir, properties, spliced, cmaf_tracks().await).await;
}

async fn package_tracks(
    dir: &Path,
    properties: &[(&str, PropValue)],
    spliced: bool,
    tracks: [Fragments; 2],
) {
    let mut sink: DashSink = dash_sink(dir, 2, 1);
    for (name, value) in properties {
        sink.set_property(name, value.clone()).unwrap();
    }
    for input in 0..2 {
        sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
    }
    if spliced {
        let cue = splice_packet(time_signal(SPLICE_SECS), 0);
        sink.process(0, cue, &mut NullSink).await.unwrap();
    }
    for (input, fragments) in tracks.into_iter().enumerate() {
        for (bytes, timing) in fragments {
            sink.process(input, frame(bytes, timing), &mut NullSink)
                .await
                .unwrap();
        }
    }
    end_inputs(&mut sink, 2).await;
}

#[tokio::test]
async fn the_mpd_timeline_starts_at_zero_for_both_tracks() {
    let dir = work_dir("m2887", "timeline");
    package(&dir, &[], false).await;
    let mpd = read_mpd(&dir);
    assert_eq!(mpd.duration_secs, 3.2);
    let sets = &mpd.periods[0].adaptation_sets;
    let video = template(&sets[0].representations[0]);
    let listed: Vec<(u64, u64)> = video
        .segments(mpd.duration_secs)
        .iter()
        .map(|segment| (segment.time, segment.duration))
        .collect();
    assert_eq!(
        listed,
        [
            (0, 3 * GOP_TICKS),
            (3 * GOP_TICKS, 3 * GOP_TICKS),
            (6 * GOP_TICKS, 2 * GOP_TICKS)
        ]
    );
    let audio = template(&sets[1].representations[0]);
    assert_eq!(audio.segments(mpd.duration_secs)[0].time, 0);
}

#[tokio::test]
async fn low_latency_segments_follow_the_presentation_times() {
    let dir = work_dir("m2887", "low-latency");
    let port = std::net::TcpListener::bind(("127.0.0.1", 0))
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let properties = [
        ("dynamic", PropValue::Bool(true)),
        ("low-latency", PropValue::Bool(true)),
        ("http-address", PropValue::Str("127.0.0.1".into())),
        ("http-port", PropValue::Uint(u64::from(port))),
    ];
    let [_, audio] = cmaf_tracks().await;
    let chunked = cmaf_mux().with_chunk_duration_ms(200);
    let video = mux(chunked, &video_caps(), &parsed_video().await).await;
    package_tracks(&dir, &properties, false, [video, audio]).await;
    let mpd = read_mpd(&dir);
    let video = template(&mpd.periods[0].adaptation_sets[0].representations[0]);
    assert_eq!(video.presentation_time_offset, 0);
    let starts: Vec<u64> = video
        .segments(mpd.duration_secs)
        .iter()
        .map(|segment| segment.time)
        .collect();
    assert_eq!(starts, [0, 3 * GOP_TICKS, 6 * GOP_TICKS]);
}

#[tokio::test]
async fn a_period_starts_at_the_presentation_time_of_its_keyframe() {
    let dir = work_dir("m2887", "periods");
    let properties = [
        ("splice-periods", PropValue::Bool(true)),
        ("scte-35", PropValue::Str("inband".into())),
    ];
    package(&dir, &properties, true).await;
    let mpd = read_mpd(&dir);
    let starts: Vec<f64> = mpd.periods.iter().map(|period| period.start_secs).collect();
    assert_eq!(starts, [0.0, SPLICE_SECS]);
    let video = template(&mpd.periods[1].adaptation_sets[0].representations[0]);
    assert_eq!(video.presentation_time_offset, SPLICE_TICKS);
    assert_eq!(video.segments(mpd.duration_secs)[0].time, SPLICE_TICKS);

    let first = std::fs::read(dir.join("video_0_00001.m4s")).unwrap();
    let emsg = first
        .windows(4)
        .position(|kind| kind == b"emsg")
        .expect("an emsg");
    // version and flags, timescale, then the 64-bit presentation time
    let at = emsg + 4 + 8;
    let time = u64::from_be_bytes(first[at..at + 8].try_into().unwrap());
    assert_eq!(time, SPLICE_TICKS);
}

#[tokio::test]
async fn the_on_demand_index_starts_at_zero() {
    let dir = work_dir("m2887", "on-demand");
    let profile = [("profile", PropValue::Str("on-demand".into()))];
    package(&dir, &profile, false).await;
    let mpd = read_mpd(&dir);
    let video = &mpd.periods[0].adaptation_sets[0].representations[0];
    let SegmentSource::Base(base) = &video.source else {
        panic!("on-demand addresses media through SegmentBase");
    };
    assert_eq!(base.presentation_time_offset, 0);
    let file = std::fs::read(dir.join("video_0.mp4")).unwrap();
    let index = &file[base.index_range.offset as usize..];
    // box header, version and flags, reference_ID and timescale
    let earliest = u64::from_be_bytes(index[20..28].try_into().unwrap());
    assert_eq!(earliest, 0);
    let ticks: u64 = parse_sidx(index)
        .unwrap()
        .entries
        .iter()
        .map(|entry| entry.duration)
        .sum();
    assert_eq!(ticks, GOPS as u64 * GOP_TICKS);
}

#[derive(Default)]
struct Packets(Vec<PipelinePacket>);

impl OutputSink for Packets {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.0.extend(packet_slot.take());
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

impl MultiOutputSink for RunningTimes {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.take(port, packet_slot.take().unwrap());
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        self.ports.len()
    }
}

struct RunningTimes {
    ports: Vec<(Segment, Vec<u64>)>,
}

impl RunningTimes {
    fn new(ports: usize) -> Self {
        Self {
            ports: vec![(Segment::new(), Vec::new()); ports],
        }
    }

    fn take(&mut self, port: usize, packet: PipelinePacket) {
        let (segment, times) = &mut self.ports[port];
        match packet {
            PipelinePacket::Segment(next) => *segment = next,
            PipelinePacket::DataFrame(frame) => {
                times.push(segment.base + frame.timing.pts_ns - segment.start);
            }
            _ => {}
        }
    }

    fn assert_match(&self, port: usize, source: &Fragments) {
        let times = &self.ports[port].1;
        assert_eq!(times.len(), source.len());
        for (time, (_, timing)) in times.iter().zip(source) {
            assert!(
                time.abs_diff(timing.pts_ns) <= TICK_NS,
                "port {port}: {time} is not {}",
                timing.pts_ns
            );
        }
    }
}

#[tokio::test]
async fn dashsrc_and_fmp4demux_play_each_frame_at_its_source_time() {
    let dir = work_dir("m2887", "dashsrc");
    package(&dir, &[("splice-periods", PropValue::Bool(true))], true).await;
    let mut source = DashSrc::new(format!("file://{}", url_path(&dir.join("dash.mpd"))));
    source
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut fetched = Packets::default();
    source.run(&mut fetched).await.unwrap();
    let mut demux = Fmp4Demux::new();
    demux
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut demuxed = Packets::default();
    for packet in fetched.0 {
        demux.process(packet, &mut demuxed).await.unwrap();
    }
    let mut played = RunningTimes::new(1);
    for packet in demuxed.0 {
        played.take(0, packet);
    }
    played.assert_match(0, &parsed_video().await);
}

fn url_path(path: &Path) -> String {
    let path = path.to_str().unwrap().replace('\\', "/");
    if path.starts_with('/') {
        path
    } else {
        format!("/{path}")
    }
}

async fn write_hls(dir: &Path, fragments: Fragments) -> MediaPlaylist {
    let at = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let mut sink = HlsSink::new(at("seg%05d.m4s"))
        .with_playlist_location(at("media.m3u8"))
        .with_init_location(at("init.mp4"))
        .with_target_duration(1)
        .with_playlist_length(0);
    let i_frames = PropValue::Str(at("iframes.m3u8"));
    sink.set_property("i-frame-playlist-location", i_frames)
        .unwrap();
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    for (bytes, timing) in fragments {
        sink.process(frame(bytes, timing), &mut NullSink)
            .await
            .unwrap();
    }
    sink.process(PipelinePacket::Eos, &mut NullSink)
        .await
        .unwrap();
    playlist(&dir.join("media.m3u8"))
}

fn playlist(path: &Path) -> MediaPlaylist {
    let text = std::fs::read_to_string(path).unwrap();
    let Playlist::Media(playlist) = parse(&text).unwrap() else {
        panic!("a media playlist: {text}");
    };
    playlist
}

fn durations_ms(playlist: &MediaPlaylist) -> Vec<u32> {
    playlist.segments.iter().map(|s| s.duration_ms).collect()
}

#[tokio::test]
async fn hls_segments_and_i_frames_last_whole_gops() {
    let dir = work_dir("m2887", "hls");
    let [video, _] = cmaf_tracks().await;
    let media = write_hls(&dir, video).await;
    assert_eq!(durations_ms(&media), [1200, 1200, 800]);
    let i_frames = playlist(&dir.join("iframes.m3u8"));
    assert_eq!(durations_ms(&i_frames), [400; GOPS]);
}

#[tokio::test]
async fn hlssrc_and_qtdemux_play_both_tracks_at_their_source_times() {
    let dir = work_dir("m2887", "hlssrc");
    let (video, audio) = (parsed_video().await, audio());
    let mut muxer = Mp4MuxN::new(2).with_fragment_duration_ms(1000);
    muxer.configure_pipeline(0, &video_caps()).unwrap();
    muxer.configure_pipeline(1, &aac_caps()).unwrap();
    let mut muxed = CaptureSink::default();
    for (input, units) in [&video, &audio].into_iter().enumerate() {
        for (bytes, timing) in units {
            muxer
                .process(input, frame(bytes.clone(), *timing), &mut muxed)
                .await
                .unwrap();
        }
        muxer
            .process(input, PipelinePacket::Eos, &mut muxed)
            .await
            .unwrap();
    }
    write_hls(&dir, muxed.frames).await;

    let mut source = HlsSrc::new(format!("file://{}", url_path(&dir.join("media.m3u8"))));
    source
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut fetched = Packets::default();
    source.run(&mut fetched).await.unwrap();
    let mut demux = Mp4DemuxN::new(vec![
        Mp4Port {
            track_id: 1,
            caps: video_caps(),
        },
        Mp4Port {
            track_id: 2,
            caps: aac_caps(),
        },
    ]);
    demux
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut played = RunningTimes::new(2);
    for packet in fetched.0.into_iter().chain([PipelinePacket::Eos]) {
        demux.process(packet, &mut played).await.unwrap();
    }
    played.assert_match(0, &video);
    played.assert_match(1, &audio);
}

// demuxed B frames arrive with a dts, ahead of the segment start by the reorder delay
#[tokio::test]
async fn a_remux_starts_b_frame_video_at_its_segment_start() {
    const DELAY_NS: u64 = 2 * GOP_NS / 12;
    const DELAY_MS: i32 = 66;
    let units: Fragments = parsed_video()
        .await
        .into_iter()
        .enumerate()
        .map(|(index, (bytes, timing))| {
            let moved = FrameTiming {
                pts_ns: timing.pts_ns + DELAY_NS,
                dts_ns: index as u64 * GOP_NS / 12,
                ..timing
            };
            (bytes, moved)
        })
        .collect();
    for fragmented in [true, false] {
        let mut muxer = Mp4MuxN::new(1);
        muxer
            .set_property("fragmented", PropValue::Bool(fragmented))
            .unwrap();
        muxer.configure_pipeline(0, &video_caps()).unwrap();
        let mut written = Packets::default();
        let segment = Segment {
            start: DELAY_NS,
            ..Segment::new()
        };
        let packets = [PipelinePacket::Segment(segment)]
            .into_iter()
            .chain(units.iter().map(|(bytes, t)| frame(bytes.clone(), *t)))
            .chain([PipelinePacket::Eos]);
        for packet in packets {
            muxer.process(0, packet, &mut written).await.unwrap();
        }
        // the fragmented layout writes its moov again at the end, with the length
        let last_moov = written
            .0
            .iter()
            .rev()
            .find_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) | PipelinePacket::Overwrite { frame, .. } => {
                    let bytes = frame.domain.as_system_slice()?;
                    let at = bytes.windows(4).position(|kind| kind == b"elst")?;
                    Some(bytes[at..at + 20].to_vec())
                }
                _ => None,
            })
            .expect("an edit list");
        let field = |at: usize| i32::from_be_bytes(last_moov[at..at + 4].try_into().unwrap());
        // the kind, version and flags and entry count, then the length in ms and the media time
        assert_eq!(field(12), (GOPS as u64 * GOP_NS / 1_000_000) as i32);
        assert!((field(16) / 90 - DELAY_MS).abs() <= 1);
    }
}
