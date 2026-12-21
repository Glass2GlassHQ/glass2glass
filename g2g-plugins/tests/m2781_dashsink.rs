// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// the dashsrc round trip builds file URLs from unix paths
#![cfg(all(unix, feature = "dash"))]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{
    bytestream, frame, h264_caps, synthetic_aus, CaptureSink, NullSink, FRAME_25FPS_NS, GOP,
};
#[path = "common/ffprobe_tool.rs"]
mod ffprobe_tool;
use ffprobe_tool::have_ffprobe;

use std::path::{Path, PathBuf};
use std::process::Command;

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::graph::NodeKind;
use g2g_core::runtime::{parse_launch, SourceLoop};
use g2g_core::{
    AudioFormat, ByteStreamEncoding, Caps, MultiInputElement, OutputSink, PropValue, PushOutcome,
};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::mpd::{parse, Mpd, Representation, SegmentSource, SegmentTemplate};
use g2g_plugins::registry::default_registry;

const ADTS_FRAME: [u8; 8] = [0xFF, 0xF1, 0x4C, 0x80, 0x01, 0x00, 0xFC, 0x00];
const TARGET_DURATION_SECS: u64 = 2;
const GOPS: usize = 6;

fn aac_caps() -> Caps {
    Caps::Audio {
        format: AudioFormat::Aac,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

fn work_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("g2g-m2781-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

async fn mux(
    mut mux: Mp4MuxN,
    caps: &Caps,
    access_units: &[(Vec<u8>, FrameTiming)],
) -> Vec<(Vec<u8>, FrameTiming)> {
    mux.configure_pipeline(0, caps).unwrap();
    let mut sink = CaptureSink::default();
    for (bytes, timing) in access_units {
        mux.process(0, frame(bytes.clone(), *timing), &mut sink)
            .await
            .unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    sink.frames
}

fn cmaf_mux() -> Mp4MuxN {
    Mp4MuxN::new(1)
        .with_cmaf(true)
        .with_fragment_duration_ms(1000)
}

fn audio_access_units(count: usize) -> Vec<(Vec<u8>, FrameTiming)> {
    (0..count as u64)
        .map(|index| {
            (
                ADTS_FRAME.to_vec(),
                FrameTiming {
                    pts_ns: index * FRAME_25FPS_NS,
                    duration_ns: FRAME_25FPS_NS,
                    keyframe: true,
                    ..FrameTiming::default()
                },
            )
        })
        .collect()
}

async fn package(sink: &mut DashSink, inputs: &[Vec<(Vec<u8>, FrameTiming)>]) {
    let mut out = NullSink;
    for (input, frames) in inputs.iter().enumerate() {
        sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
        for (bytes, timing) in frames {
            sink.process(input, frame(bytes.clone(), *timing), &mut out)
                .await
                .unwrap();
        }
    }
    for input in 0..inputs.len() {
        sink.process(input, PipelinePacket::Eos, &mut out)
            .await
            .unwrap();
    }
}

fn dash_sink(dir: &Path, inputs: usize) -> DashSink {
    let mut sink = DashSink::new(inputs);
    sink.set_property(
        "mpd-root-path",
        PropValue::Str(dir.to_string_lossy().into_owned()),
    )
    .unwrap();
    sink.set_property("target-duration", PropValue::Uint(TARGET_DURATION_SECS))
        .unwrap();
    sink
}

fn read_mpd(dir: &Path) -> Mpd {
    parse(&std::fs::read_to_string(dir.join("dash.mpd")).unwrap()).unwrap()
}

fn template(representation: &Representation) -> &SegmentTemplate {
    let SegmentSource::Template(template) = &representation.source else {
        panic!("dashsink addresses segments by template");
    };
    template
}

// the init segment then every segment the timeline lists, in order
fn listed_bytes(dir: &Path, mpd: &Mpd, representation: &Representation) -> Vec<u8> {
    let template = template(representation);
    let init = template.init_url(&representation.id).unwrap();
    let mut bytes = std::fs::read(dir.join(init)).unwrap();
    for segment in template.segments(mpd.duration_secs) {
        let url = template.media_url(&representation.id, segment);
        bytes.extend(std::fs::read(dir.join(url)).unwrap());
    }
    bytes
}

fn media_files(dir: &Path, id: &str) -> usize {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            name.starts_with(&format!("{id}_")) && name.ends_with(".m4s")
        })
        .count()
}

fn concat(frames: &[(Vec<u8>, FrameTiming)]) -> Vec<u8> {
    frames.iter().flat_map(|(bytes, _)| bytes.clone()).collect()
}

#[tokio::test]
async fn av_vod_timeline_lists_every_segment_on_disk() {
    let dir = work_dir("av");
    let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
    let audio = mux(cmaf_mux(), &aac_caps(), &audio_access_units(GOPS * GOP)).await;
    let mut sink = dash_sink(&dir, 2);
    package(&mut sink, &[video.clone(), audio.clone()]).await;

    let mpd = read_mpd(&dir);
    assert!(!mpd.dynamic);
    assert_eq!(mpd.min_buffer_time_secs, Some(2.0));
    let representations = &mpd.periods[0].representations;
    assert_eq!(representations.len(), 2);
    let (video_rep, audio_rep) = (&representations[0], &representations[1]);
    assert_eq!(video_rep.id, "video_0");
    assert_eq!(video_rep.codecs.as_deref(), Some("avc1.42001E"));
    assert_eq!(video_rep.mime_type.as_deref(), Some("video/mp4"));
    assert_eq!(audio_rep.id, "audio_1");
    assert_eq!(audio_rep.codecs.as_deref(), Some("mp4a.40.2"));
    assert!(video_rep.bandwidth > 0 && audio_rep.bandwidth > 0);

    // every segment holds two one-second GOPs
    let video_template = template(video_rep);
    let segments = video_template.segments(mpd.duration_secs);
    let segment_ticks = TARGET_DURATION_SECS * u64::from(video_template.timescale);
    assert_eq!(segments.len(), GOPS / TARGET_DURATION_SECS as usize);
    for (index, segment) in segments.iter().enumerate() {
        assert_eq!(segment.time, index as u64 * segment_ticks);
        assert_eq!(segment.duration, segment_ticks);
    }
    assert_eq!(media_files(&dir, "video_0"), segments.len());
    assert_eq!(listed_bytes(&dir, &mpd, video_rep), concat(&video));

    let audio_segments = template(audio_rep).segments(mpd.duration_secs);
    for pair in audio_segments.windows(2) {
        assert_eq!(pair[1].time, pair[0].time + pair[0].duration);
    }
    assert_eq!(media_files(&dir, "audio_1"), audio_segments.len());
    assert_eq!(listed_bytes(&dir, &mpd, audio_rep), concat(&audio));
}

#[derive(Default)]
struct Body(Vec<u8>);

impl OutputSink for Body {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, g2g_core::G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            self.0
                .extend_from_slice(frame.domain.as_system_slice().unwrap());
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

#[tokio::test]
async fn dashsrc_plays_back_the_muxer_output() {
    let dir = work_dir("dashsrc");
    let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
    let mut sink = dash_sink(&dir, 1);
    package(&mut sink, std::slice::from_ref(&video)).await;

    let mut src = DashSrc::new(format!("file://{}", dir.join("dash.mpd").display()));
    src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut body = Body::default();
    src.run(&mut body).await.unwrap();
    assert_eq!(body.0, concat(&video));
}

#[tokio::test]
async fn rejects_input_that_is_not_a_cmaf_track_file() {
    let dir = work_dir("not-cmaf");
    let plain = mux(
        Mp4MuxN::new(1).with_fragment_duration_ms(1000),
        &h264_caps(),
        &synthetic_aus(1),
    )
    .await;
    let mut sink = dash_sink(&dir, 1);
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let (bytes, timing) = plain[0].clone();
    assert!(sink
        .process(0, frame(bytes, timing), &mut NullSink)
        .await
        .is_err());

    // a two-track file stays rejected even when its ftyp claims CMAF
    let mut two_tracks = Mp4MuxN::new(2).with_fragment_duration_ms(1000);
    two_tracks.configure_pipeline(0, &h264_caps()).unwrap();
    two_tracks.configure_pipeline(1, &aac_caps()).unwrap();
    let mut captured = CaptureSink::default();
    for ((video, video_timing), (audio, audio_timing)) in
        synthetic_aus(1).into_iter().zip(audio_access_units(GOP))
    {
        two_tracks
            .process(0, frame(video, video_timing), &mut captured)
            .await
            .unwrap();
        two_tracks
            .process(1, frame(audio, audio_timing), &mut captured)
            .await
            .unwrap();
    }
    for input in 0..2 {
        two_tracks
            .process(input, PipelinePacket::Eos, &mut captured)
            .await
            .unwrap();
    }
    let (mut bytes, timing) = captured.frames[0].clone();
    // ftyp major brand at bytes 8..12
    assert_eq!(&bytes[4..8], b"ftyp");
    bytes[8..12].copy_from_slice(b"cmfc");
    let mut sink = dash_sink(&dir, 1);
    sink.configure_pipeline(0, &bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    assert!(sink
        .process(0, frame(bytes, timing), &mut NullSink)
        .await
        .is_err());
}

// ffmpeg writes an access unit delimiter ahead of every access unit with aud=1
fn split_access_units(stream: &[u8], frame_ns: u64) -> Vec<(Vec<u8>, FrameTiming)> {
    const DELIMITER: [u8; 5] = [0, 0, 0, 1, 0x09];
    let starts: Vec<usize> = stream
        .windows(DELIMITER.len())
        .enumerate()
        .filter(|(_, window)| *window == DELIMITER)
        .map(|(at, _)| at)
        .collect();
    let ends = starts.iter().skip(1).copied().chain([stream.len()]);
    starts
        .iter()
        .zip(ends)
        .enumerate()
        .map(|(index, (&start, end))| {
            let bytes = stream[start..end].to_vec();
            let idr = bytes
                .windows(4)
                .any(|window| window[..3] == [0, 0, 1] && window[3] & 0x1F == 5);
            let pts_ns = index as u64 * frame_ns;
            (
                bytes,
                FrameTiming {
                    pts_ns,
                    dts_ns: pts_ns,
                    duration_ns: frame_ns,
                    keyframe: idr,
                    ..FrameTiming::default()
                },
            )
        })
        .collect()
}

// ADTS frame_length is 13 bits starting at bit 30 of the header
fn split_adts(stream: &[u8], frame_ns: u64) -> Vec<(Vec<u8>, FrameTiming)> {
    let mut frames = Vec::new();
    let mut at = 0usize;
    while at + 7 <= stream.len() {
        let header = &stream[at..];
        let length = (usize::from(header[3] & 0x03) << 11)
            | (usize::from(header[4]) << 3)
            | usize::from(header[5] >> 5);
        let pts_ns = frames.len() as u64 * frame_ns;
        frames.push((
            stream[at..at + length].to_vec(),
            FrameTiming {
                pts_ns,
                duration_ns: frame_ns,
                keyframe: true,
                ..FrameTiming::default()
            },
        ));
        at += length;
    }
    frames
}

fn ffmpeg_encode(dir: &Path, name: &str, args: &[&str]) -> Vec<u8> {
    let path = dir.join(name);
    let status = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error"])
        .args(args)
        .arg(&path)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg wrote {name}");
    std::fs::read(path).unwrap()
}

// CI runners have no ffmpeg or ffprobe, so this skips there
#[tokio::test]
async fn ffprobe_counts_every_frame_through_the_mpd() {
    if !have_ffprobe() {
        eprintln!("skipping: no ffprobe");
        return;
    }
    let dir = work_dir("ffprobe");
    const VIDEO_FRAMES: usize = 60;
    const VIDEO_FRAME_NS: u64 = 1_000_000_000 / 30;
    let h264 = ffmpeg_encode(
        &dir,
        "source.h264",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=30:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-bf",
            "0",
            "-g",
            "30",
            "-x264-params",
            "aud=1",
            "-f",
            "h264",
        ],
    );
    let aac = ffmpeg_encode(
        &dir,
        "source.aac",
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-f",
            "adts",
        ],
    );
    let video_units = split_access_units(&h264, VIDEO_FRAME_NS);
    assert_eq!(video_units.len(), VIDEO_FRAMES);
    // AAC frames hold 1024 samples
    let audio_units = split_adts(&aac, 1024 * 1_000_000_000 / 48_000);
    let video_caps = Caps::CompressedVideo {
        codec: g2g_core::VideoCodec::H264,
        width: g2g_core::Dim::Fixed(320),
        height: g2g_core::Dim::Fixed(240),
        framerate: g2g_core::Rate::Fixed(30 << 16),
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    };
    let video = mux(cmaf_mux(), &video_caps, &video_units).await;
    let audio = mux(cmaf_mux(), &aac_caps(), &audio_units).await;
    let mut sink = dash_sink(&dir, 2);
    package(&mut sink, &[video, audio]).await;

    let output = Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-show_entries"])
        .args(["stream=codec_name,nb_read_frames", "-of", "csv=p=0"])
        .arg(dir.join("dash.mpd"))
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let report = String::from_utf8(output.stdout).unwrap();
    // the dash demuxer lists each stream again under its program
    let mut counts: Vec<&str> = report.lines().filter(|line| !line.is_empty()).collect();
    counts.sort_unstable();
    counts.dedup();
    assert_eq!(
        counts,
        [
            format!("aac,{}", audio_units.len()),
            format!("h264,{VIDEO_FRAMES}")
        ]
    );
}

#[test]
fn launch_line_builds_one_terminal_fan_in() {
    let graph = parse_launch(
        &default_registry(),
        "filesrc location=a.h264 ! h264parse ! mp4mux cmaf=true ! d.  \
         filesrc location=a.aac ! aacparse ! mp4mux cmaf=true ! d.  \
         dashsink name=d mpd-root-path=/tmp target-duration=4",
    )
    .unwrap()
    .finish()
    .unwrap();
    let fan_ins: Vec<NodeKind> = graph
        .topo()
        .iter()
        .map(|&node| graph.kind(node))
        .filter(|kind| matches!(kind, NodeKind::FaninSink(_)))
        .collect();
    assert_eq!(fan_ins, [NodeKind::FaninSink(2)]);
}
