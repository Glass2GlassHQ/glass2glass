// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::path::{Path, PathBuf};
use std::process::Command;

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::{
    AudioFormat, ByteStreamEncoding, Caps, MultiInputElement, OutputSink, PropValue, PushOutcome,
};
use g2g_plugins::dashsink::DashSink;
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::mpd::{parse, Mpd, Representation, SegmentSource, SegmentTemplate};

use crate::hls_mux_fixture::{bytestream, frame, CaptureSink, NullSink, FRAME_25FPS_NS};

pub(crate) const ADTS_FRAME: [u8; 8] = [0xFF, 0xF1, 0x4C, 0x80, 0x01, 0x00, 0xFC, 0x00];

pub(crate) fn aac_caps() -> Caps {
    Caps::Audio {
        format: AudioFormat::Aac,
        channels: 2,
        sample_rate: 48_000,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

pub(crate) fn work_dir(milestone: &str, name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("g2g-{milestone}-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub(crate) async fn mux(
    mut mux: impl MultiInputElement,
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

pub(crate) fn cmaf_mux() -> Mp4MuxN {
    Mp4MuxN::new(1)
        .with_cmaf(true)
        .with_fragment_duration_ms(1000)
}

pub(crate) fn audio_access_units(count: usize) -> Vec<(Vec<u8>, FrameTiming)> {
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

pub(crate) async fn feed(sink: &mut DashSink, inputs: &[Vec<(Vec<u8>, FrameTiming)>]) {
    feed_segments(sink, ByteStreamEncoding::IsoBmff, inputs).await;
}

pub(crate) async fn feed_segments(
    sink: &mut DashSink,
    encoding: ByteStreamEncoding,
    inputs: &[Vec<(Vec<u8>, FrameTiming)>],
) {
    for (input, frames) in inputs.iter().enumerate() {
        sink.configure_pipeline(input, &bytestream(encoding))
            .unwrap();
        for (bytes, timing) in frames {
            sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
                .await
                .unwrap();
        }
    }
}

pub(crate) async fn end_inputs(sink: &mut DashSink, inputs: usize) {
    for input in 0..inputs {
        sink.process(input, PipelinePacket::Eos, &mut NullSink)
            .await
            .unwrap();
    }
}

pub(crate) async fn package(sink: &mut DashSink, inputs: &[Vec<(Vec<u8>, FrameTiming)>]) {
    feed(sink, inputs).await;
    end_inputs(sink, inputs.len()).await;
}

pub(crate) fn dash_sink(dir: &Path, inputs: usize, target_duration_secs: u64) -> DashSink {
    let mut sink = DashSink::new(inputs);
    sink.set_property(
        "mpd-root-path",
        PropValue::Str(dir.to_string_lossy().into_owned()),
    )
    .unwrap();
    sink.set_property("target-duration", PropValue::Uint(target_duration_secs))
        .unwrap();
    sink
}

pub(crate) fn read_mpd(dir: &Path) -> Mpd {
    parse(&std::fs::read_to_string(dir.join("dash.mpd")).unwrap()).unwrap()
}

pub(crate) fn template(representation: &Representation) -> &SegmentTemplate {
    let SegmentSource::Template(template) = &representation.source else {
        panic!("dashsink addresses segments by template");
    };
    template
}

// the init segment then every segment the timeline lists, in order
pub(crate) fn listed_bytes(dir: &Path, mpd: &Mpd, representation: &Representation) -> Vec<u8> {
    let template = template(representation);
    let init = template.init_url(&representation.id).unwrap();
    let mut bytes = std::fs::read(dir.join(init)).unwrap();
    for segment in template.segments(mpd.duration_secs) {
        let url = template.media_url(&representation.id, segment);
        bytes.extend(std::fs::read(dir.join(url)).unwrap());
    }
    bytes
}

pub(crate) fn media_files(dir: &Path, id: &str) -> usize {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            name.starts_with(&format!("{id}_")) && name.ends_with(".m4s")
        })
        .count()
}

pub(crate) fn concat(frames: &[(Vec<u8>, FrameTiming)]) -> Vec<u8> {
    frames.iter().flat_map(|(bytes, _)| bytes.clone()).collect()
}

#[derive(Default)]
pub(crate) struct Body(pub(crate) Vec<u8>);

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

// ffmpeg writes an access unit delimiter ahead of every access unit with aud=1
pub(crate) fn split_access_units(stream: &[u8], frame_ns: u64) -> Vec<(Vec<u8>, FrameTiming)> {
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

pub(crate) fn ffmpeg_encode(dir: &Path, name: &str, args: &[&str]) -> Vec<u8> {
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

// one half-second cue at the start of every second
pub(crate) fn text_cues(seconds: usize) -> Vec<(Vec<u8>, FrameTiming)> {
    (0..seconds as u64)
        .map(|second| {
            (
                format!("cue {second}").into_bytes(),
                FrameTiming {
                    pts_ns: second * 1_000_000_000,
                    dts_ns: second * 1_000_000_000,
                    duration_ns: 500_000_000,
                    ..FrameTiming::default()
                },
            )
        })
        .collect()
}
