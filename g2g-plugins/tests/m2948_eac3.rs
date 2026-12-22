// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// The fixtures are ffmpeg encodes of a sine, and the containers ffmpeg remuxes of the first one:
//   ffmpeg -f lavfi -i sine=frequency=440:duration=0.32:sample_rate=48000 -ac 6 -c:a eac3 -b:a 192k eac3_5_1_48000.eac3
//   ffmpeg -f lavfi -i sine=frequency=440:duration=0.1:sample_rate=32000 -ac 1 -c:a eac3 -b:a 1500k -frames:a 6 eac3_two_blocks_32000.eac3
//   ffmpeg -i eac3_5_1_48000.eac3 -c copy [-mpegts_flags system_b] eac3_5_1_48000[_dvb]_ffmpeg.{mp4,mka,ts}
#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use std::path::{Path, PathBuf};

use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, AudioFormat, Caps, FrameTiming, G2gError, OutputSink, PipelinePacket, PushOutcome,
};
use g2g_plugins::ac3parse::Ac3Parse;
use g2g_plugins::typefind::sniff_caps;

const ELEMENTARY: &str = "eac3_5_1_48000.eac3";
const TWO_BLOCK_FRAMES: &str = "eac3_two_blocks_32000.eac3";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(fixture(name)).expect("the fixture is checked in")
}

fn output(name: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("m2948");
    std::fs::create_dir_all(&directory).expect("scratch directory");
    directory.join(name)
}

fn run(line: &str) {
    g2g_launch::checksum_lines(&g2g_launch::launch(&[], line));
}

fn demuxed(container: &Path, demuxer: &str) -> Vec<u8> {
    let elementary = output(&format!(
        "{}.eac3",
        container.file_name().unwrap().to_string_lossy()
    ));
    run(&format!(
        "filesrc location={} ! {demuxer} stream=eac3 ! filesink location={}",
        container.display(),
        elementary.display()
    ));
    std::fs::read(elementary).expect("the demuxer wrote its output")
}

#[test]
fn ffmpeg_containers_give_the_elementary_stream_back() {
    for (container, demuxer) in [
        ("eac3_5_1_48000_ffmpeg.mp4", "qtdemux"),
        ("eac3_5_1_48000_ffmpeg.mka", "matroskademux"),
        ("eac3_5_1_48000_dvb_ffmpeg.ts", "tsdemux"),
    ] {
        assert!(
            demuxed(&fixture(container), demuxer) == read(ELEMENTARY),
            "{container}"
        );
    }
}

#[test]
fn each_muxer_carries_every_access_unit() {
    for (muxer, demuxer, extension) in [
        ("mp4mux", "qtdemux", "mp4"),
        ("matroskamux", "matroskademux", "mka"),
        ("mpegtsmux", "tsdemux", "ts"),
    ] {
        for source in [ELEMENTARY, TWO_BLOCK_FRAMES] {
            let remux = output(&format!("{source}.{extension}"));
            run(&format!(
                "filesrc location={} ! typefind ! ac3parse ! {muxer} ! filesink location={}",
                fixture(source).display(),
                remux.display()
            ));
            assert!(
                demuxed(&remux, demuxer) == read(source),
                "{source} through {muxer}"
            );
        }
    }
}

fn dec3_payload(mp4: &[u8]) -> &[u8] {
    let fourcc = mp4
        .windows(4)
        .position(|window| window == b"dec3")
        .expect("the file has a dec3 box");
    let size = u32::from_be_bytes(mp4[fourcc - 4..fourcc].try_into().unwrap()) as usize;
    &mp4[fourcc + 4..fourcc - 4 + size]
}

#[test]
fn mp4mux_writes_the_dec3_ffmpeg_writes() {
    let remux = output("dec3.mp4");
    run(&format!(
        "filesrc location={} ! typefind ! ac3parse ! mp4mux ! filesink location={}",
        fixture(ELEMENTARY).display(),
        remux.display()
    ));
    let written = std::fs::read(remux).unwrap();
    assert_eq!(
        dec3_payload(&written),
        dec3_payload(&read("eac3_5_1_48000_ffmpeg.mp4"))
    );
}

#[derive(Default)]
struct CaptureSink {
    caps: Vec<Caps>,
    frames: Vec<Frame>,
}

impl OutputSink for CaptureSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        match packet_slot.take().expect("poll_push without a packet") {
            PipelinePacket::CapsChanged(caps) => self.caps.push(caps),
            PipelinePacket::DataFrame(frame) => self.frames.push(frame),
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

async fn parsed(name: &str) -> CaptureSink {
    // an odd size, so syncframes straddle the chunks
    const CHUNK_LEN: usize = 997;
    let bytes = read(name);
    let mut parser = Ac3Parse::new();
    parser
        .configure_pipeline(&sniff_caps(&bytes).expect("the content is typed"))
        .expect("ac3parse takes the sniffed caps");
    let mut sink = CaptureSink::default();
    for chunk in bytes.chunks(CHUNK_LEN) {
        let frame = Frame::from_system_bytes(chunk.to_vec(), FrameTiming::default(), 0);
        parser
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .expect("the stream parses");
    }
    parser
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("the tail flushes");
    sink
}

fn eac3_caps(channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format: AudioFormat::Eac3,
        channels,
        sample_rate,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

#[tokio::test]
async fn ac3parse_joins_the_frames_of_six_blocks() {
    for (name, caps, unit_ns, unit_len, units) in [
        (ELEMENTARY, eac3_caps(6, 48_000), 32_000_000, 768, 10),
        (TWO_BLOCK_FRAMES, eac3_caps(1, 32_000), 48_000_000, 9000, 2),
    ] {
        let sink = parsed(name).await;
        assert_eq!(sink.caps, [caps], "{name}");
        let timeline: Vec<(u64, u64, usize)> = sink
            .frames
            .iter()
            .map(|frame| {
                let len = frame.domain.as_system_slice().unwrap().len();
                (frame.timing.pts_ns, frame.timing.duration_ns, len)
            })
            .collect();
        let expected: Vec<_> = (0..units)
            .map(|unit| (unit * unit_ns, unit_ns, unit_len))
            .collect();
        assert_eq!(timeline, expected, "{name}");
    }
}

#[test]
fn caps_strings_name_eac3() {
    let caps = eac3_caps(6, 48_000);
    assert!(
        caps.to_gst_string().starts_with("audio/x-eac3,"),
        "{}",
        caps.to_gst_string()
    );
    let line = format!(
        "filesrc location={} ! typefind ! ac3parse ! audio/x-eac3 ! fakesink",
        fixture(ELEMENTARY).display()
    );
    run(&line);
}
