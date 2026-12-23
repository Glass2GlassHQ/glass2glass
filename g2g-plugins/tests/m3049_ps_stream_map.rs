// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::path::{Path, PathBuf};

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::psdemux::{
    forwardable_streams, unsupported_codecs, PsDemuxer, PsElementaryStream, PsStream, PsUnit,
};
use g2g_plugins::registry::default_registry;

// av_seek_h264_aac.mp4 through gst's mpegpsmux, whose H.264 map entry has a descriptor
const GST_PROGRAM_STREAM: &[u8] = include_bytes!("fixtures/av_seek_h264_aac_gst.mpg");
const VIDEO_ID: u8 = 0xE0;
const AUDIO_ID: u8 = 0xC0;
const STREAM_MAP_START: [u8; 4] = [0, 0, 1, 0xBC];

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("g2g-m3049-{}-{name}", std::process::id()))
}

fn slashed(path: &Path) -> String {
    path.to_str().expect("a UTF-8 path").replace('\\', "/")
}

async fn run(line: &str) {
    let graph = parse_launch(&default_registry(), line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|e| panic!("{line}: {e:?}"));
}

fn demuxed(chunks: &[&[u8]]) -> (PsDemuxer, Vec<PsUnit>) {
    let mut demux = PsDemuxer::new();
    let mut units = Vec::new();
    for chunk in chunks {
        demux.push_data(chunk);
        units.extend(demux.take_units());
    }
    demux.flush().expect("a program stream");
    units.extend(demux.take_units());
    (demux, units)
}

fn units_of(units: &[PsUnit], stream_id: u8) -> Vec<&PsUnit> {
    units
        .iter()
        .filter(|unit| unit.stream_id == stream_id)
        .collect()
}

fn kinds(demux: &PsDemuxer) -> Vec<PsStream> {
    forwardable_streams(demux)
        .iter()
        .map(|info| info.stream)
        .collect()
}

#[tokio::test]
async fn h264_and_aac_come_back_out_of_mpegpsmux() {
    let video = fixture("h264_640x480_bframes.h264");
    let audio = fixture("aac_stereo_44100_adts.aac");
    let [program, video_out, audio_out] = ["av.mpg", "v.h264", "a.aac"].map(temp_path);
    run(&format!(
        "filesrc location={video} ! h264parse ! m.  filesrc location={audio} ! aacparse ! m. \
         mpegpsmux name=m ! filesink location={}",
        slashed(&program)
    ))
    .await;
    run(&format!(
        "filesrc location={} ! mpegpsdemux name=d  d.video_0 ! h264parse ! filesink location={}  \
         d.audio_0 ! aacparse ! filesink location={}",
        slashed(&program),
        slashed(&video_out),
        slashed(&audio_out)
    ))
    .await;
    for (out, original) in [(&video_out, &video), (&audio_out, &audio)] {
        assert!(
            std::fs::read(out).unwrap() == std::fs::read(original).unwrap(),
            "{original} differs"
        );
    }
    for path in [program, video_out, audio_out] {
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn the_access_units_of_a_gst_file_keep_their_timestamps() {
    const FRAME_90KHZ: u64 = 90_000 / 25;
    const VIDEO_FRAMES: usize = 50;
    let (demux, units) = demuxed(&GST_PROGRAM_STREAM.chunks(1000).collect::<Vec<_>>());
    let mut found = kinds(&demux);
    found.sort_by_key(|kind| *kind as u8);
    assert_eq!(found, [PsStream::H264, PsStream::Aac]);

    let video = units_of(&units, VIDEO_ID);
    assert_eq!(video.len(), VIDEO_FRAMES);
    let mut shown: Vec<u64> = video.iter().map(|unit| unit.pts_90khz.unwrap()).collect();
    shown.sort_unstable();
    assert!(
        shown
            .windows(2)
            .all(|pair| pair[1] - pair[0] == FRAME_90KHZ),
        "{shown:?}"
    );
    let audio = units_of(&units, AUDIO_ID);
    assert!(audio
        .iter()
        .all(|unit| unit.data[0] == 0xFF && unit.data[1] & 0xF6 == 0xF0));
}

#[test]
fn units_ahead_of_the_map_are_dropped_and_the_rest_reframed() {
    let at = GST_PROGRAM_STREAM
        .windows(STREAM_MAP_START.len())
        .position(|bytes| bytes == STREAM_MAP_START)
        .unwrap();
    let map_len = 6 + usize::from(u16::from_be_bytes([
        GST_PROGRAM_STREAM[at + 4],
        GST_PROGRAM_STREAM[at + 5],
    ]));
    let (before_map, from_map) = GST_PROGRAM_STREAM.split_at(at);
    let (map, after_map) = from_map.split_at(map_len);
    let (whole, _) = demuxed(&[GST_PROGRAM_STREAM]);
    let (joined_late, units) = demuxed(&[before_map, after_map, map, after_map]);
    assert_eq!(kinds(&joined_late), kinds(&whole));
    assert_eq!(units_of(&units, VIDEO_ID).len(), 50);
}

// a pack header, then a map and one packet of each stream
fn program_stream(map_body: &[u8]) -> Vec<u8> {
    let mut stream = vec![
        0, 0, 1, 0xBA, 0x44, 0, 4, 0, 4, 1, 1, 0x89, 0xC3, 0xF8, 0, 0, 1, 0xBC,
    ];
    stream.extend((map_body.len() as u16).to_be_bytes());
    stream.extend(map_body);
    for stream_id in [VIDEO_ID, AUDIO_ID] {
        stream.extend([0, 0, 1, stream_id, 0, 4, 0x80, 0, 0, 0]);
    }
    stream
}

#[test]
fn a_map_with_lengths_past_its_end_is_ignored() {
    const CRC: [u8; 4] = [0; 4];
    let entries = [0x1B, VIDEO_ID, 0, 0, 0x0F, AUDIO_ID, 0, 0];
    let body = |flags: u8, info_len: u16, entries_len: u16, descriptors_len: u16| {
        let mut entries = entries;
        entries[6..].copy_from_slice(&descriptors_len.to_be_bytes());
        [
            &[flags, 0xFF][..],
            &info_len.to_be_bytes(),
            &entries_len.to_be_bytes(),
            &entries,
            &CRC,
        ]
        .concat()
    };
    let by_stream_id = [PsStream::Mpeg2, PsStream::Mp2];
    let kinds_with = |map: &[u8]| kinds(&demuxed(&[&program_stream(map)]).0);
    assert_eq!(
        kinds_with(&body(0xE0, 0, 8, 0)),
        [PsStream::H264, PsStream::Aac]
    );
    for refused in [
        body(0xE0, 0xFFFF, 8, 0),
        body(0xE0, 0, 0xFFFF, 0),
        body(0xE0, 0, 9, 0),
        body(0xE0, 0, 8, 1),
        // current_next_indicator 0
        body(0x60, 0, 8, 0),
    ] {
        assert_eq!(kinds_with(&refused), by_stream_id, "{refused:02x?}");
    }
    let whole = body(0xE0, 0, 8, 0);
    for len in 1..whole.len() {
        assert_eq!(kinds_with(&whole[..len]), by_stream_id, "{len} bytes");
    }
}

#[test]
fn a_codec_no_port_carries_is_named() {
    let hevc = [
        0xE0, 0xFF, 0, 0, 0, 4, 0x24, VIDEO_ID, 0, 0, /* crc */ 0, 0, 0, 0,
    ];
    let (demux, _) = demuxed(&[&program_stream(&hevc)]);
    assert_eq!(unsupported_codecs(&demux), ["hevc"]);
    let video = PsElementaryStream {
        stream_id: VIDEO_ID,
        substream_id: None,
    };
    assert_eq!(demux.stream_kind(&video), None);
}
