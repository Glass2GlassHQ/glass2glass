// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/ffmpeg_md5.rs"]
mod ffmpeg_md5;
#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;
#[path = "common/flv_tags.rs"]
mod flv_tags;

use std::path::Path;

use ffmpeg_md5::ffmpeg_stream_md5;
use ffmpeg_tool::have_ffmpeg;
use flv_tags::{flv_tags, FlvTag, TAG_AUDIO, TAG_VIDEO};
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

// the opening bytes of the H.264 and AAC sequence starts gst 1.28's `eflvmux` writes in each `flv-track-mode`
const SEQUENCE_STARTS: [(&str, &[u8], &[u8]); 3] = [
    ("multitrack", b"\x96\x00avc1\x00", b"\x95\x00mp4a\x00"),
    ("non-multitrack", b"\x90avc1", b"\x90mp4a"),
    ("legacy", b"\x17\x00", b"\xaf\x00"),
];

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn first_tag<'a>(tags: &'a [FlvTag<'a>], tag_type: u8) -> &'a [u8] {
    tags.iter()
        .find(|tag| tag.tag_type == tag_type)
        .expect("a tag of that type")
        .body
}

#[tokio::test]
async fn each_track_mode_writes_gst_layout_ffmpeg_decodes() {
    if !have_ffmpeg() {
        eprintln!("skipping: no ffmpeg");
        return;
    }
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/flv_h264_aac.flv");
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("m2777");
    std::fs::create_dir_all(&directory).expect("scratch directory");
    for (mode, video_start, audio_start) in SEQUENCE_STARTS {
        let remux = directory.join(format!("{mode}.flv"));
        let line = format!(
            "filesrc location={} ! flvdemux name=d d.video_0 ! m.video d.audio_0 ! m.audio \
             eflvmux name=m audio-flv-track-mode={mode} video-flv-track-mode={mode} \
             ! filesink location={}",
            source.display(),
            remux.display()
        );
        let graph = parse_launch(&default_registry(), &line)
            .unwrap_or_else(|e| panic!("parses `{line}`: {e}"));
        run_graph(graph, &ZeroClock, 4)
            .await
            .unwrap_or_else(|e| panic!("runs `{line}`: {e:?}"));

        let written = std::fs::read(&remux).expect("remux");
        let tags = flv_tags(&written);
        let timestamps: Vec<u32> = tags.iter().map(|tag| tag.timestamp_ms).collect();
        assert!(
            timestamps.is_sorted(),
            "{mode} decode order: {timestamps:?}"
        );
        assert!(
            first_tag(&tags, TAG_VIDEO).starts_with(video_start),
            "{mode} video"
        );
        assert!(
            first_tag(&tags, TAG_AUDIO).starts_with(audio_start),
            "{mode} audio"
        );
        for stream in [0, 1] {
            assert_eq!(
                ffmpeg_stream_md5(&remux, stream),
                ffmpeg_stream_md5(&source, stream),
                "{mode} stream {stream}"
            );
        }
    }
}
