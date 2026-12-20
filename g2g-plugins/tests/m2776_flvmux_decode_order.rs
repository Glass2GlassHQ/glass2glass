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
use flv_tags::{flv_tags, TAG_AUDIO, TAG_VIDEO};
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

// the fixture's first video frame decodes at 0 and presents at 80 ms, after the first audio frame at 34 ms
#[tokio::test]
async fn flvmux_writes_b_frame_video_and_audio_in_decode_order() {
    if !have_ffmpeg() {
        eprintln!("skipping: no ffmpeg");
        return;
    }
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/flv_h264_aac.flv");
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("m2776");
    std::fs::create_dir_all(&directory).expect("scratch directory");
    let remux = directory.join("remux.flv");
    let line = format!(
        "filesrc location={} ! flvdemux name=d d.video_0 ! m.video d.audio_0 ! m.audio \
         flvmux name=m ! filesink location={}",
        source.display(),
        remux.display()
    );
    let graph =
        parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("parses `{line}`: {e}"));
    run_graph(graph, &ZeroClock, 4).await.expect("remux runs");

    let written = std::fs::read(&remux).expect("remux");
    let tags = flv_tags(&written);
    let media: Vec<_> = tags
        .iter()
        .filter(|tag| [TAG_AUDIO, TAG_VIDEO].contains(&tag.tag_type))
        .collect();
    let timestamps: Vec<u32> = media.iter().map(|tag| tag.timestamp_ms).collect();
    assert!(
        timestamps.is_sorted(),
        "tag timestamps go back: {timestamps:?}"
    );
    // packet type 1 is a coded frame for both legacy H.264 and AAC
    let first_frame = media
        .iter()
        .find(|tag| tag.body.get(1) == Some(&1))
        .expect("a coded frame");
    assert_eq!(
        first_frame.tag_type, TAG_VIDEO,
        "the video keyframe at 0 leads"
    );
    for stream in [0, 1] {
        assert_eq!(
            ffmpeg_stream_md5(&remux, stream),
            ffmpeg_stream_md5(&source, stream),
            "stream {stream}"
        );
    }
}
