// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::log::{self, LogLevel, RingSink};
use g2g_core::runtime::parse_launch;
use g2g_plugins::registry::default_registry;

const SOURCE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/av_seek_h264_aac.mkv"
);
const LOG_RECORDS: usize = 64;

#[test]
fn a_launch_line_names_the_streams_it_leaves_out_of_a_muxer() {
    let ring = RingSink::new(LOG_RECORDS);
    log::set_sink(Box::new(ring.clone()));
    log::set_default_level(LogLevel::Warn);
    let warnings = |rest_of_line: &str| -> Vec<String> {
        ring.drain();
        let line = format!("filesrc location={SOURCE} ! {rest_of_line}");
        parse_launch(&default_registry(), &line).unwrap_or_else(|error| panic!("{line}: {error}"));
        ring.drain()
            .into_iter()
            .map(|record| record.message)
            .filter(|message| message.contains("leaves out"))
            .collect()
    };
    for inline in [
        "parsebin ! mp4mux fragmented=false ! fakesink",
        "matroskademux ! parsebin ! mp4mux ! fakesink",
    ] {
        let warned = warnings(inline);
        assert_eq!(warned.len(), 1, "{inline}: {warned:?}");
        assert!(
            warned[0].starts_with("mp4mux gets one stream"),
            "{warned:?}"
        );
        assert!(warned[0].contains("audio audio/mpeg"), "{warned:?}");
    }
    for complete in [
        "parsebin name=p  p.video_0 ! m.  p.audio_0 ! m.  mp4mux name=m ! fakesink",
        "parsebin current-video=0 ! mp4mux ! fakesink",
        "parsebin ! fakesink",
    ] {
        assert_eq!(warnings(complete), Vec::<String>::new(), "{complete}");
    }
}
