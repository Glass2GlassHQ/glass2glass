// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;

use std::path::PathBuf;

use g2g_launch::written_bytes;
use g2g_plugins::subparse::parse_ttml;

const SRT: &str = "1\n\
00:00:01,000 --> 00:00:03,500\n\
Fish & chips\n\
\n\
2\n\
00:00:05,000 --> 00:00:06,000\n\
Second\n\
line\n";

fn ttml_file(name: &str, srt: &str) -> String {
    let source = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("m2884_{name}.srt"));
    std::fs::write(&source, srt).unwrap();
    let pipeline = format!(
        "filesrc location={} ! subparse ! ttmlenc single-document=true",
        source.display()
    );
    String::from_utf8(written_bytes(&pipeline, &format!("m2884_{name}.ttml"))).unwrap()
}

#[test]
fn every_cue_goes_into_one_document() {
    let document = ttml_file("cues", SRT);
    assert_eq!(document.matches("<?xml").count(), 1, "{document}");
    assert_eq!(document.matches("</tt>").count(), 1, "{document}");
    let cues: Vec<(u64, u64, String)> = parse_ttml(&document)
        .into_iter()
        .map(|cue| (cue.start_ns, cue.end_ns, cue.text))
        .collect();
    assert_eq!(
        cues,
        [
            (1_000_000_000, 3_500_000_000, String::from("Fish & chips")),
            (5_000_000_000, 6_000_000_000, String::from("Second\nline")),
        ]
    );
}
