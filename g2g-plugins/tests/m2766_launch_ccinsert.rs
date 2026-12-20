// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// cargo test -p g2g-plugins --features std --test m2766_launch_ccinsert

#![cfg(feature = "std")]

use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

const VIDEO: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/av_seek_h264_aac.mp4"
);
/// Short cues, one word each, the way a live transcriber sends them.
const WORD_CUES: &str = "1\n00:00:00,000 --> 00:00:00,200\nlive\n\n\
2\n00:00:00,300 --> 00:00:00,500\nwords\n\n\
3\n00:00:00,600 --> 00:00:00,800\nstay\n";
const SPOKEN: &str = "live words stay";

#[tokio::test]
async fn roll_up_captions_from_a_launch_line_read_back_as_text() {
    let dir = std::env::temp_dir().join(format!("g2g-m2766-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let words = dir.join("words.srt");
    let captions = dir.join("captions.srt");
    std::fs::write(&words, WORD_CUES).unwrap();
    let line = format!(
        "filesrc location={VIDEO} ! qtdemux name=d  d.video_0 ! h264parse ! c.  \
         subtitlesrc location={} ! subparse ! c.  \
         ccinsert name=c mode=roll-up2 ! ccextract ! srtenc ! filesink location={}",
        words.display(),
        captions.display()
    );
    let graph = parse_launch(&default_registry(), &line)
        .unwrap_or_else(|error| panic!("parses `{line}`: {error}"));
    run_graph(graph, &ZeroClock, 4)
        .await
        .unwrap_or_else(|error| panic!("runs `{line}`: {error:?}"));

    let read_back = std::fs::read_to_string(&captions).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    // roll-up keeps every word on one row instead of erasing each when its cue ends
    assert!(read_back.contains(SPOKEN), "captions read: {read_back:?}");
}

#[test]
fn mode_rejects_an_unknown_nick() {
    use g2g_core::{MultiInputElement, PropError, PropValue};
    use g2g_plugins::ccinsert::CcInsert;
    let mut inserter = CcInsert::new();
    assert_eq!(
        inserter.get_property("mode"),
        Some(PropValue::Str("pop-on".into()))
    );
    inserter
        .set_property("mode", PropValue::Str("roll-up3".into()))
        .unwrap();
    assert_eq!(
        inserter.get_property("mode"),
        Some(PropValue::Str("roll-up3".into()))
    );
    assert_eq!(
        inserter.set_property("mode", PropValue::Str("paint-on".into())),
        Err(PropError::Value)
    );
    let mut cea708 = CcInsert::cea708(1);
    assert_eq!(
        cea708.set_property("mode", PropValue::Str("roll-up2".into())),
        Err(PropError::Value)
    );
}
