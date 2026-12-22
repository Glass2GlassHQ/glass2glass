// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2836: dashsink marks each text AdaptationSet with the DASH subtitle Role, which
// dash.js reads to label the track as subtitles.

#![cfg(feature = "dash")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{h264_caps, synthetic_aus};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{cmaf_mux, dash_sink, mux, package, text_cues, work_dir};

use g2g_core::{Caps, TextFormat};

const GOPS: usize = 6;
const ROLE_SCHEME: &str = "urn:mpeg:dash:role:2011";

// each AdaptationSet's contentType with the (schemeIdUri, value) of its Role children
fn adaptation_set_roles(mpd: &str) -> Vec<(String, Vec<(String, String)>)> {
    let document = roxmltree::Document::parse(mpd).expect("the MPD is XML");
    document
        .descendants()
        .filter(|node| node.has_tag_name("AdaptationSet"))
        .map(|set| {
            let roles = set
                .children()
                .filter(|node| node.has_tag_name("Role"))
                .map(|role| {
                    (
                        role.attribute("schemeIdUri").unwrap().to_string(),
                        role.attribute("value").unwrap().to_string(),
                    )
                })
                .collect();
            (set.attribute("contentType").unwrap().to_string(), roles)
        })
        .collect()
}

#[tokio::test]
async fn text_adaptation_sets_carry_the_subtitle_role() {
    for format in [TextFormat::Utf8, TextFormat::Ttml] {
        let dir = work_dir("m2836", &format!("{format:?}"));
        let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
        let cues = text_cues(GOPS);
        let cues = match format {
            TextFormat::Ttml => cues
                .into_iter()
                .map(|(text, timing)| {
                    let document = g2g_plugins::subparse::write_cue_block(
                        0,
                        timing.pts_ns,
                        timing.pts_ns + timing.duration_ns,
                        &String::from_utf8(text).unwrap(),
                        TextFormat::Ttml,
                    );
                    (document.into_bytes(), timing)
                })
                .collect(),
            _ => cues,
        };
        let text = mux(cmaf_mux(), &Caps::Text { format }, &cues).await;
        let mut sink = dash_sink(&dir, 2, 2);
        package(&mut sink, &[video, text]).await;

        let mpd = std::fs::read_to_string(dir.join("dash.mpd")).unwrap();
        let subtitle = (ROLE_SCHEME.to_string(), "subtitle".to_string());
        assert_eq!(
            adaptation_set_roles(&mpd),
            [
                ("video".to_string(), vec![]),
                ("text".to_string(), vec![subtitle])
            ],
            "{format:?}"
        );
    }
}
