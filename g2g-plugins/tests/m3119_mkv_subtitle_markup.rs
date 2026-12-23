// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::PipelinePacket;
use g2g_core::{AsyncElement, ByteStreamEncoding, Caps, TextFormat};
use g2g_plugins::mkvdemux::{MkvDemux, MkvStream};
use g2g_plugins::subparse::TextCueMeta;

// ffmpeg -i marked.srt -c:s copy, one cue from 1 s to 2 s:
// Top <i>text</i> &amp; <b>more</b>
// 2 < 3
const SUBRIP_MKV: &[u8] = include_bytes!("fixtures/subrip_marked_up.mkv");

#[tokio::test]
async fn a_subrip_track_loses_its_tags_and_keeps_their_style() {
    let mut demux = MkvDemux::new().with_stream(MkvStream::Subtitle(TextFormat::Utf8));
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Matroska,
        })
        .unwrap();
    let mut sink = CollectSink::default();
    feed_in_chunks(&mut demux, SUBRIP_MKV, &mut sink).await;
    let frames: Vec<_> = sink
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect();
    let [cue] = frames[..] else {
        panic!("{frames:?}");
    };
    let text = std::str::from_utf8(cue.domain.as_system_slice().unwrap()).unwrap();
    assert_eq!(text, "Top text & more\n2 < 3");
    let settings = &cue.meta.get::<TextCueMeta>().unwrap().settings;
    let styled = |wanted: &str| {
        let start = text.find(wanted).unwrap();
        assert!(settings.italic_at(start) || settings.font_weight_at(start).is_some());
        (settings.italic_at(start), settings.font_weight_at(start))
    };
    assert_eq!(styled("text"), (true, None));
    assert_eq!(styled("more"), (false, Some(700)));
    assert!(!settings.italic_at(0));
}
