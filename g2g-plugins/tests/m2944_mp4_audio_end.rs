// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::frame::PipelinePacket;
use g2g_core::time::ticks_to_ns;
use g2g_core::{AsyncElement, ByteStreamEncoding, Caps, PropValue};
use g2g_plugins::mp4demux::Mp4Demux;

// 15 AAC frames of 1024 samples and one of 64, under an edit of 300 ms past 1024 samples of priming
const FIXTURE: &[u8] = include_bytes!("fixtures/audio_aac_48000.m4a");
const SAMPLE_RATE: u32 = 48_000;
const EDIT_END: u64 = 1024 + 300 * 48;
const LAST_SAMPLE_DURATION: u32 = 64;
// from the stts fourcc: version, entry count, the first count and delta, the second count
const LAST_DELTA_AT: usize = 24;

fn with_last_sample_duration(duration: u32) -> Vec<u8> {
    let mut file = FIXTURE.to_vec();
    let stts = file.windows(4).position(|window| window == b"stts");
    let at = stts.expect("the fixture has sample tables") + LAST_DELTA_AT;
    let field = &mut file[at..at + 4];
    assert_eq!(field, LAST_SAMPLE_DURATION.to_be_bytes());
    field.copy_from_slice(&duration.to_be_bytes());
    file
}

async fn segment_stop(file: &[u8]) -> Option<u64> {
    let mut demux = Mp4Demux::new();
    demux
        .set_property("stream", PropValue::Str("aac".into()))
        .expect("stream=aac");
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Mp4,
        })
        .expect("configure the demuxer");
    let mut demuxed = CollectSink::default();
    feed_in_chunks(&mut demux, file, &mut demuxed).await;
    demuxed
        .packets
        .iter()
        .find_map(|packet| match packet {
            PipelinePacket::Segment(segment) => Some(segment.stop),
            _ => None,
        })
        .expect("the edit list goes out as a segment")
}

#[tokio::test]
async fn audio_ends_on_its_last_sample_within_a_millisecond_of_the_edit() {
    for (last_duration, end) in [
        (LAST_SAMPLE_DURATION - 40, EDIT_END - 40),
        (LAST_SAMPLE_DURATION + 40, EDIT_END + 40),
        // a whole millisecond of padding is what the edit cuts
        (LAST_SAMPLE_DURATION + 48, EDIT_END),
        (1024, EDIT_END),
    ] {
        assert_eq!(
            segment_stop(&with_last_sample_duration(last_duration)).await,
            Some(ticks_to_ns(end, SAMPLE_RATE)),
            "a last sample of {last_duration}"
        );
    }
}
