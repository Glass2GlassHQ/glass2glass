// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "dash")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
use hls_mux_fixture::{bytestream, frame, h264_caps, synthetic_aus, NullSink, GOP};
#[path = "common/dash_fixture.rs"]
mod dash_fixture;
use dash_fixture::{
    aac_caps, audio_access_units, cmaf_mux, dash_sink, end_inputs, mux, read_mpd, work_dir,
};
#[path = "common/splice_cue.rs"]
mod splice_cue;
use splice_cue::{splice_insert, splice_packet};

use g2g_core::{ByteStreamEncoding, MultiInputElement, PropValue, Tag, TagList};

const GOPS: usize = 4;
const VIDEO: usize = 0;
// no audio after the splice at two seconds
const AUDIO_GOPS: usize = 2;

#[tokio::test]
async fn a_set_keeps_its_id_in_every_period() {
    let dir = work_dir("m2879", "periods");
    let mut sink = dash_sink(&dir, 3, 1);
    sink.set_property("splice-periods", PropValue::Bool(true))
        .unwrap();
    let video = mux(cmaf_mux(), &h264_caps(), &synthetic_aus(GOPS)).await;
    let short_audio = mux(
        cmaf_mux(),
        &aac_caps(),
        &audio_access_units(AUDIO_GOPS * GOP),
    )
    .await;
    // the language keeps it out of the other audio's set
    let tags: TagList = [Tag::Language("eng".into())].into_iter().collect();
    let english = cmaf_mux().with_track_tags(0, tags);
    let audio = mux(english, &aac_caps(), &audio_access_units(GOPS * GOP)).await;
    let inputs = [video, short_audio, audio];
    for input in 0..inputs.len() {
        sink.configure_pipeline(input, &bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
    }
    let cue = splice_packet(splice_insert(7, 2.0, None), 0);
    sink.process(VIDEO, cue, &mut NullSink).await.unwrap();
    let mut frames: Vec<_> = inputs
        .iter()
        .enumerate()
        .flat_map(|(input, frames)| frames.iter().map(move |frame| (input, frame)))
        .collect();
    frames.sort_by_key(|(_, (_, timing))| timing.pts_ns);
    for (input, (bytes, timing)) in frames {
        sink.process(input, frame(bytes.clone(), *timing), &mut NullSink)
            .await
            .unwrap();
    }
    end_inputs(&mut sink, inputs.len()).await;

    let ids: Vec<Vec<(u32, String)>> = read_mpd(&dir)
        .periods
        .iter()
        .map(|period| {
            period
                .adaptation_sets
                .iter()
                .map(|set| (set.id.unwrap(), set.representations[0].id.clone()))
                .collect()
        })
        .collect();
    let named = |id: u32, representation: &str| (id, String::from(representation));
    assert_eq!(
        ids,
        [
            vec![
                named(1, "video_0"),
                named(2, "audio_1"),
                named(3, "audio_2")
            ],
            vec![named(1, "video_0"), named(3, "audio_2")],
        ]
    );
}
