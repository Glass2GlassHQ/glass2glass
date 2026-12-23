// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/element_in_a_graph.rs"]
mod element_in_a_graph;
#[path = "common/pcm_ramp.rs"]
mod pcm_ramp;
#[path = "common/scripted_source.rs"]
mod scripted_source;
#[path = "common/timeline_ends.rs"]
mod timeline_ends;

use g2g_core::AsyncElement;
use g2g_plugins::audiofirfilter::AudioFirFilter;
use g2g_plugins::audioresample::AudioResample;
use g2g_plugins::audioreverse::AudioReverse;
use g2g_plugins::audiowsincband::AudioWsincBand;
use g2g_plugins::audiowsinclimit::AudioWsincLimit;
use pcm_ramp::{pcm_ramp, s16_caps};
use timeline_ends::{assert_ends_before_a_segment, assert_ends_before_new_caps, assert_runs_on};

async fn assert_filters_each_stream_alone<E: AsyncElement>(new_filter: impl Fn() -> E) {
    let caps = s16_caps(1, 48_000);
    let input = || pcm_ramp(1, 48_000);
    assert_ends_before_a_segment(&new_filter, &caps, input).await;
    assert_runs_on(&new_filter, &caps, input).await;
    let changed = s16_caps(1, 44_100);
    let after = || pcm_ramp(1, 44_100);
    assert_ends_before_new_caps(&new_filter, [(&caps, &input), (&changed, &after)]).await;
}

#[tokio::test]
async fn audioreverse() {
    assert_filters_each_stream_alone(AudioReverse::new).await;
}

#[tokio::test]
async fn audioresample() {
    assert_filters_each_stream_alone(|| AudioResample::new(32_000)).await;
}

#[tokio::test]
async fn audiofirfilter() {
    let average = || {
        AudioFirFilter::new()
            .with_kernel("0.25,0.5,0.25")
            .with_latency(1)
    };
    assert_filters_each_stream_alone(average).await;
}

#[tokio::test]
async fn audiowsinclimit() {
    assert_filters_each_stream_alone(|| AudioWsincLimit::new().with_cutoff(4_000.0)).await;
}

#[tokio::test]
async fn audiowsincband() {
    let band = || {
        AudioWsincBand::new()
            .with_lower_frequency(500.0)
            .with_upper_frequency(4_000.0)
    };
    assert_filters_each_stream_alone(band).await;
}
