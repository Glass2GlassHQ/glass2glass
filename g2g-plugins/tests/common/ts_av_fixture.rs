// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::MultiInputElement;
use g2g_plugins::tsmuxn::TsMux;

use crate::dash_fixture::aac_caps;
use crate::hls_mux_fixture::{frame, h264_caps, CaptureSink};

const FIXTURE: &[u8] = include_bytes!("../fixtures/h264_320x192.h264");

type Frames = Vec<(Vec<u8>, FrameTiming)>;

// every keyframe carries the fixture's SPS, so the codec probe has one to read
pub(crate) fn with_parameter_sets(access_units: Frames) -> Frames {
    access_units
        .into_iter()
        .map(|(bytes, timing)| match timing.keyframe {
            true => (FIXTURE.to_vec(), timing),
            false => (bytes, timing),
        })
        .collect()
}

pub(crate) async fn mux_av_ts(
    video: &[(Vec<u8>, FrameTiming)],
    audio: &[(Vec<u8>, FrameTiming)],
) -> Frames {
    let mut mux = TsMux::new(2);
    mux.configure_pipeline(0, &h264_caps()).unwrap();
    mux.configure_pipeline(1, &aac_caps()).unwrap();
    let mut sink = CaptureSink::default();
    let mut tagged: Vec<(usize, &(Vec<u8>, FrameTiming))> = video
        .iter()
        .map(|unit| (0, unit))
        .chain(audio.iter().map(|unit| (1, unit)))
        .collect();
    tagged.sort_by_key(|(_, (_, timing))| timing.pts_ns);
    for (input, (bytes, timing)) in tagged {
        mux.process(input, frame(bytes.clone(), *timing), &mut sink)
            .await
            .unwrap();
    }
    for input in 0..2 {
        mux.process(input, PipelinePacket::Eos, &mut sink)
            .await
            .unwrap();
    }
    sink.frames
}
