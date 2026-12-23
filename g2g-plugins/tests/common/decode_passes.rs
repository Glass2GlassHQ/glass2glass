// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::frame::{Frame, PipelinePacket};
use g2g_core::{AsyncElement, VideoCodec};
use g2g_plugins::typefind::elementary_video_caps;

use crate::collect_sink::CollectSink;
use crate::timed_pictures::Picture;

pub(crate) async fn decode<D: AsyncElement>(
    mut decoder: D,
    codec: VideoCodec,
    passes: &[&[Frame]],
) -> Vec<Picture> {
    decoder
        .configure_pipeline(&elementary_video_caps(codec))
        .expect("configure");
    let mut sink = CollectSink::default();
    for unit in passes.iter().copied().flatten() {
        decoder
            .process(PipelinePacket::DataFrame(unit.share()), &mut sink)
            .await
            .expect("access unit");
    }
    decoder
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .expect("end of stream");
    sink.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(Picture {
                pts_ns: frame.timing.pts_ns,
                pixels: frame
                    .domain
                    .require_system_slice("test")
                    .expect("system memory")
                    .to_vec(),
            }),
            _ => None,
        })
        .collect()
}
