// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::{FrameTiming, VideoCodec};

use crate::presentationorder::PresentationOrder;

// decode times stay apart on a 90 kHz clock
const SHORTEST_DECODE_STEP_NS: u64 = 12_000;

// RTP carries presentation times only, so a frame decodes when the last frame known to be next on screen is shown
#[derive(Debug, Default)]
pub(crate) struct RtpDecodeTimes {
    // `None` for a stream that never reorders
    order: Option<PresentationOrder<()>>,
    latest_dts_ns: Option<u64>,
}

impl RtpDecodeTimes {
    pub(crate) fn of(codec: Option<VideoCodec>) -> Self {
        let order = codec
            .filter(|codec| {
                matches!(
                    codec,
                    VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H266
                )
            })
            .map(PresentationOrder::prompt);
        Self {
            order,
            latest_dts_ns: None,
        }
    }

    pub(crate) fn decode_time_ns(&mut self, access_unit: &[u8], pts_ns: u64) -> u64 {
        let Some(order) = &mut self.order else {
            return pts_ns;
        };
        let timing = FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        };
        order.push(access_unit, &timing, ());
        let earliest_ns = self.latest_dts_ns.map_or(pts_ns, |latest_ns| {
            latest_ns.saturating_add(SHORTEST_DECODE_STEP_NS)
        });
        let dts_ns = order
            .last_shown_ns()
            .unwrap_or(0)
            .max(earliest_ns)
            .min(pts_ns);
        self.latest_dts_ns = Some(dts_ns);
        dts_ns
    }
}
