// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::FrameTiming;

use crate::fmp4segment::KeyframeRange;

#[derive(Debug, Default)]
pub(crate) struct TsSegment {
    pub(crate) bytes: Vec<u8>,
    pub(crate) start_ns: u64,
    pub(crate) duration_ns: u64,
    pub(crate) keyframes: Vec<KeyframeRange>,
}

// takes tsmux output, where one frame is one access unit's packets
#[derive(Debug, Default)]
pub(crate) struct TsSegmenter {
    open: Option<TsSegment>,
    last_pts_ns: Option<u64>,
    // the last gap between timestamps, for frames without a duration
    frame_gap_ns: u64,
}

impl TsSegmenter {
    // returns the segment this frame closed
    pub(crate) fn push(
        &mut self,
        bytes: &[u8],
        timing: FrameTiming,
        target_duration_ns: u64,
    ) -> Option<TsSegment> {
        let pts_ns = timing.pts_ns;
        // an audio frame can share the first keyframe's timestamp, and a segment of no length is invalid
        let shortest_ns = target_duration_ns.max(1);
        let closed = self
            .open
            .take_if(|open| timing.keyframe && pts_ns.saturating_sub(open.start_ns) >= shortest_ns)
            .map(|segment| TsSegment {
                // the keyframe ends the segment, the end of an interleaved audio frame would misstate its length
                duration_ns: pts_ns - segment.start_ns,
                ..segment
            });
        if let Some(gap_ns) = self.last_pts_ns.and_then(|last| pts_ns.checked_sub(last)) {
            if gap_ns > 0 {
                self.frame_gap_ns = gap_ns;
            }
        }
        self.last_pts_ns = Some(pts_ns);
        let open = self.open.get_or_insert_with(|| TsSegment {
            start_ns: pts_ns,
            ..TsSegment::default()
        });
        let offset_ns = pts_ns.saturating_sub(open.start_ns);
        if timing.keyframe {
            open.keyframes.push(KeyframeRange {
                offset: open.bytes.len() as u64,
                length: bytes.len() as u64,
                start_ns: offset_ns,
            });
        }
        open.bytes.extend_from_slice(bytes);
        let frame_duration_ns = match timing.duration_ns {
            0 => self.frame_gap_ns,
            declared => declared,
        };
        // B-frames arrive after pictures shown later, so the last frame is not always the end
        open.duration_ns = open
            .duration_ns
            .max(offset_ns.saturating_add(frame_duration_ns));
        closed
    }

    pub(crate) fn finish(&mut self) -> Option<TsSegment> {
        self.open.take()
    }
}
