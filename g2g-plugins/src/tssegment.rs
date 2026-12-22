// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::FrameTiming;

use crate::annexb::nal_units;
use crate::fmp4segment::KeyframeRange;
use crate::h264parse::H264Codec;
use crate::h265parse::H265Codec;
use crate::mpegts::{TsDemuxer, TsPacketSplitter, STREAM_TYPE_H264, STREAM_TYPE_H265};
use crate::nalparse::NalCodec;

#[derive(Debug, Default)]
pub(crate) struct TsSegment {
    pub(crate) bytes: Vec<u8>,
    pub(crate) start_ns: u64,
    pub(crate) duration_ns: u64,
    pub(crate) keyframes: Vec<KeyframeRange>,
}

fn has_sps<C: NalCodec>(access_unit: &[u8]) -> bool {
    nal_units(access_unit).any(|nal| C::nal_type(nal) == Some(C::SPS_TYPE))
}

impl TsSegment {
    pub(crate) fn require_leading_sps(&self) -> Result<(), &'static str> {
        let packets = match self.keyframes.first() {
            Some(keyframe) => &self.bytes[keyframe.offset as usize..][..keyframe.length as usize],
            None => &self.bytes,
        };
        let mut splitter = TsPacketSplitter::default();
        let mut demuxer = TsDemuxer::default();
        splitter.push(packets, &mut demuxer);
        splitter.finish(&mut demuxer);
        demuxer.flush();
        let has_video = demuxer
            .streams()
            .iter()
            .any(|stream| matches!(stream.stream_type, STREAM_TYPE_H264 | STREAM_TYPE_H265));
        let starts_with_sps = demuxer
            .take_units()
            .iter()
            .any(|unit| match unit.stream_type {
                STREAM_TYPE_H264 => has_sps::<H264Codec>(&unit.data),
                STREAM_TYPE_H265 => has_sps::<H265Codec>(&unit.data),
                _ => false,
            });
        // a player joining a live stream or switching variants starts at any segment
        if has_video && !starts_with_sps {
            return Err("a segment starts without an SPS: set config-interval=-1 on the h264parse or h265parse feeding mpegtsmux");
        }
        Ok(())
    }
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

    #[cfg(feature = "dash")]
    pub(crate) fn open_start_ns(&self) -> Option<u64> {
        self.open.as_ref().map(|open| open.start_ns)
    }

    pub(crate) fn finish(&mut self) -> Option<TsSegment> {
        self.open.take()
    }
}
