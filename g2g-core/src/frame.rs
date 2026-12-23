// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::caps::Caps;
use crate::memory::MemoryDomain;
use crate::meta::FrameMetaSet;
use crate::segment::Segment;
#[cfg(feature = "alloc")]
use crate::tag::{TagList, TagScope};

#[derive(Debug)]
#[non_exhaustive]
pub enum PipelinePacket {
    CapsChanged(Caps),
    DataFrame(Frame),
    Eos,
    /// Seek flush: discard in-flight and buffered data and reset position
    /// state. Unlike `Eos`, the stream resumes after a flush, so elements
    /// reset rather than terminate.
    Flush,
    /// The playback [`Segment`] in force for subsequent `DataFrame`s (the
    /// GStreamer SEGMENT-event analog). Like `CapsChanged` it is **ordered** in
    /// the stream: it sits before the first `DataFrame` it governs, so a sink
    /// maps each frame's timestamp to running time via the most recent
    /// `Segment`. Every stream opens with one; a flushing seek emits a fresh
    /// one after the `Flush`. Elements forward it downstream unchanged unless
    /// they remap time.
    Segment(Segment),
    /// Deadline tick: the runner's fan-in arm reached the tick deadline the
    /// element declared via
    /// `MultiInputElement::tick_interval_ns`,
    /// delivered as `process(0, Tick)`. It lets a fan-in element emit output when
    /// its inputs stall (a compositor holding the last frame of a stalled pad,
    /// zero-order-hold) instead of waiting for a packet that may never come.
    ///
    /// It may fire spuriously: the deadline says "time passed", not "output is
    /// due", so the element decides whether to emit. It is only ever delivered to
    /// an element that declared an interval, and it never crosses a link: the arm
    /// originates and consumes it, so no encoder, queue, or transport sees one.
    Tick,
    // bytes for a byte-stream sink to write over its output from `offset`, as a muxer patches its header at the end
    Overwrite {
        offset: u64,
        frame: Frame,
    },
    // an SCTE-35 splice_info_section whose splice times count on the pipeline's 90 kHz timeline, passed on by every element until a muxer writes it
    SpliceInfo(Frame),
    // no data on this stream from `pts_ns` for `duration_ns` (gst's GAP event), so a fan-in element stops waiting on it for that span
    Gap {
        pts_ns: u64,
        duration_ns: u64,
    },
    // the stream's metadata (gst's TAG event), which stands until a later list sets the same key again and survives a `Flush` and a new `Segment`
    #[cfg(feature = "alloc")]
    Tags {
        tags: TagList,
        scope: TagScope,
    },
}

#[cfg(feature = "alloc")]
impl PipelinePacket {
    // a copy for one more output, a frame's buffer and metadata shared as `Frame::share` does
    pub fn share(&self) -> PipelinePacket {
        match self {
            PipelinePacket::CapsChanged(caps) => PipelinePacket::CapsChanged(caps.clone()),
            PipelinePacket::DataFrame(frame) => PipelinePacket::DataFrame(frame.share()),
            PipelinePacket::Eos => PipelinePacket::Eos,
            PipelinePacket::Flush => PipelinePacket::Flush,
            PipelinePacket::Segment(segment) => PipelinePacket::Segment(*segment),
            PipelinePacket::Tick => PipelinePacket::Tick,
            PipelinePacket::Overwrite { offset, frame } => PipelinePacket::Overwrite {
                offset: *offset,
                frame: frame.share(),
            },
            PipelinePacket::SpliceInfo(frame) => PipelinePacket::SpliceInfo(frame.share()),
            PipelinePacket::Gap {
                pts_ns,
                duration_ns,
            } => PipelinePacket::Gap {
                pts_ns: *pts_ns,
                duration_ns: *duration_ns,
            },
            PipelinePacket::Tags { tags, scope } => PipelinePacket::Tags {
                tags: tags.clone(),
                scope: *scope,
            },
        }
    }
}

#[derive(Debug)]
pub struct Frame {
    pub domain: MemoryDomain,
    pub timing: FrameTiming,
    pub sequence: u64,
    /// Per-frame metadata side-channel: typed blobs that travel with the buffer
    /// (the GstMeta / GstAnalyticsRelationMeta analog). Empty on construction. A
    /// zero-sized unit when the `metadata` feature is off, so the no_std / RTOS
    /// baseline pays nothing; with the feature on it is a typed
    /// [`FrameMetaSet`] carrying e.g.
    /// [`AnalyticsMeta`](crate::meta) detections. See `crate::meta`.
    pub meta: FrameMetaSet,
}

impl Frame {
    /// Construct a frame with an empty metadata set. Prefer this over the bare
    /// struct literal at new construction sites so a future `Frame` field
    /// addition does not break them.
    #[inline]
    pub fn new(domain: MemoryDomain, timing: FrameTiming, sequence: u64) -> Self {
        Frame {
            domain,
            timing,
            sequence,
            meta: FrameMetaSet::new(),
        }
    }

    #[cfg(feature = "alloc")]
    pub fn from_system_bytes(
        bytes: alloc::vec::Vec<u8>,
        timing: FrameTiming,
        sequence: u64,
    ) -> Self {
        Self::new(
            MemoryDomain::System(crate::memory::SystemSlice::from_boxed(
                bytes.into_boxed_slice(),
            )),
            timing,
            sequence,
        )
    }

    /// Duplicate this frame for fan-out (a tee branch, or a multicast route).
    /// The buffer is shared where the memory domain allows it: GPU handles and
    /// pre-shared `System` bytes are refcounted (cheap), owned `System` bytes are
    /// deep-copied (the honest cost of handing CPU bytes to a second consumer).
    /// Per-frame metadata is shared by `Arc` refcount, with copy-on-write on the
    /// branch that mutates it, so the copies never alias. `Frame` is deliberately
    /// not `Clone` (owned CPU bytes make a silent clone a surprise cost); this is
    /// the explicit, named fan-out primitive instead. See
    /// [`MemoryDomain::share`](crate::MemoryDomain::share).
    ///
    /// Fan-out is a heap operation (the domain `share` refcounts or deep-copies),
    /// so it is gated behind `alloc`; the heap-free MCU path is a single linear
    /// chain with no tee.
    #[cfg(feature = "alloc")]
    pub fn share(&self) -> Frame {
        let meta = self.meta.clone();
        Frame {
            domain: self.domain.share(),
            timing: self.timing,
            sequence: self.sequence,
            meta,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameTiming {
    pub pts_ns: u64,
    pub dts_ns: u64,
    pub duration_ns: u64,
    /// Media-clock capture time (e.g. RTP-derived). Stream-relative.
    pub capture_ns: u64,
    /// Wall-clock monotonic nanoseconds stamped at source ingestion,
    /// using the process-wide epoch from `metrics::monotonic_ns`. The
    /// glass-to-glass latency is `sink_now - arrival_ns`. Zero on
    /// frames synthesized by transforms or unit tests.
    pub arrival_ns: u64,
    /// Whether this frame begins an independently-decodable unit (a keyframe /
    /// IDR). Set by the parsers that detect it; consumed by trick-mode KEY_UNIT
    /// playback (the sink drops non-keyframes under a `TRICKMODE` segment) and by
    /// keyframe-aware seeking. `false` when unknown (the safe default: a frame is
    /// treated as a dependent frame unless a producer marks it a keyframe).
    pub keyframe: bool,
    // decoded audio dropped from the start of this frame, where an MP4 edit begins inside it
    pub start_discard_ns: u32,
    // decoded audio dropped from the end of this frame, Matroska's `DiscardPadding`
    pub end_discard_ns: u32,
}

impl FrameTiming {
    /// `pts_ns` marking a frame with no presentation time: it is presented as
    /// soon as it arrives rather than held for a deadline. The same value
    /// GStreamer spells `GST_CLOCK_TIME_NONE`.
    pub const PTS_NONE: u64 = u64::MAX;

    /// The presentation time, `None` when it is unset ([`Self::PTS_NONE`]).
    pub fn pts(&self) -> Option<u64> {
        (self.pts_ns != Self::PTS_NONE).then_some(self.pts_ns)
    }

    // `dts_ns` of a frame whose producer does not time decode order, so it decodes when it presents
    pub const DTS_NONE: u64 = u64::MAX;

    pub fn dts(&self) -> Option<u64> {
        (self.dts_ns != Self::DTS_NONE).then_some(self.dts_ns)
    }

    // moves a set decode time and leaves an unset one unset
    pub fn map_dts(&mut self, map: impl FnOnce(u64) -> u64) {
        if let Some(dts_ns) = self.dts() {
            self.dts_ns = map(dts_ns);
        }
    }
}

impl Default for FrameTiming {
    fn default() -> Self {
        Self {
            pts_ns: 0,
            dts_ns: Self::DTS_NONE,
            duration_ns: 0,
            capture_ns: 0,
            arrival_ns: 0,
            keyframe: false,
            start_discard_ns: 0,
            end_discard_ns: 0,
        }
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::memory::{MemoryDomain, SystemSlice};
    use alloc::boxed::Box;

    fn frame() -> Frame {
        Frame::new(
            MemoryDomain::System(SystemSlice::from_boxed(Box::new([0u8; 4]))),
            FrameTiming::default(),
            0,
        )
    }

    #[test]
    fn new_constructs_a_frame_with_an_empty_meta_set() {
        // The constructor is the future-proof path: it fills `meta` so new
        // call sites do not break when more fields land.
        let f = frame();
        assert_eq!(f.sequence, 0);
        // `meta` is empty either way; this also pins that `Frame::new` and the
        // struct literal stay in sync (a compile check more than a value check).
        let _ = f.meta;
    }

    #[test]
    fn share_duplicates_bytes_and_metadata_for_fanout() {
        // The fan-out primitive: a shared frame carries the same bytes, timing and
        // sequence, and (for owned System memory) an independent copy, so a branch
        // that mutates one does not disturb the other.
        let mut orig = Frame::new(
            MemoryDomain::System(SystemSlice::from_boxed(Box::new([1u8, 2, 3, 4]))),
            FrameTiming {
                pts_ns: 42,
                ..FrameTiming::default()
            },
            7,
        );
        let dup = orig.share();
        assert_eq!(dup.sequence, 7);
        assert_eq!(dup.timing.pts_ns, 42);
        match (&mut orig.domain, &dup.domain) {
            (MemoryDomain::System(a), MemoryDomain::System(b)) => {
                assert_eq!(a.as_slice(), b.as_slice(), "the copy sees the same bytes");
                a.as_mut_slice()[0] = 99;
                assert_eq!(
                    b.as_slice()[0],
                    1,
                    "owned CPU bytes are deep-copied, not aliased"
                );
            }
            _ => panic!("expected System memory on both"),
        }
    }

    #[cfg(feature = "metadata")]
    #[test]
    fn metadata_on_set_is_an_empty_container() {
        // With the feature on, `FrameMetaSet` is the Vec-backed container, not
        // the ZST. A fresh frame still carries nothing.
        let f = frame();
        assert!(f.meta.is_empty(), "a fresh frame's metadata set is empty");
    }

    #[test]
    fn pts_is_none_only_for_the_unset_marker() {
        let timing = |pts_ns| FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        };
        assert_eq!(timing(FrameTiming::PTS_NONE).pts(), None);
        assert_eq!(timing(40_000_000).pts(), Some(40_000_000));
    }

    #[test]
    fn a_default_dts_is_unset_and_zero_is_a_real_decode_time() {
        assert_eq!(FrameTiming::default().dts(), None);
        let first_reordered = FrameTiming {
            pts_ns: 80_000_000,
            dts_ns: 0,
            ..FrameTiming::default()
        };
        assert_eq!(first_reordered.dts(), Some(0));
    }
}
