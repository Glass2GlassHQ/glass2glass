// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::VecDeque;

use g2g_core::meta::FrameMetaSet;
use g2g_core::{G2gError, OutputSink, PipelinePacket, PushOutcome, Segment};

use crate::inputstamp::InputStamp;
use crate::ptsmap::PendingByPts;

#[cfg(any(
    all(
        any(target_os = "linux", target_os = "windows"),
        any(feature = "vulkan-video", feature = "nvdec")
    ),
    all(
        target_os = "windows",
        any(feature = "d3d12-decode", feature = "mf-decode")
    ),
    all(target_os = "linux", feature = "v4l2")
))]
pub(crate) fn woven_fields(top_field_first: bool) -> g2g_core::Interlace {
    if top_field_first {
        g2g_core::Interlace::Interleaved
    } else {
        g2g_core::Interlace::InterleavedBottomFieldFirst
    }
}

// numbered by the segments and gaps sent into the decoder so far
#[derive(Debug, Default, Clone, Copy)]
struct NumberedSegment {
    number: u64,
    segment: Segment,
}

#[derive(Debug)]
struct UnsentEvent {
    // in force once the event is out
    segment: NumberedSegment,
    packet: PipelinePacket,
}

// what an output picture inherits from the access unit it decodes
#[derive(Debug, Default)]
pub(crate) struct DecoderInput {
    pub(crate) arrival_ns: u64,
    pub(crate) meta: FrameMetaSet,
    arrived_under: NumberedSegment,
}

impl DecoderInput {
    pub(crate) fn segment_presents(&self, pts_ns: u64) -> bool {
        self.arrived_under.segment.presents(pts_ns)
    }
}

#[derive(Debug, Clone, Copy)]
struct TakenInput {
    pts_ns: u64,
    arrival_ns: u64,
}

// the access units inside a decoder, and the segments and gaps that wait for the pictures ahead of them
#[derive(Debug, Default)]
pub(crate) struct DecoderInputs {
    by_pts: PendingByPts<DecoderInput>,
    last_taken: Option<TakenInput>,
    newest: NumberedSegment,
    sent: NumberedSegment,
    unsent: VecDeque<UnsentEvent>,
}

impl DecoderInputs {
    pub(crate) fn insert(&mut self, pts_ns: u64, stamp: InputStamp) {
        let input = DecoderInput {
            arrival_ns: stamp.arrival_ns,
            meta: stamp.meta,
            arrived_under: self.newest,
        };
        self.by_pts.insert(pts_ns, input);
    }

    pub(crate) fn take(&mut self, pts_ns: u64) -> DecoderInput {
        let mut taken = self.by_pts.take(pts_ns);
        // decoders drop units, and a replay brings their timestamps back
        while taken
            .as_ref()
            .is_some_and(|input| input.arrived_under.number < self.sent.number)
        {
            let Some(later) = self.by_pts.take(pts_ns) else {
                break;
            };
            taken = Some(later);
        }
        // AV1 temporal units and VP9 superframes can decode to several pictures
        let input = taken.unwrap_or_else(|| DecoderInput {
            arrival_ns: self
                .last_taken
                .filter(|last| last.pts_ns == pts_ns)
                .map_or(0, |last| last.arrival_ns),
            arrived_under: self.sent,
            ..DecoderInput::default()
        });
        self.last_taken = Some(TakenInput {
            pts_ns,
            arrival_ns: input.arrival_ns,
        });
        input
    }

    async fn send_segments_through(
        &mut self,
        number: u64,
        out: &mut dyn OutputSink,
    ) -> Result<PushOutcome, G2gError> {
        let mut outcome = PushOutcome::Accepted;
        while let Some(next) = self
            .unsent
            .pop_front_if(|next| next.segment.number <= number)
        {
            self.sent = next.segment;
            outcome = out.push(next.packet).await?;
        }
        Ok(outcome)
    }

    // ahead of the caps and the picture `input` decoded to
    pub(crate) async fn send_segments_before(
        &mut self,
        input: &DecoderInput,
        out: &mut dyn OutputSink,
    ) -> Result<PushOutcome, G2gError> {
        self.send_segments_through(input.arrived_under.number, out)
            .await
    }

    pub(crate) async fn send_all_segments(
        &mut self,
        out: &mut dyn OutputSink,
    ) -> Result<PushOutcome, G2gError> {
        self.send_segments_through(self.newest.number, out).await
    }

    pub(crate) async fn add_segment(
        &mut self,
        segment: Segment,
        out: &mut dyn OutputSink,
    ) -> Result<PushOutcome, G2gError> {
        self.add_event(segment, PipelinePacket::Segment(segment), out)
            .await
    }

    #[cfg(all(
        any(target_os = "linux", target_os = "macos", windows),
        feature = "ffmpeg"
    ))]
    pub(crate) async fn add_gap(
        &mut self,
        gap: PipelinePacket,
        out: &mut dyn OutputSink,
    ) -> Result<PushOutcome, G2gError> {
        self.add_event(self.newest.segment, gap, out).await
    }

    async fn add_event(
        &mut self,
        segment: Segment,
        packet: PipelinePacket,
        out: &mut dyn OutputSink,
    ) -> Result<PushOutcome, G2gError> {
        self.newest = NumberedSegment {
            number: self.newest.number + 1,
            segment,
        };
        self.unsent.push_back(UnsentEvent {
            segment: self.newest,
            packet,
        });
        if self.by_pts.is_empty() {
            return self.send_all_segments(out).await;
        }
        Ok(PushOutcome::Accepted)
    }

    // for a decoder that dropped what it held
    pub(crate) async fn flush(
        &mut self,
        out: &mut dyn OutputSink,
    ) -> Result<PushOutcome, G2gError> {
        self.by_pts = PendingByPts::default();
        self.last_taken = None;
        self.send_all_segments(out).await?;
        out.push(PipelinePacket::Flush).await
    }
}
