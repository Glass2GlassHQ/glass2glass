// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::memory::SystemSlice;
use g2g_core::{FrameTiming, G2gError, MemoryDomain, OutputSink, PipelinePacket, VideoCodec};

use crate::annexb::insert_before_first_slice;
use crate::cea::{build_cc_sei, CcTriple};
use crate::presentationorder::PresentationOrder;

#[derive(Debug)]
enum Waiting {
    AccessUnit {
        frame: Frame,
        captions: Option<Vec<CcTriple>>,
    },
    Packet(PipelinePacket),
}

// Captions are assigned to pictures in display order, so an access unit waits here, in decode order, until its picture's turn.
#[derive(Debug)]
pub(crate) struct CaptionedUnits {
    codec: VideoCodec,
    order: PresentationOrder<PendingPicture>,
    waiting: VecDeque<Waiting>,
    first_waiting: u64,
}

#[derive(Debug)]
struct PendingPicture {
    position: u64,
    timing: FrameTiming,
}

impl CaptionedUnits {
    pub(crate) fn new(codec: VideoCodec) -> Self {
        Self {
            codec,
            order: PresentationOrder::new(codec),
            waiting: VecDeque::new(),
            first_waiting: 0,
        }
    }

    pub(crate) fn codec(&self) -> VideoCodec {
        self.codec
    }

    // `captions_for` is called once per picture, in display order
    pub(crate) async fn push(
        &mut self,
        frame: Frame,
        captions_for: impl FnMut(&FrameTiming) -> Vec<CcTriple>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let Some(access_unit) = frame.domain.as_system_slice() else {
            return Err(G2gError::UnsupportedDomain);
        };
        let picture = PendingPicture {
            position: self.first_waiting + self.waiting.len() as u64,
            timing: frame.timing,
        };
        let shown = self.order.push(access_unit, &frame.timing, picture);
        self.waiting.push_back(Waiting::AccessUnit {
            frame,
            captions: None,
        });
        self.assign(shown, captions_for);
        self.release(out).await
    }

    // `packet` keeps its place between the access units around it
    pub(crate) async fn push_packet(
        &mut self,
        packet: PipelinePacket,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        self.waiting.push_back(Waiting::Packet(packet));
        self.release(out).await
    }

    pub(crate) async fn finish(
        &mut self,
        captions_for: impl FnMut(&FrameTiming) -> Vec<CcTriple>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let shown = self.order.flush();
        self.assign(shown, captions_for);
        self.release(out).await
    }

    pub(crate) fn clear(&mut self) {
        self.order.clear();
        self.waiting.clear();
    }

    fn assign(
        &mut self,
        shown: Vec<PendingPicture>,
        mut captions_for: impl FnMut(&FrameTiming) -> Vec<CcTriple>,
    ) {
        for picture in shown {
            let index = (picture.position - self.first_waiting) as usize;
            if let Waiting::AccessUnit { captions, .. } = &mut self.waiting[index] {
                *captions = Some(captions_for(&picture.timing));
            }
        }
    }

    async fn release(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        while let Some(first) = self.waiting.pop_front() {
            let packet = match first {
                Waiting::Packet(packet) => packet,
                Waiting::AccessUnit {
                    frame,
                    captions: Some(captions),
                } => PipelinePacket::DataFrame(with_captions(frame, &captions, self.codec)),
                undecided => {
                    self.waiting.push_front(undecided);
                    break;
                }
            };
            self.first_waiting += 1;
            out.push(packet).await?;
        }
        Ok(())
    }
}

pub(crate) fn with_captions(mut frame: Frame, captions: &[CcTriple], codec: VideoCodec) -> Frame {
    if captions.is_empty() {
        return frame;
    }
    let captioned = frame.domain.as_system_slice().and_then(|access_unit| {
        insert_before_first_slice(access_unit, codec, &[build_cc_sei(captions, codec)])
    });
    if let Some(bytes) = captioned {
        frame.domain = MemoryDomain::System(SystemSlice::from_boxed(bytes.into_boxed_slice()));
    }
    frame
}
