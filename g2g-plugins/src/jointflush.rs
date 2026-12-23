// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::PipelinePacket;

// links hold up to 8 packets each, and a branch has several of them ahead of its Flush
const MOST_FRAMES_BEFORE_A_FLUSH: usize = 32;

#[derive(Debug)]
pub(crate) enum FanInEvent {
    AllInputsFlushed,
    // the other inputs play on
    InputFlushed(usize),
    Packet(usize, PipelinePacket),
}

#[derive(Debug, Clone, Default)]
struct InputFlushes {
    flushes: usize,
    frames_since_another_input_flushed: usize,
    ended: bool,
}

#[derive(Debug)]
pub(crate) struct JointFlush {
    inputs: Vec<InputFlushes>,
    // the inputs of one seek flush one after another, so packets wait here from the first Flush to the last
    events: VecDeque<FanInEvent>,
}

impl JointFlush {
    pub(crate) fn new(inputs: usize) -> Self {
        Self {
            inputs: vec![InputFlushes::default(); inputs],
            events: VecDeque::new(),
        }
    }

    pub(crate) fn push(&mut self, input: usize, packet: PipelinePacket) {
        if matches!(packet, PipelinePacket::Flush) {
            self.drop_held(input);
            let state = &mut self.inputs[input];
            state.flushes += 1;
            state.frames_since_another_input_flushed = 0;
        } else {
            let awaits_flush = self.awaits_flush_of(input);
            match packet {
                PipelinePacket::Eos => {
                    if awaits_flush {
                        self.drop_held(input);
                    }
                    self.inputs[input].ended = true;
                }
                PipelinePacket::DataFrame(_) if awaits_flush => {
                    self.inputs[input].frames_since_another_input_flushed += 1;
                }
                _ => {}
            }
            self.events.push_back(FanInEvent::Packet(input, packet));
        }
        if self.most_flushes() > 0 && !self.awaits_any_flush() {
            self.settle();
        }
    }

    pub(crate) fn pop(&mut self) -> Option<FanInEvent> {
        if self.awaits_any_flush() {
            return None;
        }
        self.events.pop_front()
    }

    // `None` when no Flush is awaited
    pub(crate) fn may_read_input(&self, input: usize) -> Option<bool> {
        self.awaits_any_flush().then(|| self.awaits_flush_of(input))
    }

    fn settle(&mut self) {
        let every_input_flushed = self
            .inputs
            .iter()
            .all(|input| input.ended || input.flushes > 0);
        if every_input_flushed {
            self.events.push_front(FanInEvent::AllInputsFlushed);
        } else {
            for (index, input) in self.inputs.iter().enumerate() {
                if input.flushes > 0 {
                    self.events.push_front(FanInEvent::InputFlushed(index));
                }
            }
        }
        for input in &mut self.inputs {
            input.flushes = 0;
            input.frames_since_another_input_flushed = 0;
        }
    }

    fn most_flushes(&self) -> usize {
        self.inputs
            .iter()
            .map(|input| input.flushes)
            .max()
            .unwrap_or(0)
    }

    fn awaits_flush_of(&self, input: usize) -> bool {
        let state = &self.inputs[input];
        !state.ended
            && state.flushes < self.most_flushes()
            && state.frames_since_another_input_flushed <= MOST_FRAMES_BEFORE_A_FLUSH
    }

    fn awaits_any_flush(&self) -> bool {
        (0..self.inputs.len()).any(|input| self.awaits_flush_of(input))
    }

    // caps and tags stand after a Flush
    fn drop_held(&mut self, flushed: usize) {
        self.events.retain(|event| match event {
            FanInEvent::Packet(input, packet) => {
                *input != flushed
                    || matches!(
                        packet,
                        PipelinePacket::CapsChanged(_) | PipelinePacket::Tags { .. }
                    )
            }
            _ => true,
        });
    }
}

#[derive(Debug, Default)]
pub(crate) struct FlushLead {
    // how many more Flushes one input has received than the other
    ahead: i64,
    // frames of the input that is behind
    frames_before_its_flush: usize,
}

impl FlushLead {
    pub(crate) fn is_ahead(&self) -> bool {
        self.ahead > 0
    }

    pub(crate) fn is_behind(&self) -> bool {
        self.ahead < 0
    }

    pub(crate) fn flushed(&mut self) {
        self.ahead += 1;
        self.frames_before_its_flush = 0;
    }

    pub(crate) fn other_flushed(&mut self) {
        self.ahead -= 1;
        self.frames_before_its_flush = 0;
    }

    pub(crate) fn note_frame(&mut self) {
        if self.is_behind() {
            self.note_frame_before_a_flush();
        }
    }

    pub(crate) fn note_frame_of_other(&mut self) {
        if self.is_ahead() {
            self.note_frame_before_a_flush();
        }
    }

    fn note_frame_before_a_flush(&mut self) {
        self.frames_before_its_flush += 1;
        if self.frames_before_its_flush > MOST_FRAMES_BEFORE_A_FLUSH {
            *self = Self::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::frame::Frame;
    use g2g_core::FrameTiming;

    fn frame(pts_ns: u64) -> PipelinePacket {
        let timing = FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        };
        PipelinePacket::DataFrame(Frame::from_system_bytes(Vec::new(), timing, 0))
    }

    fn popped(joint: &mut JointFlush) -> Vec<(&'static str, usize, u64)> {
        core::iter::from_fn(|| joint.pop())
            .map(|event| match event {
                FanInEvent::AllInputsFlushed => ("all flushed", 0, 0),
                FanInEvent::InputFlushed(input) => ("flushed", input, 0),
                FanInEvent::Packet(input, PipelinePacket::DataFrame(frame)) => {
                    ("frame", input, frame.timing.pts_ns)
                }
                FanInEvent::Packet(input, _) => ("other", input, 0),
            })
            .collect()
    }

    #[test]
    fn frames_from_before_a_seek_are_dropped_and_those_after_it_kept() {
        let mut joint = JointFlush::new(2);
        joint.push(1, PipelinePacket::Flush);
        joint.push(1, frame(1));
        joint.push(0, frame(900));
        assert!(popped(&mut joint).is_empty());
        assert_eq!(joint.may_read_input(0), Some(true));
        assert_eq!(joint.may_read_input(1), Some(false));
        joint.push(0, PipelinePacket::Flush);
        assert_eq!(popped(&mut joint), [("all flushed", 0, 0), ("frame", 1, 1)]);
        assert_eq!(joint.may_read_input(0), None);
    }

    #[test]
    fn an_input_that_flushes_alone_loses_no_frame_of_the_others() {
        let mut joint = JointFlush::new(2);
        joint.push(1, PipelinePacket::Flush);
        joint.push(1, frame(7));
        let others = MOST_FRAMES_BEFORE_A_FLUSH as u64 + 1;
        for pts_ns in 0..others {
            assert!(popped(&mut joint).is_empty());
            joint.push(0, frame(pts_ns));
        }
        let mut expected = vec![("flushed", 1, 0), ("frame", 1, 7)];
        expected.extend((0..others).map(|pts_ns| ("frame", 0, pts_ns)));
        assert_eq!(popped(&mut joint), expected);
    }

    #[test]
    fn an_ended_input_has_no_flush_to_wait_for() {
        let mut joint = JointFlush::new(2);
        joint.push(0, PipelinePacket::Eos);
        popped(&mut joint);
        joint.push(1, PipelinePacket::Flush);
        assert_eq!(popped(&mut joint), [("all flushed", 0, 0)]);

        let mut ends_after_the_flush = JointFlush::new(2);
        ends_after_the_flush.push(1, PipelinePacket::Flush);
        ends_after_the_flush.push(0, frame(900));
        ends_after_the_flush.push(0, PipelinePacket::Eos);
        assert_eq!(
            popped(&mut ends_after_the_flush),
            [("all flushed", 0, 0), ("other", 0, 0)]
        );
    }
}
