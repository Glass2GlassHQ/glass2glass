// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec;
use alloc::vec::Vec;

// links hold up to 8 packets each, and a branch has several of them ahead of its Flush
pub const MOST_FRAMES_BEFORE_A_RESTART: usize = 32;

#[derive(Debug, Clone, Default)]
struct InputRestarts {
    restarts: usize,
    frames_since_the_last_restart: usize,
    ended: bool,
}

#[doc(hidden)]
#[derive(Debug)]
pub struct JointRestart {
    // the inputs of one seek flush one after another, and those of one loop begin their new segments so
    inputs: Vec<InputRestarts>,
}

impl JointRestart {
    pub fn new(inputs: usize) -> Self {
        Self {
            inputs: vec![InputRestarts::default(); inputs],
        }
    }

    pub fn add_input(&mut self) {
        self.inputs.push(InputRestarts::default());
    }

    pub fn note_restart(&mut self, input: usize) {
        let input = &mut self.inputs[input];
        input.restarts += 1;
        input.frames_since_the_last_restart = 0;
    }

    pub fn forget_restart(&mut self, input: usize) {
        self.inputs[input].restarts = 0;
    }

    pub fn note_frame(&mut self, input: usize) {
        if self.most_restarts() > 0 {
            self.inputs[input].frames_since_the_last_restart += 1;
        }
    }

    pub fn note_end(&mut self, input: usize) {
        self.inputs[input].ended = true;
    }

    pub fn has_ended(&self, input: usize) -> bool {
        self.inputs[input].ended
    }

    pub fn has_restarted(&self, input: usize) -> bool {
        self.inputs[input].restarts > 0
    }

    // the others play on when an input restarts alone
    pub fn every_input_restarted(&self) -> bool {
        self.inputs
            .iter()
            .all(|input| input.ended || input.restarts > 0)
    }

    pub fn awaits(&self, input: usize) -> bool {
        let one_plays_on = self
            .inputs
            .iter()
            .any(|input| input.frames_since_the_last_restart > MOST_FRAMES_BEFORE_A_RESTART);
        let input = &self.inputs[input];
        !input.ended && input.restarts < self.most_restarts() && !one_plays_on
    }

    pub fn is_waiting(&self) -> bool {
        (0..self.inputs.len()).any(|input| self.awaits(input))
    }

    // some input has restarted, and no other is waited for
    pub fn is_settled(&self) -> bool {
        self.most_restarts() > 0 && !self.is_waiting()
    }

    pub fn reset(&mut self) {
        for input in &mut self.inputs {
            input.restarts = 0;
            input.frames_since_the_last_restart = 0;
        }
    }

    fn most_restarts(&self) -> usize {
        self.inputs
            .iter()
            .map(|input| input.restarts)
            .max()
            .unwrap_or(0)
    }
}
