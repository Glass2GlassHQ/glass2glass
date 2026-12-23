// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::task::{Context, Poll};

use g2g_core::{G2gError, OutputSink, PipelinePacket, PushOutcome};

// each klv's file offset, key and value
pub(crate) fn klvs(file: &[u8]) -> Vec<(usize, &[u8], &[u8])> {
    let mut found = Vec::new();
    let mut at = 0;
    while at < file.len() {
        let first = file[at + 16];
        let length_bytes = if first < 0x80 {
            0
        } else {
            usize::from(first & 0x7F)
        };
        let value_at = at + 17 + length_bytes;
        let len = match length_bytes {
            0 => usize::from(first),
            _ => file[at + 17..value_at]
                .iter()
                .fold(0, |len, &byte| len << 8 | usize::from(byte)),
        };
        found.push((at, &file[at..at + 16], &file[value_at..value_at + len]));
        at = value_at + len;
    }
    found
}

pub(crate) fn header_set(file: &[u8], kind: u8) -> Option<Vec<u8>> {
    klvs(file)
        .iter()
        .find(|(_, key, _)| key[4..6] == [0x02, 0x53] && key[12] == 1 && key[14] == kind)
        .map(|(_, _, value)| value.to_vec())
}

pub(crate) fn item(set: &[u8], tag: u16) -> Option<&[u8]> {
    let mut at = 0;
    while at < set.len() {
        let field = |at: usize| u16::from_be_bytes([set[at], set[at + 1]]);
        let end = at + 4 + usize::from(field(at + 2));
        if field(at) == tag {
            return Some(&set[at + 4..end]);
        }
        at = end;
    }
    None
}

#[derive(Default)]
pub(crate) struct Written(pub(crate) Vec<u8>);

impl OutputSink for Written {
    fn poll_push(
        &mut self,
        _cx: &mut Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            self.0.extend(frame.domain.as_system_slice().unwrap());
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}
