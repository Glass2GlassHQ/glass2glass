// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! RFC 2198 framing and same-payload-type audio recovery.

use alloc::borrow::Cow;
use alloc::collections::VecDeque;
use alloc::vec::Vec;

use g2g_core::rtp::{RtpHeader, RTP_HEADER_LEN};

use crate::rtpjitter::RtpJitterBuffer;

// A small window of original packet headers is enough to bracket a redundant block.
const HISTORY_LIMIT: usize = 16;
const REDUNDANT_HEADER_LEN: usize = 4;

#[derive(Debug)]
pub(crate) enum MediaPacket<'a> {
    Plain(&'a [u8]),
    Red(RedPacket<'a>),
}

impl<'a> MediaPacket<'a> {
    pub(crate) fn parse(packet: &'a [u8], red_pt: Option<u8>) -> Option<Self> {
        if red_pt.is_some_and(|pt| packet.get(1).is_some_and(|byte| byte & 0x7f == pt)) {
            RedPacket::parse(packet).map(Self::Red)
        } else {
            Some(Self::Plain(packet))
        }
    }

    pub(crate) fn primary(&self) -> Cow<'a, [u8]> {
        match self {
            Self::Plain(packet) => Cow::Borrowed(packet),
            Self::Red(red) => Cow::Owned(red.primary()),
        }
    }
}

#[derive(Debug)]
pub(crate) struct RedPacket<'a> {
    primary_header: RtpHeader,
    wire_header: &'a [u8],
    primary_payload: &'a [u8],
    redundant_headers: &'a [u8],
    redundant_data: &'a [u8],
}

impl<'a> RedPacket<'a> {
    fn parse(packet: &'a [u8]) -> Option<Self> {
        let parsed = RtpHeader::parse(packet)?;
        let (wire_header, payload) = packet.split_at_checked(parsed.payload_offset)?;
        let payload = payload.get(..parsed.payload_len)?;
        let mut remaining = payload;
        let mut redundant_len = 0usize;
        while remaining.first()? & 0x80 != 0 {
            let (header, rest) = remaining.split_first_chunk::<REDUNDANT_HEADER_LEN>()?;
            redundant_len = redundant_len.checked_add(block_len(header))?;
            remaining = rest;
        }
        let redundant_headers = &payload[..payload.len() - remaining.len()];
        let (&payload_type, data) = remaining.split_first()?;
        if payload_type == parsed.header.payload_type {
            return None; // the primary cannot be another copy of the RED wrapper
        }
        let (redundant_data, primary_payload) = data.split_at_checked(redundant_len)?;
        Some(Self {
            primary_header: RtpHeader {
                payload_type,
                ..parsed.header
            },
            wire_header,
            primary_payload,
            redundant_headers,
            redundant_data,
        })
    }

    fn primary(&self) -> Vec<u8> {
        // Keep the primary's marker, CSRCs and extensions. RTP padding was stripped on parse.
        let mut packet = Vec::with_capacity(self.wire_header.len() + self.primary_payload.len());
        packet.extend_from_slice(self.wire_header);
        packet[0] &= !0x20;
        packet[1] = (packet[1] & 0x80) | self.primary_header.payload_type;
        packet.extend_from_slice(self.primary_payload);
        packet
    }

    fn redundant_blocks(&self) -> impl Iterator<Item = (u8, u32, &'a [u8])> + '_ {
        self.redundant_headers
            .as_chunks::<REDUNDANT_HEADER_LEN>()
            .0
            .iter()
            .scan(self.redundant_data, |data, header| {
                let (block, rest) = data.split_at_checked(block_len(header))?;
                *data = rest;
                let offset = u32::from(u16::from_be_bytes([header[1], header[2]]) >> 2);
                Some((header[0] & 0x7f, offset, block))
            })
    }
}

fn block_len(header: &[u8; REDUNDANT_HEADER_LEN]) -> usize {
    usize::from(u16::from_be_bytes([header[2] & 0x03, header[3]]))
}

#[derive(Debug, Default)]
pub(crate) struct RedRecovery {
    history: VecDeque<RtpHeader>,
}

impl RedRecovery {
    pub(crate) fn observe(&mut self, header: RtpHeader) {
        if self
            .history
            .iter()
            .any(|seen| seen.ssrc == header.ssrc && seen.sequence == header.sequence)
        {
            return;
        }
        if self.history.len() == HISTORY_LIMIT {
            self.history.pop_front();
        }
        self.history.push_back(header);
    }

    pub(crate) fn repair(&self, red: &RedPacket<'_>, jitter: &mut RtpJitterBuffer, now: u64) {
        let primary = red.primary_header;
        for (pt, offset, data) in red.redundant_blocks() {
            if pt != primary.payload_type || offset == 0 || data.is_empty() {
                continue;
            }
            let Some(sequence) = self.sequence_for(primary, offset) else {
                continue;
            };
            if !jitter.is_missing(sequence) {
                continue;
            }
            // Only the primary carries the original marker, CSRCs or extensions.
            let header = RtpHeader {
                sequence,
                timestamp: primary.timestamp.wrapping_sub(offset),
                marker: false,
                ..primary
            };
            let mut packet = Vec::with_capacity(RTP_HEADER_LEN + data.len());
            packet.extend_from_slice(&header.to_bytes());
            packet.extend_from_slice(data);
            jitter.push(&packet, now);
        }
    }

    fn adjacent_steps(&self, primary: RtpHeader) -> impl Iterator<Item = u32> + '_ {
        let same_stream = move |header: &RtpHeader| {
            header.ssrc == primary.ssrc && header.payload_type == primary.payload_type
        };
        self.history
            .iter()
            .copied()
            .filter(same_stream)
            .flat_map(move |earlier| {
                self.history
                    .iter()
                    .copied()
                    .chain(core::iter::once(primary))
                    .filter(same_stream)
                    .filter(move |later| later.sequence == earlier.sequence.wrapping_add(1))
                    .map(move |later| later.timestamp.wrapping_sub(earlier.timestamp))
            })
    }

    // RED carries timestamps but no sequence number for a redundant block. Use the
    // closest real packets bracketing it, and only repair an exact constant-cadence slot.
    fn sequence_for(&self, primary: RtpHeader, offset: u32) -> Option<u16> {
        let mut before = None;
        let mut after = (0, primary.sequence);
        for header in &self.history {
            let seq_distance = primary.sequence.wrapping_sub(header.sequence);
            if header.ssrc != primary.ssrc
                || header.payload_type != primary.payload_type
                || !(1..=0x7fff).contains(&seq_distance)
            {
                continue;
            }
            let distance = primary.timestamp.wrapping_sub(header.timestamp);
            if distance >= 1 << 31 {
                continue;
            }
            if distance == offset {
                return None; // this timestamp already arrived as a primary
            }
            if distance > offset && before.is_none_or(|(best, _)| distance < best) {
                before = Some((distance, header.sequence));
            } else if distance < offset && distance > after.0 {
                after = (distance, header.sequence);
            }
        }
        let (before_offset, before_seq) = before?;
        let span = u32::from(after.1.wrapping_sub(before_seq));
        let ticks = before_offset - after.0;
        let from_before = before_offset - offset;
        if !(2..=0x7fff).contains(&span) || !ticks.is_multiple_of(span) {
            return None;
        }
        let step = ticks / span;
        // Opus DTX keeps sequence numbers contiguous across a timestamp jump.
        let mut seen_steps = self.adjacent_steps(primary).peekable();
        if seen_steps.peek().is_some() && !seen_steps.any(|seen| seen == step) {
            return None;
        }
        from_before
            .is_multiple_of(step)
            .then(|| before_seq.wrapping_add((from_before / step) as u16))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::rtp::RtpHeaderExtension;

    const OPUS_PT: u8 = 111;
    const OPUS_FRAME_TICKS: u32 = 960;

    fn opus(sequence: u16, timestamp: u32) -> RtpHeader {
        RtpHeader {
            payload_type: OPUS_PT,
            marker: false,
            sequence,
            timestamp,
            ssrc: 42,
        }
    }

    #[test]
    fn redundant_block_after_a_dtx_jump_gets_no_sequence_slot() {
        let mut recovery = RedRecovery::default();
        recovery.observe(opus(9, 0));
        recovery.observe(opus(10, OPUS_FRAME_TICKS));
        let block_offset = 2 * OPUS_FRAME_TICKS;
        // 11 and 12 were lost after silence, at 4800 and 5760 ticks.
        assert_eq!(
            recovery.sequence_for(opus(13, 7 * OPUS_FRAME_TICKS), block_offset),
            None
        );
        assert_eq!(
            recovery.sequence_for(opus(13, 4 * OPUS_FRAME_TICKS), block_offset),
            Some(11)
        );
    }

    #[test]
    fn unwrapping_preserves_primary_header_fields_and_removes_padding() {
        let header = RtpHeader {
            payload_type: 116,
            marker: true,
            sequence: 56,
            timestamp: 1_200,
            ssrc: 42,
        };
        let extension = RtpHeaderExtension {
            id: 3,
            data: &[0x43, 0x21],
        };
        let mut wire = [0; 64];
        let offset = header
            .write_with_extensions(&[extension], &mut wire)
            .unwrap();
        wire[0] |= 0x20;
        let payload = [111, 0xaa, 0xbb, 0, 2];
        wire[offset..offset + payload.len()].copy_from_slice(&payload);
        let packet = RedPacket::parse(&wire[..offset + payload.len()])
            .unwrap()
            .primary();
        let parsed = RtpHeader::parse(&packet).unwrap();
        assert_eq!(
            parsed.header,
            RtpHeader {
                payload_type: 111,
                ..header
            }
        );
        assert_eq!(RtpHeader::find_extension(&packet, 3), Some(extension.data));
        assert_eq!(&packet[parsed.payload_offset..], [0xaa, 0xbb]);
        assert_eq!(packet[0] & 0x20, 0);
    }
}
