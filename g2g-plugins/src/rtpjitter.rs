// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Sans-IO RTP jitter buffer (RFC 3550 receive-side), the reordering stage that
//! sits between a socket and the [`RtpH264Depayloader`](crate::rtpdepay). A UDP
//! network delivers RTP packets out of order, duplicated, or not at all; feeding
//! that raw stream straight to the depayloader corrupts reassembly (a reorder
//! looks like a loss and resets the in-flight access unit). This buffer absorbs
//! that: it orders packets by sequence number and releases them in order, holds
//! a packet only until its missing predecessors are either filled or declared
//! lost (a bounded latency), and drops duplicates and packets that arrive too
//! late to matter.
//!
//! No I/O and no clock of its own: the caller supplies a monotonic `now_ns` to
//! [`push`](RtpJitterBuffer::push) / [`pop`](RtpJitterBuffer::pop) and uses
//! [`next_deadline_ns`](RtpJitterBuffer::next_deadline_ns) to schedule a flush
//! when the network goes quiet. `UdpSrc` wires this in; the unit tests drive it
//! directly with hand-built packets.
//!
//! Scope: reordering, loss/duplicate/late detection, and bounded-latency
//! release. RTCP receiver reports, NACK/RTX retransmission, and FEC are the
//! larger receive-side follow-ups (design/TODO.md).

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use g2g_core::log::Target;
// The sequence number lives at bytes 2..4 of the fixed header.
use g2g_core::rtp::{RtpSequenceExtender, RtpTimestampExtender, RTP_HEADER_LEN};
use g2g_core::time::ticks_to_ns;

const LOG_CATEGORY: &str = "rtpjitterbuffer";

/// Release policy. A packet missing a predecessor is held at most `max_hold_ns`
/// (then the gap is declared lost), and the buffer never grows past `max_depth`
/// packets (a flood forces release). `max_depth == 0` disables buffering:
/// packets pass straight through in arrival order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JitterConfig {
    pub max_hold_ns: u64,
    pub max_depth: usize,
}

impl JitterConfig {
    /// A modest live default: hold a gap up to `ms` milliseconds, cap at `depth`
    /// buffered packets.
    pub fn new(ms: u64, depth: usize) -> Self {
        Self {
            max_hold_ns: ms * 1_000_000,
            max_depth: depth,
        }
    }
}

impl Default for JitterConfig {
    fn default() -> Self {
        // 50 ms / 64 packets: tolerates typical LAN reorder without adding much
        // latency, and bounds memory under a burst.
        Self::new(50, 64)
    }
}

/// Running counters, for observability and tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct JitterStats {
    /// Packets accepted into the buffer (excludes malformed / late / duplicate).
    pub received: u64,
    /// Packets that arrived out of order (an earlier sequence after a later one).
    pub reordered: u64,
    /// Packets declared lost (skipped gaps).
    pub lost: u64,
    /// Duplicate sequence numbers dropped.
    pub duplicates: u64,
    /// Packets dropped because their sequence was already released (too late).
    pub late: u64,
}

struct Buffered {
    data: Vec<u8>,
    arrival_ns: u64,
}

// gst's rtpjitterbuffer resets after this many consecutive packets outside its window
const SEQUENCE_RESTART_RUN: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceContinuity {
    Continues,
    // the sender started its sequence numbers over, as a restarted encoder keeping its SSRC does
    Restarted { silence_ns: u64 },
}

struct RestartCandidate {
    seq: u16,
    packet: Buffered,
}

/// A jitter buffer keyed by *extended* sequence number, so the 16-bit RTP
/// sequence's wraparound is handled by unrolling it into a monotonic counter.
pub struct RtpJitterBuffer {
    config: JitterConfig,
    /// Buffered packets awaiting in-order release, keyed by extended sequence.
    packets: BTreeMap<u64, Buffered>,
    /// Next extended sequence to release; `None` until the first packet sets the
    /// baseline.
    next: Option<u64>,
    // until the first release a packet before the baseline still fits in front of it
    released_any: bool,
    sequence_extender: RtpSequenceExtender,
    /// Hold every packet `max_hold_ns` past its arrival, not only one behind a
    /// gap, so the output runs a constant delay behind the network.
    constant_delay: bool,
    stats: JitterStats,
    // consecutive packets older than the buffer can hold, emptied by any packet inside it
    restart_run: Vec<RestartCandidate>,
    last_accepted_arrival_ns: u64,
}

impl core::fmt::Debug for RtpJitterBuffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RtpJitterBuffer")
            .field("config", &self.config)
            .field("buffered", &self.packets.len())
            .field("next", &self.next)
            .field("stats", &self.stats)
            .finish()
    }
}

impl RtpJitterBuffer {
    pub fn new(config: JitterConfig) -> Self {
        Self {
            config,
            packets: BTreeMap::new(),
            next: None,
            released_any: false,
            sequence_extender: RtpSequenceExtender::new(),
            constant_delay: false,
            stats: JitterStats::default(),
            restart_run: Vec::new(),
            last_accepted_arrival_ns: 0,
        }
    }

    /// Release every packet `max_hold_ns` after it arrived, in order, instead of
    /// as soon as its predecessors are in. A packet that fills a gap late (a
    /// retransmission) keeps the slot of the packet after it, so recovery does
    /// not push the whole output back.
    pub fn with_constant_delay(mut self) -> Self {
        self.constant_delay = true;
        self
    }

    // a new RTP stream starts its own sequence numbers, so nothing buffered from the old one carries over
    pub fn restart(&mut self) {
        self.packets.clear();
        self.next = None;
        self.released_any = false;
        self.sequence_extender = RtpSequenceExtender::new();
        self.restart_run.clear();
    }

    pub fn stats(&self) -> JitterStats {
        self.stats
    }

    /// Number of packets currently buffered.
    pub fn buffered(&self) -> usize {
        self.packets.len()
    }

    /// Insert one RTP packet, stamped with arrival time `now_ns`. Malformed,
    /// duplicate, and too-late packets are counted and dropped; everything else
    /// is buffered for in-order release. The first packet sets the release
    /// baseline.
    pub fn push(&mut self, packet: &[u8], now_ns: u64) -> SequenceContinuity {
        if packet.len() < RTP_HEADER_LEN {
            return SequenceContinuity::Continues;
        }
        let seq = u16::from_be_bytes([packet[2], packet[3]]);
        let prev_high = self.sequence_extender.highest();
        let ext = self.sequence_extender.extend(seq);

        match self.next {
            None => self.next = Some(ext),
            Some(next) if ext < next && !self.released_any => self.next = Some(ext),
            Some(next) if ext < next => {
                // Already released past this sequence: too late to use.
                self.stats.late += 1;
                if next - ext > self.config.max_depth as u64 {
                    return self.extend_restart_run(seq, packet, now_ns);
                }
                return SequenceContinuity::Continues;
            }
            Some(_) => {}
        }
        self.restart_run.clear();
        if self.packets.contains_key(&ext) {
            self.stats.duplicates += 1;
            return SequenceContinuity::Continues;
        }
        // Out of order if it sits behind a packet we have already seen.
        if matches!(prev_high, Some(high) if ext < high) {
            self.stats.reordered += 1;
        }
        self.stats.received += 1;
        let following_arrival_ns = self
            .packets
            .range(ext + 1..)
            .next()
            .map(|(_, following)| following.arrival_ns);
        let arrival_ns = match following_arrival_ns {
            Some(following) if self.constant_delay => following.min(now_ns),
            _ => now_ns,
        };
        self.packets.insert(
            ext,
            Buffered {
                data: packet.to_vec(),
                arrival_ns,
            },
        );
        self.last_accepted_arrival_ns = now_ns;
        SequenceContinuity::Continues
    }

    fn extend_restart_run(&mut self, seq: u16, packet: &[u8], now_ns: u64) -> SequenceContinuity {
        let follows_run = self
            .restart_run
            .last()
            .is_some_and(|last| last.seq.wrapping_add(1) == seq);
        if !follows_run {
            self.restart_run.clear();
        }
        self.restart_run.push(RestartCandidate {
            seq,
            packet: Buffered {
                data: packet.to_vec(),
                arrival_ns: now_ns,
            },
        });
        if self.restart_run.len() < SEQUENCE_RESTART_RUN {
            return SequenceContinuity::Continues;
        }
        let run = core::mem::take(&mut self.restart_run);
        let silence_ns = run[0]
            .packet
            .arrival_ns
            .saturating_sub(self.last_accepted_arrival_ns);
        self.stats.late -= run.len() as u64;
        self.restart();
        for candidate in run {
            self.push(&candidate.packet.data, candidate.packet.arrival_ns);
        }
        SequenceContinuity::Restarted { silence_ns }
    }

    /// Release the next in-order packet if one is ready: either the next
    /// expected sequence is present, or its predecessors are overdue
    /// (`max_hold_ns` elapsed for the held head) or the buffer is at
    /// `max_depth`, in which case the gap is declared lost and skipped. Returns
    /// `None` while still waiting. Call repeatedly to drain. In
    /// [`constant_delay`](Self::with_constant_delay) mode the next expected
    /// sequence waits out `max_hold_ns` too.
    pub fn pop(&mut self, now_ns: u64) -> Option<Vec<u8>> {
        let next = self.next?;
        let (&head, head_buf) = self.packets.iter().next()?;
        let head_is_next = head == next;
        // A gap precedes the head when it is not the next sequence. Hold for late
        // predecessors up to the bound; past it (by time or depth), declare
        // [next, head) lost and skip ahead.
        debug_assert!(head >= next, "released sequences are never re-buffered");
        let overdue = now_ns.saturating_sub(head_buf.arrival_ns) >= self.config.max_hold_ns;
        let full = self.packets.len() >= self.config.max_depth.max(1);
        let ready = overdue || (head_is_next && !self.constant_delay);
        if !ready && !full {
            return None;
        }
        if head > next {
            g2g_core::g2g_debug!(
                Target::category(LOG_CATEGORY),
                "declared {} packets lost before extended seq {head}",
                head - next
            );
        }
        self.stats.lost += head - next;
        let buf = self.packets.remove(&head).expect("head present");
        self.next = Some(head + 1);
        self.released_any = true;
        Some(buf.data)
    }

    /// The 16-bit sequence numbers currently missing: holes between the next
    /// expected sequence and the highest one buffered. Used to build NACK
    /// feedback; the span is bounded by the buffer depth.
    pub fn missing_seqs(&self) -> Vec<u16> {
        let mut out = Vec::new();
        let Some(next) = self.next else { return out };
        let Some((&last, _)) = self.packets.iter().next_back() else {
            return out;
        };
        // Bound the scan to a NACK window: a single far-ahead packet must not
        // make us walk (and reflect) a billion-entry gap. We buffer at most
        // max_depth packets, so holes past that window are lost, not NACKed.
        let window = self.config.max_depth.max(1) as u64;
        let end = last.min(next.saturating_add(window));
        let mut expected = next;
        for &present in self.packets.range(next..end).map(|(ext, _)| ext) {
            out.extend((expected..present).map(|ext| (ext & 0xFFFF) as u16));
            expected = present + 1;
        }
        out.extend((expected..end).map(|ext| (ext & 0xFFFF) as u16));
        out
    }

    #[cfg(any(feature = "udp-ingress", feature = "rtsp-server"))]
    pub(crate) fn is_missing(&self, sequence: u16) -> bool {
        let Some(next) = self.next else { return false };
        let Some((&last, _)) = self.packets.last_key_value() else {
            return false;
        };
        let mut extender = self.sequence_extender;
        let ext = extender.extend(sequence);
        (next..last).contains(&ext) && !self.packets.contains_key(&ext)
    }

    /// Nanoseconds until [`pop`](Self::pop) would next release a packet without
    /// any new arrival: `Some(0)` if one is ready now, `Some(delay)` if the head
    /// is waiting on a deadline, `None` if the buffer is empty (block on the
    /// socket). Drives the receive loop's timeout so a held packet still flushes
    /// when the network goes quiet.
    pub fn next_deadline_ns(&self, now_ns: u64) -> Option<u64> {
        let next = self.next?;
        let (&head, head_buf) = self.packets.iter().next()?;
        let head_is_next = head == next;
        if (head_is_next && !self.constant_delay)
            || self.packets.len() >= self.config.max_depth.max(1)
        {
            return Some(0);
        }
        let due = head_buf.arrival_ns + self.config.max_hold_ns;
        Some(due.saturating_sub(now_ns))
    }
}

// PTS counted from the first RTP timestamp, the sender picks a random start
#[derive(Debug, Default)]
pub struct RtpPtsRebase {
    timestamp_extender: RtpTimestampExtender,
    first_timestamp: Option<u64>,
}

impl RtpPtsRebase {
    pub fn new() -> Self {
        Self::default()
    }

    // a packet reordered before the first one clamps to zero
    pub fn pts_ns(&mut self, rtp_timestamp: u32, clock_rate: u32) -> u64 {
        let extended = self.timestamp_extender.extend(rtp_timestamp);
        let first = *self.first_timestamp.get_or_insert(extended);
        ticks_to_ns(extended.saturating_sub(first), clock_rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal RTP packet: header with `seq`, `marker`, and a one-byte
    /// payload tag so reordering is observable in the output.
    fn pkt(seq: u16, tag: u8) -> Vec<u8> {
        let s = seq.to_be_bytes();
        alloc::vec![0x80, 96, s[0], s[1], 0, 0, 0, 0, 0, 0, 0, 0, tag]
    }

    fn tag(p: &[u8]) -> u8 {
        p[RTP_HEADER_LEN]
    }

    #[test]
    fn in_order_passes_straight_through() {
        let mut jb = RtpJitterBuffer::new(JitterConfig::new(50, 64));
        let mut out = Vec::new();
        for s in 0..5u16 {
            jb.push(&pkt(s, s as u8), 0);
            while let Some(p) = jb.pop(0) {
                out.push(tag(&p));
            }
        }
        assert_eq!(out, alloc::vec![0, 1, 2, 3, 4]);
        assert_eq!(jb.stats().reordered, 0);
        assert_eq!(jb.stats().lost, 0);
    }

    #[test]
    fn reordered_packets_are_released_in_sequence() {
        let mut jb = RtpJitterBuffer::new(JitterConfig::new(50, 64));
        // Arrive 0, 2, 1, 3: the buffer must emit 0,1,2,3 in order.
        for (s, t) in [(0u16, 0u8), (2, 2), (1, 1), (3, 3)] {
            jb.push(&pkt(s, t), 0);
        }
        let mut out = Vec::new();
        while let Some(p) = jb.pop(0) {
            out.push(tag(&p));
        }
        assert_eq!(out, alloc::vec![0, 1, 2, 3], "reordered into sequence");
        assert_eq!(jb.stats().reordered, 1, "packet 1 arrived after 2");
        assert_eq!(jb.stats().lost, 0, "nothing lost, just reordered");
    }

    #[test]
    fn missing_packet_is_skipped_after_the_hold_deadline() {
        let mut jb = RtpJitterBuffer::new(JitterConfig::new(50, 64));
        jb.push(&pkt(0, 0), 0);
        assert_eq!(jb.pop(0).map(|p| tag(&p)), Some(0));
        // Sequence 1 never arrives; 2 shows up at t=0. Before the deadline pop
        // waits; after 50 ms it gives up on 1 and releases 2.
        jb.push(&pkt(2, 2), 0);
        assert!(jb.pop(0).is_none(), "holds for the missing predecessor");
        assert_eq!(
            jb.pop(60_000_000).map(|p| tag(&p)),
            Some(2),
            "skips the gap once overdue"
        );
        assert_eq!(jb.stats().lost, 1, "sequence 1 declared lost");
    }

    #[test]
    fn full_buffer_forces_release_without_waiting() {
        // depth 2: a gap at seq 1 with two later packets buffered must release
        // immediately (no time elapsed), declaring the gap lost.
        let mut jb = RtpJitterBuffer::new(JitterConfig::new(10_000, 2));
        jb.push(&pkt(0, 0), 0);
        assert_eq!(jb.pop(0).map(|p| tag(&p)), Some(0));
        jb.push(&pkt(2, 2), 0);
        jb.push(&pkt(3, 3), 0);
        // Buffer is at depth; release proceeds even though max_hold is huge.
        assert_eq!(
            jb.pop(0).map(|p| tag(&p)),
            Some(2),
            "depth cap forces release"
        );
        assert_eq!(jb.stats().lost, 1);
    }

    #[test]
    fn a_packet_before_the_first_one_is_kept_until_the_first_release() {
        let config = JitterConfig::new(50, 64);
        let hold_ns = config.max_hold_ns;
        let mut jb = RtpJitterBuffer::new(config).with_constant_delay();
        // a second bonded link delivers 7 after 8 arrived on the first
        jb.push(&pkt(8, 8), 0);
        jb.push(&pkt(7, 7), 0);
        let released: Vec<u8> = core::iter::from_fn(|| jb.pop(hold_ns).map(|p| tag(&p))).collect();
        assert_eq!(released, alloc::vec![7, 8]);
        assert_eq!(jb.stats().late, 0);
        jb.push(&pkt(6, 6), hold_ns);
        assert_eq!(
            jb.stats().late,
            1,
            "after a release an earlier packet is late"
        );
    }

    #[test]
    fn a_sender_restarting_its_sequence_behind_the_window_is_followed() {
        const RELEASED: u16 = 100;
        const RESTART_SEQ: u16 = 10;
        const SILENCE_NS: u64 = 2_000_000_000;
        let config = JitterConfig::new(50, 64);
        assert!(u64::from(RELEASED - RESTART_SEQ) > config.max_depth as u64);
        let mut jb = RtpJitterBuffer::new(config);
        for s in 0..RELEASED {
            jb.push(&pkt(s, 0), 0);
            while jb.pop(0).is_some() {}
        }
        let run = SEQUENCE_RESTART_RUN as u16;
        for s in RESTART_SEQ..RESTART_SEQ + run - 1 {
            assert_eq!(
                jb.push(&pkt(s, s as u8), SILENCE_NS),
                SequenceContinuity::Continues
            );
        }
        let last = RESTART_SEQ + run - 1;
        assert_eq!(
            jb.push(&pkt(last, last as u8), SILENCE_NS),
            SequenceContinuity::Restarted {
                silence_ns: SILENCE_NS
            }
        );
        let released: Vec<u8> =
            core::iter::from_fn(|| jb.pop(SILENCE_NS).map(|p| tag(&p))).collect();
        let expected: Vec<u8> = (RESTART_SEQ..=last).map(|s| s as u8).collect();
        assert_eq!(released, expected);
        assert_eq!(jb.stats().late, 0);
    }

    #[test]
    fn duplicate_and_late_packets_are_dropped() {
        let mut jb = RtpJitterBuffer::new(JitterConfig::new(50, 64));
        jb.push(&pkt(5, 5), 0);
        jb.push(&pkt(5, 5), 0); // duplicate before release
        assert_eq!(jb.stats().duplicates, 1);
        assert_eq!(jb.pop(0).map(|p| tag(&p)), Some(5));
        // Sequence 5 already released: a re-arrival is too late.
        jb.push(&pkt(5, 5), 0);
        assert_eq!(jb.stats().late, 1);
        assert!(jb.pop(0).is_none());
    }

    #[test]
    fn handles_16bit_sequence_wraparound() {
        let mut jb = RtpJitterBuffer::new(JitterConfig::new(50, 64));
        // Around the wrap: 65534, 65535, 0, 1 must stay in order.
        for (s, t) in [(65534u16, 10u8), (0, 12), (65535, 11), (1, 13)] {
            jb.push(&pkt(s, t), 0);
        }
        let mut out = Vec::new();
        while let Some(p) = jb.pop(0) {
            out.push(tag(&p));
        }
        assert_eq!(
            out,
            alloc::vec![10, 11, 12, 13],
            "monotonic across the u16 wrap"
        );
        assert_eq!(jb.stats().lost, 0);
    }

    #[test]
    fn missing_seqs_reports_holes_up_to_the_highest_buffered() {
        let mut jb = RtpJitterBuffer::new(JitterConfig::new(50, 64));
        // Buffer 0, then 2 and 4 with 1 and 3 missing.
        for s in [0u16, 2, 4] {
            jb.push(&pkt(s, s as u8), 0);
        }
        assert_eq!(
            jb.pop(0).map(|p| tag(&p)),
            Some(0),
            "release the contiguous head"
        );
        // Now next=1; holes before the highest buffered (4) are 1 and 3.
        assert_eq!(jb.missing_seqs(), alloc::vec![1, 3]);
    }

    #[test]
    fn missing_seqs_is_bounded_by_window_not_the_gap() {
        let mut jb = RtpJitterBuffer::new(JitterConfig::new(50, 64));
        jb.push(&pkt(0, 0), 0);
        assert_eq!(jb.pop(0).map(|p| tag(&p)), Some(0)); // next = 1
                                                         // A single far-ahead packet must not make the NACK list span the whole
                                                         // gap; it is bounded by the depth window.
        jb.push(&pkt(5000, 1), 0);
        let missing = jb.missing_seqs();
        assert_eq!(missing.len(), 64, "bounded to the depth window, not ~5000");
        assert_eq!(missing[0], 1);
    }

    #[test]
    fn passthrough_mode_when_depth_zero() {
        let mut jb = RtpJitterBuffer::new(JitterConfig::new(0, 0));
        // depth 0 -> .max(1) means a single gap releases immediately: behaves
        // like the old in-order forwarder (no reorder tolerance).
        jb.push(&pkt(0, 0), 0);
        assert_eq!(jb.pop(0).map(|p| tag(&p)), Some(0));
        jb.push(&pkt(2, 2), 0);
        assert_eq!(
            jb.pop(0).map(|p| tag(&p)),
            Some(2),
            "no holding without depth"
        );
    }

    #[test]
    fn pts_rebase_counts_across_timestamp_wraps() {
        const CLOCK_RATE: u32 = 90_000;
        const STEP_TICKS: u32 = 1 << 30;
        const STEPS: u32 = 12;
        let mut rebase = RtpPtsRebase::new();
        let first = u32::MAX - 5;
        assert_eq!(rebase.pts_ns(first, CLOCK_RATE), 0);
        for step in 1..=STEPS {
            let rtp_timestamp = first.wrapping_add(step.wrapping_mul(STEP_TICKS));
            let ticks = u64::from(step) * u64::from(STEP_TICKS);
            assert_eq!(
                rebase.pts_ns(rtp_timestamp, CLOCK_RATE),
                ticks_to_ns(ticks, CLOCK_RATE),
                "step {step} keeps counting past the 32-bit wrap"
            );
        }
    }

    #[test]
    fn pts_rebase_clamps_a_packet_reordered_before_the_first() {
        const CLOCK_RATE: u32 = 90_000;
        let mut rebase = RtpPtsRebase::new();
        assert_eq!(rebase.pts_ns(10, CLOCK_RATE), 0);
        assert_eq!(rebase.pts_ns(5, CLOCK_RATE), 0, "not 2^32 ticks ahead");
        assert_eq!(rebase.pts_ns(10 + CLOCK_RATE, CLOCK_RATE), 1_000_000_000);
    }
}
