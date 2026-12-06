// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::time::Duration;

use tokio::time::Instant;

const ADAPT_INTERVAL: Duration = Duration::from_millis(250);
// a bottleneck queue shows up as round trips this far above the path's minimum
const QUEUE_DELAY_LIMIT: Duration = Duration::from_millis(20);
const DECREASE_PERCENT_OF_DELIVERED: u64 = 85;
const INCREASE_PERCENT: u64 = 105;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BitrateLimits {
    pub min_bps: u64,
    pub max_bps: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PathSample {
    pub at: Instant,
    pub delivered_bytes: u64,
    pub rtt: Duration,
    pub min_rtt: Duration,
    pub congestion_events: u64,
    pub backlogged: bool,
}

#[derive(Debug)]
pub(crate) struct BitrateAdaptation {
    limits: BitrateLimits,
    target_bps: u64,
    reported_bps: u64,
    interval_start: Option<PathSample>,
    backlogged_in_interval: bool,
}

impl BitrateAdaptation {
    pub(crate) fn new(limits: BitrateLimits) -> Self {
        Self {
            limits,
            target_bps: limits.max_bps,
            reported_bps: limits.max_bps,
            interval_start: None,
            backlogged_in_interval: false,
        }
    }

    pub(crate) fn observe(&mut self, sample: PathSample) {
        self.backlogged_in_interval |= sample.backlogged;
        let Some(start) = self.interval_start else {
            self.interval_start = Some(sample);
            return;
        };
        let elapsed = sample.at.saturating_duration_since(start.at);
        if elapsed < ADAPT_INTERVAL {
            return;
        }
        let congested = sample.congestion_events > start.congestion_events
            || sample.rtt > sample.min_rtt + QUEUE_DELAY_LIMIT
            || self.backlogged_in_interval;
        let target = if congested {
            let delivered_bits = sample.delivered_bytes.saturating_sub(start.delivered_bytes) * 8;
            let delivered_bps =
                (u128::from(delivered_bits) * 1_000_000 / elapsed.as_micros().max(1)) as u64;
            (delivered_bps * DECREASE_PERCENT_OF_DELIVERED / 100).min(self.target_bps)
        } else {
            self.target_bps * INCREASE_PERCENT / 100
        };
        self.target_bps = target.clamp(self.limits.min_bps, self.limits.max_bps);
        self.interval_start = Some(sample);
        self.backlogged_in_interval = false;
    }

    pub(crate) fn take_target(&mut self) -> Option<u32> {
        if self.target_bps == self.reported_bps {
            return None;
        }
        self.reported_bps = self.target_bps;
        Some(u32::try_from(self.target_bps).unwrap_or(u32::MAX))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    const LIMITS: BitrateLimits = BitrateLimits {
        min_bps: 500_000,
        max_bps: 8_000_000,
    };
    const MIN_RTT: Duration = Duration::from_millis(10);

    fn sample(start: Instant, after: Duration, delivered_bytes: u64) -> PathSample {
        PathSample {
            at: start + after,
            delivered_bytes,
            rtt: MIN_RTT,
            min_rtt: MIN_RTT,
            congestion_events: 0,
            backlogged: false,
        }
    }

    #[test]
    fn congestion_drops_the_target_below_what_got_through() {
        let start = Instant::now();
        let mut adaptation = BitrateAdaptation::new(LIMITS);
        adaptation.observe(sample(start, Duration::ZERO, 0));
        // 2 Mbit/s over the interval, with a congestion event
        let mut congested = sample(start, ADAPT_INTERVAL, 62_500);
        congested.congestion_events = 1;
        adaptation.observe(congested);
        assert_eq!(adaptation.take_target(), Some(1_700_000));
        assert_eq!(
            adaptation.take_target(),
            None,
            "an unchanged target is reported once"
        );
    }

    #[test]
    fn a_queueing_round_trip_or_a_backlog_counts_as_congestion() {
        let start = Instant::now();
        for congestion in [
            |sample: &mut PathSample| sample.rtt = MIN_RTT + QUEUE_DELAY_LIMIT * 2,
            |sample: &mut PathSample| sample.backlogged = true,
        ] {
            let mut adaptation = BitrateAdaptation::new(LIMITS);
            adaptation.observe(sample(start, Duration::ZERO, 0));
            let mut congested = sample(start, ADAPT_INTERVAL, 62_500);
            congestion(&mut congested);
            adaptation.observe(congested);
            assert_eq!(adaptation.take_target(), Some(1_700_000));
        }
    }

    #[test]
    fn a_clear_path_raises_the_target_up_to_the_ceiling() {
        let start = Instant::now();
        let mut adaptation = BitrateAdaptation::new(LIMITS);
        adaptation.observe(sample(start, Duration::ZERO, 0));
        let mut congested = sample(start, ADAPT_INTERVAL, 62_500);
        congested.congestion_events = 1;
        adaptation.observe(congested);
        adaptation.take_target();
        let mut at = ADAPT_INTERVAL;
        let mut targets = Vec::new();
        for _ in 0..60 {
            at += ADAPT_INTERVAL;
            let mut clear = sample(start, at, 0);
            clear.congestion_events = congested.congestion_events;
            adaptation.observe(clear);
            targets.extend(adaptation.take_target());
        }
        assert_eq!(targets.first(), Some(&1_785_000));
        assert_eq!(targets.last(), Some(&8_000_000));
        assert!(targets.windows(2).all(|pair| pair[1] > pair[0]));
    }

    #[test]
    fn the_target_never_drops_under_the_floor() {
        let start = Instant::now();
        let mut adaptation = BitrateAdaptation::new(LIMITS);
        adaptation.observe(sample(start, Duration::ZERO, 0));
        let mut starved = sample(start, ADAPT_INTERVAL, 0);
        starved.backlogged = true;
        adaptation.observe(starved);
        assert_eq!(adaptation.take_target(), Some(500_000));
    }

    #[test]
    fn samples_inside_one_interval_change_nothing() {
        let start = Instant::now();
        let mut adaptation = BitrateAdaptation::new(LIMITS);
        adaptation.observe(sample(start, Duration::ZERO, 0));
        let mut early = sample(start, ADAPT_INTERVAL / 2, 62_500);
        early.congestion_events = 1;
        adaptation.observe(early);
        assert_eq!(adaptation.take_target(), None);
    }
}
