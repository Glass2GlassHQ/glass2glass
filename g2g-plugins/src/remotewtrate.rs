// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use core::any::Any;
use core::time::Duration;

use quinn_proto::RttEstimator;
use tokio::time::Instant;
use web_transport_quinn::quinn::congestion::{Controller, ControllerFactory, ControllerMetrics};
use web_transport_quinn::quinn::Connection;

const ADAPT_INTERVAL: Duration = Duration::from_millis(250);
// a bottleneck queue shows up as round trips this far above the path's minimum
const QUEUE_DELAY_LIMIT: Duration = Duration::from_millis(20);
const DECREASE_PERCENT_OF_DELIVERED: u64 = 85;
const INCREASE_PERCENT: u64 = 105;
const SLOW_START_MULTIPLIER: u64 = 2;

struct AcknowledgedByteCounter {
    controller: Box<dyn Controller>,
    acknowledged_bytes: u64,
}

impl Controller for AcknowledgedByteCounter {
    fn on_sent(&mut self, now: std::time::Instant, bytes: u64, last_packet_number: u64) {
        self.controller.on_sent(now, bytes, last_packet_number);
    }

    fn on_ack(
        &mut self,
        now: std::time::Instant,
        sent: std::time::Instant,
        bytes: u64,
        app_limited: bool,
        rtt: &RttEstimator,
    ) {
        self.acknowledged_bytes += bytes;
        self.controller.on_ack(now, sent, bytes, app_limited, rtt);
    }

    fn on_end_acks(
        &mut self,
        now: std::time::Instant,
        in_flight: u64,
        app_limited: bool,
        largest_packet_num_acked: Option<u64>,
    ) {
        self.controller
            .on_end_acks(now, in_flight, app_limited, largest_packet_num_acked);
    }

    fn on_congestion_event(
        &mut self,
        now: std::time::Instant,
        sent: std::time::Instant,
        is_persistent_congestion: bool,
        lost_bytes: u64,
    ) {
        self.controller
            .on_congestion_event(now, sent, is_persistent_congestion, lost_bytes);
    }

    fn on_mtu_update(&mut self, new_mtu: u16) {
        self.controller.on_mtu_update(new_mtu);
    }

    fn window(&self) -> u64 {
        self.controller.window()
    }

    fn metrics(&self) -> ControllerMetrics {
        self.controller.metrics()
    }

    fn clone_box(&self) -> Box<dyn Controller> {
        Box::new(Self {
            controller: self.controller.clone_box(),
            acknowledged_bytes: self.acknowledged_bytes,
        })
    }

    fn initial_window(&self) -> u64 {
        self.controller.initial_window()
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
}

pub(crate) struct AcknowledgedByteCounterFactory {
    pub controllers: Arc<dyn ControllerFactory + Send + Sync>,
}

impl ControllerFactory for AcknowledgedByteCounterFactory {
    fn build(self: Arc<Self>, now: std::time::Instant, current_mtu: u16) -> Box<dyn Controller> {
        Box::new(AcknowledgedByteCounter {
            controller: self.controllers.clone().build(now, current_mtu),
            acknowledged_bytes: 0,
        })
    }
}

pub(crate) fn acknowledged_bytes(connection: &Connection) -> u64 {
    connection
        .congestion_state()
        .into_any()
        .downcast::<AcknowledgedByteCounter>()
        .expect("every connection is dialed or accepted with AcknowledgedByteCounterFactory")
        .acknowledged_bytes
}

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
struct CameraBitrate {
    limits: BitrateLimits,
    reported_bps: Option<u64>,
}

#[derive(Debug, Clone, Copy, Default)]
struct DatagramFrameBytes {
    encoded: u64,
    sharded: u64,
}

#[derive(Debug)]
pub(crate) struct BitrateAdaptation {
    cameras: BTreeMap<u8, CameraBitrate>,
    total_target_bps: u64,
    interval_start: Option<PathSample>,
    backlogged_in_interval: bool,
    slow_start: bool,
    judged_an_interval: bool,
    datagram_frames_in_interval: DatagramFrameBytes,
}

impl Default for BitrateAdaptation {
    fn default() -> Self {
        Self {
            cameras: BTreeMap::new(),
            total_target_bps: 0,
            interval_start: None,
            backlogged_in_interval: false,
            slow_start: true,
            judged_an_interval: false,
            datagram_frames_in_interval: DatagramFrameBytes::default(),
        }
    }
}

impl BitrateAdaptation {
    pub(crate) fn add_camera(&mut self, camera: u8, limits: BitrateLimits) {
        let added = CameraBitrate {
            limits,
            reported_bps: None,
        };
        self.cameras.insert(camera, added);
        self.set_target(self.total_target_bps);
    }

    pub(crate) fn remove_camera(&mut self, camera: u8) {
        self.cameras.remove(&camera);
        self.set_target(self.total_target_bps);
    }

    fn set_target(&mut self, target_bps: u64) {
        let limits = self.cameras.values().map(|camera| camera.limits);
        let min_bps = limits.clone().map(|limits| limits.min_bps).sum();
        let max_bps = limits.map(|limits| limits.max_bps).sum();
        self.total_target_bps = target_bps.clamp(min_bps, max_bps);
    }

    fn share_bps(&self, camera: u8) -> Option<u64> {
        let limits = self.cameras.get(&camera)?.limits;
        let mut splitting: BTreeMap<u8, BitrateLimits> = self
            .cameras
            .iter()
            .map(|(&camera, state)| (camera, state.limits))
            .collect();
        let mut left_bps = self.total_target_bps;
        loop {
            let max_total: u64 = splitting.values().map(|limits| limits.max_bps).sum();
            let part_bps = |limits: BitrateLimits| {
                (u128::from(left_bps) * u128::from(limits.max_bps) / u128::from(max_total)) as u64
            };
            let under_floor = splitting
                .iter()
                .find(|(_, limits)| part_bps(**limits) < limits.min_bps)
                .map(|(&camera, limits)| (camera, limits.min_bps));
            let Some((floored, min_bps)) = under_floor else {
                return Some(part_bps(limits));
            };
            if floored == camera {
                return Some(min_bps);
            }
            splitting.remove(&floored);
            left_bps -= min_bps;
        }
    }

    pub(crate) fn count_datagram_frame(&mut self, encoded_bytes: usize, sharded_bytes: usize) {
        self.datagram_frames_in_interval.encoded += encoded_bytes as u64;
        self.datagram_frames_in_interval.sharded += sharded_bytes as u64;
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
        let queueing = sample.rtt > sample.min_rtt + QUEUE_DELAY_LIMIT;
        // the first interval's round trip includes the receiver starting up, and quinn's smoothed round trip falls from it while slow start runs
        let rtt_rising = self.judged_an_interval && sample.rtt >= start.rtt;
        let queue_growing = queueing && (!self.slow_start || rtt_rising);
        let congested = sample.congestion_events > start.congestion_events
            || queue_growing
            || self.backlogged_in_interval;
        self.slow_start &= !congested;
        let target = if congested {
            let delivered_bits = sample.delivered_bytes.saturating_sub(start.delivered_bytes) * 8;
            let delivered_bps =
                (u128::from(delivered_bits) * 1_000_000 / elapsed.as_micros().max(1)) as u64;
            let deliverable_bps = delivered_bps * DECREASE_PERCENT_OF_DELIVERED / 100;
            let frames = self.datagram_frames_in_interval;
            // repair shards take part of the link, so the encoders get only the rest of it
            let encoded_bps = (u128::from(deliverable_bps) * u128::from(frames.encoded))
                .checked_div(u128::from(frames.sharded))
                .map_or(deliverable_bps, |bps| bps as u64);
            encoded_bps.min(self.total_target_bps)
        } else if self.slow_start {
            self.total_target_bps * SLOW_START_MULTIPLIER
        } else {
            self.total_target_bps * INCREASE_PERCENT / 100
        };
        self.set_target(target);
        self.interval_start = Some(sample);
        self.backlogged_in_interval = false;
        self.judged_an_interval = true;
        self.datagram_frames_in_interval = DatagramFrameBytes::default();
    }

    pub(crate) fn take_target(&mut self, camera: u8) -> Option<u32> {
        let share_bps = self.share_bps(camera)?;
        let state = self.cameras.get_mut(&camera)?;
        if state.reported_bps == Some(share_bps) {
            return None;
        }
        state.reported_bps = Some(share_bps);
        Some(u32::try_from(share_bps).unwrap_or(u32::MAX))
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
    const CAMERA: u8 = 0;
    const MIN_RTT: Duration = Duration::from_millis(10);
    // 62.5 kB over one 250 ms interval is 2 Mbit/s
    const TWO_MEGABITS_IN_AN_INTERVAL: u64 = 62_500;

    fn one_camera() -> BitrateAdaptation {
        let mut adaptation = BitrateAdaptation::default();
        adaptation.add_camera(CAMERA, LIMITS);
        adaptation
    }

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

    fn congested_sample(start: Instant, after: Duration) -> PathSample {
        let mut congested = sample(start, after, TWO_MEGABITS_IN_AN_INTERVAL);
        congested.congestion_events = 1;
        congested
    }

    // slow start doubles the target on clear intervals until it reaches the ceiling
    fn at_the_ceiling(start: Instant) -> (BitrateAdaptation, Duration) {
        let mut adaptation = one_camera();
        adaptation.observe(sample(start, Duration::ZERO, 0));
        let mut at = Duration::ZERO;
        while adaptation.take_target(CAMERA) != Some(8_000_000) {
            at += ADAPT_INTERVAL;
            adaptation.observe(sample(start, at, 0));
        }
        (adaptation, at)
    }

    #[test]
    fn the_target_starts_at_the_floor_and_doubles_until_the_path_congests() {
        let start = Instant::now();
        let mut adaptation = one_camera();
        adaptation.observe(sample(start, Duration::ZERO, 0));
        let mut targets = Vec::from_iter(adaptation.take_target(CAMERA));
        adaptation.observe(sample(start, ADAPT_INTERVAL, 0));
        targets.extend(adaptation.take_target(CAMERA));
        adaptation.observe(sample(start, ADAPT_INTERVAL * 2, 0));
        targets.extend(adaptation.take_target(CAMERA));
        adaptation.observe(congested_sample(start, ADAPT_INTERVAL * 3));
        targets.extend(adaptation.take_target(CAMERA));
        let mut clear = sample(start, ADAPT_INTERVAL * 4, TWO_MEGABITS_IN_AN_INTERVAL);
        clear.congestion_events = 1;
        adaptation.observe(clear);
        targets.extend(adaptation.take_target(CAMERA));
        assert_eq!(
            targets,
            [500_000, 1_000_000, 2_000_000, 1_700_000, 1_785_000],
            "after the first congestion a clear interval adds 5 percent instead of doubling"
        );
    }

    #[test]
    fn slow_start_ends_on_a_rising_round_trip_but_not_a_falling_one() {
        let start = Instant::now();
        let queueing_rtt = MIN_RTT + QUEUE_DELAY_LIMIT * 2;
        let rtts = [
            MIN_RTT,
            // the receiver starting up, in the first interval
            queueing_rtt * 2,
            // falling
            queueing_rtt,
            // rising
            queueing_rtt * 3,
            MIN_RTT,
        ];
        let mut adaptation = one_camera();
        let mut targets = Vec::new();
        for (interval, rtt) in (0u32..).zip(rtts) {
            let mut next = sample(
                start,
                ADAPT_INTERVAL * interval,
                TWO_MEGABITS_IN_AN_INTERVAL * u64::from(interval),
            );
            next.rtt = rtt;
            adaptation.observe(next);
            targets.extend(adaptation.take_target(CAMERA));
        }
        assert_eq!(
            targets,
            [500_000, 1_000_000, 2_000_000, 1_700_000, 1_785_000],
            "slow start doubles through the first interval and a falling round trip, and a rising one ends it"
        );
    }

    #[test]
    fn congestion_drops_the_target_below_what_got_through() {
        let start = Instant::now();
        let (mut adaptation, at) = at_the_ceiling(start);
        adaptation.observe(congested_sample(start, at + ADAPT_INTERVAL));
        assert_eq!(adaptation.take_target(CAMERA), Some(1_700_000));
        assert_eq!(
            adaptation.take_target(CAMERA),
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
            let (mut adaptation, at) = at_the_ceiling(start);
            let mut congested = sample(start, at + ADAPT_INTERVAL, TWO_MEGABITS_IN_AN_INTERVAL);
            congestion(&mut congested);
            adaptation.observe(congested);
            assert_eq!(adaptation.take_target(CAMERA), Some(1_700_000));
        }
    }

    #[test]
    fn repair_shards_come_out_of_the_bitrate_the_encoders_get() {
        let start = Instant::now();
        let (mut adaptation, at) = at_the_ceiling(start);
        adaptation.count_datagram_frame(40_000, 50_000);
        adaptation.observe(congested_sample(start, at + ADAPT_INTERVAL));
        assert_eq!(
            adaptation.take_target(CAMERA),
            Some(1_360_000),
            "four fifths of 85 percent of the 2 Mbit/s that got through"
        );
    }

    #[test]
    fn a_clear_path_raises_the_target_up_to_the_ceiling() {
        let start = Instant::now();
        let (mut adaptation, mut at) = at_the_ceiling(start);
        at += ADAPT_INTERVAL;
        let congested = congested_sample(start, at);
        adaptation.observe(congested);
        adaptation.take_target(CAMERA);
        let mut targets = Vec::new();
        for _ in 0..60 {
            at += ADAPT_INTERVAL;
            let mut clear = sample(start, at, congested.delivered_bytes);
            clear.congestion_events = congested.congestion_events;
            adaptation.observe(clear);
            targets.extend(adaptation.take_target(CAMERA));
        }
        assert_eq!(targets.first(), Some(&1_785_000));
        assert_eq!(targets.last(), Some(&8_000_000));
        assert!(targets.windows(2).all(|pair| pair[1] > pair[0]));
    }

    #[test]
    fn the_target_never_drops_under_the_floor() {
        let start = Instant::now();
        let (mut adaptation, at) = at_the_ceiling(start);
        let mut starved = sample(start, at + ADAPT_INTERVAL, 0);
        starved.backlogged = true;
        adaptation.observe(starved);
        assert_eq!(adaptation.take_target(CAMERA), Some(500_000));
    }

    #[test]
    fn samples_inside_one_interval_change_nothing() {
        let start = Instant::now();
        let (mut adaptation, at) = at_the_ceiling(start);
        adaptation.observe(congested_sample(start, at + ADAPT_INTERVAL / 2));
        assert_eq!(adaptation.take_target(CAMERA), None);
    }

    #[test]
    fn cameras_split_one_target_by_their_ceilings_and_keep_their_floors() {
        const WRIST: u8 = 1;
        let wrist_limits = BitrateLimits {
            min_bps: 500_000,
            max_bps: 2_000_000,
        };
        let start = Instant::now();
        let mut adaptation = one_camera();
        adaptation.add_camera(WRIST, wrist_limits);
        let mut shares = Vec::new();
        for interval in 0u32..5 {
            adaptation.observe(sample(start, ADAPT_INTERVAL * interval, 0));
            shares.push((
                adaptation.take_target(CAMERA),
                adaptation.take_target(WRIST),
            ));
        }
        assert_eq!(
            shares,
            [
                (Some(500_000), Some(500_000)),
                (Some(1_500_000), None),
                (Some(3_200_000), Some(800_000)),
                (Some(6_400_000), Some(1_600_000)),
                (Some(8_000_000), Some(2_000_000)),
            ]
        );
        adaptation.observe(congested_sample(start, ADAPT_INTERVAL * 5));
        assert_eq!(
            (
                adaptation.take_target(CAMERA),
                adaptation.take_target(WRIST)
            ),
            (Some(1_200_000), Some(500_000)),
            "85 percent of the 2 Mbit/s that got through, shared"
        );
        adaptation.remove_camera(WRIST);
        assert_eq!(adaptation.take_target(CAMERA), Some(1_700_000));
    }
}
