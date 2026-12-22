// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "runtime"))]

use std::sync::Arc;

use g2g_core::{DeviceClockOffset, DriftClock, MonotonicClock};

const NANOS_PER_MICROSECOND: u64 = 1_000;
const PLAUSIBLE_RATE: core::ops::Range<f64> = 0.9..1.1;

// pulsesink on a PipeWire null sink: (local, played) microseconds after each 10 ms write
const LATE_FIRST_READING: [(u64, u64); 68] = [
    (42618, 107),
    (42677, 42709),
    (42709, 42740),
    (42737, 42768),
    (85236, 85268),
    (85273, 85304),
    (85303, 85334),
    (85333, 85364),
    (127884, 127915),
    (127931, 127962),
    (127956, 127987),
    (127979, 128010),
    (170553, 170584),
    (170584, 170615),
    (170665, 170698),
    (170722, 170754),
    (170769, 170800),
    (213183, 212490),
    (213218, 212525),
    (213257, 212562),
    (213276, 212581),
    (255867, 254993),
    (255944, 255069),
    (255990, 255115),
    (256030, 255154),
    (298535, 297479),
    (298589, 297533),
    (298628, 297572),
    (298673, 297617),
    (341189, 339953),
    (341249, 340011),
    (341291, 340053),
    (341332, 340094),
    (341373, 340135),
    (383834, 380754),
    (383890, 380809),
    (383951, 380869),
    (383994, 380912),
    (426507, 423037),
    (426561, 423091),
    (426603, 423132),
    (426644, 423173),
    (469172, 465313),
    (469226, 465367),
    (469269, 465409),
    (469312, 465452),
    (511835, 507587),
    (511887, 507638),
    (511941, 507692),
    (511984, 507734),
    (512026, 507776),
    (554585, 549949),
    (554654, 550014),
    (554683, 550043),
    (554731, 550091),
    (597198, 592173),
    (597266, 592238),
    (597302, 592273),
    (597330, 592302),
    (639922, 634507),
    (639987, 634569),
    (640009, 634591),
    (640030, 634612),
    (640051, 634632),
    (682547, 670986),
    (682632, 671066),
    (682668, 671102),
    (682704, 671138),
];

// the readings before the null sink's own drift shows
const STEADY_READINGS: usize = 17;
const READING_JITTER_NS: u64 = 1_000_000;

fn play_stream(clock: &DriftClock, readings: &[(u64, u64)], opened_at_us: u64) {
    let mut offset = DeviceClockOffset::default();
    for &(local_us, played_us) in readings {
        let local_ns = (opened_at_us + local_us) * NANOS_PER_MICROSECOND;
        let master_ns = offset.master_ns(clock, local_ns, played_us * NANOS_PER_MICROSECOND);
        clock.observe(local_ns, master_ns);
        let slope = clock.slope();
        assert!(
            PLAUSIBLE_RATE.contains(&slope),
            "playout rate {slope} at {local_us} us"
        );
    }
}

fn assert_clock_is_on_the_audio(clock: &DriftClock, local_us: u64) {
    let local_ns = local_us * NANOS_PER_MICROSECOND;
    let error_ns = clock.project_ns(local_ns).abs_diff(local_ns);
    assert!(
        error_ns < READING_JITTER_NS,
        "the clock is {error_ns} ns away from the audio"
    );
}

fn new_clock() -> DriftClock {
    DriftClock::new(Arc::new(MonotonicClock))
}

#[test]
fn a_late_first_reading_moves_neither_the_rate_nor_the_time() {
    let steady = &LATE_FIRST_READING[..STEADY_READINGS];
    let clock = new_clock();
    play_stream(&clock, steady, 0);
    assert_clock_is_on_the_audio(&clock, steady[STEADY_READINGS - 1].0);
    play_stream(&new_clock(), &LATE_FIRST_READING, 0);
}

#[test]
fn a_late_first_reading_on_a_reopened_stream_does_not_move_the_time() {
    const REOPENED_AT_US: u64 = 1_000_000;
    let steady = &LATE_FIRST_READING[..STEADY_READINGS];
    let clock = new_clock();
    play_stream(&clock, steady, 0);
    play_stream(&clock, steady, REOPENED_AT_US);
    assert_clock_is_on_the_audio(&clock, REOPENED_AT_US + steady[STEADY_READINGS - 1].0);
}

#[test]
fn a_late_second_reading_does_not_set_the_rate() {
    let mut readings = LATE_FIRST_READING[1..].to_vec();
    readings[1].1 = LATE_FIRST_READING[0].1;
    play_stream(&new_clock(), &readings, 0);
}
