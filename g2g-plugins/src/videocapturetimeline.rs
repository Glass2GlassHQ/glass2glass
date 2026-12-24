// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::metrics::monotonic_ns;
use g2g_core::{CaptureAnchor, ClockSync, FrameTiming};

#[derive(Debug)]
struct StampedFrame {
    index: u64,
    pts_ns: u64,
}

// the stamps of a camera's or screen's frames, on the pipeline clock when there is one
#[derive(Debug)]
pub(crate) struct VideoCaptureTimeline {
    clock_sync: Option<ClockSync>,
    anchor: CaptureAnchor,
    period_ns: u64,
    first_capture_ns: Option<u64>,
    previous: Option<StampedFrame>,
}

impl VideoCaptureTimeline {
    pub(crate) fn new(clock_sync: Option<ClockSync>, period_ns: u64) -> Self {
        Self {
            clock_sync,
            anchor: CaptureAnchor::new(),
            period_ns,
            first_capture_ns: None,
            previous: None,
        }
    }

    // `capture_ns` is the device's time for the frame, `queued_ns` how long the frame has waited since delivery
    pub(crate) fn stamp(&mut self, capture_ns: Option<u64>, queued_ns: u64) -> FrameTiming {
        let index = self
            .previous
            .as_ref()
            .map_or(0, |previous| previous.index + 1);
        // cameras hold a lower rate than the one asked for when auto-exposure lengthens the frame
        let elapsed_ns = match capture_ns {
            Some(capture_ns) => {
                capture_ns.saturating_sub(*self.first_capture_ns.get_or_insert(capture_ns))
            }
            None => index * self.period_ns,
        };
        // cameras deliver a frame one interval after its exposure began
        let lead_ns = self.period_ns + queued_ns;
        let pts_ns = match &self.clock_sync {
            Some(sync) => self.anchor.stamp(sync, elapsed_ns, lead_ns),
            None => elapsed_ns,
        };
        // the nominal period covers the first frame and a repeated timestamp
        let duration_ns = self
            .previous
            .as_ref()
            .and_then(|previous| pts_ns.checked_sub(previous.pts_ns))
            .filter(|gap_ns| *gap_ns > 0)
            .unwrap_or(self.period_ns);
        self.previous = Some(StampedFrame { index, pts_ns });
        FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            duration_ns,
            capture_ns: pts_ns,
            arrival_ns: monotonic_ns(),
            // raw pictures and MJPEG's JPEGs are each independently decodable
            keyframe: true,
            ..FrameTiming::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::ManualClock;
    use alloc::sync::Arc;

    const PERIOD_NS: u64 = 40_000_000;
    // devices count from the start of the host
    const DEVICE_START_NS: u64 = 86_400_000_000_000;

    #[test]
    fn a_camera_that_opened_late_is_stamped_with_the_running_time() {
        const BASE_TIME_NS: u64 = 5_000_000_000;
        const OPENED_AFTER_NS: u64 = 700_000_000;
        const QUEUED_NS: u64 = 3 * PERIOD_NS;
        let clock = ManualClock::default();
        clock.set(BASE_TIME_NS + OPENED_AFTER_NS);
        let shared = Arc::new(ManualClock(Arc::clone(&clock.0)));
        let sync = ClockSync::new(shared, BASE_TIME_NS);
        let mut timeline = VideoCaptureTimeline::new(Some(sync), PERIOD_NS);
        let first = timeline.stamp(Some(DEVICE_START_NS), QUEUED_NS);
        assert_eq!(first.pts_ns, OPENED_AFTER_NS - QUEUED_NS - PERIOD_NS);
        let second = timeline.stamp(Some(DEVICE_START_NS + 2 * PERIOD_NS), 0);
        assert_eq!(second.pts_ns, first.pts_ns + 2 * PERIOD_NS);
    }

    #[test]
    fn without_a_clock_frames_count_from_the_first() {
        let mut timeline = VideoCaptureTimeline::new(None, PERIOD_NS);
        let stamps = [0, 60_000_000, 60_000_000, 90_000_000].map(|elapsed_ns| {
            let timing = timeline.stamp(Some(DEVICE_START_NS + elapsed_ns), 0);
            (timing.pts_ns, timing.duration_ns)
        });
        assert_eq!(
            stamps,
            [
                (0, PERIOD_NS),
                (60_000_000, 60_000_000),
                (60_000_000, PERIOD_NS),
                (90_000_000, 30_000_000)
            ]
        );
    }

    #[test]
    fn a_device_without_timestamps_keeps_the_nominal_rate() {
        let mut timeline = VideoCaptureTimeline::new(None, PERIOD_NS);
        let stamps = [(); 3].map(|()| timeline.stamp(None, 0).pts_ns);
        assert_eq!(stamps, [0, PERIOD_NS, 2 * PERIOD_NS]);
    }
}
