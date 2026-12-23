// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::{BTreeMap, VecDeque};

#[derive(Debug, Default)]
pub(crate) struct HeldPictures {
    // how many units with each pts a decoder has taken and not yet output, a map for each sequence
    pending_pts: VecDeque<BTreeMap<u64, usize>>,
    // the last pts to leave the newest map
    latest_output: Option<u64>,
    // the latest pts ever in the newest map
    latest_fed: Option<u64>,
    most_held: usize,
}

impl HeldPictures {
    fn held(&self) -> usize {
        self.pending_pts.iter().flat_map(BTreeMap::values).sum()
    }

    pub(crate) fn fed(&mut self, pts_ns: u64) {
        // the count before the insert is what the decoder kept after the previous unit
        self.most_held = self.most_held.max(self.held());
        let jumps_back = self.latest_output.is_some_and(|latest| pts_ns < latest);
        if jumps_back || self.pending_pts.is_empty() {
            self.start_sequence();
        }
        let newest = self.pending_pts.back_mut().expect("just filled");
        *newest.entry(pts_ns).or_default() += 1;
        self.latest_fed = self.latest_fed.max(Some(pts_ns));
    }

    #[cfg(any(
        all(target_os = "windows", feature = "d3d12-decode"),
        all(target_os = "linux", feature = "v4l2")
    ))]
    pub(crate) fn has_been_fed_past(&self, pts_ns: u64) -> bool {
        self.latest_fed.is_some_and(|latest| pts_ns < latest)
    }

    pub(crate) fn start_sequence(&mut self) {
        // decoders output everything from before an IDR ahead of it, wherever its pts is
        if self
            .pending_pts
            .back()
            .is_none_or(|newest| !newest.is_empty())
        {
            self.pending_pts.push_back(BTreeMap::new());
        }
        self.latest_output = None;
        self.latest_fed = None;
    }

    #[cfg(any(
        all(target_os = "linux", feature = "openh264"),
        all(target_os = "android", feature = "mediacodec")
    ))]
    pub(crate) fn fed_access_unit(
        &mut self,
        codec: g2g_core::VideoCodec,
        access_unit: &[u8],
        pts_ns: u64,
    ) {
        use crate::annexb::{nal_units_any, nal_units_start_coded_video_sequence};
        if nal_units_start_coded_video_sequence(codec, nal_units_any(access_unit)) {
            self.start_sequence();
        }
        self.fed(pts_ns);
    }

    #[cfg(all(target_os = "linux", feature = "openh264"))]
    pub(crate) fn remove(&mut self, pts_ns: u64) {
        let Some(newest) = self.pending_pts.back_mut() else {
            return;
        };
        if let alloc::collections::btree_map::Entry::Occupied(entry) = newest.entry(pts_ns) {
            take_one(entry);
        }
    }

    // mp4s with no composition offsets stamp B-frame streams in decode order, and pictures leave in display order
    #[cfg(any(
        all(target_os = "linux", feature = "openh264"),
        all(target_os = "android", feature = "mediacodec"),
        all(target_os = "macos", feature = "vtdecode"),
        all(target_os = "windows", feature = "d3d12-decode"),
        all(target_os = "linux", feature = "v4l2")
    ))]
    pub(crate) fn take_earliest(&mut self) -> Option<u64> {
        while self.pending_pts.len() > 1 && self.pending_pts[0].is_empty() {
            self.pending_pts.pop_front();
        }
        let is_newest = self.pending_pts.len() == 1;
        let entry = self.pending_pts.front_mut()?.first_entry()?;
        let pts_ns = *entry.key();
        take_one(entry);
        if is_newest {
            self.latest_output = Some(pts_ns);
        }
        Some(pts_ns)
    }

    // decoders output in presentation order, so any earlier pts still held was dropped
    #[cfg(any(all(target_os = "windows", feature = "mf-decode"), test))]
    pub(crate) fn output(&mut self, pts_ns: u64) {
        for pending in &mut self.pending_pts {
            *pending = pending.split_off(&pts_ns.saturating_add(1));
        }
    }

    #[cfg(any(
        all(target_os = "android", feature = "mediacodec"),
        all(target_os = "windows", feature = "mf-decode"),
        all(target_os = "linux", feature = "openh264"),
        test
    ))]
    pub(crate) fn latency(&self, framerate: g2g_core::Rate) -> g2g_core::query::LatencyReport {
        let held = self.most_held as u32;
        g2g_core::query::LatencyReport::held_pictures(held, held, framerate)
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(any(
    all(target_os = "linux", feature = "openh264"),
    all(target_os = "android", feature = "mediacodec"),
    all(target_os = "macos", feature = "vtdecode"),
    all(target_os = "windows", feature = "d3d12-decode"),
    all(target_os = "linux", feature = "v4l2")
))]
fn take_one(mut entry: alloc::collections::btree_map::OccupiedEntry<'_, u64, usize>) {
    *entry.get_mut() -= 1;
    if *entry.get() == 0 {
        entry.remove();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::query::LatencyReport;
    use g2g_core::Rate;

    #[test]
    fn dropped_units_do_not_count_as_held() {
        let mut held = HeldPictures::default();
        // every other unit is dropped by the decoder and never output
        for (dropped_pts, output_pts) in [(10, 20), (30, 40), (50, 60)] {
            held.fed(dropped_pts);
            held.fed(output_pts);
            held.output(output_pts);
        }
        held.fed(70);
        assert_eq!(
            held.latency(Rate::Any),
            LatencyReport::held_pictures(1, 1, Rate::Any)
        );
    }
}
