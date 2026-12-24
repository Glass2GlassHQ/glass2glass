// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

#[derive(Debug, Clone, Copy)]
pub(crate) struct UnitPlace {
    // `None` for a unit of no expected track
    pub(crate) track: Option<u64>,
    pub(crate) pts_ns: u64,
    pub(crate) dts_ns: u64,
}

#[derive(Debug)]
struct TrackOpening {
    track: u64,
    first_pts_ns: u64,
    // a later unit presents after the first one, so no more open-GOP pictures come ahead of it
    start_is_known: bool,
}

// Holds the units a stream opens with until every track shows where it starts, so the segment opens at the earliest start and no later track lowers it.
#[derive(Debug)]
pub(crate) struct OpeningUnits<U> {
    // off behind a live source, whose output is not held back
    waits: bool,
    held: Vec<U>,
    tracks: Vec<TrackOpening>,
    first_dts_ns: Option<u64>,
    first_unexpected_dts_ns: Option<u64>,
    start_ns: Option<u64>,
    is_past_longest_wait: bool,
}

impl<U> Default for OpeningUnits<U> {
    fn default() -> Self {
        Self {
            waits: false,
            held: Vec::new(),
            tracks: Vec::new(),
            first_dts_ns: None,
            first_unexpected_dts_ns: None,
            start_ns: None,
            is_past_longest_wait: false,
        }
    }
}

impl<U> OpeningUnits<U> {
    pub(crate) fn configure_liveness(&mut self, live: bool) {
        self.waits = !live;
    }

    pub(crate) fn is_open(&self) -> bool {
        !self.waits && self.held.is_empty()
    }

    // `places` has the stamped units, and those of `expected_tracks` name their track
    pub(crate) fn pass(
        &mut self,
        units: Vec<U>,
        expected_tracks: &[u64],
        places: Vec<UnitPlace>,
        ended: bool,
    ) -> Vec<U> {
        if self.waits {
            places.into_iter().for_each(|at| self.note(at));
        }
        self.held.extend(units);
        let every_start_is_known = expected_tracks.iter().all(|track| {
            let mut known = self.tracks.iter().filter(|opening| opening.start_is_known);
            known.any(|opening| opening.track == *track)
        });
        if !self.held.is_empty() && (every_start_is_known || self.is_past_longest_wait || ended) {
            self.waits = false;
        }
        if self.waits {
            return Vec::new();
        }
        core::mem::take(&mut self.held)
    }

    fn note(&mut self, at: UnitPlace) {
        // ISO/IEC 13818-1 2.7.4 stamps every stream at least each 700 ms, so a track silent for longer starts later
        const LONGEST_WAIT_NS: u64 = 700_000_000;
        let first_dts_ns = match at.track {
            Some(_) => &mut self.first_dts_ns,
            None => &mut self.first_unexpected_dts_ns,
        };
        let first_dts_ns = *first_dts_ns.get_or_insert(at.dts_ns);
        let is_past = at.dts_ns.saturating_sub(first_dts_ns) > LONGEST_WAIT_NS;
        let Some(track) = at.track else {
            // an expected track can start later, but not have the rest of the file held for it
            self.is_past_longest_wait |= is_past && self.tracks.is_empty();
            return;
        };
        self.is_past_longest_wait |= is_past;
        self.start_ns = Some(
            self.start_ns
                .map_or(at.pts_ns, |start| start.min(at.pts_ns)),
        );
        match self.tracks.iter_mut().find(|t| t.track == track) {
            Some(opening) => opening.start_is_known |= at.pts_ns >= opening.first_pts_ns,
            None => self.tracks.push(TrackOpening {
                track,
                first_pts_ns: at.pts_ns,
                start_is_known: false,
            }),
        }
    }

    pub(crate) fn is_waiting(&self) -> bool {
        self.waits && !self.held.is_empty()
    }

    // the units held go out with the next ones
    pub(crate) fn stop_waiting(&mut self) {
        self.waits = false;
    }

    // a flush drops the units held
    pub(crate) fn flush(&mut self) {
        *self = Self::default();
    }

    // the earliest time any unit held so far presents at
    pub(crate) fn start_ns(&self) -> Option<u64> {
        self.start_ns
    }

    // where the segment opens for a first unit that opens it at `first_unit_ns`
    pub(crate) fn segment_start_ns(&self, first_unit_ns: u64) -> u64 {
        self.start_ns
            .map_or(first_unit_ns, |start| start.min(first_unit_ns))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_track_without_units_does_not_hold_the_others() {
        const SOUND: u64 = 1;
        const FRAME_NS: u64 = 40_000_000;
        let mut opening = OpeningUnits::default();
        opening.configure_liveness(false);
        let mut pass = |unit: u64| {
            let place = UnitPlace {
                track: None,
                pts_ns: unit * FRAME_NS,
                dts_ns: unit * FRAME_NS,
            };
            opening.pass(Vec::from([unit]), &[SOUND], Vec::from([place]), false)
        };
        // the unit at 720 ms is the first one more than 700 ms past the start
        for unit in 0..18 {
            assert!(pass(unit).is_empty(), "unit {unit}");
        }
        assert_eq!(pass(18), (0..=18).collect::<Vec<_>>());
        assert_eq!(pass(19), [19]);
    }
}
