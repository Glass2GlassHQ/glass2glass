// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

#[derive(Debug, Clone, Copy)]
pub(crate) struct UnitPlace {
    pub(crate) track: u64,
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

    // `places` has the stamped units of the tracks in `expected_tracks`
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
        let first_dts_ns = *self.first_dts_ns.get_or_insert(at.dts_ns);
        self.is_past_longest_wait |= at.dts_ns.saturating_sub(first_dts_ns) > LONGEST_WAIT_NS;
        self.start_ns = Some(
            self.start_ns
                .map_or(at.pts_ns, |start| start.min(at.pts_ns)),
        );
        match self.tracks.iter_mut().find(|t| t.track == at.track) {
            Some(opening) => opening.start_is_known |= at.pts_ns >= opening.first_pts_ns,
            None => self.tracks.push(TrackOpening {
                track: at.track,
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
