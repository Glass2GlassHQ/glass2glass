// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use crate::mp4box::{be32, be64, find_box};

const META_VERSION_AND_FLAGS: usize = 4;
const CSTB_ENTRY_COUNT_BYTES: usize = 4;
const CSTB_ENTRY_BYTES: usize = 12;
// `cstb` counts 100 ns units from 1601-01-01
const UNIX_EPOCH_IN_CSTB_TICKS: u64 = 11_644_473_600 * 10_000_000;
const NANOS_PER_CSTB_TICK: u64 = 100;

#[derive(Debug)]
struct CorrectStartTime {
    track_id: u32,
    unix_ns: i64,
}

// the ONVIF export format's UTC time of each track's zero timestamp
#[derive(Debug, Default)]
pub(crate) struct CorrectStartTimes(Vec<CorrectStartTime>);

impl CorrectStartTimes {
    // `file` holds whole top-level boxes, or a part of them
    pub(crate) fn read(&mut self, file: &[u8]) {
        let table = find_box(file, b"meta")
            .and_then(|meta| meta.get(META_VERSION_AND_FLAGS..))
            .and_then(|children| find_box(children, b"cstb"));
        if let Some(table) = table {
            self.0 = parse_cstb(table);
        }
    }

    // gst-plugins-rs writes one entry for track 0, which every track without its own entry takes
    pub(crate) fn unix_nanos(&self, track_id: u32, pts_ns: u64) -> Option<i64> {
        let start = self
            .0
            .iter()
            .find(|start| start.track_id == track_id)
            .or(self.0.first())?;
        start.unix_ns.checked_add_unsigned(pts_ns)
    }
}

fn parse_cstb(table: &[u8]) -> Vec<CorrectStartTime> {
    let Some((count, entries)) = be32(table, 0).ok().zip(table.get(CSTB_ENTRY_COUNT_BYTES..))
    else {
        return Vec::new();
    };
    let (entries, _) = entries.as_chunks::<CSTB_ENTRY_BYTES>();
    entries
        .iter()
        .take(count as usize)
        .filter_map(|entry| {
            let ticks = be64(entry, 4).ok()?.checked_sub(UNIX_EPOCH_IN_CSTB_TICKS)?;
            Some(CorrectStartTime {
                track_id: be32(entry, 0).ok()?,
                unix_ns: i64::try_from(ticks.checked_mul(NANOS_PER_CSTB_TICK)?).ok()?,
            })
        })
        .collect()
}
