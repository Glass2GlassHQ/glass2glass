// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;
use core::ops::Range;

use g2g_core::G2gError;

use crate::mp4box::{box_spans, find_box, mp4_box, FULL_BOX_HEADER_LEN};

// after the version and flags, a tkhd has two times ahead of its track_ID, 64-bit ones from version 1
const TKHD_V0_TRACK_ID_AT: usize = FULL_BOX_HEADER_LEN + 8;
const TKHD_V1_TRACK_ID_AT: usize = FULL_BOX_HEADER_LEN + 16;

fn payload_ranges<'a>(
    data: &'a [u8],
    within: Range<usize>,
    kind: &'a [u8; 4],
) -> impl Iterator<Item = Range<usize>> + 'a {
    box_spans(&data[within.clone()])
        .filter(move |span| span.kind == kind)
        .map(move |span| {
            let end = within.start + span.end;
            end - span.payload.len()..end
        })
}

fn write_track_id(data: &mut [u8], at: usize, track_id: u32) -> Result<(), G2gError> {
    data.get_mut(at..at + 4)
        .ok_or(G2gError::CapsMismatch)?
        .copy_from_slice(&track_id.to_be_bytes());
    Ok(())
}

fn only_payload(data: &[u8], kind: &[u8; 4]) -> Result<Vec<u8>, G2gError> {
    let mut found = payload_ranges(data, 0..data.len(), kind);
    match (found.next(), found.next()) {
        (Some(range), None) => Ok(data[range].to_vec()),
        _ => Err(G2gError::CapsMismatch),
    }
}

// the trak of the init segment at index N becomes track N + 1
pub(crate) fn merge_init_segments(inits: &[&[u8]]) -> Result<Vec<u8>, G2gError> {
    let first = inits.first().ok_or(G2gError::CapsMismatch)?;
    let first_moov = find_box(first, b"moov").ok_or(G2gError::CapsMismatch)?;
    let movie_header = find_box(first_moov, b"mvhd").ok_or(G2gError::CapsMismatch)?;
    let mut moov = mp4_box(b"mvhd", movie_header);
    let mut mvex = Vec::new();
    let mut protection = Vec::new();
    for (track_id, init) in (1u32..).zip(inits) {
        let source_moov = find_box(init, b"moov").ok_or(G2gError::CapsMismatch)?;
        let mut trak = only_payload(source_moov, b"trak")?;
        let tkhd = payload_ranges(&trak, 0..trak.len(), b"tkhd")
            .next()
            .ok_or(G2gError::CapsMismatch)?;
        let track_id_at = match trak.get(tkhd.start) {
            Some(0) => TKHD_V0_TRACK_ID_AT,
            Some(1) => TKHD_V1_TRACK_ID_AT,
            _ => return Err(G2gError::CapsMismatch),
        };
        write_track_id(&mut trak, tkhd.start + track_id_at, track_id)?;
        moov.extend(mp4_box(b"trak", &trak));

        let source_mvex = find_box(source_moov, b"mvex").ok_or(G2gError::CapsMismatch)?;
        let mut trex = only_payload(source_mvex, b"trex")?;
        write_track_id(&mut trex, FULL_BOX_HEADER_LEN, track_id)?;
        mvex.extend(mp4_box(b"trex", &trex));

        for pssh in payload_ranges(source_moov, 0..source_moov.len(), b"pssh") {
            protection.extend(mp4_box(b"pssh", &source_moov[pssh]));
        }
    }
    moov.extend(mp4_box(b"mvex", &mvex));
    moov.extend(protection);
    let mut merged = mp4_box(
        b"ftyp",
        find_box(first, b"ftyp").ok_or(G2gError::CapsMismatch)?,
    );
    merged.extend(mp4_box(b"moov", &moov));
    Ok(merged)
}

pub(crate) fn set_fragment_track_ids(segment: &mut [u8], track_id: u32) -> Result<(), G2gError> {
    let track_id_positions: Vec<usize> = payload_ranges(segment, 0..segment.len(), b"moof")
        .flat_map(|moof| payload_ranges(segment, moof, b"traf"))
        .flat_map(|traf| payload_ranges(segment, traf, b"tfhd"))
        .map(|tfhd| tfhd.start + FULL_BOX_HEADER_LEN)
        .collect();
    for at in track_id_positions {
        write_track_id(segment, at, track_id)?;
    }
    Ok(())
}
