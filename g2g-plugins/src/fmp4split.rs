// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;
use core::ops::Range;

use g2g_core::G2gError;

use crate::fmp4::{parse_trun, tfdt_base_decode_time, tfhd_defaults, trun_data_offset, TrunSample};
use crate::fmp4segment::TrackTimeline;
use crate::mp4box::{be32, box_spans, find_box, full_box, mp4_box, BOX_HEADER_LEN};
use crate::mp4muxn::aux_info_sizes_box;

// `bytes` is one track's fragment: the styp and prft ahead of the moof, the moof, its mdat
struct Fragment<'a> {
    bytes: &'a [u8],
    moof_at: usize,
    moof: &'a [u8],
    traf: &'a [u8],
    samples: Vec<TrunSample>,
}

impl<'a> Fragment<'a> {
    // `None` without a moof, the rest of a fragment whose moof came in an earlier frame
    fn parse(bytes: &'a [u8]) -> Result<Option<Self>, G2gError> {
        let Some(moof) = box_spans(bytes).find(|span| span.kind == b"moof") else {
            return Ok(None);
        };
        let traf = find_box(moof.payload, b"traf").ok_or(G2gError::CapsMismatch)?;
        let tfhd = find_box(traf, b"tfhd").ok_or(G2gError::CapsMismatch)?;
        let trun = find_box(traf, b"trun").ok_or(G2gError::CapsMismatch)?;
        Ok(Some(Self {
            bytes,
            moof_at: moof.start,
            moof: moof.payload,
            traf,
            samples: parse_trun(trun, tfhd_defaults(tfhd)?, bytes.len())?,
        }))
    }

    fn base_decode_time(&self) -> Result<u64, G2gError> {
        tfdt_base_decode_time(self.traf)?.ok_or(G2gError::CapsMismatch)
    }

    fn duration_ahead_of(&self, index: usize) -> u64 {
        self.samples[..index]
            .iter()
            .map(|sample| u64::from(sample.duration))
            .sum()
    }

    // the samples of `range` as a moof and mdat
    fn part(&self, range: Range<usize>) -> Result<Vec<u8>, G2gError> {
        let base_decode_time = self
            .base_decode_time()?
            .saturating_add(self.duration_ahead_of(range.start));
        let bytes_in = |samples: &[TrunSample]| -> usize {
            samples.iter().map(|sample| sample.size as usize).sum()
        };
        let trun = find_box(self.traf, b"trun").ok_or(G2gError::CapsMismatch)?;
        let data_offset = trun_data_offset(trun)?.ok_or(G2gError::CapsMismatch)?;
        let data_at = self
            .moof_at
            .checked_add_signed(data_offset as isize)
            .and_then(|at| at.checked_add(bytes_in(&self.samples[..range.start])))
            .ok_or(G2gError::CapsMismatch)?;
        let data = data_at
            .checked_add(bytes_in(&self.samples[range.clone()]))
            .and_then(|end| self.bytes.get(data_at..end))
            .ok_or(G2gError::CapsMismatch)?;

        let moof = |offsets: PartOffsets| -> Result<Vec<u8>, G2gError> {
            let mut payload = Vec::new();
            for span in box_spans(self.moof) {
                if span.kind == b"traf" {
                    let traf = self.traf_part(&range, base_decode_time, offsets)?;
                    payload.extend_from_slice(&traf);
                } else {
                    payload.extend_from_slice(&self.moof[span.start..span.end]);
                }
            }
            Ok(mp4_box(b"moof", &payload))
        };
        let sized = moof(PartOffsets::default())?;
        let mut out = moof(PartOffsets {
            data: (sized.len() + BOX_HEADER_LEN) as u32,
            sample_encryption: sample_encryption_offset(&sized).unwrap_or(0),
        })?;
        out.extend_from_slice(&mp4_box(b"mdat", data));
        Ok(out)
    }

    fn traf_part(
        &self,
        range: &Range<usize>,
        base_decode_time: u64,
        offsets: PartOffsets,
    ) -> Result<Vec<u8>, G2gError> {
        let mut payload = Vec::new();
        for span in box_spans(self.traf) {
            let rewritten = match span.kind {
                b"tfhd" | b"sgpd" => self.traf[span.start..span.end].to_vec(),
                b"tfdt" => full_box(b"tfdt", 1, 0, &base_decode_time.to_be_bytes()),
                b"trun" => trun_part(span.payload, range, offsets.data)?,
                b"sbgp" => sample_group_part(span.payload, range)?,
                b"saiz" => aux_info_sizes_box(&self.aux_info_sizes()?[range.clone()]),
                b"saio" => full_box(
                    b"saio",
                    0,
                    0,
                    &[1u32, offsets.sample_encryption]
                        .map(u32::to_be_bytes)
                        .concat(),
                ),
                b"senc" => self.sample_encryption_part(span.payload, range)?,
                _ => return Err(G2gError::CapsMismatch),
            };
            payload.extend_from_slice(&rewritten);
        }
        Ok(mp4_box(b"traf", &payload))
    }

    // ISO/IEC 14496-12 8.7.8: one default size, or 0 and a size per sample
    fn aux_info_sizes(&self) -> Result<Vec<u8>, G2gError> {
        const AUX_INFO_TYPE_PRESENT: u32 = 0x01;
        let saiz = find_box(self.traf, b"saiz").ok_or(G2gError::CapsMismatch)?;
        let count = be32(saiz, 5)? as usize;
        if be32(saiz, 0)? & AUX_INFO_TYPE_PRESENT != 0 || count != self.samples.len() {
            return Err(G2gError::CapsMismatch);
        }
        match saiz[4] {
            0 => saiz
                .get(9..9 + count)
                .map(<[u8]>::to_vec)
                .ok_or(G2gError::CapsMismatch),
            size => Ok(alloc::vec![size; count]),
        }
    }

    fn sample_encryption_part(
        &self,
        senc: &[u8],
        range: &Range<usize>,
    ) -> Result<Vec<u8>, G2gError> {
        let sizes = self.aux_info_sizes()?;
        let bytes_in =
            |sizes: &[u8]| -> usize { sizes.iter().map(|&size| usize::from(size)).sum() };
        let start = SAMPLE_ENTRIES_AT + bytes_in(&sizes[..range.start]);
        let entries = senc
            .get(start..start + bytes_in(&sizes[range.clone()]))
            .ok_or(G2gError::CapsMismatch)?;
        let mut payload = (range.len() as u32).to_be_bytes().to_vec();
        payload.extend_from_slice(entries);
        Ok(full_box(b"senc", senc[0], be32(senc, 0)? & FLAGS, &payload))
    }
}

const FLAGS: u32 = 0x00FF_FFFF;
// senc and trun open with version, flags and a sample count
const SAMPLE_ENTRIES_AT: usize = 8;

// both count from the moof
#[derive(Debug, Clone, Copy, Default)]
struct PartOffsets {
    data: u32,
    sample_encryption: u32,
}

fn sample_encryption_offset(moof: &[u8]) -> Option<u32> {
    let moof_payload = &moof[BOX_HEADER_LEN..];
    let traf = box_spans(moof_payload).find(|span| span.kind == b"traf")?;
    let senc = box_spans(traf.payload).find(|span| span.kind == b"senc")?;
    let entries_at = BOX_HEADER_LEN
        + traf.start
        + BOX_HEADER_LEN
        + senc.start
        + BOX_HEADER_LEN
        + SAMPLE_ENTRIES_AT;
    u32::try_from(entries_at).ok()
}

fn trun_part(trun: &[u8], range: &Range<usize>, data_offset: u32) -> Result<Vec<u8>, G2gError> {
    const DATA_OFFSET: u32 = 0x001;
    const FIRST_SAMPLE_FLAGS: u32 = 0x004;
    const PER_SAMPLE_FIELDS: u32 = 0xF00;
    let flags = be32(trun, 0)? & FLAGS;
    if flags & DATA_OFFSET == 0 || flags & FIRST_SAMPLE_FLAGS != 0 {
        return Err(G2gError::CapsMismatch);
    }
    let entry_len = 4 * (flags & PER_SAMPLE_FIELDS).count_ones() as usize;
    let entries_at = SAMPLE_ENTRIES_AT + 4;
    let entries = trun
        .get(entries_at + range.start * entry_len..entries_at + range.end * entry_len)
        .ok_or(G2gError::CapsMismatch)?;
    let mut payload = (range.len() as u32).to_be_bytes().to_vec();
    payload.extend_from_slice(&data_offset.to_be_bytes());
    payload.extend_from_slice(entries);
    Ok(full_box(b"trun", trun[0], flags, &payload))
}

// only a version 0 sbgp putting every sample in one group splits
fn sample_group_part(sbgp: &[u8], range: &Range<usize>) -> Result<Vec<u8>, G2gError> {
    if be32(sbgp, 0)? != 0 || be32(sbgp, 8)? != 1 {
        return Err(G2gError::CapsMismatch);
    }
    let mut payload = sbgp[4..12].to_vec();
    payload.extend_from_slice(&(range.len() as u32).to_be_bytes());
    payload.extend_from_slice(&be32(sbgp, 16)?.to_be_bytes());
    Ok(full_box(b"sbgp", 0, 0, &payload))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SyncSample {
    pub(crate) index: usize,
    pub(crate) presentation_time: u64,
}

// `None` when the fragment has no such sample
pub(crate) fn sync_sample_at_or_after(
    fragment: &[u8],
    presentation_time: u64,
    track: &TrackTimeline,
) -> Result<Option<SyncSample>, G2gError> {
    let Some(fragment) = Fragment::parse(fragment)? else {
        return Ok(None);
    };
    let mut decode_time = fragment.base_decode_time()?;
    for (index, sample) in fragment.samples.iter().enumerate() {
        let sample_time =
            track.presentation_time(decode_time.saturating_add_signed(sample.composition_offset));
        if sample.sync != Some(false) && sample_time >= presentation_time {
            return Ok(Some(SyncSample {
                index,
                presentation_time: sample_time,
            }));
        }
        decode_time = decode_time.saturating_add(u64::from(sample.duration));
    }
    Ok(None)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SplitFragment {
    // empty when the split falls on the first sample
    pub(crate) before: Vec<u8>,
    pub(crate) after: Vec<u8>,
}

// `sample` is an index `sync_sample_at_or_after` found in the same fragment
pub(crate) fn split_fragment(bytes: Vec<u8>, sample: usize) -> Result<SplitFragment, G2gError> {
    if sample == 0 {
        return Ok(SplitFragment {
            before: Vec::new(),
            after: bytes,
        });
    }
    let fragment = Fragment::parse(&bytes)?.ok_or(G2gError::CapsMismatch)?;
    let ahead = &bytes[..fragment.moof_at];
    let mut before = ahead.to_vec();
    before.extend_from_slice(&fragment.part(0..sample)?);
    // the prft gives the first part's decode time, so the second goes without
    let mut after = Vec::new();
    for span in box_spans(ahead).filter(|span| span.kind == b"styp") {
        after.extend_from_slice(&ahead[span.start..span.end]);
    }
    after.extend_from_slice(&fragment.part(sample..fragment.samples.len())?);
    Ok(SplitFragment { before, after })
}
