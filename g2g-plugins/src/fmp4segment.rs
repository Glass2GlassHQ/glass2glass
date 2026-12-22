// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::G2gError;

use crate::fmp4::{
    parse_trun, tfdt_base_decode_time, tfhd_defaults, trun_data_offset, trun_first_sample_is_sync,
};
use crate::mp4box::{be32, boxes, boxes_at, find_box, find_path};

pub(crate) fn segment_bits_per_second(length_bytes: usize, duration_ns: u64) -> Option<u64> {
    let bits = length_bytes as u128 * 8 * 1_000_000_000;
    Some((bits / u128::from((duration_ns > 0).then_some(duration_ns)?)) as u64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FragmentKeyframe {
    // counted from the first sample's decode time and first byte
    start_ticks: u64,
    data_end: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FragmentInfo {
    pub(crate) track_id: u32,
    pub(crate) starts_with_sync_sample: bool,
    pub(crate) duration_ticks: u64,
    pub(crate) sample_count: u64,
    // the first sample's, `None` without a tfdt
    pub(crate) start_presentation_time: Option<u64>,
    // counted from the moof start, `None` without a trun data offset or with a tfhd base data offset
    pub(crate) sample_data_offset: Option<u64>,
    pub(crate) keyframes: Vec<FragmentKeyframe>,
}

// read from the moof's first traf
pub(crate) fn fragment_info(moof: &[u8], frame_len: usize) -> Result<FragmentInfo, G2gError> {
    let traf = find_box(moof, b"traf").ok_or(G2gError::CapsMismatch)?;
    let tfhd = find_box(traf, b"tfhd").ok_or(G2gError::CapsMismatch)?;
    let trun = find_box(traf, b"trun").ok_or(G2gError::CapsMismatch)?;
    let samples = parse_trun(trun, tfhd_defaults(tfhd)?, frame_len)?;
    // ISO/IEC 14496-12 8.8.7: without base-data-offset-present, the first traf's data offset counts from the moof
    const BASE_DATA_OFFSET_PRESENT: u32 = 0x01;
    let moof_relative = be32(tfhd, 0)? & BASE_DATA_OFFSET_PRESENT == 0;
    let sample_data_offset = trun_data_offset(trun)?
        .filter(|_| moof_relative)
        .and_then(|offset| u64::try_from(offset).ok());
    let starts_with_sync_sample = trun_first_sample_is_sync(trun)?;
    let mut keyframes = Vec::new();
    let mut duration_ticks = 0u64;
    let mut data_end = 0u64;
    for (index, sample) in samples.iter().enumerate() {
        data_end += u64::from(sample.size);
        let sync = match index {
            0 => starts_with_sync_sample,
            _ => sample.sync == Some(true),
        };
        if sync {
            keyframes.push(FragmentKeyframe {
                start_ticks: duration_ticks,
                data_end,
            });
        }
        duration_ticks += u64::from(sample.duration);
    }
    let first_composition_offset = samples.first().map_or(0, |s| s.composition_offset);
    Ok(FragmentInfo {
        track_id: be32(tfhd, 4)?,
        starts_with_sync_sample,
        duration_ticks,
        sample_count: samples.len() as u64,
        start_presentation_time: tfdt_base_decode_time(traf)?
            .map(|decode_time| decode_time.saturating_add_signed(first_composition_offset)),
        sample_data_offset,
        keyframes,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KeyframeRange {
    // offset and start time count from the start of the segment
    pub(crate) offset: u64,
    pub(crate) length: u64,
    pub(crate) start_ns: u64,
}

pub(crate) fn keyframe_ranges(
    segment: &[u8],
    lead_track: TrackTimescale,
) -> Result<Vec<KeyframeRange>, G2gError> {
    let mut ranges = Vec::new();
    let mut elapsed_ticks = 0u64;
    for (kind, payload, start) in boxes_at(segment) {
        if kind != b"moof" {
            continue;
        }
        let fragment = fragment_info(payload, segment.len())?;
        if fragment.track_id != lead_track.track_id {
            continue;
        }
        for keyframe in &fragment.keyframes {
            // RFC 8216bis 3.1.2: an I-frame entry may leave out the mdat past the keyframe, and its moof is needed to decode it
            let length = fragment
                .sample_data_offset
                .and_then(|data_offset| data_offset.checked_add(keyframe.data_end))
                .filter(|&end| end <= (segment.len() - start) as u64)
                .ok_or(G2gError::CapsMismatch)?;
            let start_ticks = elapsed_ticks.saturating_add(keyframe.start_ticks);
            ranges.push(KeyframeRange {
                offset: start as u64,
                length,
                start_ns: (u128::from(start_ticks) * 1_000_000_000
                    / u128::from(lead_track.timescale)) as u64,
            });
        }
        elapsed_ticks = elapsed_ticks.saturating_add(fragment.duration_ticks);
    }
    Ok(ranges)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrackTimescale {
    pub(crate) track_id: u32,
    pub(crate) timescale: u32,
}

// only tkhd and mdhd are read, so a sample entry naming an unknown codec still passes
pub(crate) fn track_timescales(moov: &[u8]) -> Result<Vec<TrackTimescale>, G2gError> {
    let mut out = Vec::new();
    for (kind, trak) in boxes(moov) {
        if kind != b"trak" {
            continue;
        }
        let tkhd = find_box(trak, b"tkhd").ok_or(G2gError::CapsMismatch)?;
        // tkhd v0: track_ID at payload offset 12 (4 version/flags + 8 times).
        let track_id = be32(tkhd, 12)?;
        let mdhd = find_path(trak, &[b"mdia", b"mdhd"]).ok_or(G2gError::CapsMismatch)?;
        // mdhd v0: timescale at payload offset 12.
        let timescale = be32(mdhd, 12)?;
        if tkhd.first() != Some(&0) || mdhd.first() != Some(&0) || timescale == 0 {
            return Err(G2gError::CapsMismatch);
        }
        out.push(TrackTimescale {
            track_id,
            timescale,
        });
    }
    if out.is_empty() {
        return Err(G2gError::CapsMismatch);
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MediaSegment {
    pub(crate) bytes: Vec<u8>,
    pub(crate) duration_ns: u64,
    // the lead track's first presentation time and summed sample durations, in its timescale
    pub(crate) start_ticks: Option<u64>,
    pub(crate) duration_ticks: u64,
}

#[derive(Debug, Default)]
pub(crate) struct Fmp4Segmenter {
    init: Vec<u8>,
    timescales: Vec<TrackTimescale>,
    // styp and prft boxes wait here until the next moof decides which segment they open
    pending_header: Vec<u8>,
    open: Vec<u8>,
    open_duration_ns: u64,
    open_start_ticks: Option<u64>,
    open_duration_ticks: u64,
    // cuts at the sync fragment nearest this presentation time instead of at the target duration
    next_cut_ticks: Option<u64>,
}

impl Fmp4Segmenter {
    // takes one track's fragments without the ftyp and moov, and times its segments by that track
    #[cfg(feature = "dash")]
    pub(crate) fn for_track(track: TrackTimescale) -> Self {
        Self {
            timescales: Vec::from([track]),
            ..Self::default()
        }
    }

    pub(crate) fn init(&self) -> &[u8] {
        &self.init
    }

    pub(crate) fn timescales(&self) -> &[TrackTimescale] {
        &self.timescales
    }

    pub(crate) fn open_duration_ns(&self) -> u64 {
        self.open_duration_ns
    }

    #[cfg(feature = "dash")]
    pub(crate) fn cut_next_at(&mut self, presentation_time: u64) {
        self.next_cut_ticks = Some(presentation_time);
    }

    #[cfg(feature = "dash")]
    pub(crate) fn open_duration_ticks(&self) -> u64 {
        self.open_duration_ticks
    }

    #[cfg(feature = "dash")]
    pub(crate) fn open_start_ticks(&self) -> Option<u64> {
        self.open_start_ticks
    }

    fn take_open(&mut self) -> Option<MediaSegment> {
        if self.open.is_empty() {
            return None;
        }
        let segment = MediaSegment {
            bytes: core::mem::take(&mut self.open),
            duration_ns: self.open_duration_ns,
            start_ticks: self.open_start_ticks,
            duration_ticks: self.open_duration_ticks,
        };
        self.open_duration_ns = 0;
        self.open_start_ticks = None;
        self.open_duration_ticks = 0;
        Some(segment)
    }

    // A frame that is not a whole number of boxes is a malformed stream and fails the push.
    pub(crate) fn push(
        &mut self,
        bytes: &[u8],
        target_duration_ns: u64,
    ) -> Result<Vec<MediaSegment>, G2gError> {
        let mut closed = Vec::new();
        let mut consumed = 0usize;
        for (kind, payload) in boxes(bytes) {
            let whole = &bytes[consumed..consumed + payload.len() + 8];
            consumed += whole.len();
            match kind {
                b"ftyp" | b"moov" => {
                    if kind == b"moov" {
                        self.timescales = track_timescales(payload)?;
                    }
                    self.init.extend_from_slice(whole);
                }
                b"styp" | b"prft" => self.pending_header.extend_from_slice(whole),
                b"moof" => {
                    let fragment = fragment_info(payload, bytes.len())?;
                    let due = match (self.next_cut_ticks, fragment.start_presentation_time) {
                        (Some(cut), Some(start)) => {
                            start.saturating_add(fragment.duration_ticks / 2) >= cut
                        }
                        _ => self.open_duration_ns >= target_duration_ns,
                    };
                    if fragment.starts_with_sync_sample && due && !self.open.is_empty() {
                        closed.extend(self.take_open());
                    }
                    self.open.append(&mut self.pending_header);
                    self.open.extend_from_slice(whole);
                    let timescale = self
                        .timescales
                        .iter()
                        .find(|track| track.track_id == fragment.track_id)
                        .map(|track| track.timescale)
                        .ok_or(G2gError::CapsMismatch)?;
                    // The segment lasts as long as the moov's first track (the
                    // video, in an A/V file): the other tracks' fragments straddle
                    // the cut, and adding every track would double the duration.
                    let lead_track = self.timescales.first().map(|track| track.track_id);
                    if lead_track == Some(fragment.track_id) {
                        if self.open_duration_ticks == 0 {
                            self.open_start_ticks = fragment.start_presentation_time;
                        }
                        self.open_duration_ticks = self
                            .open_duration_ticks
                            .saturating_add(fragment.duration_ticks);
                        self.open_duration_ns = self.open_duration_ns.saturating_add(
                            (fragment.duration_ticks as u128 * 1_000_000_000 / timescale as u128)
                                as u64,
                        );
                    }
                }
                _ => self.open.extend_from_slice(whole),
            }
        }
        if consumed != bytes.len() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(closed)
    }

    pub(crate) fn finish(&mut self) -> Option<MediaSegment> {
        self.take_open()
    }
}
