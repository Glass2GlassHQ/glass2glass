// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

#[cfg(any(feature = "hls", feature = "dash"))]
use g2g_core::time::ticks_to_ns;
use g2g_core::G2gError;

use crate::fmp4::{
    edit_list, edit_media_start, parse_trun, tfdt_base_decode_time, tfhd_defaults,
    trun_data_offset, trun_first_sample_is_sync,
};
#[cfg(any(feature = "hls", feature = "dash"))]
use crate::fmp4::{parse_all_tracks, TrackHeader};
use crate::mp4box::{be32, boxes, boxes_at, find_box, find_path};
#[cfg(any(feature = "hls", feature = "dash"))]
use crate::mp4demuxn::{earliest_presentation_ns, plays_together};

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
    // the media times its samples present at, `None` without a tfdt
    pub(crate) sample_times: Option<SampleTimes>,
    // counted from the moof start, `None` without a trun data offset or with a tfhd base data offset
    pub(crate) sample_data_offset: Option<u64>,
    pub(crate) keyframes: Vec<FragmentKeyframe>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SampleTimes {
    pub(crate) first: u64,
    // leading pictures present ahead of the first sample
    pub(crate) earliest: u64,
}

impl FragmentInfo {
    // what the fragment presents, less the media its track's edit list skips
    pub(crate) fn presented(&self, track: &TrackTimeline) -> Option<core::ops::Range<u64>> {
        let start = self.sample_times?.earliest;
        let end = start.saturating_add(self.duration_ticks);
        Some(track.presentation_time(start)..track.presentation_time(end))
    }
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
    let base_decode_time = tfdt_base_decode_time(traf)?;
    let mut sample_times: Option<SampleTimes> = None;
    for (index, sample) in samples.iter().enumerate() {
        if let Some(base) = base_decode_time {
            let time = base
                .saturating_add(duration_ticks)
                .saturating_add_signed(sample.composition_offset);
            let times = sample_times.get_or_insert(SampleTimes {
                first: time,
                earliest: time,
            });
            times.earliest = times.earliest.min(time);
        }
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
    Ok(FragmentInfo {
        track_id: be32(tfhd, 4)?,
        starts_with_sync_sample,
        duration_ticks,
        sample_count: samples.len() as u64,
        sample_times,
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
    lead_track: TrackTimeline,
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
pub(crate) struct TrackTimeline {
    pub(crate) track_id: u32,
    pub(crate) timescale: u32,
    // the media time its edit list presents first
    pub(crate) media_start: u64,
}

impl TrackTimeline {
    pub(crate) fn presentation_time(&self, media_time: u64) -> u64 {
        media_time.saturating_sub(self.media_start)
    }

    #[cfg(feature = "dash")]
    pub(crate) fn media_start_ns(&self) -> u64 {
        ticks_to_ns(self.media_start, self.timescale)
    }
}

// only tkhd, mdhd and elst are read, so a sample entry naming an unknown codec still passes
pub(crate) fn track_timelines(moov: &[u8]) -> Result<Vec<TrackTimeline>, G2gError> {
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
        out.push(TrackTimeline {
            track_id,
            timescale,
            media_start: edit_media_start(&edit_list(trak)),
        });
    }
    if out.is_empty() {
        return Err(G2gError::CapsMismatch);
    }
    Ok(out)
}

#[cfg(any(feature = "hls", feature = "dash"))]
pub(crate) fn first_track_timeline(init: &[u8]) -> Option<TrackTimeline> {
    let moov = find_box(init, b"moov")?;
    track_timelines(moov).ok()?.first().copied()
}

// what an init segment tells about the times in its fragments
#[cfg(any(feature = "hls", feature = "dash"))]
#[derive(Debug, Default)]
pub(crate) struct InitTimestamps {
    // empty when a sample entry names an unknown codec
    tracks: Vec<TrackHeader>,
    first_track: Option<TrackTimeline>,
}

#[cfg(any(feature = "hls", feature = "dash"))]
impl InitTimestamps {
    pub(crate) fn of(init: &[u8]) -> Self {
        Self {
            tracks: parse_all_tracks(init).unwrap_or_default(),
            first_track: first_track_timeline(init),
        }
    }

    // on the timeline the tracks' edit lists present, which qtdemux moves the segment to each track from
    pub(crate) fn earliest_presentation_ns(&self, segment: &[u8]) -> Option<u64> {
        if self.tracks.is_empty() {
            return first_presented_ns(segment, self.first_track.as_ref()?);
        }
        let earliest_of = |track| earliest_presentation_ns(segment, 0, track).ok().flatten();
        let playing = self.tracks.iter().filter(|track| plays_together(track));
        playing
            .filter_map(earliest_of)
            .min()
            .or_else(|| self.tracks.iter().filter_map(earliest_of).min())
    }
}

#[cfg(any(feature = "hls", feature = "dash"))]
fn first_presented_ns(segment: &[u8], track: &TrackTimeline) -> Option<u64> {
    boxes(segment)
        .filter(|(kind, _)| *kind == b"moof")
        .filter_map(|(_, moof)| fragment_info(moof, segment.len()).ok())
        .filter(|fragment| fragment.track_id == track.track_id)
        .filter_map(|fragment| Some(fragment.sample_times?.earliest))
        .min()
        .map(|ticks| ticks_to_ns(track.presentation_time(ticks), track.timescale))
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
    timelines: Vec<TrackTimeline>,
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
    pub(crate) fn for_track(track: TrackTimeline) -> Self {
        Self {
            timelines: Vec::from([track]),
            ..Self::default()
        }
    }

    pub(crate) fn init(&self) -> &[u8] {
        &self.init
    }

    pub(crate) fn timelines(&self) -> &[TrackTimeline] {
        &self.timelines
    }

    pub(crate) fn open_duration_ns(&self) -> u64 {
        self.open_duration_ns
    }

    #[cfg(feature = "dash")]
    pub(crate) fn cut_next_at(&mut self, presentation_time: Option<u64>) {
        self.next_cut_ticks = presentation_time;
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
                        self.timelines = track_timelines(payload)?;
                    }
                    self.init.extend_from_slice(whole);
                }
                b"styp" | b"prft" => self.pending_header.extend_from_slice(whole),
                b"moof" => {
                    let fragment = fragment_info(payload, bytes.len())?;
                    let track = *self
                        .timelines
                        .iter()
                        .find(|track| track.track_id == fragment.track_id)
                        .ok_or(G2gError::CapsMismatch)?;
                    let presented = fragment.presented(&track);
                    let due = match (self.next_cut_ticks, &presented) {
                        (Some(cut), Some(span)) => {
                            span.start.saturating_add(fragment.duration_ticks / 2) >= cut
                        }
                        _ => self.open_duration_ns >= target_duration_ns,
                    };
                    if fragment.starts_with_sync_sample && due && !self.open.is_empty() {
                        closed.extend(self.take_open());
                    }
                    self.open.append(&mut self.pending_header);
                    self.open.extend_from_slice(whole);
                    // The segment lasts as long as the moov's first track (the
                    // video, in an A/V file): the other tracks' fragments straddle
                    // the cut, and adding every track would double the duration.
                    let lead_track = self.timelines.first().map(|track| track.track_id);
                    if lead_track == Some(fragment.track_id) {
                        let duration_ticks = presented
                            .as_ref()
                            .map_or(fragment.duration_ticks, |span| span.end - span.start);
                        self.open_start_ticks = self
                            .open_start_ticks
                            .into_iter()
                            .chain(presented.map(|span| span.start))
                            .min();
                        self.open_duration_ticks =
                            self.open_duration_ticks.saturating_add(duration_ticks);
                        self.open_duration_ns = self.open_duration_ns.saturating_add(
                            (duration_ticks as u128 * 1_000_000_000 / track.timescale as u128)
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
