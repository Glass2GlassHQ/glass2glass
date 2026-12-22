// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::time::{ns_to_ticks, ticks_to_ns};

use crate::mpd::{EventStream, PresentationEvent};
use crate::mpegts::PES_CLOCK_HZ;
use crate::scte35::{splice_command, splice_time_ns, SpliceCommand};
use crate::textencoding::base64_encode;

// a frame stamped by a coarser clock than the cue starts a few ticks to either side of its splice time
pub(crate) const SPLICE_TOLERANCE_NS: u64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MediaTime {
    pub(crate) ticks: u64,
    pub(crate) timescale: u32,
}

impl MediaTime {
    pub(crate) const ZERO: Self = Self {
        ticks: 0,
        timescale: 1,
    };

    pub(crate) fn ticks_in(self, timescale: u32) -> u64 {
        (u128::from(self.ticks) * u128::from(timescale) / u128::from(self.timescale)) as u64
    }

    pub(crate) fn as_ns(self) -> u64 {
        ticks_to_ns(self.ticks, self.timescale)
    }

    pub(crate) fn as_secs(self) -> f64 {
        self.ticks as f64 / f64::from(self.timescale)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SplicePoint {
    // `None` for a time_signal
    event_id: Option<u32>,
    media_ns: u64,
}

// SCTE 214-1 and DASH-IF IOP 4.3 clause 5.5.3.3
pub(crate) const SCTE35_INBAND_SCHEME: &str = "urn:scte:scte35:2013:bin";
pub(crate) const SCTE35_MPD_SCHEME: &str = "urn:scte:scte35:2014:xml+bin";

#[derive(Debug)]
pub(crate) struct SpliceEvent {
    pub(crate) id: u32,
    pub(crate) section: Vec<u8>,
    pub(crate) media_ns: u64,
    pub(crate) duration_ns: Option<u64>,
}

// splice times on the MPD's timeline, which is the tracks' media timeline
#[derive(Debug)]
pub(crate) struct SpliceSchedule {
    // the input whose keyframes decide where a Period starts, the first one a cue arrives on
    pub(crate) lead_input: Option<usize>,
    // soonest first
    points: Vec<SplicePoint>,
    // never empty
    period_starts: Vec<MediaTime>,
    events: Vec<SpliceEvent>,
    last_event_id: u32,
}

impl Default for SpliceSchedule {
    fn default() -> Self {
        Self {
            lead_input: None,
            points: Vec::new(),
            period_starts: Vec::from([MediaTime::ZERO]),
            events: Vec::new(),
            last_event_id: 0,
        }
    }
}

impl SpliceSchedule {
    // `cue_pts_ns` and the section's times are pipeline time, and `media_lag_ns` is how far the media timeline runs behind it
    pub(crate) fn add_cue(&mut self, section: &[u8], cue_pts_ns: u64, media_lag_ns: i128) {
        // a cue is sent several times ahead of its splice, and once per rendition
        if self.events.iter().any(|event| event.section == section) {
            return;
        }
        let Some(command) = splice_command(section) else {
            return;
        };
        let to_media = |ns: u64| u64::try_from(i128::from(ns) - media_lag_ns).unwrap_or(0);
        let (event_ns, duration_ns) = match command {
            SpliceCommand::Cancel { event_id } => {
                self.points.retain(|point| point.event_id != Some(event_id));
                (to_media(cue_pts_ns), None)
            }
            SpliceCommand::Splice {
                event_id,
                pts,
                break_duration,
            } => {
                let splice_ns = pts.map_or(cue_pts_ns, |pts| splice_time_ns(pts, cue_pts_ns));
                let media_ns = to_media(splice_ns);
                if event_id.is_some() {
                    self.points.retain(|point| point.event_id != event_id);
                }
                self.points.push(SplicePoint { event_id, media_ns });
                if let Some(ended) = break_duration.filter(|ended| ended.auto_return) {
                    self.points.push(SplicePoint {
                        event_id,
                        media_ns: media_ns.saturating_add(ticks_to_ns(ended.ticks, PES_CLOCK_HZ)),
                    });
                }
                self.drop_points_up_to_last_period();
                self.points.sort_by_key(|point| point.media_ns);
                let duration_ns = break_duration
                    .map(|splice_break| ticks_to_ns(splice_break.ticks, PES_CLOCK_HZ));
                (media_ns, duration_ns)
            }
        };
        self.last_event_id += 1;
        self.events.push(SpliceEvent {
            id: self.last_event_id,
            section: section.to_vec(),
            media_ns: event_ns,
            duration_ns,
        });
    }

    fn drop_points_up_to_last_period(&mut self) {
        let started = self.last_period_start().as_ns() + SPLICE_TOLERANCE_NS;
        self.points.retain(|point| point.media_ns > started);
    }

    fn last_period_start(&self) -> MediaTime {
        *self
            .period_starts
            .last()
            .expect("period_starts is never empty")
    }

    pub(crate) fn next_splice_ns(&self) -> Option<u64> {
        self.points.first().map(|point| point.media_ns)
    }

    pub(crate) fn cancel_all(&mut self) {
        self.points.clear();
    }

    pub(crate) fn start_period(&mut self, start: MediaTime) {
        // the splice happens on the keyframe that starts the Period
        for event in &mut self.events {
            let starts_period = self.points.iter().any(|point| {
                point.media_ns == event.media_ns
                    && point.media_ns <= start.as_ns() + SPLICE_TOLERANCE_NS
            });
            if starts_period {
                event.media_ns = start.as_ns();
            }
        }
        self.period_starts.push(start);
        self.drop_points_up_to_last_period();
    }

    pub(crate) fn period_count(&self) -> usize {
        self.period_starts.len()
    }

    pub(crate) fn period_start(&self, period: usize) -> Option<MediaTime> {
        self.period_starts.get(period).copied()
    }

    pub(crate) fn last_event_id(&self) -> u32 {
        self.last_event_id
    }

    pub(crate) fn events_after(&self, id: u32) -> impl Iterator<Item = &SpliceEvent> {
        self.events.iter().filter(move |event| event.id > id)
    }

    pub(crate) fn forget_events_ended_by(&mut self, media_ns: u64) {
        self.events.retain(|event| {
            event
                .media_ns
                .saturating_add(event.duration_ns.unwrap_or(0))
                >= media_ns
        });
    }

    // the events from `start` up to `end`, or all later ones without an `end`
    pub(crate) fn event_stream(
        &self,
        start: MediaTime,
        end: Option<MediaTime>,
    ) -> Option<EventStream> {
        let start_ns = start.as_ns();
        let events: Vec<PresentationEvent> = self
            .events
            .iter()
            .filter(|event| event.media_ns >= start_ns)
            .filter(|event| end.is_none_or(|end| event.media_ns < end.as_ns()))
            .map(|event| PresentationEvent {
                id: event.id,
                presentation_time: ns_to_ticks(event.media_ns - start_ns, PES_CLOCK_HZ),
                duration: event
                    .duration_ns
                    .map(|duration_ns| ns_to_ticks(duration_ns, PES_CLOCK_HZ)),
                scte35_section: Some(base64_encode(&event.section)),
            })
            .collect();
        (!events.is_empty()).then(|| EventStream {
            scheme_id_uri: String::from(SCTE35_MPD_SCHEME),
            timescale: PES_CLOCK_HZ,
            events,
        })
    }
}
