// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::log::LogSource;
use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{g2g_warn, Frame, FrameTiming, PipelinePacket};

use crate::dashsplice::{SCTE35_INBAND_SCHEME, SCTE35_MPD_SCHEME};
use crate::mp4box::{boxes, parse_emsg, EventStart, UNKNOWN_EVENT_DURATION};
use crate::mpd::EventStream;
use crate::mpegts::PES_CLOCK_HZ;
use crate::scte35::{shift_pts_adjustment, splice_command, SpliceCommand};
use crate::textencoding::base64_decode;

// where a segment sits, its start counted from its Period's
#[derive(Debug, Clone, Copy)]
pub(crate) struct SegmentPlace {
    pub(crate) period_start_ns: u64,
    pub(crate) start_ns: u64,
    pub(crate) duration_ns: u64,
    // the media time at the Period's start, and the media the track's edit list skips
    pub(crate) presentation_time_offset_ns: u64,
    pub(crate) skipped_media_ns: u64,
}

impl SegmentPlace {
    fn timestamp_ns(&self, period_time_ns: u64) -> u64 {
        period_time_ns
            .saturating_add(self.presentation_time_offset_ns)
            .saturating_add(self.skipped_media_ns)
    }
}

// a splice_info_section on the timestamps of the media it goes out ahead of
#[derive(Debug)]
pub(crate) struct SpliceCue {
    section: Vec<u8>,
    pts_ns: u64,
}

impl SpliceCue {
    pub(crate) fn into_packet(self, sequence: u64) -> PipelinePacket {
        PipelinePacket::SpliceInfo(Frame::from_system_bytes(
            self.section,
            FrameTiming {
                pts_ns: self.pts_ns,
                ..FrameTiming::default()
            },
            sequence,
        ))
    }
}

#[derive(Debug)]
struct SentEvent {
    section: Vec<u8>,
    // in the time of the whole presentation
    end_ns: u64,
}

// one event, its start counted from its Period's
struct TimedSection {
    section: Vec<u8>,
    start_ns: u64,
    duration_ns: u64,
}

// the SCTE-35 events of an MPD and its segments, each sent once however often it is listed
#[derive(Debug, Default)]
pub(crate) struct SpliceEventReader {
    sent: Vec<SentEvent>,
}

impl SpliceEventReader {
    pub(crate) fn forget_sent(&mut self) {
        self.sent.clear();
    }

    // the events that start by the end of the segment after this one
    pub(crate) fn mpd_cues(
        &mut self,
        source: &impl LogSource,
        streams: &[EventStream],
        place: SegmentPlace,
    ) -> Vec<SpliceCue> {
        // a SegmentList of one segment can leave out its duration
        let due_until_ns = match place.duration_ns {
            0 => u64::MAX,
            duration_ns => place.start_ns.saturating_add(duration_ns.saturating_mul(2)),
        };
        let mut cues = Vec::new();
        for stream in streams
            .iter()
            .filter(|stream| stream.scheme_id_uri == SCTE35_MPD_SCHEME)
        {
            let to_ns = |ticks: u64| ticks_to_ns(ticks, stream.timescale.max(1));
            for event in &stream.events {
                let start_ns = to_ns(event.presentation_time);
                if start_ns >= due_until_ns {
                    continue;
                }
                let section = event.scte35_section.as_ref().and_then(|text| {
                    let base64: alloc::string::String = text.split_whitespace().collect();
                    base64_decode(&base64)
                });
                let Some(section) = section else {
                    g2g_warn!(
                        source,
                        "event {} has no SCTE-35 section in base64",
                        event.id
                    );
                    continue;
                };
                let event = TimedSection {
                    section,
                    start_ns,
                    duration_ns: event.duration.map_or(0, to_ns),
                };
                cues.extend(self.cue(source, event, place));
            }
        }
        cues
    }

    // the emsg boxes of an fMP4 segment, of a chunk of one, or of a transport stream's event unit
    pub(crate) fn inband_cues(
        &mut self,
        source: &impl LogSource,
        segment: &[u8],
        place: SegmentPlace,
    ) -> Vec<SpliceCue> {
        let mut cues = Vec::new();
        for (_, payload) in boxes(segment).filter(|(kind, _)| *kind == b"emsg") {
            let Ok(message) = parse_emsg(payload) else {
                g2g_warn!(source, "malformed emsg box");
                continue;
            };
            if message.scheme_id_uri != SCTE35_INBAND_SCHEME.as_bytes() {
                continue;
            }
            let to_ns = |ticks: u64| ticks_to_ns(ticks, message.timescale.max(1));
            let start_ns = match message.start {
                EventStart::AfterSegmentStart(delta) => {
                    place.start_ns.saturating_add(to_ns(u64::from(delta)))
                }
                EventStart::MediaTime(time) => {
                    to_ns(time).saturating_sub(place.presentation_time_offset_ns)
                }
            };
            let duration_ns = match message.duration {
                UNKNOWN_EVENT_DURATION => 0,
                ticks => to_ns(u64::from(ticks)),
            };
            let event = TimedSection {
                section: message.message.to_vec(),
                start_ns,
                duration_ns,
            };
            cues.extend(self.cue(source, event, place));
        }
        cues
    }

    // `None` for an event that was sent already or ended before the segment
    fn cue(
        &mut self,
        source: &impl LogSource,
        event: TimedSection,
        place: SegmentPlace,
    ) -> Option<SpliceCue> {
        // the start @duration gives a segment can be off by half its length
        let playing_from_ns = place
            .period_start_ns
            .saturating_add(place.start_ns)
            .saturating_sub(place.duration_ns / 2);
        self.sent.retain(|sent| sent.end_ns >= playing_from_ns);
        let end_ns = place
            .period_start_ns
            .saturating_add(event.start_ns)
            .saturating_add(event.duration_ns);
        if end_ns < playing_from_ns || self.sent.iter().any(|sent| sent.section == event.section) {
            return None;
        }
        let splice_ns = place.timestamp_ns(event.start_ns);
        // the section still counts on the clock of the stream that was packaged
        let (shift, pts_ns) = match splice_command(&event.section) {
            Some(SpliceCommand::Splice { pts: Some(pts), .. }) => {
                let splice_ticks = ns_to_ticks(splice_ns, PES_CLOCK_HZ);
                (
                    splice_ticks as i64 - pts as i64,
                    splice_ns.min(place.timestamp_ns(place.start_ns)),
                )
            }
            _ => (0, splice_ns),
        };
        let Some(section) = shift_pts_adjustment(&event.section, shift) else {
            g2g_warn!(source, "malformed SCTE-35 section in an event");
            return None;
        };
        self.sent.push(SentEvent {
            section: event.section,
            end_ns,
        });
        Some(SpliceCue { section, pts_ns })
    }
}
