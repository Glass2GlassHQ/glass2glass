// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{Caps, Frame, FrameTiming, InputAggregator, VideoCodec};

use crate::annexb::nal_units_any;
use crate::mpegts::PES_CLOCK_HZ;
use crate::video_pts_synth::{
    frame_period_90khz, frames_to_measure_reorder, reorder_depth, sps_geometry, ReorderDepth,
    FIELDS_PER_FRAME,
};

#[derive(Debug, Clone, Copy)]
struct OpeningUnit {
    pts_ns: u64,
    duration_ns: u64,
}

impl OpeningUnit {
    // h264parse gives a field half a frame period, and a unit without a duration is a frame
    fn fields(&self, frame_period_90khz: u64) -> u64 {
        let duration_90khz = ns_to_ticks(self.duration_ns, PES_CLOCK_HZ);
        if duration_90khz > 0 && duration_90khz * 4 < frame_period_90khz * 3 {
            1
        } else {
            FIELDS_PER_FRAME
        }
    }
}

// the units a track opened with before one carried a decode time
#[derive(Debug, Clone, Default)]
pub(crate) struct OpeningFrames {
    untimed: Vec<OpeningUnit>,
    first_dts_ns: Option<u64>,
    beyond_any_reorder: bool,
}

impl OpeningFrames {
    fn is_empty(&self) -> bool {
        self.untimed.is_empty() && self.first_dts_ns.is_none()
    }

    pub(crate) fn note_frame(&mut self, timing: &FrameTiming) {
        if self.first_dts_ns.is_some() || self.beyond_any_reorder {
            return;
        }
        self.first_dts_ns = timing.dts();
        if self.first_dts_ns.is_none() {
            // H.264 and H.265 cap the reorder depth at 16 frames
            const MOST_UNITS: usize = 40;
            self.beyond_any_reorder = self.untimed.len() == MOST_UNITS;
            self.untimed.push(OpeningUnit {
                pts_ns: timing.pts_ns,
                duration_ns: timing.duration_ns,
            });
        }
    }

    // how many fields decode ahead of each untimed unit, and ahead of the first timed one
    fn fields_ahead(&self, frame_period_90khz: u64) -> Vec<u64> {
        let mut fields = Vec::from([0]);
        for unit in &self.untimed {
            let ahead = fields[fields.len() - 1] + unit.fields(frame_period_90khz);
            fields.push(ahead);
        }
        fields
    }

    pub(crate) fn may_still_be_timed(&self, reorder: StreamReorder) -> bool {
        if self.first_dts_ns.is_some() || self.beyond_any_reorder {
            return false;
        }
        let fields_ahead = self.fields_ahead(reorder.frame_period_90khz);
        fields_ahead[self.untimed.len()] <= FIELDS_PER_FRAME * reorder.opening_frames()
            && (matches!(reorder.depth, ReorderDepth::Declared(_))
                || self.may_open_reordered(&fields_ahead, reorder.frame_period_90khz))
    }

    // A reordered stream's second frame is shown after the third.
    fn may_open_reordered(&self, fields_ahead: &[u64], frame_period_90khz: u64) -> bool {
        let frame_at = |frame: u64| {
            let mut units = self.untimed.iter().zip(fields_ahead);
            units.find(|(_, ahead)| **ahead >= frame * FIELDS_PER_FRAME)
        };
        let (Some((first, _)), Some((second, _))) = (frame_at(0), frame_at(1)) else {
            return true;
        };
        let period_ns = ticks_to_ns(frame_period_90khz, PES_CLOCK_HZ);
        if second.pts_ns.saturating_sub(first.pts_ns) <= period_ns + period_ns / 2 {
            return false;
        }
        frame_at(2).is_none_or(|(third, _)| third.pts_ns < second.pts_ns)
    }

    pub(crate) fn composition_delay(&self, reorder: StreamReorder) -> CompositionDelay {
        let fields_ahead = self.fields_ahead(reorder.frame_period_90khz);
        let untimed_fields = fields_ahead[self.untimed.len()];
        let opening_fields = 1..=FIELDS_PER_FRAME * reorder.opening_frames();
        let Some(first_dts_ns) = self
            .first_dts_ns
            .filter(|_| opening_fields.contains(&untimed_fields))
        else {
            return CompositionDelay::default();
        };
        let decode_ns = |fields: u64| {
            ticks_to_ns(
                fields.saturating_mul(reorder.frame_period_90khz),
                PES_CLOCK_HZ * FIELDS_PER_FRAME as u32,
            )
        };
        let untimed_ns = decode_ns(untimed_fields);
        let opening_ns = first_dts_ns.saturating_sub(untimed_ns);
        CompositionDelay {
            delay_ns: untimed_ns.saturating_sub(first_dts_ns),
            opening_dts_ns: fields_ahead[..self.untimed.len()]
                .iter()
                .map(|&fields| opening_ns.saturating_add(decode_ns(fields)))
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StreamReorder {
    depth: ReorderDepth,
    frame_period_90khz: u64,
}

impl StreamReorder {
    // `None` for a stream that never reorders or declares no frame rate
    pub(crate) fn of(codec: VideoCodec, parameter_sets: &[&[u8]]) -> Option<Self> {
        let depth = reorder_depth(codec, parameter_sets)?;
        let framerate = sps_geometry(codec, parameter_sets)?.framerate?;
        (depth.most_frames() > 0).then_some(Self {
            depth,
            frame_period_90khz: frame_period_90khz(framerate)?,
        })
    }

    // the most frames a parser leaves without a decode time
    fn opening_frames(&self) -> u64 {
        match self.depth {
            ReorderDepth::Declared(frames) => u64::from(frames),
            ReorderDepth::AtMost(frames) => frames_to_measure_reorder(u64::from(frames)),
        }
    }
}

// moves a track later so the frames that decode ahead of its first presented one decode at 0 or after
#[derive(Debug, Clone, Default)]
pub(crate) struct CompositionDelay {
    pub(crate) delay_ns: u64,
    opening_dts_ns: VecDeque<u64>,
}

impl CompositionDelay {
    pub(crate) fn apply(&mut self, timing: &mut FrameTiming) {
        let delay_ns = self.delay_ns;
        match self.opening_dts_ns.pop_front() {
            Some(dts_ns) => timing.dts_ns = dts_ns,
            None => timing.map_dts(|dts_ns| dts_ns.saturating_add(delay_ns)),
        }
        timing.pts_ns = timing.pts_ns.saturating_add(delay_ns);
    }
}

#[derive(Debug, Clone, Default)]
struct OpeningTrack {
    // `None` for a pad whose frames never decode ahead of their pts
    reordering_codec: Option<VideoCodec>,
    ended: bool,
    frames: OpeningFrames,
    reorder: Option<StreamReorder>,
}

impl OpeningTrack {
    fn may_still_be_timed(&self) -> bool {
        if self.reordering_codec.is_none() || self.ended {
            return false;
        }
        self.frames.is_empty()
            || self
                .reorder
                .is_some_and(|reorder| self.frames.may_still_be_timed(reorder))
    }
}

// ffmpeg moves every track of a file later by the same time, so the opening frames decode at 0 or after and the tracks stay in sync
#[derive(Debug)]
pub(crate) struct SharedCompositionDelay {
    tracks: Vec<OpeningTrack>,
    waiting: Vec<(usize, Frame)>,
    // one per track, `None` until every track's opening frames have decode times
    settled: Option<Vec<CompositionDelay>>,
}

impl SharedCompositionDelay {
    pub(crate) fn new(inputs: usize) -> Self {
        Self {
            tracks: alloc::vec![OpeningTrack::default(); inputs],
            waiting: Vec::new(),
            settled: None,
        }
    }

    pub(crate) fn configure(&mut self, input: usize, caps: &Caps) {
        self.tracks[input].reordering_codec = match caps {
            Caps::CompressedVideo {
                codec: codec @ (VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H266),
                ..
            } => Some(*codec),
            _ => None,
        };
    }

    pub(crate) fn push(&mut self, input: usize, frame: Frame) {
        if self.settled.is_none() {
            let track = &mut self.tracks[input];
            if let (None, Some(codec), Some(bytes)) = (
                track.reorder,
                track.reordering_codec,
                frame.domain.as_system_slice(),
            ) {
                let nals: Vec<&[u8]> = nal_units_any(bytes).collect();
                track.reorder = StreamReorder::of(codec, &nals);
            }
            track.frames.note_frame(&frame.timing);
        }
        self.waiting.push((input, frame));
    }

    pub(crate) fn mark_ended(&mut self, input: usize) {
        self.tracks[input].ended = true;
    }

    pub(crate) fn waiting(&self, input: usize) -> usize {
        self.waiting.iter().filter(|(of, _)| *of == input).count()
    }

    // moves the frames whose decode times are settled into `aggregator`
    pub(crate) fn release_into(
        &mut self,
        aggregator: &mut InputAggregator<Frame>,
        is_due: impl Fn(&Frame) -> bool,
    ) {
        let still_opening = self.settled.is_none()
            && self.tracks.iter().any(OpeningTrack::may_still_be_timed)
            && !self.waiting.iter().any(|(_, frame)| is_due(frame));
        if still_opening {
            return;
        }
        let tracks = &self.tracks;
        let settled = self.settled.get_or_insert_with(|| shared_delays(tracks));
        for (input, mut frame) in self.waiting.drain(..) {
            settled[input].apply(&mut frame.timing);
            aggregator.push(input, frame);
        }
    }

    pub(crate) fn delay_ns(&self) -> u64 {
        self.settled
            .as_ref()
            .and_then(|delays| delays.first())
            .map_or(0, |delay| delay.delay_ns)
    }
}

fn shared_delays(tracks: &[OpeningTrack]) -> Vec<CompositionDelay> {
    let mut delays: Vec<CompositionDelay> = tracks
        .iter()
        .map(|track| {
            track
                .reorder
                .map_or_else(CompositionDelay::default, |reorder| {
                    track.frames.composition_delay(reorder)
                })
        })
        .collect();
    let shared_ns = delays.iter().map(|delay| delay.delay_ns).max().unwrap_or(0);
    for delay in &mut delays {
        let added_ns = shared_ns - delay.delay_ns;
        for dts_ns in &mut delay.opening_dts_ns {
            *dts_ns = dts_ns.saturating_add(added_ns);
        }
        delay.delay_ns = shared_ns;
    }
    delays
}
