// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::frame::FrameTiming;
use g2g_core::time::ticks_to_ns;
use g2g_core::VideoCodec;

use crate::annexb::{nal_units_any, nal_units_start_coded_video_sequence};
use crate::mpegts::PES_CLOCK_HZ;
use crate::video_pts_synth::{
    frame_period_90khz, reorder_depth, sps_geometry, ReorderDepth, FIELDS_PER_FRAME,
};

// one MPEG-2 reference frame, coded as two field pictures
const MPEG2_REORDER_UNITS: usize = FIELDS_PER_FRAME as usize;

// Puts what each coded picture carries, pushed in decode order, back in the order the pictures are shown.
#[derive(Debug)]
pub(crate) struct PresentationOrder<T> {
    codec: VideoCodec,
    // sorted by pts, in decode order among equal ones
    waiting: Vec<(u64, T)>,
    most_waiting: usize,
    // set for a stream that only bounds its reorder depth, where a picture one period after the last shown one is next
    frame_period_ns: Option<u64>,
    latest_pts_ns: u64,
    last_shown_ns: Option<u64>,
    // H.264 pictures after an I picture in decode order, but shown before it, can refer to each other
    opens_mid_sequence: bool,
    // `None` to wait as long as the stream's reorder depth allows
    prompt: Option<PromptOrder>,
}

// shows a picture as soon as nothing sent so far can come before it
#[derive(Debug, Default)]
struct PromptOrder {
    // how far the last picture pushed is after every one before it, `None` when it is not
    latest_step_ns: Option<u64>,
    measured_period_ns: Option<u64>,
}

impl PromptOrder {
    // whether the picture before this one closed everything shown before it
    fn note_picture(&mut self, step_ns: Option<u64>) -> bool {
        let previous_step_ns = core::mem::replace(&mut self.latest_step_ns, step_ns);
        let Some(period_ns) = previous_step_ns.filter(|_| step_ns.is_some()) else {
            return false;
        };
        let measured_ns = self.measured_period_ns.get_or_insert(period_ns);
        *measured_ns = period_ns.min(*measured_ns);
        true
    }
}

impl<T> PresentationOrder<T> {
    pub(crate) fn new(codec: VideoCodec) -> Self {
        Self {
            codec,
            waiting: Vec::new(),
            most_waiting: if codec == VideoCodec::Mpeg2 {
                MPEG2_REORDER_UNITS
            } else {
                0
            },
            frame_period_ns: None,
            latest_pts_ns: 0,
            last_shown_ns: None,
            opens_mid_sequence: false,
            prompt: None,
        }
    }

    #[cfg(any(feature = "udp-ingress", feature = "rtsp-server", feature = "rtsp"))]
    pub(crate) fn prompt(codec: VideoCodec) -> Self {
        Self {
            prompt: Some(PromptOrder::default()),
            ..Self::new(codec)
        }
    }

    #[cfg(any(feature = "udp-ingress", feature = "rtsp-server", feature = "rtsp"))]
    pub(crate) fn last_shown_ns(&self) -> Option<u64> {
        self.last_shown_ns
    }

    // `item` belongs to the picture of `access_unit`, and the items now due come back in display order
    pub(crate) fn push(&mut self, access_unit: &[u8], timing: &FrameTiming, item: T) -> Vec<T> {
        let starts_sequence = self.read_headers(access_unit);
        let mut shown = Vec::new();
        if starts_sequence {
            shown = self.flush();
        }
        if self.waiting.is_empty() && self.last_shown_ns.is_none() {
            self.opens_mid_sequence = self.codec == VideoCodec::H264 && !starts_sequence;
        }
        let pts_ns = timing.pts().unwrap_or(self.latest_pts_ns);
        self.latest_pts_ns = pts_ns;
        let newest_ns = self.waiting.last().map(|(pts, _)| *pts);
        let step_ns = newest_ns
            .or(self.last_shown_ns)
            .and_then(|newest| pts_ns.checked_sub(newest))
            .filter(|&step| step > 0);
        // the pictures shown before a reference picture are sent before the next reference picture
        let closes_waiting = self
            .prompt
            .as_mut()
            .is_some_and(|prompt| prompt.note_picture(step_ns));
        let position = self.waiting.partition_point(|(pts, _)| *pts <= pts_ns);
        self.waiting.insert(position, (pts_ns, item));
        while self.first_is_due() || closes_waiting && self.waiting.len() > 1 {
            let (pts_ns, item) = self.waiting.remove(0);
            self.last_shown_ns = Some(pts_ns);
            shown.push(item);
        }
        shown
    }

    pub(crate) fn flush(&mut self) -> Vec<T> {
        if let Some((pts_ns, _)) = self.waiting.last() {
            self.last_shown_ns = Some(*pts_ns);
        }
        self.waiting.drain(..).map(|(_, item)| item).collect()
    }

    pub(crate) fn finish_timeline(&mut self) -> Vec<T> {
        let shown = self.flush();
        self.clear();
        shown
    }

    pub(crate) fn clear(&mut self) {
        self.waiting.clear();
        self.last_shown_ns = None;
    }

    // whether no picture before this one is still to be shown
    fn read_headers(&mut self, access_unit: &[u8]) -> bool {
        if self.codec == VideoCodec::Mpeg2 {
            if let Some(sequence) = crate::mpeg2video::parse_sequence_header(access_unit) {
                self.frame_period_ns = period_ns(sequence.framerate_q16);
            }
            return false;
        }
        let nals: Vec<&[u8]> = nal_units_any(access_unit).collect();
        if let (Some(depth), Some(sps)) = (
            reorder_depth(self.codec, &nals),
            sps_geometry(self.codec, &nals),
        ) {
            let codes_fields = self.codec == VideoCodec::H264
                && sps.poc.is_some_and(|poc| !poc.frame_mbs_only_flag);
            let units_per_frame = if codes_fields { FIELDS_PER_FRAME } else { 1 };
            self.most_waiting = usize::from(depth.most_frames()) * units_per_frame as usize;
            self.frame_period_ns = match depth {
                ReorderDepth::Declared(_) if self.prompt.is_none() => None,
                _ => sps.framerate.and_then(period_ns),
            };
        }
        nal_units_start_coded_video_sequence(self.codec, nals.into_iter())
    }

    fn first_is_due(&self) -> bool {
        let Some((first_ns, _)) = self.waiting.first() else {
            return false;
        };
        if self.waiting.len() > self.most_waiting {
            return true;
        }
        let measured_ns = self.prompt.as_ref().and_then(|p| p.measured_period_ns);
        let Some(period_ns) = measured_ns.or(self.frame_period_ns) else {
            return false;
        };
        match self.last_shown_ns {
            // a gap of a period and a half has room for a field pair
            Some(last_ns) => first_ns.saturating_sub(last_ns) <= period_ns + period_ns / 4,
            None => self.waiting.len() > 1 && !self.opens_mid_sequence,
        }
    }
}

fn period_ns(framerate_q16: u32) -> Option<u64> {
    frame_period_90khz(framerate_q16).map(|period| ticks_to_ns(period, PES_CLOCK_HZ))
}
