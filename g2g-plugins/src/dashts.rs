// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::time::ns_to_ticks;
use g2g_core::FrameTiming;

use crate::dashsplice::SPLICE_TOLERANCE_NS;
use crate::fmp4segment::MediaSegment;
use crate::hlsmultivariantsink::{TsCodecProbe, NO_TS_CODECS, UNNAMED_TS_CODEC};
use crate::mp4box::SampleEntryInfo;
use crate::mpegts::{pes_start_pts, PES_CLOCK_HZ, TS_PACKET_LEN};
use crate::tssegment::{TsSegment, TsSegmenter};

// PES timestamps have 33 bits
const PES_PTS_MASK: u64 = (1 << 33) - 1;
// ffmpeg reads five seconds of a transport stream for its codecs by default
const CODEC_PROBE_LIMIT_NS: u64 = 5_000_000_000;

#[derive(Debug)]
pub(crate) struct TsProgram {
    // in PMT order
    pub(crate) streams: Vec<SampleEntryInfo>,
    pub(crate) language: Option<String>,
    // the decoder delay tsmux adds to every timestamp it writes
    pub(crate) pts_offset_ticks: u64,
}

impl TsProgram {
    // names the Representation: the video stream, else the first one
    pub(crate) fn lead_stream(&self) -> &SampleEntryInfo {
        self.streams
            .iter()
            .find(|stream| matches!(stream, SampleEntryInfo::Video { .. }))
            .unwrap_or(&self.streams[0])
    }
}

// one frame tsmux wrote
#[derive(Debug)]
pub(crate) struct TsFrame {
    pub(crate) bytes: Vec<u8>,
    pub(crate) timing: FrameTiming,
    pub(crate) arrived_unix: f64,
}

impl TsFrame {
    pub(crate) fn presented(&self, timescale: u32) -> core::ops::Range<u64> {
        // tsmux output can lack durations, and a frame at the splice time has to reach past it
        const SHORTEST_FRAME_NS: u64 = 3 * SPLICE_TOLERANCE_NS;
        let start_ns = self.timing.pts_ns;
        let end_ns = start_ns.saturating_add(self.timing.duration_ns.max(SHORTEST_FRAME_NS));
        ns_to_ticks(start_ns, timescale)..ns_to_ticks(end_ns, timescale)
    }
}

#[derive(Debug, Default)]
pub(crate) struct TsInput {
    segmenter: TsSegmenter,
    probe: TsCodecProbe,
    pts_offset_ticks: Option<u64>,
    // frames that arrived before every stream's codec is known
    waiting: Vec<TsFrame>,
}

impl TsInput {
    pub(crate) fn probe(&mut self, frame: TsFrame) -> Result<(), &'static str> {
        let TsFrame { bytes, timing, .. } = &frame;
        if self.probe.tracks.is_none() {
            self.probe.push(bytes).map_err(|_| UNNAMED_TS_CODEC)?;
        }
        if self.probe.streams().any(|stream| stream.sample_aes) {
            return Err("DASH signals no SAMPLE-AES, so MPEG-TS segments must be clear");
        }
        if timing.keyframe && self.pts_offset_ticks.is_none() {
            let written = bytes
                .as_chunks::<TS_PACKET_LEN>()
                .0
                .iter()
                .find_map(pes_start_pts)
                .ok_or("a keyframe carries no PES timestamp in 188-byte packets")?;
            let presented = ns_to_ticks(timing.pts_ns, PES_CLOCK_HZ);
            self.pts_offset_ticks = Some(written.wrapping_sub(presented) & PES_PTS_MASK);
        }
        let pts_ns = timing.pts_ns;
        self.waiting.push(frame);
        let waited_ns = pts_ns.saturating_sub(self.waiting[0].timing.pts_ns);
        if self.probe.tracks.is_none() && waited_ns >= CODEC_PROBE_LIMIT_NS {
            return Err(NO_TS_CODECS);
        }
        Ok(())
    }

    pub(crate) fn finish_probe(&mut self) -> Result<(), &'static str> {
        if self.waiting.is_empty() {
            return Ok(());
        }
        if self.probe.tracks.is_none() {
            self.probe.finish().map_err(|_| UNNAMED_TS_CODEC)?;
        }
        if self.probe.tracks.is_none() {
            return Err(NO_TS_CODECS);
        }
        if self.pts_offset_ticks.is_none() {
            return Err("no frame is marked as a keyframe");
        }
        Ok(())
    }

    pub(crate) fn take_waiting(&mut self) -> Vec<TsFrame> {
        core::mem::take(&mut self.waiting)
    }

    // `None` until every stream of the PMT has named its codec
    pub(crate) fn program(&self) -> Option<TsProgram> {
        let mut streams = self.probe.tracks.clone()?;
        for stream in &mut streams {
            // a transport stream has its parameter sets in band, which ISO/IEC 14496-15 names hev1
            if let SampleEntryInfo::Video { codecs, .. } = stream {
                *codecs = codecs.replacen("hvc1", "hev1", 1);
            }
        }
        Some(TsProgram {
            language: self
                .probe
                .streams()
                .find_map(|stream| stream.language_code())
                .map(String::from),
            streams,
            pts_offset_ticks: self.pts_offset_ticks?,
        })
    }

    // returns the segment this frame closed
    pub(crate) fn segment(
        &mut self,
        frame: &TsFrame,
        target_duration_ns: u64,
    ) -> Result<Option<MediaSegment>, &'static str> {
        self.segmenter
            .push(&frame.bytes, frame.timing, target_duration_ns)
            .map(Self::media_segment)
            .transpose()
    }

    pub(crate) fn finish_segment(&mut self) -> Result<Option<MediaSegment>, &'static str> {
        self.segmenter.finish().map(Self::media_segment).transpose()
    }

    fn media_segment(segment: TsSegment) -> Result<MediaSegment, &'static str> {
        segment.require_leading_sps()?;
        let start_ticks = ns_to_ticks(segment.start_ns, PES_CLOCK_HZ);
        let end_ns = segment.start_ns.saturating_add(segment.duration_ns);
        Ok(MediaSegment {
            bytes: segment.bytes,
            duration_ns: segment.duration_ns,
            start_ticks: Some(start_ticks),
            // from the end's own tick, so rounding opens no gap between segments
            duration_ticks: ns_to_ticks(end_ns, PES_CLOCK_HZ).saturating_sub(start_ticks),
        })
    }
}
