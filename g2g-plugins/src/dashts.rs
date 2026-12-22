// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::time::ns_to_ticks;
use g2g_core::FrameTiming;

use crate::fmp4segment::MediaSegment;
use crate::hlsmultivariantsink::{ts_track_info, TsCodecProbe};
use crate::mp4box::SampleEntryInfo;
use crate::mpegts::{pes_start_pts, TsDemuxer, TsPacketSplitter, PES_CLOCK_HZ, TS_PACKET_LEN};
use crate::tssegment::{TsSegment, TsSegmenter};

// PES timestamps have 33 bits
const PES_PTS_MASK: u64 = (1 << 33) - 1;
// ffmpeg reads five seconds of a transport stream for its codecs by default
const CODEC_PROBE_LIMIT_NS: u64 = 5_000_000_000;

const NO_CODECS: &str = "no SPS or ADTS header named the codecs of every stream";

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

fn starts_with_sps(segment: &TsSegment) -> bool {
    let Some(keyframe) = segment.keyframes.first() else {
        return false;
    };
    let packets = &segment.bytes[keyframe.offset as usize..][..keyframe.length as usize];
    let mut splitter = TsPacketSplitter::default();
    let mut demuxer = TsDemuxer::default();
    splitter.push(packets, &mut demuxer);
    splitter.finish(&mut demuxer);
    demuxer.flush();
    demuxer.take_units().iter().any(|unit| {
        matches!(
            ts_track_info(unit.stream_type, &unit.data),
            Ok(Some(SampleEntryInfo::Video { .. }))
        )
    })
}

#[derive(Debug, Default)]
pub(crate) struct TsInput {
    segmenter: TsSegmenter,
    probe: TsCodecProbe,
    pts_offset_ticks: Option<u64>,
    // segments closed before every stream's codec is known
    closed: Vec<TsSegment>,
}

impl TsInput {
    pub(crate) fn push(
        &mut self,
        bytes: &[u8],
        timing: FrameTiming,
        target_duration_ns: u64,
    ) -> Result<(), &'static str> {
        if self.probe.tracks.is_none() {
            self.probe
                .push(bytes)
                .map_err(|_| "codecs names H.264, H.265 and ADTS AAC streams only")?;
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
        self.closed
            .extend(self.segmenter.push(bytes, timing, target_duration_ns));
        let held_ns: u64 = self.closed.iter().map(|segment| segment.duration_ns).sum();
        if self.probe.tracks.is_none() && held_ns >= CODEC_PROBE_LIMIT_NS {
            return Err(NO_CODECS);
        }
        Ok(())
    }

    pub(crate) fn finish(&mut self) -> Result<(), &'static str> {
        self.closed.extend(self.segmenter.finish());
        if self.closed.is_empty() {
            return Ok(());
        }
        if self.probe.tracks.is_none() {
            return Err(NO_CODECS);
        }
        if self.pts_offset_ticks.is_none() {
            return Err("no frame is marked as a keyframe");
        }
        Ok(())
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

    pub(crate) fn take_closed(&mut self) -> Result<Vec<MediaSegment>, &'static str> {
        let has_video = self
            .probe
            .tracks
            .iter()
            .flatten()
            .any(|stream| matches!(stream, SampleEntryInfo::Video { .. }));
        core::mem::take(&mut self.closed)
            .into_iter()
            .map(|segment| {
                // a player joining a live stream or switching Representations starts at any segment
                if has_video && !starts_with_sps(&segment) {
                    return Err("a segment starts without an SPS: set config-interval=-1 on the h264parse or h265parse feeding mpegtsmux");
                }
                let start_ticks = ns_to_ticks(segment.start_ns, PES_CLOCK_HZ);
                let end_ns = segment.start_ns.saturating_add(segment.duration_ns);
                Ok(MediaSegment {
                    bytes: segment.bytes,
                    duration_ns: segment.duration_ns,
                    start_ticks: Some(start_ticks),
                    // from the end's own tick, so rounding opens no gap between segments
                    duration_ticks: ns_to_ticks(end_ns, PES_CLOCK_HZ).saturating_sub(start_ticks),
                })
            })
            .collect()
    }
}
