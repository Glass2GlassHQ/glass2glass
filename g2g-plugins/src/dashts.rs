// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::time::ns_to_ticks;
use g2g_core::FrameTiming;

use crate::fmp4segment::MediaSegment;
use crate::hlsmultivariantsink::{TsCodecProbe, NO_TS_CODECS, UNNAMED_TS_CODEC};
use crate::mp4box::{boxes, SampleEntryInfo};
use crate::mpegts::{
    packet_payload, packet_pid, pes_start_pts, starts_unit, unit_packets, PES_CLOCK_HZ,
    TS_PACKET_LEN,
};
use crate::scte35::SPLICE_TOLERANCE_NS;
use crate::tsdemux::earliest_pts_ns;
use crate::tssegment::{TsSegment, TsSegmenter};

// ISO/IEC 13818-1 table 2-3 reserves this PID, and ISO/IEC 23009-1 5.10.3.3.5 puts emsg boxes on it
const PID_ADAPTIVE_STREAMING: u16 = 0x0004;
// PES timestamps have 33 bits
const PES_PTS_MASK: u64 = (1 << 33) - 1;
// ffmpeg reads five seconds of a transport stream for its codecs by default
const CODEC_PROBE_LIMIT_NS: u64 = 5_000_000_000;

// each payload unit on the event PID, which starts with an emsg box
pub(crate) fn event_message_units(segment: &[u8]) -> Vec<Vec<u8>> {
    let mut units: Vec<Vec<u8>> = Vec::new();
    for packet in segment.as_chunks::<TS_PACKET_LEN>().0 {
        if packet_pid(packet) != PID_ADAPTIVE_STREAMING {
            continue;
        }
        let Some(payload) = packet_payload(packet) else {
            continue;
        };
        if starts_unit(packet) {
            units.push(payload.to_vec());
        } else if let Some(unit) = units.last_mut() {
            unit.extend_from_slice(payload);
        }
    }
    units
}

// a SCTE-35 section is at most 4096 bytes
const MAX_EVENT_UNIT_BYTES: usize = 64 * 1024;
const MAX_BYTES_AHEAD_OF_TIMESTAMP: usize = 1024 * 1024;

// the event units of a transport stream segment that arrives in pieces
#[derive(Debug, Default)]
pub(crate) struct EventUnitReader {
    // one unit can span several packets
    packets: Vec<u8>,
}

impl EventUnitReader {
    // the units whose emsg box `media` completes, `media` being whole packets
    pub(crate) fn completed_by(&mut self, media: &[u8]) -> Vec<Vec<u8>> {
        let mut completed = Vec::new();
        for packet in media.as_chunks::<TS_PACKET_LEN>().0 {
            if packet_pid(packet) != PID_ADAPTIVE_STREAMING {
                continue;
            }
            if starts_unit(packet) {
                self.packets.clear();
            } else if self.packets.is_empty() {
                continue;
            }
            self.packets.extend_from_slice(packet);
            if self.packets.len() > MAX_EVENT_UNIT_BYTES {
                self.packets.clear();
                continue;
            }
            let unit = event_message_units(&self.packets).pop();
            if let Some(unit) = unit.filter(|unit| boxes(unit).next().is_some()) {
                completed.push(unit);
                self.packets.clear();
            }
        }
        completed
    }
}

// cuts a transport stream segment that is still arriving into runs of whole packets
#[derive(Debug, Default)]
pub(crate) struct TsChunker {
    arrived: Vec<u8>,
    first_timestamp_seen: bool,
}

impl TsChunker {
    pub(crate) fn feed(&mut self, bytes: &[u8]) {
        self.arrived.extend_from_slice(bytes);
    }

    // the first run goes up to a timestamp, which places the segment on the timeline
    pub(crate) fn next_chunk(&mut self) -> Option<Vec<u8>> {
        let whole = self.arrived.len() / TS_PACKET_LEN * TS_PACKET_LEN;
        if whole == 0 {
            return None;
        }
        if !self.first_timestamp_seen {
            if whole < MAX_BYTES_AHEAD_OF_TIMESTAMP {
                earliest_pts_ns(&self.arrived[..whole])?;
            }
            self.first_timestamp_seen = true;
        }
        Some(self.arrived.drain(..whole).collect())
    }

    pub(crate) fn finish(&mut self) -> Option<Vec<u8>> {
        (!self.arrived.is_empty()).then(|| core::mem::take(&mut self.arrived))
    }
}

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
    // the next packet of PID_ADAPTIVE_STREAMING
    event_continuity_counter: u8,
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

    pub(crate) fn event_packets(&mut self, message: &[u8]) -> Vec<u8> {
        let mut packets = Vec::new();
        self.event_continuity_counter = unit_packets(
            PID_ADAPTIVE_STREAMING,
            message,
            self.event_continuity_counter,
            &mut packets,
        );
        packets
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

    pub(crate) fn open_start_ticks(&self) -> Option<u64> {
        self.segmenter
            .open_start_ns()
            .map(|start_ns| ns_to_ticks(start_ns, PES_CLOCK_HZ))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mp4box::mp4_box;

    fn event_packets(unit: &[u8]) -> Vec<u8> {
        let mut packets = Vec::new();
        unit_packets(PID_ADAPTIVE_STREAMING, unit, 0, &mut packets);
        packets
    }

    #[test]
    fn an_event_unit_without_an_end_is_dropped() {
        let mut reader = EventUnitReader::default();
        let endless = event_packets(&alloc::vec![0xFF; 2 * MAX_EVENT_UNIT_BYTES]);
        assert!(reader.completed_by(&endless).is_empty());
        assert!(reader.packets.is_empty());
        let unit = mp4_box(b"emsg", &[0; 400]);
        let read = reader.completed_by(&event_packets(&unit));
        assert_eq!(read.len(), 1);
        assert!(read[0].starts_with(&unit));
    }

    #[test]
    fn packets_without_a_timestamp_are_not_kept_for_ever() {
        let mut chunker = TsChunker::default();
        let packets = event_packets(&alloc::vec![0xFF; MAX_BYTES_AHEAD_OF_TIMESTAMP]);
        let (first, rest) = packets.split_at(TS_PACKET_LEN);
        chunker.feed(first);
        assert_eq!(chunker.next_chunk(), None);
        chunker.feed(rest);
        assert_eq!(chunker.next_chunk(), Some(packets));
    }
}
