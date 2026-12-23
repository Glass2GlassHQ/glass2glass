// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::log::{short_type_name, Target};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::time::ns_to_ticks;
use g2g_core::{
    g2g_error, AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, Frame, FrameTiming, G2gError, InputAggregator, MultiInputElement, OutputSink,
    PipelinePacket, PropError, PropValue, PropertySpec, VideoCodec,
};

use crate::aacparse::{is_raw_aac_config, muxer_audio_specific_config};
use crate::audioframe::ac3_frame_len;
use crate::compositiondelay::{EarlyFrames, SharedCompositionDelay};
use crate::livemux::{wall_clock_ns, LiveMuxDeadline, LIVE_MUX_PROPS};
use crate::mpegts::{
    cadence_due, mpeg_crc32, pes_header, DEFAULT_TABLE_INTERVAL_90KHZ, PES_CLOCK_HZ,
    STREAM_TYPE_AAC, STREAM_TYPE_H264, STREAM_TYPE_MPEG1_AUDIO, STREAM_TYPE_MPEG2_VIDEO,
    SYSTEM_CLOCK_TICKS_PER_90KHZ, VBR_DECODER_DELAY_90KHZ,
};
use crate::mux::{push_muxed_bytes, refused_input, refused_input_because, InputPriming};
use crate::psdemux::{PS_END, PS_PACK, PS_PRIVATE_1, PS_STREAM_MAP};
use crate::tsmuxn::decode_time_ns;

const PS_SYSTEM_HEADER: u8 = 0xBB;

// DVD and ffmpeg's `vob` muxer write packs of one 2048-byte disc sector
const PACK_BYTES: usize = 2048;
const PACK_HEADER_BYTES: usize = 14;
// 50 bytes per second, the largest value the 22-bit program_mux_rate field takes
const PROGRAM_MUX_RATE: u32 = 0x3F_FFFF;
const MUX_RATE_UNIT_BYTES: u64 = 50;
const SYSTEM_CLOCK_HZ: u64 = crate::mpegts::SYSTEM_CLOCK_HZ as u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PsCodec {
    H264,
    Mpeg2Video,
    MpegAudio,
    Aac,
    Ac3,
}

impl PsCodec {
    fn of(caps: &Caps) -> Option<Self> {
        match caps {
            Caps::CompressedVideo { codec, .. } => match codec {
                VideoCodec::H264 => Some(Self::H264),
                VideoCodec::Mpeg2 => Some(Self::Mpeg2Video),
                _ => None,
            },
            Caps::Audio { format, .. } => match format {
                AudioFormat::Mp2 | AudioFormat::Mp3 => Some(Self::MpegAudio),
                AudioFormat::Aac => Some(Self::Aac),
                AudioFormat::Ac3 => Some(Self::Ac3),
                _ => None,
            },
            _ => None,
        }
    }

    fn is_video(self) -> bool {
        matches!(self, Self::H264 | Self::Mpeg2Video)
    }

    // the first id of the codec's kind, and how many the standards leave for it
    fn id_range(self) -> (u8, u8) {
        match self {
            Self::H264 | Self::Mpeg2Video => (0xE0, 16),
            Self::MpegAudio | Self::Aac => (0xC0, 32),
            Self::Ac3 => (0x80, 8),
        }
    }

    // `None` for AC-3, which DVD readers find by its substream id
    fn stream_map_type(self) -> Option<u8> {
        match self {
            Self::H264 => Some(STREAM_TYPE_H264),
            Self::Mpeg2Video => Some(STREAM_TYPE_MPEG2_VIDEO),
            Self::MpegAudio => Some(STREAM_TYPE_MPEG1_AUDIO),
            Self::Aac => Some(STREAM_TYPE_AAC),
            Self::Ac3 => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PsMuxStream {
    codec: PsCodec,
    // the PES stream_id, or the private_stream_1 substream id of an AC-3 stream
    id: u8,
}

impl PsMuxStream {
    fn stream_id(&self) -> u8 {
        match self.codec {
            PsCodec::Ac3 => PS_PRIVATE_1,
            _ => self.id,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AccessUnitTiming {
    pts_90khz: Option<u64>,
    dts_90khz: Option<u64>,
    keyframe: bool,
}

#[derive(Debug)]
struct PsMuxer {
    streams: Vec<PsMuxStream>,
    next_scr_27mhz: u64,
    last_headers_27mhz: Option<u64>,
}

impl PsMuxer {
    // `None` when a kind has more streams than ids
    fn new(codecs: impl IntoIterator<Item = PsCodec>) -> Option<Self> {
        let mut streams: Vec<PsMuxStream> = Vec::new();
        for codec in codecs {
            let (first_id, ids) = codec.id_range();
            let same_kind = streams
                .iter()
                .filter(|stream| stream.codec.id_range().0 == first_id)
                .count();
            if same_kind >= usize::from(ids) {
                return None;
            }
            streams.push(PsMuxStream {
                codec,
                id: first_id + same_kind as u8,
            });
        }
        Some(Self {
            streams,
            next_scr_27mhz: 0,
            last_headers_27mhz: None,
        })
    }

    fn push_access_unit(
        &mut self,
        stream: usize,
        unit: &[u8],
        timing: AccessUnitTiming,
    ) -> Vec<u8> {
        let PsMuxStream { codec, id } = self.streams[stream];
        let stream_id = self.streams[stream].stream_id();
        let clock_27mhz = timing
            .dts_90khz
            .or(timing.pts_90khz)
            .map(|ticks| ticks.saturating_mul(SYSTEM_CLOCK_TICKS_PER_90KHZ));
        let delayed = |ticks: u64| ticks.saturating_add(VBR_DECODER_DELAY_90KHZ);
        let mut stamps = Some((timing.pts_90khz.map(delayed), timing.dts_90khz.map(delayed)));
        let ac3_frames = match codec {
            PsCodec::Ac3 => ac3_frame_starts(unit),
            _ => Vec::new(),
        };

        self.next_scr_27mhz = self.next_scr_27mhz.max(clock_27mhz.unwrap_or(0));
        let headers_due = self.last_headers_27mhz.is_none()
            || (timing.keyframe && codec.is_video())
            || cadence_due(
                clock_27mhz,
                self.last_headers_27mhz,
                DEFAULT_TABLE_INTERVAL_90KHZ,
            );
        let mut headers = Vec::new();
        if headers_due {
            self.last_headers_27mhz = Some(self.next_scr_27mhz);
            headers = self.system_header();
            headers.extend(self.program_stream_map());
        }

        let mut out = Vec::with_capacity(unit.len() + unit.len() / 32 + PACK_BYTES);
        let mut at = 0;
        while at < unit.len() {
            let (pts, dts) = stamps.take().unwrap_or((None, None));
            let substream_header_len = match codec {
                PsCodec::Ac3 => AC3_SUBSTREAM_HEADER_LEN,
                _ => 0,
            };
            let room = PACK_BYTES
                - PACK_HEADER_BYTES
                - headers.len()
                - pes_header(stream_id, 0, pts, dts).len()
                - substream_header_len;
            let end = unit.len().min(at + room);
            let pack_start = out.len();
            write_pack_header(self.next_scr_27mhz, &mut out);
            out.append(&mut headers);
            out.extend(pes_header(
                stream_id,
                substream_header_len + end - at,
                pts,
                dts,
            ));
            if codec == PsCodec::Ac3 {
                out.extend(ac3_substream_header(id, &ac3_frames, at..end));
            }
            out.extend_from_slice(&unit[at..end]);
            at = end;
            self.next_scr_27mhz += pack_duration_27mhz(out.len() - pack_start);
        }
        out
    }

    fn system_header(&self) -> Vec<u8> {
        let count = |video: bool| {
            let of_kind = |stream: &&PsMuxStream| {
                stream.codec.is_video() == video && stream.codec != PsCodec::Ac3
            };
            self.streams.iter().filter(of_kind).count() as u8
        };
        let [_, rate_high, rate_middle, rate_low] = ((PROGRAM_MUX_RATE << 1) | 1).to_be_bytes();
        let mut body = alloc::vec![
            0x80 | rate_high,
            rate_middle,
            rate_low,
            // audio_bound, then fixed_flag and CSPS_flag at 0
            count(false) << 2,
            // the audio and video lock flags at 0, a marker bit, then video_bound
            0x20 | count(true),
            // packet_rate_restriction_flag at 0 and the reserved bits
            0x7F,
        ];
        let mut listed = Vec::new();
        for stream in &self.streams {
            let stream_id = stream.stream_id();
            // several AC-3 streams share private_stream_1
            if listed.contains(&stream_id) {
                continue;
            }
            listed.push(stream_id);
            // audio counts its decoder buffer in 128-byte units and video in 1024-byte ones
            let (scale, units): (u16, u16) = match stream.codec {
                PsCodec::H264 | PsCodec::Mpeg2Video => (1, 0x1FFF),
                PsCodec::MpegAudio | PsCodec::Aac => (0, 512),
                PsCodec::Ac3 => (1, 64),
            };
            body.push(stream_id);
            body.extend_from_slice(&(0xC000 | (scale << 13) | units).to_be_bytes());
        }
        length_prefixed_packet(PS_SYSTEM_HEADER, &body)
    }

    // ISO/IEC 13818-1 2.5.4
    fn program_stream_map(&self) -> Vec<u8> {
        let mut entries = Vec::new();
        for stream in &self.streams {
            if let Some(stream_type) = stream.codec.stream_map_type() {
                entries.extend_from_slice(&[stream_type, stream.id, 0, 0]);
            }
        }
        // current_next_indicator, version 0, then no program descriptors
        let mut body = alloc::vec![0xE0, 0xFF, 0, 0];
        body.extend_from_slice(&(entries.len() as u16).to_be_bytes());
        body.extend(entries);
        const CRC_LEN: usize = 4;
        body.extend_from_slice(&[0; CRC_LEN]);
        let mut map = length_prefixed_packet(PS_STREAM_MAP, &body);
        let crc_at = map.len() - CRC_LEN;
        let crc = mpeg_crc32(&map[..crc_at]);
        map[crc_at..].copy_from_slice(&crc.to_be_bytes());
        map
    }
}

fn length_prefixed_packet(start_code_id: u8, body: &[u8]) -> Vec<u8> {
    let mut packet = alloc::vec![0x00, 0x00, 0x01, start_code_id];
    packet.extend_from_slice(&(body.len() as u16).to_be_bytes());
    packet.extend_from_slice(body);
    packet
}

fn pack_duration_27mhz(bytes: usize) -> u64 {
    (bytes as u64 * SYSTEM_CLOCK_HZ).div_ceil(u64::from(PROGRAM_MUX_RATE) * MUX_RATE_UNIT_BYTES)
}

fn write_pack_header(scr_27mhz: u64, out: &mut Vec<u8>) {
    let base = scr_27mhz / SYSTEM_CLOCK_TICKS_PER_90KHZ;
    let extension = scr_27mhz % SYSTEM_CLOCK_TICKS_PER_90KHZ;
    let bits = |value: u64, low: u32, count: u32| (value >> low) & ((1 << count) - 1);
    // '01', the three SCR base parts each followed by a marker bit, the extension, a marker bit
    let clock_reference = 0b01 << 46
        | bits(base, 30, 3) << 43
        | 1 << 42
        | bits(base, 15, 15) << 27
        | 1 << 26
        | bits(base, 0, 15) << 11
        | 1 << 10
        | extension << 1
        | 1;
    out.extend_from_slice(&[0x00, 0x00, 0x01, PS_PACK]);
    out.extend_from_slice(&clock_reference.to_be_bytes()[2..]);
    let [_, rate @ ..] = ((PROGRAM_MUX_RATE << 2) | 0b11).to_be_bytes();
    out.extend_from_slice(&rate);
    // reserved bits and a stuffing length of 0
    out.push(0xF8);
}

// DVD's private_stream_1 header: the substream id, a frame count and a pointer to the first frame
const AC3_SUBSTREAM_HEADER_LEN: usize = 4;

fn ac3_substream_header(
    substream_id: u8,
    frame_starts: &[usize],
    fragment: core::ops::Range<usize>,
) -> [u8; AC3_SUBSTREAM_HEADER_LEN] {
    let starts: Vec<usize> = frame_starts
        .iter()
        .copied()
        .filter(|start| fragment.contains(start))
        .collect();
    // the pointer counts from 1, and 0 means no frame starts in the packet
    let pointer = starts.first().map_or(0, |start| start - fragment.start + 1);
    let [pointer_high, pointer_low] = (pointer as u16).to_be_bytes();
    [substream_id, starts.len() as u8, pointer_high, pointer_low]
}

fn ac3_frame_starts(unit: &[u8]) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut at = 0;
    while let Some(len) = unit.get(at..).and_then(ac3_frame_len) {
        starts.push(at);
        at += len;
    }
    starts
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::psmux::PsMux;
///
/// // one video and one audio input
/// let mux = PsMux::new(2);
/// ```
#[derive(Debug)]
pub struct PsMux {
    codecs: Vec<Option<PsCodec>>,
    checked_aac_framing: Vec<bool>,
    // built by the first frame, once every input has its codec
    mux: Option<PsMuxer>,
    aggregator: InputAggregator<Frame>,
    composition_delay: SharedCompositionDelay,
    priming: InputPriming,
    deadline: LiveMuxDeadline,
    emitted: u64,
    end_code_written: bool,
}

impl PsMux {
    pub fn new(inputs: usize) -> Self {
        assert!(inputs > 0, "PsMux needs at least one input");
        Self {
            codecs: alloc::vec![None; inputs],
            checked_aac_framing: alloc::vec![false; inputs],
            mux: None,
            aggregator: InputAggregator::new(inputs),
            composition_delay: SharedCompositionDelay::new(inputs, EarlyFrames::Dropped),
            priming: InputPriming::new(inputs),
            deadline: LiveMuxDeadline::default(),
            emitted: 0,
            end_code_written: false,
        }
    }

    fn output_caps_value() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegPs,
        }
    }

    // the stream map declares AAC as ADTS, so a raw or LOAS stream has no carriage here
    fn check_aac_framing(&mut self, input: usize, frame: &Frame) -> Result<(), G2gError> {
        if self.codecs[input] != Some(PsCodec::Aac) || self.checked_aac_framing[input] {
            return Ok(());
        }
        let muxer = short_type_name::<Self>();
        let first = frame.domain.require_system_slice(muxer)?;
        muxer_audio_specific_config(first, muxer)?;
        if is_raw_aac_config(first) {
            g2g_error!(Target::category(muxer), "carries ADTS AAC only");
            return Err(G2gError::CapsMismatch);
        }
        self.checked_aac_framing[input] = true;
        Ok(())
    }

    fn mux_frame(&mut self, input: usize, frame: &Frame) -> Result<Vec<u8>, G2gError> {
        let muxer = short_type_name::<Self>();
        if self.mux.is_none() {
            let codecs: Option<Vec<PsCodec>> = self.codecs.iter().copied().collect();
            let built = PsMuxer::new(codecs.ok_or(G2gError::NotConfigured)?);
            self.mux = Some(built.ok_or_else(|| {
                g2g_error!(Target::category(muxer), "more streams than stream ids");
                G2gError::CapsMismatch
            })?);
        }
        let unit = frame.domain.require_system_slice(muxer)?;
        let ticks = |ns: u64| ns_to_ticks(ns, PES_CLOCK_HZ);
        let timing = AccessUnitTiming {
            pts_90khz: frame.timing.pts().map(ticks),
            dts_90khz: frame.timing.dts().map(ticks),
            keyframe: frame.timing.keyframe,
        };
        let mux = self.mux.as_mut().ok_or(G2gError::NotConfigured)?;
        Ok(mux.push_access_unit(input, unit, timing))
    }
}

impl MultiInputElement for PsMux {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        self.codecs.len()
    }

    // the codec comes from an input's caps, so any pad name takes the next slot
    fn input_pad_index(
        &self,
        _request: &g2g_core::runtime::PadRequest,
        ordinal: usize,
    ) -> Option<usize> {
        (ordinal < self.codecs.len()).then_some(ordinal)
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        PsCodec::of(upstream_caps)
            .map(|_| upstream_caps.clone())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn caps_constraint_for_output(&self) -> Result<CapsConstraint<'_>, G2gError> {
        Ok(CapsConstraint::Produces(CapsSet::one(
            Self::output_caps_value(),
        )))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        let muxer = short_type_name::<Self>();
        let codec =
            PsCodec::of(absolute_caps).ok_or_else(|| refused_input(muxer, absolute_caps))?;
        // the stream map is fixed once the first frame is written
        if self.mux.is_some() && self.codecs[input] != Some(codec) {
            return Err(refused_input_because(
                muxer,
                absolute_caps,
                "the stream changed its codec",
            ));
        }
        self.codecs[input] = Some(codec);
        self.composition_delay.configure(input, absolute_caps);
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(Self::output_caps_value())
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "MPEG program stream muxer",
            "Codec/Muxer",
            "Muxes elementary streams into an MPEG-2 program stream",
            crate::AARON_BOXER,
        )
    }

    fn configure_liveness(&mut self, live: bool) {
        self.deadline.configure_liveness(live);
    }

    fn tick_interval_ns(&self) -> Option<u64> {
        self.deadline.tick_interval_ns()
    }

    fn properties(&self) -> &'static [PropertySpec] {
        LIVE_MUX_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        self.deadline.set_property(name, value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        self.deadline.get_property(name)
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let now_ns = wall_clock_ns();
            match packet {
                PipelinePacket::DataFrame(mut frame) => {
                    self.check_aac_framing(input, &frame)?;
                    if self
                        .priming
                        .timeline(input)
                        .is_ahead_of_later_segment(&frame.timing)
                    {
                        return Ok(());
                    }
                    self.priming.move_to_track_time(input, &mut frame.timing);
                    self.deadline.note_arrival(input, &frame, now_ns);
                    self.composition_delay.push(input, frame);
                }
                PipelinePacket::Eos => {
                    self.composition_delay.mark_ended(input);
                    self.aggregator.mark_ended(input);
                }
                PipelinePacket::Tick => {}
                PipelinePacket::Segment(segment) => {
                    self.priming.note_segment(input, segment);
                    return Ok(());
                }
                PipelinePacket::CapsChanged(_) | PipelinePacket::Tags { .. } => return Ok(()),
                other => {
                    out.push(other).await?;
                    return Ok(());
                }
            }

            self.composition_delay.release_into(
                &mut self.aggregator,
                |input| self.priming.segment_lead_ns(input),
                |frame| self.deadline.is_due(frame, now_ns),
            );
            let carries_video = self.codecs.iter().flatten().any(|codec| codec.is_video());
            while let Some((stream, frame)) = self
                .aggregator
                .take_earliest_or_due_by(decode_time_ns, |frame| {
                    self.deadline.is_due(frame, now_ns)
                })
            {
                let packs = self.mux_frame(stream, &frame)?;
                let is_video = self.codecs[stream].is_some_and(PsCodec::is_video);
                let timing = FrameTiming {
                    pts_ns: frame.timing.pts().map_or(FrameTiming::PTS_NONE, |pts_ns| {
                        pts_ns - self.composition_delay.delay_ns()
                    }),
                    duration_ns: frame.timing.duration_ns,
                    keyframe: frame.timing.keyframe && (is_video || !carries_video),
                    ..FrameTiming::default()
                };
                push_muxed_bytes(out, packs, timing, &mut self.emitted).await?;
            }
            if self.aggregator.is_drained() && self.mux.is_some() && !self.end_code_written {
                self.end_code_written = true;
                let end_code = Vec::from([0x00, 0x00, 0x01, PS_END]);
                push_muxed_bytes(out, end_code, FrameTiming::default(), &mut self.emitted).await?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pack_header_carries_the_scr_and_the_mux_rate() {
        let mut header = Vec::new();
        write_pack_header(
            0x1_2345_6789 * SYSTEM_CLOCK_TICKS_PER_90KHZ + 27,
            &mut header,
        );
        assert_eq!(header.len(), PACK_HEADER_BYTES);
        let base = (u64::from(header[4] >> 3 & 7) << 30)
            | (u64::from(header[4] & 3) << 28)
            | (u64::from(header[5]) << 20)
            | (u64::from(header[6] >> 3) << 15)
            | (u64::from(header[6] & 3) << 13)
            | (u64::from(header[7]) << 5)
            | u64::from(header[8] >> 3);
        assert_eq!(base, 0x1_2345_6789);
        assert_eq!(
            u16::from(header[8] & 3) << 7 | u16::from(header[9] >> 1),
            27
        );
        let markers = [header[4] >> 2, header[6] >> 2, header[8] >> 2, header[9]];
        assert!(markers.iter().all(|byte| byte & 1 == 1));
        assert_eq!(header[10..13], [0xFF, 0xFF, 0xFF]);
    }

    #[test]
    fn a_kind_with_more_streams_than_ids_is_refused() {
        assert!(PsMuxer::new([PsCodec::Ac3; 8]).is_some());
        assert!(PsMuxer::new([PsCodec::Ac3; 9]).is_none());
        let mixed = PsMuxer::new([PsCodec::Aac, PsCodec::Ac3, PsCodec::MpegAudio]).unwrap();
        let ids: Vec<u8> = mixed.streams.iter().map(|stream| stream.id).collect();
        assert_eq!(ids, [0xC0, 0x80, 0xC1]);
    }
}
