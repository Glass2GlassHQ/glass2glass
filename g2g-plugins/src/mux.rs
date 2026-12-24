// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Interleaving muxer. Combines N input streams into one output, ordering
//! every input's frames by presentation timestamp. Negotiation is
//! per-input: each pad accepts and records its own caps; the merged output caps
//! are fixed at construction.
//!
//! Time-ordering: frames are buffered per input in an [`InputAggregator`]
//! and released by smallest `pts_ns` only once every still-contributing input
//! has one queued, so the merged stream is globally PTS-ordered (the
//! `GstAggregator` collect-and-pick-earliest rule). A frame carries its own
//! caps, so reordering is format-safe. Earlier this forwarded frames in arrival
//! order; that interleaved two time-skewed inputs incorrectly. Ordering is by
//! PTS; container muxers that need decode-order (DTS) interleaving key on that
//! instead, a separate concern from this generic interleaver.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::log::Target;
use g2g_core::{
    g2g_error, shifted_ns, AudioFormat, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, Frame, FrameTiming, G2gError, InputAggregator, JointRestart,
    MultiInputElement, OpenedSegment, OutputSink, PipelinePacket, PropError, PropValue,
    PropertySpec, Segment, TagNamespace, VideoCodec, ANY_CHANNELS, ANY_SAMPLE_RATE,
};

use crate::livemux::{wall_clock_ns, LiveMuxDeadline, LIVE_MUX_PROPS};

use crate::aacparse::audio_specific_config_info;
use crate::mpeg4videoparse::Mpeg4VideoCodec;
use crate::mpegvideoparse::MpegVideoCodec;
use crate::ogg::VORBIS_MAGIC;
use crate::opusparse::{
    is_opus_config, packet_duration_ns, parse_opus_head, synth_opus_head, OPUS_ENCODER_PRE_SKIP,
    OPUS_RATE_HZ,
};
use crate::startcodeparse::StartCodeCodec;
use crate::vorbiscomment::empty_vorbis_comment;

// for the property list of a muxer that is another one restricted, where a misspelled name fails the build
pub(crate) const fn property_named(properties: &[PropertySpec], name: &str) -> PropertySpec {
    let mut index = 0;
    while !same_text(properties[index].name, name) {
        index += 1;
    }
    properties[index]
}

// `str` equality is not const
const fn same_text(left: &str, right: &str) -> bool {
    let (left, right) = (left.as_bytes(), right.as_bytes());
    let mut at = 0;
    while at < left.len() && at < right.len() && left[at] == right[at] {
        at += 1;
    }
    at == left.len() && at == right.len()
}

// the solver lets any caps onto a fan-in muxer pad and reports no refusal itself
pub(crate) fn refused_input(muxer: &'static str, caps: &Caps) -> G2gError {
    g2g_error!(
        Target::category(muxer),
        "cannot carry {}",
        caps.to_gst_string()
    );
    G2gError::CapsMismatch
}

// a muxer that carries the codec but not this stream beside the ones it already has
pub(crate) fn refused_input_because(muxer: &'static str, caps: &Caps, reason: &str) -> G2gError {
    g2g_error!(
        Target::category(muxer),
        "cannot carry {}: {reason}",
        caps.to_gst_string()
    );
    G2gError::CapsMismatch
}

pub(crate) const CODEC_CONFIG: &str = "codec config";

// what a fan-in muxer reads from a video stream's leading frames to write its track header
pub(crate) fn video_header_config(codec: VideoCodec) -> &'static str {
    match codec {
        VideoCodec::H264 => "SPS and PPS",
        VideoCodec::H265 => "VPS, SPS and PPS",
        VideoCodec::H266 => "SPS and PPS",
        VideoCodec::Av1 => "AV1 sequence header",
        VideoCodec::Av2 => "AV2 keyframe with its sequence header",
        VideoCodec::Mpeg4Part2 => "VOL header",
        VideoCodec::Mpeg2 => "MPEG video sequence header",
        _ => CODEC_CONFIG,
    }
}

// what a fan-in muxer reads from an audio stream's leading frames to write its track header
pub(crate) fn audio_header_config(format: AudioFormat) -> &'static str {
    match format {
        AudioFormat::Aac => "ADTS header or leading AudioSpecificConfig",
        AudioFormat::Vorbis => "Vorbis identification and setup headers",
        AudioFormat::Flac => "fLaC stream header",
        AudioFormat::Ac3 => "AC-3 syncframe header",
        AudioFormat::Eac3 => "E-AC-3 access unit",
        AudioFormat::Ac4 => "independent AC-4 frame of channel-coded, bitstream_version 2 audio",
        AudioFormat::Alac => "alac atom",
        _ => CODEC_CONFIG,
    }
}

// whether a packet of a `format` stream is in-band codec config rather than audio
pub(crate) fn is_audio_config_packet(format: AudioFormat, packet: &[u8]) -> bool {
    match format {
        // `OpusHead` / `OpusTags` (RFC 7845); audio packets start with a TOC.
        AudioFormat::Opus => is_opus_config(packet),
        // Vorbis header packets have bit 0 of the packet type set and carry
        // the "vorbis" magic; audio packets have it clear.
        AudioFormat::Vorbis => packet.len() > 7 && packet[0] & 1 == 1 && &packet[1..7] == b"vorbis",
        // The native `fLaC` marker + metadata blocks; audio frames start on
        // the 0xFF sync.
        AudioFormat::Flac => packet.starts_with(b"fLaC"),
        AudioFormat::Alac => crate::alac::is_alac_atom(packet),
        // the sample entry of the MP4 or MOV track the tag names
        AudioFormat::Tagged(tag) if tag.namespace == TagNamespace::Mov => {
            packet.get(4..8) == Some(&tag.tag.to_le_bytes())
        }
        _ => false,
    }
}

// the Xiph header packet of `packet_type` among `headers`, its type byte followed by the codec's `magic`
pub(crate) fn xiph_header<'a>(
    headers: &'a [Vec<u8>],
    packet_type: u8,
    magic: &[u8],
) -> Option<&'a [u8]> {
    headers
        .iter()
        .find(|h| h.first() == Some(&packet_type) && h[1..].starts_with(magic))
        .map(|h| h.as_slice())
}

pub(crate) fn missing_header_config(muxer: &'static str, input: usize, awaited: &str) -> G2gError {
    g2g_error!(
        Target::category(muxer),
        "input {input} has no {awaited} for its track header"
    );
    G2gError::CapsMismatch
}

// fails when `input` ends with `held` frames behind a track header that never got `awaited`
pub(crate) fn require_header_config_at_end<I>(
    muxer: &'static str,
    input: usize,
    inits: &[Option<I>],
    held: usize,
    awaited: &str,
) -> Result<(), G2gError> {
    if inits[input].is_some() || held == 0 {
        return Ok(());
    }
    Err(missing_header_config(muxer, input, awaited))
}

// an input that ended with no init sent no frames, so the file carries no track for it
pub(crate) fn every_track_header_ready<I, T>(
    inits: &[Option<I>],
    aggregator: &InputAggregator<T>,
) -> bool {
    inits
        .iter()
        .enumerate()
        .all(|(input, init)| init.is_some() || aggregator.is_ended(input))
}

// moves the frames behind an input's later `Segment`s onto the timeline of its first one, by running time as gst's muxers do
#[derive(Debug, Clone)]
pub(crate) struct FirstSegmentTimeline {
    first: OpenedSegment,
    // `None` while the first one is in force
    later: Option<OpenedSegment>,
    // on the timeline of the first segment, `None` before the first stamped frame
    latest_decode_ns: Option<u64>,
    // where the segments ahead of the one in force stopped decoding
    earlier_decode_ns: u64,
}

impl Default for FirstSegmentTimeline {
    fn default() -> Self {
        Self {
            first: OpenedSegment::new(Segment::new()),
            later: None,
            latest_decode_ns: None,
            earlier_decode_ns: 0,
        }
    }
}

impl FirstSegmentTimeline {
    pub(crate) fn note_segment(&mut self, segment: Segment) {
        let Some(latest_decode_ns) = self.latest_decode_ns else {
            self.first = OpenedSegment::new(segment);
            return;
        };
        let in_force = self.later.as_mut().unwrap_or(&mut self.first);
        if !in_force.take_lowered(segment) {
            self.later = Some(OpenedSegment::new(segment));
            self.earlier_decode_ns = latest_decode_ns;
        }
    }

    #[cfg(feature = "webrtc")]
    pub(crate) fn follow(&mut self, packet: &mut PipelinePacket) {
        match packet {
            PipelinePacket::Segment(segment) => self.note_segment(*segment),
            PipelinePacket::DataFrame(frame) => self.move_to_first_segment(&mut frame.timing),
            _ => {}
        }
    }

    pub(crate) fn first_start_ns(&self) -> u64 {
        self.first.start_ns()
    }

    // what puts a timestamp under the first segment on the timeline of another input's first one
    #[cfg(feature = "std")]
    pub(crate) fn shift_onto(&self, other: &Self) -> i128 {
        self.first.shift_onto(&other.first)
    }

    pub(crate) fn shift_ns(&self) -> i128 {
        self.later
            .map_or(0, |segment| segment.shift_onto(&self.first))
    }

    // gst's muxers but flvmux clip a frame ahead of its segment, the frames ahead of the first one are its priming
    pub(crate) fn is_ahead_of_later_segment(&self, timing: &FrameTiming) -> bool {
        self.later
            .zip(timing.pts())
            .is_some_and(|(segment, pts_ns)| pts_ns < segment.start_ns())
    }

    pub(crate) fn move_to_first_segment(&mut self, timing: &mut FrameTiming) {
        let Some(pts_ns) = timing.pts() else {
            return;
        };
        if self.later.is_some() {
            let shift_ns = self.shift_ns();
            timing.pts_ns = shifted_ns(pts_ns, shift_ns);
            timing.map_dts(|dts_ns| shifted_ns(dts_ns, shift_ns).max(self.earlier_decode_ns));
        }
        let decode_ns = timing.dts().unwrap_or(timing.pts_ns);
        self.latest_decode_ns = self.latest_decode_ns.max(Some(decode_ns));
    }

    // for a format whose presentation times cannot go back either
    pub(crate) fn hold_behind_earlier_segments(&self, timing: &mut FrameTiming) {
        if let Some(pts_ns) = timing.pts() {
            timing.pts_ns = pts_ns.max(self.earlier_decode_ns);
        }
    }
}

// the times of an Opus stream's packets, the ones ahead of its first timestamp counted back from it as ffmpeg's demuxers do
#[derive(Debug, Default)]
struct OpusPacketTimes {
    untimed: Vec<Frame>,
    // `None` before the first timestamp
    next_ns: Option<u64>,
}

impl OpusPacketTimes {
    // the packets whose times are known, none while `frame` waits for a timestamp behind it
    fn take(&mut self, mut frame: Frame, segment_start_ns: u64) -> Vec<Frame> {
        // a live stream without timestamps has no end that releases its packets
        const MOST_UNTIMED: usize = 64;
        let Some(pts_ns) = frame.timing.pts().or(self.next_ns) else {
            self.untimed.push(frame);
            if self.untimed.len() < MOST_UNTIMED {
                return Vec::new();
            }
            return self.count_from(segment_start_ns);
        };
        frame.timing.pts_ns = pts_ns;
        self.next_ns = Some(pts_ns.saturating_add(opus_frame_ns(&frame)));
        let mut placed = vec![frame];
        let mut start_ns = pts_ns;
        while let Some(mut earlier) = self.untimed.pop() {
            // a packet ahead of the time 0 has no timestamp to give it
            let Some(earlier_ns) = start_ns.checked_sub(opus_frame_ns(&earlier)) else {
                self.untimed.clear();
                break;
            };
            start_ns = earlier_ns;
            earlier.timing.pts_ns = earlier_ns;
            placed.push(earlier);
        }
        placed.reverse();
        placed
    }

    // the packets of a stream without any timestamp
    fn count_from(&mut self, start_ns: u64) -> Vec<Frame> {
        let mut next_ns = start_ns;
        let mut packets = core::mem::take(&mut self.untimed);
        for packet in &mut packets {
            packet.timing.pts_ns = next_ns;
            next_ns = next_ns.saturating_add(opus_frame_ns(packet));
        }
        self.next_ns = Some(next_ns);
        packets
    }
}

fn opus_frame_ns(frame: &Frame) -> u64 {
    frame.domain.as_system_slice().map_or(0, packet_duration_ns)
}

#[derive(Debug)]
pub(crate) struct InputPriming {
    opus_packets: Vec<OpusPacketTimes>,
    first_media_ns: Vec<Option<u64>>,
    timelines: Vec<FirstSegmentTimeline>,
    #[cfg(feature = "std")]
    segment_stop_ns: Vec<Option<u64>>,
    // what a track's time 0 is on its input's timeline, settled by the input's first frame
    track_zero_ns: Vec<Option<u64>>,
}

impl InputPriming {
    pub(crate) fn new(inputs: usize) -> Self {
        Self {
            opus_packets: (0..inputs).map(|_| OpusPacketTimes::default()).collect(),
            first_media_ns: vec![None; inputs],
            timelines: vec![FirstSegmentTimeline::default(); inputs],
            #[cfg(feature = "std")]
            segment_stop_ns: vec![None; inputs],
            track_zero_ns: vec![None; inputs],
        }
    }

    // the part of a frame's duration past its input's segment stop, before `move_to_track_time`
    #[cfg(feature = "std")]
    pub(crate) fn end_clip_ns(&self, input: usize, pts_ns: u64, duration_ns: u64) -> u64 {
        let Some(stop_ns) = self.segment_stop_ns[input] else {
            return 0;
        };
        pts_ns
            .saturating_add(duration_ns)
            .saturating_sub(stop_ns)
            .min(duration_ns)
    }

    pub(crate) fn note_segment(&mut self, input: usize, segment: Segment) {
        self.timelines[input].note_segment(segment);
        #[cfg(feature = "std")]
        {
            self.segment_stop_ns[input] = segment.stop;
        }
    }

    pub(crate) fn time_opus_packet(&mut self, input: usize, frame: Frame) -> Vec<Frame> {
        let start_ns = self.segment_start_ns(input);
        self.opus_packets[input].take(frame, start_ns)
    }

    // at the end of an input
    pub(crate) fn release_untimed_opus(&mut self, input: usize) -> Vec<Frame> {
        let start_ns = self.segment_start_ns(input);
        self.opus_packets[input].count_from(start_ns)
    }

    pub(crate) fn note_frame(&mut self, input: usize, media_ns: u64) {
        self.first_media_ns[input].get_or_insert(media_ns);
    }

    pub(crate) fn timeline(&mut self, input: usize) -> &mut FirstSegmentTimeline {
        &mut self.timelines[input]
    }

    // inputs on different timelines line up where their segments start, as in gst's muxers
    pub(crate) fn move_to_track_time(&mut self, input: usize, timing: &mut FrameTiming) {
        self.timelines[input].move_to_first_segment(timing);
        self.count_from_track_zero(input, timing);
    }

    // after `move_to_first_segment`
    pub(crate) fn count_from_track_zero(&mut self, input: usize, timing: &mut FrameTiming) {
        let Some(pts_ns) = timing.pts() else {
            return;
        };
        self.note_frame(input, timing.dts().unwrap_or(pts_ns));
        let zero_ns = self.media_zero_ns(input);
        let zero_ns = *self.track_zero_ns[input].get_or_insert(zero_ns);
        timing.pts_ns = pts_ns.saturating_sub(zero_ns);
        timing.map_dts(|dts_ns| dts_ns.saturating_sub(zero_ns));
    }

    // how far the first segment's start is past the track's time 0, below 0 when the start was lowered
    pub(crate) fn segment_lead_ns(&self, input: usize) -> Option<i128> {
        self.track_zero_ns[input]
            .map(|zero_ns| i128::from(self.segment_start_ns(input)) - i128::from(zero_ns))
    }

    // what puts a timestamp under the segment in force on its track's timeline
    pub(crate) fn track_shift_ns(&self, input: usize) -> i128 {
        let zero_ns = self.track_zero_ns[input].unwrap_or(self.segment_start_ns(input));
        self.timelines[input].shift_ns() - i128::from(zero_ns)
    }

    #[cfg(all(feature = "std", feature = "metadata"))]
    pub(crate) fn has_frame(&self, input: usize) -> bool {
        self.first_media_ns[input].is_some()
    }

    // how long after its segment start an input's first frame comes, `None` before that frame
    #[cfg(feature = "std")]
    pub(crate) fn lateness_ns(&self, input: usize) -> Option<u64> {
        self.first_media_ns[input].map(|first| first.saturating_sub(self.segment_start_ns(input)))
    }

    // the timestamp an input's track counts its media from, priming included
    pub(crate) fn media_zero_ns(&self, input: usize) -> u64 {
        self.segment_start_ns(input)
            .saturating_sub(self.priming_ns(input))
    }

    pub(crate) fn priming_ns(&self, input: usize) -> u64 {
        self.first_media_ns[input].map_or(0, |first_ns| {
            self.segment_start_ns(input).saturating_sub(first_ns)
        })
    }

    fn segment_start_ns(&self, input: usize) -> u64 {
        self.timelines[input].first_start_ns()
    }
}

pub(crate) async fn push_muxed_bytes(
    out: &mut dyn OutputSink,
    bytes: Vec<u8>,
    timing: FrameTiming,
    emitted: &mut u64,
) -> Result<(), G2gError> {
    let frame = Frame::from_system_bytes(bytes, timing, *emitted);
    *emitted += 1;
    out.push(PipelinePacket::DataFrame(frame)).await?;
    Ok(())
}

// seekable sinks write `bytes` over the output from `offset`, as a muxer patches its header at the end
pub(crate) async fn push_muxed_overwrite(
    out: &mut dyn OutputSink,
    offset: u64,
    bytes: Vec<u8>,
    emitted: u64,
) -> Result<(), G2gError> {
    let frame = Frame::from_system_bytes(bytes, FrameTiming::default(), emitted);
    out.push(PipelinePacket::Overwrite { offset, frame })
        .await?;
    Ok(())
}

// the decoder config a keyframe carries in band, None until a frame carries it
pub(crate) fn keyframe_codec_config(codec: VideoCodec, access_unit: &[u8]) -> Option<Vec<Vec<u8>>> {
    match codec {
        VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H266 => {
            let nalus = crate::annexb::split_annexb(access_unit);
            let sets = crate::annexb::parameter_sets(codec, &nalus).ok()?;
            Some(sets.iter().map(|set| set.to_vec()).collect())
        }
        VideoCodec::Av1 => {
            crate::av1parse::seq_header_obu(access_unit).map(|(_, obu)| vec![obu.to_vec()])
        }
        #[cfg(feature = "std")]
        VideoCodec::Av2 => crate::av2container::DecoderConfig::from_keyframe(access_unit)
            .map(|config| vec![config.record]),
        VideoCodec::Mpeg2 => {
            MpegVideoCodec::config_headers(access_unit).map(|headers| vec![headers])
        }
        VideoCodec::Mpeg4Part2 => {
            Mpeg4VideoCodec::config_headers(access_unit).map(|headers| vec![headers])
        }
        _ => None,
    }
}

// codec configs that take effect at a given frame of an input, counted as frames enter and leave the aggregator
#[derive(Debug)]
pub(crate) struct ConfigChanges<T> {
    received_frames: Vec<u64>,
    written_frames: Vec<u64>,
    awaiting_config: Vec<bool>,
    pending: Vec<VecDeque<(u64, T)>>,
}

impl<T: PartialEq> ConfigChanges<T> {
    pub(crate) fn new(inputs: usize) -> Self {
        Self {
            received_frames: vec![0; inputs],
            written_frames: vec![0; inputs],
            awaiting_config: vec![false; inputs],
            pending: (0..inputs).map(|_| VecDeque::new()).collect(),
        }
    }

    pub(crate) fn await_config(&mut self, input: usize) {
        self.awaiting_config[input] = true;
    }

    pub(crate) fn is_awaiting_config(&self, input: usize) -> bool {
        self.awaiting_config[input]
    }

    // the config the next received frame carries, scheduled only when it differs from the latest
    pub(crate) fn offer(&mut self, input: usize, current: &T, config: T) {
        self.awaiting_config[input] = false;
        if self.latest_pending(input).unwrap_or(current) != &config {
            self.start_at_next_received(input, config);
        }
    }

    #[cfg(feature = "std")]
    pub(crate) fn has_received(&self, input: usize) -> bool {
        self.received_frames[input] > 0
    }

    pub(crate) fn note_received(&mut self, input: usize) {
        self.received_frames[input] += 1;
    }

    pub(crate) fn start_at_next_received(&mut self, input: usize, config: T) {
        let first_frame = self.received_frames[input];
        self.pending[input].push_back((first_frame, config));
    }

    pub(crate) fn latest_pending(&self, input: usize) -> Option<&T> {
        self.pending[input].back().map(|(_, config)| config)
    }

    pub(crate) fn take_starting_at_next_written(&mut self, input: usize) -> Option<T> {
        let frame = self.written_frames[input];
        self.written_frames[input] += 1;
        let starts_here = self.pending[input]
            .front()
            .is_some_and(|(first_frame, _)| *first_frame == frame);
        if !starts_here {
            return None;
        }
        self.pending[input].pop_front().map(|(_, config)| config)
    }
}

// the channel count and sample rate an audio track header declares
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AudioTrackParams {
    pub(crate) channels: u8,
    pub(crate) sample_rate: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AudioTrackInit {
    pub(crate) format: AudioFormat,
    pub(crate) params: AudioTrackParams,
    pub(crate) config: Vec<u8>,
}

#[cfg(feature = "std")]
impl AudioTrackInit {
    pub(crate) fn aac_config(&self) -> Option<&[u8]> {
        (self.format == AudioFormat::Aac).then_some(self.config.as_slice())
    }

    pub(crate) fn ac4_frame_time(&self) -> Option<crate::ac4::FrameTime> {
        (self.format == AudioFormat::Ac4).then(|| {
            crate::ac4::Ac4TrackConfig::from_specific_box(&self.config)
                .expect("its config is the box payload the muxer wrote")
                .frame_time
        })
    }
}

// None until a frame carries the AudioSpecificConfig
#[cfg(feature = "std")]
pub(crate) fn aac_track_init(
    muxer: &'static str,
    channels: u8,
    sample_rate: u32,
    frame: &[u8],
) -> Result<Option<AudioTrackInit>, G2gError> {
    let Some(config) = crate::aacparse::muxer_audio_specific_config(frame, muxer)? else {
        return Ok(None);
    };
    let params = audio_track_params(muxer, AudioFormat::Aac, channels, sample_rate, &config)?;
    Ok(Some(AudioTrackInit {
        format: AudioFormat::Aac,
        params,
        config,
    }))
}

// the config is a leading in-band `OpusHead`, else empty, and None while an `OpusTags` leads instead
pub(crate) fn opus_track_init(
    muxer: &'static str,
    channels: u8,
    sample_rate: u32,
    packet: &[u8],
) -> Result<Option<AudioTrackInit>, G2gError> {
    let config = match parse_opus_head(packet) {
        Some(_) => packet.to_vec(),
        None if is_opus_config(packet) => return Ok(None),
        None => Vec::new(),
    };
    let params = audio_track_params(muxer, AudioFormat::Opus, channels, sample_rate, &config)?;
    Ok(Some(AudioTrackInit {
        format: AudioFormat::Opus,
        params,
        config,
    }))
}

// an Opus track whose config is the stream's `OpusHead`, or one with libopus' lookahead for a freshly encoded stream
pub(crate) fn opus_head_track_init(
    muxer: &'static str,
    channels: u8,
    sample_rate: u32,
    packet: &[u8],
) -> Result<Option<AudioTrackInit>, G2gError> {
    let Some(mut init) = opus_track_init(muxer, channels, sample_rate, packet)? else {
        return Ok(None);
    };
    if init.config.is_empty() {
        init.config = synth_opus_head(
            init.params.channels,
            init.params.sample_rate,
            OPUS_ENCODER_PRE_SKIP,
        );
    }
    Ok(Some(init))
}

#[derive(Debug)]
pub(crate) struct VorbisHeaders<'a> {
    pub(crate) identification: &'a [u8],
    pub(crate) comment: Vec<u8>,
    pub(crate) setup: &'a [u8],
}

// None until the identification and setup headers have both arrived
pub(crate) fn vorbis_headers(headers: &[Vec<u8>]) -> Option<VorbisHeaders<'_>> {
    let identification = xiph_header(headers, 1, VORBIS_MAGIC)?;
    let setup = xiph_header(headers, 5, VORBIS_MAGIC)?;
    let comment = xiph_header(headers, 3, VORBIS_MAGIC)
        .map(<[u8]>::to_vec)
        .unwrap_or_else(|| empty_vorbis_comment(b"\x03vorbis"));
    Some(VorbisHeaders {
        identification,
        comment,
        setup,
    })
}

// demuxers leave channels or rate as any until parsed, and filling one in is no change
pub(crate) fn audio_layout_changed(old: AudioTrackParams, new: AudioTrackParams) -> bool {
    let channels_changed =
        ![old.channels, new.channels].contains(&ANY_CHANNELS) && old.channels != new.channels;
    let rate_changed = ![old.sample_rate, new.sample_rate].contains(&ANY_SAMPLE_RATE)
        && old.sample_rate != new.sample_rate;
    channels_changed || rate_changed
}

// the caps' channels and rate where known, else the ones the codec's config header states
pub(crate) fn audio_track_params(
    muxer: &'static str,
    format: AudioFormat,
    channels: u8,
    sample_rate: u32,
    config: &[u8],
) -> Result<AudioTrackParams, G2gError> {
    let (config_channels, config_rate) = match format {
        AudioFormat::Aac => match audio_specific_config_info(config) {
            Some(info) => (Some(info.channels), Some(info.sample_rate)),
            None => (None, None),
        },
        // Opus decodes at 48 kHz whatever rate the encoder took in
        AudioFormat::Opus => (
            parse_opus_head(config).map(|(channels, _)| channels),
            Some(OPUS_RATE_HZ),
        ),
        AudioFormat::Vorbis => {
            let ident = crate::ogg::detect(config);
            let known = ident.codec == crate::ogg::OggCodec::Vorbis;
            (
                known.then_some(ident.channels),
                known.then_some(ident.sample_rate),
            )
        }
        AudioFormat::Flac => match crate::flacparse::parse_streaminfo(config) {
            Some(info) => (Some(info.channels), Some(info.sample_rate)),
            None => (None, None),
        },
        _ => (None, None),
    };
    let channels = (channels != ANY_CHANNELS)
        .then_some(channels)
        .or(config_channels);
    let sample_rate = (sample_rate != ANY_SAMPLE_RATE)
        .then_some(sample_rate)
        .or(config_rate);
    let (Some(channels), Some(sample_rate)) = (channels, sample_rate) else {
        g2g_error!(
            Target::category(muxer),
            "{format:?} stream states no channel count or sample rate"
        );
        return Err(G2gError::CapsMismatch);
    };
    Ok(AudioTrackParams {
        channels,
        sample_rate,
    })
}

/// # Example
///
/// ```no_run
/// use g2g_core::{AudioFormat, Caps, ChannelLayout};
/// use g2g_plugins::mux::InterleaveMux;
///
/// let format = AudioFormat::PcmS16Le;
/// let output = Caps::Audio {
///     format,
///     channels: 2,
///     sample_rate: 48_000,
///     channel_layout: ChannelLayout::UNSPECIFIED,
/// };
/// let element = InterleaveMux::new(2, output);
/// ```
#[derive(Debug)]
pub struct InterleaveMux {
    inputs: usize,
    output: Caps,
    configured: Vec<Option<Caps>>,
    /// Per-input frame buffer; releases the globally earliest-PTS frame once
    /// every contributor has one queued.
    agg: InputAggregator<Frame>,
    deadline: LiveMuxDeadline,
    // the inputs of one seek flush one after another
    flushes: JointRestart,
}

impl InterleaveMux {
    pub fn new(inputs: usize, output: Caps) -> Self {
        assert!(inputs > 0, "InterleaveMux needs at least one input");
        Self {
            inputs,
            output,
            configured: vec![None; inputs],
            agg: InputAggregator::new(inputs),
            deadline: LiveMuxDeadline::default(),
            flushes: JointRestart::new(inputs),
        }
    }

    /// The caps input pad `input` was configured with, i.e. the result of
    /// that input's independent negotiation. `None` before configuration.
    pub fn input_caps(&self, input: usize) -> Option<&Caps> {
        self.configured.get(input).and_then(|c| c.as_ref())
    }
}

impl MultiInputElement for InterleaveMux {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_count(&self) -> usize {
        self.inputs
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        // Each input negotiates independently; the interleave accepts any
        // per-input caps (frames carry their own caps downstream).
        Ok(upstream_caps.clone())
    }

    /// Per-input wildcard. The interleave forwards frames
    /// straight through tagged with their own per-frame caps; it has
    /// no per-input format constraint. `AcceptsAny` is the native
    /// shape (analogous to `FakeSink`). Skips
    /// the dynamic intercept callback on the per-input solver path.
    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    /// The merged output caps are fixed at construction
    /// (`InterleaveMux::new(_, output)`). `Produces` is the native
    /// shape for a static muxer output.
    fn caps_constraint_for_output(&self) -> Result<CapsConstraint<'_>, G2gError> {
        Ok(CapsConstraint::Produces(CapsSet::one(self.output.clone())))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        self.configured[input] = Some(absolute_caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(self.output.clone())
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

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Funnel N-to-1 forwarder",
            "Generic/Muxer",
            "Interleaves N input streams into one output by presentation timestamp; the structural fan-in for text/data streams (the gst `funnel` analog).",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let now_ns = wall_clock_ns();
            if self.flushes.is_settled() {
                self.flushes.reset();
            }
            let is_frame_or_gap = matches!(
                packet,
                PipelinePacket::DataFrame(_) | PipelinePacket::Gap { .. }
            );
            if is_frame_or_gap && self.flushes.awaits(input) {
                self.flushes.note_frame(input);
            }
            match packet {
                // M204: buffer the frame; release any now globally-earliest
                // frames (every contributor has a head) in PTS order.
                PipelinePacket::DataFrame(frame) => {
                    self.deadline.note_arrival(input, &frame, now_ns);
                    self.agg.push(input, frame);
                }
                PipelinePacket::Tick => {}
                // M22: a per-input Eos is informational (the runner aggregates
                // ends and emits the single merged Eos). M204: mark the input
                // ended so the merge can release frames held waiting on it, and
                // flush everything once the last input ends.
                PipelinePacket::Eos => {
                    self.agg.mark_ended(input);
                    self.flushes.note_end(input);
                }
                PipelinePacket::Flush => {
                    self.agg.clear(input);
                    let another_input_flushed_first = self.flushes.awaits(input);
                    self.flushes.note_restart(input);
                    if another_input_flushed_first {
                        return Ok(());
                    }
                    out.push(PipelinePacket::Flush).await?;
                    return Ok(());
                }
                // Control packets (Segment, ...) carry no frame to order;
                // forward straight through.
                other => {
                    out.push(other).await?;
                    return Ok(());
                }
            }
            // what an input sent before a seek does not go out behind the first `Flush`
            let times_out = self.tick_interval_ns().is_some();
            if self.flushes.is_waiting() && !times_out {
                return Ok(());
            }
            while let Some((_, frame)) = self
                .agg
                .take_earliest_or_due_by(|f| f.timing.pts_ns, |f| self.deadline.is_due(f, now_ns))
            {
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::{Dim, Rate, RawVideoFormat};

    fn nv12(w: u32, h: u32) -> Caps {
        Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    #[test]
    fn per_input_constraint_is_wildcard() {
        // M18 step 1: each input pad accepts any per-frame caps
        // because the interleave forwards frames straight through
        // tagged with their own caps. `AcceptsAny` is the native
        // shape.
        let mux = InterleaveMux::new(3, nv12(1920, 1080));
        for idx in 0..3 {
            let c = mux.caps_constraint_as_input(idx);
            assert!(
                matches!(c, CapsConstraint::AcceptsAny),
                "input {idx} should be AcceptsAny, got {c:?}"
            );
        }
    }

    #[test]
    fn output_constraint_is_produces_with_configured_output() {
        // M18 step 1: the merged output is fixed at construction.
        // `Produces(CapsSet::one(...))` is the native shape; the
        // solver fixates it identically to the pre-migration
        // `output_caps().fixate()` call.
        let out = nv12(1280, 720);
        let mux = InterleaveMux::new(2, out.clone());
        let c = mux.caps_constraint_for_output().unwrap();
        match c {
            CapsConstraint::Produces(set) => {
                assert_eq!(set.alternatives(), &[out]);
            }
            other => panic!("expected Produces, got {other:?}"),
        }
    }

    // the error `run` returns and the lines it logs on the category of `M`
    #[cfg(feature = "std")]
    fn logged_failure<M, T>(
        run: impl FnOnce() -> Result<T, G2gError>,
    ) -> (Option<G2gError>, Vec<alloc::string::String>) {
        use g2g_core::log::{self, RingSink};
        // every sink sees every test's records, so two failures logged at once mix
        static ONE_FAILURE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _serial = ONE_FAILURE_AT_A_TIME
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ring = RingSink::new(64);
        let sink = log::add_sink(alloc::boxed::Box::new(ring.clone()));
        let result = run();
        log::remove_sink(sink);
        let category = g2g_core::log::short_type_name::<M>();
        let lines = ring
            .drain()
            .into_iter()
            .filter(|record| record.category == category)
            .map(|record| record.message)
            .collect();
        (result.err(), lines)
    }

    // the refusal log lines for `caps`, configured onto a fresh two-pad `M`
    #[cfg(feature = "std")]
    fn refusal_lines<M: MultiInputElement>(mut mux: M, caps: &Caps) -> Vec<alloc::string::String> {
        let (error, lines) = logged_failure::<M, _>(|| mux.configure_pipeline(1, caps));
        assert_eq!(error, Some(G2gError::CapsMismatch));
        lines
    }

    #[cfg(feature = "std")]
    #[derive(Default)]
    struct CollectSink(Vec<u8>);

    #[cfg(feature = "std")]
    impl OutputSink for CollectSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
            if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
                if let Some(bytes) = frame.domain.as_system_slice() {
                    self.0.extend_from_slice(bytes);
                }
            }
            core::task::Poll::Ready(Ok(g2g_core::PushOutcome::Accepted))
        }
    }

    #[cfg(feature = "std")]
    fn system_frame(bytes: &[u8]) -> PipelinePacket {
        use g2g_core::memory::SystemSlice;
        use g2g_core::{FrameTiming, MemoryDomain};
        PipelinePacket::DataFrame(Frame::new(
            MemoryDomain::System(SystemSlice::from_boxed(bytes.into())),
            FrameTiming::default(),
            0,
        ))
    }

    #[cfg(feature = "std")]
    fn compressed_video(codec: g2g_core::VideoCodec) -> Caps {
        Caps::CompressedVideo {
            codec,
            width: Dim::Fixed(16),
            height: Dim::Fixed(16),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    #[cfg(feature = "std")]
    fn stereo(format: AudioFormat) -> Caps {
        Caps::Audio {
            format,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    // the error and log lines of a one-pad `M` fed `access_unit` on caps `caps`, then Eos
    #[cfg(feature = "std")]
    fn end_of_stream_failure<M: MultiInputElement>(
        mut mux: M,
        caps: &Caps,
        access_unit: &[u8],
    ) -> (Option<G2gError>, Vec<alloc::string::String>) {
        mux.configure_pipeline(0, caps)
            .expect("the pad takes its caps");
        let mut sink = CollectSink::default();
        logged_failure::<M, _>(|| {
            g2g_core::runtime::block_on(async {
                mux.process(0, system_frame(access_unit), &mut sink).await?;
                mux.process(0, PipelinePacket::Eos, &mut sink).await
            })
        })
    }

    #[cfg(feature = "std")]
    #[test]
    fn every_fan_in_container_muxer_names_the_caps_it_refuses() {
        let mut raw = nv12(16, 16);
        if let Caps::RawVideo { format, .. } = &mut raw {
            *format = RawVideoFormat::RgbaF16;
        }
        let expected = vec![alloc::format!("cannot carry {}", raw.to_gst_string())];
        assert_eq!(
            refusal_lines(crate::mp4muxn::Mp4MuxN::new(2), &raw),
            expected
        );
        assert_eq!(
            refusal_lines(crate::mkvmuxn::MkvMuxN::new(2), &raw),
            expected
        );
        assert_eq!(refusal_lines(crate::tsmuxn::TsMux::new(2), &raw), expected);
        assert_eq!(
            refusal_lines(crate::flvmuxn::FlvMuxN::new(2), &raw),
            expected
        );
        assert_eq!(
            refusal_lines(crate::oggmuxn::OggMuxN::new(2), &raw),
            expected
        );
        assert_eq!(
            refusal_lines(crate::avimux::AviMuxN::new(2), &raw),
            expected
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_fan_in_muxer_fails_at_eos_on_a_stream_that_never_sent_its_config() {
        use crate::flvmuxn::FlvMuxN;
        use crate::mkvmuxn::MkvMuxN;
        use crate::mp4muxn::Mp4MuxN;
        let video = compressed_video;
        let aac = stereo(AudioFormat::Aac);
        // a non-IDR slice, with no parameter sets ahead of it
        let h264_slice: &[u8] = &[0, 0, 0, 1, 0x41, 0x9A, 0x02];
        // a TRAIL_R slice, with no parameter sets ahead of it
        let h265_slice: &[u8] = &[0, 0, 0, 1, 0x02, 0x01, 0xD0];
        // a temporal delimiter and a frame OBU, with no sequence header
        let av1_frame: &[u8] = &[0x12, 0x00, 0x32, 0x01, 0x00];
        // a raw channel pair element, neither ADTS framed nor a config
        let raw_aac: &[u8] = &[0x21, 0x10, 0x04, 0x60];
        let expected = |config: &str| {
            (
                Some(G2gError::CapsMismatch),
                vec![alloc::format!(
                    "input 0 has no {config} for its track header"
                )],
            )
        };
        assert_eq!(
            end_of_stream_failure(
                FlvMuxN::new(1),
                &video(g2g_core::VideoCodec::H264),
                h264_slice
            ),
            expected("SPS and PPS")
        );
        assert_eq!(
            end_of_stream_failure(FlvMuxN::new(1), &aac, raw_aac),
            expected("ADTS header or leading AudioSpecificConfig")
        );
        assert_eq!(
            end_of_stream_failure(
                Mp4MuxN::new(1),
                &video(g2g_core::VideoCodec::H265),
                h265_slice
            ),
            expected("VPS, SPS and PPS")
        );
        assert_eq!(
            end_of_stream_failure(Mp4MuxN::new(1), &aac, raw_aac),
            expected("ADTS header or leading AudioSpecificConfig")
        );
        assert_eq!(
            end_of_stream_failure(
                MkvMuxN::new(1),
                &video(g2g_core::VideoCodec::Av1),
                av1_frame
            ),
            expected("AV1 sequence header")
        );
        assert_eq!(
            end_of_stream_failure(MkvMuxN::new(1), &aac, raw_aac),
            expected("ADTS header or leading AudioSpecificConfig")
        );
        // an audio packet, its even packet type marking it as no Vorbis header
        let vorbis_audio: &[u8] = &[0x00, 0x12, 0x34];
        assert_eq!(
            end_of_stream_failure(
                crate::oggmuxn::OggMuxN::new(1),
                &stereo(AudioFormat::Vorbis),
                vorbis_audio
            ),
            expected("Vorbis identification and setup headers")
        );
        // a Vorbis identification header with no setup header after it
        let vorbis_ident_only: &[u8] = b"\x01vorbis\x00\x00\x00\x00";
        assert_eq!(
            end_of_stream_failure(
                crate::oggmuxn::OggMuxN::new(1),
                &stereo(AudioFormat::Vorbis),
                vorbis_ident_only
            ),
            expected("Vorbis identification and setup headers")
        );
    }

    // the bytes a two-pad `M` writes from one H.264 IDR while its AAC pad ends with no frames
    #[cfg(feature = "std")]
    fn bytes_beside_an_empty_audio_pad<M: MultiInputElement>(mut mux: M) -> Vec<u8> {
        let idr: &[u8] = &[
            0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1E, 0, 0, 0, 1, 0x68, 0xCE, 0x3C, 0x80, 0, 0, 0, 1,
            0x65, 0x88, 0x84,
        ];
        mux.configure_pipeline(0, &compressed_video(g2g_core::VideoCodec::H264))
            .expect("the video pad takes its caps");
        mux.configure_pipeline(1, &stereo(AudioFormat::Aac))
            .expect("the audio pad takes its caps");
        let mut sink = CollectSink::default();
        g2g_core::runtime::block_on(async {
            mux.process(1, PipelinePacket::Eos, &mut sink).await?;
            mux.process(0, system_frame(idr), &mut sink).await?;
            mux.process(0, PipelinePacket::Eos, &mut sink).await
        })
        .expect("the empty pad has no track to fail");
        sink.0
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_fan_in_muxer_writes_no_track_for_an_input_that_ended_with_no_frames() {
        // the byte after the `FLV` signature and version
        const FLV_HEADER_FLAGS_AT: usize = 4;
        let flv = bytes_beside_an_empty_audio_pad(crate::flvmuxn::FlvMuxN::new(2));
        assert_eq!(
            flv.get(FLV_HEADER_FLAGS_AT),
            Some(&crate::flv::FLV_FLAG_VIDEO)
        );
        let mkv = bytes_beside_an_empty_audio_pad(crate::mkvmuxn::MkvMuxN::new(2));
        let mut demuxer = crate::matroska::MatroskaDemuxer::new();
        demuxer.push_data(&mkv);
        assert_eq!(demuxer.tracks().len(), 1);
        assert_eq!(ogg_streams_beside_an_empty_pad(AudioFormat::Vorbis), 1);
        assert_eq!(ogg_streams_beside_an_empty_pad(AudioFormat::Opus), 1);
    }

    // the logical streams a two-pad OggMuxN writes from one Opus packet while its `empty` pad ends with none
    #[cfg(feature = "std")]
    fn ogg_streams_beside_an_empty_pad(empty: AudioFormat) -> usize {
        // a 20 ms CELT stereo Opus packet
        let opus_packet: &[u8] = &[(31 << 3) | 0x04, 0, 0];
        let mut mux = crate::oggmuxn::OggMuxN::new(2);
        mux.configure_pipeline(0, &stereo(AudioFormat::Opus))
            .expect("the Opus pad takes its caps");
        mux.configure_pipeline(1, &stereo(empty))
            .expect("the empty pad takes its caps");
        let mut sink = CollectSink::default();
        g2g_core::runtime::block_on(async {
            mux.process(1, PipelinePacket::Eos, &mut sink).await?;
            mux.process(0, system_frame(opus_packet), &mut sink).await?;
            mux.process(0, PipelinePacket::Eos, &mut sink).await
        })
        .expect("the empty pad has no logical stream to fail");
        let mut demuxer = crate::ogg::OggDemuxer::new();
        demuxer.push_data(&sink.0);
        demuxer.streams().len()
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_muxer_names_the_stream_it_has_no_room_for() {
        let h264 = Caps::CompressedVideo {
            codec: g2g_core::VideoCodec::H264,
            width: Dim::Fixed(16),
            height: Dim::Fixed(16),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        let expected = |reason: &str| {
            vec![alloc::format!(
                "cannot carry {}: {reason}",
                h264.to_gst_string()
            )]
        };
        let mut flv = crate::flvmuxn::FlvMuxN::new(2);
        flv.configure_pipeline(0, &h264)
            .expect("the first video track");
        assert_eq!(
            refusal_lines(flv, &h264),
            expected("FLV holds one video and one audio track")
        );
        let mut avi = crate::avimux::AviMuxN::new(2);
        avi.configure_pipeline(0, &h264)
            .expect("the first video stream");
        assert_eq!(
            refusal_lines(avi, &h264),
            expected("AVI holds one video stream")
        );
        assert_eq!(
            refusal_lines(crate::mp4muxn::Mp4MuxN::new(2).with_cmaf(true), &h264),
            expected("a CMAF track file holds one stream, fragmented")
        );
    }

    #[test]
    fn an_unknown_opus_channel_count_and_rate_come_from_the_opus_head() {
        let channels = 6;
        let head = crate::opusparse::synth_opus_head(channels, OPUS_RATE_HZ, 0);
        assert_eq!(
            audio_track_params(
                "test",
                AudioFormat::Opus,
                ANY_CHANNELS,
                ANY_SAMPLE_RATE,
                &head
            ),
            Ok(AudioTrackParams {
                channels,
                sample_rate: OPUS_RATE_HZ
            })
        );
    }

    #[test]
    fn stated_caps_win_over_the_config_and_a_stream_stating_neither_fails() {
        let head = crate::opusparse::synth_opus_head(6, OPUS_RATE_HZ, 0);
        let stated = AudioTrackParams {
            channels: 2,
            sample_rate: 24_000,
        };
        assert_eq!(
            audio_track_params(
                "test",
                AudioFormat::Opus,
                stated.channels,
                stated.sample_rate,
                &head
            ),
            Ok(stated)
        );
        assert_eq!(
            audio_track_params("test", AudioFormat::Mp3, 2, ANY_SAMPLE_RATE, &[]),
            Err(G2gError::CapsMismatch)
        );
    }
}
