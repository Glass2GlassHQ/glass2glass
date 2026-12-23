// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::frame::FrameTiming;
use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::VideoCodec;

use crate::mpeg2video::Mpeg2TimestampSynth;
use crate::mpegts::PES_CLOCK_HZ;
use crate::poc::AccessUnitPoc;

#[derive(Debug, Default)]
pub(crate) struct ElementaryStreamPts {
    synth: VideoPtsSynth,
    started: bool,
    latest_pts_90khz: Option<u64>,
    // of the unit shown at `latest_pts_90khz`
    latest_fields: u64,
    source_timed: bool,
    // half 90 kHz ticks, so a field of any frame period is a whole number
    elapsed_180khz: u64,
    undeclared_reorder: UndeclaredReorder,
    packed_vops: crate::mpeg4videoparse::PackedVops,
}

// a byte source stamps every chunk 0
pub(crate) fn source_pts(pts_ns: u64) -> Option<u64> {
    Some(pts_ns).filter(|pts| *pts != 0 && *pts != FrameTiming::PTS_NONE)
}

impl ElementaryStreamPts {
    pub(crate) fn split_packed_input(
        &mut self,
        codec: VideoCodec,
        input: &[u8],
        pts_ns: u64,
    ) -> Option<crate::mpeg4videoparse::PackedInputSplit> {
        if codec != VideoCodec::Mpeg4Part2 {
            return None;
        }
        self.packed_vops.observe_layer_header(input);
        self.packed_vops.split(input, source_pts(pts_ns)?)
    }

    // once a source has stamped a unit above 0, a stamp of 0 is a time too
    pub(crate) fn source_pts(&self, timing: &FrameTiming) -> Option<u64> {
        if self.source_timed {
            timing.pts()
        } else {
            source_pts(timing.pts_ns)
        }
    }

    // An unstamped first unit opens the timeline at 0, as gst's baseparse does.
    pub(crate) fn stamp(
        &mut self,
        codec: VideoCodec,
        au: &[u8],
        source_pts_ns: Option<u64>,
    ) -> u64 {
        self.source_timed |= source_pts_ns.is_some();
        let mut pts_90khz = source_pts_ns.map(|ns| ns_to_ticks(ns, PES_CLOCK_HZ));
        if !self.started {
            self.started = true;
            if pts_90khz.is_none() {
                pts_90khz = Some(first_display_offset_90khz(codec, au));
            }
        } else if pts_90khz.is_none() && resets_picture_order_count(codec, au) {
            // every picture after an IDR in coded order is shown after it
            pts_90khz = self
                .latest_pts_90khz
                .zip(self.synth.period_90)
                .map(|(latest, period)| {
                    latest.saturating_add(period.saturating_mul(self.latest_fields) / 2)
                });
        }
        let mut dts_90khz = None;
        self.synth.stamp(codec, au, &mut pts_90khz, &mut dts_90khz);
        if let Some(pts) = pts_90khz.filter(|pts| self.latest_pts_90khz.is_none_or(|l| *pts >= l)) {
            self.latest_pts_90khz = Some(pts);
            self.latest_fields = self.synth.latest_unit_fields();
        }
        source_pts_ns
            .or(pts_90khz.map(|ticks| ticks_to_ns(ticks, PES_CLOCK_HZ)))
            .unwrap_or(FrameTiming::PTS_NONE)
    }

    // the decode time of the unit `stamp` just gave `timing.pts_ns`, `None` for one that decodes before the stream's zero
    pub(crate) fn decode_time(&mut self, timing: &FrameTiming) -> Option<u64> {
        if let Some(source_dts_ns) = timing.dts() {
            self.source_timed = true;
            return Some(source_dts_ns);
        }
        let period = self.synth.period_90?;
        let decoded_90khz = self.elapsed_180khz / 2;
        self.elapsed_180khz = self
            .elapsed_180khz
            .saturating_add(period.saturating_mul(self.synth.latest_unit_fields()));
        let reorder_depth = self.synth.reorder_depth?;
        if reorder_depth.most_frames() == 0 || self.source_timed {
            return None;
        }
        let pts_ns = timing.pts()?;
        let dts_90khz = match reorder_depth {
            ReorderDepth::Declared(frames) => {
                decoded_90khz.checked_sub(period.saturating_mul(u64::from(frames)))
            }
            ReorderDepth::AtMost(frames) => self.undeclared_reorder.decode_time_90khz(
                decoded_90khz,
                ns_to_ticks(pts_ns, PES_CLOCK_HZ),
                period,
                u64::from(frames),
            ),
        };
        dts_90khz
            .map(|ticks| ticks_to_ns(ticks, PES_CLOCK_HZ))
            .filter(|&dts_ns| dts_ns <= pts_ns)
    }

    // half a frame period for a unit that is an H.264 field, `None` for a frame
    pub(crate) fn field_duration_ns(&self) -> Option<u64> {
        let period = self.synth.period_90?;
        (self.synth.latest_unit_fields() == 1)
            .then(|| ticks_to_ns(period, PES_CLOCK_HZ * FIELDS_PER_FRAME as u32))
    }
}

pub(crate) const FIELDS_PER_FRAME: u64 = 2;
const HALF_TICKS: u64 = 2;

// how many frames a picture may be decoded ahead of ones shown before it
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReorderDepth {
    Declared(u8),
    // an H.264 SPS without the declaration only bounds it by the size of the picture buffer
    AtMost(u8),
}

impl ReorderDepth {
    pub(crate) fn most_frames(self) -> u8 {
        match self {
            Self::Declared(frames) | Self::AtMost(frames) => frames,
        }
    }
}

pub(crate) fn reorder_depth(codec: VideoCodec, nals: &[&[u8]]) -> Option<ReorderDepth> {
    let sps = sps_geometry(codec, nals)?;
    if let Some(frames) = sps.declared_reorder_frames {
        return Some(ReorderDepth::Declared(frames));
    }
    if codec != VideoCodec::H264 {
        return None;
    }
    let nals: Vec<Vec<u8>> = nals.iter().map(|nal| nal.to_vec()).collect();
    let access_unit = crate::annexb::prepend_param_sets(&[], &nals, codec);
    crate::h264parse::sps_reorder_frames(&access_unit).map(ReorderDepth::AtMost)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum OpeningOrder {
    #[default]
    Unknown,
    AsDecoded,
    Reordered,
}

// Measures the reorder depth from the units themselves, as libavformat does.
#[derive(Debug, Default)]
struct UndeclaredReorder {
    opening: OpeningOrder,
    // the furthest a unit's place in decode order was behind its pts
    lateness_90khz: u64,
    latest_dts_90khz: u64,
}

impl UndeclaredReorder {
    fn decode_time_90khz(
        &mut self,
        decoded_90khz: u64,
        pts_90khz: u64,
        period: u64,
        most_frames: u64,
    ) -> Option<u64> {
        self.lateness_90khz = self
            .lateness_90khz
            .max(decoded_90khz.saturating_sub(pts_90khz));
        if self.opening == OpeningOrder::Unknown && decoded_90khz >= period {
            self.opening = if pts_90khz > decoded_90khz.saturating_add(period / 2) {
                OpeningOrder::Reordered
            } else {
                OpeningOrder::AsDecoded
            };
        }
        let measured_90khz = period.saturating_mul(frames_to_measure_reorder(most_frames));
        let measuring = match self.opening {
            OpeningOrder::Unknown => true,
            OpeningOrder::AsDecoded => false,
            OpeningOrder::Reordered => decoded_90khz < measured_90khz,
        };
        if measuring {
            return None;
        }
        self.latest_dts_90khz = decoded_90khz
            .saturating_sub(self.lateness_90khz)
            .max(self.latest_dts_90khz);
        Some(self.latest_dts_90khz)
    }
}

// the first picture shown between two others comes at most a full picture buffer after the later one
pub(crate) fn frames_to_measure_reorder(most_frames: u64) -> u64 {
    most_frames + 1
}

// A muxer stamps video at least every 700 ms (13818-1 2.7.4), far fewer units than this at any frame rate.
const MAX_UNITS_BEFORE_FIRST_STAMP: usize = 64;

// The units ahead of a stream's first stamp wait for it, so they are back-filled from it as ffmpeg does instead of opening the timeline at 0.
#[derive(Debug)]
pub(crate) struct LeadingUnits<U> {
    held: Vec<U>,
    stamp_seen: bool,
}

impl<U> Default for LeadingUnits<U> {
    fn default() -> Self {
        Self {
            held: Vec::new(),
            stamp_seen: false,
        }
    }
}

impl<U> LeadingUnits<U> {
    // `backfill` gets the held units and the first stamped one after them
    pub(crate) fn pass(
        &mut self,
        unit: U,
        stamped: bool,
        backfill: impl FnOnce(&mut [U], &U),
    ) -> Vec<U> {
        if self.stamp_seen {
            return Vec::from([unit]);
        }
        if !stamped {
            self.held.push(unit);
            if self.held.len() < MAX_UNITS_BEFORE_FIRST_STAMP {
                return Vec::new();
            }
            self.stamp_seen = true;
            return core::mem::take(&mut self.held);
        }
        self.stamp_seen = true;
        backfill(&mut self.held, &unit);
        let mut released = core::mem::take(&mut self.held);
        released.push(unit);
        released
    }

    // end of stream: a stream that never showed a stamp keeps its units unstamped
    pub(crate) fn release(&mut self) -> Vec<U> {
        core::mem::take(&mut self.held)
    }
}

// Far from both ends of the range, so a provisional run neither saturates nor overflows.
const PROVISIONAL_ANCHOR_90KHZ: u64 = 1 << 62;

// The pts of the `leading` units ahead of a stream's first stamped unit. A fresh
// synthesis anchored provisionally on the first leading unit also places the
// stamped one, and its distance from the real stamp moves the others onto the
// stream's timeline. `stamp` runs that fresh synthesis on one unit.
pub(crate) fn backfill_leading_pts_90khz(
    leading: &[&[u8]],
    first_stamped: &[u8],
    first_stamp_90khz: u64,
    mut stamp: impl FnMut(&[u8], &mut Option<u64>),
) -> Vec<Option<u64>> {
    let provisional: Vec<Option<u64>> = leading
        .iter()
        .enumerate()
        .map(|(index, au)| {
            let mut pts = (index == 0).then_some(PROVISIONAL_ANCHOR_90KHZ);
            stamp(au, &mut pts);
            pts
        })
        .collect();
    let mut placed = None;
    stamp(first_stamped, &mut placed);
    let Some(placed) = placed else {
        return alloc::vec![None; leading.len()];
    };
    provisional
        .into_iter()
        .map(|pts| pts?.checked_add(first_stamp_90khz)?.checked_sub(placed))
        .collect()
}

pub(crate) fn backfill_leading_pts_of_codec_90khz(
    codec: VideoCodec,
    leading: &[&[u8]],
    first_stamped: &[u8],
    first_stamp_90khz: u64,
) -> Vec<Option<u64>> {
    let mut synth = VideoPtsSynth::default();
    backfill_leading_pts_90khz(leading, first_stamped, first_stamp_90khz, |au, pts| {
        synth.stamp(codec, au, pts, &mut None)
    })
}

fn resets_picture_order_count(codec: VideoCodec, au: &[u8]) -> bool {
    const H264_NAL_IDR: u8 = 5;
    const H265_NAL_IDR_N_LP: u8 = 20;
    crate::annexb::nal_units_any(au).any(|nal| match codec {
        VideoCodec::H264 => nal
            .first()
            .is_some_and(|header| header & 0x1F == H264_NAL_IDR),
        VideoCodec::H265 => nal.first().is_some_and(|header| {
            (crate::poc::H265_NAL_BLA_W_LP..=H265_NAL_IDR_N_LP).contains(&((header >> 1) & 0x3F))
        }),
        VideoCodec::H266 => crate::annexb::h266_nal_type(nal).is_some_and(|nal_type| {
            (crate::h266parse::IDR_W_RADL..=crate::h266parse::IDR_N_LP).contains(&nal_type)
        }),
        _ => false,
    })
}

fn first_display_offset_90khz(codec: VideoCodec, au: &[u8]) -> u64 {
    match codec {
        VideoCodec::Mpeg2 => mpeg2_first_display_offset_90khz(au),
        VideoCodec::H266 => h266_first_display_offset_90khz(au),
        _ => 0,
    }
}

// An H.266 IDR codes its picture order count, and the leading pictures shown before it count up from 0.
fn h266_first_display_offset_90khz(au: &[u8]) -> u64 {
    use crate::nalparse::NalCodec;
    let Some(sps) = crate::h266parse::H266Codec::extract_sps_info(au) else {
        return 0;
    };
    let (Some(period), Some(poc_params)) = (sps.framerate.and_then(frame_period_90khz), sps.poc)
    else {
        return 0;
    };
    let mut poc = AccessUnitPoc::default();
    poc.set_sps(poc_params);
    poc.push_access_unit(VideoCodec::H266, au)
        .and_then(|count| u64::try_from(count).ok())
        .map_or(0, |count| period.saturating_mul(count))
}

// An MPEG-2 picture coded ahead of the ones it follows on screen sits its temporal reference in frames after 0.
fn mpeg2_first_display_offset_90khz(au: &[u8]) -> u64 {
    let period = crate::mpeg2video::parse_sequence_header(au)
        .and_then(|sequence| frame_period_90khz(sequence.framerate_q16));
    let temporal_reference = crate::mpeg2video::picture_temporal_reference(au);
    match (period, temporal_reference) {
        (Some(period), Some((_, temporal_reference))) => {
            period.saturating_mul(u64::from(temporal_reference))
        }
        _ => 0,
    }
}

/// Per-frame video PTS synthesis for one elementary stream. A transport
/// stream need only carry a PES timestamp every 700 ms, so a conforming mux may
/// leave most access units unstamped, and forwarding those unstamped lands them
/// all at 0: a pacing sink plays that as a burst then a freeze.
///
/// An unstamped unit gets `last + frame_period`, half of it after a field, when the stream presents
/// pictures in the order it codes them, which an SPS proves (H.264 POC type 2,
/// H.265 `sps_max_num_reorder_pics` 0). Every real stamp re-anchors, so a period
/// that is slightly off never drifts past one stamping interval.
///
/// A stream that may reorder takes the display order from the picture order
/// count instead, and MPEG-2 from the picture header's
/// `temporal_reference`. Both anchor on the real stamps the same way.
#[derive(Debug, Default)]
pub(crate) struct VideoPtsSynth {
    /// Whether the SPS proved coded order is display order. `None` until one
    /// parses; the per-unit period path runs only on `Some(true)`.
    presents_in_decode_order: Option<bool>,
    reorder_depth: Option<ReorderDepth>,
    /// Frame period in 90 kHz ticks.
    period_90: Option<u64>,
    /// Whether `period_90` came from the SPS VUI timing info. A measured period
    /// keeps being refined; a declared one is not overridden.
    period_from_sps: bool,
    /// The last PTS this stream carried, real or synthesized, in half 90 kHz
    /// ticks so a field of any frame period is a whole number.
    last_pts_180: Option<u64>,
    /// Fields coded since `last_pts_180` was set, two per frame, so a unit that
    /// could not be stamped still costs its display slot.
    fields_since_last_pts: u64,
    /// The last real PES stamp, and the fields coded since, for measuring the
    /// period from the two nearest real stamps when the SPS declares none.
    last_real_pts_90: Option<u64>,
    fields_since_last_real: u64,
    /// Picture order count per access unit, for a stream that may reorder.
    poc: AccessUnitPoc,
    /// Where those counts sit on the presentation timeline.
    reorder: ReorderPts,
    /// MPEG-2 display-order synthesis, shared with the program-stream demuxer.
    mpeg2: Mpeg2TimestampSynth,
}

impl VideoPtsSynth {
    fn latest_unit_fields(&self) -> u64 {
        if self.poc.latest_unit_is_field() {
            1
        } else {
            FIELDS_PER_FRAME
        }
    }

    /// Stamp one access unit, filling `pts_90khz` (and, for MPEG-2, `dts_90khz`)
    /// in place when it is unstamped and this stream qualifies. On the
    /// coded-order path the decode timestamp equals the presentation one and
    /// needs no synthesis (the element falls back to the PTS for a missing DTS).
    pub(crate) fn stamp(
        &mut self,
        codec: VideoCodec,
        au: &[u8],
        pts_90khz: &mut Option<u64>,
        dts_90khz: &mut Option<u64>,
    ) {
        if codec == VideoCodec::Mpeg2 {
            self.stamp_mpeg2(au, pts_90khz, dts_90khz);
            return;
        }
        let previous_unit_fields = self.latest_unit_fields();
        self.fields_since_last_pts = self
            .fields_since_last_pts
            .saturating_add(previous_unit_fields);
        self.fields_since_last_real = self
            .fields_since_last_real
            .saturating_add(previous_unit_fields);
        match codec {
            VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H266 => self.read_sps(codec, au),
            _ => self.read_sequence_header(codec, au),
        }
        if self.presents_in_decode_order == Some(false) {
            self.stamp_by_poc(codec, au, pts_90khz);
            return;
        }
        if codec == VideoCodec::H264 {
            self.poc.push_access_unit(codec, au);
        }

        if let Some(real) = *pts_90khz {
            self.measure_period(real);
            self.last_pts_180 = Some(real.saturating_mul(HALF_TICKS));
            self.fields_since_last_pts = 0;
            return;
        }
        if self.presents_in_decode_order != Some(true) {
            return;
        }
        let (Some(last), Some(period)) = (self.last_pts_180, self.period_90) else {
            return;
        };
        let synthesized = last.saturating_add(period.saturating_mul(self.fields_since_last_pts));
        *pts_90khz = Some(synthesized / HALF_TICKS);
        self.last_pts_180 = Some(synthesized);
        self.fields_since_last_pts = 0;
    }

    /// Take the frame period from the span between this real stamp and the
    /// previous one, divided by the frames in between. Only for a stream whose
    /// SPS declared no timing info; a backwards or repeated stamp yields nothing.
    fn measure_period(&mut self, real: u64) {
        if !self.period_from_sps {
            if let Some(previous) = self.last_real_pts_90 {
                let span = real.saturating_sub(previous);
                if let Some(measured) = span
                    .saturating_mul(FIELDS_PER_FRAME)
                    .checked_div(self.fields_since_last_real)
                    .filter(|period| *period > 0)
                {
                    self.period_90 = Some(measured);
                }
            }
        }
        self.last_real_pts_90 = Some(real);
        self.fields_since_last_real = 0;
    }

    /// Re-read the SPS this access unit carries, if any. Every unit is scanned,
    /// since parameter sets travel in band and may change mid-stream.
    fn read_sps(&mut self, codec: VideoCodec, au: &[u8]) {
        let nals: Vec<&[u8]> = crate::annexb::nal_units_any(au).collect();
        let Some(info) = sps_geometry(codec, &nals) else {
            return;
        };
        self.reorder_depth = reorder_depth(codec, &nals);
        self.presents_in_decode_order = Some(info.presents_in_decode_order);
        if let Some(poc) = info.poc {
            self.poc.set_sps(poc);
        }
        let Some(period) = info.framerate.and_then(frame_period_90khz) else {
            return;
        };
        self.period_90 = Some(period);
        self.period_from_sps = true;
    }

    fn read_sequence_header(&mut self, codec: VideoCodec, au: &[u8]) {
        use crate::startcodeparse::StartCodeCodec;
        let geometry = match codec {
            VideoCodec::Mpeg4Part2 => crate::mpeg4videoparse::Mpeg4VideoCodec::geometry(au),
            VideoCodec::Vc1 => crate::vc1parse::Vc1Codec::geometry(au),
            _ => return,
        };
        // these headers do not say whether the stream codes B pictures
        self.presents_in_decode_order = Some(true);
        let Some(period) = geometry
            .and_then(|geometry| geometry.framerate)
            .and_then(frame_period_90khz)
        else {
            return;
        };
        self.period_90 = Some(period);
        self.period_from_sps = true;
    }

    /// Stamp an access unit of a stream that may reorder, by its picture order
    /// count. A real stamp re-anchors the timeline (and, with a second one,
    /// measures how many ticks a count unit spans); an unstamped unit lands at
    /// its own distance from that anchor, which is behind it for a picture the
    /// stream coded ahead of its display slot.
    ///
    /// The first stamp alone carries the timeline when the SPS declares the
    /// frame period: the count step per frame follows from the codec,
    /// so the slope is known before a second stamp measures it.
    fn stamp_by_poc(&mut self, codec: VideoCodec, au: &[u8], pts_90khz: &mut Option<u64>) {
        let Some(poc) = self.poc.push_access_unit(codec, au).map(i64::from) else {
            return;
        };
        let declared_period = self.period_90.filter(|_| self.period_from_sps);
        if let Some(real) = *pts_90khz {
            self.reorder.anchor(poc, real, declared_period, codec);
        }
        let frame_coded_h264 = codec == VideoCodec::H264 && self.poc.frame_mbs_only() == Some(true);
        if frame_coded_h264 {
            self.reorder.refine_h264_step_from_parity(poc);
        }
        if pts_90khz.is_none() {
            *pts_90khz = self.reorder.synthesize(poc);
        }
    }

    /// Stamp an MPEG-2 access unit from its picture header, on the frame period
    /// the sequence header in effect declares.
    fn stamp_mpeg2(&mut self, au: &[u8], pts_90khz: &mut Option<u64>, dts_90khz: &mut Option<u64>) {
        if let Some(period) = crate::mpeg2video::parse_sequence_header(au)
            .and_then(|seq| frame_period_90khz(seq.framerate_q16))
        {
            self.period_90 = Some(period);
        }
        let Some(period) = self.period_90 else {
            return;
        };
        self.mpeg2.stamp(au, pts_90khz, dts_90khz, period);
    }
}

pub(crate) fn sps_geometry(
    codec: VideoCodec,
    nals: &[&[u8]],
) -> Option<crate::nalparse::SpsGeometry> {
    use crate::nalparse::NalCodec;
    match codec {
        VideoCodec::H264 => crate::h264parse::H264Codec::sps_info(nals),
        VideoCodec::H265 => crate::h265parse::H265Codec::sps_info(nals),
        VideoCodec::H266 => crate::h266parse::H266Codec::sps_info(nals),
        _ => None,
    }
}

/// Largest picture-order-count step per coded frame [`ReorderPts`] will snap a
/// declared frame period onto: H.265 counts pictures (1), H.264 counts fields
/// (2, or 4 across a field pair). A measurement implying more than that is a
/// count this synthesis cannot read as a frame grid, so the measured ratio
/// stands instead.
const MAX_POC_STEP_PER_FRAME: u64 = 4;

/// Picture order counts one coded frame advances in H.265, which counts pictures.
const H265_POC_STEP_PER_FRAME: u64 = 1;
/// The same for H.264, which counts fields: a frame-coded picture advances both,
/// and a field-coded stream codes one access unit per field, half a period apart.
const H264_POC_STEP_PER_FRAME: u64 = 2;
/// The H.264 step when the encoder counts pictures instead of fields, which an
/// odd count in a frame-coded stream proves.
const H264_PICTURE_COUNTING_POC_STEP: u64 = 1;

/// Where a reordering stream's picture order counts sit on the presentation
/// timeline. Presentation time is linear in the count, so two real PES
/// stamps fix the line exactly, whatever reorder depth the stream codes at: the
/// later of the two anchors it and the pair measures its slope.
///
/// One stamp is enough when the SPS declares the frame period: the
/// codec's count step per frame turns that period into a provisional slope, and
/// the second stamp replaces it with the measured one.
#[derive(Debug, Default)]
struct ReorderPts {
    /// The last real stamp and the count it named.
    anchor: Option<(i64, u64)>,
    /// Ticks per count, as the exact ratio `(ticks, counts)`.
    scale: Option<(u64, u64)>,
    /// Whether `scale` is the declared period over an assumed count step rather
    /// than a span measured between two stamps.
    scale_is_provisional: bool,
}

impl ReorderPts {
    /// Take a real stamp: re-anchor on it, and measure the slope against the
    /// previous anchor. A declared frame period replaces the measured slope
    /// when it divides into it a whole number of counts per frame, so the grid
    /// follows the rate the stream declares rather than a rounded span. The
    /// first stamp has nothing to measure against, so a declared period stands
    /// in over the codec's count step until the second one arrives.
    fn anchor(
        &mut self,
        poc: i64,
        pts_90khz: u64,
        declared_period_90: Option<u64>,
        codec: VideoCodec,
    ) {
        match self.anchor {
            Some((previous_poc, previous_pts)) => {
                let counts = poc.abs_diff(previous_poc);
                let ticks = pts_90khz.abs_diff(previous_pts);
                if counts > 0 && ticks > 0 {
                    self.scale = Some(snap_to_declared_period(ticks, counts, declared_period_90));
                    self.scale_is_provisional = false;
                }
            }
            None => {
                if let Some(period) = declared_period_90 {
                    self.scale = Some((period, poc_step_per_frame(codec)));
                    self.scale_is_provisional = true;
                }
            }
        }
        self.anchor = Some((poc, pts_90khz));
    }

    /// An H.264 encoder may step the order count once per frame rather than once
    /// per field. Every count of a frame-coded stream is then even under the
    /// field step, so the first odd count proves the step is one. A measured
    /// slope already spans whatever the stream does, so only a provisional one
    /// is rewritten.
    fn refine_h264_step_from_parity(&mut self, poc: i64) {
        if !self.scale_is_provisional || poc % 2 == 0 {
            return;
        }
        if let Some((ticks, _)) = self.scale {
            self.scale = Some((ticks, H264_PICTURE_COUNTING_POC_STEP));
        }
    }

    /// The presentation time of an unstamped unit whose count is `poc`, once an
    /// anchor and a slope are both known.
    fn synthesize(&self, poc: i64) -> Option<u64> {
        let (anchor_poc, anchor_pts) = self.anchor?;
        let (ticks, counts) = self.scale?;
        let distance = poc - anchor_poc;
        let offset = distance.unsigned_abs().checked_mul(ticks)? / counts;
        Some(if distance >= 0 {
            anchor_pts.saturating_add(offset)
        } else {
            anchor_pts.saturating_sub(offset)
        })
    }
}

/// How many picture order counts one coded frame of `codec` advances.
fn poc_step_per_frame(codec: VideoCodec) -> u64 {
    match codec {
        VideoCodec::H265 | VideoCodec::H266 => H265_POC_STEP_PER_FRAME,
        _ => H264_POC_STEP_PER_FRAME,
    }
}

/// Express a measured `ticks` per `counts` slope as the declared frame period
/// over a whole count step per frame, when the measurement implies a plausible
/// one. Otherwise the measurement stands.
fn snap_to_declared_period(ticks: u64, counts: u64, declared_period_90: Option<u64>) -> (u64, u64) {
    let Some(period) = declared_period_90 else {
        return (ticks, counts);
    };
    let step = (period.saturating_mul(counts).saturating_add(ticks / 2)) / ticks;
    if (1..=MAX_POC_STEP_PER_FRAME).contains(&step) {
        (period, step)
    } else {
        (ticks, counts)
    }
}

/// The frame period in 90 kHz units for a Q16 fixed-point frame rate, rounded
/// to the nearest tick. `None` for a rate of zero, or one so high the period
/// rounds away.
pub(crate) fn frame_period_90khz(framerate_q16: u32) -> Option<u64> {
    let q16 = u64::from(framerate_q16);
    if q16 == 0 {
        return None;
    }
    Some(((90_000u64 << 16) + q16 / 2) / q16).filter(|period| *period > 0)
}
