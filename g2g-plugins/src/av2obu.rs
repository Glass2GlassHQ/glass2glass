// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::{Colorimetry, G2gError, VideoCodec};

use crate::annexb::BitReader;
use crate::av1parse::{read_leb128, read_uvlc};

pub(crate) const SEQUENCE_HEADER: u8 = 1;
pub(crate) const TEMPORAL_DELIMITER: u8 = 2;
pub(crate) const CLOSED_LOOP_KEY: u8 = 4;
pub(crate) const CONTENT_INTERPRETATION: u8 = 24;
const OPEN_LOOP_KEY: u8 = 5;
const LEADING_TILE_GROUP: u8 = 6;
const REGULAR_TILE_GROUP: u8 = 7;
const SWITCH: u8 = 10;
const LEADING_SHOW_EXISTING_FRAME: u8 = 11;
const REGULAR_SHOW_EXISTING_FRAME: u8 = 12;
const LEADING_TIP: u8 = 13;
const REGULAR_TIP: u8 = 14;
const RANDOM_ACCESS_SWITCH: u8 = 21;

pub(crate) const TEMPORAL_DELIMITER_UNIT: [u8; 2] = [1, TEMPORAL_DELIMITER << 2];

#[derive(Debug, Clone, Copy)]
pub(crate) struct Obu<'a> {
    pub(crate) obu_type: u8,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) payload: &'a [u8],
}

impl Obu<'_> {
    pub(crate) fn is_keyframe(&self) -> bool {
        matches!(self.obu_type, CLOSED_LOOP_KEY | OPEN_LOOP_KEY)
    }

    pub(crate) fn has_frame_header(&self) -> bool {
        matches!(
            self.obu_type,
            CLOSED_LOOP_KEY..=REGULAR_TILE_GROUP
                | SWITCH..=REGULAR_TIP
                | RANDOM_ACCESS_SWITCH
        )
    }
}

// None when the size runs past the end or the OBU has no header
pub(crate) fn obu_at(stream: &[u8], start: usize) -> Option<Obu<'_>> {
    const EXTENSION_FLAG: u8 = 0x80;
    let mut position = start;
    let length = usize::try_from(read_leb128(stream, &mut position)?).ok()?;
    let end = position.checked_add(length)?;
    let body = stream.get(position..end)?;
    let header = *body.first()?;
    let header_length = if header & EXTENSION_FLAG == 0 { 1 } else { 2 };
    Some(Obu {
        obu_type: (header >> 2) & 0x1F,
        start,
        end,
        payload: body.get(header_length..)?,
    })
}

pub(crate) fn obus(stream: &[u8]) -> Option<Vec<Obu<'_>>> {
    let mut obus = Vec::new();
    let mut position = 0;
    while position < stream.len() {
        let obu = obu_at(stream, position)?;
        position = obu.end;
        obus.push(obu);
    }
    Some(obus)
}

// a raw .obu file opens on a temporal delimiter, then a sequence header that parses whole
pub(crate) fn opens_obu_stream(data: &[u8]) -> bool {
    let Some(sequence_header) = data
        .strip_prefix(TEMPORAL_DELIMITER_UNIT.as_slice())
        .and_then(|rest| obu_at(rest, 0))
    else {
        return false;
    };
    sequence_header.obu_type == SEQUENCE_HEADER
        && SequenceHeader::parse(sequence_header.payload).is_some()
}

// None when the OBU has no colour description
pub(crate) fn content_colorimetry(payload: &[u8]) -> Option<Colorimetry> {
    let mut bits = BitReader::new(payload);
    let _scan_type = bits.read_bits(2)?;
    let has_color_description = bits.read_bit()? == 1;
    if !has_color_description {
        return None;
    }
    // the chroma position, pixel aspect and timing flags, then two reserved bits
    bits.skip_bits(5)?;
    let mut preset = 0;
    while bits.read_bit()? == 1 {
        preset += 1;
    }
    let preset = (preset << 2) | bits.read_bits(2)?;
    // the colour primaries, transfer characteristics and matrix coefficients codepoints
    let [primaries, transfer, matrix] = match preset {
        0 => [
            bits.read_bits(8)? as u8,
            bits.read_bits(8)? as u8,
            bits.read_bits(8)? as u8,
        ],
        1 => [1, 1, 1],
        2 => [9, 16, 9],
        3 => [9, 18, 9],
        4 => [1, 13, 0],
        5 => [1, 13, 5],
        _ => return None,
    };
    let is_full_range = bits.read_bit()? == 1;
    Some(Colorimetry::from_cicp(
        primaries,
        transfer,
        matrix,
        is_full_range,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChromaFormat {
    Yuv420,
    Monochrome,
    Yuv444,
    Yuv422,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SequenceHeader {
    // the size inside the crop window
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) bit_depth: u8,
    pub(crate) chroma_format: ChromaFormat,
    is_reduced_still_picture: bool,
    has_monotonic_output_order: bool,
    order_hint_bits: u32,
    reference_index_bits: u32,
    long_term_id_bits: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PictureOrder {
    order_hint: u32,
    is_shown_at_once: bool,
}

impl SequenceHeader {
    pub(crate) fn parse(payload: &[u8]) -> Option<Self> {
        const LEVEL_4_0: u32 = 4;
        const WARP_DELTA: u32 = 2;
        const DEFAULT_REFERENCE_FRAMES: u32 = 8;

        let mut bits = BitReader::new(payload);
        let _sequence_id = read_uvlc(&mut bits)?;
        let _profile = bits.read_bits(5)?;
        let is_reduced_still_picture = bits.read_bit()? == 1;
        let level = bits.read_bits(5)?;
        if level >= LEVEL_4_0 && !is_reduced_still_picture {
            let _tier = bits.read_bit()?;
        }
        let chroma_format = match read_uvlc(&mut bits)? {
            0 => ChromaFormat::Yuv420,
            1 => ChromaFormat::Monochrome,
            2 => ChromaFormat::Yuv444,
            3 => ChromaFormat::Yuv422,
            _ => return None,
        };
        let has_chroma = chroma_format != ChromaFormat::Monochrome;
        let bit_depth = match read_uvlc(&mut bits)? {
            0 => 10,
            1 => 8,
            2 => 12,
            _ => return None,
        };
        let mut highest_temporal_layer = 0;
        let mut highest_embedded_layer = 0;
        let has_monotonic_output_order = is_reduced_still_picture || {
            let _layer_configuration_id = bits.read_bits(3)?;
            let _is_still_picture = bits.read_bit()?;
            highest_temporal_layer = bits.read_bits(2)?;
            highest_embedded_layer = bits.read_bits(3)?;
            if highest_embedded_layer > 0 {
                bits.read_bits(highest_embedded_layer.ilog2() + 1)?;
            }
            bits.read_bit()? == 1
        };

        let width_bits = bits.read_bits(4)? + 1;
        let height_bits = bits.read_bits(4)? + 1;
        let most_width = bits.read_bits(width_bits)? + 1;
        let most_height = bits.read_bits(height_bits)? + 1;
        let has_crop_window = bits.read_bit()? == 1;
        let [left, right, top, bottom] = if has_crop_window {
            [(); 4].map(|_| read_uvlc(&mut bits))
        } else {
            [Some(0); 4]
        };
        // the crop offsets count luma samples
        let cropped = |size: u32, start: Option<u32>, end: Option<u32>| {
            size.checked_sub(start?.checked_add(end?)?)
                .filter(|&size| size > 0)
        };
        let width = cropped(most_width, left, right)?;
        let height = cropped(most_height, top, bottom)?;
        if is_reduced_still_picture {
            return Some(Self {
                width,
                height,
                bit_depth,
                chroma_format,
                is_reduced_still_picture,
                has_monotonic_output_order,
                order_hint_bits: 0,
                reference_index_bits: 1,
                long_term_id_bits: 0,
            });
        }

        let has_display_delay = bits.read_bit()? == 1;
        if has_display_delay {
            bits.read_bits(4)?;
        }
        let has_decoder_model = bits.read_bit()? == 1;
        if has_decoder_model {
            let _units_in_decoding_tick = bits.read_bits(32)?;
            let has_buffer_delays = bits.read_bit()? == 1;
            if has_buffer_delays {
                read_uvlc(&mut bits)?;
                read_uvlc(&mut bits)?;
                let _is_low_delay = bits.read_bit()?;
            }
        }
        skip_layer_dependencies(&mut bits, highest_temporal_layer, highest_embedded_layer)?;

        let is_superblock_256 = bits.read_bit()? == 1;
        if !is_superblock_256 {
            let _is_superblock_128 = bits.read_bit()?;
        }
        if has_chroma {
            let has_separate_chroma_partitions = bits.read_bit()? == 1;
            if has_separate_chroma_partitions {
                bits.read_bit()?;
            }
        }
        let has_extended_partitions = bits.read_bit()? == 1;
        if has_extended_partitions {
            bits.read_bit()?;
        }
        let has_partition_aspect_limit = bits.read_bit()? == 1;
        if has_partition_aspect_limit {
            bits.read_bit()?;
        }

        let has_sixteen_segments = bits.read_bit()? == 1;
        let has_segmentation = bits.read_bit()? == 1;
        if has_segmentation {
            let _is_adaptive = bits.read_bit()?;
            skip_segments(&mut bits, if has_sixteen_segments { 16 } else { 8 })?;
        }

        // intra_dip, intra_edge_filter, mrls, cfl, then cfl_ds_filter_index, then mhccp and ibp
        bits.skip_bits(4)?;
        if has_chroma {
            bits.skip_bits(2)?;
        }
        bits.skip_bits(2)?;

        let mut motion_modes = 0;
        for mode in 0..4 {
            motion_modes |= bits.read_bit()? << mode;
        }
        if motion_modes != 0 {
            let _frame_motion_modes_present = bits.read_bit()?;
        }
        if motion_modes & (1 << WARP_DELTA) != 0 {
            let _has_six_parameter_warp = bits.read_bit()?;
        }
        let _has_masked_compound = bits.read_bit()?;
        let has_reference_motion_vectors = bits.read_bit()? == 1;
        if has_reference_motion_vectors {
            bits.read_bit()?;
        }
        let order_hint_bits = bits.read_bits(4)? + 1;

        let _has_motion_vector_bank = bits.read_bit()?;
        let is_list_reorder_off = bits.read_bit()? == 1;
        if !is_list_reorder_off {
            bits.read_bit()?;
        }
        let _has_explicit_reference_map = bits.read_bit()?;
        let has_reference_frame_count = bits.read_bit()? == 1;
        let reference_frames = if has_reference_frame_count {
            bits.read_bits(4)? + 1
        } else {
            DEFAULT_REFERENCE_FRAMES
        };
        let long_term_id_bits = bits.read_bits(3)?;
        Some(Self {
            width,
            height,
            bit_depth,
            chroma_format,
            is_reduced_still_picture,
            has_monotonic_output_order,
            order_hint_bits,
            reference_index_bits: reference_frames.next_power_of_two().ilog2(),
            long_term_id_bits,
        })
    }

    // None when the order hint is the one of a reference frame, which only a decoder tracks
    fn picture_order(&self, obu: &Obu<'_>) -> Option<PictureOrder> {
        let mut bits = BitReader::new(obu.payload);
        let is_show_existing = matches!(
            obu.obu_type,
            LEADING_SHOW_EXISTING_FRAME | REGULAR_SHOW_EXISTING_FRAME
        );
        let is_tip = matches!(obu.obu_type, LEADING_TIP | REGULAR_TIP);
        let is_first_tile_group = is_show_existing || is_tip || bits.read_bit()? == 1;
        if !is_first_tile_group {
            return None;
        }
        let multi_frame_header_id = read_uvlc(&mut bits)?;
        if multi_frame_header_id == 0 {
            let _sequence_id = read_uvlc(&mut bits)?;
        }
        if is_show_existing {
            bits.read_bits(self.reference_index_bits)?;
            let is_derived = bits.read_bit()? == 1;
            if is_derived {
                return None;
            }
            return Some(PictureOrder {
                order_hint: bits.read_bits(self.order_hint_bits)?,
                is_shown_at_once: true,
            });
        }
        if self.is_reduced_still_picture {
            return Some(PictureOrder {
                order_hint: 0,
                is_shown_at_once: true,
            });
        }

        let mut is_switch_frame = false;
        match obu.obu_type {
            RANDOM_ACCESS_SWITCH | SWITCH => {
                is_switch_frame = true;
                let _is_prediction_restricted = bits.read_bit()?;
            }
            CLOSED_LOOP_KEY | OPEN_LOOP_KEY => {
                bits.read_bits(self.long_term_id_bits)?;
            }
            LEADING_TILE_GROUP | REGULAR_TILE_GROUP => {
                let _is_inter = bits.read_bit()?;
            }
            _ => {}
        }
        if matches!(obu.obu_type, RANDOM_ACCESS_SWITCH | OPEN_LOOP_KEY)
            && self.long_term_id_bits > 0
        {
            for _ in 0..bits.read_bits(3)? {
                bits.read_bits(self.long_term_id_bits)?;
            }
        }
        let is_shown_at_once = obu.obu_type != OPEN_LOOP_KEY && bits.read_bit()? == 1;
        if !is_shown_at_once && !self.has_monotonic_output_order {
            let _is_shown_later = bits.read_bit()?;
        }
        if !is_switch_frame {
            let _overrides_frame_size = bits.read_bit()?;
        }
        Some(PictureOrder {
            order_hint: bits.read_bits(self.order_hint_bits)?,
            is_shown_at_once,
        })
    }

    // order hints count modulo a power of two, so the shorter way round is the distance
    fn pictures_between(&self, from: u32, to: u32) -> i64 {
        let unused_bits = 32 - self.order_hint_bits;
        if unused_bits == 32 {
            return 0;
        }
        let difference = to.wrapping_sub(from) << unused_bits;
        i64::from(difference as i32 >> unused_bits)
    }
}

fn skip_layer_dependencies(
    bits: &mut BitReader<'_>,
    highest_temporal_layer: u32,
    highest_embedded_layer: u32,
) -> Option<()> {
    if highest_embedded_layer > 0 {
        let has_embedded_dependencies = bits.read_bit()? == 1;
        if has_embedded_dependencies {
            for layer in 1..=highest_embedded_layer {
                bits.read_bits(layer + 1)?;
            }
        }
    }
    if highest_temporal_layer == 0 {
        return Some(());
    }
    let has_temporal_dependencies = bits.read_bit()? == 1;
    if !has_temporal_dependencies {
        return Some(());
    }
    let has_map_per_embedded_layer = highest_embedded_layer > 0 && bits.read_bit()? == 1;
    let maps = if has_map_per_embedded_layer {
        highest_embedded_layer + 1
    } else {
        1
    };
    for _ in 0..maps {
        for layer in 1..=highest_temporal_layer {
            bits.read_bits(layer + 1)?;
        }
    }
    Some(())
}

fn skip_segments(bits: &mut BitReader<'_>, segments: u32) -> Option<()> {
    const QUANTIZER_DELTA_BITS: usize = 10;
    for _ in 0..segments {
        let has_quantizer_delta = bits.read_bit()? == 1;
        if has_quantizer_delta {
            bits.skip_bits(QUANTIZER_DELTA_BITS)?;
        }
        // the skip flag and the global motion flag
        bits.skip_bits(2)?;
    }
    Some(())
}

// open loop keyframes have leading pictures that need the pictures before them, so only closed ones are sync samples
pub(crate) fn is_sync_sample(obus: &[Obu<'_>]) -> bool {
    obus.iter()
        .find(|obu| obu.has_frame_header())
        .is_some_and(|obu| obu.obu_type == CLOSED_LOOP_KEY)
}

pub(crate) fn is_sync_unit(unit: &[u8]) -> bool {
    obus(unit).is_some_and(|obus| is_sync_sample(&obus))
}

pub(crate) fn has_sequence_header(unit: &[u8]) -> bool {
    obus(unit).is_some_and(|obus| obus.iter().any(|obu| obu.obu_type == SEQUENCE_HEADER))
}

pub(crate) fn without_delimiter(unit: &[u8]) -> &[u8] {
    unit.strip_prefix(TEMPORAL_DELIMITER_UNIT.as_slice())
        .unwrap_or(unit)
}

pub(crate) fn with_delimiter(sample: &[u8]) -> Vec<u8> {
    prepend_config_obus(sample, &[])
}

// the config OBUs of an av2C body, each with its size
pub(crate) fn parse_decoder_config_record(record: &[u8]) -> Result<Vec<Vec<u8>>, G2gError> {
    let [version_and_unused, last_obu_number, config @ ..] = record else {
        return Err(G2gError::CapsMismatch);
    };
    let is_version_0 = version_and_unused >> 4 == 0;
    let config_obus = obus(config)
        .filter(|obus| is_version_0 && obus.len() == usize::from(*last_obu_number) + 1)
        .ok_or(G2gError::CapsMismatch)?;
    Ok(config_obus
        .iter()
        .map(|obu| config[obu.start..obu.end].to_vec())
        .collect())
}

// the config OBUs belong right after the temporal delimiter
pub(crate) fn prepend_config_obus(unit: &[u8], config_obus: &[Vec<u8>]) -> Vec<u8> {
    let after_delimiter = without_delimiter(unit);
    let mut with_config = TEMPORAL_DELIMITER_UNIT.to_vec();
    with_config.extend(config_obus.iter().flatten());
    with_config.extend_from_slice(after_delimiter);
    with_config
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TemporalUnit<'a> {
    pub(crate) bytes: &'a [u8],
    // how many pictures after the packet's last unit this one is shown, negative for before
    pub(crate) pictures_after_last: i64,
    order: PictureOrder,
    starts_sequence: bool,
}

#[derive(Debug, Default)]
pub(crate) struct TemporalUnitSplitter {
    sequence_header: Option<SequenceHeader>,
}

impl TemporalUnitSplitter {
    // None when the packet is malformed or a unit's place in display order is unknown
    pub(crate) fn split<'a>(&mut self, packet: &'a [u8]) -> Option<Vec<TemporalUnit<'a>>> {
        let obus = obus(packet)?;
        let mut units: Vec<TemporalUnit<'a>> = Vec::new();
        for unit_obus in obus.chunk_by(|_, next| next.obu_type != TEMPORAL_DELIMITER) {
            let mut order = None;
            for obu in unit_obus {
                if obu.obu_type == SEQUENCE_HEADER {
                    self.sequence_header = Some(SequenceHeader::parse(obu.payload)?);
                } else if obu.has_frame_header() {
                    // later tile groups of a picture have no order hint
                    order = self.sequence_header?.picture_order(obu).or(order);
                }
            }
            units.push(TemporalUnit {
                bytes: &packet[unit_obus.first()?.start..unit_obus.last()?.end],
                pictures_after_last: 0,
                order: order?,
                starts_sequence: unit_obus.iter().any(|obu| obu.obu_type == CLOSED_LOOP_KEY),
            });
        }
        let last = *units.last()?;
        for unit in &mut units {
            unit.pictures_after_last = self
                .sequence_header?
                .pictures_between(last.order.order_hint, unit.order.order_hint);
        }
        Some(units)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TimedUnit {
    pub(crate) data: Vec<u8>,
    pub(crate) pts_ns: u64,
    pub(crate) dts_ns: u64,
    pub(crate) duration_ns: u64,
}

// the units of a packet are decoded one by one between the pts of the packet before and the earliest pts in this one
pub(crate) fn stamp_decode_times(units: &mut [TimedUnit], previous_packet_pts_ns: Option<u64>) {
    let Some(earliest_pts_ns) = units.iter().map(|unit| unit.pts_ns).min() else {
        return;
    };
    let start_ns = previous_packet_pts_ns
        .unwrap_or(earliest_pts_ns)
        .min(earliest_pts_ns);
    let count = units.len() as u64;
    for (number, unit) in (1u64..).zip(units.iter_mut()) {
        let elapsed = u128::from(earliest_pts_ns - start_ns) * u128::from(number);
        unit.dts_ns = start_ns + (elapsed / u128::from(count)) as u64;
    }
}

// the packets since the last keyframe that started a sequence
#[derive(Debug, Clone, Copy)]
struct PacketSpan {
    first_pts_ns: u64,
    pictures: i64,
    last_order_hint: u32,
}

// a picture that waits to be shown takes one of the reference frames, and a sequence has at most sixteen
const MOST_WAITING_PICTURES: usize = 16;

// container packets have one unit, or several with the pts of only the last one
#[derive(Debug, Default)]
pub(crate) struct PacketDemuxer {
    splitter: TemporalUnitSplitter,
    config_obus: Vec<Vec<u8>>,
    span: Option<PacketSpan>,
    picture_interval_ns: i64,
    // the units since the last picture that was shown at once
    held: Vec<TimedUnit>,
    previous_shown_pts_ns: Option<u64>,
}

impl PacketDemuxer {
    pub(crate) fn with_config_obus(config_obus: Vec<Vec<u8>>) -> Self {
        let sequence_header = config_obus
            .iter()
            .filter_map(|config| obus(config)?.first().copied())
            .find(|obu| obu.obu_type == SEQUENCE_HEADER)
            .and_then(|obu| SequenceHeader::parse(obu.payload));
        Self {
            splitter: TemporalUnitSplitter { sequence_header },
            config_obus,
            ..Self::default()
        }
    }

    pub(crate) fn demux(&mut self, packet: &[u8], pts_ns: u64, duration_ns: u64) -> Vec<TimedUnit> {
        let Some(units) = self.splitter.split(packet) else {
            self.held.push(TimedUnit {
                data: with_delimiter(packet),
                pts_ns,
                dts_ns: pts_ns,
                duration_ns,
            });
            return self.drain();
        };
        self.measure_picture_interval(&units, pts_ns);
        for unit in &units {
            let needs_config = crate::annexb::au_is_keyframe(VideoCodec::Av2, unit.bytes)
                && !has_sequence_header(unit.bytes);
            self.held.push(TimedUnit {
                data: if needs_config {
                    prepend_config_obus(unit.bytes, &self.config_obus)
                } else {
                    with_delimiter(unit.bytes)
                },
                pts_ns: pts_ns.saturating_add_signed(
                    self.picture_interval_ns
                        .saturating_mul(unit.pictures_after_last),
                ),
                dts_ns: pts_ns,
                duration_ns,
            });
        }
        let is_last_shown = units.last().is_some_and(|unit| unit.order.is_shown_at_once);
        if is_last_shown || self.held.len() >= MOST_WAITING_PICTURES {
            return self.drain();
        }
        Vec::new()
    }

    pub(crate) fn drain(&mut self) -> Vec<TimedUnit> {
        let mut units = core::mem::take(&mut self.held);
        stamp_decode_times(&mut units, self.previous_shown_pts_ns);
        if let Some(last) = units.last() {
            self.previous_shown_pts_ns = Some(last.pts_ns);
        }
        units
    }

    // for a jump to another place in the stream
    pub(crate) fn clear(&mut self) {
        self.held.clear();
        self.span = None;
        self.previous_shown_pts_ns = None;
    }

    // Matroska rounds a timestamp to a millisecond, so the interval is measured over the whole span
    fn measure_picture_interval(&mut self, units: &[TemporalUnit<'_>], pts_ns: u64) {
        let (Some(last), Some(sequence)) = (units.last(), self.splitter.sequence_header) else {
            return;
        };
        let last_order_hint = last.order.order_hint;
        let restarts = units.iter().any(|unit| unit.starts_sequence);
        let Some(span) = self.span.as_mut().filter(|_| !restarts) else {
            self.span = Some(PacketSpan {
                first_pts_ns: pts_ns,
                pictures: 0,
                last_order_hint,
            });
            return;
        };
        span.pictures += sequence.pictures_between(span.last_order_hint, last_order_hint);
        span.last_order_hint = last_order_hint;
        let elapsed_ns = i64::try_from(pts_ns.saturating_sub(span.first_pts_ns)).unwrap_or(0);
        if span.pictures > 0 {
            self.picture_interval_ns = elapsed_ns / span.pictures;
        }
    }
}

// display times for the units a raw stream leaves unstamped, from the frame period and the order hints
#[derive(Debug)]
pub(crate) struct DisplayOrderClock {
    splitter: TemporalUnitSplitter,
    period_ns: u64,
    sequence_start_ns: u64,
    pictures_since_start: i64,
    last_order_hint: Option<u32>,
    latest_pts_ns: Option<u64>,
}

impl DisplayOrderClock {
    pub(crate) fn new(period_ns: u64) -> Self {
        Self {
            splitter: TemporalUnitSplitter::default(),
            period_ns,
            sequence_start_ns: 0,
            pictures_since_start: 0,
            last_order_hint: None,
            latest_pts_ns: None,
        }
    }

    // None when the unit's place in display order is unknown
    pub(crate) fn pts_ns(&mut self, unit: &[u8]) -> Option<u64> {
        let units = self.splitter.split(unit)?;
        let sequence = self.splitter.sequence_header?;
        let unit = units.last()?;
        let order_hint = unit.order.order_hint;
        match self.last_order_hint.filter(|_| !unit.starts_sequence) {
            // every picture after a closed loop keyframe is shown after it
            None => {
                self.sequence_start_ns = self
                    .latest_pts_ns
                    .map_or(0, |latest| latest.saturating_add(self.period_ns));
                self.pictures_since_start = 0;
            }
            Some(last_order_hint) => {
                self.pictures_since_start = self
                    .pictures_since_start
                    .saturating_add(sequence.pictures_between(last_order_hint, order_hint));
            }
        }
        self.last_order_hint = Some(order_hint);
        let offset_ns = self
            .period_ns
            .saturating_mul(self.pictures_since_start.unsigned_abs());
        let pts_ns = if self.pictures_since_start < 0 {
            self.sequence_start_ns.saturating_sub(offset_ns)
        } else {
            self.sequence_start_ns.saturating_add(offset_ns)
        };
        self.latest_pts_ns = Some(
            self.latest_pts_ns
                .map_or(pts_ns, |latest| latest.max(pts_ns)),
        );
        Some(pts_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{av2_packets, AV2_STREAM};

    const FRAME_NS: u64 = 33_333_333;

    #[test]
    fn packets_of_one_unit_get_the_decode_times_of_grouped_ones() {
        let mut grouped = PacketDemuxer::default();
        let expected: Vec<TimedUnit> = av2_packets()
            .iter()
            .flat_map(|packet| {
                grouped.demux(packet.bytes, packet.last_picture * FRAME_NS, FRAME_NS)
            })
            .collect();
        assert!(expected.is_sorted_by(|unit, next| unit.dts_ns < next.dts_ns));

        let mut single = PacketDemuxer::default();
        let units: Vec<TimedUnit> = expected
            .iter()
            .flat_map(|unit| single.demux(&unit.data, unit.pts_ns, FRAME_NS))
            .collect();
        assert_eq!(units, expected);
        assert_eq!(single.drain(), []);
    }

    #[test]
    fn a_packet_that_cannot_be_split_still_gets_its_delimiter() {
        let packets = av2_packets();
        let unit = packets[2].bytes;
        let mut without_sequence_header = PacketDemuxer::default();
        let units = without_sequence_header.demux(without_delimiter(unit), FRAME_NS, 0);
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].data, unit);
    }

    #[test]
    fn a_stream_cut_inside_a_group_keeps_its_last_units() {
        let mut whole = PacketDemuxer::default();
        let units: Vec<TimedUnit> = av2_packets()
            .iter()
            .flat_map(|packet| whole.demux(packet.bytes, packet.last_picture * FRAME_NS, 0))
            .collect();
        // pictures 0, 8 and 4, where 8 and 4 wait for 1
        let cut = &units[..3];
        let mut demuxer = PacketDemuxer::default();
        let mut received: Vec<TimedUnit> = cut
            .iter()
            .flat_map(|unit| demuxer.demux(&unit.data, unit.pts_ns, 0))
            .collect();
        assert_eq!(received.len(), 1);
        received.extend(demuxer.drain());
        let bytes: Vec<u8> = received.iter().flat_map(|unit| unit.data.clone()).collect();
        assert_eq!(received.len(), cut.len());
        assert!(AV2_STREAM.starts_with(&bytes));
        assert!(received.iter().all(|unit| unit.dts_ns <= unit.pts_ns));
    }
}
