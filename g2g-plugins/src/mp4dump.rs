// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use g2g_core::{G2gError, VideoCodec};

use crate::annexb::{
    h264_nal_type, h265_nal_type, length_prefixed_nal_units, parse_avcc, parse_hvcc, BitReader,
};
use crate::av1parse::obu_ranges;
use crate::bereader::be_u16;
use crate::cenc::{
    parse_pssh, parse_sgpd_entries, parse_sinf, CencDefaults, CencScheme, SampleCrypt,
};
use crate::fmp4::{
    entry_dimensions, find_trak_by_id, moof_samples, moov_holds_samples, parse_all_tracks,
    progressive_track_indexes, read_mdhd, read_tfdt, read_tkhd, tfhd_defaults, trun_data_offset,
    trun_first_sample_flags, trun_records, FragmentStarts, SoundDescription, TrackKind,
    TRUN_COMPOSITION_OFFSET, TRUN_SAMPLE_DURATION, TRUN_SAMPLE_FLAGS, TRUN_SAMPLE_SIZE,
    VISUAL_SAMPLE_ENTRY_CHILDREN_AT,
};
use crate::h265parse::{H265Codec, PPS_NUT, SPS_NUT};
use crate::mp4box::{
    be32, be64, box_spans, boxes, find_box, find_entry_child, next_box_len, parse_emsg,
    parse_esds_decoder_config, sample_entries, sample_entry_info, BoxSpan, EventStart,
    SampleEntryInfo,
};
use crate::nalparse::NalCodec;
use crate::poc::{parse_h265_slice_poc, remember_h265_pps, H265PpsPoc, SpsPocParams};
use crate::textencoding::hex_encode;

// moov/trak/mdia/minf/stbl/stsd/encv/sinf/schi/tenc is the deepest chain real files carry
const MAX_BOX_DEPTH: usize = 32;
const FULL_BOX_HEADER_LEN: usize = 4;
const INDENT_PER_LEVEL: usize = 2;

pub fn box_tree(file: &[u8]) -> String {
    let mut out = String::new();
    write_boxes(&mut out, file, 0, 0, &EnclosingBoxes::default());
    out
}

#[derive(Debug, Clone, Default)]
struct EnclosingBoxes {
    parent: Option<[u8; 4]>,
    handler: Option<[u8; 4]>,
    sinf_protection: Option<CencDefaults>,
}

fn write_boxes(
    out: &mut String,
    data: &[u8],
    offset: usize,
    depth: usize,
    enclosing: &EnclosingBoxes,
) {
    let mut parsed_end = 0;
    for span in box_spans(data) {
        write_box(out, data, &span, offset, depth, enclosing);
        parsed_end = span.end;
    }
    if parsed_end < data.len() {
        write_unparsed_tail(out, &data[parsed_end..], offset + parsed_end, depth);
    }
}

fn write_box(
    out: &mut String,
    data: &[u8],
    span: &BoxSpan<'_>,
    offset: usize,
    depth: usize,
    enclosing: &EnclosingBoxes,
) {
    let payload_offset = offset + span.end - span.payload.len();
    out.push_str(&format!(
        "{:indent$}[{}] offset={} size={}",
        "",
        fourcc_text(span.kind),
        offset + span.start,
        span.end - span.start,
        indent = depth * INDENT_PER_LEVEL,
    ));
    let decoded = box_fields(span, &data[span.start..span.end], enclosing)
        .and_then(|fields| Ok((fields, box_entries(span)?)));
    let (fields, entries) = decoded.unwrap_or_else(|_| (String::from(" malformed"), Vec::new()));
    out.push_str(&fields);
    out.push('\n');
    for entry in entries {
        out.push_str(&format!(
            "{:indent$}{entry}\n",
            "",
            indent = (depth + 1) * INDENT_PER_LEVEL,
        ));
    }
    let Some(children_at) = children_offset(span, enclosing) else {
        return;
    };
    let Some(children) = span.payload.get(children_at..) else {
        return;
    };
    if depth + 1 >= MAX_BOX_DEPTH {
        out.push_str(&format!(
            "{:indent$}boxes nested deeper than {MAX_BOX_DEPTH} levels are not shown\n",
            "",
            indent = (depth + 1) * INDENT_PER_LEVEL,
        ));
        return;
    }
    let mut inner = enclosing.clone();
    inner.parent = Some(*span.kind);
    match span.kind {
        b"mdia" => inner.handler = find_box(span.payload, b"hdlr").and_then(handler_type),
        b"sinf" => inner.sinf_protection = parse_sinf(span.payload).ok(),
        _ => {}
    }
    write_boxes(
        out,
        children,
        payload_offset + children_at,
        depth + 1,
        &inner,
    );
}

fn write_unparsed_tail(out: &mut String, tail: &[u8], offset: usize, depth: usize) {
    let indent = depth * INDENT_PER_LEVEL;
    let line = match next_box_len(tail) {
        Ok(Some(declared)) if declared > tail.len() => format!(
            "[{}] offset={offset} size={declared} truncated, {} bytes present",
            fourcc_text(&tail[4..8]),
            tail.len()
        ),
        Ok(None) => format!(
            "{} trailing bytes at offset={offset}, too short for a box header",
            tail.len()
        ),
        _ => format!("invalid box size at offset={offset}"),
    };
    out.push_str(&format!("{:indent$}{line}\n", ""));
}

fn fourcc_text(kind: &[u8]) -> String {
    // apple's metadata item types open with a latin-1 copyright sign, as in `©nam`
    let printable = |byte: &u8| (0x20..=0x7E).contains(byte) || *byte >= 0xA0;
    if kind.iter().all(printable) {
        kind.iter().map(|&byte| char::from(byte)).collect()
    } else {
        format!("0x{}", hex_encode(kind))
    }
}

fn handler_type(hdlr: &[u8]) -> Option<[u8; 4]> {
    hdlr.get(8..12)?.try_into().ok()
}

fn children_offset(span: &BoxSpan<'_>, enclosing: &EnclosingBoxes) -> Option<usize> {
    match span.kind {
        b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"dinf" | b"edts" | b"mvex" | b"moof"
        | b"traf" | b"mfra" | b"udta" | b"sinf" | b"schi" | b"tref" => Some(0),
        b"meta" => Some(FULL_BOX_HEADER_LEN),
        // an entry count follows the version and flags
        b"stsd" | b"dref" => Some(FULL_BOX_HEADER_LEN + 4),
        _ if enclosing.parent != Some(*b"stsd") => None,
        _ => match enclosing.handler.as_ref() {
            Some(b"vide" | b"pict") => Some(VISUAL_SAMPLE_ENTRY_CHILDREN_AT),
            Some(b"soun") => SoundDescription::parse(span.payload, u32::from_le_bytes(*span.kind))
                .ok()
                .map(|description| description.children_at),
            _ => None,
        },
    }
}

fn full_box_flags(payload: &[u8]) -> Result<u32, G2gError> {
    Ok(be32(payload, 0)? & 0x00FF_FFFF)
}

fn byte_at(payload: &[u8], at: usize) -> Result<u8, G2gError> {
    payload.get(at).copied().ok_or(G2gError::CapsMismatch)
}

fn bytes_at(payload: &[u8], at: usize, len: usize) -> Result<&[u8], G2gError> {
    payload
        .get(at..at.checked_add(len).ok_or(G2gError::CapsMismatch)?)
        .ok_or(G2gError::CapsMismatch)
}

fn box_fields(
    span: &BoxSpan<'_>,
    whole_box: &[u8],
    enclosing: &EnclosingBoxes,
) -> Result<String, G2gError> {
    let payload = span.payload;
    if enclosing.parent == Some(*b"stsd") {
        return sample_entry_fields(span, enclosing);
    }
    Ok(match span.kind {
        b"ftyp" | b"styp" => {
            let compatible: Vec<String> = payload
                .get(8..)
                .ok_or(G2gError::CapsMismatch)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|brand| fourcc_text(brand))
                .collect();
            format!(
                " major_brand={} minor_version={} compatible_brands={}",
                fourcc_text(bytes_at(payload, 0, 4)?),
                be32(payload, 4)?,
                compatible.join(",")
            )
        }
        b"mvhd" => {
            // ISO/IEC 14496-12 8.2.2: rate, volume, reserved, matrix and pre_defined precede next_track_ID
            let next_track_id_at = match byte_at(payload, 0)? {
                1 => 108,
                _ => 96,
            };
            let header = read_mdhd(payload)?;
            format!(
                " timescale={} duration={} next_track_id={}",
                header.timescale,
                header.duration,
                be32(payload, next_track_id_at)?
            )
        }
        b"tkhd" => {
            let header = read_tkhd(payload)?;
            format!(
                " flags=0x{:x} track_id={} width={} height={}",
                full_box_flags(payload)?,
                header.track_id,
                header.width,
                header.height
            )
        }
        b"mdhd" => {
            let header = read_mdhd(payload)?;
            format!(
                " timescale={} duration={} language={}",
                header.timescale,
                header.duration,
                header.language.as_deref().unwrap_or("und")
            )
        }
        b"hdlr" => format!(
            " handler_type={}",
            fourcc_text(&handler_type(payload).ok_or(G2gError::CapsMismatch)?)
        ),
        b"stsd" => {
            let entries = payload.get(8..).ok_or(G2gError::CapsMismatch)?;
            let codecs = match sample_entry_info(entries) {
                Ok(
                    SampleEntryInfo::Video { codecs, .. }
                    | SampleEntryInfo::Audio { codecs, .. }
                    | SampleEntryInfo::Text { codecs },
                ) => format!(" codecs={codecs}"),
                Err(_) => String::new(),
            };
            format!(" entry_count={}{codecs}", be32(payload, 4)?)
        }
        b"avcC" => {
            let record = parse_avcc(payload)?;
            format!(
                " profile={} level={} nal_length_size={} parameter_sets={}",
                byte_at(payload, 1)?,
                byte_at(payload, 3)?,
                record.nal_length_size,
                record.parameter_sets.len()
            )
        }
        b"hvcC" => {
            let record = parse_hvcc(payload)?;
            format!(
                " profile={} level={} nal_length_size={} parameter_sets={}",
                byte_at(payload, 1)? & 0x1F,
                byte_at(payload, 12)?,
                record.nal_length_size,
                record.parameter_sets.len()
            )
        }
        b"av1C" => {
            // av1C: marker and version, then seq_profile and seq_level_idx_0
            let profile_level = byte_at(payload, 1)?;
            format!(
                " profile={} level={}",
                profile_level >> 5,
                profile_level & 0x1F
            )
        }
        b"esds" => {
            let (object_type, decoder_config) = parse_esds_decoder_config(payload)?;
            format!(
                " object_type=0x{object_type:02x} decoder_config_size={}",
                decoder_config.len()
            )
        }
        b"frma" => format!(" original_format={}", fourcc_text(bytes_at(payload, 0, 4)?)),
        b"schm" => format!(
            " scheme_type={} scheme_version=0x{:x}",
            fourcc_text(bytes_at(payload, 4, 4)?),
            be32(payload, 8)?
        ),
        b"tenc" => {
            let protection = enclosing
                .sinf_protection
                .as_ref()
                .ok_or(G2gError::CapsMismatch)?;
            protection_fields(protection)
        }
        b"pssh" => {
            let pssh = parse_pssh(whole_box).ok_or(G2gError::CapsMismatch)?;
            let kids: Vec<String> = pssh.kids.iter().map(|kid| hex_encode(kid)).collect();
            format!(
                " system_id={} kids={} data_size={}",
                hex_encode(&pssh.system_id),
                kids.join(","),
                pssh.data.len()
            )
        }
        b"senc" => format!(
            " version={} flags=0x{:x} sample_count={}",
            byte_at(payload, 0)?,
            full_box_flags(payload)?,
            be32(payload, 4)?
        ),
        b"saiz" => {
            let at = aux_info_fields_at(payload)?;
            format!(
                " default_sample_info_size={} sample_count={}",
                bytes_at(payload, at, 1)?[0],
                be32(payload, at + 1)?
            )
        }
        b"saio" => {
            let at = aux_info_fields_at(payload)?;
            let entry_count = be32(payload, at)?;
            let first_offset = match (entry_count, byte_at(payload, 0)?) {
                (0, _) => String::new(),
                (_, 0) => format!(" first_offset={}", be32(payload, at + 4)?),
                _ => format!(" first_offset={}", be64(payload, at + 4)?),
            };
            format!(" entry_count={entry_count}{first_offset}")
        }
        b"sbgp" => {
            // version 1 adds grouping_type_parameter ahead of the entry count
            let entry_count_at = if byte_at(payload, 0)? == 1 { 12 } else { 8 };
            format!(
                " grouping_type={} entry_count={}",
                fourcc_text(bytes_at(payload, 4, 4)?),
                be32(payload, entry_count_at)?
            )
        }
        b"sgpd" => {
            // default_length arrives in version 1 and default_group_description_index in version 2
            let entry_count_at = match byte_at(payload, 0)? {
                0 => 8,
                1 => 12,
                _ => 16,
            };
            format!(
                " grouping_type={} entry_count={}",
                fourcc_text(bytes_at(payload, 4, 4)?),
                be32(payload, entry_count_at)?
            )
        }
        b"mfhd" => format!(" sequence_number={}", be32(payload, 4)?),
        b"tfhd" => tfhd_fields(payload)?,
        b"tfdt" => format!(" base_media_decode_time={}", read_tfdt(payload)?),
        b"trun" => {
            let data_offset = match trun_data_offset(payload)? {
                Some(data_offset) => format!(" data_offset={data_offset}"),
                None => String::new(),
            };
            let first_sample_flags = match trun_first_sample_flags(payload)? {
                Some(sample_flags) => format!(" first_sample_flags=0x{sample_flags:x}"),
                None => String::new(),
            };
            format!(
                " flags=0x{:x} sample_count={}{data_offset}{first_sample_flags}",
                full_box_flags(payload)?,
                be32(payload, 4)?
            )
        }
        b"sidx" => sidx_fields(payload)?,
        b"emsg" => emsg_fields(payload)?,
        b"prft" => {
            let media_time = match byte_at(payload, 0)? {
                0 => u64::from(be32(payload, 16)?),
                _ => be64(payload, 16)?,
            };
            format!(
                " reference_track_id={} ntp_timestamp={} media_time={media_time}",
                be32(payload, 4)?,
                be64(payload, 8)?
            )
        }
        b"uuid" => format!(" extended_type={}", hex_encode(bytes_at(payload, 0, 16)?)),
        _ => String::new(),
    })
}

fn protection_fields(protection: &CencDefaults) -> String {
    format!(
        " protected={} per_sample_iv_size={} pattern={}:{} kid={} constant_iv={}",
        u8::from(protection.is_protected),
        protection.per_sample_iv_size,
        protection.crypt_byte_block,
        protection.skip_byte_block,
        hex_encode(&protection.kid),
        hex_encode(&protection.constant_iv)
    )
}

fn box_entries(span: &BoxSpan<'_>) -> Result<Vec<String>, G2gError> {
    match span.kind {
        b"sgpd" => seig_entries(span.payload),
        b"trun" => trun_sample_entries(span.payload),
        _ => Ok(Vec::new()),
    }
}

fn seig_entries(sgpd: &[u8]) -> Result<Vec<String>, G2gError> {
    // ISO/IEC 14496-12 editions disagree on where the entries of a version 2 box start
    if bytes_at(sgpd, 4, 4)? != b"seig" || byte_at(sgpd, 0)? > 1 {
        return Ok(Vec::new());
    }
    // seig entries have one layout under every scheme
    let entries = parse_sgpd_entries(sgpd, CencScheme::Cenc)?;
    let lines = entries
        .iter()
        .zip(1..)
        .map(|(entry, number)| format!("entry={number}{}", protection_fields(entry)));
    Ok(lines.collect())
}

fn trun_sample_entries(trun: &[u8]) -> Result<Vec<String>, G2gError> {
    const PER_SAMPLE_FIELDS: u32 =
        TRUN_SAMPLE_DURATION | TRUN_SAMPLE_SIZE | TRUN_SAMPLE_FLAGS | TRUN_COMPOSITION_OFFSET;
    if full_box_flags(trun)? & PER_SAMPLE_FIELDS == 0 {
        return Ok(Vec::new());
    }
    let samples = trun_records(trun, trun.len())?
        .zip(1..)
        .map(|(record, number)| {
            let mut fields = format!("sample={number}");
            if let Some(size) = record.size {
                fields.push_str(&format!(" size={size}"));
            }
            if let Some(duration) = record.duration {
                fields.push_str(&format!(" duration={duration}"));
            }
            if let Some(sample_flags) = record.flags {
                fields.push_str(&format!(" flags=0x{sample_flags:x}"));
            }
            if let Some(composition_offset) = record.composition_offset {
                fields.push_str(&format!(" composition_offset={composition_offset}"));
            }
            fields
        });
    Ok(samples.collect())
}

fn sample_entry_fields(span: &BoxSpan<'_>, enclosing: &EnclosingBoxes) -> Result<String, G2gError> {
    // SampleEntry: six reserved bytes, then data_reference_index
    let data_reference_index = be_u16(span.payload, 6).ok_or(G2gError::CapsMismatch)?;
    let media_fields = match enclosing.handler.as_ref() {
        Some(b"vide" | b"pict") => {
            let (width, height) = entry_dimensions(span.payload)?;
            format!(" width={width} height={height}")
        }
        Some(b"soun") => {
            let description =
                SoundDescription::parse(span.payload, u32::from_le_bytes(*span.kind))?;
            format!(
                " channels={} sample_size={} sample_rate={}",
                description.channels, description.sample_bits, description.sample_rate
            )
        }
        _ => String::new(),
    };
    Ok(format!(
        " data_reference_index={data_reference_index}{media_fields}"
    ))
}

// flags bit 0 puts aux_info_type and aux_info_type_parameter ahead of the fields
fn aux_info_fields_at(payload: &[u8]) -> Result<usize, G2gError> {
    Ok(if full_box_flags(payload)? & 1 != 0 {
        12
    } else {
        4
    })
}

fn tfhd_fields(payload: &[u8]) -> Result<String, G2gError> {
    const BASE_DATA_OFFSET_PRESENT: u32 = 0x01;
    let flags = full_box_flags(payload)?;
    let defaults = tfhd_defaults(payload)?;
    let mut fields = format!(" flags=0x{flags:x} track_id={}", be32(payload, 4)?);
    if flags & BASE_DATA_OFFSET_PRESENT != 0 {
        fields.push_str(&format!(" base_data_offset={}", be64(payload, 8)?));
    }
    if defaults.duration != 0 {
        fields.push_str(&format!(" default_sample_duration={}", defaults.duration));
    }
    if defaults.size != 0 {
        fields.push_str(&format!(" default_sample_size={}", defaults.size));
    }
    if let Some(sample_flags) = defaults.flags {
        fields.push_str(&format!(" default_sample_flags=0x{sample_flags:x}"));
    }
    Ok(fields)
}

fn sidx_fields(payload: &[u8]) -> Result<String, G2gError> {
    // version 1 widens earliest_presentation_time and first_offset to 64 bits
    let (earliest_presentation_time, first_offset, reference_count_at) = match byte_at(payload, 0)?
    {
        0 => (
            u64::from(be32(payload, 12)?),
            u64::from(be32(payload, 16)?),
            22,
        ),
        _ => (be64(payload, 12)?, be64(payload, 20)?, 30),
    };
    let reference_count = be_u16(payload, reference_count_at).ok_or(G2gError::CapsMismatch)?;
    Ok(format!(
        " reference_id={} timescale={} earliest_presentation_time={earliest_presentation_time} first_offset={first_offset} reference_count={reference_count}",
        be32(payload, 4)?,
        be32(payload, 8)?
    ))
}

fn emsg_fields(payload: &[u8]) -> Result<String, G2gError> {
    let event = parse_emsg(payload)?;
    let start = match event.start {
        EventStart::AfterSegmentStart(delta) => format!("presentation_time_delta={delta}"),
        EventStart::MediaTime(time) => format!("presentation_time={time}"),
    };
    Ok(format!(
        " scheme_id_uri={} value={} timescale={} {start} event_duration={} id={} message_size={}",
        String::from_utf8_lossy(event.scheme_id_uri),
        String::from_utf8_lossy(event.value),
        event.timescale,
        event.duration,
        event.id,
        event.message.len()
    ))
}

#[derive(Debug)]
pub enum UnitDumpError {
    NoMovie,
    NoTrack(u32),
    NotNalOrObuTrack(u32),
    Malformed,
}

impl core::fmt::Display for UnitDumpError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            UnitDumpError::NoMovie => write!(f, "no moov box"),
            UnitDumpError::NoTrack(track_id) => {
                write!(f, "no track {track_id} with a readable sample entry")
            }
            UnitDumpError::NotNalOrObuTrack(track_id) => {
                write!(f, "track {track_id} is not H.264, H.265 or AV1")
            }
            UnitDumpError::Malformed => write!(f, "malformed sample entry or sample tables"),
        }
    }
}

impl From<G2gError> for UnitDumpError {
    fn from(_: G2gError) -> Self {
        UnitDumpError::Malformed
    }
}

pub fn track_units(file: &[u8], track_id: u32) -> Result<String, UnitDumpError> {
    let moov = find_box(file, b"moov").ok_or(UnitDumpError::NoMovie)?;
    let tracks = parse_all_tracks(file)?;
    let track = tracks
        .iter()
        .find(|track| track.track_id == track_id)
        .ok_or(UnitDumpError::NoTrack(track_id))?;
    let TrackKind::Video { codec, .. } = &track.kind else {
        return Err(UnitDumpError::NotNalOrObuTrack(track_id));
    };
    let trak = find_trak_by_id(moov, track_id).ok_or(UnitDumpError::NoTrack(track_id))?;
    let entry_children = sample_entries(trak)
        .and_then(|entries| boxes(entries).next())
        .and_then(|(_, entry)| entry.get(VISUAL_SAMPLE_ENTRY_CHILDREN_AT..))
        .ok_or(UnitDumpError::Malformed)?;
    let config =
        |kind: &[u8; 4]| find_entry_child(entry_children, kind).ok_or(UnitDumpError::Malformed);
    let (mut units, parameter_sets) = match codec {
        VideoCodec::H264 => {
            let record = parse_avcc(config(b"avcC")?)?;
            let units = CodedUnits::H264 {
                nal_length_size: record.nal_length_size,
            };
            (units, record.parameter_sets)
        }
        VideoCodec::H265 => {
            let record = parse_hvcc(config(b"hvcC")?)?;
            let units = CodedUnits::H265 {
                nal_length_size: record.nal_length_size,
                slice_headers: H265SliceHeaders::default(),
            };
            (units, record.parameter_sets)
        }
        VideoCodec::Av1 => (CodedUnits::Av1, Vec::new()),
        _ => return Err(UnitDumpError::NotNalOrObuTrack(track_id)),
    };
    let mut out = format!("track {track_id} codec={}\n", units.codec_name());
    for nal in &parameter_sets {
        out.push_str("config");
        units.write_unit(&mut out, nal, false);
    }

    let mut number = 0usize;
    if find_box(moov, b"mvex").is_none() || moov_holds_samples(moov) {
        let window = crate::cenc::FileWindow {
            bytes: file,
            start: 0,
        };
        let tracks = core::slice::from_ref(track);
        let indexes = progressive_track_indexes(moov, window, tracks, file.len() as u64)?
            .ok_or(G2gError::CapsMismatch)?;
        for stored in indexes.iter().flat_map(|(_, index)| &index.samples) {
            number += 1;
            let Some(sample) = stored_sample_bytes(file, stored.offset, stored.len) else {
                out.push_str(&format!(
                    "sample {number} offset={} size={} runs past the end of the file\n",
                    stored.offset, stored.len
                ));
                return Ok(out);
            };
            write_sample(
                &mut out,
                number,
                sample,
                Some(stored.keyframe),
                &[],
                &mut units,
            );
        }
    }
    let first_moof = box_spans(file).find_map(|span| (span.kind == b"moof").then_some(span.start));
    let Some(first_moof) = first_moof else {
        return Ok(out);
    };
    // the moov's own samples sit in an mdat no moof describes
    let fragment_samples = moof_samples(
        &file[first_moof..],
        first_moof as u64,
        &mut FragmentStarts::default(),
        |id| {
            (id == Some(track_id)).then_some((
                track.timescale,
                track.cenc.as_ref(),
                track.trex_defaults,
            ))
        },
    )?;
    for sample in fragment_samples {
        number += 1;
        let protected = protected_ranges(sample.crypt.as_ref(), sample.bytes.len());
        write_sample(
            &mut out,
            number,
            sample.bytes,
            sample.timing.sync,
            &protected,
            &mut units,
        );
    }
    Ok(out)
}

fn stored_sample_bytes(file: &[u8], offset: u64, len: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(usize::try_from(len).ok()?)?;
    file.get(start..end)
}

fn protected_ranges(crypt: Option<&SampleCrypt>, sample_len: usize) -> Vec<Range<usize>> {
    let Some(crypt) = crypt.filter(|crypt| crypt.protected) else {
        return Vec::new();
    };
    if crypt.subsamples.is_empty() {
        return alloc::vec![0..sample_len];
    }
    let mut ranges = Vec::new();
    let mut at = 0usize;
    for subsample in &crypt.subsamples {
        let start = at.saturating_add(subsample.clear as usize);
        at = start.saturating_add(subsample.protected as usize);
        if at > start {
            ranges.push(start..at);
        }
    }
    ranges
}

fn write_sample(
    out: &mut String,
    number: usize,
    sample: &[u8],
    sync: Option<bool>,
    protected: &[Range<usize>],
    units: &mut CodedUnits,
) {
    let sync = match sync {
        Some(true) => " sync",
        _ => "",
    };
    out.push_str(&format!("sample {number} size={}{sync}\n", sample.len()));
    let unit_ranges = match units.nal_length_size() {
        Some(nal_length_size) => length_prefixed_ranges(sample, nal_length_size),
        None => obu_ranges(sample).map_or_else(Vec::new, |obus| {
            obus.iter().map(|obu| obu.start..obu.end).collect()
        }),
    };
    for range in &unit_ranges {
        let encrypted = protected
            .iter()
            .any(|protected| protected.start < range.end && range.start < protected.end);
        out.push(' ');
        units.write_unit(out, &sample[range.clone()], encrypted);
    }
    let parsed_end = unit_ranges.last().map_or(0, |range| range.end);
    if parsed_end < sample.len() {
        out.push_str(&format!(
            "  {} bytes after the last whole unit\n",
            sample.len() - parsed_end
        ));
    }
}

fn length_prefixed_ranges(sample: &[u8], nal_length_size: usize) -> Vec<Range<usize>> {
    let mut at = 0usize;
    // each range leaves out the unit's length prefix
    length_prefixed_nal_units(sample, nal_length_size)
        .map(|nal| {
            let start = at + nal_length_size;
            at = start + nal.len();
            start..at
        })
        .collect()
}

#[derive(Debug)]
enum CodedUnits {
    H264 {
        nal_length_size: usize,
    },
    H265 {
        nal_length_size: usize,
        slice_headers: H265SliceHeaders,
    },
    Av1,
}

impl CodedUnits {
    fn codec_name(&self) -> &'static str {
        match self {
            CodedUnits::H264 { .. } => "h264",
            CodedUnits::H265 { .. } => "h265",
            CodedUnits::Av1 => "av1",
        }
    }

    fn nal_length_size(&self) -> Option<usize> {
        match self {
            CodedUnits::H264 { nal_length_size }
            | CodedUnits::H265 {
                nal_length_size, ..
            } => Some(*nal_length_size),
            CodedUnits::Av1 => None,
        }
    }

    fn write_unit(&mut self, out: &mut String, unit: &[u8], encrypted: bool) {
        let (kind, unit_type, name, slice_type) = match self {
            CodedUnits::H264 { .. } => {
                let nal_type = h264_nal_type(unit);
                let slice_type = nal_type
                    .filter(|nal_type| matches!(nal_type, 1 | 5) && !encrypted)
                    .and_then(|_| h264_slice_type(unit));
                (
                    "nal",
                    nal_type,
                    nal_type.map_or("", h264_nal_name),
                    slice_type,
                )
            }
            CodedUnits::H265 { slice_headers, .. } => {
                let nal_type = h265_nal_type(unit).filter(|_| unit.len() >= 2);
                if let Some(nal_type) = nal_type {
                    slice_headers.learn(nal_type, unit);
                }
                let slice_type = nal_type
                    .filter(|nal_type| *nal_type <= H265_LAST_VCL_NAL_TYPE && !encrypted)
                    .and_then(|_| slice_headers.slice_type(unit));
                (
                    "nal",
                    nal_type,
                    nal_type.map_or("", h265_nal_name),
                    slice_type,
                )
            }
            CodedUnits::Av1 => {
                let obu_type = unit.first().map(|header| (header >> 3) & 0x0F);
                ("obu", obu_type, obu_type.map_or("", av1_obu_name), None)
            }
        };
        let unit_type =
            unit_type.map_or_else(|| String::from("?"), |unit_type| format!("{unit_type}"));
        out.push_str(&format!(
            " {kind} type={unit_type} {name} size={}",
            unit.len()
        ));
        if let Some(slice_type) = slice_type {
            out.push_str(&format!(" slice={slice_type}"));
        }
        if encrypted {
            out.push_str(" encrypted");
        }
        out.push('\n');
    }
}

// H.265 table 7-1: types up to 31 are VCL NAL units
const H265_LAST_VCL_NAL_TYPE: u8 = 31;

fn h264_slice_type(nal: &[u8]) -> Option<&'static str> {
    let mut slice_header = BitReader::skipping_emulation_prevention(nal.get(1..)?);
    slice_header.read_ue()?; // first_mb_in_slice
    let slice_type = slice_header.read_ue()?;
    // H.264 table 7-6: 5 to 9 repeat 0 to 4 for a picture whose slices share one type
    ["P", "B", "I", "SP", "SI"]
        .get(slice_type as usize % 5)
        .filter(|_| slice_type <= 9)
        .copied()
}

#[derive(Debug, Default)]
struct H265SliceHeaders {
    sps: Option<SpsPocParams>,
    pps: Vec<H265PpsPoc>,
}

impl H265SliceHeaders {
    fn learn(&mut self, nal_type: u8, nal: &[u8]) {
        match nal_type {
            SPS_NUT => {
                if let Some(poc) = H265Codec::sps_info(&[nal]).and_then(|sps| sps.poc) {
                    self.sps = Some(poc);
                }
            }
            PPS_NUT => remember_h265_pps(&mut self.pps, nal),
            _ => {}
        }
    }

    fn slice_type(&self, nal: &[u8]) -> Option<&'static str> {
        let sps = self.sps.as_ref()?;
        let slice = parse_h265_slice_poc(nal, &sps.h265_context(), &self.pps)?;
        // later slice segments code slice_segment_address ahead of slice_type, which needs the SPS geometry
        if !slice.first_slice_segment_in_pic_flag {
            return None;
        }
        ["B", "P", "I"].get(slice.slice_type as usize).copied()
    }
}

fn h264_nal_name(nal_type: u8) -> &'static str {
    match nal_type {
        1 => "non_idr_slice",
        2 => "slice_data_partition_a",
        3 => "slice_data_partition_b",
        4 => "slice_data_partition_c",
        5 => "idr_slice",
        6 => "sei",
        7 => "sps",
        8 => "pps",
        9 => "access_unit_delimiter",
        10 => "end_of_sequence",
        11 => "end_of_stream",
        12 => "filler",
        13 => "sps_extension",
        14 => "prefix",
        15 => "subset_sps",
        16 => "depth_parameter_set",
        19 => "auxiliary_slice",
        20 => "slice_extension",
        21 => "depth_slice_extension",
        0 | 24.. => "unspecified",
        _ => "reserved",
    }
}

fn h265_nal_name(nal_type: u8) -> &'static str {
    match nal_type {
        0 => "TRAIL_N",
        1 => "TRAIL_R",
        2 => "TSA_N",
        3 => "TSA_R",
        4 => "STSA_N",
        5 => "STSA_R",
        6 => "RADL_N",
        7 => "RADL_R",
        8 => "RASL_N",
        9 => "RASL_R",
        16 => "BLA_W_LP",
        17 => "BLA_W_RADL",
        18 => "BLA_N_LP",
        19 => "IDR_W_RADL",
        20 => "IDR_N_LP",
        21 => "CRA_NUT",
        32 => "VPS_NUT",
        33 => "SPS_NUT",
        34 => "PPS_NUT",
        35 => "AUD_NUT",
        36 => "EOS_NUT",
        37 => "EOB_NUT",
        38 => "FD_NUT",
        39 => "PREFIX_SEI_NUT",
        40 => "SUFFIX_SEI_NUT",
        48.. => "UNSPEC",
        _ => "RSV",
    }
}

fn av1_obu_name(obu_type: u8) -> &'static str {
    match obu_type {
        1 => "sequence_header",
        2 => "temporal_delimiter",
        3 => "frame_header",
        4 => "tile_group",
        5 => "metadata",
        6 => "frame",
        7 => "redundant_frame_header",
        8 => "tile_list",
        15 => "padding",
        _ => "reserved",
    }
}
