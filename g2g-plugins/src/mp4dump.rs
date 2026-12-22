// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::G2gError;

use crate::annexb::{parse_avcc, parse_hvcc};
use crate::bereader::be_u16;
use crate::cenc::{parse_pssh, parse_sinf, CencDefaults};
use crate::fmp4::{
    entry_dimensions, read_mdhd, read_tfdt, read_tkhd, tfhd_defaults, trun_data_offset,
    SoundDescription, VISUAL_SAMPLE_ENTRY_CHILDREN_AT,
};
use crate::mp4box::{
    be32, be64, box_spans, find_box, next_box_len, parse_esds_decoder_config, sample_entry_info,
    BoxSpan, SampleEntryInfo,
};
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
    match box_fields(span, &data[span.start..span.end], enclosing) {
        Ok(fields) => out.push_str(&fields),
        Err(_) => out.push_str(" malformed"),
    }
    out.push('\n');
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

fn c_string_at(payload: &[u8], at: usize) -> Result<(String, usize), G2gError> {
    let rest = payload.get(at..).ok_or(G2gError::CapsMismatch)?;
    let len = rest
        .iter()
        .position(|&byte| byte == 0)
        .ok_or(G2gError::CapsMismatch)?;
    Ok((
        String::from_utf8_lossy(&rest[..len]).into_owned(),
        at + len + 1,
    ))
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
                .chunks_exact(4)
                .map(fourcc_text)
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
            format!(
                " flags=0x{:x} sample_count={}{data_offset}",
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
    // ISO/IEC 23009-1 5.10.3.3: version 0 opens on the two strings, version 1 ends its fixed fields with them
    match byte_at(payload, 0)? {
        0 => {
            let (scheme_id_uri, at) = c_string_at(payload, FULL_BOX_HEADER_LEN)?;
            let (value, at) = c_string_at(payload, at)?;
            let message_at = at + 16;
            Ok(format!(
                " scheme_id_uri={scheme_id_uri} value={value} timescale={} presentation_time_delta={} event_duration={} id={} message_size={}",
                be32(payload, at)?,
                be32(payload, at + 4)?,
                be32(payload, at + 8)?,
                be32(payload, at + 12)?,
                payload.len().saturating_sub(message_at)
            ))
        }
        _ => {
            let (scheme_id_uri, at) = c_string_at(payload, 24)?;
            let (value, message_at) = c_string_at(payload, at)?;
            Ok(format!(
                " scheme_id_uri={scheme_id_uri} value={value} timescale={} presentation_time={} event_duration={} id={} message_size={}",
                be32(payload, 4)?,
                be64(payload, 8)?,
                be32(payload, 16)?,
                be32(payload, 20)?,
                payload.len().saturating_sub(message_at)
            ))
        }
    }
}
