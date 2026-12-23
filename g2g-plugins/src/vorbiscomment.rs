// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! VorbisComment metadata, read and written.
//!
//! One block carries a vendor string then a count-prefixed list of `KEY=VALUE`
//! UTF-8 fields (RFC 7845 §5.2). Four carriers wrap the same body: the Vorbis
//! comment header packet (`\x03vorbis`, which appends a framing bit), the Opus
//! one (`OpusTags`), a FLAC VORBIS_COMMENT metadata block (type 4, behind a
//! 4-byte block header), and the Ogg-FLAC mapping's copy of that block.
//!
//! Every length here comes off the wire, so the reader bounds each step against
//! what actually arrived and returns whatever it read rather than panicking.

use alloc::borrow::Cow;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use g2g_core::{Tag, TagList};

use crate::bereader::be_u32;
use crate::textencoding::{base64_decode, base64_encode};

/// The vendor string written into a block this crate builds.
pub(crate) const VENDOR: &[u8] = b"g2g";

/// The Vorbis comment header packet's magic. Its mapping mandates a framing bit
/// after the fields, which no other carrier has.
pub(crate) const VORBIS_COMMENT_MAGIC: &[u8] = b"\x03vorbis";
/// The Opus comment header packet's magic (RFC 7845 §5.2).
pub(crate) const OPUS_TAGS_MAGIC: &[u8] = b"OpusTags";
/// FLAC metadata block type of a VORBIS_COMMENT block.
pub(crate) const FLAC_COMMENT_BLOCK_TYPE: u8 = 4;
/// FLAC metadata block type of a PICTURE block.
pub(crate) const FLAC_PICTURE_BLOCK_TYPE: u8 = 6;
// the field an Ogg stream carries a base64 FLAC PICTURE block in
const PICTURE_FIELD_KEY: &str = "METADATA_BLOCK_PICTURE";
/// Picture type shared by FLAC PICTURE blocks and ID3 APIC frames.
pub(crate) const FRONT_COVER: u8 = 3;
/// A FLAC metadata block header: the type byte (top bit = last block) and a
/// 24-bit big-endian body length.
pub(crate) const FLAC_BLOCK_HEADER_LEN: usize = 4;

/// A minimal VorbisComment header behind `magic`: the vendor string and no
/// fields, for a mapping that mandates the packet when the source carried none.
pub(crate) fn empty_vorbis_comment(magic: &[u8]) -> Vec<u8> {
    vorbis_comment(magic, VENDOR, &TagList::new())
}

/// A VorbisComment block behind `magic`: `vendor`, then one `KEY=VALUE` field
/// per tag. The Vorbis flavour gets the framing bit its own mapping mandates;
/// `OpusTags` and the FLAC block do not carry one. FLAC writes images in
/// separate PICTURE blocks.
pub(crate) fn vorbis_comment(magic: &[u8], vendor: &[u8], tags: &TagList) -> Vec<u8> {
    write_comment(magic, vendor, &[], tags)
}

// `body`, a comment block behind `magic`, with every field `tags` has another value for replaced
pub(crate) fn retagged_comment(magic: &[u8], body: &[u8], tags: &TagList) -> Vec<u8> {
    let vendor = comment_body_vendor(body);
    let vendor = vendor.as_deref().map_or(VENDOR, str::as_bytes);
    let mut kept = comment_fields(body);
    kept.retain(|field| !tags.tags().iter().any(|tag| is_field_of(field, tag)));
    write_comment(magic, vendor, &kept, tags)
}

// field names have no case, and one tag can be read from several of them
fn is_field_of(field: &[u8], tag: &Tag) -> bool {
    let name = field.split(|&byte| byte == b'=').next().unwrap_or_default();
    let Ok(name) = core::str::from_utf8(name) else {
        return false;
    };
    if matches!(tag, Tag::Image { .. }) {
        return name.eq_ignore_ascii_case(PICTURE_FIELD_KEY);
    }
    Tag::from_key_value(name, "")
        .key()
        .eq_ignore_ascii_case(&tag.key())
}

fn write_comment(magic: &[u8], vendor: &[u8], kept: &[&[u8]], tags: &TagList) -> Vec<u8> {
    let mut p = Vec::from(magic);
    p.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    p.extend_from_slice(vendor);
    let count_at = p.len();
    p.extend_from_slice(&0u32.to_le_bytes());
    let mut count = 0u32;
    let mut push = |field: &[u8]| {
        p.extend_from_slice(&(field.len() as u32).to_le_bytes());
        p.extend_from_slice(field);
        count += 1;
    };
    for field in kept {
        push(field);
    }
    for tag in tags.tags() {
        let field = match tag {
            Tag::Image { data, .. } => {
                let Some(media_type) = tag.image_media_type().filter(|_| !magic.is_empty()) else {
                    continue;
                };
                let picture = base64_encode(&flac_picture_body(media_type, data));
                alloc::format!("{PICTURE_FIELD_KEY}={picture}")
            }
            _ => alloc::format!("{}={}", vorbis_key(tag), tag.value_string()),
        };
        push(field.as_bytes());
    }
    p[count_at..count_at + 4].copy_from_slice(&count.to_le_bytes());
    if magic.starts_with(b"\x03") {
        p.push(1); // framing bit
    }
    p
}

// A front cover with no description and unknown image geometry (RFC 9639 §8.8).
pub(crate) fn flac_picture_body(media_type: &str, picture: &[u8]) -> Vec<u8> {
    const GEOMETRY_LEN: usize = 16;
    let mut body = u32::from(FRONT_COVER).to_be_bytes().to_vec();
    body.extend_from_slice(&(media_type.len() as u32).to_be_bytes());
    body.extend_from_slice(media_type.as_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&[0; GEOMETRY_LEN]);
    body.extend_from_slice(&(picture.len() as u32).to_be_bytes());
    body.extend_from_slice(picture);
    body
}

/// The field name a tag is written under. VorbisComment spells the common keys
/// in upper case; a key that came in verbatim ([`Tag::Other`] and friends) keeps
/// the case it was given, so `REPLAYGAIN_TRACK_GAIN` and a MusicBrainz key
/// survive a round trip.
fn vorbis_key(tag: &Tag) -> Cow<'_, str> {
    match tag {
        Tag::Number { .. } | Tag::Freeform { .. } | Tag::Other { .. } => tag.key(),
        _ => Cow::Owned(tag.key().to_uppercase()),
    }
}

/// The vendor string of a comment body stripped of its carrier, or `None` when it
/// is truncated. A tag writer reuses it so rewriting the tags does not relabel who
/// encoded the stream.
pub(crate) fn comment_body_vendor(body: &[u8]) -> Option<String> {
    let len = read_u32_le(body, &mut 0)? as usize;
    let vendor = body.get(4..4usize.checked_add(len)?)?;
    Some(String::from_utf8_lossy(vendor).to_string())
}

/// The comment body behind whichever carrier `packet` uses, or `None` when it is
/// none of them.
fn comment_body(packet: &[u8]) -> Option<&[u8]> {
    if let Some(rest) = packet.strip_prefix(OPUS_TAGS_MAGIC) {
        Some(rest)
    } else if let Some(rest) = packet.strip_prefix(VORBIS_COMMENT_MAGIC) {
        Some(rest)
    } else if packet.len() >= FLAC_BLOCK_HEADER_LEN && packet[0] & 0x7F == FLAC_COMMENT_BLOCK_TYPE {
        Some(&packet[FLAC_BLOCK_HEADER_LEN..])
    } else {
        None
    }
}

fn read_u32_le(b: &[u8], pos: &mut usize) -> Option<u32> {
    let s = b.get(*pos..pos.checked_add(4)?)?;
    *pos += 4;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Parse a VorbisComment block into a [`TagList`]. Accepts the comment header
/// with its codec prefix (`OpusTags`, the Vorbis `\x03vorbis`, or a FLAC
/// VORBIS_COMMENT metadata block, whose 4-byte block header wraps the same
/// body). Unparseable / truncated input yields whatever was read so far.
pub(crate) fn parse_vorbis_comment(packet: &[u8]) -> TagList {
    match comment_body(packet) {
        Some(body) => parse_comment_body(body),
        None => TagList::new(),
    }
}

/// [`parse_vorbis_comment`] for a body already stripped of its carrier, which is
/// how a FLAC metadata block arrives.
pub(crate) fn parse_comment_body(body: &[u8]) -> TagList {
    let mut list = TagList::new();
    for field in comment_fields(body) {
        if let Ok(s) = core::str::from_utf8(field) {
            match s.split_once('=') {
                Some((key, value)) if key.eq_ignore_ascii_case(PICTURE_FIELD_KEY) => {
                    if let Some(picture) =
                        base64_decode(value).as_deref().and_then(parse_flac_picture)
                    {
                        list.push(picture);
                    }
                }
                Some((key, value)) => list.push(Tag::from_key_value(key, value)),
                None => {}
            }
        }
    }
    list
}

// the fields of a comment body as they are stored, up to one that is cut off
fn comment_fields(body: &[u8]) -> Vec<&[u8]> {
    let mut fields = Vec::new();
    let mut pos = 0usize;
    let Some(vendor_len) = read_u32_le(body, &mut pos) else {
        return fields;
    };
    pos = match pos.checked_add(vendor_len as usize) {
        Some(p) if p <= body.len() => p, // skip the vendor string
        _ => return fields,
    };
    let Some(count) = read_u32_le(body, &mut pos) else {
        return fields;
    };
    for _ in 0..count {
        let Some(len) = read_u32_le(body, &mut pos) else {
            break;
        };
        let Some(end) = pos.checked_add(len as usize) else {
            break;
        };
        let Some(field) = body.get(pos..end) else {
            break;
        };
        pos = end;
        fields.push(field);
    }
    fields
}

// a FLAC PICTURE block body: picture type, media type, description, geometry, then the picture, lengths big-endian
pub(crate) fn parse_flac_picture(body: &[u8]) -> Option<Tag> {
    const PICTURE_TYPE_LEN: usize = 4;
    const LENGTH_LEN: usize = 4;
    // width, height, colour depth and palette size
    const GEOMETRY_LEN: usize = 16;
    let media_type_len = be_u32(body, PICTURE_TYPE_LEN)? as usize;
    let media_type_start = PICTURE_TYPE_LEN + LENGTH_LEN;
    let media_type_end = media_type_start.checked_add(media_type_len)?;
    let media_type = core::str::from_utf8(body.get(media_type_start..media_type_end)?).ok()?;
    let description_len = be_u32(body, media_type_end)? as usize;
    let data_len_at = (media_type_end + LENGTH_LEN)
        .checked_add(description_len)?
        .checked_add(GEOMETRY_LEN)?;
    let data_len = be_u32(body, data_len_at)? as usize;
    let data_start = data_len_at + LENGTH_LEN;
    let data = body.get(data_start..data_start.checked_add(data_len)?)?;
    Tag::image(media_type, data.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags() -> TagList {
        [
            Tag::Title("Sine".into()),
            Tag::Artist("g2g".into()),
            Tag::Other {
                key: "REPLAYGAIN_TRACK_GAIN".into(),
                value: "-3.2 dB".into(),
            },
        ]
        .into_iter()
        .collect()
    }

    /// The writer's output read back by the reader, for each carrier.
    #[test]
    fn round_trips_through_every_carrier() {
        for magic in [VORBIS_COMMENT_MAGIC, OPUS_TAGS_MAGIC] {
            let block = vorbis_comment(magic, VENDOR, &tags());
            assert_eq!(parse_vorbis_comment(&block).tags(), tags().tags());
            assert_eq!(
                comment_body_vendor(&block[magic.len()..]).as_deref(),
                Some(core::str::from_utf8(VENDOR).unwrap())
            );
        }
    }

    #[test]
    fn writes_the_vorbis_framing_bit_only() {
        assert_eq!(
            *vorbis_comment(VORBIS_COMMENT_MAGIC, VENDOR, &TagList::new())
                .last()
                .expect("a non-empty block"),
            1
        );
        let opus = vorbis_comment(OPUS_TAGS_MAGIC, VENDOR, &TagList::new());
        // Magic, vendor length, vendor, field count: nothing after.
        assert_eq!(opus.len(), OPUS_TAGS_MAGIC.len() + 4 + VENDOR.len() + 4);
    }

    #[test]
    fn round_trips_a_picture_field() {
        let jpeg = [0xFF, 0xD8, 0xFF];
        let picture_field = Tag::Other {
            key: PICTURE_FIELD_KEY.into(),
            value: base64_encode(&flac_picture_body("image/jpeg", &jpeg)),
        };
        let written: TagList = [picture_field, Tag::Title("Sine".into())]
            .into_iter()
            .collect();
        let read = parse_vorbis_comment(&vorbis_comment(OPUS_TAGS_MAGIC, VENDOR, &written));
        assert_eq!(
            read.tags(),
            &[
                Tag::Image {
                    codec: g2g_core::VideoCodec::Mjpeg,
                    data: jpeg.to_vec()
                },
                Tag::Title("Sine".into())
            ]
        );
        for magic in [VORBIS_COMMENT_MAGIC, OPUS_TAGS_MAGIC] {
            let rewritten = parse_vorbis_comment(&vorbis_comment(magic, VENDOR, &read));
            assert_eq!(rewritten, read);
        }
    }

    /// Every prefix of a real block: nothing may panic, and no field is reported
    /// from bytes that have not arrived.
    #[test]
    fn truncated_block_yields_no_panic() {
        let block = vorbis_comment(OPUS_TAGS_MAGIC, VENDOR, &tags());
        for cut in 0..block.len() {
            assert!(parse_vorbis_comment(&block[..cut]).len() <= tags().len());
        }
        assert!(parse_vorbis_comment(b"not a comment block").is_empty());
    }
}
