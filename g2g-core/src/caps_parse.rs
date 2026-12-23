// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! `gst-launch` caps-string parsing: the inverse of [`Caps::to_gst_string`].
//!
//! Kept next to the printer so the two stay in step, and so a crate that cannot
//! depend on `g2g-plugins` can still turn a caps property string into a
//! [`CapsSet`].

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::caps::{
    batch_alternatives, framerate_q16_from_fraction, pcm_from_gst_format, AspectRatio, AudioFormat,
    BitstreamAlignment, ByteStreamEncoding, Caps, CapsSet, CodecTag, Colorimetry, Dim, Interlace,
    LosslessCompression, PixelAspect, ProResVariant, Rate, RawVideoFormat, St2038Alignment,
    SubPictureFormat, TagNamespace, TextFormat, VideoCodec, ANY_CHANNELS, ANY_SAMPLE_RATE,
    MOV_UNKNOWN_SUBTYPE_PREFIX, PCM_FORMATS, RIFF_AUDIO_TAG_FIELD, RIFF_UNKNOWN_SUBTYPE,
    RIFF_VIDEO_TAG_FIELD,
};
use crate::caps::{
    RtpPayloadFormat, ALL_BAYER_FORMATS, GDP_MEDIA_TYPE, JSON_MEDIA_TYPE,
    NON_BAYER_RAW_VIDEO_FORMATS, RTP_MEDIA_TYPE,
};
use crate::channels::ChannelLayout;

/// The raw pixel formats a format-less `video/x-raw` lists first, ahead of the
/// other non-Bayer formats. Order is the preference the solver fixates by when
/// several survive; in practice the upstream format narrows it to one.
const PREFERRED_RAW_VIDEO_FORMATS: [RawVideoFormat; 5] = [
    RawVideoFormat::Nv12,
    RawVideoFormat::I420,
    RawVideoFormat::Rgba8,
    RawVideoFormat::Bgra8,
    RawVideoFormat::Yuyv,
];

/// The raw sample formats a format-less `audio/x-raw` expands to.
fn raw_audio_formats() -> Vec<AudioFormat> {
    PCM_FORMATS.iter().map(|(format, _)| *format).collect()
}

/// The plain-text formats a `text/x-raw` with no `format=` covers.
const TEXT_FORMATS: [TextFormat; 2] = [TextFormat::Utf8, TextFormat::PangoMarkup];

/// A parsed caps field value: a fixed scalar (`width=640`), a `[min,max]` range
/// (`width=[1,1920]`), or a `{a,b,...}` list (`format={I420,NV12}`). A range maps
/// to `Dim::Range` / `Rate::Range` within one caps; a list expands to alternatives
/// in the returned `CapsSet` (the gst idiom, so a launch caps filter constrains
/// negotiation without over-fixing).
enum FieldVal<'a> {
    One(&'a str),
    Range(&'a str, &'a str),
    List(Vec<&'a str>),
    // the caps string inside a `(caps)[...]` value
    Caps(&'a str),
}

/// Split on top-level commas only, so the commas inside a `[..]` range, a
/// `{..}` list, a `<..>` array or a `".."` string are not mistaken for field
/// separators.
pub(crate) fn split_top_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut quoted = false;
    let mut escaped = false;
    let mut start = 0;
    for (i, c) in s.char_indices() {
        if core::mem::take(&mut escaped) {
            continue;
        }
        match c {
            '\\' => escaped = true,
            '"' => quoted = !quoted,
            _ if quoted => {}
            '[' | '{' | '<' => depth += 1,
            ']' | '}' | '>' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

fn split_type_cast(value: &str) -> (Option<&str>, &str) {
    // gst_caps_to_string writes every value behind its type, as in `width=(int)64`
    let cast = value
        .strip_prefix('(')
        .and_then(|rest| rest.split_once(')'))
        .filter(|(type_name, _)| {
            !type_name.is_empty()
                && type_name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
        });
    match cast {
        Some((type_name, rest)) => (Some(type_name), rest.trim_start()),
        None => (None, value),
    }
}

/// A GStreamer structure as text: a name and fields, each value without its type
/// cast and quotes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GstStructure {
    pub name: String,
    pub fields: Vec<(String, String)>,
}

impl GstStructure {
    /// Read an array of structures as gst writes one in a property value,
    /// `<[replace-all, pattern="a b", replacement=c], ...>`. `None` when the text is
    /// no such array.
    pub fn parse_array(text: &str) -> Option<Vec<GstStructure>> {
        let items = text.trim().strip_prefix('<')?.strip_suffix('>')?;
        if items.trim().is_empty() {
            return Some(Vec::new());
        }
        split_top_commas(items)
            .into_iter()
            .map(|item| {
                let (_, item) = split_type_cast(item.trim());
                if item.starts_with('"') {
                    return Self::parse(&unquote_field(item)?);
                }
                Self::parse(item.strip_prefix('[')?.strip_suffix(']')?)
            })
            .collect()
    }

    fn parse(text: &str) -> Option<GstStructure> {
        let text = text.trim();
        let mut parts = split_top_commas(text.strip_suffix(';').unwrap_or(text)).into_iter();
        let name = String::from(parts.next()?.trim());
        let fields = parts.map(|field| {
            let (field_name, value) = field.split_once('=')?;
            let (_, value) = split_type_cast(value.trim());
            Some((String::from(field_name.trim()), unquote_field(value)?))
        });
        let fields = fields.collect::<Option<_>>()?;
        (!name.is_empty()).then_some(GstStructure { name, fields })
    }
}

fn unquote_field(value: &str) -> Option<String> {
    let value = match value.strip_prefix('"') {
        Some(quoted) => quoted.strip_suffix('"')?,
        None => value,
    };
    let mut unquoted = String::with_capacity(value.len());
    let mut characters = value.chars().peekable();
    while let Some(character) = characters.next() {
        // a launch line has already resolved one level of escapes, so `\d` is what is left of `\\d`
        let escapes_next = character == '\\'
            && characters
                .peek()
                .is_some_and(|next| !next.is_alphanumeric());
        unquoted.push(if escapes_next {
            characters.next()?
        } else {
            character
        });
    }
    Some(unquoted)
}

fn parse_field_val(v: &str) -> FieldVal<'_> {
    let (type_name, v) = split_type_cast(v.trim());
    if let (Some("caps" | "GstCaps"), Some(inner)) = (
        type_name,
        v.strip_prefix('[').and_then(|s| s.strip_suffix(']')),
    ) {
        return FieldVal::Caps(inner);
    }
    if let Some(inner) = v.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let p = split_top_commas(inner);
        // gst ranges are `[min,max]`; a third `step` element is ignored.
        if p.len() >= 2 {
            return FieldVal::Range(p[0].trim(), p[1].trim());
        }
    }
    if let Some(inner) = v.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        return FieldVal::List(
            split_top_commas(inner)
                .into_iter()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect(),
        );
    }
    FieldVal::One(v)
}

// Expand a dimension field into its constraint(s): `Any` when absent, a fixed
// value, a `Range`, or (for a list) one `Fixed` per alternative. A present value
// must parse or the whole caps is rejected (`None`).
fn expand_dim(fv: Option<&FieldVal>) -> Option<Vec<Dim>> {
    Some(match fv {
        None => alloc::vec![Dim::Any],
        Some(FieldVal::One(s)) => alloc::vec![Dim::Fixed(s.parse().ok()?)],
        Some(FieldVal::Range(a, b)) => {
            alloc::vec![Dim::Range {
                min: a.parse().ok()?,
                max: b.parse().ok()?
            }]
        }
        Some(FieldVal::List(xs)) => xs
            .iter()
            .map(|x| x.parse::<u32>().ok().map(Dim::Fixed))
            .collect::<Option<Vec<_>>>()?,
        Some(FieldVal::Caps(_)) => return None,
    })
}

fn expand_rate(fv: Option<&FieldVal>) -> Option<Vec<Rate>> {
    Some(match fv {
        None => alloc::vec![Rate::Any],
        Some(FieldVal::One(s)) => alloc::vec![parse_rate(s)?],
        Some(FieldVal::Range(a, b)) => {
            alloc::vec![Rate::Range {
                min_q16: rate_q16(a)?,
                max_q16: rate_q16(b)?
            }]
        }
        Some(FieldVal::List(xs)) => xs
            .iter()
            .map(|x| parse_rate(x))
            .collect::<Option<Vec<_>>>()?,
        Some(FieldVal::Caps(_)) => return None,
    })
}

fn expand_st2038_alignment(fv: Option<&FieldVal>) -> Option<Vec<St2038Alignment>> {
    Some(match fv {
        None => St2038Alignment::ALL.to_vec(),
        Some(FieldVal::One(s)) => alloc::vec![St2038Alignment::from_gst_name(s)?],
        Some(FieldVal::List(xs)) => xs
            .iter()
            .map(|x| St2038Alignment::from_gst_name(x))
            .collect::<Option<Vec<_>>>()?,
        Some(FieldVal::Range(..) | FieldVal::Caps(_)) => return None,
    })
}

fn format_less_raw_video_formats() -> Vec<RawVideoFormat> {
    PREFERRED_RAW_VIDEO_FORMATS
        .iter()
        .chain(
            NON_BAYER_RAW_VIDEO_FORMATS
                .iter()
                .filter(|format| !PREFERRED_RAW_VIDEO_FORMATS.contains(format)),
        )
        .copied()
        .collect()
}

fn expand_raw_format(fv: Option<&FieldVal>) -> Option<Vec<RawVideoFormat>> {
    Some(match fv {
        None => format_less_raw_video_formats(),
        Some(FieldVal::One(s)) => alloc::vec![parse_raw_format(s)?],
        Some(FieldVal::List(xs)) => xs
            .iter()
            .map(|x| parse_raw_format(x))
            .collect::<Option<Vec<_>>>()?,
        Some(FieldVal::Range(..) | FieldVal::Caps(_)) => return None, // a format range is meaningless
    })
}

fn expand_text_format(fv: Option<&FieldVal>) -> Option<Vec<TextFormat>> {
    Some(match fv {
        None => TEXT_FORMATS.to_vec(),
        Some(FieldVal::One(s)) => alloc::vec![parse_text_format(s)?],
        Some(FieldVal::List(xs)) => xs
            .iter()
            .map(|x| parse_text_format(x))
            .collect::<Option<Vec<_>>>()?,
        Some(FieldVal::Range(..) | FieldVal::Caps(_)) => return None,
    })
}

// gst tells AAC (`mpegversion` 2 or 4) from MP2 and MP3 (`mpegversion` 1) by these fields
fn mpeg_audio_formats(mpegversion: Option<&str>, layer: Option<&str>) -> Option<Vec<AudioFormat>> {
    match (mpegversion, layer) {
        (None | Some("2" | "4"), None) => Some(alloc::vec![AudioFormat::Aac]),
        (Some("1"), None) => Some(alloc::vec![AudioFormat::Mp2, AudioFormat::Mp3]),
        (None | Some("1"), Some("2")) => Some(alloc::vec![AudioFormat::Mp2]),
        (None | Some("1"), Some("3")) => Some(alloc::vec![AudioFormat::Mp3]),
        _ => None,
    }
}

fn expand_mpeg_audio(
    mpegversion: Option<&FieldVal>,
    layer: Option<&FieldVal>,
) -> Option<Vec<AudioFormat>> {
    fn choices<'a>(field: Option<&'a FieldVal<'a>>) -> Option<Vec<Option<&'a str>>> {
        match field {
            None => Some(alloc::vec![None]),
            Some(FieldVal::One(value)) => Some(alloc::vec![Some(*value)]),
            Some(FieldVal::List(values)) => Some(values.iter().map(|value| Some(*value)).collect()),
            Some(FieldVal::Range(..) | FieldVal::Caps(_)) => None,
        }
    }
    let mut formats = Vec::new();
    for mpegversion in choices(mpegversion)? {
        for layer in choices(layer)? {
            for format in mpeg_audio_formats(mpegversion, layer)? {
                if !formats.contains(&format) {
                    formats.push(format);
                }
            }
        }
    }
    Some(formats)
}

fn parse_mpegh_stream_format(s: &str) -> Option<AudioFormat> {
    match s {
        "mhas" => Some(AudioFormat::MpeghMhas),
        "raw" => Some(AudioFormat::MpeghRaw),
        _ => None,
    }
}

fn expand_mpegh_stream_format(fv: Option<&FieldVal>) -> Option<Vec<AudioFormat>> {
    Some(match fv {
        None => alloc::vec![AudioFormat::MpeghMhas, AudioFormat::MpeghRaw],
        Some(FieldVal::One(s)) => alloc::vec![parse_mpegh_stream_format(s)?],
        Some(FieldVal::List(xs)) => xs
            .iter()
            .map(|x| parse_mpegh_stream_format(x))
            .collect::<Option<Vec<_>>>()?,
        Some(FieldVal::Range(..) | FieldVal::Caps(_)) => return None,
    })
}

fn expand_audio_format(fv: Option<&FieldVal>) -> Option<Vec<AudioFormat>> {
    Some(match fv {
        None => raw_audio_formats(),
        Some(FieldVal::One(s)) => alloc::vec![parse_audio_format(s)?],
        Some(FieldVal::List(xs)) => xs
            .iter()
            .map(|x| parse_audio_format(x))
            .collect::<Option<Vec<_>>>()?,
        Some(FieldVal::Range(..) | FieldVal::Caps(_)) => return None,
    })
}

// An absent `colorimetry` is the wildcard (matching `to_gst_string`, which
// omits an unknown one); a present value must parse (preset name or 4-part
// form) or the whole caps is rejected. No list/range: GStreamer's colorimetry
// is one flat string value.
fn expand_colorimetry(fv: Option<&FieldVal>) -> Option<Colorimetry> {
    match fv {
        None => Some(Colorimetry::UNKNOWN),
        Some(FieldVal::One(s)) => Colorimetry::from_gst_string(s),
        Some(_) => None,
    }
}

// an absent `pixel-aspect-ratio` is the wildcard, matching `to_gst_string`, and a zero or malformed one rejects the caps
fn expand_pixel_aspect(fv: Option<&FieldVal>) -> Option<PixelAspect> {
    match fv {
        None => Some(PixelAspect::Any),
        Some(FieldVal::One(s)) => {
            let (numerator, denominator) = s.split_once('/')?;
            let ratio = AspectRatio::new(
                numerator.trim().parse().ok()?,
                denominator.trim().parse().ok()?,
            )?;
            Some(PixelAspect::Exact(ratio))
        }
        Some(_) => None,
    }
}

// An absent `alignment` is the wildcard, matching `to_gst_string`, and an unknown value rejects the caps
fn expand_alignment(fv: Option<&FieldVal>) -> Option<BitstreamAlignment> {
    match fv {
        None => Some(BitstreamAlignment::Unspecified),
        Some(FieldVal::One(s)) if *s == "au" => Some(BitstreamAlignment::AccessUnit),
        Some(FieldVal::One(s)) if *s == "nal" => Some(BitstreamAlignment::Nal),
        Some(_) => None,
    }
}

// An absent `channel-mask` is the wildcard (matching `to_gst_string`, which
// omits an unspecified layout). A present one is gst's `(bitmask)0x...` in gst
// bit order; a mask naming a speaker g2g has no position for rejects the whole
// caps rather than dropping that channel silently. No list/range: gst's
// channel-mask is one flat bitmask value.
fn expand_channel_mask(fv: Option<&FieldVal>) -> Option<ChannelLayout> {
    let Some(FieldVal::One(s)) = fv else {
        return match fv {
            None => Some(ChannelLayout::UNSPECIFIED),
            Some(_) => None,
        };
    };
    let v = s.trim();
    let mask = match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok()?,
        None => v.parse::<u64>().ok()?,
    };
    ChannelLayout::from_gst_mask(mask)
}

// `Caps::Audio` holds scalar channels (u8) / sample_rate (u32) with no range
// type, so a range is rejected; a list expands to alternatives.
fn expand_u8(fv: Option<&FieldVal>, default: u8) -> Option<Vec<u8>> {
    Some(match fv {
        None => alloc::vec![default],
        Some(FieldVal::One(s)) => alloc::vec![s.parse().ok()?],
        Some(FieldVal::List(xs)) => xs
            .iter()
            .map(|x| x.parse::<u8>().ok())
            .collect::<Option<Vec<_>>>()?,
        Some(FieldVal::Range(..) | FieldVal::Caps(_)) => return None,
    })
}

// `Some(None)` when the field is absent, `None` when it is not a single parseable value
fn stated_value<T: core::str::FromStr>(fv: Option<&FieldVal>) -> Option<Option<T>> {
    match fv {
        None => Some(None),
        Some(FieldVal::One(s)) => s.parse().ok().map(Some),
        Some(_) => None,
    }
}

fn expand_u32(fv: Option<&FieldVal>, default: u32) -> Option<Vec<u32>> {
    Some(match fv {
        None => alloc::vec![default],
        Some(FieldVal::One(s)) => alloc::vec![s.parse().ok()?],
        Some(FieldVal::List(xs)) => xs
            .iter()
            .map(|x| x.parse::<u32>().ok())
            .collect::<Option<Vec<_>>>()?,
        Some(FieldVal::Range(..) | FieldVal::Caps(_)) => return None,
    })
}

impl CapsSet {
    /// Parse a `gst-launch` caps description (`media/type,field=value,...`) into a
    /// [`CapsSet`], the inverse of [`Caps::to_gst_string`]. Field values may be
    /// fixed (`width=640`), a `[min,max]` range (`width=[1,1920]`, mapped to
    /// `Dim::Range` / `Rate::Range`), or a `{a,b,...}` list (`format={I420,NV12}`,
    /// expanded to alternatives). A `video/x-raw` / `audio/x-raw` with no `format`
    /// expands to all supported raw formats at the given geometry (the
    /// gst-idiomatic format-less caps). `None` on an unknown media type, a field
    /// with no `=`, or a field value that does not parse. Format values are case-insensitive (GStreamer's
    /// uppercase or the historical lowercase).
    pub fn from_gst_string(desc: &str) -> Option<CapsSet> {
        let mut parts = split_top_commas(desc).into_iter();
        let media = parts.next()?.trim();
        // a trailing comma leaves an empty part, gst accepts it
        let fields: Vec<(&str, FieldVal)> = parts
            .filter(|p| !p.trim().is_empty())
            .map(|p| p.split_once('='))
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .map(|(k, v)| (k.trim(), parse_field_val(v)))
            .collect();
        let fv = |key: &str| fields.iter().find(|(k, _)| *k == key).map(|(_, v)| v);

        // Cartesian product of the list-valued fields; range fields stay as one
        // `Range` inside each alternative.
        let compressed_set = |codec: VideoCodec| -> Option<CapsSet> {
            let (widths, heights, rates) = (
                expand_dim(fv("width"))?,
                expand_dim(fv("height"))?,
                expand_rate(fv("framerate"))?,
            );
            let colorimetry = expand_colorimetry(fv("colorimetry"))?;
            let pixel_aspect = expand_pixel_aspect(fv("pixel-aspect-ratio"))?;
            let alignment = match (fv("interlace-mode"), codec, fv("alignment")) {
                (Some(FieldVal::One(s)), _, _) if *s == "fields" => BitstreamAlignment::FieldPair,
                // gst svtjpegxsenc, rtpjxsvdepay, tsdemux and mpegtsmux all put alignment=frame on JPEG XS
                (_, VideoCodec::JpegXs, Some(FieldVal::One(s))) if *s == "frame" => {
                    BitstreamAlignment::Unspecified
                }
                (_, _, alignment) => expand_alignment(alignment)?,
            };
            let mut alts = Vec::new();
            for w in &widths {
                for h in &heights {
                    for r in &rates {
                        alts.push(compressed(
                            codec,
                            w.clone(),
                            h.clone(),
                            r.clone(),
                            colorimetry,
                            pixel_aspect,
                            alignment,
                        ));
                    }
                }
            }
            Some(CapsSet::from_alternatives(alts))
        };
        let bytestream = |encoding: ByteStreamEncoding| -> Option<CapsSet> {
            Some(CapsSet::one(Caps::ByteStream { encoding }))
        };
        let audio_set = |formats: &[AudioFormat]| -> Option<CapsSet> {
            let channel_layout = expand_channel_mask(fv("channel-mask"))?;
            // an absent field is left open, as gst leaves it
            let channels = expand_u8(fv("channels"), ANY_CHANNELS)?;
            let rates = expand_u32(fv("rate"), ANY_SAMPLE_RATE)?;
            let mut alts = Vec::new();
            for &format in formats {
                for &ch in &channels {
                    for &sr in &rates {
                        alts.push(Caps::Audio {
                            format,
                            channels: ch,
                            sample_rate: sr,
                            channel_layout,
                        });
                    }
                }
            }
            Some(CapsSet::from_alternatives(alts))
        };

        let text_set = |format| Some(CapsSet::one(Caps::Text { format }));

        if let Some(compression) = LosslessCompression::ALL
            .into_iter()
            .find(|compression| compression.gst_media_type() == media)
        {
            return losslessly_compressed_set(compression, fv("original-caps"));
        }
        if media == RTP_MEDIA_TYPE {
            let format = match fv("encoding-name") {
                None => None,
                Some(FieldVal::One(name)) => Some(RtpPayloadFormat::from_encoding_name(name)?),
                Some(_) => return None,
            };
            return Some(CapsSet::one(Caps::Rtp {
                format,
                payload_type: stated_value(fv("payload"))?,
                clock_rate: stated_value(fv("clock-rate"))?,
                fmtp: None,
                media: None,
            }));
        }
        if media == JSON_MEDIA_TYPE {
            return Some(CapsSet::one(Caps::Json {
                format: stated_value(fv("format"))?,
            }));
        }
        if media == GDP_MEDIA_TYPE {
            return Some(CapsSet::from_alternatives(
                original_caps_alternatives(fv("original-caps"))?
                    .into_iter()
                    .map(|original| Caps::Gdp { original })
                    .collect(),
            ));
        }

        if let Some(tagged) = tagged_codec(media, &fields) {
            return match tagged {
                TaggedCodec::Video(tag) => compressed_set(VideoCodec::Tagged(tag)),
                TaggedCodec::Audio(tag) => audio_set(&[AudioFormat::Tagged(tag)]),
            };
        }

        match media {
            "video/x-raw" | "video/x-bayer" => {
                let bayer_media = media == "video/x-bayer";
                let formats = match fv("format") {
                    None if bayer_media => ALL_BAYER_FORMATS.map(RawVideoFormat::Bayer).to_vec(),
                    format => expand_raw_format(format)?,
                };
                if formats
                    .iter()
                    .any(|format| matches!(format, RawVideoFormat::Bayer(_)) != bayer_media)
                {
                    return None;
                }
                let (widths, heights, rates) = (
                    expand_dim(fv("width"))?,
                    expand_dim(fv("height"))?,
                    expand_rate(fv("framerate"))?,
                );
                // An absent `interlace-mode` is the wildcard (a filter should not
                // constrain what it does not name), matching `to_gst_string`, which
                // prints the field only for `interleaved`.
                let interlace = match (fv("interlace-mode"), fv("field-order")) {
                    (None, None) => Interlace::Any,
                    (Some(FieldVal::One(s)), None) if *s == "progressive" => Interlace::Progressive,
                    (Some(FieldVal::One(s)), None) if *s == "interleaved" => Interlace::Interleaved,
                    (Some(FieldVal::One(s)), Some(FieldVal::One(order))) if *s == "interleaved" => {
                        match *order {
                            "top-field-first" | "unknown" => Interlace::Interleaved,
                            "bottom-field-first" => Interlace::InterleavedBottomFieldFirst,
                            _ => return None,
                        }
                    }
                    _ => return None,
                };
                let colorimetry = expand_colorimetry(fv("colorimetry"))?;
                let pixel_aspect = expand_pixel_aspect(fv("pixel-aspect-ratio"))?;
                let mut alts = Vec::new();
                for &format in &formats {
                    for w in &widths {
                        for h in &heights {
                            for r in &rates {
                                alts.push(Caps::RawVideo {
                                    format,
                                    width: w.clone(),
                                    height: h.clone(),
                                    framerate: r.clone(),
                                    interlace,
                                    colorimetry,
                                    pixel_aspect,
                                });
                            }
                        }
                    }
                }
                Some(CapsSet::from_alternatives(alts))
            }
            "audio/x-raw" => audio_set(&expand_audio_format(fv("format"))?),
            "video/x-h264" => compressed_set(VideoCodec::H264),
            "video/x-h265" => compressed_set(VideoCodec::H265),
            "video/x-vp8" => compressed_set(VideoCodec::Vp8),
            "video/x-vp9" => compressed_set(VideoCodec::Vp9),
            "video/x-av1" => compressed_set(VideoCodec::Av1),
            "video/x-av2" => compressed_set(VideoCodec::Av2),
            "video/x-h265-tile" => compressed_set(VideoCodec::H265Tile),
            "video/x-h266" => compressed_set(VideoCodec::H266),
            "image/jpeg" => compressed_set(VideoCodec::Mjpeg),
            "image/png" => compressed_set(VideoCodec::Png),
            "image/webp" => compressed_set(VideoCodec::WebP),
            "image/x-dpx" => compressed_set(VideoCodec::Dpx),
            "image/tiff" => compressed_set(VideoCodec::Tiff),
            "image/x-exr" => compressed_set(VideoCodec::Exr),
            "image/bmp" => compressed_set(VideoCodec::Bmp),
            "image/gif" => compressed_set(VideoCodec::Gif),
            "image/svg+xml" | "image/svg" => compressed_set(VideoCodec::Svg),
            "image/x-portable-anymap"
            | "image/x-portable-bitmap"
            | "image/x-portable-graymap"
            | "image/x-portable-pixmap" => compressed_set(VideoCodec::Pnm),
            // gst tells VC-1 from the older WMV versions with `wmvversion` /
            // `format`, fields this caps string carries no room for.
            "video/x-wmv" => compressed_set(VideoCodec::Vc1),
            // The legacy Flash codecs, under the names gst's flvdemux emits.
            "video/x-flash-video" => compressed_set(VideoCodec::SorensonH263),
            "video/x-vp6-flash" => compressed_set(VideoCodec::Vp6 { alpha: false }),
            "video/x-vp6-alpha" => compressed_set(VideoCodec::Vp6 { alpha: true }),
            "video/x-vp6" => compressed_set(VideoCodec::Vp6Plain),
            "video/x-theora" => compressed_set(VideoCodec::Theora),
            // a filter that names no variant takes every profile
            "video/x-prores" => {
                let variants = match fv("variant") {
                    None => ProResVariant::ALL.to_vec(),
                    Some(FieldVal::One(name)) => alloc::vec![ProResVariant::from_gst_name(name)?],
                    Some(FieldVal::List(names)) => names
                        .iter()
                        .map(|name| ProResVariant::from_gst_name(name))
                        .collect::<Option<Vec<_>>>()?,
                    Some(FieldVal::Range(..) | FieldVal::Caps(_)) => return None,
                };
                let mut alternatives = Vec::new();
                for variant in variants {
                    let set = compressed_set(VideoCodec::ProRes { variant })?;
                    alternatives.extend_from_slice(set.alternatives());
                }
                Some(CapsSet::from_alternatives(alternatives))
            }
            "video/x-dnxhd" => compressed_set(VideoCodec::DnxHd),
            "image/x-jpc" => compressed_set(VideoCodec::Jpeg2000),
            "image/x-jxsc" => compressed_set(VideoCodec::JpegXs),
            "audio/x-speex" => audio_set(&[AudioFormat::Speex]),
            "audio/x-opus" => audio_set(&[AudioFormat::Opus]),
            "audio/x-ac3" => audio_set(&[AudioFormat::Ac3]),
            "audio/x-eac3" => audio_set(&[AudioFormat::Eac3]),
            "audio/x-ac4" => audio_set(&[AudioFormat::Ac4]),
            "audio/x-flac" => audio_set(&[AudioFormat::Flac]),
            // The companded / ADPCM telephony formats, under the names the
            // printer emits, so a caps string round-trips.
            "audio/x-mulaw" => audio_set(&[AudioFormat::Mulaw]),
            "audio/x-alaw" => audio_set(&[AudioFormat::Alaw]),
            "audio/x-adpcm" => audio_set(&[AudioFormat::ImaAdpcm]),
            "audio/x-vorbis" => audio_set(&[AudioFormat::Vorbis]),
            "audio/x-alac" => audio_set(&[AudioFormat::Alac]),
            "audio/x-dts" => audio_set(&[AudioFormat::Dts]),
            "audio/x-wavpack" => audio_set(&[AudioFormat::Wavpack]),
            "audio/x-mpeg-h" => audio_set(&expand_mpegh_stream_format(fv("stream-format"))?),
            "audio/mpeg" => audio_set(&expand_mpeg_audio(fv("mpegversion"), fv("layer"))?),
            // The text media types `Caps::to_gst_string` prints, so a caps a g2g
            // element announced parses back into the same set.
            "text/x-raw" => Some(CapsSet::from_alternatives(
                expand_text_format(fv("format"))?
                    .into_iter()
                    .map(|format| Caps::Text { format })
                    .collect(),
            )),
            "application/x-subtitle" => text_set(TextFormat::Srt),
            "application/x-subtitle-vtt" => text_set(TextFormat::WebVtt),
            "application/x-ssa" => text_set(TextFormat::Ssa),
            "application/ttml+xml" => text_set(TextFormat::Ttml),
            "private/teletext" => text_set(TextFormat::Teletext),
            "meta/x-klv" => Some(CapsSet::one(Caps::Klv)),
            "meta/x-id3" => Some(CapsSet::one(Caps::Id3)),
            "application/x-onvif-metadata" => Some(CapsSet::one(Caps::OnvifMetadata)),
            "meta/x-st-2038" => {
                let alignments = expand_st2038_alignment(fv("alignment"))?;
                let rates = expand_rate(fv("framerate"))?;
                let mut alts = Vec::new();
                for &alignment in &alignments {
                    for framerate in &rates {
                        alts.push(Caps::St2038 {
                            alignment,
                            framerate: framerate.clone(),
                        });
                    }
                }
                Some(CapsSet::from_alternatives(alts))
            }
            // The container media types, the inverse of what `to_gst_string`
            // prints for a `ByteStream`, so a caps string round-trips and an
            // encoding profile can name its container. `video/quicktime` parses
            // as the whole-file `Mp4` form (what a muxer writes and a file
            // carries); the streaming `IsoBmff` form is named by the CMAF
            // spelling, since the two share gst's media type.
            "video/mpegts" => bytestream(ByteStreamEncoding::MpegTs),
            "video/x-matroska" | "video/webm" => bytestream(ByteStreamEncoding::Matroska),
            "application/ogg" => bytestream(ByteStreamEncoding::Ogg),
            "video/x-flv" => bytestream(ByteStreamEncoding::Flv),
            "video/quicktime" => bytestream(ByteStreamEncoding::Mp4),
            "video/x-cmaf" => bytestream(ByteStreamEncoding::IsoBmff),
            "video/x-ivf" => bytestream(ByteStreamEncoding::Ivf),
            "video/mpeg-ps" => bytestream(ByteStreamEncoding::MpegPs),
            "audio/x-wav" => bytestream(ByteStreamEncoding::Wav),
            "audio/x-aiff" => bytestream(ByteStreamEncoding::Aiff),
            "audio/x-au" => bytestream(ByteStreamEncoding::Au),
            "video/x-msvideo" => bytestream(ByteStreamEncoding::Avi),
            "application/x-yuv4mpeg" => bytestream(ByteStreamEncoding::Y4m),
            "multipart/x-mixed-replace" => bytestream(ByteStreamEncoding::Multipart),
            "application/octet-stream" => bytestream(ByteStreamEncoding::Raw),
            "application/x-srtp" => bytestream(ByteStreamEncoding::Srtp),
            "application/x-rtcp" => bytestream(ByteStreamEncoding::Rtcp),
            "application/x-srtcp" => bytestream(ByteStreamEncoding::Srtcp),
            "application/x-dtls" => bytestream(ByteStreamEncoding::Dtls),
            "video/x-iv8" => bytestream(ByteStreamEncoding::Iv8),
            "application/mxf" => bytestream(ByteStreamEncoding::Mxf),
            "application/x-datagram" => bytestream(ByteStreamEncoding::Datagram),
            "subpicture/x-dvd" => Some(CapsSet::one(Caps::SubPicture {
                format: SubPictureFormat::VobSub,
            })),
            "subpicture/x-dvb" => Some(CapsSet::one(Caps::SubPicture {
                format: SubPictureFormat::DvbSub,
            })),
            "subpicture/x-pgs" => Some(CapsSet::one(Caps::SubPicture {
                format: SubPictureFormat::Pgs,
            })),
            "multistream/x-analytics-batch" => match fv("streams") {
                Some(FieldVal::One(streams)) => batch_set(streams),
                _ => None,
            },
            _ => None,
        }
    }
}

fn original_caps_alternatives(original: Option<&FieldVal>) -> Option<Vec<Option<Box<Caps>>>> {
    Some(match original {
        None => Vec::from([None]),
        Some(FieldVal::Caps(inner)) => CapsSet::from_gst_string(inner)?
            .alternatives()
            .iter()
            .map(|caps| Some(Box::new(caps.clone())))
            .collect(),
        Some(_) => return None,
    })
}

fn losslessly_compressed_set(
    compression: LosslessCompression,
    original: Option<&FieldVal>,
) -> Option<CapsSet> {
    Some(CapsSet::from_alternatives(
        original_caps_alternatives(original)?
            .into_iter()
            .map(|original| Caps::LosslesslyCompressed {
                compression,
                original,
            })
            .collect(),
    ))
}

enum TaggedCodec {
    Video(CodecTag),
    Audio(CodecTag),
}

// the media types `Caps::to_gst_string` prints for `VideoCodec::Tagged` / `AudioFormat::Tagged`
fn tagged_codec(media: &str, fields: &[(&str, FieldVal<'_>)]) -> Option<TaggedCodec> {
    let (kind, subtype) = media.split_once('/')?;
    if let Some(fourcc) = subtype.strip_prefix(MOV_UNKNOWN_SUBTYPE_PREFIX) {
        let tag = CodecTag {
            namespace: TagNamespace::Mov,
            tag: u32::from_le_bytes(fourcc.as_bytes().try_into().ok()?),
        };
        return tagged_of_kind(kind, tag);
    }
    if subtype != RIFF_UNKNOWN_SUBTYPE {
        return None;
    }
    let tag_field = match kind {
        "video" => RIFF_VIDEO_TAG_FIELD,
        "audio" => RIFF_AUDIO_TAG_FIELD,
        _ => return None,
    };
    let (_, FieldVal::One(value)) = fields.iter().find(|(key, _)| *key == tag_field)? else {
        return None;
    };
    // gst prints the field typed, `fourcc=(int)1447250246`
    let value = value.strip_prefix("(int)").unwrap_or(value);
    let tag = CodecTag {
        namespace: TagNamespace::Riff,
        tag: value.trim().parse().ok()?,
    };
    tagged_of_kind(kind, tag)
}

fn tagged_of_kind(kind: &str, tag: CodecTag) -> Option<TaggedCodec> {
    match kind {
        "video" => Some(TaggedCodec::Video(tag)),
        "audio" => Some(TaggedCodec::Audio(tag)),
        _ => None,
    }
}

fn batch_set(streams: &str) -> Option<CapsSet> {
    let inner = streams.strip_prefix('<')?.strip_suffix('>')?;
    let sets = split_top_commas(inner)
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|stream| CapsSet::from_gst_string(stream.strip_prefix('"')?.strip_suffix('"')?))
        .collect::<Option<Vec<CapsSet>>>()?;
    let alternatives: Vec<&[Caps]> = sets.iter().map(CapsSet::alternatives).collect();
    Some(CapsSet::from_alternatives(batch_alternatives(
        &alternatives,
    )?))
}

fn compressed(
    codec: VideoCodec,
    width: Dim,
    height: Dim,
    framerate: Rate,
    colorimetry: Colorimetry,
    pixel_aspect: PixelAspect,
    alignment: BitstreamAlignment,
) -> Caps {
    Caps::CompressedVideo {
        codec,
        width,
        height,
        framerate,
        colorimetry,
        pixel_aspect,
        alignment,
    }
}

// GStreamer caps name formats uppercase (NV12, RGBA, YUY2, S16LE); accept any
// case and the historical lowercase spellings so both port.
pub fn parse_raw_format(s: &str) -> Option<RawVideoFormat> {
    Some(match s.to_ascii_lowercase().as_str() {
        "rgba" => RawVideoFormat::Rgba8,
        "rgb" => RawVideoFormat::Rgb8,
        "bgra" => RawVideoFormat::Bgra8,
        "nv12" => RawVideoFormat::Nv12,
        "i420" => RawVideoFormat::I420,
        "yuyv" | "yuy2" => RawVideoFormat::Yuyv,
        "i420_10le" => RawVideoFormat::I420p10,
        "i420_12le" => RawVideoFormat::I420p12,
        "y42b" => RawVideoFormat::I422,
        "i422_10le" => RawVideoFormat::I422p10,
        "i422_12le" => RawVideoFormat::I422p12,
        "y444" => RawVideoFormat::I444,
        "y444_10le" => RawVideoFormat::I444p10,
        "y444_12le" => RawVideoFormat::I444p12,
        "p010_10le" | "p010" => RawVideoFormat::P010,
        "a420" => RawVideoFormat::A420,
        "uyvy" => RawVideoFormat::Uyvy,
        "a444_12le" => RawVideoFormat::A444p12,
        "v210" => RawVideoFormat::V210,
        "r210" => RawVideoFormat::R210,
        "gbr_10le" => RawVideoFormat::Gbr10Le,
        "gray8" => RawVideoFormat::Gray8,
        "bgr" => RawVideoFormat::Bgr8,
        "bgrx" => RawVideoFormat::Bgrx8,
        "argb" => RawVideoFormat::Argb8,
        "rgbp" => RawVideoFormat::Rgbp8,
        "bgrp" => RawVideoFormat::Bgrp8,
        "rgba_f16le" => RawVideoFormat::RgbaF16,
        "rgba_f32le" => RawVideoFormat::RgbaF32,
        "rgb_f16le" => RawVideoFormat::RgbF16,
        "rgb_f32le" => RawVideoFormat::RgbF32,
        "rgbp_f16le" => RawVideoFormat::RgbpF16,
        "rgbp_f32le" => RawVideoFormat::RgbpF32,
        "rgba64_le" => RawVideoFormat::Rgba64Le,
        "ayuv" => RawVideoFormat::Ayuv,
        name => RawVideoFormat::Bayer(
            *ALL_BAYER_FORMATS
                .iter()
                .find(|bayer| bayer.gst_name() == name)?,
        ),
    })
}

/// The `format=` of a `text/x-raw`, as gst spells it.
fn parse_text_format(s: &str) -> Option<TextFormat> {
    Some(match s.to_ascii_lowercase().as_str() {
        "utf8" => TextFormat::Utf8,
        "pango-markup" => TextFormat::PangoMarkup,
        _ => return None,
    })
}

fn parse_audio_format(s: &str) -> Option<AudioFormat> {
    pcm_from_gst_format(s.trim())
}

/// Parse a framerate `num/den` (or bare integer) into a Q16 fixed-point value.
/// Shared by [`parse_rate`] and the `[min,max]` framerate-range expansion.
fn rate_q16(s: &str) -> Option<u32> {
    let (num, den) = s.trim().split_once('/').unwrap_or((s, "1"));
    framerate_q16_from_fraction(num.trim().parse().ok()?, den.trim().parse().ok()?)
}

/// Parse a framerate `num/den` (or bare integer) into a Q16 [`Rate::Fixed`].
fn parse_rate(s: &str) -> Option<Rate> {
    rate_q16(s).map(Rate::Fixed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mpeg_audio_is_told_apart_by_version_and_layer() {
        let formats = |text: &str| -> Option<Vec<AudioFormat>> {
            let set = CapsSet::from_gst_string(text)?;
            let format_of = |caps: &Caps| match caps {
                Caps::Audio { format, .. } => *format,
                other => panic!("{text} parses to {other:?}"),
            };
            Some(set.alternatives().iter().map(format_of).collect())
        };
        use AudioFormat::{Aac, Mp2, Mp3};
        for (text, expected) in [
            ("audio/mpeg", &[Aac][..]),
            ("audio/mpeg,mpegversion=4", &[Aac]),
            ("audio/mpeg,mpegversion=(int)2", &[Aac]),
            ("audio/mpeg,mpegversion={2,4}", &[Aac]),
            ("audio/mpeg,mpegversion=(int)1,layer=(int)3", &[Mp3]),
            ("audio/mpeg,mpegversion=1,layer=2", &[Mp2]),
            ("audio/mpeg,mpegversion=1", &[Mp2, Mp3]),
        ] {
            assert_eq!(formats(text).as_deref(), Some(expected), "{text}");
        }
        assert_eq!(formats("audio/mpeg,mpegversion=1,layer=1"), None);
        assert_eq!(formats("audio/mpeg,mpegversion=4,layer=3"), None);
        for format in [Aac, Mp2, Mp3] {
            let caps = Caps::Audio {
                format,
                channels: 2,
                sample_rate: 44_100,
                channel_layout: ChannelLayout::UNSPECIFIED,
            };
            let parsed = CapsSet::from_gst_string(&caps.to_gst_string()).unwrap();
            assert_eq!(parsed.alternatives(), [caps]);
        }
    }

    #[test]
    fn every_pcm_format_parses_back_from_what_it_prints() {
        // A format the printer knows and the parser does not makes any caps
        // description carrying it unreadable, far from the format list.
        for (format, _) in PCM_FORMATS {
            let caps = Caps::Audio {
                format,
                channels: 1,
                sample_rate: 16_000,
                channel_layout: crate::ChannelLayout::UNSPECIFIED,
            };
            let printed = caps.to_gst_string();
            let parsed = CapsSet::from_gst_string(&printed)
                .unwrap_or_else(|| panic!("{printed} does not parse back"));
            assert_eq!(parsed.alternatives(), [caps].as_slice(), "{printed}");
        }
    }

    #[test]
    fn every_scan_structure_parses_back_with_its_field_order() {
        for interlace in [
            Interlace::Any,
            Interlace::Interleaved,
            Interlace::InterleavedBottomFieldFirst,
        ] {
            let caps = Caps::RawVideo {
                format: crate::RawVideoFormat::I420,
                width: crate::Dim::Fixed(720),
                height: crate::Dim::Fixed(576),
                framerate: Rate::Fixed(25 << 16),
                interlace,
                colorimetry: crate::Colorimetry::UNKNOWN,
                pixel_aspect: crate::PixelAspect::Any,
            };
            let printed = caps.to_gst_string();
            let parsed = CapsSet::from_gst_string(&printed)
                .unwrap_or_else(|| panic!("{printed} does not parse back"));
            assert_eq!(parsed.alternatives(), [caps].as_slice(), "{printed}");
        }
        let top_first = CapsSet::from_gst_string(
            "video/x-raw,format=I420,interlace-mode=interleaved,field-order=top-field-first",
        )
        .unwrap();
        assert!(matches!(
            top_first.alternatives(),
            [Caps::RawVideo {
                interlace: Interlace::Interleaved,
                ..
            }]
        ));
    }

    #[test]
    fn st2038_caps_parse_back_and_leave_an_absent_alignment_open() {
        for alignment in St2038Alignment::ALL {
            let caps = Caps::St2038 {
                alignment,
                framerate: Rate::Fixed(framerate_q16_from_fraction(30_000, 1_001).unwrap()),
            };
            let printed = caps.to_gst_string();
            let parsed = CapsSet::from_gst_string(&printed)
                .unwrap_or_else(|| panic!("{printed} does not parse back"));
            assert_eq!(parsed.alternatives(), [caps].as_slice(), "{printed}");
        }
        let open = CapsSet::from_gst_string("meta/x-st-2038").unwrap();
        assert_eq!(open, crate::caps::st2038_any_alignment(Rate::Any));
        assert!(CapsSet::from_gst_string("meta/x-st-2038,alignment=field").is_none());
    }

    #[test]
    fn raw_audio_without_rate_or_channels_leaves_both_open() {
        let open = Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: ANY_CHANNELS,
            sample_rate: ANY_SAMPLE_RATE,
            channel_layout: ChannelLayout::UNSPECIFIED,
        };
        assert_eq!(
            CapsSet::from_gst_string(&open.to_gst_string())
                .unwrap()
                .alternatives(),
            [open]
        );
    }

    #[test]
    fn compressed_audio_without_rate_or_channels_leaves_both_open() {
        let open = Caps::Audio {
            format: AudioFormat::Opus,
            channels: ANY_CHANNELS,
            sample_rate: ANY_SAMPLE_RATE,
            channel_layout: ChannelLayout::UNSPECIFIED,
        };
        let printed = open.to_gst_string();
        let parsed = CapsSet::from_gst_string(&printed).expect("parses back");
        assert_eq!(parsed.alternatives(), [open], "{printed}");
        let stream = Caps::Audio {
            format: AudioFormat::Opus,
            channels: 6,
            sample_rate: 48_000,
            channel_layout: ChannelLayout::UNSPECIFIED,
        };
        assert_eq!(parsed.alternatives()[0].intersect(&stream), Ok(stream));
    }

    #[test]
    fn a_present_field_that_does_not_parse_fails_the_caps() {
        for desc in [
            "audio/x-raw,rate=abc",
            "audio/x-raw,channels=two",
            "audio/x-opus,rate=abc",
            "audio/x-raw,rate",
            "video/x-raw,format=NV12,width=abc",
            "video/x-h264,height=-1",
            "video/x-h264,framerate=thirty",
        ] {
            assert!(CapsSet::from_gst_string(desc).is_none(), "{desc} parsed");
        }
        let plain =
            CapsSet::from_gst_string("audio/x-raw,format=S16LE,rate=44100").expect("parses");
        assert_eq!(
            CapsSet::from_gst_string("audio/x-raw,format=S16LE,rate=44100,"),
            Some(plain)
        );
    }

    #[test]
    fn bayer_caps_round_trip_as_video_x_bayer() {
        let bayer = RawVideoFormat::Bayer(crate::BayerFormat {
            pattern: crate::BayerPattern::Rggb,
            sample: crate::BayerSampleFormat::Bits12Le,
        });
        let text = "video/x-bayer,format=rggb12le,width=640,height=480";
        let set = CapsSet::from_gst_string(text).expect("parses");
        let [caps] = set.alternatives() else {
            panic!("one alternative, got {:?}", set.alternatives());
        };
        assert!(matches!(caps, Caps::RawVideo { format, .. } if *format == bayer));
        assert!(caps
            .to_gst_string()
            .starts_with("video/x-bayer,format=rggb12le,width=640,height=480"));
    }

    #[test]
    fn bayer_and_raw_formats_stay_under_their_own_media_type() {
        assert!(CapsSet::from_gst_string("video/x-raw,format=rggb").is_none());
        assert!(CapsSet::from_gst_string("video/x-bayer,format=NV12").is_none());
        let any_bayer =
            CapsSet::from_gst_string("video/x-bayer,width=64,height=64").expect("parses");
        assert_eq!(
            any_bayer.alternatives().len(),
            crate::caps::ALL_BAYER_FORMATS.len()
        );
    }

    #[test]
    fn losslessly_compressed_caps_round_trip_with_their_original_caps() {
        let text = "application/x-deflate-compressed,original-caps=(caps)[video/x-raw,format=NV12,width=64,height=48]";
        let set = CapsSet::from_gst_string(text).expect("parses");
        let [Caps::LosslesslyCompressed {
            compression: LosslessCompression::Deflate,
            original: Some(original),
        }] = set.alternatives()
        else {
            panic!("one deflate caps, got {:?}", set.alternatives());
        };
        assert!(matches!(
            **original,
            Caps::RawVideo {
                format: RawVideoFormat::Nv12,
                width: Dim::Fixed(64),
                height: Dim::Fixed(48),
                ..
            }
        ));
        let printed = set.alternatives()[0].to_gst_string();
        assert!(printed.starts_with("application/x-deflate-compressed,original-caps=(caps)[video/x-raw,format=NV12,width=64,height=48"));
        assert_eq!(CapsSet::from_gst_string(&printed), Some(set));
        assert_eq!(
            CapsSet::from_gst_string("application/x-zlib-compressed")
                .map(|set| set.alternatives().to_vec()),
            Some(Vec::from([Caps::LosslesslyCompressed {
                compression: LosslessCompression::Zlib,
                original: None,
            }]))
        );
    }

    #[test]
    fn gst_typed_caps_strings_parse_like_untyped_ones() {
        let typed = "video/x-raw, format=(string)NV12, width=(int)64, height=(int)48, framerate=(fraction)30/1, multiview-mode=(string)mono, pixel-aspect-ratio=(fraction)1/1, interlace-mode=(string)progressive";
        let untyped = "video/x-raw,format=NV12,width=64,height=48,framerate=30/1,pixel-aspect-ratio=1/1,interlace-mode=progressive";
        assert_eq!(
            CapsSet::from_gst_string(typed),
            CapsSet::from_gst_string(untyped)
        );
        assert!(CapsSet::from_gst_string(typed).is_some());
        assert_eq!(
            CapsSet::from_gst_string(
                "video/x-raw, format=(string){ NV12, I420 }, width=(int)[ 1, 64 ]"
            )
            .map(|set| set.alternatives().len()),
            Some(2)
        );
    }

    #[test]
    fn gdp_caps_round_trip_with_their_original_caps() {
        let text = "application/x-gdp,original-caps=(caps)[audio/x-raw,format=S16LE,channels=2,rate=48000]";
        let set = CapsSet::from_gst_string(text).expect("parses");
        let [Caps::Gdp {
            original: Some(original),
        }] = set.alternatives()
        else {
            panic!("one gdp caps, got {:?}", set.alternatives());
        };
        assert!(matches!(
            **original,
            Caps::Audio {
                format: AudioFormat::PcmS16Le,
                channels: 2,
                sample_rate: 48000,
                ..
            }
        ));
        let printed = set.alternatives()[0].to_gst_string();
        assert_eq!(CapsSet::from_gst_string(&printed), Some(set));
        assert_eq!(
            CapsSet::from_gst_string("application/x-gdp").map(|set| set.alternatives().to_vec()),
            Some(Vec::from([Caps::Gdp { original: None }]))
        );
    }

    #[test]
    fn every_raw_format_parses_back_from_its_gst_name() {
        for &format in crate::caps::ALL_RAW_VIDEO_FORMATS {
            assert_eq!(
                parse_raw_format(format.gst_name()),
                Some(format),
                "{}",
                format.gst_name()
            );
        }
    }

    #[test]
    fn parses_high_bit_depth_and_alt_chroma_format_names() {
        // The GStreamer `format=` strings for the planar high-bit-depth / 4:2:2 /
        // 4:4:4 family resolve to the right variant (case-insensitively).
        for (s, want) in [
            ("I420_10LE", RawVideoFormat::I420p10),
            ("i420_12le", RawVideoFormat::I420p12),
            ("Y42B", RawVideoFormat::I422),
            ("I422_10LE", RawVideoFormat::I422p10),
            ("I422_12LE", RawVideoFormat::I422p12),
            ("Y444", RawVideoFormat::I444),
            ("Y444_10LE", RawVideoFormat::I444p10),
            ("Y444_12LE", RawVideoFormat::I444p12),
        ] {
            assert_eq!(parse_raw_format(s), Some(want), "format string {s}");
        }
    }

    #[test]
    fn parse_caps_set_expands_format_less_raw_video() {
        // No `format` -> all supported pixel formats at the fixed geometry (M184).
        let set = CapsSet::from_gst_string("video/x-raw,width=160,height=120").expect("parses");
        assert_eq!(set.alternatives().len(), NON_BAYER_RAW_VIDEO_FORMATS.len());
        assert!(set.alternatives().iter().all(|c| matches!(
            c,
            Caps::RawVideo {
                width: Dim::Fixed(160),
                height: Dim::Fixed(120),
                ..
            }
        )));
        let leading_formats: Vec<RawVideoFormat> = set.alternatives()
            [..PREFERRED_RAW_VIDEO_FORMATS.len()]
            .iter()
            .map(|c| match c {
                Caps::RawVideo { format, .. } => *format,
                other => panic!("expected raw video, got {other:?}"),
            })
            .collect();
        assert_eq!(leading_formats, PREFERRED_RAW_VIDEO_FORMATS);
        // Every supported format is represented at that geometry.
        for fmt in NON_BAYER_RAW_VIDEO_FORMATS {
            assert!(set.alternatives().iter().any(|c| matches!(
                c,
                Caps::RawVideo { format, .. } if *format == fmt
            )));
        }
        // A pinned format still yields exactly one alternative.
        assert_eq!(
            CapsSet::from_gst_string("video/x-raw,format=NV12")
                .unwrap()
                .alternatives()
                .len(),
            1
        );
        // Format-less audio expands to the raw sample formats.
        assert_eq!(
            CapsSet::from_gst_string("audio/x-raw,channels=2")
                .unwrap()
                .alternatives()
                .len(),
            raw_audio_formats().len()
        );
    }

    #[test]
    fn parse_caps_range_maps_to_dim_and_rate_range() {
        // `[min,max]` on width/height -> Dim::Range in one caps (not an expansion).
        let set =
            CapsSet::from_gst_string("video/x-raw,format=nv12,width=[1,1920],height=[1,1080]")
                .unwrap();
        assert_eq!(set.alternatives().len(), 1);
        let Caps::RawVideo { width, height, .. } = &set.alternatives()[0] else {
            panic!()
        };
        assert_eq!(*width, Dim::Range { min: 1, max: 1920 });
        assert_eq!(*height, Dim::Range { min: 1, max: 1080 });
        // A framerate range maps to Rate::Range.
        let set = CapsSet::from_gst_string("video/x-h264,framerate=[0/1,60/1]").unwrap();
        let Caps::CompressedVideo { framerate, .. } = &set.alternatives()[0] else {
            panic!()
        };
        assert!(matches!(framerate, Rate::Range { .. }), "got {framerate:?}");
    }

    /// A text stage in a launch line writes `text/x-raw,format=utf8`, which is
    /// exactly what `Caps::to_gst_string` prints for a UTF-8 text link, so the
    /// two have to agree.
    #[test]
    fn parse_caps_reads_the_text_media_types() {
        let set = CapsSet::from_gst_string("text/x-raw,format=utf8").unwrap();
        assert_eq!(
            set.alternatives(),
            &[Caps::Text {
                format: TextFormat::Utf8
            }]
        );
        // No format is the wildcard over the plain-text ones.
        assert_eq!(
            CapsSet::from_gst_string("text/x-raw")
                .unwrap()
                .alternatives()
                .len(),
            2
        );
        // The structured subtitle types carry their own media type.
        assert_eq!(
            CapsSet::from_gst_string("application/x-subtitle-vtt")
                .unwrap()
                .alternatives(),
            &[Caps::Text {
                format: TextFormat::WebVtt
            }]
        );
        assert!(CapsSet::from_gst_string("text/x-raw,format=nonesuch").is_none());
    }

    #[test]
    fn prores_caps_carry_their_variant_through_the_parser() {
        for variant in ProResVariant::ALL {
            let caps = Caps::CompressedVideo {
                codec: VideoCodec::ProRes { variant },
                width: Dim::Fixed(1920),
                height: Dim::Fixed(1080),
                framerate: Rate::Any,
                colorimetry: Colorimetry::UNKNOWN,
                pixel_aspect: crate::PixelAspect::Any,
                alignment: crate::BitstreamAlignment::Unspecified,
            };
            let printed = caps.to_gst_string();
            assert_eq!(
                CapsSet::from_gst_string(&printed).unwrap().alternatives(),
                &[caps],
                "{printed}"
            );
        }
        let any_variant = CapsSet::from_gst_string("video/x-prores").unwrap();
        assert_eq!(any_variant.alternatives().len(), ProResVariant::ALL.len());
        assert!(CapsSet::from_gst_string("video/x-prores,variant=raw").is_none());
    }

    #[test]
    fn tagged_codecs_read_the_names_gst_prints_and_round_trip() {
        let riff_video = VideoCodec::Tagged(CodecTag {
            namespace: TagNamespace::Riff,
            tag: u32::from_le_bytes(*b"FICV"),
        });
        let parsed = CapsSet::from_gst_string("video/x-avi-unknown, fourcc=(int)1447250246")
            .expect("gst's avidemux caps parse");
        assert!(matches!(
            parsed.alternatives(),
            [Caps::CompressedVideo { codec, .. }] if *codec == riff_video
        ));
        let riff_audio = AudioFormat::Tagged(CodecTag {
            namespace: TagNamespace::Riff,
            tag: 0x0401,
        });
        let parsed = CapsSet::from_gst_string("audio/x-avi-unknown, codec_id=(int)1025")
            .expect("gst's avidemux caps parse");
        assert!(matches!(
            parsed.alternatives(),
            [Caps::Audio { format, .. }] if *format == riff_audio
        ));
        let mov_video = VideoCodec::Tagged(CodecTag {
            namespace: TagNamespace::Mov,
            tag: u32::from_le_bytes(*b"nclc"),
        });
        let mov_audio = AudioFormat::Tagged(CodecTag {
            namespace: TagNamespace::Mov,
            tag: u32::from_le_bytes(*b"MAC3"),
        });
        for caps in [
            compressed(
                riff_video,
                Dim::Fixed(64),
                Dim::Fixed(48),
                Rate::Any,
                Colorimetry::UNKNOWN,
                PixelAspect::Any,
                BitstreamAlignment::Unspecified,
            ),
            compressed(
                mov_video,
                Dim::Any,
                Dim::Any,
                Rate::Any,
                Colorimetry::UNKNOWN,
                PixelAspect::Any,
                BitstreamAlignment::Unspecified,
            ),
            Caps::Audio {
                format: riff_audio,
                channels: 1,
                sample_rate: 22_050,
                channel_layout: ChannelLayout::UNSPECIFIED,
            },
            Caps::Audio {
                format: mov_audio,
                channels: 2,
                sample_rate: 44_100,
                channel_layout: ChannelLayout::UNSPECIFIED,
            },
        ] {
            let printed = caps.to_gst_string();
            let parsed = CapsSet::from_gst_string(&printed)
                .unwrap_or_else(|| panic!("{printed} does not parse back"));
            assert_eq!(parsed.alternatives(), [caps].as_slice(), "{printed}");
        }
        assert_eq!(
            Caps::Audio {
                format: mov_audio,
                channels: 2,
                sample_rate: 44_100,
                channel_layout: ChannelLayout::UNSPECIFIED,
            }
            .to_gst_string(),
            "audio/x-gst-fourcc-MAC3,channels=2,rate=44100"
        );
    }

    #[test]
    fn rtp_caps_round_trip() {
        for caps in [
            Caps::Rtp {
                format: None,
                payload_type: None,
                clock_rate: None,
                fmtp: None,
                media: None,
            },
            Caps::Rtp {
                format: Some(RtpPayloadFormat::Opus),
                payload_type: Some(111),
                clock_rate: Some(48_000),
                fmtp: None,
                media: None,
            },
        ] {
            let printed = caps.to_gst_string();
            assert_eq!(
                CapsSet::from_gst_string(&printed).unwrap().alternatives(),
                &[caps],
                "{printed}"
            );
        }
        assert_eq!(
            CapsSet::from_gst_string(
                "application/x-rtp,media=video,encoding-name=h264,payload=96,clock-rate=90000"
            )
            .unwrap()
            .alternatives(),
            &[Caps::Rtp {
                format: Some(RtpPayloadFormat::H264),
                payload_type: Some(96),
                clock_rate: Some(90_000),
                fmtp: None,
                media: None,
            }],
            "gst caps name the encoding in any case"
        );
    }

    #[test]
    fn packet_media_types_round_trip() {
        for (media_type, encoding) in [
            ("application/x-srtp", ByteStreamEncoding::Srtp),
            ("application/x-rtcp", ByteStreamEncoding::Rtcp),
            ("application/x-srtcp", ByteStreamEncoding::Srtcp),
            ("application/x-dtls", ByteStreamEncoding::Dtls),
            ("audio/x-aiff", ByteStreamEncoding::Aiff),
            ("audio/x-au", ByteStreamEncoding::Au),
            ("video/x-iv8", ByteStreamEncoding::Iv8),
            ("application/mxf", ByteStreamEncoding::Mxf),
            ("application/x-datagram", ByteStreamEncoding::Datagram),
        ] {
            let caps = Caps::ByteStream { encoding };
            assert_eq!(caps.to_gst_string(), media_type);
            assert_eq!(
                CapsSet::from_gst_string(media_type).unwrap().alternatives(),
                &[caps]
            );
        }
    }

    #[test]
    fn batch_caps_round_trip_through_the_parser() {
        let rgba = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(320),
            height: Dim::Fixed(240),
            framerate: Rate::Fixed(30 << 16),
            interlace: Interlace::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: crate::PixelAspect::Any,
        };
        let nv12 = Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(1280),
            height: Dim::Fixed(720),
            framerate: Rate::Any,
            interlace: Interlace::Any,
            colorimetry: Colorimetry::BT709,
            pixel_aspect: crate::PixelAspect::Any,
        };
        let batch = Caps::Batch {
            streams: alloc::vec![rgba, nv12],
        };
        let text = batch.to_gst_string();
        assert!(text.starts_with("multistream/x-analytics-batch,streams=<\"video/x-raw,"));
        assert_eq!(
            CapsSet::from_gst_string(&text).unwrap().alternatives(),
            &[batch]
        );
    }

    #[test]
    fn batch_caps_expand_each_stream_alternatives() {
        let set = CapsSet::from_gst_string(
            "multistream/x-analytics-batch,streams=<\"video/x-raw,format={RGBA,NV12}\",\"meta/x-klv\">",
        )
        .unwrap();
        assert_eq!(set.alternatives().len(), 2);
        for caps in set.alternatives() {
            let Caps::Batch { streams } = caps else {
                panic!("expected a batch, got {caps:?}");
            };
            assert_eq!(streams.len(), 2);
            assert_eq!(streams[1], Caps::Klv);
        }
        assert!(CapsSet::from_gst_string("multistream/x-analytics-batch").is_none());
        assert!(CapsSet::from_gst_string(
            "multistream/x-analytics-batch,streams=<\"video/x-nonesuch\">"
        )
        .is_none());
    }

    #[test]
    fn parse_caps_reads_alignment() {
        let alignment_of = |desc: &str| {
            let set = CapsSet::from_gst_string(desc)?;
            match &set.alternatives()[0] {
                Caps::CompressedVideo { alignment, .. } => Some(*alignment),
                _ => None,
            }
        };
        assert_eq!(
            alignment_of("video/x-h264,alignment=au"),
            Some(BitstreamAlignment::AccessUnit)
        );
        assert_eq!(
            alignment_of("video/x-h265,alignment=nal"),
            Some(BitstreamAlignment::Nal)
        );
        assert_eq!(
            alignment_of("video/x-h264"),
            Some(BitstreamAlignment::Unspecified)
        );
        assert_eq!(alignment_of("video/x-h264,alignment=frame"), None);
        assert_eq!(
            alignment_of("image/x-jxsc,interlace-mode=fields"),
            Some(BitstreamAlignment::FieldPair)
        );
        assert_eq!(
            alignment_of("image/x-jxsc,alignment=frame"),
            Some(BitstreamAlignment::Unspecified)
        );
        assert_eq!(
            alignment_of("image/x-jxsc,alignment=frame,interlace-mode=fields"),
            Some(BitstreamAlignment::FieldPair)
        );
    }

    #[test]
    fn parse_caps_reads_colorimetry() {
        let set = CapsSet::from_gst_string("video/x-raw,format=NV12,colorimetry=bt709").unwrap();
        let Caps::RawVideo { colorimetry, .. } = &set.alternatives()[0] else {
            panic!()
        };
        assert_eq!(*colorimetry, Colorimetry::BT709);
        // The compressed media types take the field too (a caps filter can pin
        // the bitstream's declared colorimetry).
        let set = CapsSet::from_gst_string("video/x-h264,colorimetry=bt601").unwrap();
        let Caps::CompressedVideo { colorimetry, .. } = &set.alternatives()[0] else {
            panic!()
        };
        assert_eq!(*colorimetry, Colorimetry::BT601);
        // Absent = wildcard; unparseable = the whole caps is rejected.
        let set = CapsSet::from_gst_string("video/x-raw,format=NV12").unwrap();
        let Caps::RawVideo { colorimetry, .. } = &set.alternatives()[0] else {
            panic!()
        };
        assert_eq!(*colorimetry, Colorimetry::UNKNOWN);
        assert!(CapsSet::from_gst_string("video/x-raw,colorimetry=banana").is_none());
        // What the printer emits parses back to the same caps.
        let caps = Caps::RawVideo {
            format: RawVideoFormat::I420,
            width: Dim::Fixed(1920),
            height: Dim::Fixed(1080),
            framerate: Rate::Fixed(30 << 16),
            interlace: Interlace::Any,
            colorimetry: Colorimetry::BT709,
            pixel_aspect: crate::PixelAspect::Any,
        };
        let printed = caps.to_gst_string();
        assert_eq!(
            CapsSet::from_gst_string(&printed).unwrap().alternatives(),
            &[caps],
            "{printed}"
        );
    }

    #[test]
    fn parse_caps_list_expands_to_alternatives() {
        // `format={I420,NV12}` -> two alternatives, geometry fixed on both.
        let set = CapsSet::from_gst_string("video/x-raw,format={I420,NV12},width=640,height=480")
            .unwrap();
        let fmts: Vec<RawVideoFormat> = set
            .alternatives()
            .iter()
            .map(|c| match c {
                Caps::RawVideo { format, width, .. } => {
                    assert_eq!(*width, Dim::Fixed(640));
                    *format
                }
                _ => panic!("raw video"),
            })
            .collect();
        assert_eq!(fmts.len(), 2);
        assert!(fmts.contains(&RawVideoFormat::I420) && fmts.contains(&RawVideoFormat::Nv12));
        // A width list expands too (cartesian with format): {640,1280} x one format.
        let set = CapsSet::from_gst_string("video/x-raw,format=nv12,width={640,1280}").unwrap();
        assert_eq!(set.alternatives().len(), 2);
        // A malformed range fails the whole caps (rejected, not silently dropped).
        assert!(CapsSet::from_gst_string("video/x-raw,width=[a,b]").is_none());
    }
}
