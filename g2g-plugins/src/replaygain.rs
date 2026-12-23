// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::String;

use g2g_core::{Tag, TagList};

// the spellings FLAC, Vorbis and APE files use, gst's names differ in case and separator only
pub(crate) const TRACK_GAIN: &str = "REPLAYGAIN_TRACK_GAIN";
pub(crate) const TRACK_PEAK: &str = "REPLAYGAIN_TRACK_PEAK";
pub(crate) const ALBUM_GAIN: &str = "REPLAYGAIN_ALBUM_GAIN";
pub(crate) const ALBUM_PEAK: &str = "REPLAYGAIN_ALBUM_PEAK";
pub(crate) const REFERENCE_LEVEL: &str = "REPLAYGAIN_REFERENCE_LEVEL";

pub(crate) const DECIBEL_SUFFIX: &str = "dB";

// the loudness a ReplayGain gain brings a track to
pub(crate) const DEFAULT_REFERENCE_LEVEL_DB: f64 = 89.0;

pub(crate) fn is_same_key(key: &str, wanted: &str) -> bool {
    // MP4 puts the key behind a namespace, `com.apple.iTunes:replaygain_track_gain`
    let name = key.rsplit(':').next().unwrap_or(key);
    name.len() == wanted.len()
        && name
            .bytes()
            .zip(wanted.bytes())
            .all(|(have, want)| have.eq_ignore_ascii_case(&want) || (have == b'-' && want == b'_'))
}

// the spelling FLAC, Vorbis, APE and ID3 files use for a ReplayGain tag, `None` for any other tag
pub(crate) fn replay_gain_key(tag: &Tag) -> Option<&'static str> {
    let key = tag.key();
    [
        TRACK_GAIN,
        TRACK_PEAK,
        ALBUM_GAIN,
        ALBUM_PEAK,
        REFERENCE_LEVEL,
    ]
    .into_iter()
    .find(|wanted| is_same_key(&key, wanted))
}

pub(crate) fn is_replay_gain_tag(tag: &Tag) -> bool {
    replay_gain_key(tag).is_some()
}

// the key and text a container writes, `None` for any other tag and for a value that is no number
pub(crate) fn written_replay_gain(tag: &Tag) -> Option<(&'static str, String)> {
    let key = replay_gain_key(tag)?;
    let value = tag.value_string();
    let value = value.trim();
    let number = without_unit(value);
    finite_number(number)?;
    let is_peak = [TRACK_PEAK, ALBUM_PEAK].contains(&key);
    let lacks_unit = !is_peak && number.len() == value.len();
    let text = match lacks_unit {
        true => format!("{number} {DECIBEL_SUFFIX}"),
        false => String::from(value),
    };
    Some((key, text))
}

// a gain is written with its unit, `-6.54 dB`, and a peak without
fn without_unit(value: &str) -> &str {
    let number_len = value.len().saturating_sub(DECIBEL_SUFFIX.len());
    match value.split_at_checked(number_len) {
        Some((number, unit)) if unit.eq_ignore_ascii_case(DECIBEL_SUFFIX) => number.trim_end(),
        _ => value,
    }
}

fn finite_number(text: &str) -> Option<f64> {
    text.parse::<f64>().ok().filter(|n| n.is_finite())
}

pub(crate) fn tag_number(tags: &TagList, wanted: &str) -> Option<f64> {
    let tag = tags
        .tags()
        .iter()
        .find(|tag| is_same_key(&tag.key(), wanted))?;
    finite_number(without_unit(tag.value_string().trim()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_spellings_of_files_and_of_gst() {
        let tags: TagList = [
            Tag::from_key_value("REPLAYGAIN_TRACK_GAIN", "-6.54 dB"),
            Tag::from_key_value("replaygain-track-peak", "0.25"),
            Tag::Freeform {
                namespace: "com.apple.iTunes".into(),
                key: "replaygain_album_gain".into(),
                value: "+2.5dB".into(),
            },
            Tag::from_key_value("replaygain_album_peak", "é"),
        ]
        .into_iter()
        .collect();
        assert_eq!(tag_number(&tags, TRACK_GAIN), Some(-6.54));
        assert_eq!(tag_number(&tags, TRACK_PEAK), Some(0.25));
        assert_eq!(tag_number(&tags, ALBUM_GAIN), Some(2.5));
        assert_eq!(tag_number(&tags, ALBUM_PEAK), None);
        assert_eq!(tag_number(&tags, REFERENCE_LEVEL), None);
    }
}
