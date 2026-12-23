// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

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

pub(crate) fn is_replay_gain_tag(tag: &Tag) -> bool {
    let key = tag.key();
    [
        TRACK_GAIN,
        TRACK_PEAK,
        ALBUM_GAIN,
        ALBUM_PEAK,
        REFERENCE_LEVEL,
    ]
    .iter()
    .any(|wanted| is_same_key(&key, wanted))
}

// a gain is written with its unit, `-6.54 dB`, and a peak without
pub(crate) fn tag_number(tags: &TagList, wanted: &str) -> Option<f64> {
    let tag = tags
        .tags()
        .iter()
        .find(|tag| is_same_key(&tag.key(), wanted))?;
    let value = tag.value_string();
    let value = value.trim();
    let number_len = value.len().saturating_sub(DECIBEL_SUFFIX.len());
    let number = match value.split_at_checked(number_len) {
        Some((number, unit)) if unit.eq_ignore_ascii_case(DECIBEL_SUFFIX) => number.trim_end(),
        _ => value,
    };
    number.parse::<f64>().ok().filter(|n| n.is_finite())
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
