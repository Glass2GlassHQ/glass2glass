// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::borrow::Cow;
use alloc::vec::Vec;

use g2g_core::{Tag, TagList};
use reqwest::header::HeaderMap;

pub(crate) const ICY_METADATA_REQUEST_HEADER: &str = "Icy-MetaData";
const ICY_INTERVAL_HEADER: &str = "icy-metaint";

// gst's tag for each header a station describes itself in
const STATION_TAGS: [(&str, &str); 3] = [
    ("icy-name", "organization"),
    ("icy-genre", "genre"),
    ("icy-url", "location"),
];

// gst's tag for each field of a metadata block
const METADATA_TAGS: [(&str, &str); 2] = [("StreamTitle", "title"), ("StreamUrl", "homepage")];

fn text(bytes: &[u8]) -> Cow<'_, str> {
    // stations with a pre-Unicode encoder send ISO-8859-1, whose bytes are the first 256 code points
    match core::str::from_utf8(bytes) {
        Ok(text) => Cow::Borrowed(text),
        Err(_) => bytes.iter().map(|&byte| char::from(byte)).collect(),
    }
}

pub(crate) fn station_tags(headers: &HeaderMap) -> TagList {
    STATION_TAGS
        .iter()
        .filter_map(|(header, key)| {
            let value = text(headers.get(*header)?.as_bytes());
            (!value.trim().is_empty()).then(|| Tag::from_key_value(key, value.trim()))
        })
        .collect()
}

// `StreamTitle='Artist - It's a title';StreamUrl='';`, padded with NULs
fn metadata_tags(block: &[u8]) -> TagList {
    const FIELD_START: &str = "='";
    const FIELD_END: &str = "';";
    let block = text(block);
    let mut rest = block.trim_end_matches('\0');
    let mut tags = TagList::new();
    while let Some((name, after)) = rest.split_once(FIELD_START) {
        // titles contain apostrophes, only one before a semicolon ends the field
        let (value, next) = after
            .split_once(FIELD_END)
            .unwrap_or((after.trim_end_matches('\''), ""));
        let known = METADATA_TAGS
            .iter()
            .find(|(field, _)| *field == name.trim());
        if let Some((_, key)) = known.filter(|_| !value.is_empty()) {
            tags.push(Tag::from_key_value(key, value));
        }
        rest = next;
    }
    tags
}

#[derive(Debug)]
enum Position {
    Audio { remaining: usize },
    Metadata { remaining: usize },
}

// takes the metadata block a SHOUTcast or Icecast server puts after every `interval` bytes of audio out of the body
#[derive(Debug)]
pub(crate) struct IcyDemux {
    interval: usize,
    position: Position,
    block: Vec<u8>,
}

impl IcyDemux {
    // `None` for a server that sends no metadata in the body
    pub(crate) fn from_headers(headers: &HeaderMap) -> Option<Self> {
        let interval = headers.get(ICY_INTERVAL_HEADER)?.to_str().ok()?;
        let interval = interval.trim().parse().ok().filter(|bytes| *bytes > 0)?;
        Some(Self {
            interval,
            position: Position::Audio {
                remaining: interval,
            },
            block: Vec::new(),
        })
    }

    // the audio of `body`, with the tags of each metadata block that ends in it added to `tags`
    pub(crate) fn audio_of(&mut self, mut body: &[u8], tags: &mut Vec<TagList>) -> Vec<u8> {
        const LENGTH_UNIT: usize = 16;
        let mut audio = Vec::with_capacity(body.len());
        while !body.is_empty() {
            match &mut self.position {
                Position::Audio { remaining: 0 } => {
                    self.position = Position::Metadata {
                        remaining: usize::from(body[0]) * LENGTH_UNIT,
                    };
                    body = &body[1..];
                }
                Position::Audio { remaining } => {
                    let (piece, rest) = body.split_at(body.len().min(*remaining));
                    audio.extend_from_slice(piece);
                    *remaining -= piece.len();
                    body = rest;
                }
                Position::Metadata { remaining } => {
                    let (piece, rest) = body.split_at(body.len().min(*remaining));
                    self.block.extend_from_slice(piece);
                    *remaining -= piece.len();
                    body = rest;
                }
            }
            if matches!(self.position, Position::Metadata { remaining: 0 }) {
                let block = metadata_tags(&self.block);
                if !block.is_empty() {
                    tags.push(block);
                }
                self.block.clear();
                self.position = Position::Audio {
                    remaining: self.interval,
                };
            }
        }
        audio
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;

    fn pairs(tags: &TagList) -> Vec<(String, String)> {
        tags.tags()
            .iter()
            .map(|tag| (tag.key().into(), tag.value_string().into()))
            .collect()
    }

    #[test]
    fn a_title_keeps_its_apostrophes_and_a_cut_field_its_text() {
        let tags = metadata_tags(b"StreamTitle='Guns N' Roses - Don't Cry';StreamUrl='';\0\0\0");
        assert_eq!(
            pairs(&tags),
            [("title".into(), "Guns N' Roses - Don't Cry".into())]
        );
        let tags = metadata_tags(b"StreamTitle='A';StreamUrl='http://a/b'");
        assert_eq!(pairs(&tags)[1], ("homepage".into(), "http://a/b".into()));
        assert!(metadata_tags(b"\0\0").is_empty());
    }

    #[test]
    fn latin1_titles_become_unicode() {
        let tags = metadata_tags(b"StreamTitle='Bj\xF6rk';");
        assert_eq!(pairs(&tags), [("title".into(), "Björk".into())]);
    }
}
