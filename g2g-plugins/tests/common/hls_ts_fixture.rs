// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use g2g_plugins::textencoding::hex_encode;

use crate::sample_aes_fixture::{demux, mux, Demuxed, CLEAR_TS, IV};

pub(crate) const FIRST_KEY_FILE: &str = "first.key";
pub(crate) const FIRST_KEY: [u8; 16] = *b"the first ts key";
pub(crate) const SECOND_KEY_FILE: &str = "second.key";
pub(crate) const SECOND_KEY: [u8; 16] = *b"the second tskey";
const MEDIA_SEQUENCE: u64 = 7;
const NO_KEY_TAG: &str = "#EXT-X-KEY:METHOD=NONE\n";
const VIDEO_TS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h264_64x48_25fps_gop10.ts"
);
const MASTER: &str =
    "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=100000,CODECS=\"avc1.64000a,mp4a.40.2\"\nindex.m3u8\n";

// one media segment and the tags ahead of it
#[derive(Clone)]
pub(crate) struct TsSegment {
    pub(crate) tags: String,
    pub(crate) bytes: Vec<u8>,
}

pub(crate) fn key_tag(key_file: &str, iv: Option<[u8; 16]>) -> String {
    let iv = iv.map_or(String::new(), |iv| format!(",IV=0x{}", hex_encode(&iv)));
    format!("#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"{key_file}\"{iv}\n")
}

// CLEAR_TS's audio beside 4:2:0 video, since its 4:4:4 video plays in few decoders
pub(crate) fn clear_units() -> Demuxed {
    let audio = demux(&std::fs::read(CLEAR_TS).unwrap());
    Demuxed {
        video: demux(&std::fs::read(VIDEO_TS).unwrap()).video,
        ..audio
    }
}

// the clear units muxed, encrypted under a key and an IV when there is one
pub(crate) async fn ts_bytes(encryption: Option<([u8; 16], [u8; 16])>) -> Vec<u8> {
    mux(&clear_units(), encryption)
        .await
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect()
}

// RFC 8216 5.2: the media sequence number, big-endian, is the IV of a key line without one
fn sequence_iv(segment: u64) -> [u8; 16] {
    u128::from(MEDIA_SEQUENCE + segment).to_be_bytes()
}

// a clear lead, two segments with an IV each from their sequence number, another key, then clear again
pub(crate) async fn changing_segments() -> Vec<TsSegment> {
    let mut segments = Vec::new();
    for (tags, encryption) in [
        (String::new(), None),
        (
            key_tag(FIRST_KEY_FILE, None),
            Some((FIRST_KEY, sequence_iv(1))),
        ),
        (String::new(), Some((FIRST_KEY, sequence_iv(2)))),
        (key_tag(SECOND_KEY_FILE, Some(IV)), Some((SECOND_KEY, IV))),
        (String::from(NO_KEY_TAG), None),
    ] {
        segments.push(TsSegment {
            tags,
            bytes: ts_bytes(encryption).await,
        });
    }
    segments
}

pub(crate) async fn clear_segments(count: usize) -> Vec<TsSegment> {
    let segment = TsSegment {
        tags: String::new(),
        bytes: ts_bytes(None).await,
    };
    vec![segment; count]
}

// the origin's URL, which serves index.m3u8, master.m3u8 and both key files
pub(crate) fn serve_playlist(segments: Vec<TsSegment>) -> String {
    let mut playlist =
        format!("#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:{MEDIA_SEQUENCE}\n");
    for (index, segment) in segments.iter().enumerate() {
        playlist.push_str(&format!("{}#EXTINF:1.0,\n{index}.ts\n", segment.tags));
    }
    playlist.push_str("#EXT-X-ENDLIST\n");
    crate::http_routes::serve(move |path| {
        let file = path.trim_start_matches('/');
        match file {
            "index.m3u8" => Some(playlist.clone().into_bytes()),
            "master.m3u8" => Some(MASTER.as_bytes().to_vec()),
            FIRST_KEY_FILE => Some(FIRST_KEY.to_vec()),
            SECOND_KEY_FILE => Some(SECOND_KEY.to_vec()),
            _ => {
                let index: usize = file.strip_suffix(".ts")?.parse().ok()?;
                Some(segments.get(index)?.bytes.clone())
            }
        }
    })
}
