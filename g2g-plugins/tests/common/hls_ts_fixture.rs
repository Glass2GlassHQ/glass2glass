// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use g2g_plugins::textencoding::hex_encode;

use crate::sample_aes_fixture::{demux, mux, CLEAR_TS};

pub(crate) const FIRST_KEY_FILE: &str = "first.key";
pub(crate) const FIRST_KEY: [u8; 16] = *b"the first ts key";
pub(crate) const SECOND_KEY_FILE: &str = "second.key";
pub(crate) const SECOND_KEY: [u8; 16] = *b"the second tskey";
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

// av_h264_aac44100.ts muxed again, encrypted under a key and an IV when there is one
pub(crate) async fn ts_bytes(encryption: Option<([u8; 16], [u8; 16])>) -> Vec<u8> {
    mux(&demux(&std::fs::read(CLEAR_TS).unwrap()), encryption)
        .await
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect()
}

// the origin's URL, which serves index.m3u8, master.m3u8 and both key files
pub(crate) fn serve_playlist(media_sequence: u64, segments: Vec<TsSegment>) -> String {
    let mut playlist =
        format!("#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:{media_sequence}\n");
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
