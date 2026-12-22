// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "mp4-cenc"))]

#[path = "common/g2g_launch.rs"]
mod g2g_launch;
use g2g_launch::{launch, written_bytes};

const KEY: &str = "00112233445566778899aabbccddeeff";
const KID: &str = "0123456789abcdef0123456789abcdef";

struct Stream {
    // what reads the fixture up to the muxer
    source: &'static str,
    fixture: &'static str,
    qtdemux_name: &'static str,
}

const STREAMS: [Stream; 3] = [
    Stream {
        source: "typefind ! ac3parse",
        fixture: "ac3_stereo_48000.ac3",
        qtdemux_name: "ac3",
    },
    Stream {
        source: "typefind ! ac3parse",
        fixture: "eac3_5_1_48000.eac3",
        qtdemux_name: "eac3",
    },
    Stream {
        source: "oggdemux",
        fixture: "opus_stereo_48k.opus",
        qtdemux_name: "opus",
    },
];

#[test]
fn encrypted_audio_is_read_as_the_format_its_frma_names() {
    for Stream {
        source,
        fixture,
        qtdemux_name,
    } in STREAMS
    {
        let mux = |properties: &str, file_name: &str| {
            written_bytes(
                &format!(
                    "filesrc location={}/tests/fixtures/{fixture} ! {source} ! mp4mux {properties}",
                    env!("CARGO_MANIFEST_DIR")
                ),
                file_name,
            )
        };
        let demux = |file_name: &str, properties: &str| {
            format!(
                "filesrc location={}/{file_name} ! qtdemux stream={qtdemux_name} {properties}",
                env!("CARGO_TARGET_TMPDIR")
            )
        };
        let clear_name = format!("m2953_{qtdemux_name}.mp4");
        mux("", &clear_name);
        let clear = written_bytes(
            &demux(&clear_name, ""),
            &format!("m2953_{qtdemux_name}.clear"),
        );
        assert!(!clear.is_empty());
        for scheme in ["cenc", "cbcs"] {
            let name = format!("m2953_{qtdemux_name}_{scheme}.mp4");
            let encrypted = mux(
                &format!("encryption-scheme={scheme} encryption-key={KEY} encryption-kid={KID}"),
                &name,
            );
            assert!(encrypted.windows(4).any(|window| window == b"enca"));
            let decrypted = written_bytes(
                &demux(&name, &format!("decryption-key={KEY}")),
                &format!("{name}.decrypted"),
            );
            assert!(decrypted == clear, "{qtdemux_name} {scheme}");
        }
        // with the entry read as AAC, a line that asks for AAC would build
        let as_aac = format!(
            "filesrc location={}/m2953_{qtdemux_name}_cenc.mp4 ! qtdemux stream=aac decryption-key={KEY} ! fakesink",
            env!("CARGO_TARGET_TMPDIR")
        );
        assert!(
            !launch(&[], &as_aac).status.success(),
            "{qtdemux_name} is not AAC"
        );
    }
}
