// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::runtime::{parse_launch, ParseError};
use g2g_plugins::registry::default_registry;

const DNXHR: &[u8] = include_bytes!("fixtures/mxf_dnxhr.mxf");
// SMPTE ST 2019-4: the VC-3 essence container, up to the byte that names VC-3
const VC3_CONTAINER: [u8; 14] = [
    0x06, 0x0E, 0x2B, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x0D, 0x01, 0x03, 0x01, 0x02, 0x11,
];
const UNKNOWN_ESSENCE: u8 = 0x7E;

fn without_a_readable_track() -> Vec<u8> {
    let mut file = DNXHR.to_vec();
    let mut at = 0;
    while at + VC3_CONTAINER.len() <= file.len() {
        if file[at..at + VC3_CONTAINER.len()] == VC3_CONTAINER {
            file[at + VC3_CONTAINER.len() - 1] = UNKNOWN_ESSENCE;
        }
        at += 1;
    }
    file
}

fn launch_error(tag: &str, line: impl Fn(&str) -> String) -> ParseError {
    let path = std::env::temp_dir().join(format!("g2g-m3296-{tag}-{}.mxf", std::process::id()));
    std::fs::write(&path, without_a_readable_track()).expect("the file is written");
    let line = line(&path.display().to_string().replace('\\', "/"));
    let parsed = parse_launch(&default_registry(), &line);
    std::fs::remove_file(&path).ok();
    match parsed {
        Err(error) => error,
        Ok(_) => panic!("`{line}` builds a graph"),
    }
}

#[test]
fn a_named_decodebin_refuses_a_file_without_a_readable_track() {
    launch_error("decodebin", |path| {
        format!("filesrc location={path} ! decodebin name=d d. ! fakesink")
    });
}

#[test]
fn playbin_refuses_a_file_without_a_readable_track() {
    let error = launch_error("playbin", |path| {
        format!("playbin uri=file:///{}", path.trim_start_matches('/'))
    });
    assert!(
        matches!(&error, ParseError::NoStreamDecoder { codecs, .. } if codecs.len() == 1),
        "{error}"
    );
}
