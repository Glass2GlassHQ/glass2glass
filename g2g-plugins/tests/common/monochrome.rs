// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::framemd5_common::{ffmpeg_frame_md5s, frame_md5};

// checks the luma against ffmpeg's gray frames, and that the chroma has no color
pub(crate) fn assert_monochrome_pictures(nv12: &[&[u8]], fixture: &str) {
    const NO_COLOR: u8 = 128;
    let path = format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"));
    let expected = ffmpeg_frame_md5s(&path);
    let planes = nv12
        .iter()
        .map(|picture| picture.split_at(expected.frame_size));
    let (luma, chroma): (Vec<_>, Vec<_>) = planes.unzip();
    let luma: Vec<String> = luma.into_iter().map(frame_md5).collect();
    assert_eq!(luma, expected.md5s, "{fixture}");
    assert!(
        chroma.concat().iter().all(|&sample| sample == NO_COLOR),
        "{fixture}: chroma"
    );
}
