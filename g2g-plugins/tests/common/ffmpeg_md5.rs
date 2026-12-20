// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::path::Path;
use std::process::Command;

// the md5 of what ffmpeg decodes from one stream of `path`
pub(crate) fn ffmpeg_stream_md5(path: &Path, stream: usize) -> String {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", &format!("0:{stream}"), "-f", "md5", "-"])
        .output()
        .expect("ffmpeg starts");
    assert!(
        out.status.success(),
        "ffmpeg reads {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}
