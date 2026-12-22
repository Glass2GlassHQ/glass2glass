// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::path::Path;
use std::process::Command;

pub(crate) fn have_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok()
}

#[allow(dead_code)] // not every test file decrypts
pub(crate) fn framemd5(path: &Path, decryption_key: Option<&str>) -> String {
    let mut command = Command::new("ffmpeg");
    command.args(["-v", "error"]);
    if let Some(key) = decryption_key {
        command.args(["-decryption_key", key]);
    }
    let out = command
        .arg("-i")
        .arg(path)
        .args(["-map", "0", "-c", "copy", "-f", "framemd5", "-"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "ffmpeg reads {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}
