// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::path::Path;

use crate::drm_fixture::{KEY, KID};
use crate::launch::{fixture, try_launch_sinks};

// av_h264_aac.mp4 encrypted under KEY by GPAC with no senc in the stbl, from tools/gpac-cenc-progressive-fixtures.sh
pub(crate) const GPAC_FILES: [&str; 3] = [
    "gpac_cenc_uuid_psec.mp4",
    "gpac_cbcs_uuid_psec.mp4",
    "gpac_cenc_senc_in_trak.mp4",
];

// av_h264_aac.mp4's tracks muxed by mp4mux under `scheme`, "none" for clear, as the path a launch line takes
pub(crate) async fn av_file(dir: &Path, scheme: &str) -> String {
    let file = dir
        .join(format!("{scheme}.mp4"))
        .to_string_lossy()
        .replace('\\', "/");
    let encryption = match scheme {
        "none" => String::new(),
        scheme => format!("encryption-scheme={scheme} encryption-key={KEY} encryption-kid={KID}"),
    };
    try_launch_sinks(&format!(
        "filesrc location={} ! qtdemux name=d d.video_0 ! m. d.audio_0 ! m. mp4mux name=m {encryption} ! filesink location={file}",
        fixture("av_h264_aac.mp4")
    ))
    .await
    .unwrap();
    file
}
