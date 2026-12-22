// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "mp4-cenc",
    feature = "dash",
    any(
        all(target_os = "linux", feature = "openh264"),
        all(target_os = "windows", feature = "mf-decode")
    )
))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/drm_fixture.rs"]
mod drm_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/http_routes.rs"]
mod http_routes;
#[path = "common/launch.rs"]
mod launch;

use std::path::Path;

use g2g_core::runtime::{parse_launch, ParseError};

use dash_fixture::{concat, work_dir};
use drm_fixture::{cmaf_track, KEY, KID};
use launch::{av_file, fixture, launch, registry, try_launch, try_launch_sinks, GPAC_FILES};

const SCHEMES: [&str; 2] = ["cenc", "cbcs"];
// decodebin builds the element after it once to read its caps, which uses up an appsink's channel registration
const APPSINK_SPACER: &str = "identity";

fn line_on(line: &str, file: &str, keys: &str) -> String {
    let line = line.replace("{file}", file).replace("{keys}", keys);
    format!("{line} ! {APPSINK_SPACER}")
}

#[tokio::test]
async fn decodebin_and_uridecodebin_decode_an_encrypted_mp4() {
    const DECODED: [&str; 5] = [
        "filesrc location={file} ! decodebin {keys}",
        "filesrc location={file} ! qtdemux ! decodebin {keys}",
        "filesrc location={file} ! decodebin name=d {keys} d.video_0",
        "uridecodebin uri=file://{path} {keys}",
        "uridecodebin name=d uri=file://{path} {keys} d.video_0",
    ];
    const PARSED: [&str; 1] = ["filesrc location={file} ! parsebin {keys}"];
    let dir = work_dir("m2858", "mp4");
    let clear = av_file(&dir, "none").await;
    for lines in [&DECODED[..], &PARSED] {
        let clear_buffers = launch(&line_on(lines[0], &clear, "")).await;
        assert!(!clear_buffers.is_empty(), "{}", lines[0]);
        for scheme in SCHEMES {
            let encrypted = av_file(&dir, scheme).await;
            let path = format!("/{}", encrypted.trim_start_matches('/'));
            for line in lines {
                let on = |keys: &str| line_on(&line.replace("{path}", &path), &encrypted, keys);
                for keys in [
                    format!("decryption-key={KEY}"),
                    format!("decryption-keys={KID}:{KEY}"),
                ] {
                    let line = on(&keys);
                    assert!(launch(&line).await == clear_buffers, "{line}");
                }
                assert!(try_launch(&on("")).await.is_err(), "{line}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_bins_decrypt_files_with_no_senc() {
    let clear = launch(&line_on(
        "filesrc location={file} ! decodebin",
        &fixture("av_h264_aac.mp4"),
        "",
    ))
    .await;
    assert!(!clear.is_empty());
    let keys = format!("decryption-keys={KID}:{KEY}");
    for file in GPAC_FILES {
        let path = fixture(file);
        for line in [
            String::from("filesrc location={file} ! decodebin {keys}"),
            String::from("filesrc location={file} ! decodebin name=d {keys} d.video_0"),
            format!(
                "uridecodebin uri=file:///{} {{keys}}",
                path.trim_start_matches('/')
            ),
        ] {
            assert!(
                launch(&line_on(&line, &path, &keys)).await == clear,
                "{line} {file}"
            );
            assert!(
                try_launch(&line_on(&line, &path, "")).await.is_err(),
                "{line} {file}"
            );
        }
    }
}

#[tokio::test]
async fn playbin_plays_an_encrypted_mp4_with_its_key() {
    let dir = work_dir("m2858", "playbin");
    let file = dir.join("video.mp4");
    std::fs::write(&file, concat(&cmaf_track("cbcs").await)).unwrap();
    let path = file.to_string_lossy().replace('\\', "/");
    let playbin = format!(
        "playbin uri=file:///{} video-sink=fakesink",
        path.trim_start_matches('/')
    );
    assert!(try_launch_sinks(&playbin).await.is_err());
    try_launch_sinks(&format!("{playbin} decryption-key={KEY}"))
        .await
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn decodebin_decodes_an_encrypted_dash_stream() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let clear = launch(&format!(
        "filesrc location={} ! decodebin ! {APPSINK_SPACER}",
        fixtures
            .join("av_h264_aac.mp4")
            .to_string_lossy()
            .replace('\\', "/")
    ))
    .await;
    assert!(!clear.is_empty());
    let dir = fixtures.join("shaka_dash_cenc");
    let origin =
        http_routes::serve(move |path| std::fs::read(dir.join(path.trim_start_matches('/'))).ok());
    for scheme in SCHEMES {
        let line = |keys: &str| {
            format!("dashsrc location={origin}/{scheme}/manifest.mpd ! decodebin {keys} ! {APPSINK_SPACER}")
        };
        let decoded = launch(&line(&format!("decryption-key={KEY}"))).await;
        assert!(decoded == clear, "{scheme}");
        assert!(try_launch(&line("")).await.is_err(), "{scheme}");
    }
}

#[test]
fn a_bin_refuses_keys_no_element_of_it_takes() {
    let clip = format!(
        "{}/tests/fixtures/h264_64x48_25fps_gop10.ts",
        env!("CARGO_MANIFEST_DIR").replace('\\', "/")
    );
    for line in [
        format!("filesrc location={clip} ! decodebin decryption-key={KEY} ! fakesink"),
        format!(
            "filesrc location={clip} ! decodebin name=d decryption-key={KEY} d.video_0 ! fakesink"
        ),
        format!(
            "playbin uri=file:///{} decryption-key={KEY}",
            clip.trim_start_matches('/')
        ),
        format!("videotestsrc num-buffers=1 ! decodebin decryption-key={KEY} ! fakesink"),
    ] {
        let error = parse_launch(&registry(), &line).unwrap_err();
        assert!(
            matches!(&error, ParseError::UnknownProperty { key, .. } if key == "decryption-key"),
            "{line}: {error}"
        );
    }
}
