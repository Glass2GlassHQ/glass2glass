// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;
#[path = "common/mxf_klvs.rs"]
mod mxf_klvs;

use launch::{fixture, launch, launch_path, registry, try_run};
use mxf_klvs::{header_set, item, klvs};

const GENERIC_SOUND_DESCRIPTOR: u8 = 0x42;
const AES3_DESCRIPTOR: u8 = 0x47;
const ESSENCE_CONTAINER: u16 = 0x3004;
const SOUND_CODING: u16 = 0x3d06;

fn sound_key(element_type: u8) -> [u8; 16] {
    [
        0x06,
        0x0e,
        0x2b,
        0x34,
        0x01,
        0x02,
        0x01,
        0x01,
        0x0d,
        0x01,
        0x03,
        0x01,
        0x16,
        0x01,
        element_type,
        0x01,
    ]
}

struct Remuxed {
    file: Vec<u8>,
    sound: Vec<u8>,
}

async fn remuxed(source: &str, mux: &str) -> Result<Remuxed, String> {
    let name = format!("g2g-m3077-{}-{source}", std::process::id());
    let path = std::env::temp_dir().join(name);
    let location = launch_path(&path);
    try_run(
        &registry(),
        &format!(
            "filesrc location={} ! mxfdemux name=d  d.audio_0 ! {mux} ! filesink location={location}",
            fixture(source)
        ),
    )
    .await?;
    let sound = launch(&format!(
        "filesrc location={location} ! mxfdemux name=d  d.audio_0"
    ))
    .await;
    let file = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    Ok(Remuxed {
        file,
        sound: sound.concat(),
    })
}

fn units_with(file: &[u8], key: [u8; 16]) -> usize {
    klvs(file)
        .iter()
        .filter(|(_, found, _)| *found == key)
        .count()
}

#[tokio::test]
async fn alaw_is_described_as_gst_describes_it() {
    const SOURCE: &str = "mxf_alaw_gst.mxf";
    let written = remuxed(SOURCE, "mxfmux").await.unwrap();
    let ours = header_set(&written.file, GENERIC_SOUND_DESCRIPTOR).unwrap();
    let source = std::fs::read(fixture(SOURCE)).unwrap();
    let theirs = header_set(&source, GENERIC_SOUND_DESCRIPTOR).unwrap();
    for tag in [ESSENCE_CONTAINER, SOUND_CODING] {
        assert!(item(&theirs, tag).is_some());
        assert_eq!(item(&ours, tag), item(&theirs, tag), "{tag:#x}");
    }
    // 4800 samples at 8 kHz in 25 edit units a second
    assert_eq!(units_with(&written.file, sound_key(0x08)), 15);
    let expected = std::fs::read(fixture("mxf_alaw_gst.mxf.a.data")).unwrap();
    assert!(written.sound == expected);
}

#[tokio::test]
async fn pcm_is_stored_as_aes3_when_asked() {
    const SOURCE: &str = "mxf_mpeg2_pcm.mxf";
    const AES3_FRAME_WRAPPED: [u8; 16] = [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x01, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x06, 0x03,
        0x00,
    ];
    let aes3 = remuxed(SOURCE, "mxfmux sound-mapping=aes3").await.unwrap();
    let descriptor = header_set(&aes3.file, AES3_DESCRIPTOR).unwrap();
    assert_eq!(
        item(&descriptor, ESSENCE_CONTAINER),
        Some(AES3_FRAME_WRAPPED.as_slice())
    );
    let units = units_with(&aes3.file, sound_key(0x03));
    assert!(units > 0);

    let wave = remuxed(SOURCE, "mxfmux").await.unwrap();
    assert_eq!(units_with(&wave.file, sound_key(0x01)), units);
    assert!(header_set(&wave.file, AES3_DESCRIPTOR).is_none());
    assert!(aes3.sound == wave.sound);
}

#[tokio::test]
async fn sound_that_no_aes3_sample_fits_is_refused() {
    let line = |mux: &str| {
        format!("audiotestsrc num-buffers=2 ! audioconvert ! audio/x-raw,format=S32LE ! {mux} ! fakesink")
    };
    assert!(try_run(&registry(), &line("mxfmux")).await.is_ok());
    for mux in ["mxfmux sound-mapping=aes3", "mxfmux sound-mapping=aes"] {
        assert!(try_run(&registry(), &line(mux)).await.is_err(), "{mux}");
    }
}
