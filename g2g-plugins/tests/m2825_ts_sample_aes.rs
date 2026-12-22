// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "hls")]

#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/sample_aes_fixture.rs"]
mod sample_aes_fixture;

use g2g_core::{MultiInputElement, PropError, PropValue};
use g2g_plugins::sampleaesdecrypt::SampleAesDecrypt;
use g2g_plugins::tsmuxn::TsMux;

use hls_mux_fixture::h264_caps;
use sample_aes_fixture::{
    aac_caps, assert_streams_encrypted, decrypt, demux, encrypting_mux, unit_bytes, CLEAR_TS, IV,
    KEY,
};

// Apple's audio_setup_information for the fixture's AAC: 'zaac', priming 0,
// version 1, then the 2-byte AudioSpecificConfig of 44.1 kHz mono AAC-LC
const AAC_AUDIO_SETUP: [u8; 14] = [
    b'a', b'p', b'a', b'd', b'z', b'a', b'a', b'c', 0, 0, 1, 2, 0x12, 0x08,
];

#[tokio::test]
async fn encrypted_samples_decrypt_back_to_the_clear_stream() {
    let clear = demux(&std::fs::read(CLEAR_TS).unwrap());
    let muxed: Vec<u8> = encrypting_mux(&clear)
        .await
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect();
    let encrypted = demux(&muxed);

    assert_streams_encrypted(&encrypted.streams);
    assert!(
        muxed
            .windows(AAC_AUDIO_SETUP.len())
            .any(|w| w == AAC_AUDIO_SETUP),
        "the AAC stream's registration descriptor carries its audio setup"
    );
    assert!(muxed.windows(4).any(|w| w == b"zavc"));
    assert!(muxed.windows(4).any(|w| w == b"aacd"));

    assert_eq!(encrypted.video.len(), clear.video.len());
    assert_eq!(encrypted.audio.len(), clear.audio.len());
    assert_ne!(unit_bytes(&encrypted.video), unit_bytes(&clear.video));
    assert_ne!(unit_bytes(&encrypted.audio), unit_bytes(&clear.audio));

    let video = decrypt(
        SampleAesDecrypt::new(KEY, IV),
        &h264_caps(),
        &encrypted.video,
    )
    .await;
    let audio = decrypt(
        SampleAesDecrypt::new(KEY, IV),
        &aac_caps(),
        &encrypted.audio,
    )
    .await;
    assert_eq!(
        video,
        unit_bytes(&clear.video),
        "video decrypts to the clear AUs"
    );
    assert_eq!(
        audio,
        unit_bytes(&clear.audio),
        "audio decrypts to the clear frames"
    );
}

#[test]
fn a_key_without_an_iv_is_refused() {
    let mut mux = TsMux::new(1);
    mux.set_property("encryption-key", PropValue::Str("00".repeat(16)))
        .unwrap();
    assert!(mux.configure_pipeline(0, &h264_caps()).is_err());
    assert_eq!(
        mux.set_property("encryption-iv", PropValue::Str("00".repeat(15))),
        Err(PropError::Value),
        "an IV is 32 hex digits"
    );
}
