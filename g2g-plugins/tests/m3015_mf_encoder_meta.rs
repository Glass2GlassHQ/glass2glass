// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "windows", feature = "mf-encode", feature = "metadata"))]

#[path = "common/encoder_meta.rs"]
mod encoder_meta;
use encoder_meta::{assert_meta_stays_on_its_picture, nv12_caps};

use g2g_core::{AsyncElement, G2gError, VideoCodec};
use g2g_plugins::mfencode::MfEncode;

async fn check_encoder(new_encoder: fn() -> MfEncode) {
    let codec = new_encoder().codec();
    if let Err(G2gError::Hardware(_)) = new_encoder().configure_pipeline(&nv12_caps()) {
        eprintln!("skipping: no usable {codec:?} encoder MFT on this host");
        return;
    }
    assert_meta_stays_on_its_picture(new_encoder(), codec).await;
}

#[tokio::test]
async fn the_software_encoder_keeps_captions_on_their_picture() {
    check_encoder(MfEncode::new).await;
}

#[tokio::test]
async fn a_hardware_encoder_keeps_captions_on_their_picture() {
    check_encoder(|| MfEncode::new().with_hardware()).await;
}

#[tokio::test]
async fn an_h265_encoder_keeps_captions_on_their_picture() {
    check_encoder(|| MfEncode::new().with_codec(VideoCodec::H265)).await;
}
