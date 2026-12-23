// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "aes")]

use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, FrameTiming, G2gError, PipelinePacket, PropError,
    PropValue,
};
use g2g_plugins::aescbc::AesCbc;
use g2g_plugins::textencoding::{hex_decode, hex_encode};

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

const KEY_128: &str = "000102030405060708090a0b0c0d0e0f";
const KEY_256: &str = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
const IV: &str = "f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff";
const PLAINTEXT_LEN: usize = 100;
const BUFFER_LEN: usize = 40;

// openssl enc -aes-128-cbc -K KEY_128 -iv IV, and gst's aesenc per-buffer-padding=false
const OPENSSL_128: &str = "fd6d13f56f1c8e510c5268ab3f0466d66d7ba17965145debc25966e8a96870a2fab4045020f5d60851f5a3f9a22d3f91b1e92f2e2bd210876d18540fdec1b714e495acf450baf519a069dc333a8629f3efb581482b0814e1ff3d2bff8d6e640bd197f9251d3606f7705855f7e4481b0c";
// openssl enc -aes-256-cbc -K KEY_256 -iv IV
const OPENSSL_256: &str = "1570fe04e7cc3accef8107127e292139ed160c48971985a93d1616f3c558b619ad097bd68d43479789202d95e49f88762ed87cc316a3d280735619aede7e1f60d401ea1b96da93e8ee1d937db6335c06fb163a571947d0041b00ed2f58a183e6f807448729373e48aab5930e3c70b38b";
// gst's aesenc on buffers of 40, 40 and 20 bytes
const GSTREAMER_PADDED_BUFFERS: [&str; 3] = [
    "fd6d13f56f1c8e510c5268ab3f0466d66d7ba17965145debc25966e8a96870a25eb542d6432a0acae30a39f25fe530ea",
    "95def482f5618c3728ed44f29b38be22d93221ef5cb60196523499c86ef5e41bf217c44748c397448252cc584c8b6701",
    "43fb9d6a2af12d7d58fc78a85635fda072af704b66dd206d6f68452309192e67",
];

fn plaintext() -> Vec<u8> {
    (0..PLAINTEXT_LEN).map(|at| (at * 7) as u8).collect()
}

fn set(element: &mut AesCbc, properties: &[(&str, PropValue)]) {
    for (name, value) in properties {
        element.set_property(name, value.clone()).unwrap();
    }
}

fn text(value: &str) -> PropValue {
    PropValue::Str(value.into())
}

fn aes_128(mut element: AesCbc) -> AesCbc {
    set(&mut element, &[("key", text(KEY_128)), ("iv", text(IV))]);
    element
}

fn whole_stream(mut element: AesCbc) -> AesCbc {
    set(
        &mut element,
        &[("per-buffer-padding", PropValue::Bool(false))],
    );
    element
}

fn configure(element: &mut AesCbc) -> Result<(), G2gError> {
    element
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Raw,
        })
        .map(|_| ())
}

fn buffer(bytes: &[u8]) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        bytes.to_vec(),
        FrameTiming::default(),
        0,
    ))
}

fn buffers(packets: &[PipelinePacket]) -> Vec<Vec<u8>> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                Some(frame.domain.as_system_slice().unwrap().to_vec())
            }
            _ => None,
        })
        .collect()
}

async fn run<'a>(
    mut element: AesCbc,
    input: impl IntoIterator<Item = &'a [u8]>,
) -> Result<Vec<Vec<u8>>, G2gError> {
    configure(&mut element)?;
    let mut sink = CollectSink::default();
    for bytes in input {
        element.process(buffer(bytes), &mut sink).await?;
    }
    element.process(PipelinePacket::Eos, &mut sink).await?;
    Ok(buffers(&sink.packets))
}

#[tokio::test]
async fn whole_stream_ciphertext_matches_openssl() {
    let encrypted = run(
        whole_stream(aes_128(AesCbc::encryptor())),
        plaintext().chunks(BUFFER_LEN),
    )
    .await
    .unwrap();
    assert_eq!(hex_encode(&encrypted.concat()), OPENSSL_128);
}

#[tokio::test]
async fn openssl_ciphertext_decrypts_from_any_buffer_size() {
    let ciphertext = hex_decode(OPENSSL_128).unwrap();
    for buffer_len in [1, 15, 16, 17, 32, ciphertext.len()] {
        let decrypted = run(
            whole_stream(aes_128(AesCbc::decryptor())),
            ciphertext.chunks(buffer_len),
        )
        .await
        .unwrap();
        assert_eq!(decrypted.concat(), plaintext(), "{buffer_len}");
    }
}

#[tokio::test]
async fn padded_buffers_match_gstreamer_in_both_directions() {
    let encrypted = run(aes_128(AesCbc::encryptor()), plaintext().chunks(BUFFER_LEN))
        .await
        .unwrap();
    let in_hex: Vec<String> = encrypted.iter().map(|buffer| hex_encode(buffer)).collect();
    assert_eq!(in_hex, GSTREAMER_PADDED_BUFFERS);

    let decrypted = run(
        aes_128(AesCbc::decryptor()),
        encrypted.iter().map(Vec::as_slice),
    )
    .await
    .unwrap();
    let expected: Vec<Vec<u8>> = plaintext().chunks(BUFFER_LEN).map(<[u8]>::to_vec).collect();
    assert_eq!(decrypted, expected);
}

#[tokio::test]
async fn a_serialized_iv_opens_the_aes_256_stream() {
    let options = [
        ("cipher", text("aes-256-cbc")),
        ("key", text(KEY_256)),
        ("serialize-iv", PropValue::Bool(true)),
    ];
    let mut encryptor = whole_stream(AesCbc::encryptor());
    set(&mut encryptor, &options);
    set(&mut encryptor, &[("iv", text(IV))]);
    let encrypted = run(encryptor, plaintext().chunks(BUFFER_LEN))
        .await
        .unwrap()
        .concat();
    assert_eq!(hex_encode(&encrypted), format!("{IV}{OPENSSL_256}"));

    let mut decryptor = whole_stream(AesCbc::decryptor());
    set(&mut decryptor, &options);
    // the first buffers end inside the IV
    let decrypted = run(decryptor, encrypted.chunks(5)).await.unwrap();
    assert_eq!(decrypted.concat(), plaintext());
}

#[tokio::test]
async fn damaged_ciphertext_fails_the_run() {
    let ciphertext = hex_decode(OPENSSL_128).unwrap();
    let truncated = &ciphertext[..ciphertext.len() - 1];
    let without_last_block = &ciphertext[..ciphertext.len() - 16];
    for damaged in [truncated, without_last_block] {
        for element in [
            aes_128(AesCbc::decryptor()),
            whole_stream(aes_128(AesCbc::decryptor())),
        ] {
            assert!(run(element, [damaged]).await.is_err());
        }
    }
    assert!(run(aes_128(AesCbc::decryptor()), [&[][..]]).await.is_err());
}

#[tokio::test]
async fn unusable_keys_are_refused_before_the_first_buffer() {
    let mut without_key = AesCbc::encryptor();
    set(&mut without_key, &[("iv", text(IV))]);
    let mut without_iv = AesCbc::encryptor();
    set(&mut without_iv, &[("key", text(KEY_128))]);
    let mut wrong_length = aes_128(AesCbc::encryptor());
    set(&mut wrong_length, &[("cipher", text("aes-256-cbc"))]);
    for mut element in [without_key, without_iv, wrong_length] {
        assert_eq!(configure(&mut element), Err(G2gError::NotConfigured));
    }
    assert_eq!(
        AesCbc::encryptor().set_property("key", text("0011")),
        Err(PropError::Value)
    );
}

#[tokio::test]
async fn a_flush_starts_the_stream_over() {
    let options = [
        ("cipher", text("aes-256-cbc")),
        ("key", text(KEY_256)),
        ("serialize-iv", PropValue::Bool(true)),
    ];
    let plaintext = plaintext();
    let ciphertext = hex_decode(&format!("{IV}{OPENSSL_256}")).unwrap();
    let mut encryptor = whole_stream(AesCbc::encryptor());
    set(&mut encryptor, &options);
    set(&mut encryptor, &[("iv", text(IV))]);
    let mut decryptor = whole_stream(AesCbc::decryptor());
    set(&mut decryptor, &options);

    for (mut element, input, expected) in [
        (encryptor, &plaintext, &ciphertext),
        (decryptor, &ciphertext, &plaintext),
    ] {
        configure(&mut element).unwrap();
        let mut sink = CollectSink::default();
        // the first pass stops inside a block
        for packet in [
            buffer(&input[..BUFFER_LEN]),
            PipelinePacket::Flush,
            buffer(input),
            PipelinePacket::Eos,
        ] {
            element.process(packet, &mut sink).await.unwrap();
        }
        let flush = sink
            .packets
            .iter()
            .position(|packet| matches!(packet, PipelinePacket::Flush))
            .expect("the flush is passed on");
        assert_eq!(&buffers(&sink.packets[flush..]).concat(), expected);
    }
}
