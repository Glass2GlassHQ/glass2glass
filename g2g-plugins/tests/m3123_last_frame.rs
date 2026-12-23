// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::AudioFormat;
use g2g_plugins::ac3parse::Ac3Parse;
use g2g_plugins::mpegaudioparse::MpegAudioParse;

mod ffprobe;
mod parserfeed;
use ffprobe::fixture_path;
use parserfeed::feed;

const LEN_192K: usize = 768;
const LEN_448K: usize = 1_792;

// a 48 kHz stereo syncframe, `frame_size_code` is the frmsizecod of its bitrate
fn ac3_frame(frame_size_code: u8, len: usize) -> Vec<u8> {
    const BSID_8: u8 = 8 << 3;
    const STEREO: u8 = 2 << 5;
    let mut frame = vec![0x0B, 0x77, 0, 0, frame_size_code, BSID_8, STEREO];
    frame.resize(len, 0x55);
    frame
}

fn frame_192k() -> Vec<u8> {
    ac3_frame(20, LEN_192K)
}

fn frame_448k() -> Vec<u8> {
    ac3_frame(30, LEN_448K)
}

async fn ac3_sizes(bytes: &[u8]) -> Vec<usize> {
    feed(&mut Ac3Parse::new(), AudioFormat::Ac3, bytes)
        .await
        .sizes()
}

#[tokio::test]
async fn the_last_frame_before_another_bitrate_is_kept() {
    let stream = [frame_192k().repeat(3), frame_448k().repeat(3)].concat();
    let expected = [[LEN_192K; 3], [LEN_448K; 3]].concat();
    assert_eq!(ac3_sizes(&stream).await, expected);
}

#[tokio::test]
async fn the_last_frame_before_an_ape_tag_is_kept() {
    const ID3V1_LEN: usize = 128;
    let mut stream = std::fs::read(fixture_path("mp3_mono_44100_id3v1.mp3")).unwrap();
    let with_id3v1 = feed(&mut MpegAudioParse::new(), AudioFormat::Mp3, &stream).await;
    stream.truncate(stream.len() - ID3V1_LEN);
    // the header, one item and the footer mp3gain writes
    let block = |flags: u32| {
        let mut block = b"APETAGEX".to_vec();
        for field in [2_000, 57, 1, flags] {
            block.extend(field.to_le_bytes());
        }
        block.extend([0; 8]);
        block
    };
    stream.extend(block(0xA000_0000));
    stream.extend([2, 0, 0, 0, 0, 0, 0, 0]);
    stream.extend(b"MP3GAIN_MINMAX\0ab");
    stream.extend(block(0x8000_0000));
    let with_ape = feed(&mut MpegAudioParse::new(), AudioFormat::Mp3, &stream).await;
    assert!(with_id3v1.frames.len() > 2);
    assert_eq!(with_ape.sizes(), with_id3v1.sizes());
}

#[tokio::test]
async fn a_cut_frame_is_dropped_and_the_next_one_is_kept() {
    const CUT: usize = 100;
    let mut stream = frame_192k().repeat(5);
    stream.drain(2 * LEN_192K + 300..2 * LEN_192K + 300 + CUT);
    assert_eq!(ac3_sizes(&stream).await, [LEN_192K; 4]);
}

#[tokio::test]
async fn a_sync_word_inside_a_payload_is_refused_while_searching() {
    let mut aliased = frame_192k();
    let false_sync = frame_448k();
    aliased[300..310].copy_from_slice(&false_sync[..10]);
    // the search opens inside the first frame, ahead of the false sync word
    let stream = aliased.repeat(5).split_off(200);
    assert_eq!(ac3_sizes(&stream).await, [LEN_192K; 4]);
}
