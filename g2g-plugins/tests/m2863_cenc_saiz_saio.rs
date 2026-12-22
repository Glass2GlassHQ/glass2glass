// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "mp4-cenc")]

#[path = "common/cenc_fixture.rs"]
mod cenc_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use std::time::Duration;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::SeekController;
use g2g_core::{
    G2gError, MultiInputElement, MultiOutputElement, MultiOutputSink, PropValue, PushOutcome,
};
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use g2g_plugins::mp4muxn::Mp4MuxN;

use cenc_fixture::{av_source, demux, fixture, frame_bytes, mux, try_demux};

const KEY: &str = "00112233445566778899aabbccddeeff";
const KID: &str = "102132435465768798a9bacbdcedfe0f";
const KEY_BYTES: [u8; 16] = [
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
];
const KID_BYTES: [u8; 16] = [
    0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f,
];
// tools/gpac-cenc-progressive-fixtures.sh encrypts CLEAR
const CLEAR: &str = "av_h264_aac.mp4";
const GPAC_FILES: [&str; 3] = [
    "gpac_cenc_uuid_psec.mp4",
    "gpac_cbcs_uuid_psec.mp4",
    "gpac_cenc_senc_in_trak.mp4",
];
const SCHEMES: [&str; 2] = ["cenc", "cbcs"];
const SENC_ENTRIES_AT: usize = 16;
// the 64-bit offset of a version 1 saio without an aux_info_type
const SAIO_OFFSET_AT: usize = 16;

fn box_starts(file: &[u8], kind: &[u8; 4]) -> Vec<usize> {
    file.windows(4)
        .enumerate()
        .filter(|(_, window)| window == kind)
        .map(|(at, _)| at - 4)
        .collect()
}

fn box_size(file: &[u8], at: usize) -> usize {
    u32::from_be_bytes(file[at..at + 4].try_into().unwrap()) as usize
}

// saiz and saio stay, and the entries stay where they were
fn without_senc_type(file: &[u8]) -> Vec<u8> {
    let mut renamed = file.to_vec();
    for senc in box_starts(file, b"senc") {
        renamed[senc + 4..senc + 8].copy_from_slice(b"free");
    }
    renamed
}

// moves each senc's entries to a trailing free box and leaves saio as their only locator
fn aux_info_past_the_media(file: &[u8]) -> Vec<u8> {
    let mut moved = file.to_vec();
    for (saio, senc) in box_starts(file, b"saio")
        .into_iter()
        .zip(box_starts(file, b"senc"))
    {
        let entries = &file[senc + SENC_ENTRIES_AT..senc + box_size(file, senc)];
        moved.extend_from_slice(&(entries.len() as u32 + 8).to_be_bytes());
        moved.extend_from_slice(b"free");
        let offset = moved.len() as u64;
        moved.extend_from_slice(entries);
        moved[saio + SAIO_OFFSET_AT..saio + SAIO_OFFSET_AT + 8]
            .copy_from_slice(&offset.to_be_bytes());
        moved[senc + 4..senc + 8].copy_from_slice(b"free");
        moved[senc + 8..senc + box_size(file, senc)].fill(0);
    }
    moved
}

async fn progressive_file(encryption: &[(&str, &str)], faststart: bool) -> Vec<u8> {
    let mut muxer = Mp4MuxN::new(2)
        .with_fragmented(false)
        .with_faststart(faststart);
    for (name, value) in encryption {
        muxer
            .set_property(name, PropValue::Str(String::from(*value)))
            .unwrap();
    }
    mux(muxer, &av_source().await).await.unwrap().concat()
}

async fn encrypted_file(scheme: &str, faststart: bool) -> Vec<u8> {
    let encryption = [
        ("encryption-scheme", scheme),
        ("encryption-key", KEY),
        ("encryption-kid", KID),
    ];
    progressive_file(&encryption, faststart).await
}

#[derive(Default)]
struct Ports(Vec<Vec<Vec<u8>>>);

impl MultiOutputSink for Ports {
    fn port_count(&self) -> usize {
        self.0.len()
    }

    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            self.0[port].push(frame.domain.as_system_slice().unwrap().to_vec());
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

// feeds the file as a seekable source of known length does, in small chunks
async fn stream(file: &[u8], takes_seeks_after_end: bool) -> Vec<Vec<Vec<u8>>> {
    const CHUNK_LEN: usize = 512;
    let ports: Vec<Mp4Port> = forwardable_streams(file)
        .into_iter()
        .map(|stream| Mp4Port {
            track_id: stream.track_id,
            caps: stream.caps,
        })
        .collect();
    let mut out = Ports(vec![Vec::new(); ports.len()]);
    let mut demux = Mp4DemuxN::new(ports).with_cenc_keys(&[(KID_BYTES, KEY_BYTES)]);
    let app = SeekController::new();
    if takes_seeks_after_end {
        app.enable_seeks_after_end();
    }
    let upstream = SeekController::new();
    upstream.set_stream_len(file.len() as u64);
    MultiOutputElement::set_seek(&mut demux, app, upstream.clone());
    let mut at = 0;
    loop {
        if let Some(seek) = upstream.take_seek(Ok) {
            demux
                .process(PipelinePacket::Flush, &mut out)
                .await
                .unwrap();
            at = seek.start as usize;
        }
        if at == file.len() {
            break;
        }
        let end = file.len().min(at + CHUNK_LEN);
        let chunk = Frame::from_system_bytes(file[at..end].to_vec(), FrameTiming::default(), 0);
        demux
            .process(PipelinePacket::DataFrame(chunk), &mut out)
            .await
            .unwrap();
        at = end;
    }
    // with seeks after the end, Eos holds the demuxer until the app seeks
    let ended = tokio::time::timeout(
        Duration::from_millis(200),
        demux.process(PipelinePacket::Eos, &mut out),
    )
    .await;
    if let Ok(result) = ended {
        result.unwrap();
    }
    out.0
}

#[tokio::test]
async fn gpac_files_without_a_senc_in_the_stbl_decrypt() {
    let clear = frame_bytes(&demux(&fixture(CLEAR), &[]).await);
    assert!(clear.iter().all(|track| !track.is_empty()));
    for name in GPAC_FILES {
        let file = fixture(name);
        let has_senc = !box_starts(&file, b"senc").is_empty();
        assert_eq!(has_senc, name.contains("senc"), "{name}");
        let decrypted = demux(&file, &[(KID_BYTES, KEY_BYTES)]).await;
        assert_eq!(frame_bytes(&decrypted), clear, "{name}");
        assert_eq!(stream(&file, false).await, clear, "{name} streamed");
        assert!(try_demux(&file, &[]).await.is_err(), "{name}");
    }
}

#[tokio::test]
async fn aux_info_is_found_in_the_moov_and_past_the_media() {
    let clear = frame_bytes(&demux(&progressive_file(&[], false).await, &[]).await);
    for scheme in SCHEMES {
        for faststart in [false, true] {
            let file = encrypted_file(scheme, faststart).await;
            for file in [without_senc_type(&file), aux_info_past_the_media(&file)] {
                assert!(box_starts(&file, b"senc").is_empty());
                for takes_seeks_after_end in [false, true] {
                    assert_eq!(
                        stream(&file, takes_seeks_after_end).await,
                        clear,
                        "{scheme} faststart={faststart} seeks={takes_seeks_after_end}"
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn aux_boxes_that_lie_fail_the_parse() {
    let keys = [(KID_BYTES, KEY_BYTES)];
    let file = without_senc_type(&encrypted_file("cenc", true).await);
    let saio = box_starts(&file, b"saio")[0];
    let saiz = box_starts(&file, b"saiz")[0];
    let offset_at = saio + SAIO_OFFSET_AT..saio + SAIO_OFFSET_AT + 8;
    let entry_count_at = saio + 12..saio + 16;
    let sample_count_at = saiz + 13..saiz + 17;
    let past_the_end = (file.len() as u64).to_be_bytes();
    let patches: [(std::ops::Range<usize>, &[u8]); 5] = [
        (offset_at.clone(), &past_the_end),
        (offset_at, &[0xff; 8]),
        (entry_count_at.clone(), &[0; 4]),
        (entry_count_at, &[0xff; 4]),
        (sample_count_at, &[0xff; 4]),
    ];
    assert!(try_demux(&file, &keys).await.is_ok());
    for (at, bytes) in patches {
        let mut lying = file.clone();
        lying[at.clone()].copy_from_slice(bytes);
        assert_eq!(
            try_demux(&lying, &keys).await.unwrap_err(),
            G2gError::CapsMismatch,
            "{at:?} = {bytes:?}"
        );
    }
}
