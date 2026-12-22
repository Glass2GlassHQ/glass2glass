// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::path::Path;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, G2gError, MultiInputElement, MultiOutputElement,
    MultiOutputSink, OutputSink, PropValue, PushOutcome,
};
use g2g_plugins::cenc::CencKeyHandle;
use g2g_plugins::hlssink::HlsSink;
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::textencoding::{base64_encode, hex_encode};

use crate::dash_fixture::{aac_caps, audio_access_units};
use crate::hls_mux_fixture::{bytestream, frame, NullSink};

pub(crate) const KEY: &str = "00112233445566778899aabbccddeeff";
pub(crate) const KID: &str = "102132435465768798a9bacbdcedfe0f";
pub(crate) const KID_BYTES: [u8; 16] = [
    0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f,
];
pub(crate) const WIDEVINE_SYSTEM_ID: [u8; 16] = [
    0xed, 0xef, 0x8b, 0xa9, 0x79, 0xd6, 0x4a, 0xce, 0xa3, 0xc8, 0x27, 0xdc, 0xd5, 0x1d, 0x21, 0xed,
];
pub(crate) const COMMON_SYSTEM_ID: [u8; 16] = [
    0x10, 0x77, 0xef, 0xec, 0xc0, 0xb2, 0x4d, 0x02, 0xac, 0xe3, 0x3c, 0x1e, 0x52, 0xe2, 0xfb, 0x4b,
];
pub(crate) const TARGET_DURATION_SECS: u64 = 1;
const FRAGMENT_MS: u64 = 100;
pub(crate) const WIDEVINE_URN: &str = "urn:uuid:edef8ba9-79d6-4ace-a3c8-27dcd51d21ed";
pub(crate) const PLAYREADY_URN: &str = "urn:uuid:9a04f079-9840-4286-ab92-e65be0885f95";

// Shaka Packager's boxes for KID, from tools/drm-pssh-fixtures.sh
pub(crate) fn widevine_pssh() -> Vec<u8> {
    fixture("widevine.pssh")
}

pub(crate) fn playready_pssh() -> Vec<u8> {
    fixture("playready.pssh")
}

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

pub(crate) fn encrypting_mux(scheme: &str, pssh: &[u8]) -> Mp4MuxN {
    let mut mux = Mp4MuxN::new(1)
        .with_cmaf(true)
        .with_fragment_duration_ms(1000);
    for (name, value) in [
        ("encryption-scheme", scheme),
        ("encryption-key", KEY),
        ("encryption-kid", KID),
    ] {
        mux.set_property(name, PropValue::Str(value.into()))
            .unwrap();
    }
    mux.set_property("encryption-pssh", PropValue::Str(base64_encode(pssh)))
        .unwrap();
    mux
}

pub(crate) struct PortCapture(Vec<Vec<u8>>);

impl MultiOutputSink for PortCapture {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        _port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            self.0
                .push(frame.domain.require_system_slice("test").unwrap().to_vec());
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        1
    }
}

#[derive(Default)]
pub(crate) struct ByteQueue(pub(crate) Vec<Vec<u8>>);

impl OutputSink for ByteQueue {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            self.0
                .push(frame.domain.as_system_slice().unwrap().to_vec());
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

pub(crate) async fn demux_first_stream(file: &[u8], keys: Option<CencKeyHandle>) -> Vec<Vec<u8>> {
    try_demux_first_stream(file, keys).await.unwrap()
}

pub(crate) async fn try_demux_first_stream(
    file: &[u8],
    keys: Option<CencKeyHandle>,
) -> Result<Vec<Vec<u8>>, G2gError> {
    let video = forwardable_streams(file).remove(0);
    let mut demux = Mp4DemuxN::new(vec![Mp4Port {
        track_id: video.track_id,
        caps: video.caps,
    }]);
    if let Some(keys) = keys {
        demux = demux.with_cenc_key_handle(keys);
    }
    demux
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut out = PortCapture(Vec::new());
    let bytes = Frame::from_system_bytes(file.to_vec(), FrameTiming::default(), 0);
    demux
        .process(PipelinePacket::DataFrame(bytes), &mut out)
        .await?;
    demux.process(PipelinePacket::Eos, &mut out).await?;
    Ok(out.0)
}

pub(crate) fn hls_sink(dir: &Path) -> HlsSink {
    let at = |name: &str| dir.join(name).to_string_lossy().into_owned();
    HlsSink::new(at("seg%05d.m4s"))
        .with_playlist_location(at("index.m3u8"))
        .with_init_location(at("init.mp4"))
        .with_target_duration(TARGET_DURATION_SECS)
        .with_playlist_length(0)
        .with_max_files(0)
}

pub(crate) async fn package_hls(
    sink: &mut HlsSink,
    track: &[(Vec<u8>, FrameTiming)],
) -> Result<(), G2gError> {
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))?;
    for (bytes, timing) in track {
        sink.process(frame(bytes.clone(), *timing), &mut NullSink)
            .await?;
    }
    sink.process(PipelinePacket::Eos, &mut NullSink).await
}

// av_h264_aac.mp4's video track: its caps and timed access units
pub(crate) async fn video_source() -> (Caps, Vec<(Vec<u8>, FrameTiming)>) {
    let file = fixture("av_h264_aac.mp4");
    let video = forwardable_streams(&file).remove(0);
    let mut demux = Mp4DemuxN::new(vec![Mp4Port {
        track_id: video.track_id,
        caps: video.caps.clone(),
    }]);
    demux
        .configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    struct Timed(Vec<(Vec<u8>, FrameTiming)>, Option<Caps>);
    impl MultiOutputSink for Timed {
        fn poll_push_to(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            _port: usize,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            match packet_slot.take() {
                Some(PipelinePacket::CapsChanged(caps)) => self.1 = Some(caps),
                Some(PipelinePacket::DataFrame(frame)) => self.0.push((
                    frame.domain.require_system_slice("test").unwrap().to_vec(),
                    frame.timing,
                )),
                _ => {}
            }
            core::task::Poll::Ready(Ok(PushOutcome::Accepted))
        }

        fn port_count(&self) -> usize {
            1
        }
    }
    let mut out = Timed(Vec::new(), None);
    let bytes = Frame::from_system_bytes(file, FrameTiming::default(), 0);
    demux
        .process(PipelinePacket::DataFrame(bytes), &mut out)
        .await
        .unwrap();
    demux.process(PipelinePacket::Eos, &mut out).await.unwrap();
    (out.1.unwrap_or(video.caps), out.0)
}

fn clear_key_cmaf_mux(scheme: &str) -> Mp4MuxN {
    let mut mux = Mp4MuxN::new(1)
        .with_cmaf(true)
        .with_fragment_duration_ms(FRAGMENT_MS);
    if scheme != "none" {
        for (name, value) in [
            ("encryption-scheme", scheme),
            ("encryption-key", KEY),
            ("encryption-kid", KID),
        ] {
            mux.set_property(name, PropValue::Str(value.into()))
                .unwrap();
        }
    }
    mux
}

pub(crate) async fn cmaf_track(scheme: &str) -> Vec<(Vec<u8>, FrameTiming)> {
    let (caps, access_units) = video_source().await;
    crate::dash_fixture::mux(clear_key_cmaf_mux(scheme), &caps, &access_units).await
}

pub(crate) const SECOND_KEY: [u8; 16] = [0x5a; 16];
pub(crate) const SECOND_KID: [u8; 16] = [0xa5; 16];
pub(crate) const CRYPTO_PERIOD_MS: u64 = 1000;
// 40 ms access units: two one-second fragments, one per crypto period
pub(crate) const ROTATION_ACCESS_UNITS: usize = 50;

pub(crate) fn key_pairs() -> String {
    format!(
        "{KID}:{KEY},{}:{}",
        hex_encode(&SECOND_KID),
        hex_encode(&SECOND_KEY)
    )
}

// a version 1 Widevine pssh listing one key id, with an empty data field
pub(crate) fn widevine_v1_pssh(kid: [u8; 16]) -> Vec<u8> {
    let mut payload = vec![1, 0, 0, 0];
    payload.extend_from_slice(&WIDEVINE_SYSTEM_ID);
    payload.extend_from_slice(&1u32.to_be_bytes());
    payload.extend_from_slice(&kid);
    payload.extend_from_slice(&0u32.to_be_bytes());
    let mut pssh = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
    pssh.extend_from_slice(b"pssh");
    pssh.extend_from_slice(&payload);
    pssh
}

pub(crate) fn rotating_mux(scheme: &str, keys: &str, pssh: &[u8]) -> Mp4MuxN {
    let mut mux = crate::dash_fixture::cmaf_mux();
    for (name, value) in [
        ("encryption-scheme", scheme),
        ("encryption-keys", keys),
        ("encryption-pssh", &base64_encode(pssh)),
    ] {
        mux.set_property(name, PropValue::Str(value.into()))
            .unwrap();
    }
    mux.set_property("crypto-period-duration", PropValue::Uint(CRYPTO_PERIOD_MS))
        .unwrap();
    mux
}

pub(crate) fn both_widevine_boxes() -> Vec<u8> {
    [widevine_v1_pssh(KID_BYTES), widevine_v1_pssh(SECOND_KID)].concat()
}

pub(crate) async fn rotating_track(scheme: &str) -> Vec<(Vec<u8>, FrameTiming)> {
    crate::dash_fixture::mux(
        rotating_mux(scheme, &key_pairs(), &both_widevine_boxes()),
        &aac_caps(),
        &audio_access_units(ROTATION_ACCESS_UNITS),
    )
    .await
}
