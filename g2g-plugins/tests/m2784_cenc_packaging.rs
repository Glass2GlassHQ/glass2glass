// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash", feature = "hls"))]

#[path = "common/dash_fixture.rs"]
mod dash_fixture;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;
#[path = "common/http_routes.rs"]
mod http_routes;

use std::path::Path;

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, G2gError, MultiInputElement, MultiOutputElement,
    MultiOutputSink, OutputSink, PropValue, PushOutcome,
};
use g2g_plugins::cenc::new_key_handle;
use g2g_plugins::hlssink::HlsSink;
use g2g_plugins::hlssrc::HlsSrc;
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::mpd::MP4_PROTECTION_SCHEME;
use g2g_plugins::textencoding::base64_decode;

use dash_fixture::{dash_sink, package, read_mpd, work_dir};
use hls_mux_fixture::{bytestream, frame, NullSink};

const KEY: &str = "00112233445566778899aabbccddeeff";
const KID: &str = "102132435465768798a9bacbdcedfe0f";
const KEY_BYTES: [u8; 16] = [
    0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
];
const KID_BYTES: [u8; 16] = [
    0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f,
];
const KID_UUID: &str = "10213243-5465-7687-98a9-bacbdcedfe0f";
const COMMON_SYSTEM_URN: &str = "urn:uuid:1077efec-c0b2-4d02-ace3-3c1e52e2fb4b";
const KEY_FILE: &str = "k.key";
const TARGET_DURATION_SECS: u64 = 1;
const FRAGMENT_MS: u64 = 100;

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

struct PortCapture(Vec<Vec<u8>>);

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
struct ByteQueue(Vec<Vec<u8>>);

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

// av_h264_aac.mp4's video track: its caps and timed access units
async fn video_source() -> (Caps, Vec<(Vec<u8>, FrameTiming)>) {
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

fn cmaf_mux(scheme: &str) -> Mp4MuxN {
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

async fn cmaf_track(scheme: &str) -> Vec<(Vec<u8>, FrameTiming)> {
    let (caps, access_units) = video_source().await;
    dash_fixture::mux(cmaf_mux(scheme), &caps, &access_units).await
}

async fn demux_video(file: &[u8], keys: Option<g2g_plugins::cenc::CencKeyHandle>) -> Vec<Vec<u8>> {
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
        .await
        .unwrap();
    demux.process(PipelinePacket::Eos, &mut out).await.unwrap();
    out.0
}

fn hls_sink(dir: &Path) -> HlsSink {
    let at = |name: &str| dir.join(name).to_string_lossy().into_owned();
    HlsSink::new(at("seg%05d.m4s"))
        .with_playlist_location(at("index.m3u8"))
        .with_init_location(at("init.mp4"))
        .with_target_duration(TARGET_DURATION_SECS)
        .with_playlist_length(0)
        .with_max_files(0)
}

async fn package_hls(sink: &mut HlsSink, track: &[(Vec<u8>, FrameTiming)]) -> Result<(), G2gError> {
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))?;
    for (bytes, timing) in track {
        sink.process(frame(bytes.clone(), *timing), &mut NullSink)
            .await?;
    }
    sink.process(PipelinePacket::Eos, &mut NullSink).await
}

#[tokio::test]
async fn hlssrc_plays_a_cbcs_hls_stream_back_to_the_clear_access_units() {
    let dir = work_dir("m2784", "hls");
    let clear = demux_video(&dash_fixture::concat(&cmaf_track("none").await), None).await;
    let mut sink = hls_sink(&dir);
    sink.set_property("key-uri", PropValue::Str(KEY_FILE.into()))
        .unwrap();
    package_hls(&mut sink, &cmaf_track("cbcs").await)
        .await
        .unwrap();
    std::fs::write(dir.join(KEY_FILE), KEY_BYTES).unwrap();

    let playlist = std::fs::read_to_string(dir.join("index.m3u8")).unwrap();
    let key_tag = format!("#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"{KEY_FILE}\",KEYID=0x{KID}");
    assert!(playlist.contains(&key_tag), "{playlist}");

    let served = dir.clone();
    let url = http_routes::serve(move |path| {
        std::fs::read(served.join(path.trim_start_matches('/'))).ok()
    });
    let keys = new_key_handle();
    let mut src = HlsSrc::new(format!("{url}/index.m3u8")).with_sample_aes_key_handle(keys.clone());
    src.configure_pipeline(&bytestream(ByteStreamEncoding::IsoBmff))
        .unwrap();
    let mut queue = ByteQueue::default();
    src.run(&mut queue).await.unwrap();
    let played = demux_video(&queue.0.concat(), Some(keys)).await;
    assert_eq!(played, clear);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn hlssink_refuses_what_it_cannot_signal() {
    let dir = work_dir("m2784", "hls-refusals");
    let without_key_uri = package_hls(&mut hls_sink(&dir), &cmaf_track("cbcs").await).await;
    assert!(without_key_uri.is_err());

    let mut sink = hls_sink(&dir);
    sink.set_property("key-uri", PropValue::Str(KEY_FILE.into()))
        .unwrap();
    assert!(package_hls(&mut sink, &cmaf_track("cenc").await)
        .await
        .is_err());

    let mut ts_sink = hls_sink(&dir);
    ts_sink
        .set_property("key-uri", PropValue::Str(KEY_FILE.into()))
        .unwrap();
    assert!(ts_sink
        .configure_pipeline(&bytestream(ByteStreamEncoding::MpegTs))
        .is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_mpd_names_the_scheme_key_id_and_original_codec() {
    for scheme in ["cenc", "cbcs"] {
        let dir = work_dir("m2784", scheme);
        let mut sink = dash_sink(&dir, 1, TARGET_DURATION_SECS);
        package(&mut sink, &[cmaf_track(scheme).await]).await;
        let mpd = read_mpd(&dir);
        let set = &mpd.periods[0].adaptation_sets[0];
        let representation = &set.representations[0];
        assert!(representation
            .codecs
            .as_deref()
            .unwrap()
            .starts_with("avc1."));
        let protections = &set.content_protections;
        let mp4protection = protections
            .iter()
            .find(|p| p.scheme_id_uri == MP4_PROTECTION_SCHEME)
            .unwrap();
        assert_eq!(mp4protection.value.as_deref(), Some(scheme));
        assert_eq!(mp4protection.default_kid.as_deref(), Some(KID_UUID));
        let common = protections
            .iter()
            .find(|p| p.scheme_id_uri == COMMON_SYSTEM_URN)
            .unwrap();
        let pssh = base64_decode(common.pssh.as_deref().unwrap()).unwrap();
        assert_eq!(&pssh[4..8], b"pssh");
        assert!(pssh.windows(16).any(|w| w == KID_BYTES));
        let mpd_text = std::fs::read_to_string(dir.join("dash.mpd")).unwrap();
        assert!(!mpd_text.contains(KEY), "the MPD never carries the key");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
