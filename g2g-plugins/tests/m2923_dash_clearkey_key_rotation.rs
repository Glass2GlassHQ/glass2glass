// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "mp4-cenc", feature = "dash"))]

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
#[path = "common/license_server.rs"]
mod license_server;

use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::task::{Context, Poll};

use g2g_core::frame::PipelinePacket;
use g2g_core::runtime::SourceLoop;
use g2g_core::{ByteStreamEncoding, G2gError, OutputSink, PropValue, PushOutcome};
use g2g_plugins::clearkey::CLEAR_KEY_URN;
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::textencoding::{hex_decode, hex_encode};

use drm_fixture::{demux_first_stream, KEY, KID};
use launch::{launch, try_launch};
use license_server::{base64url, license_server, requested_kids};

const SCHEMES: [&str; 2] = ["cenc", "cbcs"];
const CRYPTO_PERIODS: usize = 3;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/shaka_dash_key_rotation")
}

// Shaka Packager rotates a raw key and its id left by one byte per crypto period
fn of_period(first: &str, period: usize) -> String {
    let mut bytes = hex_decode(first).unwrap();
    bytes.rotate_left(period);
    hex_encode(&bytes)
}

fn kid_of_period(period: usize) -> String {
    base64url(&of_period(KID, period))
}

// answers a request with the keys of the first `licensed_periods` crypto periods it names
fn rotating_license_server(licensed_periods: usize) -> (String, Receiver<String>) {
    license_server(move |request| {
        let requested = requested_kids(request);
        let keys: Vec<serde_json::Value> = (0..licensed_periods)
            .filter(|period| requested.contains(&kid_of_period(*period)))
            .map(|period| {
                serde_json::json!({
                    "kty": "oct",
                    "kid": kid_of_period(period),
                    "k": base64url(&of_period(KEY, period)),
                })
            })
            .collect();
        ("200 OK", serde_json::json!({ "keys": keys }).to_string())
    })
}

fn serve(scheme: &str, license_url: &str) -> String {
    let dir = fixtures().join(scheme);
    let descriptor = format!(
        r#"<ContentProtection schemeIdUri="{CLEAR_KEY_URN}"><l:Laurl xmlns:l="https://dashif.org/CPS">{license_url}</l:Laurl></ContentProtection><Representation "#
    );
    let mpd = std::fs::read_to_string(dir.join("manifest.mpd")).unwrap();
    assert!(!mpd.contains("default_KID"));
    let mpd = mpd.replacen("<Representation ", &descriptor, 1);
    let origin = http_routes::serve(move |path| match path {
        "/manifest.mpd" => Some(mpd.clone().into_bytes()),
        path => std::fs::read(dir.join(path.trim_start_matches('/'))).ok(),
    });
    format!("{origin}/manifest.mpd")
}

#[tokio::test]
async fn each_crypto_periods_license_decrypts_it() {
    let clear = std::fs::read(fixtures().join("clear.mp4")).unwrap();
    let clear = demux_first_stream(&clear, None).await;
    assert_eq!(clear.len(), 15);
    for scheme in SCHEMES {
        for low_latency in [false, true] {
            let (license_url, requests) = rotating_license_server(CRYPTO_PERIODS);
            let url = serve(scheme, &license_url);
            let line = format!("dashsrc location={url} low-latency={low_latency} ! fmp4demux");
            assert_eq!(launch(&line).await, clear, "{scheme} {low_latency}");
            let requested: Vec<Vec<String>> = requests
                .try_iter()
                .map(|request| requested_kids(&request))
                .collect();
            let one_per_period: Vec<Vec<String>> = (0..CRYPTO_PERIODS)
                .map(|period| vec![kid_of_period(period)])
                .collect();
            assert_eq!(requested, one_per_period, "{scheme} {low_latency}");
        }
    }
}

#[tokio::test]
async fn a_crypto_period_without_a_license_is_refused() {
    let (license_url, requests) = rotating_license_server(CRYPTO_PERIODS - 1);
    let url = serve("cenc", &license_url);
    assert!(try_launch(&format!("dashsrc location={url} ! fmp4demux"))
        .await
        .is_err());
    assert_eq!(requests.try_iter().count(), CRYPTO_PERIODS);
}

// counts the license requests answered ahead of each buffer
struct LicensesAhead {
    requests: Receiver<String>,
    licensed: Vec<String>,
    per_buffer: Vec<usize>,
}

impl OutputSink for LicensesAhead {
    fn poll_push(
        &mut self,
        _cx: &mut Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(_)) = packet_slot.take() {
            self.licensed
                .extend(self.requests.try_iter().flat_map(|r| requested_kids(&r)));
            self.per_buffer.push(self.licensed.len());
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

#[tokio::test]
async fn a_segment_leaves_dashsrc_after_its_license_arrives() {
    for low_latency in [false, true] {
        let (license_url, requests) = rotating_license_server(CRYPTO_PERIODS);
        let mut source = DashSrc::new(serve("cenc", &license_url));
        source
            .set_property("low-latency", PropValue::Bool(low_latency))
            .unwrap();
        assert!(source.share_content_keys().is_some());
        source
            .configure_pipeline(&hls_mux_fixture::bytestream(ByteStreamEncoding::IsoBmff))
            .unwrap();
        let mut sink = LicensesAhead {
            requests,
            licensed: Vec::new(),
            per_buffer: Vec::new(),
        };
        source.run(&mut sink).await.unwrap();
        // the init segment, then one fragment per crypto period
        assert_eq!(sink.per_buffer, [0, 1, 2, 3], "low latency {low_latency}");
    }
}
