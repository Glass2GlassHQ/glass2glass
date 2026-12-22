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

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::mpsc::{channel, Receiver};
use std::thread;

use g2g_plugins::clearkey::CLEAR_KEY_URN;
use g2g_plugins::textencoding::{base64_encode, hex_array, hex_decode, uuid_text};

use drm_fixture::{video_source, KEY, KID};
use launch::{launch, try_launch};

const SCHEMES: [&str; 2] = ["cenc", "cbcs"];
const LAURL_NAMESPACES: [&str; 2] = [
    "https://dashif.org/CPS",
    "http://dashif.org/guidelines/clearKey",
];

fn base64url(hex: &str) -> String {
    base64_encode(&hex_decode(hex).unwrap())
        .trim_end_matches('=')
        .replace('+', "-")
        .replace('/', "_")
}

fn license(kid: &str) -> String {
    format!(
        r#"{{"keys":[{{"kty":"oct","kid":"{}","k":"{}"}}],"type":"temporary"}}"#,
        base64url(kid),
        base64url(KEY)
    )
}

// answers every POST with `status` and `body`, and sends each request body on
fn license_server(status: &'static str, body: String) -> (String, Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/license", listener.local_addr().unwrap());
    let (requests, received) = channel();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request_line = String::new();
            reader.read_line(&mut request_line).unwrap();
            let mut content_length = 0;
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                if header.trim().is_empty() {
                    break;
                }
                if let Some(length) = header.to_lowercase().strip_prefix("content-length:") {
                    content_length = length.trim().parse().unwrap();
                }
            }
            let mut request = vec![0; content_length];
            reader.read_exact(&mut request).unwrap();
            assert!(request_line.starts_with("POST /license "), "{request_line}");
            let _ = requests.send(String::from_utf8(request).unwrap());
            // a client that stops reading an oversized body closes the socket
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    (url, received)
}

// the Shaka Packager stream of `scheme`, its MPD naming `license_url` for ClearKey
fn serve_with_license_url(scheme: &str, namespace: &str, license_url: &str) -> String {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/shaka_dash_cenc")
        .join(scheme);
    let descriptor = format!(
        r#"<ContentProtection schemeIdUri="{CLEAR_KEY_URN}" value="ClearKey1.0"><l:Laurl xmlns:l="{namespace}">{license_url}</l:Laurl></ContentProtection><Representation "#
    );
    let mpd = std::fs::read_to_string(dir.join("manifest.mpd")).unwrap();
    let with_license_url = mpd.replacen("<Representation ", &descriptor, 1);
    assert_ne!(mpd, with_license_url);
    let origin = http_routes::serve(move |path| match path {
        "/manifest.mpd" => Some(with_license_url.clone().into_bytes()),
        path => std::fs::read(dir.join(path.trim_start_matches('/'))).ok(),
    });
    format!("dashsrc location={origin}/manifest.mpd ! fmp4demux")
}

async fn source_access_units() -> Vec<Vec<u8>> {
    let (_, access_units) = video_source().await;
    access_units.into_iter().map(|(bytes, _)| bytes).collect()
}

#[tokio::test]
async fn the_license_for_the_mpds_key_id_decrypts_the_stream() {
    let source = source_access_units().await;
    for scheme in SCHEMES {
        for namespace in LAURL_NAMESPACES {
            let (license_url, requests) = license_server("200 OK", license(KID));
            let line = serve_with_license_url(scheme, namespace, &license_url);
            assert_eq!(launch(&line).await, source, "{scheme} {namespace}");
            let request: serde_json::Value =
                serde_json::from_str(&requests.recv().unwrap()).unwrap();
            assert_eq!(
                request,
                serde_json::json!({ "kids": [base64url(KID)], "type": "temporary" })
            );
            assert!(requests.try_recv().is_err(), "one request per key id");
        }
    }
}

#[tokio::test]
async fn a_stream_without_its_license_is_refused_unless_the_demuxer_has_the_key() {
    const OTHER_KID: &str = "ffffffffffffffffffffffffffffffff";
    let oversized = format!("{}{}", license(KID), " ".repeat(1024 * 1024));
    let source = source_access_units().await;
    for (status, body) in [
        ("403 Forbidden", license(KID)),
        ("200 OK", license(OTHER_KID)),
        ("200 OK", String::from("<html/>")),
        ("200 OK", oversized),
    ] {
        let (license_url, requests) = license_server(status, body);
        let line = serve_with_license_url("cenc", LAURL_NAMESPACES[0], &license_url);
        assert!(try_launch(&line).await.is_err());
        assert!(requests.try_recv().is_ok());
        assert_eq!(
            launch(&format!("{line} decryption-key={KEY}")).await,
            source
        );
    }
}

#[tokio::test]
async fn a_tile_set_requests_the_key_of_every_adaptation_set_it_plays() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/h265_tiles_dash_gpac");
    let (license_url, requests) = license_server("200 OK", license(KID));
    let mpd = std::fs::read_to_string(dir.join("tiles.mpd")).unwrap();
    let mut kids = Vec::new();
    let mut sets = mpd.split("<AdaptationSet");
    let mut with_license_urls = String::from(sets.next().unwrap());
    for (index, set) in sets.enumerate() {
        let kid = format!("{:032x}", index + 1);
        let uuid = uuid_text(&hex_array(&kid).unwrap());
        let descriptor = format!(
            r#"<ContentProtection schemeIdUri="{CLEAR_KEY_URN}" c:default_KID="{uuid}" xmlns:c="urn:mpeg:cenc:2013"><l:Laurl xmlns:l="{}">{license_url}</l:Laurl></ContentProtection><Representation "#,
            LAURL_NAMESPACES[0]
        );
        with_license_urls.push_str("<AdaptationSet");
        with_license_urls.push_str(&set.replacen("<Representation ", &descriptor, 1));
        kids.push(base64url(&kid));
    }
    assert_eq!(kids.len(), 5, "the tile base and four tiles");
    let origin = http_routes::serve(move |path| match path {
        "/tiles.mpd" => Some(with_license_urls.clone().into_bytes()),
        path => std::fs::read(dir.join(path.trim_start_matches('/'))).ok(),
    });
    launch(&format!("dashsrc location={origin}/tiles.mpd ! qtdemux")).await;
    let mut requested: Vec<String> = requests
        .try_iter()
        .flat_map(|request| {
            let request: serde_json::Value = serde_json::from_str(&request).unwrap();
            request["kids"].as_array().unwrap().clone()
        })
        .map(|kid| String::from(kid.as_str().unwrap()))
        .collect();
    requested.sort();
    kids.sort();
    assert_eq!(requested, kids);
}
