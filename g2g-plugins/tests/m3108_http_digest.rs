// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "http-client-sink")]

use g2g_core::{G2gError, HardwareError};
use g2g_plugins::checksumsink::digest_hex;
use g2g_plugins::httpclientsink::HttpClientSink;

#[path = "common/put_server.rs"]
mod put_server;
use put_server::{send_stream, serve, stream, Put};

const REALM: &str = "studio, live";
const FIRST_NONCE: &str = "dcd98b7102dd2f0e8b11d0f600bfb0c0";
const SECOND_NONCE: &str = "0123456789abcdef0123456789abcdef";
const UNAUTHORIZED: &str = "401 Unauthorized\r\n";

fn challenge(nonce: &str) -> String {
    format!(
        "{UNAUTHORIZED}WWW-Authenticate: Basic realm=\"{REALM}\"\r\n\
         WWW-Authenticate: Digest realm=\"{REALM}\", nonce=\"{nonce}\", qop=\"auth\", algorithm=MD5\r\n"
    )
}

fn parameter<'a>(authorization: &'a str, name: &str) -> &'a str {
    let (_, value) = authorization
        .split_once(&format!(" {name}="))
        .unwrap_or_else(|| panic!("{name} in {authorization}"));
    match value.strip_prefix('"') {
        Some(quoted) => quoted.split('"').next().unwrap(),
        None => value.split(',').next().unwrap(),
    }
}

fn md5(text: &str) -> String {
    digest_hex("md5", text.as_bytes())
}

// RFC 7616 section 3.4.1, for the user studio with the password s@fe
fn answers(put: &Put, nonce: &str) -> bool {
    let Some(authorization) = put
        .header("authorization")
        .filter(|header| header.starts_with("Digest "))
    else {
        return false;
    };
    let field = |name| parameter(authorization, name);
    let user_hash = md5(&format!("studio:{REALM}:s@fe"));
    let request_hash = md5(&format!("{}:{}", put.method, put.path));
    let expected = md5(&format!(
        "{user_hash}:{nonce}:{}:{}:auth:{request_hash}",
        field("nc"),
        field("cnonce")
    ));
    field("uri") == put.path && field("nonce") == nonce && field("response") == expected
}

fn nonce_count(put: &Put) -> u32 {
    let authorization = put.header("authorization").unwrap();
    u32::from_str_radix(parameter(authorization, "nc"), 16).unwrap()
}

fn sink(origin: &str, password: &str) -> HttpClientSink {
    let origin = origin.replace("http://", &format!("http://studio:{password}@"));
    HttpClientSink::new(&format!("{origin}/live/feed.ts?key=1")).unwrap()
}

#[tokio::test]
async fn a_digest_challenge_is_answered_and_kept() {
    let server = serve(|_, put| match answers(put, FIRST_NONCE) {
        true => "204 No Content\r\n".into(),
        false => challenge(FIRST_NONCE),
    });
    send_stream(&mut sink(&server.origin, "s%40fe"))
        .await
        .expect("the challenge is answered");
    let puts = server.puts();
    assert!(!answers(&puts[0], FIRST_NONCE));
    let accepted = &puts[1..];
    assert!(accepted.iter().all(|put| answers(put, FIRST_NONCE)));
    let counts: Vec<u32> = accepted.iter().map(nonce_count).collect();
    assert_eq!(counts, (1..=accepted.len() as u32).collect::<Vec<_>>());
    let received: Vec<u8> = accepted.iter().flat_map(|put| put.body.clone()).collect();
    assert!(received == stream(), "{} bytes received", received.len());
}

#[tokio::test]
async fn a_nonce_the_server_retires_is_replaced() {
    let server = serve(|index, put| {
        let accepted = match index {
            1 => answers(put, FIRST_NONCE),
            _ => answers(put, SECOND_NONCE),
        };
        match (accepted, index) {
            (true, _) => "204 No Content\r\n".into(),
            (false, 0) => challenge(FIRST_NONCE),
            (false, _) => challenge(SECOND_NONCE),
        }
    });
    send_stream(&mut sink(&server.origin, "s%40fe"))
        .await
        .expect("both nonces are answered");
    let received: Vec<u8> = server
        .puts()
        .iter()
        .enumerate()
        .filter(|(index, put)| {
            (*index == 1 && answers(put, FIRST_NONCE)) || answers(put, SECOND_NONCE)
        })
        .flat_map(|(_, put)| put.body.clone())
        .collect();
    assert!(received == stream(), "{} bytes received", received.len());
}

#[tokio::test]
async fn a_wrong_password_fails_the_run() {
    let refusing = serve(|_, _| challenge(FIRST_NONCE));
    assert_eq!(
        send_stream(&mut sink(&refusing.origin, "wrong")).await,
        Err(G2gError::Hardware(HardwareError::Http(401)))
    );
    assert_eq!(refusing.puts().len(), 2, "one answer per request");
}
