// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "http-client-sink")]

use g2g_core::runtime::parse_launch;
use g2g_core::{AsyncElement, G2gError, HardwareError, PropValue};
use g2g_plugins::httpclientsink::HttpClientSink;
use g2g_plugins::registry::default_registry;

#[path = "common/put_server.rs"]
mod put_server;
use put_server::{send_stream, serve, stream};

fn set(sink: &mut HttpClientSink, name: &str, value: PropValue) {
    sink.set_property(name, value).unwrap();
}

#[tokio::test]
async fn ranges_of_the_puts_join_into_the_stream() {
    let server = serve(|_, _| "201 Created\r\n".into());
    let mut sink = HttpClientSink::new(&format!(
        "{}/live/feed.ts",
        server.origin.replace("http://", "http://studio:s%40fe@")
    ))
    .unwrap();
    set(&mut sink, "cookies", PropValue::Str("token=xyz".into()));
    set(&mut sink, "user-agent", PropValue::Str("canary".into()));
    send_stream(&mut sink).await.expect("every PUT succeeds");

    let puts = server.puts();
    let mut received = Vec::new();
    for put in puts.iter() {
        let range = (!received.is_empty()).then(|| {
            let last = received.len() + put.body.len() - 1;
            format!("bytes {}-{last}/*", received.len())
        });
        assert_eq!(put.header("content-range"), range.as_deref());
        assert_eq!(
            (put.method.as_str(), put.path.as_str()),
            ("PUT", "/live/feed.ts")
        );
        assert_eq!(put.header("cookie"), Some("token=xyz"));
        assert_eq!(put.header("user-agent"), Some("canary"));
        // `studio:s@fe`
        assert_eq!(put.header("authorization"), Some("Basic c3R1ZGlvOnNAZmU="));
        received.extend_from_slice(&put.body);
    }
    assert!(received == stream(), "{} bytes received", received.len());
}

#[tokio::test]
async fn a_redirected_put_keeps_its_method_and_body_but_not_its_credentials() {
    let target = serve(|_, _| "200 OK\r\n".into());
    let location = format!("{}/moved", target.origin);
    let entry = serve(move |_, _| format!("302 Found\r\nLocation: {location}\r\n"));
    let mut sink = HttpClientSink::new(&format!("{}/feed", entry.origin)).unwrap();
    set(&mut sink, "user-id", PropValue::Str("studio".into()));
    send_stream(&mut sink)
        .await
        .expect("the redirect is followed");

    let puts = target.puts();
    let received: Vec<u8> = puts.iter().flat_map(|put| put.body.clone()).collect();
    assert!(received == stream(), "{} bytes received", received.len());
    assert!(puts
        .iter()
        .all(|put| put.method == "PUT" && put.path == "/moved"));
    assert!(puts.iter().all(|put| put.header("authorization").is_none()));
    assert!(entry.puts()[0].header("authorization").is_some());

    let mut sink = HttpClientSink::new(&format!("{}/feed", entry.origin)).unwrap();
    set(&mut sink, "automatic-redirect", PropValue::Bool(false));
    assert_eq!(
        send_stream(&mut sink).await,
        Err(G2gError::Hardware(HardwareError::Http(302)))
    );
}

#[tokio::test]
async fn a_failed_put_is_sent_again_until_the_retries_run_out() {
    let server = serve(|index, _| match index {
        0 => "503 Service Unavailable\r\n".into(),
        _ => "204 No Content\r\n".into(),
    });
    let mut sink = HttpClientSink::new(&server.origin).unwrap();
    set(&mut sink, "retries", PropValue::Int(1));
    set(&mut sink, "retry-delay", PropValue::Uint(1));
    send_stream(&mut sink)
        .await
        .expect("the second try succeeds");
    let puts = server.puts();
    assert!(puts[0].body == puts[1].body, "the same body again");
    let received: Vec<u8> = puts[1..].iter().flat_map(|put| put.body.clone()).collect();
    assert!(received == stream(), "{} bytes received", received.len());

    let refusing = serve(|_, _| "403 Forbidden\r\n".into());
    let mut sink = HttpClientSink::new(&refusing.origin).unwrap();
    assert_eq!(
        send_stream(&mut sink).await,
        Err(G2gError::Hardware(HardwareError::Http(403)))
    );
    assert_eq!(refusing.puts().len(), 1, "no retry by default");
}

#[test]
fn gst_launch_lines_reach_the_element() {
    let registry = default_registry();
    parse_launch(
        &registry,
        "fakesrc ! souphttpclientsink location=http://127.0.0.1:1/feed user-id=a user-pw=b \
         proxy=http://127.0.0.1:2 proxy-id=c proxy-pw=d automatic-redirect=false retries=-1 \
         retry-delay=2 cookies=k=v user-agent=canary",
    )
    .expect("gst's element name and properties parse");
    let mut sink = HttpClientSink::default();
    assert!(sink
        .set_property("location", PropValue::Str("ftp://127.0.0.1/feed".into()))
        .is_err());
}
