// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::path::PathBuf;

use g2g_core::clock::PipelineClock;
use g2g_core::runtime::{parse_launch, run_graph, ParseError};
use g2g_plugins::registry::default_registry;

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[cfg(any(
    all(feature = "udp-ingress", feature = "udp-egress"),
    feature = "srt",
    feature = "rtmp",
    feature = "http-src"
))]
fn named_property(
    graph: &g2g_core::graph::Graph<g2g_core::runtime::GraphNode>,
    name: &str,
    property: &str,
) -> (String, String) {
    let node = graph.node_by_name(name).expect("named stage");
    let element = graph.element(node).expect("stage element");
    let value = element
        .get_property(property)
        .expect("property is readable");
    (element.type_name().to_string(), value.to_string())
}

#[tokio::test]
async fn file_uris_at_both_ends_copy_the_file_at_their_decoded_paths() {
    let directory = std::env::temp_dir();
    let input = directory.join("m2769 copy in.ts");
    let output = directory.join("m2769 copy out.ts");
    std::fs::copy(fixture("aac_48000.ts"), &input).expect("stage the fixture");
    let file_uri =
        |path: &std::path::Path| format!("file://{}", path.display()).replace(' ', "%20");
    let line = format!("{} ! {}", file_uri(&input), file_uri(&output));
    let graph = parse_launch(&default_registry(), &line).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 4)
        .await
        .expect("pipeline runs");
    let copied = std::fs::read(&output).expect("filesink wrote the decoded path");
    let original = std::fs::read(&input).expect("staged fixture");
    std::fs::remove_file(&output).ok();
    std::fs::remove_file(&input).ok();
    assert_eq!(copied, original);
}

#[test]
fn file_uri_with_a_broken_escape_fails_to_parse() {
    let result = parse_launch(&default_registry(), "file:///tmp/clip%zz.ts ! fakesink");
    assert!(
        matches!(result, Err(ParseError::BadValue { ref key, .. }) if key == "location"),
        "{result:?}"
    );
}

#[cfg(all(feature = "udp-ingress", feature = "udp-egress"))]
#[test]
fn udp_uri_builds_udpsrc_first_and_udpsink_last() {
    let graph = parse_launch(
        &default_registry(),
        "udp://127.0.0.1:5600 name=in bytestream-format=mpegts ! udp://127.0.0.2:5602 name=out",
    )
    .expect("pipeline parses");
    let (source, address) = named_property(&graph, "in", "address");
    assert!(source.ends_with("UdpSrc"), "{source}");
    assert_eq!(address, "127.0.0.1");
    assert_eq!(named_property(&graph, "in", "port").1, "5600");
    let (sink, host) = named_property(&graph, "out", "host");
    assert!(sink.ends_with("UdpSink"), "{sink}");
    assert_eq!(host, "127.0.0.2");
    assert_eq!(
        named_property(&graph, "out", "uri").1,
        "udp://127.0.0.2:5602"
    );
}

#[cfg(feature = "srt")]
#[test]
fn srt_uri_builds_srtsrc_first_and_srtsink_last() {
    let graph = parse_launch(
        &default_registry(),
        "srt://:7001 name=in ! srt://127.0.0.1:7002 name=out",
    )
    .expect("pipeline parses");
    let (source, mode) = named_property(&graph, "in", "mode");
    assert!(source.ends_with("SrtSrc"), "{source}");
    assert_eq!(mode, "listener");
    let (sink, mode) = named_property(&graph, "out", "mode");
    assert!(sink.ends_with("SrtSink"), "{sink}");
    assert_eq!(mode, "caller");
}

#[cfg(feature = "rtmp")]
#[test]
fn rtmp_uri_builds_rtmpsrc_first_and_rtmpsink_last() {
    let played = "rtmp://127.0.0.1/live/in";
    let published = "rtmp://127.0.0.1/live/out";
    let graph = parse_launch(
        &default_registry(),
        &format!("{played} name=in ! {published} name=out"),
    )
    .expect("pipeline parses");
    let (source, location) = named_property(&graph, "in", "location");
    assert!(source.ends_with("RtmpSrc"), "{source}");
    assert_eq!(location, played);
    let (sink, location) = named_property(&graph, "out", "location");
    assert!(sink.ends_with("RtmpSink"), "{sink}");
    assert_eq!(location, published);
}

#[cfg(feature = "http-src")]
#[test]
fn https_uri_opening_a_chain_builds_httpsrc() {
    let uri = "https://example.com/live/segment.ts";
    let graph = parse_launch(&default_registry(), &format!("{uri} name=in ! fakesink"))
        .expect("pipeline parses");
    let (source, location) = named_property(&graph, "in", "location");
    assert!(source.ends_with("HttpSrc"), "{source}");
    assert_eq!(location, uri);
}
