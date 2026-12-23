// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "json-lines")]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{block_on, parse_launch, run_graph};
use g2g_core::{AsyncElement, Caps, CapsSet, PipelineClock};
use g2g_plugins::jsongst::{JsonGstEnc, JsonGstParse};
use g2g_plugins::registry::default_registry;

const SECOND: u64 = 1_000_000_000;

fn json(format: Option<&str>) -> Caps {
    Caps::Json {
        format: format.map(String::from),
    }
}

fn buffer(bytes: &[u8], pts_ns: u64, duration_ns: u64) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        duration_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes.to_vec(), timing, 0))
}

#[derive(Debug, PartialEq)]
enum Sent {
    Caps(Caps),
    Gap(u64, u64),
    Buffer(String, u64, u64),
}

fn sent<E: AsyncElement>(
    element: &mut E,
    packets: impl IntoIterator<Item = PipelinePacket>,
) -> Vec<Sent> {
    let mut sink = CollectSink::default();
    for packet in packets {
        block_on(element.process(packet, &mut sink)).unwrap();
    }
    sink.packets
        .into_iter()
        .map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                let text = frame.domain.as_system_slice().unwrap().to_vec();
                Sent::Buffer(
                    String::from_utf8(text).unwrap(),
                    frame.timing.pts_ns,
                    frame.timing.duration_ns,
                )
            }
            PipelinePacket::CapsChanged(caps) => Sent::Caps(caps),
            PipelinePacket::Gap {
                pts_ns,
                duration_ns,
            } => Sent::Gap(pts_ns, duration_ns),
            other => panic!("{other:?}"),
        })
        .collect()
}

fn text(text: &str, pts_ns: u64, duration_ns: u64) -> Sent {
    Sent::Buffer(text.into(), pts_ns, duration_ns)
}

// the input and output of the test of gst's `jsongstenc`
#[test]
fn each_buffer_becomes_a_line_with_its_time() {
    let mut encoder = JsonGstEnc::new();
    encoder.configure_pipeline(&json(Some("test"))).unwrap();
    let input = [
        buffer(br#"{"foo":42}"#, 0, 2 * SECOND),
        buffer(b"[1.0,\n 12345678901234567890123]\n", 3 * SECOND, 0),
    ];
    assert_eq!(
        sent(&mut encoder, input),
        [
            Sent::Caps(json(None)),
            text("{\"Header\":{\"format\":\"test\"}}\n", 0, 0),
            text(
                "{\"Buffer\":{\"pts\":0,\"duration\":2000000000,\"data\":{\"foo\":42}}}\n",
                0,
                2 * SECOND
            ),
            text(
                "{\"Buffer\":{\"pts\":3000000000,\"duration\":null,\"data\":[1.0,  12345678901234567890123]}}\n",
                3 * SECOND,
                0
            ),
        ]
    );
    let not_json = buffer(b"{\"foo\":", 0, 0);
    let mut sink = CollectSink::default();
    assert!(block_on(encoder.process(not_json, &mut sink)).is_err());
}

#[test]
fn lines_become_timed_buffers_wherever_the_input_is_cut() {
    let lines = concat!(
        "{\"Header\":{\"format\":\"test\"}}\n",
        "{\"Buffer\":{\"pts\":0,\"duration\":2000000000,\"data\":{\"foo\":42, \"a\":1.0}}}\r\n",
        "\n",
        "{\"Header\":{\"format\":\"ignored\"}}\n",
        "{\"Buffer\":{\"pts\":3000000000,\"duration\":null,\"data\":\"\u{e9}\"}}",
    );
    let expected = [
        Sent::Caps(json(Some("test"))),
        text("{\"foo\":42, \"a\":1.0}", 0, 2 * SECOND),
        Sent::Gap(2 * SECOND, SECOND),
        text("\"\u{e9}\"", 3 * SECOND, 0),
    ];
    for piece in [1, 7, lines.len()] {
        let mut parser = JsonGstParse::new();
        parser.configure_pipeline(&json(None)).unwrap();
        let input = lines.as_bytes().chunks(piece);
        let input = input.map(|bytes| buffer(bytes, 0, 0));
        let packets = input.chain([PipelinePacket::Eos]);
        assert_eq!(sent(&mut parser, packets), expected, "in pieces of {piece}");
    }
}

#[test]
fn a_bad_line_is_an_error() {
    for line in [
        "{\"Buffer\":{\"pts\":-1,\"duration\":0,\"data\":1}}\n",
        "{\"Buffer\":{\"pts\":0,\"duration\":0}}\n",
        "{\"Footer\":{}}\n",
        "\u{0}\n",
    ] {
        let mut parser = JsonGstParse::new();
        parser.configure_pipeline(&json(None)).unwrap();
        let mut sink = CollectSink::default();
        let result = block_on(parser.process(buffer(line.as_bytes(), 0, 0), &mut sink));
        assert!(result.is_err(), "{line}");
    }
}

#[test]
fn json_caps_are_read_written_and_narrowed() {
    for (text, caps) in [
        ("application/x-json", json(None)),
        ("application/x-json,format=cea608", json(Some("cea608"))),
    ] {
        assert_eq!(caps.to_gst_string(), text);
        assert_eq!(
            CapsSet::from_gst_string(text),
            Some(CapsSet::one(caps.clone()))
        );
    }
    let stated = json(Some("cea608"));
    assert_eq!(json(None).intersect(&stated), Ok(stated.clone()));
    assert!(json(Some("other")).intersect(&stated).is_err());
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn a_launch_line_reads_and_rewrites_a_file() {
    let directory = std::env::temp_dir();
    let input = directory.join(format!("g2g-m3085-{}.ndjson", std::process::id()));
    let output = input.with_extension("out.ndjson");
    let lines = "{\"Header\":{\"format\":\"test\"}}\n\
                 {\"Buffer\":{\"pts\":5,\"duration\":7,\"data\":{\"foo\":42}}}\n\
                 {\"Buffer\":{\"pts\":20,\"duration\":null,\"data\":[]}}\n";
    std::fs::write(&input, lines).unwrap();
    let line = format!(
        "filesrc location={} ! jsongstparse ! jsongstenc ! filesink location={}",
        input.display(),
        output.display()
    )
    .replace('\\', "/");
    let graph = parse_launch(&default_registry(), &line).unwrap_or_else(|e| panic!("{line}: {e}"));
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let written = std::fs::read_to_string(&output).unwrap();
    std::fs::remove_file(&input).ok();
    std::fs::remove_file(&output).ok();
    assert_eq!(written, lines);
}
