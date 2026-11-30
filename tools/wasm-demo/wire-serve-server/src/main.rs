// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Wire-codec peer for the glass2glass browser demo.
//!
//! A browser can only dial out, so the native side listens. By default this runs
//! `VideoTestSrc -> RemoteWsSink listen=true`, which serves the whole
//! `PipelinePacket` stream (caps first, then frames with their timing) to
//! whoever connects. The browser runs `run_wire_ingest_to_canvas(url, canvas)`,
//! whose `WsWireSrc` reads exactly that. With `receive` first it runs
//! `RemoteWsSrc -> FakeSink` instead, takes `frames` frames from a browser
//! `WsWireSink` and exits.
//!
//! Usage: `cargo run --release -- [receive] [bind=127.0.0.1:9601] [frames=60] [certificate private-key passphrase]`
//!
//! With the last three, the listener serves `wss` from the PEM files and takes the
//! passphrase as the browser's first message.

use g2g_core::runtime::{run_simple_pipeline, LatencyProfile, RunStats, SourceLoop};
use g2g_core::{AsyncElement, G2gError, PipelineClock, PropValue};
use g2g_plugins::fakesink::FakeSink;
use g2g_plugins::remotewssink::RemoteWsSink;
use g2g_plugins::remotewssrc::RemoteWsSrc;
use g2g_plugins::videotestsrc::VideoTestSrc;

const DEFAULT_BIND: &str = "127.0.0.1:9601";
const DEFAULT_FRAMES: u64 = 60;
const WIDTH: u32 = 320;
const HEIGHT: u32 = 240;
const FPS: u32 = 15;

/// The demo has no hardware to pace against; frames leave as fast as the socket
/// takes them.
struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

const CREDENTIAL_PROPERTIES: [&str; 3] = ["certificate", "private-key", "passphrase"];

fn credentials(values: &[String]) -> &'static str {
    match values.len() {
        0 => "ws",
        3 => "wss",
        _ => panic!("pass a certificate, a private key and a passphrase, or none of them"),
    }
}

fn exit_on_error(result: Result<RunStats, G2gError>) -> RunStats {
    result.unwrap_or_else(|error| {
        eprintln!("wire-serve-server: {error:?}");
        std::process::exit(1);
    })
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let receive = args.next_if(|arg| arg == "receive").is_some();
    let bind = args.next().unwrap_or_else(|| DEFAULT_BIND.to_string());
    let frames: u64 = args
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_FRAMES);
    let values: Vec<String> = args.collect();
    let scheme = credentials(&values);
    let link_capacity = LatencyProfile::Live.link_capacity();

    if receive {
        let address = bind.parse().expect("bind is an address");
        let mut source = RemoteWsSrc::new(address).with_frame_limit(frames);
        for (name, value) in CREDENTIAL_PROPERTIES.into_iter().zip(&values) {
            SourceLoop::set_property(&mut source, name, PropValue::Str(value.clone()))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
        }
        let mut sink = FakeSink::new();
        println!("wire-serve-server: receiving {frames} frames on {scheme}://{bind}");
        let stats = exit_on_error(
            run_simple_pipeline(&mut source, &mut sink, &ZeroClock, link_capacity).await,
        );
        println!(
            "wire-serve-server: received {} frames",
            stats.frames_consumed
        );
        return;
    }

    let mut source = VideoTestSrc::new(WIDTH, HEIGHT, FPS, frames);
    let mut sink = RemoteWsSink::new(format!("ws://{bind}"));
    AsyncElement::set_property(&mut sink, "listen", PropValue::Bool(true))
        .expect("listen is a property of the sink");
    for (name, value) in CREDENTIAL_PROPERTIES.into_iter().zip(&values) {
        AsyncElement::set_property(&mut sink, name, PropValue::Str(value.clone()))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
    }
    println!("wire-serve-server: serving {frames} {WIDTH}x{HEIGHT} frames on {scheme}://{bind}");
    let stats =
        exit_on_error(run_simple_pipeline(&mut source, &mut sink, &ZeroClock, link_capacity).await);
    println!("wire-serve-server: sent {} frames", stats.frames_emitted);
}
