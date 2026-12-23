// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use std::time::{Duration, Instant};

use g2g_core::frame::Frame;
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    ByteStreamEncoding, Caps, FrameTiming, G2gError, MultiInputElement, PipelinePacket, PropError,
    PropValue,
};
use g2g_plugins::appsink::register_appsink_pull;
use g2g_plugins::appsrc::register_appsrc;
use g2g_plugins::clock::WallClock;
use g2g_plugins::netsim::NetSim;
use g2g_plugins::registry::default_registry;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

const NANOS_PER_MILLI: u64 = 1_000_000;
const PACKET_LEN: usize = 1000;
const PACKET_KILOBITS: i64 = 8;

fn caps() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::Datagram,
    }
}

fn text(value: &str) -> PropValue {
    PropValue::Str(value.into())
}

fn network(properties: &[(&str, PropValue)]) -> NetSim {
    let mut network = NetSim::new();
    for (name, value) in properties {
        network.set_property(name, value.clone()).unwrap();
    }
    network.configure_pipeline(0, &caps()).unwrap();
    network
}

fn packet(sequence: u64) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        vec![0; PACKET_LEN],
        FrameTiming::default(),
        sequence,
    ))
}

fn take_sequences(sink: &mut CollectSink) -> Vec<u64> {
    sink.packets
        .drain(..)
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.sequence),
            _ => None,
        })
        .collect()
}

// one packet a millisecond, then the end of the stream
async fn send_all(network: &mut NetSim, count: u64) -> Vec<u64> {
    let mut sink = CollectSink::default();
    for sequence in 0..count {
        network
            .handle(packet(sequence), sequence * NANOS_PER_MILLI, &mut sink)
            .await
            .unwrap();
    }
    network
        .handle(PipelinePacket::Eos, count * NANOS_PER_MILLI, &mut sink)
        .await
        .unwrap();
    take_sequences(&mut sink)
}

// the delay of each packet in whole ticks of a millisecond
async fn delays_ms(properties: &[(&str, PropValue)], count: u64) -> Vec<u64> {
    let mut network = network(properties);
    let mut sink = CollectSink::default();
    for sequence in 0..count {
        network
            .handle(packet(sequence), 0, &mut sink)
            .await
            .unwrap();
    }
    let mut delays = vec![0; take_sequences(&mut sink).len()];
    let mut now_ms = 0;
    while delays.len() < count as usize {
        now_ms += 1;
        assert!(now_ms < 100_000, "a packet never left");
        network
            .handle(PipelinePacket::Tick, now_ms * NANOS_PER_MILLI, &mut sink)
            .await
            .unwrap();
        delays.extend(take_sequences(&mut sink).iter().map(|_| now_ms));
    }
    delays
}

fn delay_everything(distribution: &str) -> [(&'static str, PropValue); 4] {
    [
        ("delay-probability", PropValue::Double(1.0)),
        ("min-delay", PropValue::Int(100)),
        ("max-delay", PropValue::Int(200)),
        ("delay-distribution", text(distribution)),
    ]
}

#[tokio::test]
async fn by_default_every_packet_passes_at_once() {
    let mut network = network(&[]);
    let mut sink = CollectSink::default();
    network.handle(packet(0), 0, &mut sink).await.unwrap();
    assert_eq!(take_sequences(&mut sink), [0]);
}

#[tokio::test]
async fn probabilities_set_the_share_lost_and_doubled() {
    const COUNT: u64 = 10_000;
    let lossy = send_all(
        &mut network(&[("drop-probability", PropValue::Double(0.3))]),
        COUNT,
    )
    .await;
    assert!((6_800..7_200).contains(&lossy.len()), "{}", lossy.len());
    let doubled = send_all(
        &mut network(&[("duplicate-probability", PropValue::Double(0.3))]),
        COUNT,
    )
    .await;
    assert!(
        (12_800..13_200).contains(&doubled.len()),
        "{}",
        doubled.len()
    );
}

#[tokio::test]
async fn a_seed_repeats_its_losses_and_another_does_not() {
    async fn survivors(seed: u64) -> Vec<u64> {
        let mut network = network(&[
            ("drop-probability", PropValue::Double(0.5)),
            ("seed", PropValue::Uint(seed)),
        ]);
        send_all(&mut network, 200).await
    }
    assert_eq!(survivors(7).await, survivors(7).await);
    assert_ne!(survivors(7).await, survivors(8).await);
    // xorshift's base state, which this seed cancels out to zero
    assert!(!survivors(0x2545_f491).await.is_empty());
}

#[tokio::test]
async fn drop_packets_counts_down() {
    let mut network = network(&[("drop-packets", PropValue::Uint(3))]);
    assert_eq!(send_all(&mut network, 5).await, [3, 4]);
    assert_eq!(
        network.get_property("drop-packets"),
        Some(PropValue::Uint(0))
    );
}

#[tokio::test]
async fn delays_follow_the_distribution() {
    const COUNT: u64 = 4_000;
    let share_in_range = |delays: &[u64]| {
        let inside = delays.iter().filter(|ms| (100..=201).contains(*ms)).count();
        inside as f64 / delays.len() as f64
    };
    let mean = |delays: &[u64]| delays.iter().sum::<u64>() as f64 / delays.len() as f64;

    let uniform = delays_ms(&delay_everything("uniform"), COUNT).await;
    assert_eq!(share_in_range(&uniform), 1.0);
    assert!(
        (147.0..154.0).contains(&mean(&uniform)),
        "{}",
        mean(&uniform)
    );

    let normal = delays_ms(&delay_everything("normal"), COUNT).await;
    assert!((0.93..0.97).contains(&share_in_range(&normal)));
    assert!((147.0..154.0).contains(&mean(&normal)), "{}", mean(&normal));

    // the mean of a gamma distribution is its shape times its scale: 1.25 * 100 / 3.464
    let gamma = delays_ms(&delay_everything("gamma"), COUNT).await;
    assert!(gamma.iter().all(|ms| *ms >= 100));
    assert!((0.93..0.97).contains(&share_in_range(&gamma)));
    assert!((134.0..139.0).contains(&mean(&gamma)), "{}", mean(&gamma));
}

#[tokio::test]
async fn reordering_is_switched_off() {
    let delays = delay_everything("uniform");
    let reordered = send_all(&mut network(&delays), 100).await;
    assert!(!reordered.is_sorted());

    let mut partly_delayed = delays.to_vec();
    partly_delayed.push(("delay-probability", PropValue::Double(0.5)));
    partly_delayed.push(("allow-reordering", PropValue::Bool(false)));
    let in_order = send_all(&mut network(&partly_delayed), 100).await;
    assert_eq!(in_order, (0..100).collect::<Vec<_>>());
}

#[tokio::test]
async fn the_token_bucket_drops_what_is_over_the_rate() {
    // a burst of two packets, then one packet every two milliseconds
    let mut network = network(&[
        ("max-bucket-size", PropValue::Int(2 * PACKET_KILOBITS)),
        ("max-kbps", PropValue::Int(PACKET_KILOBITS * 1000 / 2)),
    ]);
    assert_eq!(send_all(&mut network, 10).await, [0, 1, 2, 4, 6, 8]);
}

#[tokio::test]
async fn a_flush_empties_the_network() {
    let mut network = network(&delay_everything("uniform"));
    let mut sink = CollectSink::default();
    network.handle(packet(0), 0, &mut sink).await.unwrap();
    network
        .handle(PipelinePacket::Flush, 0, &mut sink)
        .await
        .unwrap();
    network
        .handle(PipelinePacket::Eos, 0, &mut sink)
        .await
        .unwrap();
    assert!(take_sequences(&mut sink).is_empty());
}

#[test]
fn a_reversed_delay_range_is_refused() {
    let mut reversed = NetSim::new();
    reversed
        .set_property("min-delay", PropValue::Int(500))
        .unwrap();
    assert_eq!(
        reversed.configure_pipeline(0, &caps()).map(|_| ()),
        Err(G2gError::NotConfigured)
    );
    assert_eq!(
        network(&[]).set_property("min-delay", PropValue::Int(500)),
        Err(PropError::Value)
    );
}

#[tokio::test]
async fn a_launched_delay_ends_with_no_other_packet() {
    let feed = register_appsrc("m3110");
    let pull = register_appsink_pull("m3110");
    let line = "appsrc channel=m3110 caps=audio/x-raw,format=S16LE,channels=1,rate=8000 ! netsim delay-probability=1 min-delay=100 max-delay=100 ! appsink channel=m3110";
    let graph = parse_launch(&default_registry(), line).unwrap();
    let started = Instant::now();
    assert!(feed.push(b"packet", 0));
    let clock = WallClock::new();
    let receive = async {
        let packet = tokio::time::timeout(Duration::from_secs(20), pull.pull()).await;
        let waited = started.elapsed();
        feed.end_of_stream();
        while pull.pull().await.is_some() {}
        (packet.expect("the packet leaves"), waited)
    };
    let (run, (packet, waited)) = tokio::join!(run_graph(graph, &clock, 4), receive);
    run.unwrap();
    assert!(packet.is_some());
    assert!(waited >= Duration::from_millis(100), "{waited:?}");
}
