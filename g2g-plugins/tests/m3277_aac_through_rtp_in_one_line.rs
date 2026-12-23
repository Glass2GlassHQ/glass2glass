// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "udp-egress", feature = "udp-ingress"))]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{AsyncElement, Caps, G2gError, RtpPayloadFormat};
use g2g_plugins::registry::default_registry;
use g2g_plugins::rtpdepayloader::RtpDepayloaderElement;

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/raw_convert.rs"]
mod raw_convert;

use collect_sink::CollectSink;
use raw_convert::{fixture, read_fixture, temp_path, ZeroClock};

const AAC: &str = "aac_stereo_44100_adts.aac";
const LINK_CAPACITY: usize = 4;

#[tokio::test]
async fn aac_comes_back_whole_from_rtpmp4gpay_and_rtpmp4gdepay() {
    let output = temp_path("m3277");
    let line = format!(
        "filesrc location={} ! aacparse ! rtpmp4gpay ! rtpmp4gdepay ! filesink location={}",
        fixture(AAC).display(),
        output.display()
    );
    let graph = parse_launch(&default_registry(), &line).expect("the line builds");
    run_graph(graph, &ZeroClock, LINK_CAPACITY)
        .await
        .expect("the line runs");
    let received = std::fs::read(&output).expect("the sink wrote its file");
    std::fs::remove_file(&output).ok();
    let sent = read_fixture(AAC);
    assert_eq!(received.len(), sent.len());
    assert!(received == sent, "the AAC frames differ");
}

#[tokio::test]
async fn a_packet_ahead_of_the_aac_parameters_fails() {
    let mut depayloader = RtpDepayloaderElement::new(RtpPayloadFormat::Mpeg4Generic);
    let without_parameters = Caps::Rtp {
        format: Some(RtpPayloadFormat::Mpeg4Generic),
        payload_type: Some(96),
        clock_rate: Some(44_100),
        fmtp: None,
        media: None,
    };
    depayloader
        .configure_pipeline(&without_parameters)
        .expect("the parameters may still come");
    let rtp_version_2 = [&[0x80, 96][..], &[0; 20]].concat();
    let packet = Frame::from_system_bytes(rtp_version_2, FrameTiming::default(), 0);
    let result = depayloader
        .process(
            PipelinePacket::DataFrame(packet),
            &mut CollectSink::default(),
        )
        .await;
    assert_eq!(result, Err(G2gError::NotConfigured));
}
