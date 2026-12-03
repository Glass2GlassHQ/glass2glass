// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! M814: the ST 0805.1 Sensor Point of Interest event. The conventions under
//! test (the `b-m-p-s-p-i` type, the platform-uid + sensor-name uid, the
//! `<link relation="p-p">` back to the platform track, `how="m-p"`, target
//! location preferred over frame center) are jmisb's `KlvToCot`, except that the
//! platform uid is the sink's `uid` property in both events.

use g2g_plugins::cotsink::{cot_event, cot_spi_event, CotOptions};
use g2g_plugins::klv::UasDatalink;

/// 2023-11-14T22:13:20.123456Z.
const T: u64 = 1_700_000_000_123_456;

fn sample() -> UasDatalink {
    UasDatalink {
        timestamp_us: Some(T),
        mission_id: Some("Mission 12".into()),
        platform_designation: Some("Predator".into()),
        image_source_sensor: Some("EO Nose".into()),
        target_lat_deg: Some(60.2),
        target_lon_deg: Some(24.9),
        target_alt_m: Some(15.5),
        frame_center_lat_deg: Some(60.18),
        frame_center_lon_deg: Some(24.84),
        frame_center_alt_m: Some(12.0),
        ..Default::default()
    }
}

/// The whole SPI event, byte for byte, at the target location.
#[test]
fn known_local_set_builds_the_expected_spi_event() {
    let event = cot_spi_event(&sample(), CotOptions::default()).expect("event");
    assert_eq!(
        event,
        concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n",
            "<event version=\"2.0\" uid=\"g2g-uas_EO Nose\" type=\"b-m-p-s-p-i\"",
            " time=\"2023-11-14T22:13:20.123456Z\"",
            " start=\"2023-11-14T22:13:20.123456Z\"",
            " stale=\"2023-11-14T22:13:30.123456Z\" how=\"m-p\">",
            "<point lat=\"60.200000\" lon=\"24.900000\" hae=\"33.4\"",
            " ce=\"9999999.0\" le=\"9999999.0\"/>",
            "<detail><link relation=\"p-p\" type=\"a-f-A-M-F-Q\"",
            " uid=\"g2g-uas\"/></detail></event>",
        )
    );
}

/// Without a complete target location the point falls back to the frame
/// center; without either there is no event, and without a sensor name the
/// uid takes jmisb's "UNKNOWN" suffix.
#[test]
fn fallbacks_match_the_st0805_conventions() {
    // Incomplete target location (no altitude): frame center is the point.
    let mut ls = sample();
    ls.target_alt_m = None;
    let event = cot_spi_event(&ls, CotOptions::default()).expect("event");
    assert!(event.contains("lat=\"60.180000\" lon=\"24.840000\" hae=\"30.0\""));

    // Neither point complete: no event.
    ls.frame_center_alt_m = None;
    assert_eq!(cot_spi_event(&ls, CotOptions::default()), None);

    // No sensor name: the jmisb "UNKNOWN" suffix.
    let ls = UasDatalink {
        timestamp_us: Some(T),
        target_lat_deg: Some(60.2),
        target_lon_deg: Some(24.9),
        target_alt_m: Some(15.5),
        ..Default::default()
    };
    let event = cot_spi_event(&ls, CotOptions::default()).expect("event");
    assert!(event.contains("uid=\"g2g-uas_UNKNOWN\""), "{event}");
    assert!(event.contains("<link relation=\"p-p\" type=\"a-f-A-M-F-Q\" uid=\"g2g-uas\"/>"));
}

#[test]
fn spi_links_to_the_platform_event_uid() {
    let mut ls = sample();
    ls.sensor_lat_deg = Some(60.176822);
    ls.sensor_lon_deg = Some(24.828835);
    let opts = CotOptions {
        uid: "drone-7",
        ..CotOptions::default()
    };
    let platform = cot_event(&ls, opts).expect("platform event");
    assert!(platform.contains("uid=\"drone-7\""), "{platform}");
    let spi = cot_spi_event(&ls, opts).expect("spi event");
    assert!(
        spi.contains("<link relation=\"p-p\" type=\"a-f-A-M-F-Q\" uid=\"drone-7\"/>"),
        "{spi}"
    );
}

#[test]
fn target_error_estimates_become_one_sigma_ce_and_le() {
    let ls = UasDatalink {
        target_error_ce90_m: Some(21.46),
        target_error_le90_m: Some(16.45),
        ..sample()
    };
    let event = cot_spi_event(&ls, CotOptions::default()).expect("event");
    assert!(event.contains("ce=\"10.0\" le=\"10.0\""), "{event}");

    let frame_center = UasDatalink {
        target_alt_m: None,
        ..ls
    };
    let event = cot_spi_event(&frame_center, CotOptions::default()).expect("event");
    assert!(
        event.contains("ce=\"9999999.0\" le=\"9999999.0\""),
        "{event}"
    );
}

#[cfg(feature = "udp-egress")]
mod sink {
    use super::*;

    use std::net::SocketAddr;
    use std::time::Duration;

    use g2g_core::element::AsyncElement;
    use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};

    use g2g_core::{Caps, G2gError, PropValue};
    use g2g_plugins::cotsink::CotSink;

    struct NullOut;
    impl g2g_core::OutputSink for NullOut {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
            packet_slot.take();
            core::task::Poll::Ready(Ok(g2g_core::element::PushOutcome::Accepted))
        }
    }

    /// With `spi=true` each local set produces the platform event and then the
    /// SPI event, as two datagrams.
    #[tokio::test]
    async fn spi_property_sends_a_second_event_per_local_set() {
        let receiver = tokio::net::UdpSocket::bind("127.0.0.1:0")
            .await
            .expect("bind receiver");
        let dest: SocketAddr = receiver.local_addr().expect("local addr");

        let mut ls = sample();
        // The platform event needs a platform position too.
        ls.sensor_lat_deg = Some(60.176822);
        ls.sensor_lon_deg = Some(24.828835);
        let frame = Frame::from_system_bytes(ls.encode(), FrameTiming::default(), 0);

        let mut sink = CotSink::new(dest);
        sink.set_property("spi", PropValue::Bool(true))
            .expect("spi prop");
        sink.configure_pipeline(&Caps::Klv).expect("configure");
        let mut out = NullOut;
        sink.process(PipelinePacket::DataFrame(frame), &mut out)
            .await
            .expect("send");
        assert_eq!(sink.events_sent(), 2);

        let mut buf = [0u8; 4096];
        let mut events = Vec::new();
        for _ in 0..2 {
            let len = tokio::time::timeout(Duration::from_secs(2), receiver.recv(&mut buf))
                .await
                .expect("recv timed out")
                .expect("recv");
            events.push(String::from_utf8(buf[..len].to_vec()).expect("utf-8"));
        }
        assert!(events[0].contains("type=\"a-f-A-M-F-Q\""), "{}", events[0]);
        assert!(events[1].contains("type=\"b-m-p-s-p-i\""), "{}", events[1]);
        assert!(
            events[1].contains("uid=\"g2g-uas_EO Nose\""),
            "{}",
            events[1]
        );
    }
}
