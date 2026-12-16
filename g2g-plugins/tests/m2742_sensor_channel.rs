// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "webtransport")]

use core::future::Future;
use core::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use g2g_core::clock::ClockSync;
use g2g_core::frame::Frame;
use g2g_core::query::LatencyReport;
use g2g_core::runtime::{run_simple_pipeline, LatencyProfile, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, FrameTiming, G2gError,
    OutputSink, PipelinePacket,
};
use g2g_plugins::datagrammessage::MAX_DATAGRAM_MESSAGE_LEN;
use g2g_plugins::remotewtsensor::{SensorReading, SensorSender};
use g2g_plugins::remotewtsink::RemoteWtSink;
use g2g_plugins::remotewtsrc::RemoteWtSrc;
use g2g_plugins::remotewtvideo::VideoMode;
use tokio::sync::{oneshot, Semaphore};

mod webtransport_common;

use webtransport_common::{test_caps, test_frame, TestCert, ZeroClock, FRAME_LEN};

const SESSION_TIMEOUT: Duration = Duration::from_secs(20);
const FRAMES: u8 = 12;
const IMU: u16 = 7;

// stamps every frame with one capture time, then sends a reading captured at that time
struct CameraWithSensor {
    clock_sync: Option<ClockSync>,
    sensors: SensorSender,
    reading: Vec<u8>,
    operator_has_reading: Option<oneshot::Receiver<()>>,
}

impl SourceLoop for CameraWithSensor {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;
    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(test_caps()))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(test_caps()))))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(0, None)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        const CAMERA_START: Duration = Duration::from_millis(20);
        const SENSOR_DELAY: Duration = Duration::from_millis(50);
        Box::pin(async move {
            out.push(PipelinePacket::CapsChanged(test_caps())).await?;
            tokio::time::sleep(CAMERA_START).await;
            let sync = self.clock_sync.as_ref().expect("the runner sets a clock");
            let captured_at = Instant::now();
            let pts_ns = sync.now_ns() - sync.base_time();
            for index in 0..FRAMES {
                let frame = test_frame(index, FRAME_LEN);
                let frame = Frame {
                    timing: FrameTiming {
                        pts_ns,
                        dts_ns: pts_ns,
                        ..frame.timing
                    },
                    ..frame
                };
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }
            tokio::time::sleep(SENSOR_DELAY).await;
            self.sensors
                .send(IMU, captured_at, &self.reading)
                .expect("the reading fits");
            // Eos closes the session, so the reading must land first
            let received = self.operator_has_reading.take().expect("one run");
            received.await.expect("the operator got the reading");
            out.push(PipelinePacket::Eos).await?;
            Ok(u64::from(FRAMES))
        })
    }
}

// collects pts, each frame waits for a permit the way a stalled decoder does
struct GatedSink {
    gate: Arc<Semaphore>,
    frame_pts_ns: Vec<u64>,
}

impl AsyncElement for GatedSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, caps: &Caps) -> Result<Caps, G2gError> {
        Ok(caps.clone())
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if let PipelinePacket::DataFrame(frame) = packet {
                self.gate.acquire().await.expect("gate is open").forget();
                self.frame_pts_ns.push(frame.timing.pts_ns);
            }
            Ok(())
        })
    }
}

struct Received {
    reading: SensorReading,
    frame_pts_ns: Vec<u64>,
}

async fn send_one_reading(
    scheme: &str,
    video_mode: VideoMode,
    stalled: bool,
    bytes: &[u8],
) -> Received {
    let tls = TestCert::generate(&format!("m2742-{scheme}-{stalled}"));
    let mut remote = RemoteWtSink::new("quic://127.0.0.1:0")
        .with_listener(tls.cert(), tls.key())
        .with_video_mode(video_mode);
    let sensors = remote.open_sensor_channel();
    let port = remote.listen().expect("bind the listening sink").port();
    let mut source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_caller(format!("{scheme}://127.0.0.1:{port}"), tls.hash_hex.clone());
    let mut readings = source.open_sensor_channel();

    let gate = Arc::new(Semaphore::new(if stalled {
        1
    } else {
        Semaphore::MAX_PERMITS
    }));
    let (received_sender, received) = oneshot::channel();
    let operator = async {
        let reading = readings.recv().await.expect("a reading arrives");
        gate.add_permits(if stalled { usize::from(FRAMES) } else { 0 });
        received_sender.send(()).expect("the robot waits");
        reading
    };
    let mut camera = CameraWithSensor {
        clock_sync: None,
        sensors,
        reading: bytes.to_vec(),
        operator_has_reading: Some(received),
    };
    let robot = run_simple_pipeline(
        &mut camera,
        &mut remote,
        &ZeroClock,
        LatencyProfile::Live.link_capacity(),
    );
    let mut sink = GatedSink {
        gate: gate.clone(),
        frame_pts_ns: Vec::new(),
    };
    let receive = run_simple_pipeline(
        &mut source,
        &mut sink,
        &ZeroClock,
        LatencyProfile::Live.link_capacity(),
    );
    let (sent, reading, received) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(robot, operator, receive)
    })
    .await
    .expect("the session finishes in time");
    sent.expect("send pipeline");
    received.expect("receive pipeline");
    Received {
        reading,
        frame_pts_ns: sink.frame_pts_ns,
    }
}

async fn a_reading_gets_the_pts_of_the_frame_captured_with_it(scheme: &str) {
    // the two clocks are read a few microseconds apart
    const CLOCK_READ_SLACK_NS: u64 = 1_000_000;
    let bytes = [0x5A; MAX_DATAGRAM_MESSAGE_LEN];
    let received = send_one_reading(scheme, VideoMode::Stream, false, &bytes).await;
    assert_eq!(received.reading.sensor, IMU);
    assert_eq!(received.reading.bytes, bytes);
    let difference_ns = received.reading.pts_ns.abs_diff(received.frame_pts_ns[0]);
    assert!(
        difference_ns < CLOCK_READ_SLACK_NS,
        "{difference_ns} ns apart"
    );
}

#[tokio::test]
async fn a_reading_matches_its_frame_over_raw_quic() {
    a_reading_gets_the_pts_of_the_frame_captured_with_it("quic").await;
}

#[tokio::test]
async fn a_reading_matches_its_frame_over_webtransport() {
    a_reading_gets_the_pts_of_the_frame_captured_with_it("https").await;
}

#[tokio::test]
async fn a_reading_matches_its_frame_over_the_websocket_fallback() {
    a_reading_gets_the_pts_of_the_frame_captured_with_it("wss").await;
}

#[tokio::test]
async fn a_reading_arrives_while_the_receiving_graph_is_stalled() {
    let received = send_one_reading("quic", VideoMode::Datagrams, true, b"imu").await;
    assert_eq!(received.reading.bytes, b"imu");
    assert_eq!(received.frame_pts_ns.len(), usize::from(FRAMES));
}
