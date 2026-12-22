// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "route")]

#[path = "common/route_fixture.rs"]
mod route_fixture;
use route_fixture::udp_payloads;

use std::future::Future;
use std::net::UdpSocket;
use std::time::Duration;

use g2g_core::frame::PipelinePacket;
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::{
    Caps, G2gError, MultiOutputSink, MultiOutputSource, PipelineClock, PropValue, PushOutcome,
    Segment, VideoCodec,
};
use g2g_plugins::registry::default_registry;
use g2g_plugins::routesrc::RouteSrcN;

// tools/route-fixture.sh: GPAC's routeout sending a 2 s H.264 and AAC clip in one-second segments
const GPAC_AV_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/route_gpac_av.pcap"
);
// the S-TSID in the fixture names this port
const GPAC_ROUTE_PORT: u16 = 6000;
const INITS_AND_SEGMENTS: i64 = 5;
const VIDEO_FRAMES: usize = 50;
const AUDIO_FRAMES: usize = 95;
const CLIP_NS: u64 = 2_000_000_000;
const PICTURE_NS: u64 = 40_000_000;
const LOOPBACK: &str = "127.0.0.1";
const RESEND_PERIOD: Duration = Duration::from_millis(500);
const RECEIVE_DEADLINE: Duration = Duration::from_secs(10);

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[derive(Debug, Default)]
struct PortTimeline {
    caps: Option<Caps>,
    segment: Segment,
    running_times_ns: Vec<u64>,
    ended: bool,
}

const VIDEO_PORT: usize = 0;
const AUDIO_PORT: usize = 1;

// the video branch takes nothing until the audio branch has ended
#[derive(Debug, Default)]
struct TimelineSink {
    ports: [PortTimeline; 2],
    stalled_video: Option<core::task::Waker>,
}

impl MultiOutputSink for TimelineSink {
    fn poll_push_to(
        &mut self,
        cx: &mut core::task::Context<'_>,
        port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if port == VIDEO_PORT && !self.ports[AUDIO_PORT].ended {
            self.stalled_video = Some(cx.waker().clone());
            return core::task::Poll::Pending;
        }
        let timeline = &mut self.ports[port];
        match packet_slot.take().expect("poll_push without a packet") {
            PipelinePacket::CapsChanged(caps) => timeline.caps = Some(caps),
            PipelinePacket::Segment(segment) => timeline.segment = segment,
            PipelinePacket::DataFrame(frame) => timeline
                .running_times_ns
                .extend(timeline.segment.to_running_time(frame.timing.pts_ns)),
            PipelinePacket::Eos => {
                timeline.ended = true;
                if let Some(video) = self.stalled_video.take() {
                    video.wake();
                }
            }
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        self.ports.len()
    }
}

// both tests bind the port the S-TSID names
static PORT_IN_USE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn while_gpac_session_repeats<T>(receive: impl Future<Output = T>) -> T {
    let _port = PORT_IN_USE.lock().await;
    let pcap = std::fs::read(GPAC_AV_FIXTURE).unwrap();
    let sender = UdpSocket::bind((LOOPBACK, 0)).unwrap();
    let resend = async {
        loop {
            tokio::time::sleep(RESEND_PERIOD).await;
            for payload in udp_payloads(&pcap) {
                sender
                    .send_to(payload, (LOOPBACK, GPAC_ROUTE_PORT))
                    .unwrap();
            }
        }
    };
    tokio::select! {
        received = tokio::time::timeout(RECEIVE_DEADLINE, receive) => {
            received.expect("every segment arrives")
        }
        () = resend => unreachable!("the session repeats until it is received"),
    }
}

#[tokio::test]
async fn audio_and_video_of_a_gpac_session_share_one_timeline_and_do_not_wait_for_each_other() {
    let mut source = RouteSrcN::default();
    for (name, value) in [
        ("address", PropValue::Str(LOOPBACK.into())),
        ("port", PropValue::Uint(u64::from(GPAC_ROUTE_PORT))),
        ("num-buffers", PropValue::Int(INITS_AND_SEGMENTS)),
    ] {
        source.set_property(name, value).unwrap();
    }
    let mut received = TimelineSink::default();
    while_gpac_session_repeats(async {
        source.resolve_output_caps().await.unwrap();
        source.run(&mut received).await.unwrap();
    })
    .await;

    let [video, audio] = &received.ports;
    assert!(matches!(
        video.caps,
        Some(Caps::CompressedVideo {
            codec: VideoCodec::H264,
            ..
        })
    ));
    assert!(matches!(audio.caps, Some(Caps::Audio { .. })));
    assert_eq!(video.running_times_ns.len(), VIDEO_FRAMES);
    // the segment clips the encoder delay ahead of the first sample
    assert!((AUDIO_FRAMES - 1..=AUDIO_FRAMES).contains(&audio.running_times_ns.len()));
    for timeline in [video, audio] {
        let first = *timeline.running_times_ns.iter().min().unwrap();
        let last = *timeline.running_times_ns.iter().max().unwrap();
        assert!(first < PICTURE_NS, "{first}");
        assert!(last.abs_diff(CLIP_NS) <= PICTURE_NS, "{last}");
        assert!(timeline.ended);
    }
}

#[tokio::test]
async fn a_launch_line_links_the_video_and_audio_pads() {
    let line = format!(
        "routesrc name=r address={LOOPBACK} port={GPAC_ROUTE_PORT} num-buffers={INITS_AND_SEGMENTS} \
         r.video_0 ! h264parse ! fakesink  r.audio_0 ! aacparse ! fakesink"
    );
    let graph = parse_launch(&default_registry(), &line).expect("pipeline parses");
    while_gpac_session_repeats(run_graph(graph, &ZeroClock, 4))
        .await
        .expect("both branches play to the end");
}
