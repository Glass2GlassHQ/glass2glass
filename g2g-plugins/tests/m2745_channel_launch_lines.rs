// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "webtransport")]

use std::collections::BTreeMap;
use std::net::UdpSocket;
use std::time::Duration;

use g2g_core::frame::Frame;
use g2g_core::runtime::{parse_launch, run_graph, ParseError, RunStats};
use g2g_core::G2gError;
use g2g_plugins::appsink::{register_appsink_pull, AppSinkPull, Pull};
use g2g_plugins::appsrc::{register_appsrc, AppSrcFeed};
use g2g_plugins::registry::default_registry;

mod webtransport_common;

use webtransport_common::{TestCert, ZeroClock};

const LINK_CAPACITY: usize = 4;
const SESSION_TIMEOUT: Duration = Duration::from_secs(30);
const PUSH_INTERVAL: Duration = Duration::from_millis(20);
const VIDEO_CAPS: &str = "video/x-raw,format=RGBA,width=4,height=2,framerate=50/1";
const VIDEO_FRAME_LEN: usize = 4 * 2 * 4;
const TRACK_CAPS: &str = "audio/x-opus,channels=2,rate=48000";
const MESSAGE_CAPS: &str = "application/octet-stream";
const IMU: u16 = 7;
const WHEELS: u16 = 3;

async fn run_line(line: &str) -> Result<RunStats, G2gError> {
    let registry = default_registry();
    let graph = parse_launch(&registry, line).expect("the line parses");
    tokio::time::timeout(SESSION_TIMEOUT, run_graph(graph, &ZeroClock, LINK_CAPACITY))
        .await
        .expect("the graph finishes in time")
}

fn indexed_frame(index: u64) -> [u8; VIDEO_FRAME_LEN] {
    let mut bytes = [0; VIDEO_FRAME_LEN];
    bytes[..size_of::<u64>()].copy_from_slice(&index.to_le_bytes());
    bytes
}

fn index_of(frame: &Frame) -> u64 {
    let bytes = frame.domain.as_system_slice().expect("system memory");
    let index = bytes[..size_of::<u64>()].try_into().expect("eight bytes");
    u64::from_le_bytes(index)
}

struct Received {
    pull: AppSinkPull,
    pts_by_index: BTreeMap<u64, u64>,
}

impl Received {
    fn on(channel: &str) -> Self {
        Self {
            pull: register_appsink_pull(channel),
            pts_by_index: BTreeMap::new(),
        }
    }

    fn pull_queued(&mut self) {
        while let Pull::Frame(frame) = self.pull.try_pull() {
            self.pts_by_index
                .insert(index_of(&frame), frame.timing.pts_ns);
        }
    }

    async fn pull_to_end(&mut self) {
        while let Some(frame) = self.pull.pull().await {
            self.pts_by_index
                .insert(index_of(&frame), frame.timing.pts_ns);
        }
    }
}

async fn end(feed: AppSrcFeed) {
    while !feed.end_of_stream() {
        tokio::time::sleep(PUSH_INTERVAL).await;
    }
}

async fn every_channel_works_from_two_launch_lines(scheme: &str) {
    let test = format!("m2745-{scheme}");
    let tls = TestCert::generate(&test);
    let port = UdpSocket::bind("127.0.0.1:0")
        .and_then(|socket| socket.local_addr())
        .expect("a free port")
        .port();
    let robot_line = format!(
        "appsrc channel={test}-video caps={VIDEO_CAPS} ! remotewtsink mode=listener \
           location=quic://127.0.0.1:{port} certificate={} private-key={} connection-name={test}-robot \
         appsrc channel={test}-track caps={TRACK_CAPS} ! remotewttracksink connection-name={test}-robot \
         appsrc channel={test}-sensor caps={MESSAGE_CAPS} ! remotewtsensorsink connection-name={test}-robot sensor={IMU} \
         appsrc channel={test}-status caps={MESSAGE_CAPS} ! remotewtdatasink connection-name={test}-robot \
         remotewtcommandsrc connection-name={test}-robot command-id={WHEELS} ! appsink channel={test}-command-out \
         remotewtdatasrc connection-name={test}-robot ! appsink channel={test}-request-out",
        tls.cert(),
        tls.key(),
    );
    // the track source is first, its caps arrive only once remotewtsrc has connected
    let operator_line = format!(
        "remotewttracksrc connection-name={test}-operator ! appsink channel={test}-track-out \
         remotewtsrc mode=caller location={scheme}://127.0.0.1:{port} \
           server-certificate-hashes={} connection-name={test}-operator ! appsink channel={test}-video-out \
         remotewtsensorsrc connection-name={test}-operator sensor={IMU} ! appsink channel={test}-sensor-out \
         remotewtdatasrc connection-name={test}-operator ! appsink channel={test}-status-out \
         appsrc channel={test}-command caps={MESSAGE_CAPS} ! remotewtcommandsink connection-name={test}-operator command-id={WHEELS} \
         appsrc channel={test}-request caps={MESSAGE_CAPS} ! remotewtdatasink connection-name={test}-operator",
        tls.hash_hex,
    );
    let feeds = ["video", "track", "sensor", "status", "command", "request"]
        .map(|stream| register_appsrc(&format!("{test}-{stream}")));
    let [mut video, mut track, mut sensor, mut status, mut command, mut request] =
        ["video", "track", "sensor", "status", "command", "request"]
            .map(|stream| Received::on(&format!("{test}-{stream}-out")));

    let drive = async {
        let mut index = 0;
        loop {
            let pts_ns = index * PUSH_INTERVAL.as_nanos() as u64;
            for feed in &feeds {
                feed.push(&indexed_frame(index), pts_ns);
            }
            index += 1;
            tokio::time::sleep(PUSH_INTERVAL).await;
            for received in [
                &mut video,
                &mut track,
                &mut sensor,
                &mut status,
                &mut command,
                &mut request,
            ] {
                received.pull_queued();
            }
            let has_reading_of_a_frame = sensor
                .pts_by_index
                .keys()
                .any(|index| video.pts_by_index.contains_key(index));
            let others_arrived = [&track, &status, &command, &request]
                .iter()
                .all(|received| !received.pts_by_index.is_empty());
            if has_reading_of_a_frame && others_arrived {
                break;
            }
        }
        for feed in feeds {
            end(feed).await;
        }
        tokio::join!(
            video.pull_to_end(),
            track.pull_to_end(),
            sensor.pull_to_end(),
            status.pull_to_end(),
            command.pull_to_end(),
            request.pull_to_end(),
        );
    };
    let (robot, operator, ()) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(run_line(&robot_line), run_line(&operator_line), drive)
    })
    .await
    .expect("every channel delivers and every source ends with the video");
    robot.expect("robot graph");
    operator.expect("operator graph");

    for (index, pts_ns) in &sensor.pts_by_index {
        if let Some(frame_pts_ns) = video.pts_by_index.get(index) {
            assert_eq!(pts_ns, frame_pts_ns, "reading and frame {index}");
        }
    }
}

#[tokio::test]
async fn every_channel_works_over_raw_quic() {
    every_channel_works_from_two_launch_lines("quic").await;
}

#[tokio::test]
async fn every_channel_works_over_webtransport() {
    every_channel_works_from_two_launch_lines("https").await;
}

#[tokio::test]
async fn every_channel_works_over_the_websocket_fallback() {
    every_channel_works_from_two_launch_lines("wss").await;
}

async fn assert_not_configured(line: &str) {
    let result = run_line(line).await;
    assert!(
        matches!(result, Err(G2gError::NotConfigured)),
        "{line}: {result:?}"
    );
}

#[tokio::test]
async fn a_channel_without_a_connection_name_fails() {
    assert_not_configured("videotestsrc num-buffers=1 ! remotewtsensorsink").await;
}

#[tokio::test]
async fn a_connection_name_no_video_element_has_fails() {
    assert_not_configured(
        "videotestsrc num-buffers=1 ! remotewtsensorsink connection-name=m2745-nobody",
    )
    .await;
}

#[tokio::test]
async fn a_command_sink_on_the_connection_of_a_video_sender_fails() {
    assert_not_configured(
        "videotestsrc num-buffers=1 ! remotewtsink connection-name=m2745-sender \
         videotestsrc num-buffers=1 ! remotewtcommandsink connection-name=m2745-sender",
    )
    .await;
}

fn assert_name_refused(line: &str) {
    let parsed = parse_launch(&default_registry(), line).map(|_| ());
    assert!(
        matches!(&parsed, Err(ParseError::BadValue { key, .. }) if key == "connection-name"),
        "{line}: {parsed:?}"
    );
}

#[test]
fn a_second_claim_on_a_connection_name_is_refused() {
    assert_name_refused(
        "videotestsrc ! remotewtsink connection-name=m2745-video \
         videotestsrc ! remotewtsink connection-name=m2745-video",
    );
    assert_name_refused(
        "videotestsrc ! remotewttracksink connection-name=m2745-track \
         videotestsrc ! remotewttracksink connection-name=m2745-track",
    );
}
