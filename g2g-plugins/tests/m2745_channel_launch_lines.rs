// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "webtransport")]

use g2g_core::runtime::{parse_launch, ParseError};
use g2g_core::G2gError;
use g2g_plugins::appsrc::register_appsrc;
use g2g_plugins::registry::default_registry;

#[path = "common/indexed_streams.rs"]
mod indexed_streams;
mod webtransport_common;

use indexed_streams::{
    end, free_udp_port, indexed_frame, run_line, Received, PUSH_INTERVAL, SESSION_TIMEOUT,
    VIDEO_CAPS,
};
use webtransport_common::TestCert;

const TRACK_CAPS: &str = "audio/x-opus,channels=2,rate=48000";
const MESSAGE_CAPS: &str = "application/octet-stream";
const IMU: u16 = 7;
const WHEELS: u16 = 3;

async fn every_channel_works_from_two_launch_lines(scheme: &str) {
    let test = format!("m2745-{scheme}");
    let tls = TestCert::generate(&test);
    let port = free_udp_port();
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
