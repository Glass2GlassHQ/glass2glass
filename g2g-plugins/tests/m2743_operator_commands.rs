// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "webtransport")]

use std::time::Duration;

use g2g_core::runtime::{run_simple_pipeline, LatencyProfile};
use g2g_core::{AsyncElement, PipelinePacket};
use g2g_plugins::datagrammessage::MAX_DATAGRAM_MESSAGE_LEN;
use g2g_plugins::remotewtcommand::OperatorCommand;
use g2g_plugins::remotewtsink::RemoteWtSink;
use g2g_plugins::remotewtsrc::RemoteWtSrc;

mod webtransport_common;

use webtransport_common::{
    bind_when_free, test_caps, test_frame, CollectSink, NullOut, TestCert, ZeroClock, FRAME_LEN,
};

const SESSION_TIMEOUT: Duration = Duration::from_secs(30);
const COMMAND_INTERVAL: Duration = Duration::from_millis(20);
const WHEELS: u16 = 1;
const ARM: u16 = 2;

async fn start_video(robot: &mut RemoteWtSink) {
    robot.configure_pipeline(&test_caps()).expect("configure");
    robot
        .process(
            PipelinePacket::DataFrame(test_frame(0, FRAME_LEN)),
            &mut NullOut,
        )
        .await
        .expect("frame");
}

async fn end_video(robot: &mut RemoteWtSink) {
    robot
        .process(PipelinePacket::Eos, &mut NullOut)
        .await
        .expect("eos");
}

async fn a_command_reaches_a_robot_that_sends_no_more_video(scheme: &str) {
    let tls = TestCert::generate(&format!("m2743-{scheme}"));
    let mut robot = RemoteWtSink::new("quic://127.0.0.1:0").with_listener(tls.cert(), tls.key());
    let mut commands = robot.open_operator_command_channel();
    let port = robot.listen().expect("bind the robot").port();
    let mut source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_caller(format!("{scheme}://127.0.0.1:{port}"), tls.hash_hex.clone());
    let operator = source.open_operator_command_channel();
    let bytes = vec![0x5A; MAX_DATAGRAM_MESSAGE_LEN];

    let send_commands = async {
        loop {
            operator.send(WHEELS, &bytes).expect("the command fits");
            tokio::time::sleep(COMMAND_INTERVAL).await;
        }
    };
    let drive = async {
        start_video(&mut robot).await;
        let received = tokio::select! {
            received = commands.recv() => received,
            () = send_commands => None,
        };
        end_video(&mut robot).await;
        received
    };
    let mut sink = CollectSink::default();
    let receive = run_simple_pipeline(
        &mut source,
        &mut sink,
        &ZeroClock,
        LatencyProfile::Live.link_capacity(),
    );
    let (received, video) =
        tokio::time::timeout(SESSION_TIMEOUT, async { tokio::join!(drive, receive) })
            .await
            .expect("the session finishes in time");
    video.expect("receive pipeline");
    assert_eq!(
        received,
        Some(OperatorCommand {
            command_id: WHEELS,
            bytes
        })
    );
}

#[tokio::test]
async fn a_command_arrives_over_raw_quic() {
    a_command_reaches_a_robot_that_sends_no_more_video("quic").await;
}

#[tokio::test]
async fn a_command_arrives_over_webtransport() {
    a_command_reaches_a_robot_that_sends_no_more_video("https").await;
}

#[tokio::test]
async fn a_command_arrives_over_the_websocket_fallback() {
    a_command_reaches_a_robot_that_sends_no_more_video("wss").await;
}

#[tokio::test]
async fn a_command_sent_while_disconnected_never_reaches_the_robot() {
    // long enough for the operator to see the first robot close and stop writing to it
    const CLOSE_NOTICED: Duration = Duration::from_millis(300);
    let tls = TestCert::generate("m2743-reconnect");
    let mut first_robot =
        RemoteWtSink::new("quic://127.0.0.1:0").with_listener(tls.cert(), tls.key());
    let port = first_robot.listen().expect("bind the robot").port();
    let location = format!("quic://127.0.0.1:{port}");
    let mut source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_caller(location.clone(), tls.hash_hex.clone())
        .with_reconnect();
    let operator = source.open_operator_command_channel();

    let robots = async {
        start_video(&mut first_robot).await;
        // dropping the sink without Eos stands in for a lost link
        drop(first_robot);
        tokio::time::sleep(CLOSE_NOTICED).await;
        operator.send(WHEELS, b"drive forward").expect("fits");

        let mut second_robot = bind_when_free(&location, &tls).await;
        let mut commands = second_robot.open_operator_command_channel();
        start_video(&mut second_robot).await;
        let send_after_reconnect = async {
            loop {
                tokio::time::sleep(COMMAND_INTERVAL).await;
                operator.send(ARM, b"raise").expect("fits");
            }
        };
        let first_received = tokio::select! {
            received = commands.recv() => received,
            () = send_after_reconnect => None,
        };
        end_video(&mut second_robot).await;
        first_received
    };
    let mut sink = CollectSink::default();
    let receive = run_simple_pipeline(
        &mut source,
        &mut sink,
        &ZeroClock,
        LatencyProfile::Live.link_capacity(),
    );
    let (first_received, video) =
        tokio::time::timeout(SESSION_TIMEOUT, async { tokio::join!(robots, receive) })
            .await
            .expect("the session finishes in time");
    video.expect("receive pipeline");
    assert_eq!(
        first_received,
        Some(OperatorCommand {
            command_id: ARM,
            bytes: b"raise".to_vec()
        })
    );
}
