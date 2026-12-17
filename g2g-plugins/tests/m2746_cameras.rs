// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "webtransport")]

use std::time::Duration;

use g2g_core::runtime::{parse_launch, run_simple_pipeline, LatencyProfile, ParseError};
use g2g_core::{AsyncElement, Dim, G2gError, PipelinePacket};
use g2g_plugins::appsrc::register_appsrc;
use g2g_plugins::registry::default_registry;
use g2g_plugins::remotewtcamera::RemoteWtCameraSink;
use g2g_plugins::remotewtsink::RemoteWtSink;
use g2g_plugins::remotewtsrc::RemoteWtSrc;

#[path = "common/indexed_streams.rs"]
mod indexed_streams;
mod webtransport_common;

use indexed_streams::{
    end, free_udp_port, indexed_frame, run_line, Received, PUSH_INTERVAL, SESSION_TIMEOUT,
    VIDEO_CAPS,
};
use webtransport_common::{
    bind_when_free, test_caps, test_frame, CollectSink, NullOut, TestCert, ZeroClock, FRAME_LEN,
};

const WRIST: u8 = 1;
// the same frame size as VIDEO_CAPS, in another shape
const WRIST_CAPS: &str = "video/x-raw,format=RGBA,width=2,height=4,framerate=50/1";

async fn two_cameras_share_a_connection(scheme: &str, video_mode: &str) {
    let test = format!("m2746-{scheme}-{video_mode}");
    let tls = TestCert::generate(&test);
    let port = free_udp_port();
    let robot_line = format!(
        "appsrc channel={test}-main caps={VIDEO_CAPS} ! remotewtsink mode=listener \
           location=quic://127.0.0.1:{port} certificate={} private-key={} video-mode={video_mode} \
           connection-name={test}-robot \
         appsrc channel={test}-wrist caps={WRIST_CAPS} ! remotewtcamerasink \
           connection-name={test}-robot camera={WRIST} video-mode={video_mode}",
        tls.cert(),
        tls.key(),
    );
    let operator_line = format!(
        "remotewtcamerasrc camera={WRIST} connection-name={test}-operator ! appsink channel={test}-wrist-out \
         remotewtsrc mode=caller location={scheme}://127.0.0.1:{port} \
           server-certificate-hashes={} connection-name={test}-operator ! appsink channel={test}-main-out",
        tls.hash_hex,
    );
    let main_feed = register_appsrc(&format!("{test}-main"));
    let wrist_feed = register_appsrc(&format!("{test}-wrist"));
    let mut main = Received::on(&format!("{test}-main-out"));
    let mut wrist = Received::on(&format!("{test}-wrist-out"));

    let drive = async {
        let mut index = 0;
        let pts_ns = |index: u64| index * PUSH_INTERVAL.as_nanos() as u64;
        while !main
            .pts_by_index
            .keys()
            .any(|index| wrist.pts_by_index.contains_key(index))
        {
            main_feed.push(&indexed_frame(index), pts_ns(index));
            wrist_feed.push(&indexed_frame(index), pts_ns(index));
            index += 1;
            tokio::time::sleep(PUSH_INTERVAL).await;
            main.pull_queued();
            wrist.pull_queued();
        }
        end(main_feed).await;
        main.pull_to_end().await;
        let first_after_main_ended = index;
        while wrist.pts_by_index.range(first_after_main_ended..).count() == 0 {
            wrist_feed.push(&indexed_frame(index), pts_ns(index));
            index += 1;
            tokio::time::sleep(PUSH_INTERVAL).await;
            wrist.pull_queued();
        }
        end(wrist_feed).await;
        wrist.pull_to_end().await;
    };
    tokio::time::timeout(SESSION_TIMEOUT, async {
        // a graph that fails ends the test here, while `drive` would push frames until the timeout
        tokio::join!(
            async { run_line(&robot_line).await.expect("robot graph") },
            async { run_line(&operator_line).await.expect("operator graph") },
            drive
        )
    })
    .await
    .expect("the wrist camera keeps arriving after the main one ended");

    for (index, pts_ns) in &wrist.pts_by_index {
        if let Some(main_pts_ns) = main.pts_by_index.get(index) {
            assert_eq!(pts_ns, main_pts_ns, "frames {index} were captured together");
        }
    }
    for (received, width, height) in [(&main, 4, 2), (&wrist, 2, 4)] {
        let caps = received
            .pull
            .caps()
            .expect("caps arrive with the first frame");
        let (received_width, received_height, _) = caps.dims().expect("video caps");
        assert_eq!(
            (received_width, received_height),
            (&Dim::Fixed(width), &Dim::Fixed(height))
        );
    }
}

#[tokio::test]
async fn two_cameras_share_a_raw_quic_connection() {
    for video_mode in ["stream", "stream-per-frame", "datagrams"] {
        two_cameras_share_a_connection("quic", video_mode).await;
    }
}

#[tokio::test]
async fn two_cameras_share_a_webtransport_connection() {
    for video_mode in ["stream", "stream-per-frame", "datagrams"] {
        two_cameras_share_a_connection("https", video_mode).await;
    }
}

#[tokio::test]
async fn two_cameras_share_the_websocket_fallback() {
    two_cameras_share_a_connection("wss", "stream").await;
}

async fn send_frame(camera: &mut RemoteWtCameraSink, index: u8) {
    camera
        .process(
            PipelinePacket::DataFrame(test_frame(index, FRAME_LEN)),
            &mut NullOut,
        )
        .await
        .expect("the camera frame is sent or dropped");
}

async fn a_camera_the_operator_did_not_open_is_dropped(scheme: &str) {
    const FRAMES: u8 = 20;
    let tls = TestCert::generate(&format!("m2746-unwanted-{scheme}"));
    let mut robot = RemoteWtSink::new("quic://127.0.0.1:0").with_listener(tls.cert(), tls.key());
    let mut wrist = robot.open_camera(WRIST);
    let port = robot.listen().expect("bind the robot").port();
    let mut source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_caller(format!("{scheme}://127.0.0.1:{port}"), tls.hash_hex.clone());
    let send_main = async {
        robot.configure_pipeline(&test_caps()).expect("configure");
        for index in 0..FRAMES {
            let mut frame = test_frame(index, FRAME_LEN);
            frame.timing.keyframe = true;
            robot
                .process(PipelinePacket::DataFrame(frame), &mut NullOut)
                .await
                .expect("main frame");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        robot.process(PipelinePacket::Eos, &mut NullOut).await
    };
    let send_wrist = async {
        wrist.configure_pipeline(&test_caps()).expect("configure");
        for index in 0..FRAMES {
            send_frame(&mut wrist, index).await;
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        wrist.process(PipelinePacket::Eos, &mut NullOut).await
    };
    let mut sink = CollectSink::default();
    let receive = run_simple_pipeline(
        &mut source,
        &mut sink,
        &ZeroClock,
        LatencyProfile::Live.link_capacity(),
    );
    let (main_sent, wrist_sent, received) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(send_main, send_wrist, receive)
    })
    .await
    .expect("the session finishes in time");
    main_sent.expect("main camera");
    wrist_sent.expect("a camera nobody watches is no error");
    received.expect("operator graph");
    assert_eq!(sink.frames.len(), usize::from(FRAMES));
}

#[tokio::test]
async fn a_camera_the_operator_did_not_open_is_dropped_over_quic() {
    a_camera_the_operator_did_not_open_is_dropped("quic").await;
}

#[tokio::test]
async fn a_camera_the_operator_did_not_open_is_dropped_over_the_websocket_fallback() {
    a_camera_the_operator_did_not_open_is_dropped("wss").await;
}

#[tokio::test]
async fn every_camera_arrives_again_after_a_reconnect() {
    const FIRST_ROBOT: u8 = 1;
    const SECOND_ROBOT: u8 = 2;
    let tls = TestCert::generate("m2746-reconnect");
    let mut first_robot =
        RemoteWtSink::new("quic://127.0.0.1:0").with_listener(tls.cert(), tls.key());
    let port = first_robot.listen().expect("bind the robot").port();
    let location = format!("quic://127.0.0.1:{port}");
    let mut source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_caller(location.clone(), tls.hash_hex.clone())
        .with_reconnect();
    let mut wrist_source = source.open_camera(WRIST);

    async fn send_both(robot: &mut RemoteWtSink, wrist: &mut RemoteWtCameraSink, index: u8) {
        robot.configure_pipeline(&test_caps()).expect("configure");
        wrist.configure_pipeline(&test_caps()).expect("configure");
        let main_frame = PipelinePacket::DataFrame(test_frame(index, FRAME_LEN));
        let (main_sent, ()) = tokio::join!(
            async { robot.process(main_frame, &mut NullOut).await },
            send_frame(wrist, index)
        );
        main_sent.expect("main frame");
    }
    let robots = async {
        let mut wrist = first_robot.open_camera(WRIST);
        send_both(&mut first_robot, &mut wrist, FIRST_ROBOT).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        // dropping the sinks without Eos stands in for a lost link
        drop((first_robot, wrist));

        let mut second_robot = bind_when_free(&location, &tls).await;
        let mut wrist = second_robot.open_camera(WRIST);
        send_both(&mut second_robot, &mut wrist, SECOND_ROBOT).await;
        let (main_ended, wrist_ended) = tokio::join!(
            async {
                second_robot
                    .process(PipelinePacket::Eos, &mut NullOut)
                    .await
            },
            async { wrist.process(PipelinePacket::Eos, &mut NullOut).await }
        );
        main_ended.expect("main eos");
        wrist_ended.expect("wrist eos");
    };
    let mut main_sink = CollectSink::default();
    let mut wrist_sink = CollectSink::default();
    let link_capacity = LatencyProfile::Live.link_capacity();
    let (main, wrist, ()) = tokio::time::timeout(SESSION_TIMEOUT, async {
        tokio::join!(
            run_simple_pipeline(&mut source, &mut main_sink, &ZeroClock, link_capacity),
            run_simple_pipeline(
                &mut wrist_source,
                &mut wrist_sink,
                &ZeroClock,
                link_capacity
            ),
            robots
        )
    })
    .await
    .expect("the session finishes in time");
    main.expect("main pipeline");
    wrist.expect("wrist pipeline");
    for sink in [&main_sink, &wrist_sink] {
        let robots_seen: Vec<u8> = sink.frames.iter().map(|(_, _, bytes)| bytes[0]).collect();
        assert_eq!(robots_seen, [FIRST_ROBOT, SECOND_ROBOT]);
    }
}

async fn an_operator_camera_the_robot_does_not_have_fails(scheme: &str) {
    let test = format!("m2746-missing-{scheme}");
    let tls = TestCert::generate(&test);
    let mut robot = RemoteWtSink::new("quic://127.0.0.1:0").with_listener(tls.cert(), tls.key());
    let _wrist = robot.open_camera(WRIST);
    let port = robot.listen().expect("bind the robot").port();
    let operator_line = format!(
        "remotewtsrc mode=caller location={scheme}://127.0.0.1:{port} \
           server-certificate-hashes={} connection-name={test}-operator ! fakesink \
         remotewtcamerasrc camera={WRIST} connection-name={test}-operator ! fakesink \
         remotewtcamerasrc camera={} connection-name={test}-operator ! fakesink",
        tls.hash_hex,
        WRIST + 1,
    );
    let send_main = async {
        robot.configure_pipeline(&test_caps()).expect("configure");
        let frame = PipelinePacket::DataFrame(test_frame(0, FRAME_LEN));
        robot
            .process(frame, &mut NullOut)
            .await
            .expect("main frame");
        // the robot stays connected, so only its list of cameras can fail the operator
        std::future::pending::<()>().await;
    };
    let operator = tokio::select! {
        () = send_main => unreachable!("the robot never ends"),
        operator = run_line(&operator_line) => operator,
    };
    assert!(
        matches!(operator, Err(G2gError::NotConfigured)),
        "{operator:?}"
    );
}

#[tokio::test]
async fn an_operator_camera_the_robot_does_not_have_fails_over_quic() {
    an_operator_camera_the_robot_does_not_have_fails("quic").await;
}

#[tokio::test]
async fn an_operator_camera_the_robot_does_not_have_fails_over_the_websocket_fallback() {
    an_operator_camera_the_robot_does_not_have_fails("wss").await;
}

#[tokio::test]
async fn a_camera_the_next_robot_does_not_have_ends() {
    let tls = TestCert::generate("m2746-next-robot");
    let mut first_robot =
        RemoteWtSink::new("quic://127.0.0.1:0").with_listener(tls.cert(), tls.key());
    let port = first_robot.listen().expect("bind the robot").port();
    let location = format!("quic://127.0.0.1:{port}");
    let mut source = RemoteWtSrc::new("127.0.0.1:0".parse().unwrap())
        .with_caller(location.clone(), tls.hash_hex.clone())
        .with_reconnect();
    let mut wrist_source = source.open_camera(WRIST);
    let mut main_sink = CollectSink::default();
    let mut wrist_sink = CollectSink::default();
    let link_capacity = LatencyProfile::Live.link_capacity();

    let robots = async {
        let mut wrist = first_robot.open_camera(WRIST);
        first_robot
            .configure_pipeline(&test_caps())
            .expect("configure");
        wrist.configure_pipeline(&test_caps()).expect("configure");
        let main_frame = PipelinePacket::DataFrame(test_frame(0, FRAME_LEN));
        let (main_sent, ()) = tokio::join!(
            async { first_robot.process(main_frame, &mut NullOut).await },
            send_frame(&mut wrist, 0)
        );
        main_sent.expect("main frame");
        tokio::time::sleep(Duration::from_millis(200)).await;
        // dropping the sinks without Eos stands in for a lost link
        drop((first_robot, wrist));

        let mut second_robot = bind_when_free(&location, &tls).await;
        second_robot
            .configure_pipeline(&test_caps())
            .expect("configure");
        let main_frame = PipelinePacket::DataFrame(test_frame(1, FRAME_LEN));
        second_robot
            .process(main_frame, &mut NullOut)
            .await
            .expect("main frame");
        second_robot
    };
    let run_main = run_simple_pipeline(&mut source, &mut main_sink, &ZeroClock, link_capacity);
    let run_wrist = run_simple_pipeline(
        &mut wrist_source,
        &mut wrist_sink,
        &ZeroClock,
        link_capacity,
    );
    // the second robot stays connected, so only its list of cameras can end the wrist source
    let session = async { tokio::join!(run_wrist, robots) };
    let (wrist, _second_robot) = tokio::select! {
        main = run_main => panic!("the main camera ended first: {main:?}"),
        session = tokio::time::timeout(SESSION_TIMEOUT, session) => {
            session.expect("the wrist source ends in time")
        }
    };
    wrist.expect("wrist pipeline");
    assert_eq!(wrist_sink.frames.len(), 1);
}

#[tokio::test]
async fn a_camera_sink_without_a_number_fails() {
    let result = run_line(
        "videotestsrc num-buffers=1 ! remotewtsink connection-name=m2746-no-number \
         videotestsrc num-buffers=1 ! remotewtcamerasink connection-name=m2746-no-number",
    )
    .await;
    assert!(matches!(result, Err(G2gError::NotConfigured)), "{result:?}");
}

#[tokio::test]
async fn a_max_bitrate_below_the_min_bitrate_fails() {
    let result =
        run_line("videotestsrc num-buffers=1 ! remotewtsink max-bitrate=100000 min-bitrate=200000")
            .await;
    assert!(matches!(result, Err(G2gError::NotConfigured)), "{result:?}");
}

#[test]
fn a_second_camera_with_the_same_number_is_refused() {
    let parsed = parse_launch(
        &default_registry(),
        "videotestsrc ! remotewtcamerasink connection-name=m2746-twice camera=1 \
         videotestsrc ! remotewtcamerasink camera=2 connection-name=m2746-twice \
         videotestsrc ! remotewtcamerasink connection-name=m2746-twice camera=1",
    )
    .map(|_| ());
    assert!(
        matches!(&parsed, Err(ParseError::BadValue { key, .. }) if key == "camera"),
        "{parsed:?}"
    );
}
