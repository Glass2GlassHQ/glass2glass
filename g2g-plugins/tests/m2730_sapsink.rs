// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "udp-egress")]

use std::net::UdpSocket as StdUdpSocket;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use g2g_core::clock::MonotonicClock;
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::PipelineClock;
use g2g_plugins::registry::default_registry;
use g2g_plugins::sap::SAP_PORT;
use g2g_plugins::sdp::SdpMedia;

#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/h264_64x48_25fps_gop10.mkv"
);
const SDP_PAYLOAD_TYPE: &[u8] = b"application/sdp\0";
const IPV4_HEADER_LEN: usize = 8;
const ANNOUNCEMENT_FLAGS: u8 = 0x20;
const DELETION_FLAGS: u8 = 0x24;
const DEADLINE: Duration = Duration::from_secs(20);
// ffmpeg's sap demuxer is listening before the stream starts
const LISTENER_DELAY: Duration = Duration::from_secs(1);
const FFMPEG_FRAMES: u32 = 20;

// both tests take the fixed SAP port
static SAP_PORT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// a failed assertion still stops ffmpeg, which otherwise waits on the SAP port forever
struct KillOnDrop(std::process::Child);
impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
    }
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn free_udp_port() -> u16 {
    let socket = StdUdpSocket::bind("127.0.0.1:0").expect("bind a probe socket");
    socket.local_addr().unwrap().port()
}

fn sap_launch_line(pacing: &str, media_port: u16) -> String {
    format!(
        "filesrc location={FIXTURE} ! matroskademux ! h264parse ! {pacing}rtph264pay \
         ! sapsink host=127.0.0.1 port={media_port} sap-addresses=127.0.0.1 session-name=lecture"
    )
}

struct SapMessage {
    flags: u8,
    hash: [u8; 2],
    payload: String,
}

fn parse_sap(datagram: &[u8]) -> SapMessage {
    let payload = datagram[IPV4_HEADER_LEN..]
        .strip_prefix(SDP_PAYLOAD_TYPE)
        .expect("an application/sdp payload");
    SapMessage {
        flags: datagram[0],
        hash: [datagram[2], datagram[3]],
        payload: String::from_utf8(payload.to_vec()).expect("SDP text"),
    }
}

#[tokio::test]
async fn sapsink_announces_the_stream_and_deletes_it_at_eos() {
    let _port = SAP_PORT_LOCK.lock().await;
    let listener = tokio::net::UdpSocket::bind(("127.0.0.1", SAP_PORT))
        .await
        .expect("bind the SAP port");
    let media = StdUdpSocket::bind("127.0.0.1:0").expect("bind the media receiver");
    let media_port = media.local_addr().unwrap().port();
    let graph = parse_launch(&default_registry(), &sap_launch_line("", media_port))
        .expect("the sapsink line builds");
    let receive = async {
        let mut messages = Vec::new();
        let mut datagram = [0u8; 2048];
        loop {
            let length = listener.recv(&mut datagram).await.expect("receive SAP");
            let message = parse_sap(&datagram[..length]);
            let deletion = message.flags == DELETION_FLAGS;
            messages.push(message);
            if deletion {
                return messages;
            }
        }
    };
    let (run, messages) = tokio::time::timeout(DEADLINE, async {
        tokio::join!(run_graph(graph, &ZeroClock, 4), receive)
    })
    .await
    .expect("the stream ends and its session is deleted");
    run.expect("the pipeline runs");

    let (deletion, announcements) = messages.split_last().unwrap();
    let last = announcements
        .last()
        .expect("an announcement before the deletion");
    assert!(announcements
        .iter()
        .all(|message| message.flags == ANNOUNCEMENT_FLAGS));
    assert!(last.payload.contains("s=lecture\r\n"), "{}", last.payload);
    let described = SdpMedia::parse(&last.payload).expect("an H.264 media section");
    assert_eq!(
        (described.address.as_str(), described.port),
        ("127.0.0.1", media_port)
    );
    assert_eq!((described.payload_type, described.clock_rate), (96, 90_000));
    assert!(
        !described.parameter_sets.is_empty(),
        "the SDP carries the SPS and PPS rtph264pay read"
    );
    assert_eq!(deletion.hash, last.hash, "the deletion names the session");
    let origin_line = last
        .payload
        .lines()
        .find(|line| line.starts_with("o="))
        .unwrap();
    assert_eq!(deletion.payload, format!("{origin_line}\r\n"));
}

// ffmpeg's sap demuxer finds the stream from the announcement alone and decodes it
#[tokio::test]
async fn ffmpeg_sap_demuxer_plays_the_announced_stream() {
    if !ffmpeg_tool::have_ffmpeg() {
        eprintln!("skipping SAP interop without ffmpeg");
        return;
    }
    let _port = SAP_PORT_LOCK.lock().await;
    let mut ffmpeg = KillOnDrop(
        Command::new("ffmpeg")
            .args(["-hide_banner", "-i"])
            .arg(format!("sap://127.0.0.1:{SAP_PORT}"))
            .arg("-frames:v")
            .arg(FFMPEG_FRAMES.to_string())
            .args(["-f", "null", "-"])
            .stderr(Stdio::piped())
            .spawn()
            .expect("ffmpeg starts"),
    );
    tokio::time::sleep(LISTENER_DELAY).await;
    let graph = parse_launch(
        &default_registry(),
        &sap_launch_line("clocksync ! ", free_udp_port()),
    )
    .expect("the sapsink line builds");
    run_graph(graph, &MonotonicClock, 4)
        .await
        .expect("the pipeline runs");

    let started = Instant::now();
    let status = loop {
        if let Some(status) = ffmpeg.0.try_wait().expect("poll ffmpeg") {
            break status;
        }
        assert!(
            started.elapsed() < DEADLINE,
            "ffmpeg did not finish playing the announced stream"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    let mut log = String::new();
    std::io::Read::read_to_string(ffmpeg.0.stderr.as_mut().unwrap(), &mut log).expect("ffmpeg log");
    assert!(status.success(), "{log}");
    assert!(log.contains("Video: h264"), "{log}");
    assert!(log.contains("64x48"), "{log}");
}
