// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(
    feature = "udp-ingress",
    any(target_os = "linux", target_os = "macos", windows),
    feature = "ffmpeg"
))]

use std::net::UdpSocket as StdUdpSocket;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

#[path = "common/ffmpeg_tool.rs"]
mod ffmpeg_tool;
mod framemd5_common;
use framemd5_common::{decoded_i420_md5s, ffmpeg_frame_md5s, pipeline_i420_md5s};

const WIDTH: usize = 64;
const HEIGHT: usize = 48;
const I420_FRAME_SIZE: usize = WIDTH * HEIGHT * 3 / 2;
const STREAM_SECONDS: u32 = 6;
const FRAME_RATE: u32 = 25;
// sapsrc is waiting for the announcement before ffmpeg starts
const LISTENER_DELAY: Duration = Duration::from_secs(1);
const DEADLINE: Duration = Duration::from_secs(30);
// frames lost before the media sockets bind and the first keyframe arrives
const MIN_RECEIVED_FRAMES: usize = (STREAM_SECONDS * FRAME_RATE / 2) as usize;

// a failed assertion still stops ffmpeg, which otherwise keeps streaming
struct KillOnDrop(std::process::Child);
impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
    }
}

// ffmpeg's sap muxer sends stream N to the base port plus 2N
fn free_port_pair() -> u16 {
    loop {
        let video = StdUdpSocket::bind("127.0.0.1:0").expect("bind a probe socket");
        let port = video.local_addr().unwrap().port();
        if port
            .checked_add(2)
            .is_some_and(|audio| StdUdpSocket::bind(("127.0.0.1", audio)).is_ok())
        {
            return port;
        }
    }
}

fn spawn_sap_announcer(media_port: u16, reference: &Path) -> KillOnDrop {
    let video_source =
        format!("testsrc2=size={WIDTH}x{HEIGHT}:rate={FRAME_RATE}:duration={STREAM_SECONDS}");
    let audio_source = format!("sine=frequency=440:duration={STREAM_SECONDS}");
    let outputs = format!(
        "[f=sap]sap://127.0.0.1:{media_port}?announce_addr=127.0.0.1|[select=v:f=h264]{}",
        reference.display()
    );
    KillOnDrop(
        Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-re",
                "-f",
                "lavfi",
                "-i",
            ])
            .arg(video_source)
            .args(["-f", "lavfi", "-i"])
            .arg(audio_source)
            .args(["-map", "0:v", "-map", "1:a"])
            .args([
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-g",
                "10",
                "-pix_fmt",
                "yuv420p",
            ])
            .args(["-c:a", "libopus", "-f", "tee"])
            .arg(outputs)
            .stdout(Stdio::null())
            .spawn()
            .expect("ffmpeg starts"),
    )
}

fn write_reference_md5s(reference: &Path) {
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(reference)
        .args(["-map", "0:v", "-pix_fmt", "yuv420p", "-f", "framemd5"])
        .arg(format!("{}.framemd5", reference.display()))
        .status()
        .expect("ffmpeg runs");
    assert!(status.success(), "ffmpeg hashes the reference frames");
}

// ffmpeg's sap muxer announces an H.264 + Opus session, sapsrc receives both
// media lines and ends on the deletion ffmpeg sends when it closes
#[tokio::test]
async fn sapsrc_receives_the_session_ffmpeg_announces() {
    if !ffmpeg_tool::have_ffmpeg() {
        eprintln!("skipping SAP interop without ffmpeg");
        return;
    }
    let scratch = std::env::temp_dir().join(format!("g2g-m2778-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).expect("scratch directory");
    let reference = scratch.join("reference.h264");
    let audio = scratch.join("audio.opus");
    let receive = format!(
        "sapsrc name=s originating-source=127.0.0.1 \
         s.src_1 ! filesink location={} \
         s.src_0 ! avdec_h264",
        audio.display()
    );
    let media_port = free_port_pair();
    let announce = async {
        tokio::time::sleep(LISTENER_DELAY).await;
        spawn_sap_announcer(media_port, &reference)
    };
    let (received, mut ffmpeg) = tokio::time::timeout(DEADLINE, async {
        tokio::join!(pipeline_i420_md5s(&receive, I420_FRAME_SIZE), announce)
    })
    .await
    .expect("the session ends with ffmpeg's deletion");
    assert!(ffmpeg.0.wait().expect("ffmpeg exits").success());

    write_reference_md5s(&reference);
    let reference_path = reference.to_str().unwrap();
    let sent = ffmpeg_frame_md5s(reference_path);
    // g2g decodes the reference as ffmpeg does, so a received frame that matches none is a transport fault
    let reference_decoded = decoded_i420_md5s(reference_path, sent.frame_size).await;
    let audio_bytes = std::fs::metadata(&audio).expect("received audio").len();
    std::fs::remove_dir_all(&scratch).ok();

    assert_eq!(sent.frame_size, I420_FRAME_SIZE);
    assert_eq!(reference_decoded, sent.md5s);
    let sent = sent.md5s;
    assert!(
        received.len() >= MIN_RECEIVED_FRAMES,
        "{} of {} frames received",
        received.len(),
        sent.len()
    );
    assert!(
        sent.windows(received.len())
            .any(|window| window == received),
        "the {} frames received are not a run of the {} sent",
        received.len(),
        sent.len()
    );
    assert!(audio_bytes > 0, "the Opus media line delivers frames");
}
