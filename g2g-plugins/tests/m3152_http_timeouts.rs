// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "hls", feature = "dash", feature = "http-client-sink"))]

#[path = "common/dash_live_server.rs"]
mod dash_live_server;
#[path = "common/hls_mux_fixture.rs"]
mod hls_mux_fixture;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use g2g_core::frame::{FrameTiming, PipelinePacket};
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, G2gError, HardwareError, HttpTransportFailure, OutputSink,
    PropValue, PushOutcome,
};
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::hlssrc::HlsSrc;
use g2g_plugins::httpclientsink::HttpClientSink;
use g2g_plugins::httpsrc::HttpSrc;

use dash_live_server::{now_unix, xs_datetime};
use hls_mux_fixture::{bytestream, frame, CaptureSink, NullSink};

const TIMED_OUT: G2gError =
    G2gError::Hardware(HardwareError::HttpTransport(HttpTransportFailure::Timeout));
// past the sources' 15 s limit, and short of the 20 s segments the servers here list
const HELD_FOR: Duration = Duration::from_secs(18);

fn read_head(stream: &mut TcpStream) -> String {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
        head.push(byte[0]);
    }
    String::from_utf8(head).unwrap()
}

fn send_head(stream: &mut TcpStream, body_len: usize) {
    let head =
        format!("HTTP/1.1 200 OK\r\nContent-Length: {body_len}\r\nConnection: close\r\n\r\n");
    let _ = stream.write_all(head.as_bytes());
}

fn send_body(stream: &mut TcpStream, body: &[u8]) {
    send_head(stream, body.len());
    let _ = stream.write_all(body);
}

fn hold_until_closed(stream: &mut TcpStream) {
    let mut bytes = [0u8; 1024];
    while stream.read(&mut bytes).unwrap_or(0) > 0 {}
}

// answers each request with its head on a thread of its own, and gives the server's origin
fn serve(answer: impl Fn(&str, &mut TcpStream) + Send + Sync + 'static) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let answer = Arc::new(answer);
    thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let answer = answer.clone();
            thread::spawn(move || {
                let head = read_head(&mut stream);
                answer(&head, &mut stream);
            });
        }
    });
    origin
}

fn path_of(head: &str) -> &str {
    head.split_whitespace().nth(1).unwrap_or("")
}

async fn play(mut source: impl SourceLoop) -> Result<Vec<u8>, G2gError> {
    let caps = source.intercept_caps().await?;
    source.configure_pipeline(&caps)?;
    let mut received = CaptureSink::default();
    source.run(&mut received).await?;
    Ok(received
        .frames
        .into_iter()
        .flat_map(|(bytes, _)| bytes)
        .collect())
}

fn http_source(origin: &str, timeout_s: u64) -> HttpSrc {
    let mut source = HttpSrc::new(origin, bytestream(ByteStreamEncoding::MpegTs));
    source
        .set_property("timeout", PropValue::Uint(timeout_s))
        .unwrap();
    source
}

#[tokio::test]
async fn httpsrc_fails_on_a_server_that_stops_sending() {
    let origin = serve(|_, stream| {
        send_head(stream, 1_000_000);
        let _ = stream.write_all(&[0; 1000]);
        hold_until_closed(stream);
    });
    assert_eq!(play(http_source(&origin, 1)).await, Err(TIMED_OUT));

    let silent = serve(|_, stream| hold_until_closed(stream));
    assert_eq!(play(http_source(&silent, 1)).await, Err(TIMED_OUT));
}

#[tokio::test]
async fn httpsrc_reads_a_slow_steady_server_to_the_end() {
    const PIECES: usize = 6;
    const PIECE: [u8; 100] = [7; 100];
    let origin = serve(|_, stream| {
        send_head(stream, PIECES * PIECE.len());
        for _ in 0..PIECES {
            let _ = stream.write_all(&PIECE);
            thread::sleep(Duration::from_millis(300));
        }
    });
    assert_eq!(
        play(http_source(&origin, 1)).await,
        Ok(PIECE.repeat(PIECES))
    );
}

#[test]
fn httpsrc_has_the_timeout_of_souphttpsrc() {
    let mut source = HttpSrc::new("http://localhost/", bytestream(ByteStreamEncoding::MpegTs));
    assert_eq!(source.get_property("timeout"), Some(PropValue::Uint(15)));
    assert!(source
        .set_property("timeout", PropValue::Uint(3601))
        .is_err());
    source.set_property("timeout", PropValue::Uint(0)).unwrap();
    assert_eq!(source.get_property("timeout"), Some(PropValue::Uint(0)));
}

fn hls_playlist() -> String {
    "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1.0,\nsegment.ts\n#EXT-X-ENDLIST\n".into()
}

fn mpd(duration_secs: u32) -> String {
    format!(
        "<MPD xmlns=\"urn:mpeg:dash:schema:mpd:2011\" type=\"static\" minBufferTime=\"PT1S\" \
         mediaPresentationDuration=\"PT{duration_secs}S\"><Period>\
         <AdaptationSet mimeType=\"video/mp2t\"><Representation id=\"ts\" bandwidth=\"300000\">\
         <SegmentList duration=\"{duration_secs}\"><SegmentURL media=\"segment.ts\"/></SegmentList>\
         </Representation></AdaptationSet></Period></MPD>"
    )
}

// sends word of each request for a segment, and answers none of them whole
fn serve_stalled_segments(manifest: String) -> (String, Receiver<()>) {
    let (requested, requests) = channel();
    let origin = serve(move |head, stream| {
        if path_of(head) == "/segment.ts" {
            send_head(stream, 1_000_000);
            let _ = stream.write_all(&[0; 1000]);
            let _ = requested.send(());
            hold_until_closed(stream);
        } else {
            send_body(stream, manifest.as_bytes());
        }
    });
    (origin, requests)
}

async fn wait_for(requests: &Receiver<()>) {
    while requests.try_recv().is_err() {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

// the retries after the first stall run on tokio's paused clock, which skips the waits
async fn play_stalled(
    source: impl SourceLoop,
    requests: Receiver<()>,
) -> Result<Vec<u8>, G2gError> {
    let skip_waits = async {
        wait_for(&requests).await;
        tokio::time::pause();
        core::future::pending::<()>().await
    };
    // on the paused clock, past every retry
    let bounded = tokio::time::timeout(Duration::from_secs(120), play(source));
    tokio::select! {
        played = bounded => played.expect("the source gives up"),
        () = skip_waits => unreachable!(),
    }
}

#[tokio::test]
async fn hlssrc_fails_on_a_server_that_stops_sending() {
    let (origin, requests) = serve_stalled_segments(hls_playlist());
    let source = HlsSrc::new(format!("{origin}/media.m3u8"));
    assert_eq!(play_stalled(source, requests).await, Err(TIMED_OUT));
}

#[tokio::test]
async fn dashsrc_fails_on_a_server_that_stops_sending() {
    let (origin, requests) = serve_stalled_segments(mpd(1));
    let source = DashSrc::new(format!("{origin}/dash.mpd"));
    assert_eq!(play_stalled(source, requests).await, Err(TIMED_OUT));
}

// moves tokio's clock over each hold, then lets the server go on
async fn while_held<T>(
    playing: impl core::future::Future<Output = T>,
    held: Receiver<()>,
    go_on: Sender<()>,
) -> T {
    let release = async {
        loop {
            wait_for(&held).await;
            tokio::time::pause();
            tokio::time::advance(HELD_FOR).await;
            tokio::time::resume();
            let _ = go_on.send(());
        }
    };
    tokio::select! {
        played = playing => played,
        () = release => unreachable!(),
    }
}

#[tokio::test]
async fn hlssrc_waits_for_a_held_playlist_reload() {
    const PARTS: usize = 4;
    fn part_body(index: usize) -> Vec<u8> {
        vec![index as u8; 100]
    }
    fn playlist(parts: usize) -> String {
        let mut text = String::from(
            "#EXTM3U\n#EXT-X-VERSION:9\n#EXT-X-TARGETDURATION:20\n\
             #EXT-X-SERVER-CONTROL:CAN-BLOCK-RELOAD=YES,PART-HOLD-BACK=0.3\n\
             #EXT-X-PART-INF:PART-TARGET=0.1\n#EXT-X-MEDIA-SEQUENCE:0\n",
        );
        for part in 0..parts {
            text.push_str(&format!("#EXT-X-PART:DURATION=0.1,URI=\"part{part}\"\n"));
        }
        if parts == PARTS {
            text.push_str("#EXTINF:0.4,\nsegment.ts\n#EXT-X-ENDLIST\n");
        }
        text
    }
    let (hold, held) = channel();
    let (go_on, released) = channel();
    let released = std::sync::Mutex::new(released);
    let origin = serve(move |head, stream| {
        let path = path_of(head);
        if let Some(part) = path.strip_prefix("/part") {
            send_body(stream, &part_body(part.parse().unwrap()));
        } else if let Some((_, wanted)) = path.split_once("_HLS_part=") {
            hold.send(()).unwrap();
            released.lock().unwrap().recv().unwrap();
            let wanted: usize = wanted.parse().unwrap();
            send_body(stream, playlist(wanted + 1).as_bytes());
        } else {
            send_body(stream, playlist(PARTS - 2).as_bytes());
        }
    });
    let source = HlsSrc::new(format!("{origin}/live.m3u8"));
    let all: Vec<u8> = (0..PARTS).flat_map(part_body).collect();
    assert_eq!(while_held(play(source), held, go_on).await, Ok(all));
}

struct EndAfter {
    received: Vec<u8>,
    bytes: usize,
}

impl OutputSink for EndAfter {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            let bytes = frame.domain.as_system_slice().unwrap();
            self.received.extend_from_slice(bytes);
        }
        core::task::Poll::Ready(if self.received.len() < self.bytes {
            Ok(PushOutcome::Accepted)
        } else {
            Err(G2gError::Shutdown)
        })
    }
}

#[tokio::test]
async fn dashsrc_low_latency_waits_for_a_held_segment() {
    const HALF: [u8; 188] = [0x47; 188];
    let manifest = format!(
        "<MPD xmlns=\"urn:mpeg:dash:schema:mpd:2011\" type=\"dynamic\" minBufferTime=\"PT1S\" \
         availabilityStartTime=\"{}\" minimumUpdatePeriod=\"PT100S\" \
         suggestedPresentationDelay=\"PT0S\"><Period id=\"1\" start=\"PT0S\">\
         <AdaptationSet mimeType=\"video/mp2t\"><Representation id=\"ts\" bandwidth=\"300000\">\
         <SegmentTemplate media=\"$Number$.ts\" startNumber=\"1\" duration=\"20\" \
         availabilityTimeOffset=\"19\" availabilityTimeComplete=\"false\"/>\
         </Representation></AdaptationSet></Period></MPD>",
        xs_datetime(now_unix() - 110.0)
    );
    let (hold, held) = channel();
    let (go_on, released) = channel();
    let released = std::sync::Mutex::new(released);
    let origin = serve(move |head, stream| {
        if !path_of(head).ends_with(".ts") {
            return send_body(stream, manifest.as_bytes());
        }
        let wait = || {
            hold.send(()).unwrap();
            released.lock().unwrap().recv().unwrap();
        };
        wait();
        send_head(stream, 2 * HALF.len());
        let _ = stream.write_all(&HALF);
        wait();
        let _ = stream.write_all(&HALF);
    });
    let mut source = DashSrc::new(format!("{origin}/dash.mpd")).with_low_latency();
    let caps = source.intercept_caps().await.unwrap();
    source.configure_pipeline(&caps).unwrap();
    let mut sink = EndAfter {
        received: Vec::new(),
        bytes: 2 * HALF.len(),
    };
    let ended = while_held(source.run(&mut sink), held, go_on).await;
    assert_eq!(ended.map(|_| ()), Err(G2gError::Shutdown));
    assert_eq!(sink.received, HALF.repeat(2));
}

fn http_sink(origin: &str, timeout_s: u64) -> HttpClientSink {
    let mut sink = HttpClientSink::new(origin).unwrap();
    sink.set_property("timeout", PropValue::Uint(timeout_s))
        .unwrap();
    sink.configure_pipeline(&bytestream(ByteStreamEncoding::MpegTs))
        .unwrap();
    sink
}

async fn upload(sink: &mut HttpClientSink, body: Vec<u8>) -> Result<(), G2gError> {
    sink.process(frame(body, FrameTiming::default()), &mut NullSink)
        .await?;
    sink.process(PipelinePacket::Eos, &mut NullSink).await
}

#[tokio::test]
async fn httpclientsink_fails_on_a_server_that_never_answers() {
    let silent = serve(|_, stream| hold_until_closed(stream));
    let uploaded = upload(&mut http_sink(&silent, 1), vec![0; 1000]).await;
    assert_eq!(uploaded, Err(TIMED_OUT));

    let unread = serve(|_, _| thread::sleep(Duration::from_secs(60)));
    let uploaded = upload(&mut http_sink(&unread, 1), vec![0; 50_000_000]).await;
    assert_eq!(uploaded, Err(TIMED_OUT));
}

#[tokio::test]
async fn httpclientsink_finishes_a_long_upload() {
    const BODY_BYTES: usize = 24 << 20;
    const READ_BYTES: usize = 2 << 20;
    let (length, lengths) = channel();
    let origin = serve(move |head, stream| {
        let declared = head.lines().find_map(|line| {
            line.to_lowercase()
                .strip_prefix("content-length: ")?
                .parse()
                .ok()
        });
        length.send(declared).unwrap();
        let mut piece = vec![0; READ_BYTES];
        for _ in 0..BODY_BYTES / READ_BYTES {
            stream.read_exact(&mut piece).unwrap();
            thread::sleep(Duration::from_millis(300));
        }
        let _ = stream.write_all(b"HTTP/1.1 201 Created\r\nContent-Length: 0\r\n\r\n");
    });
    let uploaded = upload(&mut http_sink(&origin, 2), vec![5; BODY_BYTES]).await;
    assert_eq!(uploaded, Ok(()));
    assert_eq!(lengths.try_iter().collect::<Vec<_>>(), [Some(BODY_BYTES)]);
}
