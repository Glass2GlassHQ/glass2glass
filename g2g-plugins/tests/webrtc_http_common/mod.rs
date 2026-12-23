// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Instant;

use str0m::change::SdpOffer;
use str0m::crypto::from_feature_flags;
use str0m::{Candidate, Rtc, RtcConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream, UdpSocket};

// read one HTTP request from `stream` and return its request line and body
pub(crate) async fn read_request(stream: &mut TcpStream) -> (String, String) {
    let mut request = Vec::new();
    let mut buf = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut buf).await.unwrap();
        assert_ne!(n, 0, "the client closed before sending a request");
        request.extend_from_slice(&buf[..n]);
        if let Some(at) = request.windows(4).position(|w| w == b"\r\n\r\n") {
            break at + 4;
        }
    };
    let headers = String::from_utf8(request[..header_end].to_vec()).unwrap();
    let content_length: usize = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().unwrap())
        })
        .unwrap_or(0);
    while request.len() < header_end + content_length {
        let n = stream.read(&mut buf).await.unwrap();
        assert_ne!(n, 0, "the client closed mid-body");
        request.extend_from_slice(&buf[..n]);
    }
    let request_line = headers.lines().next().unwrap_or_default().to_string();
    let body = String::from_utf8(request[header_end..].to_vec()).unwrap();
    (request_line, body)
}

// accepts one WHIP or WHEP offer on `listener` with a 201 and returns the answering peer
pub(crate) async fn answer_offer(listener: &TcpListener) -> (Rtc, UdpSocket) {
    let (mut stream, _) = listener.accept().await.unwrap();
    let (_, offer) = read_request(&mut stream).await;
    let (rtc, socket, answer) = answering_peer(&offer).await;
    let response = format!(
        "HTTP/1.1 201 Created\r\nContent-Type: application/sdp\r\n\
         Location: /whip/closing\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{answer}",
        answer.len()
    );
    stream.write_all(response.as_bytes()).await.unwrap();
    (rtc, socket)
}

// a peer that accepted `offer`, its socket and its answer
pub(crate) async fn answering_peer(offer: &str) -> (Rtc, UdpSocket, String) {
    let candidate_ip: IpAddr = offer
        .lines()
        .find(|l| l.starts_with("a=candidate:"))
        .and_then(|l| l.split_whitespace().nth(4))
        .expect("the offer carries a host candidate")
        .parse()
        .unwrap();
    let socket = UdpSocket::bind((candidate_ip, 0)).await.unwrap();
    let local = socket.local_addr().unwrap();
    let mut rtc = RtcConfig::new()
        .set_crypto_provider(Arc::new(from_feature_flags()))
        .build(Instant::now());
    rtc.add_local_candidate(Candidate::host(local, "udp").unwrap());
    let answer = rtc
        .sdp_api()
        .accept_offer(SdpOffer::from_sdp_string(offer).unwrap())
        .unwrap()
        .to_sdp_string();
    (rtc, socket, answer)
}
