// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

pub(crate) const LOOPBACK: &str = "127.0.0.1";
pub(crate) const HEAD_END: &[u8] = b"\r\n\r\n";

pub(crate) async fn send_request(port: u16, method: &str, path: &str) -> TcpStream {
    let mut stream = TcpStream::connect((LOOPBACK, port)).await.expect("connect");
    stream
        .write_all(format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n\r\n").as_bytes())
        .await
        .expect("send request");
    stream
}

pub(crate) fn split_response(response: &[u8]) -> (String, Vec<u8>) {
    let head_end = response
        .windows(HEAD_END.len())
        .position(|window| window == HEAD_END)
        .expect("response head");
    let head = String::from_utf8(response[..head_end].to_vec()).expect("ascii head");
    (head, response[head_end + HEAD_END.len()..].to_vec())
}

pub(crate) async fn request(port: u16, method: &str, path: &str) -> (String, Vec<u8>) {
    let mut stream = send_request(port, method, path).await;
    let mut response = Vec::new();
    stream.read_to_end(&mut response).await.expect("read");
    split_response(&response)
}

pub(crate) fn dechunk(mut body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let line_end = body
            .windows(2)
            .position(|window| window == b"\r\n")
            .expect("chunk size line");
        let size_text = std::str::from_utf8(&body[..line_end]).expect("ascii size");
        let size = usize::from_str_radix(size_text, 16).expect("hex chunk size");
        body = &body[line_end + 2..];
        if size == 0 {
            assert_eq!(body, b"\r\n", "the last chunk ends the body");
            return out;
        }
        out.extend_from_slice(&body[..size]);
        assert_eq!(&body[size..size + 2], b"\r\n", "chunk data ends in CRLF");
        body = &body[size + 2..];
    }
}
