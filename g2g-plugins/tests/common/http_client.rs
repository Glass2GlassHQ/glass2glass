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
