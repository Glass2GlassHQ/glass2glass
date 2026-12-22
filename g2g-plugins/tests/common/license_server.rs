// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::mpsc::{channel, Receiver};
use std::thread;

use g2g_plugins::textencoding::{base64_encode, hex_decode};

pub(crate) fn base64url(hex: &str) -> String {
    base64_encode(&hex_decode(hex).unwrap())
        .trim_end_matches('=')
        .replace('+', "-")
        .replace('/', "_")
}

pub(crate) fn requested_kids(request: &str) -> Vec<String> {
    let request: serde_json::Value = serde_json::from_str(request).unwrap();
    let kids = request["kids"].as_array().unwrap();
    kids.iter()
        .map(|kid| String::from(kid.as_str().unwrap()))
        .collect()
}

// answers each POST with the status and body `respond` gives for its body, and sends each request body on
pub(crate) fn license_server(
    respond: impl Fn(&str) -> (&'static str, String) + Send + 'static,
) -> (String, Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/license", listener.local_addr().unwrap());
    let (requests, received) = channel();
    thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request_line = String::new();
            reader.read_line(&mut request_line).unwrap();
            let mut content_length = 0;
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                if header.trim().is_empty() {
                    break;
                }
                if let Some(length) = header.to_lowercase().strip_prefix("content-length:") {
                    content_length = length.trim().parse().unwrap();
                }
            }
            let mut request = vec![0; content_length];
            reader.read_exact(&mut request).unwrap();
            assert!(request_line.starts_with("POST /license "), "{request_line}");
            let request = String::from_utf8(request).unwrap();
            let (status, body) = respond(&request);
            let _ = requests.send(request);
            // a client that stops reading an oversized body closes the socket
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    (url, received)
}
