// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, FrameTiming, G2gError, OutputSink, PipelinePacket,
    PushOutcome,
};
use g2g_plugins::httpclientsink::HttpClientSink;

const FRAMES: usize = 200;
const FRAME_LEN: usize = 1316;

#[derive(Clone, Debug)]
pub(crate) struct Put {
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) body: Vec<u8>,
}

impl Put {
    pub(crate) fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(header, _)| header.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

fn read_put(reader: &mut BufReader<TcpStream>) -> Option<Put> {
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).ok()? == 0 {
        return None;
    }
    let mut words = request_line.split_whitespace();
    let (method, path) = (words.next()?.to_string(), words.next()?.to_string());
    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).ok()?;
        let Some((name, value)) = line.trim_end().split_once(':') else {
            break;
        };
        headers.push((name.to_string(), value.trim().to_string()));
    }
    let mut put = Put {
        method,
        path,
        headers,
        body: Vec::new(),
    };
    let length: usize = put.header("content-length")?.parse().ok()?;
    put.body = vec![0; length];
    reader.read_exact(&mut put.body).ok()?;
    Some(put)
}

pub(crate) struct Server {
    pub(crate) origin: String,
    puts: Arc<Mutex<Vec<Put>>>,
}

impl Server {
    pub(crate) fn puts(&self) -> Vec<Put> {
        self.puts.lock().unwrap().clone()
    }
}

// answers the Nth request with the status line and headers `answer` gives for it
pub(crate) fn serve(answer: impl Fn(usize, &Put) -> String + Send + 'static) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let puts = Arc::new(Mutex::new(Vec::new()));
    let recorded = puts.clone();
    thread::spawn(move || {
        for stream in listener.incoming().map_while(Result::ok) {
            let mut reader = BufReader::new(stream);
            while let Some(put) = read_put(&mut reader) {
                let index = recorded.lock().unwrap().len();
                let head = answer(index, &put);
                recorded.lock().unwrap().push(put);
                let response = format!("HTTP/1.1 {head}Content-Length: 0\r\n\r\n");
                if reader.get_mut().write_all(response.as_bytes()).is_err() {
                    break;
                }
            }
        }
    });
    Server { origin, puts }
}

struct Discard;

impl OutputSink for Discard {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        packet.take();
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn payload(index: usize) -> Vec<u8> {
    (0..FRAME_LEN).map(|i| (index * 31 + i) as u8).collect()
}

pub(crate) fn stream() -> Vec<u8> {
    (0..FRAMES).flat_map(payload).collect()
}

pub(crate) async fn send_stream(sink: &mut HttpClientSink) -> Result<(), G2gError> {
    let caps = Caps::ByteStream {
        encoding: ByteStreamEncoding::MpegTs,
    };
    sink.configure_pipeline(&caps)?;
    for index in 0..FRAMES {
        let frame = Frame::from_system_bytes(payload(index), FrameTiming::default(), index as u64);
        sink.process(PipelinePacket::DataFrame(frame), &mut Discard)
            .await?;
    }
    sink.process(PipelinePacket::Eos, &mut Discard).await
}
