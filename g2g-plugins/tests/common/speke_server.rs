// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use g2g_core::{MultiInputElement, PropValue};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::textencoding::{base64_encode, uuid_bytes, uuid_text};

pub(crate) const CONTENT_ID: &str = "abc123";
pub(crate) const WIDEVINE_SYSTEM_UUID: &str = "edef8ba9-79d6-4ace-a3c8-27dcd51d21ed";
const CPIX_NAMESPACE: &str = "urn:dashif:org:cpix";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CpixRequest {
    pub(crate) content_id: String,
    pub(crate) kid: [u8; 16],
    pub(crate) scheme: String,
    pub(crate) system_ids: Vec<String>,
    pub(crate) period: Option<u64>,
    pub(crate) speke_version: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) enum Answer {
    Key,
    Status(u16),
    Late(Duration),
}

pub(crate) type RequestLog = Arc<Mutex<Vec<CpixRequest>>>;

pub(crate) fn key_for(kid: [u8; 16]) -> [u8; 16] {
    kid.map(|byte| byte ^ 0x5a)
}

fn cpix_request(body: &str) -> CpixRequest {
    let document = roxmltree::Document::parse(body).unwrap();
    let named = |name: &'static str| {
        document.descendants().filter(move |node| {
            node.tag_name().namespace() == Some(CPIX_NAMESPACE) && node.tag_name().name() == name
        })
    };
    let content_key = named("ContentKey").next().unwrap();
    CpixRequest {
        content_id: document
            .root_element()
            .attribute("contentId")
            .unwrap()
            .into(),
        kid: uuid_bytes(content_key.attribute("kid").unwrap()).unwrap(),
        scheme: content_key
            .attribute("commonEncryptionScheme")
            .unwrap()
            .into(),
        system_ids: named("DRMSystem")
            .map(|system| system.attribute("systemId").unwrap().into())
            .collect(),
        period: named("ContentKeyPeriod")
            .next()
            .map(|period| period.attribute("index").unwrap().parse().unwrap()),
        speke_version: None,
    }
}

fn cpix_response(request: &CpixRequest, pssh: &[u8]) -> String {
    // SPEKE v2's live response example, cut to one key and the requested systems
    let kid = uuid_text(&request.kid);
    let key = base64_encode(&key_for(request.kid));
    let pssh = base64_encode(pssh);
    let systems: String = request
        .system_ids
        .iter()
        .map(|system_id| {
            format!(
                r#"<cpix:DRMSystem kid="{kid}" systemId="{system_id}"><cpix:PSSH>{pssh}</cpix:PSSH></cpix:DRMSystem>"#
            )
        })
        .collect();
    let (periods, period_filter) = match request.period {
        Some(index) => (
            format!(
                r#"<cpix:ContentKeyPeriodList><cpix:ContentKeyPeriod id="keyPeriod_{index}" index="{index}"/></cpix:ContentKeyPeriodList>"#
            ),
            format!(r#"<cpix:KeyPeriodFilter periodId="keyPeriod_{index}"/>"#),
        ),
        None => (String::new(), String::new()),
    };
    format!(
        r#"<cpix:CPIX contentId="{content_id}" version="2.3" xmlns:cpix="urn:dashif:org:cpix" xmlns:pskc="urn:ietf:params:xml:ns:keyprov:pskc">
	<cpix:ContentKeyList>
		<cpix:ContentKey kid="{kid}" commonEncryptionScheme="{scheme}">
			<cpix:Data>
				<pskc:Secret>
					<pskc:PlainValue>{key}</pskc:PlainValue>
				</pskc:Secret>
			</cpix:Data>
		</cpix:ContentKey>
	</cpix:ContentKeyList>
	<cpix:DRMSystemList>{systems}</cpix:DRMSystemList>
	{periods}
	<cpix:ContentKeyUsageRuleList>
		<cpix:ContentKeyUsageRule kid="{kid}" intendedTrackType="ALL">{period_filter}<cpix:AudioFilter /><cpix:VideoFilter /></cpix:ContentKeyUsageRule>
	</cpix:ContentKeyUsageRuleList>
</cpix:CPIX>"#,
        content_id = request.content_id,
        scheme = request.scheme,
    )
}

fn read_request(stream: &mut TcpStream) -> (Option<String>, String) {
    let mut reader = BufReader::new(stream);
    let mut content_length = 0usize;
    let mut speke_version = None;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        match name.to_ascii_lowercase().as_str() {
            "content-length" => content_length = value.trim().parse().unwrap(),
            "x-speke-version" => speke_version = Some(value.trim().to_string()),
            _ => {}
        }
    }
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body).unwrap();
    (speke_version, String::from_utf8(body).unwrap())
}

fn respond(mut stream: TcpStream, status: u16, body: &str) {
    let head = format!(
        "HTTP/1.1 {status} Answer\r\nContent-Type: application/xml\r\nX-Speke-Version: 2.0\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
}

pub(crate) fn serve(
    pssh: Vec<u8>,
    answer: impl Fn(Option<u64>) -> Answer + Send + Sync + 'static,
) -> (String, RequestLog) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let log = RequestLog::default();
    let requests = Arc::clone(&log);
    let answer = Arc::new(answer);
    let pssh = Arc::new(pssh);
    thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let (requests, answer, pssh) = (
                Arc::clone(&requests),
                Arc::clone(&answer),
                Arc::clone(&pssh),
            );
            thread::spawn(move || {
                let (speke_version, body) = read_request(&mut stream);
                let request = CpixRequest {
                    speke_version,
                    ..cpix_request(&body)
                };
                requests.lock().unwrap().push(request.clone());
                match answer(request.period) {
                    Answer::Key => respond(stream, 200, &cpix_response(&request, &pssh)),
                    Answer::Status(status) => {
                        respond(stream, status, "Malformed encryption contract")
                    }
                    Answer::Late(delay) => {
                        thread::sleep(delay);
                        respond(stream, 200, &cpix_response(&request, &pssh));
                    }
                }
            });
        }
    });
    (
        format!("http://127.0.0.1:{port}/speke/v2.0/copyProtection"),
        log,
    )
}

pub(crate) fn key_server_mux(scheme: &str, url: &str, crypto_period_ms: u64) -> Mp4MuxN {
    let mut mux = Mp4MuxN::new(1)
        .with_cmaf(true)
        .with_fragment_duration_ms(1000);
    for (name, value) in [
        ("encryption-scheme", scheme),
        ("key-server-url", url),
        ("content-id", CONTENT_ID),
        ("drm-system-ids", WIDEVINE_SYSTEM_UUID),
    ] {
        mux.set_property(name, PropValue::Str(value.into()))
            .unwrap();
    }
    mux.set_property("crypto-period-duration", PropValue::Uint(crypto_period_ms))
        .unwrap();
    mux
}
