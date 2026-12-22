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
    // the first key's
    pub(crate) kid: [u8; 16],
    pub(crate) keys: Vec<RequestedKey>,
    // lower case names
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) scheme: String,
    pub(crate) system_ids: Vec<String>,
    pub(crate) period: Option<u64>,
    pub(crate) speke_version: Option<String>,
}

// a content key and the usage rule that names it
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RequestedKey {
    pub(crate) kid: [u8; 16],
    pub(crate) track_type: String,
    // the AudioFilter and VideoFilter elements as the request wrote them
    pub(crate) filters: String,
}

#[derive(Debug, Clone)]
pub(crate) enum Answer {
    Key,
    Status(u16),
    Late(Duration),
    Document(String),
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
    let requested_key = |kid: &str| {
        let rule = named("ContentKeyUsageRule")
            .find(|rule| rule.attribute("kid") == Some(kid))
            .unwrap();
        let filters = rule
            .children()
            .filter(|child| child.tag_name().name() != "KeyPeriodFilter")
            .map(|filter| &body[filter.range()])
            .collect();
        RequestedKey {
            kid: uuid_bytes(kid).unwrap(),
            track_type: rule.attribute("intendedTrackType").unwrap().into(),
            filters,
        }
    };
    CpixRequest {
        keys: named("ContentKey")
            .map(|key| requested_key(key.attribute("kid").unwrap()))
            .collect(),
        headers: Vec::new(),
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
            .filter(|system| system.attribute("kid") == content_key.attribute("kid"))
            .map(|system| system.attribute("systemId").unwrap().into())
            .collect(),
        period: named("ContentKeyPeriod")
            .next()
            .map(|period| period.attribute("index").unwrap().parse().unwrap()),
        speke_version: None,
    }
}

fn cpix_response(request: &CpixRequest, pssh: &[u8]) -> String {
    // SPEKE v2's live response example, cut to the requested keys and systems
    let pssh = base64_encode(pssh);
    let (periods, period_filter) = match request.period {
        Some(index) => (
            format!(
                r#"<cpix:ContentKeyPeriodList><cpix:ContentKeyPeriod id="keyPeriod_{index}" index="{index}"/></cpix:ContentKeyPeriodList>"#
            ),
            format!(r#"<cpix:KeyPeriodFilter periodId="keyPeriod_{index}"/>"#),
        ),
        None => (String::new(), String::new()),
    };
    let mut content_keys = String::new();
    let mut systems = String::new();
    let mut rules = String::new();
    for requested in &request.keys {
        let kid = uuid_text(&requested.kid);
        let key = base64_encode(&key_for(requested.kid));
        content_keys.push_str(&format!(
            r#"<cpix:ContentKey kid="{kid}" commonEncryptionScheme="{scheme}">
			<cpix:Data>
				<pskc:Secret>
					<pskc:PlainValue>{key}</pskc:PlainValue>
				</pskc:Secret>
			</cpix:Data>
		</cpix:ContentKey>"#,
            scheme = request.scheme,
        ));
        for system_id in &request.system_ids {
            systems.push_str(&format!(
                r#"<cpix:DRMSystem kid="{kid}" systemId="{system_id}"><cpix:PSSH>{pssh}</cpix:PSSH></cpix:DRMSystem>"#
            ));
        }
        rules.push_str(&format!(
            r#"<cpix:ContentKeyUsageRule kid="{kid}" intendedTrackType="{track_type}">{period_filter}{filters}</cpix:ContentKeyUsageRule>"#,
            track_type = requested.track_type,
            filters = requested.filters,
        ));
    }
    format!(
        r#"<cpix:CPIX contentId="{content_id}" version="2.3" xmlns:cpix="urn:dashif:org:cpix" xmlns:pskc="urn:ietf:params:xml:ns:keyprov:pskc">
	<cpix:ContentKeyList>{content_keys}</cpix:ContentKeyList>
	<cpix:DRMSystemList>{systems}</cpix:DRMSystemList>
	{periods}
	<cpix:ContentKeyUsageRuleList>{rules}</cpix:ContentKeyUsageRuleList>
</cpix:CPIX>"#,
        content_id = request.content_id,
    )
}

fn read_request(stream: &mut TcpStream) -> (Vec<(String, String)>, String) {
    let mut reader = BufReader::new(stream);
    let mut content_length = 0usize;
    let mut headers = Vec::new();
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
        let (name, value) = (name.to_ascii_lowercase(), value.trim().to_string());
        if name == "content-length" {
            content_length = value.parse().unwrap();
        }
        headers.push((name, value));
    }
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body).unwrap();
    (headers, String::from_utf8(body).unwrap())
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
                let (headers, body) = read_request(&mut stream);
                let speke_version = headers
                    .iter()
                    .find(|(name, _)| name == "x-speke-version")
                    .map(|(_, value)| value.clone());
                let request = CpixRequest {
                    speke_version,
                    headers,
                    ..cpix_request(&body)
                };
                requests.lock().unwrap().push(request.clone());
                match answer(request.period) {
                    Answer::Key => respond(stream, 200, &cpix_response(&request, &pssh)),
                    Answer::Status(status) => {
                        respond(stream, status, "Malformed encryption contract")
                    }
                    Answer::Document(body) => respond(stream, 200, &body),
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
