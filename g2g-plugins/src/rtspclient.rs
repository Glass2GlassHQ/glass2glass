// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use md5::{Digest, Md5};

use g2g_core::{PropError, PropValue};

use crate::rtspserver::{RtspMessage, DEFAULT_SESSION_TIMEOUT_SECS};
use crate::textencoding::{base64_encode, hex_encode};

/// An RTP lower transport a SETUP may request, the subset of gst's
/// `GstRTSPLowerTrans` g2g implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LowerTransport {
    Udp,
    Tcp,
}

impl LowerTransport {
    pub fn nick(self) -> &'static str {
        match self {
            LowerTransport::Udp => "udp",
            LowerTransport::Tcp => "tcp",
        }
    }

    /// Parse a `protocols=` flag nick.
    pub fn from_nick(nick: &str) -> Option<Self> {
        match nick {
            "udp" => Some(LowerTransport::Udp),
            "tcp" => Some(LowerTransport::Tcp),
            _ => None,
        }
    }
}

// a `protocols=` value as the transports to try in the order written
pub fn transports_from_flags(value: &PropValue) -> Result<Vec<LowerTransport>, PropError> {
    let mut order = Vec::new();
    for nick in value.as_flags().ok_or(PropError::Type)? {
        let transport = LowerTransport::from_nick(nick.as_str()).ok_or(PropError::Value)?;
        if !order.contains(&transport) {
            order.push(transport);
        }
    }
    if order.is_empty() {
        return Err(PropError::Value);
    }
    Ok(order)
}

pub fn transports_to_flags(transports: &[LowerTransport]) -> PropValue {
    PropValue::Flags(transports.iter().map(|t| t.nick().to_string()).collect())
}

pub const STATUS_OK: u16 = 200;
pub const STATUS_UNAUTHORIZED: u16 = 401;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RtspClientError {
    MalformedResponse,
    UnexpectedCseq { sent: u32, received: u32 },
    Refused { method: String, status_line: String },
    CredentialsNeeded,
    UnsupportedChallenge,
    MissingSession,
    MissingTransport,
}

impl core::fmt::Display for RtspClientError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            RtspClientError::MalformedResponse => write!(f, "malformed RTSP response"),
            RtspClientError::UnexpectedCseq { sent, received } => {
                write!(
                    f,
                    "response CSeq {received} does not answer request CSeq {sent}"
                )
            }
            RtspClientError::Refused {
                method,
                status_line,
            } => write!(f, "{method} refused: {status_line}"),
            RtspClientError::CredentialsNeeded => {
                write!(f, "server requires authentication and no user-id is set")
            }
            RtspClientError::UnsupportedChallenge => {
                write!(f, "server offers no Basic or MD5 Digest authentication")
            }
            RtspClientError::MissingSession => write!(f, "SETUP response has no Session"),
            RtspClientError::MissingTransport => {
                write!(f, "SETUP response has no usable Transport")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RtspResponse {
    pub status: u16,
    pub status_line: String,
    pub cseq: u32,
    pub session: Option<String>,
    pub session_timeout_s: Option<u64>,
    pub transport: Option<String>,
    pub public: Option<String>,
    pub www_authenticate: Vec<String>,
}

impl RtspResponse {
    // Ok(None) while the response has not fully arrived
    pub fn parse(buf: &[u8]) -> Result<Option<(Self, usize)>, RtspClientError> {
        let Some(message) = RtspMessage::parse(buf) else {
            return Ok(None);
        };
        let status = message
            .start_line
            .strip_prefix("RTSP/1.0 ")
            .and_then(|rest| rest.split(' ').next())
            .and_then(|code| code.parse().ok())
            .ok_or(RtspClientError::MalformedResponse)?;
        // the session id ends at the `;timeout=` parameter
        let session = message
            .header("Session")
            .and_then(|value| value.split(';').next())
            .map(|id| id.trim().to_string());
        let session_timeout_s = message
            .header("Session")
            .and_then(|value| {
                value.split(';').skip(1).find_map(|param| {
                    let (key, seconds) = param.split_once('=')?;
                    key.trim()
                        .eq_ignore_ascii_case("timeout")
                        .then(|| seconds.trim())
                })
            })
            .map(|seconds| {
                seconds
                    .parse()
                    .map_err(|_| RtspClientError::MalformedResponse)
            })
            .transpose()?;
        let response = RtspResponse {
            status,
            status_line: message.start_line.to_string(),
            cseq: message.cseq(),
            session,
            session_timeout_s,
            transport: message.header("Transport").map(str::to_string),
            public: message.header("Public").map(str::to_string),
            www_authenticate: message
                .headers_named("WWW-Authenticate")
                .map(str::to_string)
                .collect(),
        };
        Ok(Some((response, message.consumed)))
    }

    // whether the `Public` header of an OPTIONS answer lists `method`
    pub fn allows(&self, method: &str) -> bool {
        self.public
            .as_deref()
            .is_some_and(|methods| methods.split(',').any(|m| m.trim() == method))
    }
}

// gst's next-timeout margin: 5 s early from a 20 s timeout, 20% early from 5 s, 1 s early below that
const KEEPALIVE_LONG_TIMEOUT_S: u64 = 20;
const KEEPALIVE_LONG_MARGIN_S: u64 = 5;
const KEEPALIVE_MEDIUM_TIMEOUT_S: u64 = 5;
const KEEPALIVE_MEDIUM_MARGIN_DIVISOR: u64 = 5;
const KEEPALIVE_SHORT_MARGIN_S: u64 = 1;

pub fn keepalive_interval_s(session_timeout_s: u64) -> u64 {
    if session_timeout_s >= KEEPALIVE_LONG_TIMEOUT_S {
        return session_timeout_s - KEEPALIVE_LONG_MARGIN_S;
    }
    if session_timeout_s >= KEEPALIVE_MEDIUM_TIMEOUT_S {
        return session_timeout_s - session_timeout_s / KEEPALIVE_MEDIUM_MARGIN_DIVISOR;
    }
    session_timeout_s.saturating_sub(KEEPALIVE_SHORT_MARGIN_S)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Credentials {
    pub user: String,
    pub password: String,
}

// Move an `rtsp://user:password@host` location's userinfo out of `url`, so it
// never reaches a request line. `Err` on a malformed `%` escape.
#[cfg(any(
    feature = "rtsp",
    feature = "rtsp-client-sink",
    feature = "http-client-sink"
))]
pub(crate) fn take_location_credentials(url: &mut url::Url) -> Result<Option<Credentials>, ()> {
    if url.username().is_empty() && url.password().is_none() {
        return Ok(None);
    }
    let decode = |text: &str| {
        crate::dataurisrc::percent_decode(text)
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .ok_or(())
    };
    let credentials = Credentials {
        user: decode(url.username())?,
        password: decode(url.password().unwrap_or_default())?,
    };
    url.set_username("")?;
    url.set_password(None)?;
    Ok(Some(credentials))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Challenge {
    Basic,
    Digest {
        realm: String,
        nonce: String,
        opaque: Option<String>,
        // the server offered `qop=auth`, so the answer carries a client nonce and count
        qop_auth: bool,
    },
}

impl Challenge {
    fn parse(header: &str) -> Option<Self> {
        let (scheme, params) = header.split_once(' ').unwrap_or((header, ""));
        if scheme.eq_ignore_ascii_case("Basic") {
            return Some(Challenge::Basic);
        }
        if !scheme.eq_ignore_ascii_case("Digest") {
            return None;
        }
        let md5 = auth_param(params, "algorithm").is_none_or(|a| a.eq_ignore_ascii_case("MD5"));
        if !md5 {
            return None;
        }
        let qop = auth_param(params, "qop");
        let qop_auth = qop.is_some_and(|qop| qop.split(',').any(|q| q.trim() == "auth"));
        // only auth-int on offer, which hashes the body
        if qop.is_some() && !qop_auth {
            return None;
        }
        Some(Challenge::Digest {
            realm: auth_param(params, "realm")?.to_string(),
            nonce: auth_param(params, "nonce")?.to_string(),
            opaque: auth_param(params, "opaque").map(str::to_string),
            qop_auth,
        })
    }

    fn authorization(
        &self,
        credentials: &Credentials,
        method: &str,
        uri: &str,
        client_nonce: &str,
        nonce_count: u32,
    ) -> String {
        match self {
            Challenge::Basic => {
                let pair = format!("{}:{}", credentials.user, credentials.password);
                format!("Basic {}", base64_encode(pair.as_bytes()))
            }
            // RFC 2617 §3.2.2: MD5(MD5(user:realm:password):nonce[:nc:cnonce:qop]:MD5(method:uri))
            Challenge::Digest {
                realm,
                nonce,
                opaque,
                qop_auth,
            } => {
                let user_hash = md5_hex(&format!(
                    "{}:{realm}:{}",
                    credentials.user, credentials.password
                ));
                let request_hash = md5_hex(&format!("{method}:{uri}"));
                let nc = format!("{nonce_count:08x}");
                let response = if *qop_auth {
                    md5_hex(&format!(
                        "{user_hash}:{nonce}:{nc}:{client_nonce}:auth:{request_hash}"
                    ))
                } else {
                    md5_hex(&format!("{user_hash}:{nonce}:{request_hash}"))
                };
                let mut header = format!(
                    "Digest username=\"{}\", realm=\"{realm}\", nonce=\"{nonce}\", uri=\"{uri}\", response=\"{response}\"",
                    credentials.user
                );
                if *qop_auth {
                    header.push_str(&format!(", qop=auth, nc={nc}, cnonce=\"{client_nonce}\""));
                }
                if let Some(opaque) = opaque {
                    header.push_str(&format!(", opaque=\"{opaque}\""));
                }
                header
            }
        }
    }
}

pub(crate) fn md5_hex(text: &str) -> String {
    hex_encode(&Md5::digest(text.as_bytes()))
}

// one `key=value` or `key="value"` parameter of a WWW-Authenticate header
fn auth_param<'a>(params: &'a str, key: &str) -> Option<&'a str> {
    let mut rest = params;
    loop {
        let (name, after) = rest.split_once('=')?;
        let after = after.trim_start();
        // a quoted value can hold commas, and a backslash escapes the next character
        let (value, next) = match after.strip_prefix('"') {
            Some(quoted) => {
                let mut escaped = false;
                let end = quoted.char_indices().find_map(|(at, c)| {
                    let closes = c == '"' && !escaped;
                    escaped = c == '\\' && !escaped;
                    closes.then_some(at)
                })?;
                let tail = &quoted[end + 1..];
                (
                    &quoted[..end],
                    tail.split_once(',').map_or("", |(_, next)| next),
                )
            }
            None => after
                .split_once(',')
                .map_or((after.trim(), ""), |(value, next)| (value.trim(), next)),
        };
        if name.trim().eq_ignore_ascii_case(key) {
            return Some(value);
        }
        rest = next;
    }
}

// the request side of one publishing connection: CSeq numbering, the session id and the authorization answer
#[derive(Debug)]
pub struct RtspPublishRequests {
    user_agent: String,
    credentials: Option<Credentials>,
    challenge: Option<Challenge>,
    client_nonce: String,
    nonce_count: u32,
    last_cseq: u32,
    session: Option<String>,
    session_timeout_s: u64,
}

impl RtspPublishRequests {
    pub fn new(user_agent: String, credentials: Option<Credentials>) -> Self {
        Self {
            user_agent,
            credentials,
            challenge: None,
            client_nonce: String::new(),
            nonce_count: 0,
            last_cseq: 0,
            session: None,
            session_timeout_s: u64::from(DEFAULT_SESSION_TIMEOUT_SECS),
        }
    }

    pub fn request(
        &mut self,
        method: &str,
        uri: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Vec<u8> {
        self.last_cseq += 1;
        let mut out = format!("{method} {uri} RTSP/1.0\r\nCSeq: {}\r\n", self.last_cseq);
        out.push_str(&format!("User-Agent: {}\r\n", self.user_agent));
        if let Some(session) = &self.session {
            out.push_str(&format!("Session: {session}\r\n"));
        }
        if let (Some(challenge), Some(credentials)) = (&self.challenge, &self.credentials) {
            self.nonce_count += 1;
            out.push_str(&format!(
                "Authorization: {}\r\n",
                challenge.authorization(
                    credentials,
                    method,
                    uri,
                    &self.client_nonce,
                    self.nonce_count
                )
            ));
        }
        for (key, value) in headers {
            out.push_str(&format!("{key}: {value}\r\n"));
        }
        if !body.is_empty() {
            out.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        out.push_str("\r\n");
        let mut bytes = out.into_bytes();
        bytes.extend_from_slice(body);
        bytes
    }

    // a keepalive goes out without waiting, so its answer can arrive ahead of a later request's
    pub fn answers_earlier_request(&self, response: &RtspResponse) -> bool {
        response.cseq < self.last_cseq
    }

    pub fn check_cseq(&self, response: &RtspResponse) -> Result<(), RtspClientError> {
        if response.cseq != self.last_cseq {
            return Err(RtspClientError::UnexpectedCseq {
                sent: self.last_cseq,
                received: response.cseq,
            });
        }
        Ok(())
    }

    // takes the challenge of a 401 so the resent request carries an Authorization, `client_nonce` answering a qop challenge
    pub fn answer_challenge(
        &mut self,
        response: &RtspResponse,
        client_nonce: String,
    ) -> Result<(), RtspClientError> {
        if self.credentials.is_none() {
            return Err(RtspClientError::CredentialsNeeded);
        }
        let challenges: Vec<Challenge> = response
            .www_authenticate
            .iter()
            .filter_map(|header| Challenge::parse(header))
            .collect();
        let digest = challenges
            .iter()
            .find(|c| matches!(c, Challenge::Digest { .. }));
        let chosen = digest
            .or(challenges.first())
            .ok_or(RtspClientError::UnsupportedChallenge)?;
        self.challenge = Some(chosen.clone());
        self.client_nonce = client_nonce;
        self.nonce_count = 0;
        Ok(())
    }

    pub fn accept_session(&mut self, response: &RtspResponse) -> Result<(), RtspClientError> {
        let session = response
            .session
            .clone()
            .ok_or(RtspClientError::MissingSession)?;
        self.session = Some(session);
        if let Some(timeout) = response.session_timeout_s {
            self.session_timeout_s = timeout;
        }
        Ok(())
    }

    pub fn session_timeout_s(&self) -> u64 {
        self.session_timeout_s
    }
}

pub fn record_transport_tcp(rtp_channel: u8) -> String {
    format!(
        "RTP/AVP/TCP;unicast;interleaved={rtp_channel}-{};mode=record",
        rtp_channel + 1
    )
}

pub fn record_transport_udp(client_rtp_port: u16) -> String {
    format!(
        "RTP/AVP;unicast;client_port={client_rtp_port}-{};mode=record",
        client_rtp_port + 1
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(text: &str) -> RtspResponse {
        RtspResponse::parse(text.as_bytes())
            .expect("well formed")
            .expect("complete")
            .0
    }

    fn credentials() -> Credentials {
        Credentials {
            user: "Mufasa".to_string(),
            password: "Circle Of Life".to_string(),
        }
    }

    #[test]
    fn response_parse_strips_the_session_timeout() {
        let r = response(
            "RTSP/1.0 200 OK\r\nCSeq: 3\r\nSession: c688f40b;timeout=55\r\nTransport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n\r\n",
        );
        assert_eq!(r.status, STATUS_OK);
        assert_eq!(r.cseq, 3);
        assert_eq!(r.session.as_deref(), Some("c688f40b"));
        assert_eq!(
            r.transport.as_deref(),
            Some("RTP/AVP/TCP;unicast;interleaved=0-1")
        );
    }

    #[test]
    fn session_timeout_and_public_methods_are_read() {
        let r = response(
            "RTSP/1.0 200 OK\r\nCSeq: 1\r\nSession: c688f40b; timeout=55\r\nPublic: OPTIONS, ANNOUNCE, GET_PARAMETER\r\n\r\n",
        );
        assert_eq!(r.session_timeout_s, Some(55));
        assert!(r.allows("GET_PARAMETER"));
        assert!(!r.allows("SET_PARAMETER"));
        let bare = response("RTSP/1.0 200 OK\r\nCSeq: 1\r\nSession: c688f40b\r\n\r\n");
        assert_eq!(bare.session_timeout_s, None);
        assert!(
            !bare.allows("GET_PARAMETER"),
            "no Public header lists nothing"
        );
        assert_eq!(
            RtspResponse::parse(b"RTSP/1.0 200 OK\r\nCSeq: 1\r\nSession: a;timeout=soon\r\n\r\n"),
            Err(RtspClientError::MalformedResponse)
        );
    }

    #[test]
    fn keepalive_runs_ahead_of_the_session_timeout_as_gst_does() {
        // (session timeout, keepalive interval) as gst_rtsp_connection_next_timeout_usec computes them
        for (timeout, interval) in [(60, 55), (20, 15), (19, 16), (5, 4), (4, 3), (1, 0)] {
            assert_eq!(keepalive_interval_s(timeout), interval, "timeout {timeout}");
        }
    }

    #[test]
    fn requests_keep_the_session_timeout_of_the_setup() {
        let mut requests = RtspPublishRequests::new("g2g".to_string(), None);
        assert_eq!(
            requests.session_timeout_s(),
            u64::from(DEFAULT_SESSION_TIMEOUT_SECS)
        );
        requests
            .accept_session(&response(
                "RTSP/1.0 200 OK\r\nCSeq: 1\r\nSession: abc;timeout=30\r\n\r\n",
            ))
            .expect("session present");
        assert_eq!(requests.session_timeout_s(), 30);
    }

    #[test]
    fn response_parse_waits_for_the_body_and_rejects_a_request() {
        let partial = b"RTSP/1.0 200 OK\r\nCSeq: 1\r\nContent-Length: 4\r\n\r\nab";
        assert_eq!(RtspResponse::parse(partial), Ok(None));
        let request = b"OPTIONS rtsp://h/s RTSP/1.0\r\nCSeq: 1\r\n\r\n";
        assert_eq!(
            RtspResponse::parse(request),
            Err(RtspClientError::MalformedResponse)
        );
    }

    // RFC 2617 §3.5 example, with the RTSP method and the RFC's realm, nonce and URI
    #[test]
    fn digest_answer_matches_the_rfc_2617_construction() {
        let realm = "testrealm@host.com";
        let nonce = "dcd98b7102dd2f0e8b11d0f600bfb0c093";
        let uri = "/dir/index.html";
        let mut requests = RtspPublishRequests::new("g2g".to_string(), Some(credentials()));
        let challenge = response(&format!(
            "RTSP/1.0 401 Unauthorized\r\nCSeq: 1\r\nWWW-Authenticate: Basic realm=\"{realm}\"\r\nWWW-Authenticate: Digest realm=\"{realm}\", nonce=\"{nonce}\"\r\n\r\n"
        ));
        requests
            .answer_challenge(&challenge, String::new())
            .expect("digest offered");
        let request = String::from_utf8(requests.request("GET", uri, &[], b"")).unwrap();
        let user_hash = md5_hex(&format!("Mufasa:{realm}:Circle Of Life"));
        let request_hash = md5_hex(&format!("GET:{uri}"));
        let expected = md5_hex(&format!("{user_hash}:{nonce}:{request_hash}"));
        assert!(
            request.contains(&format!("response=\"{expected}\"")),
            "{request}"
        );
        assert!(request.contains("Authorization: Digest username=\"Mufasa\""));
    }

    // RFC 2617 §3.5 with qop=auth, its response value given in the RFC
    #[test]
    fn digest_qop_answer_matches_the_rfc_2617_example() {
        const RFC_RESPONSE: &str = "6629fae49393a05397450978507c4ef1";
        let mut requests = RtspPublishRequests::new("g2g".to_string(), Some(credentials()));
        let challenge = response(
            "RTSP/1.0 401 Unauthorized\r\nCSeq: 1\r\nWWW-Authenticate: Digest \
             realm=\"testrealm@host.com\", qop=\"auth,auth-int\", \
             nonce=\"dcd98b7102dd2f0e8b11d0f600bfb0c093\", \
             opaque=\"5ccc069c403ebaf9f0171e9517f40e41\"\r\n\r\n",
        );
        requests
            .answer_challenge(&challenge, "0a4f113b".to_string())
            .expect("digest offered");
        let request =
            String::from_utf8(requests.request("GET", "/dir/index.html", &[], b"")).unwrap();
        assert!(
            request.contains(&format!("response=\"{RFC_RESPONSE}\"")),
            "{request}"
        );
        assert!(request.contains("qop=auth, nc=00000001, cnonce=\"0a4f113b\""));
        let second =
            String::from_utf8(requests.request("GET", "/dir/index.html", &[], b"")).unwrap();
        assert!(second.contains("nc=00000002"), "{second}");
    }

    #[test]
    fn quoted_auth_params_keep_their_commas() {
        let params = r#"realm="a, b", nonce="n\"x", stale=FALSE"#;
        assert_eq!(auth_param(params, "realm"), Some("a, b"));
        assert_eq!(auth_param(params, "nonce"), Some(r#"n\"x"#));
        assert_eq!(auth_param(params, "stale"), Some("FALSE"));
        assert_eq!(auth_param(params, "opaque"), None);
    }

    #[cfg(any(feature = "rtsp", feature = "rtsp-client-sink"))]
    #[test]
    fn location_credentials_are_decoded_and_removed() {
        let mut url = url::Url::parse("rtsp://us%40er:p%3Ass@cam:8554/live").unwrap();
        assert_eq!(
            take_location_credentials(&mut url),
            Ok(Some(Credentials {
                user: "us@er".to_string(),
                password: "p:ss".to_string()
            }))
        );
        assert_eq!(url.as_str(), "rtsp://cam:8554/live");
        assert_eq!(take_location_credentials(&mut url), Ok(None));
    }

    #[test]
    fn md5_hex_matches_a_known_digest() {
        // RFC 1321 appendix A.5 test suite
        assert_eq!(md5_hex("abc"), "900150983cd24fb0d6963f7d28e17f72");
    }

    #[test]
    fn basic_answer_is_base64_of_user_and_password() {
        let mut requests = RtspPublishRequests::new("g2g".to_string(), Some(credentials()));
        let challenge = response(
            "RTSP/1.0 401 Unauthorized\r\nCSeq: 1\r\nWWW-Authenticate: Basic realm=\"x\"\r\n\r\n",
        );
        requests
            .answer_challenge(&challenge, String::new())
            .expect("basic offered");
        let request =
            String::from_utf8(requests.request("ANNOUNCE", "rtsp://h/s", &[], b"")).unwrap();
        // RFC 7617 §2 example credentials
        let expected = base64_encode(b"Mufasa:Circle Of Life");
        assert!(
            request.contains(&format!("Authorization: Basic {expected}\r\n")),
            "{request}"
        );
    }

    #[test]
    fn a_challenge_without_credentials_fails_loud() {
        let challenge = response(
            "RTSP/1.0 401 Unauthorized\r\nCSeq: 1\r\nWWW-Authenticate: Basic realm=\"x\"\r\n\r\n",
        );
        let mut anonymous = RtspPublishRequests::new("g2g".to_string(), None);
        assert_eq!(
            anonymous.answer_challenge(&challenge, String::new()),
            Err(RtspClientError::CredentialsNeeded)
        );
    }

    #[test]
    fn requests_number_cseq_and_carry_the_session() {
        let mut requests = RtspPublishRequests::new("g2g".to_string(), None);
        let first = String::from_utf8(requests.request("OPTIONS", "rtsp://h/s", &[], b"")).unwrap();
        assert!(first.starts_with("OPTIONS rtsp://h/s RTSP/1.0\r\nCSeq: 1\r\n"));
        assert!(!first.contains("Session:"));
        let setup = response("RTSP/1.0 200 OK\r\nCSeq: 1\r\nSession: abc;timeout=60\r\n\r\n");
        requests.check_cseq(&setup).expect("answers CSeq 1");
        requests.accept_session(&setup).expect("session present");
        let record = String::from_utf8(requests.request("RECORD", "rtsp://h/s", &[], b"")).unwrap();
        assert!(
            record.contains("CSeq: 2\r\n") && record.contains("Session: abc\r\n"),
            "{record}"
        );
        assert_eq!(
            requests.check_cseq(&setup),
            Err(RtspClientError::UnexpectedCseq {
                sent: 2,
                received: 1
            })
        );
    }
}
