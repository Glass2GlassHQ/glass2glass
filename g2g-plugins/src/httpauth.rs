// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use md5::{Digest, Md5};

use crate::rtspclient::Credentials;
use crate::textencoding::{base64_encode, hex_encode};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Challenge {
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
    // Digest where one is offered, so the password stays off the wire
    pub(crate) fn strongest<'a>(offered: impl Iterator<Item = &'a str>) -> Option<Self> {
        let challenges: Vec<Self> = offered.filter_map(Self::parse).collect();
        let digest = challenges
            .iter()
            .find(|challenge| matches!(challenge, Self::Digest { .. }));
        digest.or(challenges.first()).cloned()
    }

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

// the credentials of one server and the challenge its requests answer
#[derive(Debug)]
pub(crate) struct Authorization {
    credentials: Credentials,
    challenge: Option<Challenge>,
    client_nonce: String,
    nonce_count: u32,
}

impl Authorization {
    pub(crate) fn new(credentials: Credentials) -> Self {
        Self {
            credentials,
            challenge: None,
            client_nonce: String::new(),
            nonce_count: 0,
        }
    }

    // `client_nonce` answers a Digest challenge that offers `qop=auth`
    pub(crate) fn accept(&mut self, challenge: Challenge, client_nonce: String) {
        self.challenge = Some(challenge);
        self.client_nonce = client_nonce;
        self.nonce_count = 0;
    }

    // the Authorization header of the next request, `None` before a challenge
    pub(crate) fn answer(&mut self, method: &str, uri: &str) -> Option<String> {
        let challenge = self.challenge.as_ref()?;
        self.nonce_count += 1;
        Some(challenge.authorization(
            &self.credentials,
            method,
            uri,
            &self.client_nonce,
            self.nonce_count,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoted_auth_params_keep_their_commas() {
        let params = r#"realm="a, b", nonce="n\"x", stale=FALSE"#;
        assert_eq!(auth_param(params, "realm"), Some("a, b"));
        assert_eq!(auth_param(params, "nonce"), Some(r#"n\"x"#));
        assert_eq!(auth_param(params, "stale"), Some("FALSE"));
        assert_eq!(auth_param(params, "opaque"), None);
    }

    #[test]
    fn md5_hex_matches_a_known_digest() {
        // RFC 1321 appendix A.5 test suite
        assert_eq!(md5_hex("abc"), "900150983cd24fb0d6963f7d28e17f72");
    }
}
