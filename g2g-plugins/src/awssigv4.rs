// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use std::time::{SystemTime, UNIX_EPOCH};

use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};

use crate::textencoding::hex_encode;

type HmacSha256 = Hmac<Sha256>;

pub(crate) const ALGORITHM: &str = "AWS4-HMAC-SHA256";
const SCOPE_TERMINATOR: &str = "aws4_request";
const SECRET_KEY_PREFIX: &str = "AWS4";

pub(crate) const ENV_ACCESS_KEY: &str = "AWS_ACCESS_KEY_ID";
pub(crate) const ENV_SECRET_KEY: &str = "AWS_SECRET_ACCESS_KEY";
pub(crate) const ENV_SESSION_TOKEN: &str = "AWS_SESSION_TOKEN";

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Credentials {
    pub(crate) access_key: String,
    pub(crate) secret_key: String,
    pub(crate) session_token: Option<String>,
}

#[cfg(feature = "speke")]
impl Credentials {
    pub(crate) fn from_environment() -> Option<Self> {
        let variable = |name| {
            std::env::var(name)
                .ok()
                .filter(|value: &String| !value.is_empty())
        };
        Some(Self {
            access_key: variable(ENV_ACCESS_KEY)?,
            secret_key: variable(ENV_SECRET_KEY)?,
            session_token: variable(ENV_SESSION_TOKEN),
        })
    }
}

impl core::fmt::Debug for Credentials {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Credentials")
            .field("access_key", &self.access_key)
            .field("session_token", &self.session_token.is_some())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AmzTime {
    pub(crate) datetime: String,
}

impl AmzTime {
    pub(crate) fn from_unix_seconds(seconds: u64) -> Self {
        let (year, month, day, hour, minute, second) = crate::xmlutil::civil(seconds);
        Self {
            datetime: format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}Z"),
        }
    }

    pub(crate) fn now() -> Self {
        let since_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        Self::from_unix_seconds(since_epoch.as_secs())
    }

    pub(crate) fn date(&self) -> &str {
        &self.datetime[..8]
    }
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    hex_encode(&Sha256::digest(data))
}

fn hmac_sha256(key: &[u8], data: &str) -> [u8; 32] {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts any key length");
    mac.update(data.as_bytes());
    mac.finalize().into_bytes().into()
}

// sigv4 keeps only the rfc 3986 unreserved characters
fn uri_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

pub(crate) fn canonical_query(parameters: &mut [(String, String)]) -> String {
    parameters.sort();
    parameters
        .iter()
        .map(|(name, value)| format!("{}={}", uri_encode(name), uri_encode(value)))
        .collect::<Vec<_>>()
        .join("&")
}

pub(crate) struct SigningScope<'a> {
    pub(crate) credentials: &'a Credentials,
    pub(crate) region: &'a str,
    pub(crate) service: &'a str,
    pub(crate) time: &'a AmzTime,
}

impl SigningScope<'_> {
    fn scope(&self) -> String {
        format!(
            "{}/{}/{}/{SCOPE_TERMINATOR}",
            self.time.date(),
            self.region,
            self.service
        )
    }

    pub(crate) fn credential(&self) -> String {
        format!("{}/{}", self.credentials.access_key, self.scope())
    }

    pub(crate) fn signature(&self, canonical_request: &str) -> String {
        let string_to_sign = [
            ALGORITHM,
            &self.time.datetime,
            &self.scope(),
            &sha256_hex(canonical_request.as_bytes()),
        ]
        .join("\n");
        let secret = format!("{SECRET_KEY_PREFIX}{}", self.credentials.secret_key);
        let date_key = hmac_sha256(secret.as_bytes(), self.time.date());
        let region_key = hmac_sha256(&date_key, self.region);
        let service_key = hmac_sha256(&region_key, self.service);
        let signing_key = hmac_sha256(&service_key, SCOPE_TERMINATOR);
        hex_encode(&hmac_sha256(&signing_key, &string_to_sign))
    }

    pub(crate) fn request_headers(
        &self,
        method: &str,
        url: &reqwest::Url,
        body: &[u8],
    ) -> Vec<(&'static str, String)> {
        let host_name = url.host_str().unwrap_or_default();
        let host = match url.port() {
            Some(port) => format!("{host_name}:{port}"),
            None => host_name.to_string(),
        };
        // sigv4 encodes the path a second time for every service but s3
        let path = url
            .path()
            .split('/')
            .map(uri_encode)
            .collect::<Vec<_>>()
            .join("/");
        let mut parameters: Vec<(String, String)> = url
            .query_pairs()
            .map(|(name, value)| (name.into_owned(), value.into_owned()))
            .collect();
        let query = canonical_query(&mut parameters);
        let mut signed: Vec<(&'static str, String)> =
            alloc::vec![("host", host), ("x-amz-date", self.time.datetime.clone()),];
        if let Some(token) = &self.credentials.session_token {
            signed.push(("x-amz-security-token", token.clone()));
        }
        let canonical_headers: String = signed
            .iter()
            .map(|(name, value)| format!("{name}:{}\n", value.trim()))
            .collect();
        let signed_names = signed
            .iter()
            .map(|(name, _)| *name)
            .collect::<Vec<_>>()
            .join(";");
        let canonical_request = format!(
            "{method}\n{path}\n{query}\n{canonical_headers}\n{signed_names}\n{}",
            sha256_hex(body)
        );
        let authorization = format!(
            "{ALGORITHM} Credential={}, SignedHeaders={signed_names}, Signature={}",
            self.credential(),
            self.signature(&canonical_request)
        );
        signed.retain(|(name, _)| *name != "host");
        signed.push(("authorization", authorization));
        signed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // botocore's SigV4Auth signs the same requests to these
    #[test]
    fn a_signed_post_covers_an_encoded_path_a_port_a_query_and_a_session_token() {
        let signatures = [
            (
                None,
                "f028517791e698ab8b879e2f78f64119373291efa16ff969c30fd4584e54593e",
            ),
            (
                Some("IQoJb3JpZ2lu/token+example=="),
                "b2bb5182068d0720f639d6fc6e7990b86ff839abd532e0ad42946dad4f6193ff",
            ),
        ];
        let url = "https://key-server.example.com:8443/stage/copy%20protection?z=1&a=b%20c";
        let url = reqwest::Url::parse(url).unwrap();
        for (session_token, botocore_signature) in signatures {
            let credentials = Credentials {
                access_key: "AKIDEXAMPLE".into(),
                secret_key: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".into(),
                session_token: session_token.map(String::from),
            };
            let signing = SigningScope {
                credentials: &credentials,
                region: "us-east-1",
                service: "execute-api",
                time: &AmzTime::from_unix_seconds(1_440_938_160),
            };
            let headers = signing.request_headers("POST", &url, b"<cpix/>");
            let (_, authorization) = headers
                .iter()
                .find(|(name, _)| *name == "authorization")
                .unwrap();
            assert!(authorization.ends_with(&format!("Signature={botocore_signature}")));
        }
    }
}
