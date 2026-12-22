// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::time::Duration;

use g2g_core::log::Target;
use g2g_core::{g2g_debug, g2g_warn, G2gError};

use crate::cenc::{CencKeyHandle, KeyWithId};
use crate::fetch::{post_json, resolve_url};
use crate::mpd::ContentProtection;
use crate::textencoding::{base64_decode, base64_encode, uuid_bytes, uuid_text};

// DASH-IF's ClearKey system id, whose dashif:Laurl takes W3C EME Clear Key license requests
pub const CLEAR_KEY_URN: &str = "urn:uuid:e2719d58-a985-b3c9-781a-b030af78d30e";
// a license is about 100 bytes per key
const MAX_LICENSE_BYTES: usize = 64 * 1024;
const LICENSE_TIMEOUT: Duration = Duration::from_secs(10);

// EME writes key ids and keys as base64url with no padding
fn base64url_encode(bytes: &[u8]) -> String {
    base64_encode(bytes)
        .trim_end_matches('=')
        .replace('+', "-")
        .replace('/', "_")
}

fn base64url_array(text: &str) -> Option<[u8; 16]> {
    base64_decode(&text.replace('-', "+").replace('_', "/"))?
        .try_into()
        .ok()
}

fn license_request(kids: &[[u8; 16]]) -> String {
    let kids: Vec<String> = kids.iter().map(|kid| base64url_encode(kid)).collect();
    serde_json::json!({ "kids": kids, "type": "temporary" }).to_string()
}

fn read_license(license: &[u8]) -> Result<Vec<KeyWithId>, &'static str> {
    let license: serde_json::Value =
        serde_json::from_slice(license).map_err(|_| "the license is not JSON")?;
    license["keys"]
        .as_array()
        .ok_or("the license has no keys array")?
        .iter()
        .filter(|key| key["kty"] == "oct")
        .map(|key| {
            let bytes = |name: &str| key[name].as_str().and_then(base64url_array);
            Some(KeyWithId {
                kid: bytes("kid")?,
                key: bytes("k")?,
            })
        })
        .collect::<Option<_>>()
        .ok_or("a license key has no 16-byte kid and k in base64url")
}

pub(crate) fn default_kids(protections: &[ContentProtection]) -> Vec<[u8; 16]> {
    protections
        .iter()
        .filter_map(|protection| uuid_bytes(protection.default_kid.as_deref()?))
        .collect()
}

// requests the keys of an AdaptationSet from the ClearKey license server its MPD names
#[derive(Debug)]
pub(crate) struct LicenseClient {
    license_url: String,
    store: CencKeyHandle,
    refused_kids: Vec<[u8; 16]>,
}

impl LicenseClient {
    pub(crate) fn new(
        manifest_url: &str,
        protections: &[ContentProtection],
        store: &CencKeyHandle,
    ) -> Option<Self> {
        let license_url = protections
            .iter()
            .filter(|protection| protection.scheme_id_uri.eq_ignore_ascii_case(CLEAR_KEY_URN))
            .find_map(|protection| protection.license_url.as_deref())?;
        Some(Self {
            license_url: resolve_url(manifest_url, license_url),
            store: store.clone(),
            refused_kids: Vec::new(),
        })
    }

    fn without_key(&self, mut kids: Vec<[u8; 16]>) -> Vec<[u8; 16]> {
        let store = self.store.lock().expect("key handle poisoned");
        kids.retain(|kid| !store.has_kid(kid));
        kids
    }

    // a failed request leaves its key ids out of the store, and the demuxer refuses their samples unless it was given the keys
    pub(crate) async fn fetch_keys(&mut self, client: &reqwest::Client, kids: Vec<[u8; 16]>) {
        let log = Target::category("clearkey");
        let mut kids = self.without_key(kids);
        kids.retain(|kid| !self.refused_kids.contains(kid));
        kids.sort_unstable();
        kids.dedup();
        if kids.is_empty() {
            return;
        }
        let license: Result<Vec<u8>, G2gError> = post_json(
            client,
            &self.license_url,
            license_request(&kids),
            LICENSE_TIMEOUT,
            MAX_LICENSE_BYTES,
        )
        .await;
        match license.map(|license| read_license(&license)) {
            Ok(Ok(keys)) => {
                g2g_debug!(log, "the license has {} keys", keys.len());
                let mut store = self.store.lock().expect("key handle poisoned");
                for KeyWithId { kid, key } in keys {
                    store.insert_kid(kid, key);
                }
            }
            Ok(Err(reason)) => g2g_warn!(log, "ClearKey license refused: {reason}"),
            Err(error) => g2g_warn!(log, "the ClearKey license request failed: {error:?}"),
        }
        for kid in self.without_key(kids) {
            g2g_warn!(log, "no license key for key id {}", uuid_text(&kid));
            self.refused_kids.push(kid);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // the license example of W3C EME, Clear Key license format
    #[test]
    fn the_eme_example_license_is_read_and_its_key_id_requested() {
        let license = br#"{"keys":[{"kty":"oct","k":"tQ0bJVWb6b0KPL6KtZIy_A","kid":"LwVHf8JLtPrv2GUXFW2v_A"}],"type":"temporary"}"#;
        let keys = read_license(license).unwrap();
        assert_eq!(keys.len(), 1);
        assert_eq!(base64url_encode(&keys[0].key), "tQ0bJVWb6b0KPL6KtZIy_A");
        let request: serde_json::Value =
            serde_json::from_str(&license_request(&[keys[0].kid])).unwrap();
        assert_eq!(
            request,
            serde_json::json!({ "kids": ["LwVHf8JLtPrv2GUXFW2v_A"], "type": "temporary" })
        );
    }

    #[test]
    fn a_license_with_a_short_key_is_refused() {
        assert!(read_license(b"<html>").is_err());
        assert!(read_license(br#"{"kids":[]}"#).is_err());
        let short = br#"{"keys":[{"kty":"oct","k":"AAAA","kid":"LwVHf8JLtPrv2GUXFW2v_A"}]}"#;
        assert!(read_license(short).is_err());
    }
}
