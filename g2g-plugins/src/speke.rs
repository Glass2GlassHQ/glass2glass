// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::time::Duration;

use g2g_core::{G2gError, HardwareError, NetworkFailure};
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::cenc::{parse_pssh_boxes, KeyWithId};
use crate::httperror::http_err;
use crate::textencoding::{base64_decode, uuid_bytes, uuid_text};
use crate::xmlutil::xml_escape;

const CPIX_NAMESPACE: &str = "urn:dashif:org:cpix";
const PSKC_NAMESPACE: &str = "urn:ietf:params:xml:ns:keyprov:pskc";
// SPEKE v2.0 pins CPIX 2.3, and a key server refuses any other pair
const SPEKE_VERSION: &str = "2.0";
const CPIX_VERSION: &str = "2.3";
// a CPIX response for one key and a few DRM systems is a few kilobytes
const MAX_RESPONSE_BYTES: usize = 1024 * 1024;
const MAX_RESPONSE_NODES: u32 = 10_000;
const KEY_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

// `G2G_DEBUG=speke:...` names the key server client in a log spec
struct SpekeLog;

impl g2g_core::log::LogSource for SpekeLog {
    fn log_category(&self) -> &'static str {
        "speke"
    }
}

#[derive(Clone, Default)]
pub(crate) struct KeyServerSettings {
    pub(crate) url: String,
    pub(crate) content_id: String,
    pub(crate) system_ids: Vec<[u8; 16]>,
}

impl core::fmt::Debug for KeyServerSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // key-server-url can carry basic auth credentials, so it stays out of logs
        f.debug_struct("KeyServerSettings")
            .field("content_id", &self.content_id)
            .field("system_ids", &self.system_ids)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub(crate) struct FetchedKey {
    pub(crate) key: KeyWithId,
    // one pssh box per requested DRM system, in drm-system-ids order
    pub(crate) pssh: Vec<u8>,
}

#[derive(Debug, Clone)]
struct KeyRequest {
    client: reqwest::Client,
    server: KeyServerSettings,
    // the CPIX commonEncryptionScheme, cenc or cbcs
    scheme: &'static str,
}

fn cpix_request(request: &KeyRequest, kid: &[u8; 16], period: Option<u64>) -> String {
    let kid = uuid_text(kid);
    let mut xml = String::new();
    let _ = write!(
        xml,
        r#"<?xml version="1.0" encoding="UTF-8"?><cpix:CPIX contentId="{}" version="{CPIX_VERSION}" xmlns:cpix="{CPIX_NAMESPACE}" xmlns:pskc="{PSKC_NAMESPACE}"><cpix:ContentKeyList><cpix:ContentKey kid="{kid}" commonEncryptionScheme="{}"/></cpix:ContentKeyList><cpix:DRMSystemList>"#,
        xml_escape(&request.server.content_id),
        request.scheme,
    );
    for system_id in &request.server.system_ids {
        let _ = write!(
            xml,
            r#"<cpix:DRMSystem kid="{kid}" systemId="{}"><cpix:PSSH/></cpix:DRMSystem>"#,
            uuid_text(system_id)
        );
    }
    xml.push_str("</cpix:DRMSystemList>");
    let mut period_filter = String::new();
    if let Some(index) = period {
        let _ = write!(
            xml,
            r#"<cpix:ContentKeyPeriodList><cpix:ContentKeyPeriod id="keyPeriod_{index}" index="{index}"/></cpix:ContentKeyPeriodList>"#
        );
        period_filter = alloc::format!(r#"<cpix:KeyPeriodFilter periodId="keyPeriod_{index}"/>"#);
    }
    // SPEKE v2 gives one key to every track with intendedTrackType ALL and one empty filter of each kind
    let _ = write!(
        xml,
        r#"<cpix:ContentKeyUsageRuleList><cpix:ContentKeyUsageRule kid="{kid}" intendedTrackType="ALL">{period_filter}<cpix:AudioFilter/><cpix:VideoFilter/></cpix:ContentKeyUsageRule></cpix:ContentKeyUsageRuleList></cpix:CPIX>"#
    );
    xml
}

fn is_element(node: &roxmltree::Node<'_, '_>, namespace: &str, name: &str) -> bool {
    node.tag_name().namespace() == Some(namespace) && node.tag_name().name() == name
}

fn cpix_children<'a, 'input: 'a>(
    node: roxmltree::Node<'a, 'input>,
    name: &'a str,
) -> impl Iterator<Item = roxmltree::Node<'a, 'input>> + 'a {
    node.children()
        .filter(move |child| is_element(child, CPIX_NAMESPACE, name))
}

fn base64_text(node: roxmltree::Node<'_, '_>) -> Option<Vec<u8>> {
    // pretty printers wrap long base64 lines
    let text: String = node
        .text()?
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    base64_decode(&text)
}

fn read_cpix_response(xml: &str, request: &KeyRequest) -> Result<FetchedKey, &'static str> {
    let options = roxmltree::ParsingOptions {
        nodes_limit: MAX_RESPONSE_NODES,
        ..roxmltree::ParsingOptions::default()
    };
    let document = roxmltree::Document::parse_with_options(xml, options)
        .map_err(|_| "the response is not an XML document")?;
    let cpix = document.root_element();
    if !is_element(&cpix, CPIX_NAMESPACE, "CPIX") {
        return Err("the response root is not a cpix:CPIX element");
    }
    if cpix.attribute("contentId") != Some(request.server.content_id.as_str()) {
        return Err("the response changes CPIX@contentId");
    }
    let mut content_keys =
        cpix_children(cpix, "ContentKeyList").flat_map(|list| cpix_children(list, "ContentKey"));
    let (Some(content_key), None) = (content_keys.next(), content_keys.next()) else {
        return Err("the response does not hold exactly the one content key requested");
    };
    // SPEKE v2 lets the key server override the requested KID
    let kid = content_key
        .attribute("kid")
        .and_then(uuid_bytes)
        .ok_or("the content key has no kid in UUID form")?;
    if content_key.attribute("commonEncryptionScheme") != Some(request.scheme) {
        return Err("the response changes ContentKey@commonEncryptionScheme");
    }
    let plain_value = content_key
        .descendants()
        .find(|node| is_element(node, PSKC_NAMESPACE, "PlainValue"))
        .ok_or("the content key has no pskc:PlainValue, and mp4mux requests no encrypted keys")?;
    let key: [u8; 16] = base64_text(plain_value)
        .and_then(|key| key.try_into().ok())
        .ok_or("the content key is not 16 bytes of base64")?;
    let mut pssh = Vec::new();
    for system_id in &request.server.system_ids {
        let system = cpix_children(cpix, "DRMSystemList")
            .flat_map(|list| cpix_children(list, "DRMSystem"))
            .find(|system| {
                system.attribute("systemId").and_then(uuid_bytes) == Some(*system_id)
                    && system.attribute("kid").and_then(uuid_bytes) == Some(kid)
            })
            .ok_or("the response has no DRMSystem for a requested system id and the key")?;
        let boxes = cpix_children(system, "PSSH")
            .next()
            .and_then(base64_text)
            .and_then(|bytes| parse_pssh_boxes(&bytes))
            .ok_or("a DRMSystem has no PSSH of whole pssh boxes")?;
        let [system_pssh] = boxes.as_slice() else {
            return Err("a DRMSystem PSSH is not exactly one pssh box");
        };
        if system_pssh.system_id != *system_id {
            return Err("a DRMSystem PSSH box names another system id");
        }
        if !system_pssh.kids.is_empty() && !system_pssh.kids.contains(&kid) {
            return Err("a version 1 pssh box does not list the key it came with");
        }
        pssh.extend_from_slice(&system_pssh.bytes);
    }
    Ok(FetchedKey {
        key: KeyWithId { kid, key },
        pssh,
    })
}

async fn response_text(mut response: reqwest::Response) -> Result<String, G2gError> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(http_err)? {
        if body.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
            g2g_core::g2g_error!(
                &SpekeLog,
                "the key server response passes {MAX_RESPONSE_BYTES} bytes"
            );
            return Err(G2gError::Network(NetworkFailure::Stream));
        }
        body.extend_from_slice(&chunk);
    }
    String::from_utf8(body).map_err(|_| {
        g2g_core::g2g_error!(&SpekeLog, "the key server response is not UTF-8");
        G2gError::Network(NetworkFailure::Stream)
    })
}

async fn fetch_key(request: KeyRequest, period: Option<u64>) -> Result<FetchedKey, G2gError> {
    // SPEKE v2 has the encryptor create the KID, a new one for each crypto period
    let mut kid = [0u8; 16];
    getrandom::getrandom(&mut kid).map_err(|_| G2gError::Hardware(HardwareError::Other))?;
    let response = request
        .client
        .post(&request.server.url)
        .header(reqwest::header::CONTENT_TYPE, "application/xml")
        .header("X-Speke-Version", SPEKE_VERSION)
        .body(cpix_request(&request, &kid, period))
        .send()
        .await
        .map_err(http_err)?;
    let status = response.status();
    let text = response_text(response).await?;
    if !status.is_success() {
        g2g_core::g2g_error!(&SpekeLog, "the key server answered {status}: {text}");
        return Err(G2gError::Hardware(HardwareError::Http(status.as_u16())));
    }
    read_cpix_response(&text, &request).map_err(|reason| {
        g2g_core::g2g_error!(&SpekeLog, "key server response refused: {reason}");
        G2gError::Network(NetworkFailure::Stream)
    })
}

#[derive(Debug)]
struct Prefetch {
    started: Instant,
    task: JoinHandle<Result<FetchedKey, G2gError>>,
}

#[derive(Debug)]
pub(crate) struct KeyFetcher {
    request: KeyRequest,
    // zero fetches one key for the whole stream
    crypto_period: Duration,
    next_period: u64,
    prefetch: Option<Prefetch>,
}

impl KeyFetcher {
    pub(crate) fn new(
        server: &KeyServerSettings,
        scheme: &'static str,
        crypto_period_ms: u64,
    ) -> Result<Self, &'static str> {
        if server.content_id.is_empty() {
            return Err("key-server-url needs content-id");
        }
        if server.system_ids.is_empty() {
            return Err("key-server-url needs drm-system-ids, since a SPEKE request names at least one DRM system");
        }
        let client = reqwest::Client::builder()
            .timeout(KEY_REQUEST_TIMEOUT)
            .build()
            .map_err(|_| "the HTTP client for the key server cannot be built")?;
        Ok(Self {
            request: KeyRequest {
                client,
                server: server.clone(),
                scheme,
            },
            crypto_period: Duration::from_millis(crypto_period_ms),
            next_period: 0,
            prefetch: None,
        })
    }

    pub(crate) async fn next_key(&mut self) -> Result<FetchedKey, G2gError> {
        let rotating = !self.crypto_period.is_zero();
        let period = self.next_period;
        let key = match self.prefetch.take() {
            Some(prefetch) => {
                // a live stream reaches the period one crypto period after its request went out
                let deadline = prefetch.started + self.crypto_period;
                let Ok(joined) = tokio::time::timeout_at(deadline, prefetch.task).await else {
                    g2g_core::g2g_error!(
                        &SpekeLog,
                        "the key server did not answer for crypto period {period} within one period"
                    );
                    return Err(G2gError::Timeout);
                };
                joined.expect("the key request task panicked")?
            }
            None => fetch_key(self.request.clone(), rotating.then_some(period)).await?,
        };
        self.next_period += 1;
        if rotating {
            self.prefetch = Some(Prefetch {
                started: Instant::now(),
                task: tokio::spawn(fetch_key(self.request.clone(), Some(self.next_period))),
            });
        }
        Ok(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDEVINE: [u8; 16] = crate::cenc::WIDEVINE_SYSTEM_ID;
    const KID: &str = "98ee5596-cd3e-a20d-163a-e382420c6eff";
    // the content key of the SPEKE v2 standard payload example
    const PLAIN_VALUE: &str = "5dGAgwGuUYu4dHeHtNlxJw==";

    fn request() -> KeyRequest {
        KeyRequest {
            client: reqwest::Client::new(),
            server: KeyServerSettings {
                url: String::new(),
                content_id: "abc123".into(),
                system_ids: Vec::from([WIDEVINE]),
            },
            scheme: "cbcs",
        }
    }

    fn widevine_pssh(kids: &[[u8; 16]]) -> Vec<u8> {
        let mut payload = Vec::from([u8::from(!kids.is_empty()), 0, 0, 0]);
        payload.extend_from_slice(&WIDEVINE);
        if !kids.is_empty() {
            payload.extend_from_slice(&(kids.len() as u32).to_be_bytes());
            payload.extend(kids.iter().flatten());
        }
        payload.extend_from_slice(&0u32.to_be_bytes());
        let mut pssh = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        pssh.extend_from_slice(b"pssh");
        pssh.extend_from_slice(&payload);
        pssh
    }

    fn response(kid: &str, plain_value: &str, pssh: &[u8]) -> String {
        // SPEKE v2's live response example, cut to one key and the Widevine system
        let pssh = crate::textencoding::base64_encode(pssh);
        alloc::format!(
            r#"<cpix:CPIX contentId="abc123" version="2.3" xmlns:cpix="urn:dashif:org:cpix" xmlns:pskc="urn:ietf:params:xml:ns:keyprov:pskc">
	<cpix:ContentKeyList>
		<cpix:ContentKey explicitIV="OFj2IjCsPJFfMAxmQxLGPw==" kid="{kid}" commonEncryptionScheme="cbcs">
			<cpix:Data>
				<pskc:Secret>
					<pskc:PlainValue>{plain_value}</pskc:PlainValue>
				</pskc:Secret>
			</cpix:Data>
		</cpix:ContentKey>
	</cpix:ContentKeyList>
	<cpix:DRMSystemList>
		<cpix:DRMSystem kid="{kid}" systemId="edef8ba9-79d6-4ace-a3c8-27dcd51d21ed">
			<cpix:PSSH>{pssh}</cpix:PSSH>
		</cpix:DRMSystem>
	</cpix:DRMSystemList>
	<cpix:ContentKeyPeriodList>
		<cpix:ContentKeyPeriod id="keyPeriod_1" index="1" />
	</cpix:ContentKeyPeriodList>
	<cpix:ContentKeyUsageRuleList>
		<cpix:ContentKeyUsageRule kid="{kid}" intendedTrackType="ALL">
			<cpix:KeyPeriodFilter periodId="keyPeriod_1"/>
			<cpix:AudioFilter />
			<cpix:VideoFilter />
		</cpix:ContentKeyUsageRule>
	</cpix:ContentKeyUsageRuleList>
</cpix:CPIX>"#
        )
    }

    #[test]
    fn the_request_names_the_key_its_systems_and_its_period() {
        let kid = uuid_bytes(KID).unwrap();
        let xml = cpix_request(&request(), &kid, Some(7));
        let document = roxmltree::Document::parse(&xml).unwrap();
        let cpix = document.root_element();
        assert_eq!(cpix.attribute("version"), Some(CPIX_VERSION));
        assert_eq!(cpix.attribute("contentId"), Some("abc123"));
        let named = |name: &str| {
            cpix.descendants()
                .filter(|node| is_element(node, CPIX_NAMESPACE, name))
                .collect::<Vec<_>>()
        };
        let [content_key] = named("ContentKey")[..] else {
            panic!("one content key");
        };
        assert_eq!(content_key.attribute("kid"), Some(KID));
        assert_eq!(
            content_key.attribute("commonEncryptionScheme"),
            Some("cbcs")
        );
        let [system] = named("DRMSystem")[..] else {
            panic!("one DRM system");
        };
        assert_eq!(
            system.attribute("systemId"),
            Some("edef8ba9-79d6-4ace-a3c8-27dcd51d21ed")
        );
        assert_eq!(named("PSSH").len(), 1);
        let [period] = named("ContentKeyPeriod")[..] else {
            panic!("one crypto period");
        };
        assert_eq!(period.attribute("index"), Some("7"));
        let [filter] = named("KeyPeriodFilter")[..] else {
            panic!("one period filter");
        };
        assert_eq!(filter.attribute("periodId"), period.attribute("id"));
        assert_eq!(named("AudioFilter").len(), 1);
        assert_eq!(named("VideoFilter").len(), 1);

        let unrotated = cpix_request(&request(), &kid, None);
        assert!(!unrotated.contains("ContentKeyPeriod"));
    }

    #[test]
    fn the_response_gives_the_key_and_the_system_pssh() {
        let kid = uuid_bytes(KID).unwrap();
        for pssh in [widevine_pssh(&[]), widevine_pssh(&[kid])] {
            let fetched =
                read_cpix_response(&response(KID, PLAIN_VALUE, &pssh), &request()).unwrap();
            assert_eq!(fetched.key.kid, kid);
            assert_eq!(fetched.key.key[..], base64_decode(PLAIN_VALUE).unwrap()[..]);
            assert_eq!(fetched.pssh, pssh);
        }
    }

    #[test]
    fn a_malformed_response_is_refused() {
        let kid = uuid_bytes(KID).unwrap();
        let pssh = widevine_pssh(&[kid]);
        let mut playready_pssh = pssh.clone();
        playready_pssh[12..28].copy_from_slice(&crate::cenc::PLAYREADY_SYSTEM_ID);
        let refused = [
            response(KID, "5dGAgwGuUYu4dHeHtNlx", &pssh),
            response(KID, PLAIN_VALUE, &[]),
            response(KID, PLAIN_VALUE, &[pssh.clone(), pssh.clone()].concat()),
            response(KID, PLAIN_VALUE, &playready_pssh),
            response(KID, PLAIN_VALUE, &widevine_pssh(&[[0x77; 16]])),
            response("not-a-uuid", PLAIN_VALUE, &pssh),
            response(KID, PLAIN_VALUE, &pssh).replace("abc123", "other"),
            response(KID, PLAIN_VALUE, &pssh).replace("cbcs", "cenc"),
            response(KID, PLAIN_VALUE, &pssh).replace("edef8ba9", "edef8ba8"),
            String::from("<CPIX/>"),
        ];
        for xml in refused {
            assert!(read_cpix_response(&xml, &request()).is_err(), "{xml}");
        }
    }
}
