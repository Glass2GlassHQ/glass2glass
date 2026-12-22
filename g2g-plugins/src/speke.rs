// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::time::Duration;

use g2g_core::{G2gError, HardwareError, NetworkFailure};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, AUTHORIZATION};
use sha1::{Digest, Sha1};
use tokio::task::JoinHandle;
use tokio::time::Instant;

use crate::awssigv4::{AmzTime, Credentials, SigningScope};
use crate::cenc::{parse_pssh_boxes, KeyWithId};
use crate::cpixkeys::{DeliveryKey, DocumentKeys};
use crate::httperror::http_err;
use crate::textencoding::{base64_decode, uuid_bytes, uuid_text};
use crate::xmlutil::xml_escape;

pub(crate) const CPIX_NAMESPACE: &str = "urn:dashif:org:cpix";
pub(crate) const PSKC_NAMESPACE: &str = "urn:ietf:params:xml:ns:keyprov:pskc";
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
    pub(crate) headers: HeaderMap,
    // empty gives every track one key
    pub(crate) usage_rules: Vec<KeyUsageRule>,
    // a file with the certificate and private key content keys come encrypted for, empty for plain keys
    pub(crate) pem_path: String,
    // signs each request with SigV4 for API Gateway in this region, empty for none
    pub(crate) aws_region: String,
    pub(crate) period_origin: PeriodOrigin,
}

// where crypto period 0 starts
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PeriodOrigin {
    #[default]
    Stream,
    UnixEpoch,
}

impl PeriodOrigin {
    pub(crate) fn parse(text: &str) -> Option<Self> {
        [PeriodOrigin::Stream, PeriodOrigin::UnixEpoch]
            .into_iter()
            .find(|origin| origin.name() == text)
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            PeriodOrigin::Stream => "stream",
            PeriodOrigin::UnixEpoch => "unix-epoch",
        }
    }
}

impl core::fmt::Debug for KeyServerSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // key-server-url and key-server-headers can carry credentials, so they stay out of logs
        f.debug_struct("KeyServerSettings")
            .field("content_id", &self.content_id)
            .field("system_ids", &self.system_ids)
            .field("usage_rules", &self.usage_rules)
            .finish_non_exhaustive()
    }
}

// the headers the SPEKE client writes itself
const SPEKE_HEADERS: [&str; 2] = ["content-type", "x-speke-version"];

// one `Name: value` per line, as ffmpeg's -headers takes them
pub(crate) fn parse_headers(text: &str) -> Option<HeaderMap> {
    let mut headers = HeaderMap::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let (name, value) = line.split_once(':')?;
        let name = HeaderName::from_bytes(name.trim().as_bytes()).ok()?;
        if SPEKE_HEADERS.contains(&name.as_str()) {
            return None;
        }
        let mut value = HeaderValue::from_str(value.trim()).ok()?;
        value.set_sensitive(true);
        headers.append(name, value);
    }
    Some(headers)
}

// what a usage rule filters on: a video track's width times height, or an audio track's channels
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrackSize {
    Pixels(u64),
    Channels(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrackMedia {
    Video,
    Audio,
}

impl TrackMedia {
    fn filter_element(self) -> &'static str {
        match self {
            TrackMedia::Video => "VideoFilter",
            TrackMedia::Audio => "AudioFilter",
        }
    }

    fn limit_attributes(self) -> (&'static str, &'static str) {
        match self {
            TrackMedia::Video => ("minPixels", "maxPixels"),
            TrackMedia::Audio => ("minChannels", "maxChannels"),
        }
    }
}

// a CPIX ContentKeyUsageRule: the tracks one content key encrypts
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KeyUsageRule {
    track_type: String,
    media: TrackMedia,
    min: Option<u64>,
    max: Option<u64>,
}

impl KeyUsageRule {
    fn filter_attributes(&self) -> Vec<(String, String)> {
        let (min_name, max_name) = self.media.limit_attributes();
        [(min_name, self.min), (max_name, self.max)]
            .into_iter()
            .filter_map(|(name, limit)| Some((name.into(), limit?.to_string())))
            .collect()
    }

    fn covers(&self, track: TrackSize) -> bool {
        let size = match (self.media, track) {
            (TrackMedia::Video, TrackSize::Pixels(pixels)) => pixels,
            (TrackMedia::Audio, TrackSize::Channels(channels)) => channels,
            _ => return false,
        };
        self.min.is_none_or(|min| size >= min) && self.max.is_none_or(|max| size <= max)
    }

    fn parse(text: &str) -> Option<Self> {
        let mut fields = text.split(':');
        let track_type = fields.next()?;
        let media = match fields.next()? {
            "video" => TrackMedia::Video,
            "audio" => TrackMedia::Audio,
            _ => return None,
        };
        let mut rule = Self {
            track_type: track_type.into(),
            media,
            min: None,
            max: None,
        };
        // SPEKE v2 keeps ALL for the one rule with both filters, and + for a rule with several filters
        let reserved =
            track_type.is_empty() || track_type == ALL_TRACKS || track_type.contains('+');
        if reserved {
            return None;
        }
        let (min_name, max_name) = media.limit_attributes();
        for limit in fields {
            let (name, value) = limit.split_once('=')?;
            let slot = match name {
                name if name == min_name => &mut rule.min,
                name if name == max_name => &mut rule.max,
                _ => return None,
            };
            if slot.replace(value.parse().ok()?).is_some() {
                return None;
            }
        }
        Some(rule)
    }
}

const ALL_TRACKS: &str = "ALL";

pub(crate) fn parse_usage_rules(text: &str) -> Option<Vec<KeyUsageRule>> {
    let rules: Vec<KeyUsageRule> = text
        .split(',')
        .filter(|rule| !rule.is_empty())
        .map(KeyUsageRule::parse)
        .collect::<Option<_>>()?;
    let repeats_a_track_type = rules.iter().enumerate().any(|(at, rule)| {
        rules[..at]
            .iter()
            .any(|earlier| earlier.track_type == rule.track_type)
    });
    (!repeats_a_track_type).then_some(rules)
}

pub(crate) fn usage_rules_text(rules: &[KeyUsageRule]) -> String {
    let rules: Vec<String> = rules
        .iter()
        .map(|rule| {
            let media = match rule.media {
                TrackMedia::Video => "video",
                TrackMedia::Audio => "audio",
            };
            let mut text = alloc::format!("{}:{media}", rule.track_type);
            for (name, limit) in rule.filter_attributes() {
                let _ = write!(text, ":{name}={limit}");
            }
            text
        })
        .collect();
    rules.join(",")
}

impl KeyServerSettings {
    pub(crate) fn keys_per_period(&self) -> usize {
        self.usage_rules.len().max(1)
    }

    // the key of a crypto period that encrypts a track, None when no rule covers it
    pub(crate) fn key_of_track(&self, track: TrackSize) -> Option<usize> {
        if self.usage_rules.is_empty() {
            return Some(0);
        }
        // SPEKE v2 encryption contract: the last rule in document order that covers the track wins
        self.usage_rules.iter().rposition(|rule| rule.covers(track))
    }

    fn contract(&self) -> Vec<ContractRule> {
        if self.usage_rules.is_empty() {
            return Vec::from([ContractRule {
                track_type: ALL_TRACKS.into(),
                filters: Vec::from([
                    TrackFilter::of(TrackMedia::Audio, Vec::new()),
                    TrackFilter::of(TrackMedia::Video, Vec::new()),
                ]),
            }]);
        }
        self.usage_rules
            .iter()
            .map(|rule| ContractRule {
                track_type: rule.track_type.clone(),
                filters: Vec::from([TrackFilter::of(rule.media, rule.filter_attributes())]),
            })
            .collect()
    }
}

// a usage rule as the CPIX document writes it, its filters and their attributes sorted
#[derive(Debug, PartialEq, Eq)]
struct ContractRule {
    track_type: String,
    filters: Vec<TrackFilter>,
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TrackFilter {
    element: String,
    attributes: Vec<(String, String)>,
}

impl TrackFilter {
    fn of(media: TrackMedia, mut attributes: Vec<(String, String)>) -> Self {
        attributes.sort();
        Self {
            element: media.filter_element().into(),
            attributes,
        }
    }
}

fn read_contract_rule(rule: roxmltree::Node<'_, '_>) -> Option<ContractRule> {
    let mut filters: Vec<TrackFilter> = rule
        .children()
        .filter(|child| {
            is_element(child, CPIX_NAMESPACE, "AudioFilter")
                || is_element(child, CPIX_NAMESPACE, "VideoFilter")
        })
        .map(|filter| {
            let mut attributes: Vec<(String, String)> = filter
                .attributes()
                .map(|attribute| (attribute.name().into(), attribute.value().into()))
                .collect();
            attributes.sort();
            TrackFilter {
                element: filter.tag_name().name().into(),
                attributes,
            }
        })
        .collect();
    filters.sort();
    Some(ContractRule {
        track_type: rule.attribute("intendedTrackType")?.into(),
        filters,
    })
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
    url: reqwest::Url,
    // the CPIX commonEncryptionScheme, cenc or cbcs
    scheme: &'static str,
    delivery_key: Option<Arc<DeliveryKey>>,
    aws_credentials: Option<Credentials>,
}

// SPEKE v2: a KID stays the same for any given content ID and key period
fn content_kid(content_id: &str, track_type: &str, period: Option<u64>) -> [u8; 16] {
    const KID_NAMESPACE: [u8; 16] = [
        0x65, 0x0e, 0xa9, 0x9e, 0x6b, 0x9a, 0x4a, 0xb6, 0x95, 0x7f, 0x98, 0xb2, 0xbe, 0x99, 0x61,
        0x59,
    ];
    let period = period.map_or_else(String::new, |index| index.to_string());
    // RFC 9562 5.5: a version 5 UUID is the SHA-1 of a namespace and a name
    let digest = Sha1::new()
        .chain_update(KID_NAMESPACE)
        .chain_update(alloc::format!("{period}:{track_type}:{content_id}"))
        .finalize();
    let mut kid = [0u8; 16];
    kid.copy_from_slice(&digest[..16]);
    kid[6] = (kid[6] & 0x0F) | 0x50;
    kid[8] = (kid[8] & 0x3F) | 0x80;
    kid
}

fn cpix_request(request: &KeyRequest, kids: &[[u8; 16]], period: Option<u64>) -> String {
    let kids: Vec<String> = kids.iter().map(uuid_text).collect();
    let mut xml = String::new();
    let _ = write!(
        xml,
        r#"<?xml version="1.0" encoding="UTF-8"?><cpix:CPIX contentId="{}" version="{CPIX_VERSION}" xmlns:cpix="{CPIX_NAMESPACE}" xmlns:pskc="{PSKC_NAMESPACE}">"#,
        xml_escape(&request.server.content_id),
    );
    if let Some(delivery_key) = &request.delivery_key {
        xml.push_str(&delivery_key.delivery_data_list());
    }
    xml.push_str("<cpix:ContentKeyList>");
    for kid in &kids {
        let _ = write!(
            xml,
            r#"<cpix:ContentKey kid="{kid}" commonEncryptionScheme="{}"/>"#,
            request.scheme
        );
    }
    xml.push_str("</cpix:ContentKeyList><cpix:DRMSystemList>");
    for kid in &kids {
        for system_id in &request.server.system_ids {
            let _ = write!(
                xml,
                r#"<cpix:DRMSystem kid="{kid}" systemId="{}"><cpix:PSSH/></cpix:DRMSystem>"#,
                uuid_text(system_id)
            );
        }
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
    xml.push_str("<cpix:ContentKeyUsageRuleList>");
    for (kid, rule) in kids.iter().zip(request.server.contract()) {
        let _ = write!(
            xml,
            r#"<cpix:ContentKeyUsageRule kid="{kid}" intendedTrackType="{}">{period_filter}"#,
            xml_escape(&rule.track_type)
        );
        for filter in &rule.filters {
            let _ = write!(xml, "<cpix:{}", filter.element);
            for (name, value) in &filter.attributes {
                let _ = write!(xml, r#" {name}="{value}""#);
            }
            xml.push_str("/>");
        }
        xml.push_str("</cpix:ContentKeyUsageRule>");
    }
    xml.push_str("</cpix:ContentKeyUsageRuleList></cpix:CPIX>");
    xml
}

pub(crate) fn is_element(node: &roxmltree::Node<'_, '_>, namespace: &str, name: &str) -> bool {
    node.tag_name().namespace() == Some(namespace) && node.tag_name().name() == name
}

pub(crate) fn cpix_children<'a, 'input: 'a>(
    node: roxmltree::Node<'a, 'input>,
    name: &'a str,
) -> impl Iterator<Item = roxmltree::Node<'a, 'input>> + 'a {
    node.children()
        .filter(move |child| is_element(child, CPIX_NAMESPACE, name))
}

pub(crate) fn base64_text(node: roxmltree::Node<'_, '_>) -> Option<Vec<u8>> {
    // pretty printers wrap long base64 lines
    let text: String = node
        .text()?
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    base64_decode(&text)
}

// the keys in usage rule order
fn read_cpix_response(xml: &str, request: &KeyRequest) -> Result<Vec<FetchedKey>, &'static str> {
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
    let content_keys: Vec<_> = cpix_children(cpix, "ContentKeyList")
        .flat_map(|list| cpix_children(list, "ContentKey"))
        .collect();
    let contract = request.server.contract();
    if content_keys.len() != contract.len() {
        return Err("the response does not hold exactly the content keys requested");
    }
    let rules: Vec<_> = cpix_children(cpix, "ContentKeyUsageRuleList")
        .flat_map(|list| cpix_children(list, "ContentKeyUsageRule"))
        .collect();
    if rules.len() != contract.len() {
        return Err("the response changes the content key usage rules");
    }
    let document_keys = match &request.delivery_key {
        Some(delivery_key) => Some(delivery_key.document_keys(cpix)?),
        None => None,
    };
    contract
        .iter()
        .map(|requested| {
            let rule = rules
                .iter()
                .find(|rule| read_contract_rule(**rule).as_ref() == Some(requested))
                .ok_or("the response changes the content key usage rules")?;
            // SPEKE v2 lets the key server override the requested KID, so the usage rule names the key
            let kid = rule
                .attribute("kid")
                .and_then(uuid_bytes)
                .ok_or("a content key usage rule has no kid in UUID form")?;
            let content_key = content_keys
                .iter()
                .find(|key| key.attribute("kid").and_then(uuid_bytes) == Some(kid))
                .ok_or("a content key usage rule names no content key")?;
            read_fetched_key(cpix, *content_key, kid, document_keys.as_ref(), request)
        })
        .collect()
}

fn read_fetched_key(
    cpix: roxmltree::Node<'_, '_>,
    content_key: roxmltree::Node<'_, '_>,
    kid: [u8; 16],
    document_keys: Option<&DocumentKeys>,
    request: &KeyRequest,
) -> Result<FetchedKey, &'static str> {
    if content_key.attribute("commonEncryptionScheme") != Some(request.scheme) {
        return Err("the response changes ContentKey@commonEncryptionScheme");
    }
    let key = match document_keys {
        Some(document_keys) => document_keys.content_key(content_key)?,
        None => content_key
            .descendants()
            .find(|node| is_element(node, PSKC_NAMESPACE, "PlainValue"))
            .and_then(base64_text)
            .ok_or("the content key has no base64 pskc:PlainValue, and key-server-pem is unset")?,
    };
    let key: [u8; 16] = key
        .try_into()
        .map_err(|_| "the content key is not 16 bytes")?;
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

async fn fetch_keys(request: KeyRequest, period: Option<u64>) -> Result<Vec<FetchedKey>, G2gError> {
    let kids: Vec<[u8; 16]> = request
        .server
        .contract()
        .iter()
        .map(|rule| content_kid(&request.server.content_id, &rule.track_type, period))
        .collect();
    let body = cpix_request(&request, &kids, period);
    let mut post = request
        .client
        .post(request.url.clone())
        .headers(request.server.headers.clone());
    if let Some(credentials) = &request.aws_credentials {
        let signing = SigningScope {
            credentials,
            region: &request.server.aws_region,
            service: "execute-api",
            time: &AmzTime::now(),
        };
        for (name, value) in signing.request_headers("POST", &request.url, body.as_bytes()) {
            post = post.header(name, value);
        }
    }
    let response = post
        .header(reqwest::header::CONTENT_TYPE, "application/xml")
        .header("X-Speke-Version", SPEKE_VERSION)
        .body(body)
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
    task: JoinHandle<Result<Vec<FetchedKey>, G2gError>>,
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
        first_period: u64,
    ) -> Result<Self, &'static str> {
        if server.content_id.is_empty() {
            return Err("key-server-url needs content-id");
        }
        if server.system_ids.is_empty() {
            return Err("key-server-url needs drm-system-ids, since a SPEKE request names at least one DRM system");
        }
        let url = reqwest::Url::parse(&server.url).map_err(|_| "key-server-url is not a URL")?;
        let delivery_key = if server.pem_path.is_empty() {
            None
        } else {
            let pem = std::fs::read_to_string(&server.pem_path)
                .map_err(|_| "the key-server-pem file cannot be read")?;
            let key = DeliveryKey::from_pem(&pem).ok_or(
                "the key-server-pem file lacks a certificate or an RSA PKCS#8 private key",
            )?;
            Some(Arc::new(key))
        };
        let aws_credentials = if server.aws_region.is_empty() {
            None
        } else {
            let has_authorization =
                !url.username().is_empty() || server.headers.contains_key(AUTHORIZATION);
            if has_authorization {
                return Err("key-server-aws-region writes the Authorization header, which key-server-url or key-server-headers also sets");
            }
            Some(
                Credentials::from_environment().ok_or(
                    "key-server-aws-region needs AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY",
                )?,
            )
        };
        let client = reqwest::Client::builder()
            .timeout(KEY_REQUEST_TIMEOUT)
            // reqwest resends custom headers to the host a redirect names
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| "the HTTP client for the key server cannot be built")?;
        Ok(Self {
            request: KeyRequest {
                client,
                server: server.clone(),
                url,
                scheme,
                delivery_key,
                aws_credentials,
            },
            crypto_period: Duration::from_millis(crypto_period_ms),
            next_period: first_period,
            prefetch: None,
        })
    }

    // the next crypto period's keys, in usage rule order
    pub(crate) async fn next_keys(&mut self) -> Result<Vec<FetchedKey>, G2gError> {
        let rotating = !self.crypto_period.is_zero();
        let period = self.next_period;
        let keys = match self.prefetch.take() {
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
            None => fetch_keys(self.request.clone(), rotating.then_some(period)).await?,
        };
        self.next_period += 1;
        if rotating {
            self.prefetch = Some(Prefetch {
                started: Instant::now(),
                task: tokio::spawn(fetch_keys(self.request.clone(), Some(self.next_period))),
            });
        }
        Ok(keys)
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
                ..KeyServerSettings::default()
            },
            url: reqwest::Url::parse("http://127.0.0.1/").unwrap(),
            scheme: "cbcs",
            delivery_key: None,
            aws_credentials: None,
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
        let xml = cpix_request(&request(), &[kid], Some(7));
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

        let unrotated = cpix_request(&request(), &[kid], None);
        assert!(!unrotated.contains("ContentKeyPeriod"));
    }

    #[test]
    fn the_response_gives_the_key_and_the_system_pssh() {
        let kid = uuid_bytes(KID).unwrap();
        for pssh in [widevine_pssh(&[]), widevine_pssh(&[kid])] {
            let keys = read_cpix_response(&response(KID, PLAIN_VALUE, &pssh), &request()).unwrap();
            let [fetched] = &keys[..] else {
                panic!("one key");
            };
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
            response(KID, PLAIN_VALUE, &pssh).replace(r#"="ALL""#, r#"="VIDEO""#),
            response(KID, PLAIN_VALUE, &pssh).replace("<cpix:AudioFilter />", ""),
            response(KID, PLAIN_VALUE, &pssh).replace(
                "<cpix:VideoFilter />",
                r#"<cpix:VideoFilter maxPixels="1"/>"#,
            ),
            String::from("<CPIX/>"),
        ];
        for xml in refused {
            assert!(read_cpix_response(&xml, &request()).is_err(), "{xml}");
        }
    }
}
