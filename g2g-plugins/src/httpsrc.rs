// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! HTTP(S) byte-stream source (HttpSrc, `http-src` feature): the souphttpsrc
//! analog and the network sibling of [`FileSrc`](crate::filesrc). It issues one
//! GET and streams the response body downstream as `DataFrame` chunks under the
//! declared caps, then `Eos`. A byte seek from the demuxer after it pushes
//! `Flush` and fetches the rest with a `Range` request. This is the fetch layer under HLS/DASH (each media
//! segment is one GET), and feeds the byte-stream demuxers
//! (`tsdemux` / `matroskademux` / ...) the same way `FileSrc` does.
//!
//! Caps are declared at construction (`HttpSrc::new(url, caps)`) or via the
//! `bytestream-format` property, because the container cannot be known from the
//! URL alone. Header-sniff (`auto`) and a `uridecodebin` `http(s)://` handler are
//! follow-ups: both need a negotiation-time ranged fetch to detect the container.
//!
//! Runs on the caller's tokio runtime (reqwest is async); chunks carry no PTS
//! (timing is recovered by the downstream parser/decoder), matching `FileSrc`.
//!
//! Prebuffering (`prebuffer-bytes`, the queue2-buffering analog: g2g has no
//! queue element, so the network source owns its own window): when set, `run`
//! fills a byte window before pushing downstream, posting
//! [`BusMessage::Buffering`] percent on the attached bus as it fills; after
//! that it streams through, keeping the window topped up without waiting, and
//! a mid-stream underrun (window empty with the network not ready) re-enters
//! buffering, so an application can pause until it sees `100` and show a
//! "buffering..." indicator on a stall. `0` (the default) streams each chunk
//! straight through.

use core::future::Future;
use core::pin::Pin;
use core::time::Duration;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, Target};
use g2g_core::runtime::{
    eos_then_wait_for_seek, flushing_only, SeekController, SeekFormat, SourceLoop,
};
use g2g_core::{
    g2g_error, BusHandle, BusMessage, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, HardwareError, HttpTransportFailure, OutputSink,
    PipelinePacket, PropError, PropKind, PropValue, PropertySpec, TagList, TagScope,
};
use reqwest::cookie::Jar;
use reqwest::header::{CONTENT_RANGE, RANGE};
use reqwest::StatusCode;

use crate::bytestream::{DeclaredSourceCaps, CAPS_PROPERTY};
use crate::httperror::http_err;
use crate::icy::{station_tags, IcyDemux, ICY_METADATA_REQUEST_HEADER};
use crate::streamtags::announced;

fn cookie_pairs(cookies: &str) -> impl Iterator<Item = &str> {
    cookies
        .split(';')
        .map(str::trim)
        .filter(|pair| !pair.is_empty())
}

// `cookies` is a Cookie header value, `name=value` pairs separated by `;`
pub(crate) fn validate_cookies(cookies: &str) -> Result<(), PropError> {
    let well_formed = cookie_pairs(cookies).all(|pair| {
        pair.split_once('=')
            .is_some_and(|(name, _)| !name.trim().is_empty())
    });
    well_formed.then_some(()).ok_or(PropError::Value)
}

// reqwest stores the Set-Cookie answers in the jar too, so a session cookie set on a playlist goes out with its segments
pub(crate) fn cookie_jar(location: &str, cookies: &str) -> Result<Arc<Jar>, G2gError> {
    let jar = Arc::new(Jar::default());
    let pairs: Vec<&str> = cookie_pairs(cookies).collect();
    if pairs.is_empty() {
        return Ok(jar);
    }
    let url = reqwest::Url::parse(location).map_err(|_| {
        G2gError::Hardware(HardwareError::HttpTransport(HttpTransportFailure::Request))
    })?;
    for pair in pairs {
        // cookies without a Path default to the location's directory, and segments can sit elsewhere on the host
        jar.add_cookie_str(&format!("{pair}; Path=/"), &url);
    }
    Ok(jar)
}

/// # Example
///
/// ```no_run
/// use g2g_core::{ByteStreamEncoding, Caps};
/// use g2g_plugins::httpsrc::HttpSrc;
///
/// let src = HttpSrc::new(
///     "https://example.com/segment.ts",
///     Caps::ByteStream { encoding: ByteStreamEncoding::MpegTs },
/// )
/// .with_prebuffer_bytes(64 * 1024);
/// ```
#[derive(Debug)]
pub struct HttpSrc {
    url: String,
    declared: DeclaredSourceCaps,
    prebuffer_bytes: usize,
    cookies: String,
    requests_radio_metadata: bool,
    bus: Option<BusHandle>,
    configured: bool,
    seek: Option<SeekController>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyEnd {
    Complete,
    // a seek is waiting, so the rest of the body is not read
    Sought,
}

// the whole resource's length: Content-Length of a full answer, or the total a Content-Range names
fn resource_len(response: &reqwest::Response) -> Option<u64> {
    // the length of a radio stream includes its metadata, so it bounds no audio position
    if IcyDemux::from_headers(response.headers()).is_some() {
        return None;
    }
    if response.status() != StatusCode::PARTIAL_CONTENT {
        return response.content_length();
    }
    let content_range = response.headers().get(CONTENT_RANGE)?.to_str().ok()?;
    content_range.rsplit_once('/')?.1.trim().parse().ok()
}

// a response body with any SHOUTcast metadata taken out of it and posted as tags
struct Body {
    response: reqwest::Response,
    icy: Option<IcyDemux>,
    bus: Option<BusHandle>,
    unsent_tags: Vec<PipelinePacket>,
}

impl Body {
    fn new(response: reqwest::Response, bus: Option<BusHandle>) -> Self {
        let icy = IcyDemux::from_headers(response.headers());
        let mut body = Self {
            response,
            icy,
            bus,
            unsent_tags: Vec::new(),
        };
        body.announce(station_tags(body.response.headers()));
        body
    }

    fn announce(&mut self, tags: TagList) {
        self.unsent_tags
            .extend(announced(tags, TagScope::Stream, self.bus.as_ref()));
    }

    async fn send_tags(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        for tags in self.unsent_tags.drain(..) {
            out.push(tags).await?;
        }
        Ok(())
    }

    // empty for a chunk of metadata alone, `None` at the end of the body
    async fn chunk(&mut self) -> Result<Option<Vec<u8>>, G2gError> {
        let Some(bytes) = self.response.chunk().await.map_err(http_err)? else {
            return Ok(None);
        };
        let Some(icy) = &mut self.icy else {
            return Ok(Some(bytes.to_vec()));
        };
        let mut posted = Vec::new();
        let audio = icy.audio_of(&bytes, &mut posted);
        for tags in posted {
            self.announce(tags);
        }
        Ok(Some(audio))
    }
}

impl HttpSrc {
    /// `caps` is the stream's declared format, e.g.
    /// `Caps::ByteStream { encoding: MpegTs }` for an HLS `.ts` segment. No
    /// request is issued until `run`.
    pub fn new(url: impl Into<String>, caps: Caps) -> Self {
        Self {
            url: url.into(),
            declared: DeclaredSourceCaps::of(caps),
            prebuffer_bytes: 0,
            cookies: String::new(),
            requests_radio_metadata: true,
            bus: None,
            configured: false,
            seek: None,
        }
    }

    /// Buffer this many bytes before pushing downstream (and again after an
    /// underrun). `0` disables prebuffering.
    pub fn with_prebuffer_bytes(mut self, bytes: usize) -> Self {
        self.prebuffer_bytes = bytes;
        self
    }

    // asks a SHOUTcast or Icecast server for the station and title, posted as tags
    pub fn with_iradio_mode(mut self, enabled: bool) -> Self {
        self.requests_radio_metadata = enabled;
        self
    }

    /// Attach the pipeline bus so prebuffering posts
    /// [`BusMessage::Buffering`] level reports and radio metadata its tags.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    fn seek_pending(&self) -> bool {
        self.seek.as_ref().is_some_and(SeekController::has_pending)
    }

    // the body from byte `start` on, none when `start` is at or past the end
    async fn request_from(
        &self,
        client: &reqwest::Client,
        start: u64,
        resource_len: Option<u64>,
    ) -> Result<Option<reqwest::Response>, G2gError> {
        if resource_len.is_some_and(|len| start >= len) {
            return Ok(None);
        }
        let mut request = client.get(&self.url);
        if start > 0 {
            request = request.header(RANGE, format!("bytes={start}-"));
        }
        if self.requests_radio_metadata {
            request = request.header(ICY_METADATA_REQUEST_HEADER, "1");
        }
        let response = request.send().await.map_err(http_err)?;
        if response.status() == StatusCode::RANGE_NOT_SATISFIABLE {
            return Ok(None);
        }
        let response = response.error_for_status().map_err(http_err)?;
        if start > 0 && response.status() != StatusCode::PARTIAL_CONTENT {
            g2g_error!(
                Target::category(short_type_name::<Self>()),
                "{} answers a Range request with the whole resource, so it cannot seek",
                self.url
            );
            return Err(G2gError::SeekRefused);
        }
        Ok(Some(response))
    }

    async fn stream_body(
        &self,
        response: reqwest::Response,
        out: &mut dyn OutputSink,
        sequence: &mut u64,
    ) -> Result<BodyEnd, G2gError> {
        let mut body = Body::new(response, self.bus.clone());
        if self.prebuffer_bytes == 0 {
            // Plain streaming: each chunk straight through.
            loop {
                if self.seek_pending() {
                    return Ok(BodyEnd::Sought);
                }
                let Some(bytes) = body.chunk().await? else {
                    return Ok(BodyEnd::Complete);
                };
                body.send_tags(out).await?;
                if !bytes.is_empty() {
                    Self::push_chunk(out, bytes, sequence).await?;
                }
            }
        }

        // Prebuffered mode. The window is bounded: it never grows past the
        // target (plus one in-flight chunk), so a fast network cannot
        // balloon memory; a slow consumer backpressures via `out.push`.
        let target = self.prebuffer_bytes;
        let mut window: VecDeque<Vec<u8>> = VecDeque::new();
        let mut buffered = 0usize;
        let mut ended = false;
        let mut last_bucket: Option<u8> = None;
        // Post on quartile-band transitions only (like the runner's sink
        // report), so a fill is a handful of messages, not one per chunk.
        let post = |bus: &Option<BusHandle>, pct: u8, last: &mut Option<u8>| {
            if let Some(b) = bus {
                let bucket = (pct / 25).min(4);
                if *last != Some(bucket) {
                    *last = Some(bucket);
                    b.try_post(BusMessage::Buffering {
                        percent: pct,
                        element: None,
                    });
                }
            }
        };
        let percent = |buffered: usize| ((buffered * 100 / target) as u8).min(100);

        loop {
            // Buffering phase: fill the window to the target, reporting the
            // level as it rises. Entered at start and after an underrun.
            post(&self.bus, percent(buffered), &mut last_bucket);
            while buffered < target && !ended {
                if self.seek_pending() {
                    return Ok(BodyEnd::Sought);
                }
                match body.chunk().await? {
                    Some(b) => {
                        if !b.is_empty() {
                            buffered += b.len();
                            window.push_back(b);
                            post(&self.bus, percent(buffered), &mut last_bucket);
                        }
                    }
                    None => ended = true,
                }
            }
            // The stream ending early also completes buffering: there is
            // nothing left to wait for, so the application resumes.
            post(&self.bus, 100, &mut last_bucket);

            // Drain phase: push the window down while topping it up with
            // whatever the network has ready now (never waiting, never past
            // the target).
            while let Some(chunk) = window.pop_front() {
                if self.seek_pending() {
                    return Ok(BodyEnd::Sought);
                }
                buffered -= chunk.len();
                body.send_tags(out).await?;
                Self::push_chunk(out, chunk, sequence).await?;
                while !ended && buffered < target {
                    match tokio::time::timeout(Duration::ZERO, body.chunk()).await {
                        Ok(r) => match r? {
                            Some(b) => {
                                if !b.is_empty() {
                                    buffered += b.len();
                                    window.push_back(b);
                                }
                            }
                            None => ended = true,
                        },
                        Err(_) => break, // nothing immediately ready
                    }
                }
            }
            if ended {
                return Ok(BodyEnd::Complete);
            }
            // Window drained with the stream still live: underrun. Loop
            // back into the buffering phase to refill before resuming.
        }
    }

    /// Push one body chunk downstream as a `DataFrame`.
    async fn push_chunk(
        out: &mut dyn OutputSink,
        bytes: Vec<u8>,
        sequence: &mut u64,
    ) -> Result<(), G2gError> {
        let frame = Frame::from_system_bytes(
            bytes,
            FrameTiming {
                arrival_ns: g2g_core::metrics::monotonic_ns(),
                ..FrameTiming::default()
            },
            *sequence,
        );
        *sequence += 1;
        out.push(PipelinePacket::DataFrame(frame)).await?;
        Ok(())
    }
}

impl SourceLoop for HttpSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(self.declared.caps().clone()))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(
            self.declared.caps().clone(),
        ))))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn seek_format(&self) -> Option<SeekFormat> {
        Some(SeekFormat::Bytes)
    }

    fn set_seek(&mut self, controller: SeekController) {
        self.seek = Some(controller);
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let client = reqwest::Client::builder()
                .cookie_provider(cookie_jar(&self.url, &self.cookies)?)
                .build()
                .map_err(http_err)?;
            let mut sequence = 0u64;
            let mut start = 0u64;
            let mut known_len = None;
            loop {
                if let Some(seek) = self.seek.as_ref().and_then(|c| c.take_seek(flushing_only)) {
                    out.push(PipelinePacket::Flush).await?;
                    start = seek.start;
                }
                if let Some(response) = self.request_from(&client, start, known_len).await? {
                    known_len = known_len.or(resource_len(&response));
                    if let (Some(controller), Some(len)) = (&self.seek, known_len) {
                        controller.set_stream_len(len);
                    }
                    if self.stream_body(response, out, &mut sequence).await? == BodyEnd::Sought {
                        continue;
                    }
                }
                // a seek that arrived as the body ended repositions before the stream ends
                if self.seek_pending() {
                    continue;
                }
                if !eos_then_wait_for_seek(self.seek.as_ref(), out).await? {
                    return Ok(sequence);
                }
            }
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        HTTPSRC_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "HTTP source",
            "Source/Network",
            "Fetches a URL as a byte stream via reqwest",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "location" => {
                self.url = String::from(value.as_str().ok_or(PropError::Type)?);
                Ok(())
            }
            "prebuffer-bytes" => {
                let bytes = value.as_uint().ok_or(PropError::Type)?;
                if bytes > 1 << 30 {
                    return Err(PropError::Value);
                }
                self.prebuffer_bytes = bytes as usize;
                Ok(())
            }
            "cookies" => {
                let cookies = value.as_str().ok_or(PropError::Type)?;
                validate_cookies(cookies)?;
                self.cookies = String::from(cookies);
                Ok(())
            }
            "iradio-mode" => {
                self.requests_radio_metadata = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            _ => self
                .declared
                .set_property(name, &value)
                .unwrap_or(Err(PropError::Unknown)),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "location" => Some(PropValue::Str(self.url.clone())),
            "prebuffer-bytes" => Some(PropValue::Uint(self.prebuffer_bytes as u64)),
            "cookies" => Some(PropValue::Str(self.cookies.clone())),
            "iradio-mode" => Some(PropValue::Bool(self.requests_radio_metadata)),
            _ => self.declared.get_property(name),
        }
    }
}

static HTTPSRC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "location",
        PropKind::Str,
        "source URL (http:// or https://)",
    ),
    PropertySpec::new(
        "bytestream-format",
        PropKind::Str,
        "container of the fetched byte stream, as filesrc names it: mpegts | matroska | ogg | flv | mp4 (a whole file) | isobmff (fragments) | multipart",
    ),
    CAPS_PROPERTY,
    PropertySpec::new(
        "prebuffer-bytes",
        PropKind::Uint,
        "bytes to buffer before pushing downstream, reported as Buffering bus messages (0 = stream straight through)",
    )
    .with_default("0")
    .with_range("0", "1073741824"),
    COOKIES_PROPERTY,
    PropertySpec::new(
        "iradio-mode",
        PropKind::Bool,
        "ask a SHOUTcast or Icecast server for the station and title, posted as tags",
    )
    .with_default("true"),
];

pub(crate) const COOKIES_PROPERTY: PropertySpec = PropertySpec::new(
    "cookies",
    PropKind::Str,
    "cookies sent to the location's host, as a Cookie header: name=value pairs separated by ';'",
);
