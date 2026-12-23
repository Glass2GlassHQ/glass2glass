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
//! `bytestream-format` and `caps` properties. Undeclared caps come from the
//! response's `Content-Type`: the request is then sent at negotiation, and `run`
//! streams the body of that response.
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
    g2g_error, g2g_warn, BusHandle, BusMessage, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, HardwareError, HttpTransportFailure, OutputSink,
    PipelinePacket, PropError, PropKind, PropValue, PropertySpec, TagList, TagScope,
};
use reqwest::cookie::Jar;
use reqwest::header::{CONTENT_RANGE, RANGE};
use reqwest::StatusCode;

use crate::bytestream::{DeclaredSourceCaps, CAPS_PROPERTY};
use crate::contenttype::{content_type_caps, linear_pcm};
use crate::httperror::{http_err, HTTP_STALLED};
use crate::httpresponse::HttpResponse;
use crate::icy::{station_tags, IcyDemux, ICY_METADATA_REQUEST_HEADER};
use crate::pcmendian::{convert_wire_layout, PcmWire};
use crate::streamtags::announced;
use crate::uridecodebin::block_on_own_thread;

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

// gst souphttpsrc's `timeout`, a wait for data that a server sending slowly does not reach
pub(crate) const DEFAULT_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_TIMEOUT_S: u64 = 3600;

pub(crate) fn timeout_property(value: &PropValue) -> Result<Option<Duration>, PropError> {
    match value.as_uint().ok_or(PropError::Type)? {
        0 => Ok(None),
        seconds @ 1..=MAX_TIMEOUT_S => Ok(Some(Duration::from_secs(seconds))),
        _ => Err(PropError::Value),
    }
}

pub(crate) async fn unless_stalled<T>(
    limit: Option<Duration>,
    receive: impl Future<Output = reqwest::Result<T>>,
) -> Result<T, G2gError> {
    let Some(limit) = limit else {
        return receive.await.map_err(http_err);
    };
    tokio::time::timeout(limit, receive)
        .await
        .map_err(|_| {
            g2g_error!(
                Target::category(short_type_name::<HttpSrc>()),
                "the server sent nothing for {} s",
                limit.as_secs()
            );
            HTTP_STALLED
        })?
        .map_err(http_err)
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
    // `None` takes the caps from the response's Content-Type
    declared: Option<DeclaredSourceCaps>,
    prebuffer_bytes: usize,
    cookies: String,
    requests_radio_metadata: bool,
    timeout: Option<Duration>,
    bus: Option<BusHandle>,
    configured: bool,
    seek: Option<SeekController>,
    // sent for its Content-Type before the run
    negotiated: Option<NegotiatedResponse>,
}

#[derive(Debug)]
struct NegotiatedResponse {
    client: reqwest::Client,
    response: HttpResponse,
    caps: Caps,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyEnd {
    Complete,
    // a seek is waiting, so the rest of the body is not read
    Sought,
}

// the whole resource's length: Content-Length of a full answer, or the total a Content-Range names
fn resource_len(response: &HttpResponse) -> Option<u64> {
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

// big-endian PCM cut at any byte, converted to whole little-endian sample frames
#[derive(Debug)]
struct WirePcm {
    wire: PcmWire,
    frame_len: usize,
    cut_frame: Vec<u8>,
}

impl WirePcm {
    fn new(wire: PcmWire) -> Option<Self> {
        let frame_len = wire.format.bytes_per_sample()? * usize::from(wire.channels);
        Some(Self {
            wire,
            frame_len,
            cut_frame: Vec::new(),
        })
    }

    fn whole_frames(&mut self, bytes: &[u8]) -> Vec<u8> {
        self.cut_frame.extend_from_slice(bytes);
        let whole = self.cut_frame.len() - self.cut_frame.len() % self.frame_len;
        let rest = self.cut_frame.split_off(whole);
        let mut samples = core::mem::replace(&mut self.cut_frame, rest);
        convert_wire_layout(&mut samples, self.wire.format, self.wire.big_endian);
        samples
    }
}

// a response body with any SHOUTcast metadata taken out of it and posted as tags
struct Body {
    response: HttpResponse,
    icy: Option<IcyDemux>,
    pcm: Option<WirePcm>,
    bus: Option<BusHandle>,
    unsent_tags: Vec<PipelinePacket>,
}

impl Body {
    fn new(response: HttpResponse, pcm_wire: Option<PcmWire>, bus: Option<BusHandle>) -> Self {
        let icy = IcyDemux::from_headers(response.headers());
        let mut body = Self {
            response,
            icy,
            pcm: pcm_wire.and_then(WirePcm::new),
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

    // empty for a chunk of metadata alone or a part of a sample, `None` at the end of the body
    async fn chunk(&mut self) -> Result<Option<Vec<u8>>, G2gError> {
        let Some(bytes) = self.response.chunk().await? else {
            return Ok(None);
        };
        let mut posted = Vec::new();
        let media = match &mut self.icy {
            Some(icy) => icy.audio_of(&bytes, &mut posted),
            None => bytes,
        };
        for tags in posted {
            self.announce(tags);
        }
        Ok(Some(match &mut self.pcm {
            Some(pcm) => pcm.whole_frames(&media),
            None => media,
        }))
    }
}

impl HttpSrc {
    /// `caps` is the stream's declared format, e.g.
    /// `Caps::ByteStream { encoding: MpegTs }` for an HLS `.ts` segment. No
    /// request is issued until `run`.
    pub fn new(url: impl Into<String>, caps: Caps) -> Self {
        Self {
            declared: Some(DeclaredSourceCaps::of(caps)),
            ..Self::typed_by_response(url)
        }
    }

    // the caps come from the response's Content-Type, so negotiation sends the request
    pub fn typed_by_response(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            declared: None,
            prebuffer_bytes: 0,
            cookies: String::new(),
            requests_radio_metadata: true,
            timeout: Some(DEFAULT_TIMEOUT),
            bus: None,
            configured: false,
            seek: None,
            negotiated: None,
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

    // how long the server can send nothing before the run fails, `None` for no limit
    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    /// Attach the pipeline bus so prebuffering posts
    /// [`BusMessage::Buffering`] level reports and radio metadata its tags.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    fn client(&self) -> Result<reqwest::Client, G2gError> {
        reqwest::Client::builder()
            .cookie_provider(cookie_jar(&self.url, &self.cookies)?)
            .http09_responses()
            .build()
            .map_err(http_err)
    }

    fn response_caps(&self, response: &HttpResponse) -> Caps {
        let content_type = response.content_type().unwrap_or_default();
        content_type_caps(content_type).unwrap_or_else(|| {
            let assumed = DeclaredSourceCaps::default();
            g2g_warn!(
                Target::category(short_type_name::<Self>()),
                "{} has Content-Type \"{content_type}\", which names no media format, so {:?} is assumed: set bytestream-format or caps",
                self.url,
                assumed.caps()
            );
            assumed.caps().clone()
        })
    }

    async fn negotiated_caps(&mut self) -> Result<Caps, G2gError> {
        if let Some(declared) = &self.declared {
            return Ok(declared.caps().clone());
        }
        if let Some(negotiated) = &self.negotiated {
            return Ok(negotiated.caps.clone());
        }
        let client = self.client()?;
        let response = self
            .request_from(&client, 0, None)
            .await?
            .ok_or(G2gError::CapsMismatch)?;
        let caps = self.response_caps(&response);
        self.negotiated = Some(NegotiatedResponse {
            client,
            response,
            caps: caps.clone(),
        });
        Ok(caps)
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
    ) -> Result<Option<HttpResponse>, G2gError> {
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
        let response = unless_stalled(self.timeout, request.send()).await?;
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
        HttpResponse::read_head(response, self.timeout)
            .await
            .map(Some)
    }

    async fn stream_body(
        &self,
        response: HttpResponse,
        out: &mut dyn OutputSink,
        sequence: &mut u64,
    ) -> Result<BodyEnd, G2gError> {
        let pcm_wire = match self.declared {
            Some(_) => None,
            None => response.content_type().and_then(linear_pcm),
        };
        let mut body = Body::new(response, pcm_wire, self.bus.clone());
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
        = Pin<Box<dyn Future<Output = Result<Caps, G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        Box::pin(self.negotiated_caps())
    }

    async fn caps_constraint(&mut self) -> Result<CapsConstraint<'_>, G2gError> {
        let caps = self.negotiated_caps().await?;
        Ok(CapsConstraint::Produces(CapsSet::one(caps)))
    }

    fn configured_output_caps(&self) -> Option<Caps> {
        self.declared
            .as_ref()
            .map(|declared| declared.caps().clone())
    }

    // an unanswered request fails again at run, with the status or transport error
    fn probe_output_caps(&mut self) -> Result<Option<Caps>, G2gError> {
        if self.declared.is_some() {
            return Ok(self.configured_output_caps());
        }
        let caps = block_on_own_thread(|| self.negotiated_caps());
        // reqwest's connection stops with the runtime of that thread
        self.negotiated = None;
        Ok(caps.ok().and_then(Result::ok))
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
            let (client, mut negotiated) = match self.negotiated.take() {
                Some(negotiated) => (negotiated.client, Some(negotiated.response)),
                None => (self.client()?, None),
            };
            let mut sequence = 0u64;
            let mut start = 0u64;
            let mut known_len = None;
            loop {
                if let Some(seek) = self.seek.as_ref().and_then(|c| c.take_seek(flushing_only)) {
                    out.push(PipelinePacket::Flush).await?;
                    start = seek.start;
                }
                let response = match negotiated.take().filter(|_| start == 0) {
                    Some(response) => Some(response),
                    None => self.request_from(&client, start, known_len).await?,
                };
                if let Some(response) = response {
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
                self.negotiated = None;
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
            "timeout" => {
                self.timeout = timeout_property(&value)?;
                Ok(())
            }
            _ => {
                let mut declared = self.declared.clone().unwrap_or_default();
                declared
                    .set_property(name, &value)
                    .unwrap_or(Err(PropError::Unknown))?;
                self.declared = Some(declared);
                Ok(())
            }
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "location" => Some(PropValue::Str(self.url.clone())),
            "prebuffer-bytes" => Some(PropValue::Uint(self.prebuffer_bytes as u64)),
            "cookies" => Some(PropValue::Str(self.cookies.clone())),
            "iradio-mode" => Some(PropValue::Bool(self.requests_radio_metadata)),
            "timeout" => Some(PropValue::Uint(self.timeout.map_or(0, |t| t.as_secs()))),
            _ => self.declared.as_ref()?.get_property(name),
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
        "container of the fetched byte stream, as filesrc names it: mpegts | matroska | ogg | flv | mp4 (a whole file) | isobmff (fragments) | multipart, unset takes it from the response's Content-Type",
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
    PropertySpec::new(
        "timeout",
        PropKind::Uint,
        "seconds the server can send nothing before the run fails (0 = no limit)",
    )
    .with_default("15")
    .with_range("0", "3600"),
];

pub(crate) const COOKIES_PROPERTY: PropertySpec = PropertySpec::new(
    "cookies",
    PropKind::Str,
    "cookies sent to the location's host, as a Cookie header: name=value pairs separated by ';'",
);
