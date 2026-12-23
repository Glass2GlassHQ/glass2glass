// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;
use core::time::Duration;

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::convert::Infallible;
use core::task::{Context, Poll};
use std::sync::Mutex;

use bytes::Bytes;
use http_body::{Frame, SizeHint};
use reqwest::header::{AUTHORIZATION, CONTENT_RANGE, LOCATION, RETRY_AFTER, WWW_AUTHENTICATE};
use reqwest::{redirect, Body, Client, Proxy, RequestBuilder, Response, StatusCode, Url};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use url::Position;

use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::{
    g2g_error, g2g_warn, AsyncElement, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata,
    G2gError, HardwareError, HttpTransportFailure, OutputSink, PadTemplate, PadTemplates,
    PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
};

use crate::httpauth::{Authorization, Challenge};
use crate::httperror::{http_err, HTTP_STALLED};
use crate::httpsrc::{cookie_jar, timeout_property, validate_cookies, COOKIES_PROPERTY};
use crate::rist::random_u32;
use crate::rtspclient::{take_location_credentials, Credentials};
use crate::USER_AGENT;

// frames waiting for the request in flight, past which the pipeline waits
const UPLOAD_QUEUE_FRAMES: usize = 64;
const DEFAULT_RETRY_DELAY_S: u64 = 5;
// gst's retries value for "forever"
const RETRY_FOREVER: i64 = -1;
const MAX_RETRY_SETTING: i64 = i32::MAX as i64;
// reqwest's default limit
const MAX_REDIRECTS: usize = 10;
// libsoup's default, long enough for what the kernel still has to send of a body it took whole
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone)]
struct UploadSettings {
    location: Option<Url>,
    location_credentials: Option<Credentials>,
    user_id: Option<String>,
    user_pw: String,
    user_agent: String,
    cookies: String,
    proxy: String,
    proxy_id: String,
    proxy_pw: String,
    automatic_redirect: bool,
    retries: i64,
    retry_delay_s: u64,
    timeout: Option<Duration>,
    log_name: LogName,
}

impl LogSource for UploadSettings {
    fn log_category(&self) -> &'static str {
        short_type_name::<HttpClientSink>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

#[derive(Debug)]
enum PutFailure {
    Status {
        status: StatusCode,
        retry_after: Option<Duration>,
    },
    Transport(reqwest::Error),
    Stalled(Duration),
    TooManyRedirects,
}

impl core::fmt::Display for PutFailure {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            PutFailure::Status { status, .. } => write!(f, "the server answered {status}"),
            PutFailure::Transport(error) => write!(f, "{error}"),
            PutFailure::Stalled(limit) => write!(
                f,
                "the server neither took data nor answered for {} s",
                limit.as_secs()
            ),
            PutFailure::TooManyRedirects => write!(f, "more than {MAX_REDIRECTS} redirects"),
        }
    }
}

impl PutFailure {
    fn into_error(self) -> G2gError {
        match self {
            PutFailure::Status { status, .. } => {
                G2gError::Hardware(HardwareError::Http(status.as_u16()))
            }
            PutFailure::Transport(error) => http_err(error),
            PutFailure::Stalled(_) => HTTP_STALLED,
            PutFailure::TooManyRedirects => {
                G2gError::Hardware(HardwareError::HttpTransport(HttpTransportFailure::Redirect))
            }
        }
    }
}

struct Server {
    client: Client,
    location: Url,
    // Basic until the server asks for Digest
    authorization: Option<Authorization>,
}

fn redirect_target(response: &Response) -> Option<Url> {
    if !matches!(
        response.status(),
        StatusCode::MOVED_PERMANENTLY
            | StatusCode::FOUND
            | StatusCode::TEMPORARY_REDIRECT
            | StatusCode::PERMANENT_REDIRECT
    ) {
        return None;
    }
    let location = response.headers().get(LOCATION)?.to_str().ok()?;
    let target = response.url().join(location).ok()?;
    matches!(target.scheme(), "http" | "https").then_some(target)
}

// `None` for any other answer than a 401 that offers Digest
fn digest_challenge(response: &Response) -> Option<Challenge> {
    if response.status() != StatusCode::UNAUTHORIZED {
        return None;
    }
    let offered = response.headers().get_all(WWW_AUTHENTICATE).iter();
    Challenge::strongest(offered.filter_map(|header| header.to_str().ok()))
        .filter(|challenge| matches!(challenge, Challenge::Digest { .. }))
}

fn retry_after(response: &Response) -> Option<Duration> {
    let seconds = response.headers().get(RETRY_AFTER)?.to_str().ok()?;
    seconds.trim().parse().ok().map(Duration::from_secs)
}

// a request body that records when the connection last took a piece of it
struct TimedBody {
    unsent: Bytes,
    last_taken: Arc<Mutex<Instant>>,
}

impl http_body::Body for TimedBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        const PIECE_BYTES: usize = 64 * 1024;
        let body = self.get_mut();
        if body.unsent.is_empty() {
            return Poll::Ready(None);
        }
        *body.last_taken.lock().expect("upload time poisoned") = Instant::now();
        let piece = body.unsent.split_to(body.unsent.len().min(PIECE_BYTES));
        Poll::Ready(Some(Ok(Frame::data(piece))))
    }

    fn is_end_stream(&self) -> bool {
        self.unsent.is_empty()
    }

    // an exact size makes hyper send Content-Length, which servers without chunked PUT need
    fn size_hint(&self) -> SizeHint {
        SizeHint::with_exact(self.unsent.len() as u64)
    }
}

// the limit counts from the last piece the server took, so a long upload is not cut short
async fn send_unless_stalled(
    request: RequestBuilder,
    body: Bytes,
    limit: Option<Duration>,
) -> Result<Response, PutFailure> {
    let last_taken = Arc::new(Mutex::new(Instant::now()));
    let timed = TimedBody {
        unsent: body,
        last_taken: last_taken.clone(),
    };
    let sent = request.body(Body::wrap(timed)).send();
    let Some(limit) = limit else {
        return sent.await.map_err(PutFailure::Transport);
    };
    let mut sent = core::pin::pin!(sent);
    loop {
        let deadline = *last_taken.lock().expect("upload time poisoned") + limit;
        if deadline <= Instant::now() {
            return Err(PutFailure::Stalled(limit));
        }
        if let Ok(answered) = tokio::time::timeout_at(deadline, sent.as_mut()).await {
            return answered.map_err(PutFailure::Transport);
        }
    }
}

impl UploadSettings {
    fn client(&self, location: &Url) -> Result<Client, G2gError> {
        let mut client = Client::builder()
            .user_agent(&self.user_agent)
            .cookie_provider(cookie_jar(location.as_str(), &self.cookies)?)
            // reqwest repeats a PUT answered with 301 or 302 as a GET without the body
            .redirect(redirect::Policy::none());
        if !self.proxy.is_empty() {
            let mut proxy = Proxy::all(&self.proxy).map_err(http_err)?;
            if !self.proxy_id.is_empty() {
                proxy = proxy.basic_auth(&self.proxy_id, &self.proxy_pw);
            }
            client = client.proxy(proxy);
        }
        client.build().map_err(http_err)
    }

    fn authorization(&self) -> Option<Authorization> {
        self.user_id
            .clone()
            .map(|user| Credentials {
                user,
                password: self.user_pw.clone(),
            })
            .or(self.location_credentials.clone())
            .map(|credentials| {
                let mut authorization = Authorization::new(credentials);
                authorization.accept(Challenge::Basic, String::new());
                authorization
            })
    }

    // gst sends the first body without a range, and the later ones as `bytes FIRST-LAST/*`
    async fn put(&self, server: &mut Server, offset: u64, body: &Bytes) -> Result<(), PutFailure> {
        let mut target = server.location.clone();
        let mut redirects = 0;
        let mut answered_challenge = false;
        loop {
            let mut request = server.client.put(target.clone());
            if offset > 0 {
                let last = offset + body.len() as u64 - 1;
                request = request.header(CONTENT_RANGE, format!("bytes {offset}-{last}/*"));
            }
            let same_origin = target.origin() == server.location.origin();
            let mut authorization = server.authorization.as_mut().filter(|_| same_origin);
            let request_target = &target[Position::BeforePath..Position::AfterQuery];
            let answer = authorization
                .as_mut()
                .and_then(|authorization| authorization.answer("PUT", request_target));
            if let Some(answer) = answer {
                request = request.header(AUTHORIZATION, answer);
            }
            let response = send_unless_stalled(request, body.clone(), self.timeout).await?;
            if response.status().is_success() {
                return Ok(());
            }
            let challenge = digest_challenge(&response).filter(|_| !answered_challenge);
            if let Some((authorization, challenge)) = authorization.zip(challenge) {
                let client_nonce = format!("{:08x}{:08x}", random_u32(), random_u32());
                authorization.accept(challenge, client_nonce);
                answered_challenge = true;
                continue;
            }
            let redirected = redirect_target(&response).filter(|_| self.automatic_redirect);
            let Some(redirected) = redirected else {
                return Err(PutFailure::Status {
                    status: response.status(),
                    retry_after: retry_after(&response),
                });
            };
            if redirects == MAX_REDIRECTS {
                return Err(PutFailure::TooManyRedirects);
            }
            redirects += 1;
            target = redirected;
        }
    }

    async fn put_with_retries(
        &self,
        server: &mut Server,
        offset: u64,
        body: Bytes,
    ) -> Result<(), G2gError> {
        let mut failures = 0;
        loop {
            let Err(failure) = self.put(server, offset, &body).await else {
                return Ok(());
            };
            failures += 1;
            if self.retries != RETRY_FOREVER && failures > self.retries {
                g2g_error!(self, "PUT to {} failed: {failure}", server.location);
                return Err(failure.into_error());
            }
            let mut delay = Duration::from_secs(self.retry_delay_s);
            if let PutFailure::Status {
                retry_after: Some(retry_after),
                ..
            } = failure
            {
                delay = delay.max(retry_after);
            }
            g2g_warn!(
                self,
                "PUT to {} failed: {failure}, retry {failures} in {} s",
                server.location,
                delay.as_secs()
            );
            tokio::time::sleep(delay).await;
        }
    }
}

async fn upload(
    settings: UploadSettings,
    location: Url,
    mut frames: mpsc::Receiver<Vec<u8>>,
) -> Result<(), G2gError> {
    let mut server = Server {
        client: settings.client(&location)?,
        location,
        authorization: settings.authorization(),
    };
    let mut offset = 0;
    while let Some(mut body) = frames.recv().await {
        while let Ok(frame) = frames.try_recv() {
            body.extend_from_slice(&frame);
        }
        let len = body.len() as u64;
        settings
            .put_with_retries(&mut server, offset, Bytes::from(body))
            .await?;
        offset += len;
    }
    Ok(())
}

#[derive(Debug)]
struct Upload {
    // `None` once the last frame is in
    frames: Option<mpsc::Sender<Vec<u8>>>,
    task: JoinHandle<Result<(), G2gError>>,
}

impl Upload {
    async fn finish(mut self) -> Result<(), G2gError> {
        self.frames = None;
        (&mut self.task)
            .await
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::httpclientsink::HttpClientSink;
///
/// let sink = HttpClientSink::new("http://localhost:8080/live/feed.ts").unwrap();
/// ```
#[derive(Debug)]
pub struct HttpClientSink {
    settings: UploadSettings,
    upload: Option<Upload>,
}

impl Default for HttpClientSink {
    fn default() -> Self {
        Self {
            settings: UploadSettings {
                location: None,
                location_credentials: None,
                user_id: None,
                user_pw: String::new(),
                user_agent: USER_AGENT.to_string(),
                cookies: String::new(),
                proxy: String::new(),
                proxy_id: String::new(),
                proxy_pw: String::new(),
                automatic_redirect: true,
                retries: 0,
                retry_delay_s: DEFAULT_RETRY_DELAY_S,
                timeout: Some(DEFAULT_TIMEOUT),
                log_name: LogName::new(),
            },
            upload: None,
        }
    }
}

impl LogSource for HttpClientSink {
    fn log_category(&self) -> &'static str {
        self.settings.log_category()
    }
    fn log_instance(&self) -> Option<&str> {
        self.settings.log_instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.settings.log_category_override()
    }
}

impl HttpClientSink {
    pub fn new(location: &str) -> Result<Self, PropError> {
        let mut sink = Self::default();
        sink.set_location(location)?;
        Ok(sink)
    }

    fn set_location(&mut self, location: &str) -> Result<(), PropError> {
        let mut url = Url::parse(location).map_err(|_| PropError::Value)?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(PropError::Value);
        }
        self.settings.location_credentials =
            take_location_credentials(&mut url).map_err(|()| PropError::Value)?;
        self.settings.location = Some(url);
        Ok(())
    }

    fn start_upload(&self) -> Result<Upload, G2gError> {
        let location = self
            .settings
            .location
            .clone()
            .ok_or(G2gError::NotConfigured)?;
        let (frames, queued) = mpsc::channel(UPLOAD_QUEUE_FRAMES);
        Ok(Upload {
            frames: Some(frames),
            task: tokio::spawn(upload(self.settings.clone(), location, queued)),
        })
    }

    async fn queue(&mut self, frame: Vec<u8>) -> Result<(), G2gError> {
        let upload = match self.upload.take() {
            Some(upload) => upload,
            None => self.start_upload()?,
        };
        let frames = upload.frames.as_ref().ok_or(G2gError::NotConfigured)?;
        if frames.send(frame).await.is_err() {
            // the queue closes early only when a request failed for good
            return upload.finish().await;
        }
        self.upload = Some(upload);
        Ok(())
    }
}

impl AsyncElement for HttpClientSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn set_instance_name(&mut self, name: String) {
        self.settings.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.settings.log_name.set_category(category);
    }

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if self.settings.location.is_none() {
            g2g_error!(self, "no location set");
            return Err(G2gError::NotConfigured);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let bytes = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    if !bytes.is_empty() {
                        self.queue(bytes.to_vec()).await?;
                    }
                }
                PipelinePacket::Eos => {
                    if let Some(upload) = self.upload.take() {
                        upload.finish().await?;
                    }
                }
                _ => {}
            }
            Ok(())
        })
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "HTTP client sink",
            "Sink/Network",
            "Sends the incoming byte stream to an HTTP server with PUT requests",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        HTTPCLIENTSINK_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let text = || value.as_str().map(str::to_string).ok_or(PropError::Type);
        let settings = &mut self.settings;
        match name {
            "location" => return self.set_location(&text()?),
            "user-id" => settings.user_id = Some(text()?).filter(|user| !user.is_empty()),
            "user-pw" => settings.user_pw = text()?,
            "user-agent" => settings.user_agent = text()?,
            "cookies" => {
                let cookies = text()?;
                validate_cookies(&cookies)?;
                settings.cookies = cookies;
            }
            "proxy" => settings.proxy = text()?,
            "proxy-id" => settings.proxy_id = text()?,
            "proxy-pw" => settings.proxy_pw = text()?,
            "automatic-redirect" => {
                settings.automatic_redirect = value.as_bool().ok_or(PropError::Type)?;
            }
            "retries" => {
                let retries = value.as_int().ok_or(PropError::Type)?;
                if !(RETRY_FOREVER..=MAX_RETRY_SETTING).contains(&retries) {
                    return Err(PropError::Value);
                }
                settings.retries = retries;
            }
            "retry-delay" => {
                let seconds = value.as_uint().ok_or(PropError::Type)?;
                if !(1..=MAX_RETRY_SETTING as u64).contains(&seconds) {
                    return Err(PropError::Value);
                }
                settings.retry_delay_s = seconds;
            }
            "timeout" => settings.timeout = timeout_property(&value)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let settings = &self.settings;
        let text = |value: &str| PropValue::Str(value.to_string());
        Some(match name {
            "location" => text(settings.location.as_ref().map_or("", Url::as_str)),
            "user-id" => text(settings.user_id.as_deref().unwrap_or_default()),
            "user-pw" => text(&settings.user_pw),
            "user-agent" => text(&settings.user_agent),
            "cookies" => text(&settings.cookies),
            "proxy" => text(&settings.proxy),
            "proxy-id" => text(&settings.proxy_id),
            "proxy-pw" => text(&settings.proxy_pw),
            "automatic-redirect" => PropValue::Bool(settings.automatic_redirect),
            "retries" => PropValue::Int(settings.retries),
            "retry-delay" => PropValue::Uint(settings.retry_delay_s),
            "timeout" => PropValue::Uint(settings.timeout.map_or(0, |limit| limit.as_secs())),
            _ => return None,
        })
    }
}

static HTTPCLIENTSINK_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "location",
        PropKind::Str,
        "http:// or https:// URL to send to",
    ),
    PropertySpec::new(
        "user-id",
        PropKind::Str,
        "user name for HTTP Basic or Digest authentication",
    ),
    PropertySpec::new(
        "user-pw",
        PropKind::Str,
        "password for HTTP Basic or Digest authentication",
    ),
    PropertySpec::new(
        "user-agent",
        PropKind::Str,
        "User-Agent header sent on every request",
    )
    .with_default(USER_AGENT),
    COOKIES_PROPERTY,
    PropertySpec::new(
        "proxy",
        PropKind::Str,
        "HTTP proxy URL, unset uses the one in the environment",
    ),
    PropertySpec::new(
        "proxy-id",
        PropKind::Str,
        "user name for proxy authentication",
    ),
    PropertySpec::new(
        "proxy-pw",
        PropKind::Str,
        "password for proxy authentication",
    ),
    PropertySpec::new(
        "automatic-redirect",
        PropKind::Bool,
        "send the request again to the URL a 3xx answer names",
    )
    .with_default("true"),
    PropertySpec::new(
        "retries",
        PropKind::Int,
        "times a failed request is sent again before the pipeline fails, -1 for ever",
    )
    .with_default("0")
    .with_range("-1", "2147483647"),
    PropertySpec::new(
        "retry-delay",
        PropKind::Uint,
        "seconds between retries, a longer Retry-After from the server wins",
    )
    .with_default("5")
    .with_range("1", "2147483647"),
    PropertySpec::new(
        "timeout",
        PropKind::Uint,
        "seconds the server can neither take data nor answer before the request fails (0 = no limit)",
    )
    .with_default("60")
    .with_range("0", "3600"),
];

impl PadTemplates for HttpClientSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink_any()])
    }
}
