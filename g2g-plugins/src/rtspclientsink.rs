// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::{poll_fn, Future};
use core::pin::Pin;
use core::task::Poll;
use core::time::Duration;

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use std::net::{IpAddr, SocketAddr};

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt, ReadBuf};
use tokio::net::{TcpStream, UdpSocket};
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

use g2g_core::log::{io_err, short_type_name, LogName, LogSource};
use g2g_core::metrics::{monotonic_ns, unix_time_ns};
use g2g_core::rtp::CaptureTimeExtensionIds;
use g2g_core::{
    g2g_info, g2g_warn, ntp_from_unix_nanos, Caps, CapsConstraint, ConfigureOutcome, Dim,
    ElementMetadata, G2gError, HardwareError, MultiInputElement, OutputSink, PipelinePacket,
    PropError, PropKind, PropValue, PropertySpec, Rate, VideoCodec,
};

use crate::annexb::au_is_keyframe;
use crate::firstsegment::FirstSegmentTimeline;
use crate::reconnect::{
    ReconnectPolicy, ReconnectState, DEFAULT_INITIAL_BACKOFF_MS, DEFAULT_MAX_BACKOFF_MS,
    PUBLISHER_RECONNECT_PROP, RECONNECT_BACKOFF_MAX_PROP, RECONNECT_BACKOFF_PROP,
};
use crate::rist::random_u32;
use crate::rtcp::{build_sdes_cname, SenderCounters};
use crate::rtpcapturetime::{
    get_capture_time_prop, set_capture_time_prop, ABS_CAPTURE_TIME_ID_PROPERTY, NTP_64_ID_PROPERTY,
};
use crate::rtpklv::rtp_timestamp_at_clock;
use crate::rtppay::DEFAULT_MAX_PAYLOAD;
use crate::rtpstream::{StreamCodec, StreamConfig, StreamPacketizer};
use crate::rtspclient::{
    keepalive_interval_s, record_transport_tcp, record_transport_udp, transports_from_flags,
    transports_to_flags, Credentials, LowerTransport, RtspClientError, RtspPublishRequests,
    RtspResponse, STATUS_OK, STATUS_UNAUTHORIZED,
};
use crate::rtspserver::{
    interleaved_frame, parse_interleaved_channels, parse_rtp_port, push_interleaved,
    INTERLEAVED_HEADER_LEN, INTERLEAVED_MARKER,
};
use crate::sdp::{capture_time_extmap, session_description, stream_control, SessionHeader};
use crate::servervalidation::{
    ServerValidation, TLS_CA_FILE_PROPERTY, TLS_VALIDATION_FLAGS_PROPERTY,
};
use crate::tlsstream::{tls_stream, DuplexStream};
use crate::USER_AGENT;

const DEFAULT_RTSP_PORT: u16 = 554;
const DEFAULT_RTSPS_PORT: u16 = 322;
const DEFAULT_TCP_TIMEOUT_US: u64 = 20_000_000;
const FIRST_DYNAMIC_PAYLOAD_TYPE: u8 = 96;
const LAST_DYNAMIC_PAYLOAD_TYPE: u8 = 127;
// frames held over all pads while the ANNOUNCE waits for every pad's first frame
const MAX_HELD_FRAMES: usize = 256;
const READ_BUF_LEN: usize = 8192;
// a response still incomplete at this size never completes
const MAX_PENDING: usize = 64 * 1024;
// as gst's `retry` default
const UDP_PORT_PAIR_ATTEMPTS: usize = 20;
// RFC 3550's nominal sender-report interval, the gst rtpsession default
const DEFAULT_REPORT_INTERVAL_MS: u64 = 5_000;
const MAX_REPORT_INTERVAL_MS: u64 = 60_000;
const NS_PER_MS: u64 = 1_000_000;
const NS_PER_SECOND: u64 = 1_000_000_000;
// gst's margin leaves nothing of a one-second timeout, and a zero interval sends keepalives back to back
const MIN_KEEPALIVE_INTERVAL_S: u64 = 1;

#[derive(Debug)]
enum PublishError {
    Rtsp(RtspClientError),
    Io(std::io::Error),
    InvalidLocation,
    TooManyStreams,
    NoUdpPortPair,
    NoTransports,
    UnencryptedUdp,
    TimedOut,
    Closed,
    AccessUnitTooLarge,
    TimestampOutsideNtpRange,
}

impl PublishError {
    // errors from the element's own settings or input repeat on every new session
    fn is_transient(&self) -> bool {
        !matches!(
            self,
            PublishError::InvalidLocation
                | PublishError::TooManyStreams
                | PublishError::NoTransports
                | PublishError::UnencryptedUdp
                | PublishError::AccessUnitTooLarge
                | PublishError::TimestampOutsideNtpRange
        )
    }
}

impl From<RtspClientError> for PublishError {
    fn from(e: RtspClientError) -> Self {
        PublishError::Rtsp(e)
    }
}

impl From<std::io::Error> for PublishError {
    fn from(e: std::io::Error) -> Self {
        PublishError::Io(e)
    }
}

impl core::fmt::Display for PublishError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            PublishError::Rtsp(e) => write!(f, "{e}"),
            PublishError::Io(e) => write!(f, "{e}"),
            PublishError::InvalidLocation => write!(f, "location is not an rtsp:// or rtsps:// URL"),
            PublishError::TooManyStreams => write!(
                f,
                "more streams than dynamic RTP payload types {FIRST_DYNAMIC_PAYLOAD_TYPE}..={LAST_DYNAMIC_PAYLOAD_TYPE}"
            ),
            PublishError::NoUdpPortPair => write!(
                f,
                "no adjacent even and odd UDP ports after {UDP_PORT_PAIR_ATTEMPTS} attempts"
            ),
            PublishError::NoTransports => write!(f, "protocols lists no transport"),
            PublishError::UnencryptedUdp => write!(
                f,
                "RTP over udp is not encrypted, an rtsps:// location needs protocols=tcp"
            ),
            PublishError::TimedOut => write!(f, "server did not answer within tcp-timeout"),
            PublishError::Closed => write!(f, "server closed the RTSP connection"),
            PublishError::AccessUnitTooLarge => {
                write!(f, "AAC access unit exceeds the 13-bit RTP AU size")
            }
            PublishError::TimestampOutsideNtpRange => {
                write!(f, "frame PTS maps outside the NTP timestamp range")
            }
        }
    }
}

async fn within<T, E>(
    limit: Option<Duration>,
    future: impl Future<Output = Result<T, E>>,
) -> Result<T, PublishError>
where
    PublishError: From<E>,
{
    match limit {
        Some(limit) => Ok(tokio::time::timeout(limit, future)
            .await
            .map_err(|_| PublishError::TimedOut)??),
        None => Ok(future.await?),
    }
}

fn require_ok(method: &str, response: &RtspResponse) -> Result<(), RtspClientError> {
    if response.status != STATUS_OK {
        return Err(RtspClientError::Refused {
            method: method.to_string(),
            status_line: response.status_line.clone(),
        });
    }
    Ok(())
}

struct ControlConnection {
    stream: Box<dyn DuplexStream>,
    local_ip: IpAddr,
    server_ip: IpAddr,
    requests: RtspPublishRequests,
    inbound: Vec<u8>,
    timeout: Option<Duration>,
}

impl core::fmt::Debug for ControlConnection {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ControlConnection")
            .field("server_ip", &self.server_ip)
            .finish_non_exhaustive()
    }
}

impl ControlConnection {
    async fn write(&mut self, bytes: &[u8]) -> Result<(), PublishError> {
        let stream = &mut self.stream;
        within(self.timeout, async {
            stream.write_all(bytes).await?;
            // rustls keeps the records a full socket did not take until the next flush
            stream.flush().await
        })
        .await
    }

    // one request and its response, resent once with credentials when the server asks for them
    async fn exchange(
        &mut self,
        method: &str,
        uri: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<RtspResponse, PublishError> {
        let response = self.round_trip(method, uri, headers, body).await?;
        if response.status != STATUS_UNAUTHORIZED {
            return Ok(response);
        }
        let client_nonce = format!("{:08x}{:08x}", random_u32(), random_u32());
        self.requests.answer_challenge(&response, client_nonce)?;
        self.round_trip(method, uri, headers, body).await
    }

    async fn round_trip(
        &mut self,
        method: &str,
        uri: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<RtspResponse, PublishError> {
        let request = self.requests.request(method, uri, headers, body);
        self.write(&request).await?;
        let mut response = self.read_response().await?;
        while self.requests.answers_earlier_request(&response) {
            response = self.read_response().await?;
        }
        self.requests.check_cseq(&response)?;
        Ok(response)
    }

    async fn read_response(&mut self) -> Result<RtspResponse, PublishError> {
        let mut buf = [0u8; READ_BUF_LEN];
        loop {
            if let Some(response) = self.take_response()? {
                return Ok(response);
            }
            let n = within(self.timeout, self.stream.read(&mut buf)).await?;
            if n == 0 {
                return Err(PublishError::Closed);
            }
            self.inbound.extend_from_slice(&buf[..n]);
            if self.inbound.len() > MAX_PENDING {
                return Err(RtspClientError::MalformedResponse.into());
            }
        }
    }

    // skips the RTCP the server interleaves on the connection, then takes one complete response
    fn take_response(&mut self) -> Result<Option<RtspResponse>, PublishError> {
        while self.inbound.first() == Some(&INTERLEAVED_MARKER) {
            let Some(frame) = interleaved_frame(&self.inbound) else {
                return Ok(None);
            };
            let consumed = frame.consumed;
            self.inbound.drain(..consumed);
        }
        let Some((response, consumed)) = RtspResponse::parse(&self.inbound)? else {
            return Ok(None);
        };
        self.inbound.drain(..consumed);
        Ok(Some(response))
    }

    // reads what arrived since the last frame without waiting, so the server's receiver reports never fill the socket
    async fn discard_inbound(&mut self) -> Result<(), PublishError> {
        let mut buf = [0u8; READ_BUF_LEN];
        loop {
            let arrived = poll_fn(|cx| {
                let mut buf = ReadBuf::new(&mut buf);
                Poll::Ready(match Pin::new(&mut self.stream).poll_read(cx, &mut buf) {
                    Poll::Ready(read) => Some(read.map(|()| buf.filled().len())),
                    Poll::Pending => None,
                })
            })
            .await
            .transpose()?;
            match arrived {
                Some(0) => return Err(PublishError::Closed),
                Some(n) => self.inbound.extend_from_slice(&buf[..n]),
                None => break,
            }
        }
        while self.take_response()?.is_some() {}
        if self.inbound.len() > MAX_PENDING {
            return Err(RtspClientError::MalformedResponse.into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
enum PacketKind {
    Rtp,
    Rtcp,
}

#[derive(Debug)]
enum MediaDestination {
    Interleaved {
        rtp_channel: u8,
        rtcp_channel: u8,
    },
    Udp {
        rtp_socket: UdpSocket,
        server_rtp: SocketAddr,
        rtcp_socket: UdpSocket,
        server_rtcp: SocketAddr,
    },
}

impl MediaDestination {
    async fn deliver(
        &self,
        control: &mut ControlConnection,
        kind: PacketKind,
        packets: &[Vec<u8>],
    ) -> Result<(), PublishError> {
        match self {
            MediaDestination::Interleaved {
                rtp_channel,
                rtcp_channel,
            } => {
                let channel = match kind {
                    PacketKind::Rtp => *rtp_channel,
                    PacketKind::Rtcp => *rtcp_channel,
                };
                let framed_len = packets
                    .iter()
                    .map(|packet| INTERLEAVED_HEADER_LEN + packet.len())
                    .sum();
                let mut framed = Vec::with_capacity(framed_len);
                for packet in packets {
                    push_interleaved(&mut framed, channel, packet);
                }
                control.write(&framed).await
            }
            MediaDestination::Udp {
                rtp_socket,
                server_rtp,
                rtcp_socket,
                server_rtcp,
            } => {
                let (socket, address) = match kind {
                    PacketKind::Rtp => (rtp_socket, server_rtp),
                    PacketKind::Rtcp => (rtcp_socket, server_rtcp),
                };
                for packet in packets {
                    socket.send_to(packet, *address).await?;
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug)]
struct SessionStream {
    packetizer: StreamPacketizer,
    capture_time_ids: CaptureTimeExtensionIds,
    ssrc: u32,
    clock_rate: u32,
    destination: MediaDestination,
    counters: SenderCounters,
    next_report_ns: u64,
    last_sent: Option<SentFrame>,
    // a republished session's video starts at a keyframe
    awaiting_keyframe: bool,
}

// the last frame a stream sent, whose timestamps a sender report pairs
#[derive(Debug, Clone, Copy)]
struct SentFrame {
    rtp_timestamp: u32,
    pts_ns: u64,
}

#[derive(Debug)]
struct Keepalive {
    method: &'static str,
    interval_ns: u64,
    last_request_ns: u64,
}

#[derive(Debug)]
struct PublishSession {
    control: ControlConnection,
    request_url: String,
    keepalive: Option<Keepalive>,
    streams: Vec<SessionStream>,
    cname: String,
    // the wall-clock time of PTS zero, so every stream's sender reports share one NTP mapping
    pts_zero_unix_ns: i64,
    report_interval_ns: u64,
}

impl PublishSession {
    async fn send(
        &mut self,
        input: usize,
        frame: &[u8],
        pts_ns: u64,
        capture_unix_ns: Option<i64>,
    ) -> Result<(), PublishError> {
        self.control.discard_inbound().await?;
        let stream = &mut self.streams[input];
        let rtp_timestamp = rtp_timestamp_at_clock(pts_ns, u64::from(stream.clock_rate));
        let capture_ntp = if stream.capture_time_ids.is_empty() {
            0
        } else {
            // an unstamped frame takes the wall-clock time its sender reports pair with its PTS
            let capture_unix_ns = capture_unix_ns
                .unwrap_or_else(|| self.pts_zero_unix_ns.saturating_add_unsigned(pts_ns));
            ntp_from_unix_nanos(capture_unix_ns).ok_or(PublishError::TimestampOutsideNtpRange)?
        };
        let packets = stream
            .packetizer
            .packetize(frame, rtp_timestamp, stream.capture_time_ids, capture_ntp)
            .ok_or(PublishError::AccessUnitTooLarge)?;
        for packet in &packets {
            stream.counters.count(packet);
        }
        stream
            .destination
            .deliver(&mut self.control, PacketKind::Rtp, &packets)
            .await?;
        stream.last_sent = Some(SentFrame {
            rtp_timestamp,
            pts_ns,
        });
        stream.awaiting_keyframe = false;
        self.report_if_due(input).await
    }

    async fn report_if_due(&mut self, index: usize) -> Result<(), PublishError> {
        let stream = &mut self.streams[index];
        let Some(sent) = stream.last_sent else {
            return Ok(());
        };
        let now = monotonic_ns();
        if now < stream.next_report_ns {
            return Ok(());
        }
        stream.next_report_ns = now.saturating_add(randomized_interval_ns(self.report_interval_ns));
        let ntp = ntp_from_unix_nanos(self.pts_zero_unix_ns.saturating_add_unsigned(sent.pts_ns))
            .ok_or(PublishError::TimestampOutsideNtpRange)?;
        let mut report = stream
            .counters
            .sender_report(stream.ssrc, ntp, sent.rtp_timestamp);
        report.extend(build_sdes_cname(stream.ssrc, &self.cname));
        stream
            .destination
            .deliver(&mut self.control, PacketKind::Rtcp, &[report])
            .await
    }

    async fn on_timer(&mut self) -> Result<(), PublishError> {
        self.control.discard_inbound().await?;
        self.keep_alive().await?;
        for index in 0..self.streams.len() {
            self.report_if_due(index).await?;
        }
        Ok(())
    }

    // capped at half the report interval, the soonest a frame sent meanwhile can make a report due
    fn next_timer_ns(&self) -> u64 {
        let keepalive = self
            .keepalive
            .as_ref()
            .map(|k| k.last_request_ns.saturating_add(k.interval_ns));
        let reports = self
            .streams
            .iter()
            .filter(|stream| stream.last_sent.is_some())
            .map(|stream| stream.next_report_ns);
        let cap = monotonic_ns().saturating_add(self.report_interval_ns / 2);
        keepalive.into_iter().chain(reports).fold(cap, u64::min)
    }

    // the answer is read and dropped with the server's RTCP, as gst does not wait for it either
    async fn keep_alive(&mut self) -> Result<(), PublishError> {
        let Some(keepalive) = &mut self.keepalive else {
            return Ok(());
        };
        let now = monotonic_ns();
        if now.saturating_sub(keepalive.last_request_ns) < keepalive.interval_ns {
            return Ok(());
        }
        keepalive.last_request_ns = now;
        let request = self
            .control
            .requests
            .request(keepalive.method, &self.request_url, &[], b"");
        self.control.write(&request).await
    }

    async fn teardown(&mut self) -> Result<(), PublishError> {
        let url = self.request_url.clone();
        match self.control.exchange("TEARDOWN", &url, &[], b"").await {
            Ok(response) => Ok(require_ok("TEARDOWN", &response)?),
            // servers that close the control connection have already ended the session
            Err(PublishError::Closed) => Ok(()),
            Err(PublishError::Io(error))
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::BrokenPipe
                        | std::io::ErrorKind::ConnectionReset
                        | std::io::ErrorKind::ConnectionAborted
                        // rustls reads a close without a close_notify as this
                        | std::io::ErrorKind::UnexpectedEof
                ) =>
            {
                Ok(())
            }
            Err(error) => Err(error),
        }
    }
}

#[derive(Debug)]
enum SessionLink {
    Up(Box<PublishSession>),
    // frames are dropped while the session task reconnects
    Reconnecting,
    // the reconnect attempts ran out, the next frame fails the element
    Failed(G2gError),
}

impl SessionLink {
    // only the session task takes the link down, and it runs the timers only while the link is up
    fn live_session(&mut self) -> &mut PublishSession {
        match self {
            SessionLink::Up(session) => session,
            SessionLink::Reconnecting | SessionLink::Failed(_) => {
                unreachable!("session timers run on a reconnecting link")
            }
        }
    }
}

// keepalives and sender reports run on a timer so a stalled upstream keeps the session
async fn keep_session(link: &Mutex<SessionLink>) -> PublishError {
    loop {
        let wake_ns = link.lock().await.live_session().next_timer_ns();
        let delay_ns = wake_ns.saturating_sub(monotonic_ns());
        tokio::time::sleep(Duration::from_nanos(delay_ns)).await;
        let mut link = link.lock().await;
        if let Err(error) = link.live_session().on_timer().await {
            *link = SessionLink::Reconnecting;
            return error;
        }
    }
}

// republishes a lost session without waiting for a frame
async fn run_session(
    link: Arc<Mutex<SessionLink>>,
    parameters: Arc<SessionParameters>,
    mut loss: Option<PublishError>,
) {
    loop {
        if let Some(error) = loss {
            let republished = parameters.republish(error).await;
            let mut link = link.lock().await;
            match republished {
                Ok(session) => *link = SessionLink::Up(Box::new(session)),
                Err(error) => {
                    *link = SessionLink::Failed(error);
                    return;
                }
            }
        }
        loss = Some(keep_session(&link).await);
    }
}

#[derive(Debug)]
struct LiveSession {
    link: Arc<Mutex<SessionLink>>,
    parameters: Arc<SessionParameters>,
    task: JoinHandle<()>,
}

impl LiveSession {
    fn start(session: PublishSession, parameters: Arc<SessionParameters>) -> Self {
        Self::spawn(SessionLink::Up(Box::new(session)), parameters, None)
    }

    fn reconnect(parameters: Arc<SessionParameters>, error: PublishError) -> Self {
        Self::spawn(SessionLink::Reconnecting, parameters, Some(error))
    }

    fn spawn(
        link: SessionLink,
        parameters: Arc<SessionParameters>,
        loss: Option<PublishError>,
    ) -> Self {
        let link = Arc::new(Mutex::new(link));
        let task = tokio::spawn(run_session(link.clone(), parameters.clone(), loss));
        Self {
            link,
            parameters,
            task,
        }
    }
}

impl Drop for LiveSession {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct PublishTarget {
    host: url::Host,
    port: u16,
    tls: bool,
    request_url: String,
    credentials: Option<Credentials>,
}

fn publish_target(location: &str) -> Result<PublishTarget, PublishError> {
    let mut url = url::Url::parse(location).map_err(|_| PublishError::InvalidLocation)?;
    let (tls, default_port) = match url.scheme() {
        "rtsp" => (false, DEFAULT_RTSP_PORT),
        "rtsps" => (true, DEFAULT_RTSPS_PORT),
        _ => return Err(PublishError::InvalidLocation),
    };
    let credentials = crate::rtspclient::take_location_credentials(&mut url)
        .map_err(|_| PublishError::InvalidLocation)?;
    let host = url.host().ok_or(PublishError::InvalidLocation)?.to_owned();
    Ok(PublishTarget {
        host,
        port: url.port().unwrap_or(default_port),
        tls,
        request_url: url.as_str().to_string(),
        credentials,
    })
}

fn stream_control_url(request_url: &str, stream_id: usize) -> String {
    // gst's rtspclientsink puts the control in the path, ahead of the location's query
    let (path, query) = match request_url.split_once('?') {
        Some((path, query)) => (path, Some(query)),
        None => (request_url, None),
    };
    let control_url = format!(
        "{}/{}",
        path.trim_end_matches('/'),
        stream_control(stream_id)
    );
    match query {
        Some(query) => format!("{control_url}?{query}"),
        None => control_url,
    }
}

fn payload_type(index: usize) -> Result<u8, PublishError> {
    u8::try_from(index)
        .ok()
        .and_then(|i| FIRST_DYNAMIC_PAYLOAD_TYPE.checked_add(i))
        .filter(|pt| *pt <= LAST_DYNAMIC_PAYLOAD_TYPE)
        .ok_or(PublishError::TooManyStreams)
}

// RFC 3550 §6.3.1 spreads each report over 0.5 to 1.5 times the nominal interval
fn randomized_interval_ns(nominal_ns: u64) -> u64 {
    let spread = (u128::from(nominal_ns) * u128::from(random_u32())) >> u32::BITS;
    nominal_ns / 2 + spread as u64
}

async fn bind_udp_port_pair(local_ip: IpAddr) -> Result<(UdpSocket, UdpSocket), PublishError> {
    for _ in 0..UDP_PORT_PAIR_ATTEMPTS {
        let rtp_socket = UdpSocket::bind((local_ip, 0)).await?;
        let port = rtp_socket.local_addr()?.port();
        // RTP takes the even port of the pair (RFC 3550 §11)
        if port % 2 != 0 {
            continue;
        }
        if let Ok(rtcp_socket) = UdpSocket::bind((local_ip, port + 1)).await {
            return Ok((rtp_socket, rtcp_socket));
        }
    }
    Err(PublishError::NoUdpPortPair)
}

async fn setup_stream(
    control: &mut ControlConnection,
    control_url: &str,
    index: usize,
    transport: LowerTransport,
) -> Result<MediaDestination, PublishError> {
    match transport {
        LowerTransport::Tcp => {
            // payload_type has bounded the index, so the channel pair fits a u8
            let requested_channel = (index * 2) as u8;
            let transport_header = record_transport_tcp(requested_channel);
            let response = control
                .exchange(
                    "SETUP",
                    control_url,
                    &[("Transport", &transport_header)],
                    b"",
                )
                .await?;
            require_ok("SETUP", &response)?;
            control.requests.accept_session(&response)?;
            let (rtp_channel, rtcp_channel) = response
                .transport
                .as_deref()
                .and_then(parse_interleaved_channels)
                .ok_or(RtspClientError::MissingTransport)?;
            Ok(MediaDestination::Interleaved {
                rtp_channel,
                rtcp_channel,
            })
        }
        LowerTransport::Udp => {
            let (rtp_socket, rtcp_socket) = bind_udp_port_pair(control.local_ip).await?;
            let transport_header = record_transport_udp(rtp_socket.local_addr()?.port());
            let response = control
                .exchange(
                    "SETUP",
                    control_url,
                    &[("Transport", &transport_header)],
                    b"",
                )
                .await?;
            require_ok("SETUP", &response)?;
            control.requests.accept_session(&response)?;
            let server_port = response
                .transport
                .as_deref()
                .and_then(|t| parse_rtp_port(t, "server_port="))
                .ok_or(RtspClientError::MissingTransport)?;
            let server_rtcp_port = server_port
                .checked_add(1)
                .ok_or(RtspClientError::MissingTransport)?;
            let server_ip = control.server_ip;
            Ok(MediaDestination::Udp {
                rtp_socket,
                server_rtp: SocketAddr::new(server_ip, server_port),
                rtcp_socket,
                server_rtcp: SocketAddr::new(server_ip, server_rtcp_port),
            })
        }
    }
}

#[derive(Debug, Default)]
struct Pad {
    codec: Option<StreamCodec>,
    config: Option<StreamConfig>,
    timeline: FirstSegmentTimeline,
    ended: bool,
}

#[derive(Debug)]
enum PublishState {
    // frames wait here until every pad has described its stream
    Holding(Vec<HeldFrame>),
    Live(LiveSession),
}

#[derive(Debug)]
struct HeldFrame {
    input: usize,
    pts_ns: u64,
    capture_unix_ns: Option<i64>,
    data: Vec<u8>,
}

#[derive(Debug, Clone)]
struct PublishSettings {
    location: String,
    transports: Vec<LowerTransport>,
    user_id: Option<String>,
    user_pw: String,
    user_agent: String,
    tcp_timeout_us: u64,
    keep_alive: bool,
    report_interval_ms: u64,
    reconnect: ReconnectPolicy,
    capture_time_ids: CaptureTimeExtensionIds,
    server_validation: ServerValidation,
    log_name: LogName,
}

impl LogSource for PublishSettings {
    fn log_category(&self) -> &'static str {
        short_type_name::<RtspClientSink>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

#[derive(Debug)]
pub struct RtspClientSink {
    settings: PublishSettings,
    pads: Vec<Pad>,
    state: PublishState,
}

impl LogSource for RtspClientSink {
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

static RTSP_CLIENT_SINK_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "location",
        PropKind::Str,
        "rtsp:// or rtsps:// URL to publish to (ANNOUNCE / RECORD)",
    ),
    PropertySpec::new(
        "protocols",
        PropKind::Flags,
        "lower transports to request at SETUP, tried in the order written",
    )
    .with_enum_values("udp | tcp")
    .with_default("tcp"),
    PropertySpec::new("user-id", PropKind::Str, "RTSP auth username"),
    PropertySpec::new("user-pw", PropKind::Str, "RTSP auth password"),
    PropertySpec::new(
        "user-agent",
        PropKind::Str,
        "User-Agent header sent on every request",
    )
    .with_default(USER_AGENT),
    PropertySpec::new(
        "tcp-timeout",
        PropKind::Uint,
        "fail when the server does not answer or accept data within this many microseconds (0 = never)",
    )
    .with_default("20000000"),
    PropertySpec::new(
        "do-rtsp-keep-alive",
        PropKind::Bool,
        "send GET_PARAMETER, or OPTIONS when the server lacks it, ahead of the session timeout",
    )
    .with_default("true"),
    PropertySpec::new(
        "rtcp-sr-interval",
        PropKind::Uint,
        "nominal RTCP sender-report interval in milliseconds, randomized per RFC 3550",
    )
    .with_default("5000")
    .with_range("1", "60000"),
    TLS_CA_FILE_PROPERTY,
    TLS_VALIDATION_FLAGS_PROPERTY,
    PUBLISHER_RECONNECT_PROP,
    RECONNECT_BACKOFF_PROP,
    RECONNECT_BACKOFF_MAX_PROP,
    ABS_CAPTURE_TIME_ID_PROPERTY,
    NTP_64_ID_PROPERTY,
];

impl PublishSettings {
    fn tcp_timeout(&self) -> Option<Duration> {
        (self.tcp_timeout_us > 0).then(|| Duration::from_micros(self.tcp_timeout_us))
    }

    fn publish_failed(&self, error: PublishError) -> G2gError {
        g2g_warn!(self, "publishing to {} failed: {error}", self.location);
        match error {
            PublishError::Io(e) => io_err(e),
            PublishError::TimedOut => G2gError::Timeout,
            _ => G2gError::Hardware(HardwareError::Other),
        }
    }

    fn retries(&self, error: &PublishError) -> bool {
        error.is_transient() && self.reconnect.max_attempts > 0
    }

    // a refused SETUP moves on to the next transport `protocols` lists
    async fn setup_with_fallback(
        &self,
        control: &mut ControlConnection,
        control_url: &str,
        index: usize,
        candidates: &[LowerTransport],
    ) -> Result<(MediaDestination, LowerTransport), PublishError> {
        for (attempt, transport) in candidates.iter().enumerate() {
            match setup_stream(control, control_url, index, *transport).await {
                Ok(destination) => return Ok((destination, *transport)),
                Err(PublishError::Rtsp(RtspClientError::Refused { status_line, .. }))
                    if attempt + 1 < candidates.len() =>
                {
                    g2g_warn!(
                        self,
                        "SETUP over {} refused: {status_line}",
                        transport.nick()
                    );
                }
                Err(e) => return Err(e),
            }
        }
        Err(PublishError::NoTransports)
    }
}

// what every session of one publish is opened from
#[derive(Debug)]
struct SessionParameters {
    settings: PublishSettings,
    configs: Vec<StreamConfig>,
    pts_zero_unix_ns: i64,
}

impl SessionParameters {
    async fn open(&self) -> Result<PublishSession, PublishError> {
        let settings = &self.settings;
        let target = publish_target(&settings.location)?;
        let timeout = settings.tcp_timeout();
        if target.tls && settings.transports.contains(&LowerTransport::Udp) {
            return Err(PublishError::UnencryptedUdp);
        }
        let tcp = within(timeout, async {
            match &target.host {
                url::Host::Domain(domain) => {
                    TcpStream::connect((domain.as_str(), target.port)).await
                }
                url::Host::Ipv4(address) => TcpStream::connect((*address, target.port)).await,
                url::Host::Ipv6(address) => TcpStream::connect((*address, target.port)).await,
            }
        })
        .await?;
        let local_ip = tcp.local_addr()?.ip();
        let server_ip = tcp.peer_addr()?.ip();
        let stream: Box<dyn DuplexStream> = if target.tls {
            let config = settings.server_validation.client_config()?;
            Box::new(within(timeout, tls_stream(tcp, &target.host, config)).await?)
        } else {
            Box::new(tcp)
        };
        // user-id and user-pw win over the location's own credentials, as in gst's rtspsrc
        let credentials = settings
            .user_id
            .clone()
            .map(|user| Credentials {
                user,
                password: settings.user_pw.clone(),
            })
            .or(target.credentials);
        let mut control = ControlConnection {
            stream,
            local_ip,
            server_ip,
            requests: RtspPublishRequests::new(settings.user_agent.clone(), credentials),
            inbound: Vec::new(),
            timeout,
        };
        let url = target.request_url;

        let options = control.exchange("OPTIONS", &url, &[], b"").await?;
        require_ok("OPTIONS", &options)?;

        let payload_types = (0..self.configs.len())
            .map(payload_type)
            .collect::<Result<Vec<u8>, _>>()?;
        let sections: Vec<String> = self
            .configs
            .iter()
            .zip(&payload_types)
            .enumerate()
            .map(|(i, (config, pt))| {
                let capture_time_ids = config.capture_time_ids(settings.capture_time_ids);
                config.media_section(*pt, i) + capture_time_extmap(&capture_time_ids).as_str()
            })
            .collect();
        let sdp = session_description(&SessionHeader::UNSPECIFIED, &sections);
        let announce = control
            .exchange(
                "ANNOUNCE",
                &url,
                &[("Content-Type", "application/sdp")],
                sdp.as_bytes(),
            )
            .await?;
        require_ok("ANNOUNCE", &announce)?;

        let mut chosen: Option<LowerTransport> = None;
        let mut streams = Vec::with_capacity(self.configs.len());
        for (i, (config, pt)) in self.configs.iter().zip(&payload_types).enumerate() {
            let control_url = stream_control_url(&url, i);
            // the first stream settles the transport the rest of the session uses
            let candidates = match chosen {
                Some(transport) => Vec::from([transport]),
                None => settings.transports.clone(),
            };
            let (destination, transport) = settings
                .setup_with_fallback(&mut control, &control_url, i, &candidates)
                .await?;
            chosen = Some(transport);
            let ssrc = random_u32();
            streams.push(SessionStream {
                packetizer: config.packetizer(*pt, ssrc, DEFAULT_MAX_PAYLOAD),
                capture_time_ids: config.capture_time_ids(settings.capture_time_ids),
                ssrc,
                clock_rate: config.clock_rate(),
                destination,
                counters: SenderCounters::default(),
                next_report_ns: 0,
                last_sent: None,
                awaiting_keyframe: false,
            });
        }

        let record = control
            .exchange("RECORD", &url, &[("Range", "npt=0.000-")], b"")
            .await?;
        require_ok("RECORD", &record)?;
        let keepalive_method = if options.allows("GET_PARAMETER") {
            "GET_PARAMETER"
        } else {
            "OPTIONS"
        };
        let keepalive = settings.keep_alive.then(|| Keepalive {
            method: keepalive_method,
            interval_ns: keepalive_interval_s(control.requests.session_timeout_s())
                .max(MIN_KEEPALIVE_INTERVAL_S)
                .saturating_mul(NS_PER_SECOND),
            last_request_ns: monotonic_ns(),
        });
        Ok(PublishSession {
            control,
            request_url: url,
            keepalive,
            streams,
            cname: format!("g2g-{:08x}", random_u32()),
            pts_zero_unix_ns: self.pts_zero_unix_ns,
            report_interval_ns: settings.report_interval_ms * NS_PER_MS,
        })
    }

    // the budget of `reconnect` attempts starts again with each loss
    async fn republish(&self, mut error: PublishError) -> Result<PublishSession, G2gError> {
        let settings = &self.settings;
        let mut retry = ReconnectState::new(&settings.reconnect);
        loop {
            let delay_ms = retry
                .next_delay_ms(&settings.reconnect)
                .filter(|_| error.is_transient());
            let Some(delay_ms) = delay_ms else {
                return Err(settings.publish_failed(error));
            };
            g2g_warn!(
                settings,
                "publishing to {} failed: {error}, reconnect {}/{} in {delay_ms} ms",
                settings.location,
                retry.attempt,
                settings.reconnect.max_attempts
            );
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
            match self.open().await {
                Ok(mut session) => {
                    g2g_info!(
                        settings,
                        "republishing to {} after {} attempts",
                        settings.location,
                        retry.attempt
                    );
                    for stream in &mut session.streams {
                        stream.awaiting_keyframe = true;
                    }
                    return Ok(session);
                }
                Err(e) => error = e,
            }
        }
    }
}

impl RtspClientSink {
    pub fn new(inputs: usize, location: impl Into<String>) -> Self {
        Self {
            settings: PublishSettings {
                location: location.into(),
                transports: Vec::from([LowerTransport::Tcp]),
                user_id: None,
                user_pw: String::new(),
                user_agent: USER_AGENT.to_string(),
                tcp_timeout_us: DEFAULT_TCP_TIMEOUT_US,
                keep_alive: true,
                report_interval_ms: DEFAULT_REPORT_INTERVAL_MS,
                reconnect: ReconnectPolicy {
                    max_attempts: 0,
                    initial_backoff_ms: DEFAULT_INITIAL_BACKOFF_MS,
                    max_backoff_ms: DEFAULT_MAX_BACKOFF_MS,
                },
                capture_time_ids: CaptureTimeExtensionIds::default(),
                server_validation: ServerValidation::default(),
                log_name: LogName::new(),
            },
            pads: (0..inputs).map(|_| Pad::default()).collect(),
            state: PublishState::Holding(Vec::new()),
        }
    }

    pub fn with_protocols(mut self, transports: Vec<LowerTransport>) -> Self {
        self.settings.transports = transports;
        self
    }

    pub fn with_credentials(
        mut self,
        user_id: impl Into<String>,
        user_pw: impl Into<String>,
    ) -> Self {
        self.settings.user_id = Some(user_id.into());
        self.settings.user_pw = user_pw.into();
        self
    }

    async fn on_frame(
        &mut self,
        input: usize,
        frame: &[u8],
        pts_ns: u64,
        capture_unix_ns: Option<i64>,
    ) -> Result<(), G2gError> {
        let pad = self.pads.get(input).ok_or(G2gError::NotConfigured)?;
        let codec = pad.codec.ok_or(G2gError::NotConfigured)?;
        if pad.config.is_none() {
            let category = short_type_name::<RtspClientSink>();
            let config =
                StreamConfig::from_first_frame(codec, frame, category).inspect_err(|_| {
                    g2g_warn!(
                        self,
                        "pad {input}: first frame does not describe its stream"
                    );
                })?;
            self.pads[input].config = Some(config);
        }
        if self.pads[input]
            .config
            .as_ref()
            .is_some_and(|c| c.is_config_frame(frame))
        {
            return Ok(());
        }
        let PublishState::Holding(held) = &mut self.state else {
            return self.publish(input, frame, pts_ns, capture_unix_ns).await;
        };
        held.push(HeldFrame {
            input,
            pts_ns,
            capture_unix_ns,
            data: frame.to_vec(),
        });
        if let Some(waiting) = self.pads.iter().position(|pad| pad.config.is_none()) {
            if held.len() > MAX_HELD_FRAMES {
                g2g_warn!(
                    self,
                    "pad {waiting} sent no frame within {MAX_HELD_FRAMES} frames of the others"
                );
                return Err(G2gError::NotConfigured);
            }
            return Ok(());
        }
        let mut held = core::mem::take(held);
        held.sort_by_key(|frame| frame.pts_ns);
        let parameters = Arc::new(SessionParameters {
            settings: self.settings.clone(),
            configs: self.stream_configs(),
            pts_zero_unix_ns: unix_time_ns().saturating_sub_unsigned(held[0].pts_ns),
        });
        match parameters.open().await {
            Ok(session) => self.state = PublishState::Live(LiveSession::start(session, parameters)),
            Err(e) => return self.lose_session(parameters, e),
        }
        for frame in held {
            self.publish(
                frame.input,
                &frame.data,
                frame.pts_ns,
                frame.capture_unix_ns,
            )
            .await?;
        }
        Ok(())
    }

    fn stream_configs(&self) -> Vec<StreamConfig> {
        self.pads
            .iter()
            .filter_map(|pad| pad.config.clone())
            .collect()
    }

    async fn publish(
        &mut self,
        input: usize,
        frame: &[u8],
        pts_ns: u64,
        capture_unix_ns: Option<i64>,
    ) -> Result<(), G2gError> {
        let video_codec = self.pads[input]
            .config
            .as_ref()
            .and_then(StreamConfig::video_codec);
        let opens_stream = video_codec.is_none_or(|codec| au_is_keyframe(codec, frame));
        let PublishState::Live(live) = &mut self.state else {
            return Ok(());
        };
        let mut link = live.link.lock().await;
        let session = match &mut *link {
            SessionLink::Up(session) => session,
            SessionLink::Reconnecting => return Ok(()),
            SessionLink::Failed(error) => {
                let error = error.clone();
                drop(link);
                self.state = PublishState::Holding(Vec::new());
                return Err(error);
            }
        };
        if session.streams[input].awaiting_keyframe && !opens_stream {
            return Ok(());
        }
        let Err(error) = session.send(input, frame, pts_ns, capture_unix_ns).await else {
            return Ok(());
        };
        // aborted under the lock, before the old task can run on the dead session
        live.task.abort();
        drop(link);
        let parameters = live.parameters.clone();
        self.lose_session(parameters, error)
    }

    // errors only when the policy has no attempt left for this loss
    fn lose_session(
        &mut self,
        parameters: Arc<SessionParameters>,
        error: PublishError,
    ) -> Result<(), G2gError> {
        if !parameters.settings.retries(&error) {
            self.state = PublishState::Holding(Vec::new());
            return Err(parameters.settings.publish_failed(error));
        }
        self.state = PublishState::Live(LiveSession::reconnect(parameters, error));
        Ok(())
    }

    async fn on_eos(&mut self, input: usize) -> Result<(), G2gError> {
        let pad = self.pads.get_mut(input).ok_or(G2gError::NotConfigured)?;
        pad.ended = true;
        if matches!(self.state, PublishState::Holding(_)) && pad.config.is_none() {
            g2g_warn!(
                self,
                "pad {input} ended before its first frame, nothing was published"
            );
            return Err(G2gError::NotConfigured);
        }
        if !self.pads.iter().all(|pad| pad.ended) {
            return Ok(());
        }
        let PublishState::Live(live) = &mut self.state else {
            return Ok(());
        };
        live.task.abort();
        let result = match &mut *live.link.lock().await {
            SessionLink::Up(session) => session
                .teardown()
                .await
                .map_err(|e| live.parameters.settings.publish_failed(e)),
            SessionLink::Reconnecting => Ok(()),
            SessionLink::Failed(error) => Err(error.clone()),
        };
        self.state = PublishState::Holding(Vec::new());
        result
    }
}

fn h264_any() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H264,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
        alignment: g2g_core::BitstreamAlignment::Unspecified,
    }
}

impl MultiInputElement for RtspClientSink {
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

    fn input_count(&self) -> usize {
        self.pads.len()
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        StreamCodec::from_caps(upstream_caps).ok_or(G2gError::CapsMismatch)?;
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        let codec = StreamCodec::from_caps(absolute_caps).ok_or(G2gError::CapsMismatch)?;
        self.pads
            .get_mut(input)
            .ok_or(G2gError::NotConfigured)?
            .codec = Some(codec);
        Ok(ConfigureOutcome::Accepted)
    }

    // terminal: the server is the destination, so this placeholder is never consulted
    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(h264_any())
    }

    fn is_terminal(&self) -> bool {
        true
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "RTSP RECORD client",
            "Sink/Network",
            "Publishes H.264 / H.265 video and AAC / Opus audio to an RTSP server with ANNOUNCE and RECORD",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(mut frame) => {
                    if let Some(pad) = self.pads.get_mut(input) {
                        pad.timeline.move_to_first_segment(&mut frame.timing);
                    }
                    let data = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    let Some(pts_ns) = frame.timing.pts() else {
                        g2g_warn!(self, "pad {input}: frame has no PTS for its RTP timestamp");
                        return Err(G2gError::CapsMismatch);
                    };
                    #[cfg(feature = "metadata")]
                    let capture_unix_ns = frame
                        .meta
                        .get::<g2g_core::WallClockMeta>()
                        .map(|wall_clock| wall_clock.unix_nanos);
                    #[cfg(not(feature = "metadata"))]
                    let capture_unix_ns = None;
                    self.on_frame(input, data, pts_ns, capture_unix_ns).await
                }
                PipelinePacket::Segment(segment) => {
                    if let Some(pad) = self.pads.get_mut(input) {
                        pad.timeline.note_segment(segment);
                    }
                    Ok(())
                }
                PipelinePacket::Eos => self.on_eos(input).await,
                _ => Ok(()),
            }
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        RTSP_CLIENT_SINK_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(result) =
            set_capture_time_prop(&mut self.settings.capture_time_ids, name, &value)
        {
            return result;
        }
        if let Some(result) = self.settings.reconnect.set_property(name, &value) {
            return result;
        }
        if let Some(result) = self.settings.server_validation.set_property(name, &value) {
            return result;
        }
        let text = || value.as_str().map(str::to_string).ok_or(PropError::Type);
        match name {
            "location" => self.settings.location = text()?,
            "protocols" => self.settings.transports = transports_from_flags(&value)?,
            "user-id" => self.settings.user_id = Some(text()?).filter(|id| !id.is_empty()),
            "user-pw" => self.settings.user_pw = text()?,
            "user-agent" => self.settings.user_agent = text()?,
            "tcp-timeout" => {
                self.settings.tcp_timeout_us = value.as_uint().ok_or(PropError::Type)?
            }
            "do-rtsp-keep-alive" => {
                self.settings.keep_alive = value.as_bool().ok_or(PropError::Type)?
            }
            "rtcp-sr-interval" => {
                let ms = value.as_uint().ok_or(PropError::Type)?;
                if !(1..=MAX_REPORT_INTERVAL_MS).contains(&ms) {
                    return Err(PropError::Value);
                }
                self.settings.report_interval_ms = ms;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some(value) = get_capture_time_prop(&self.settings.capture_time_ids, name) {
            return Some(value);
        }
        if let Some(value) = self.settings.reconnect.get_property(name) {
            return Some(value);
        }
        if let Some(value) = self.settings.server_validation.get_property(name) {
            return Some(value);
        }
        let text = |s: &str| Some(PropValue::Str(s.to_string()));
        match name {
            "location" => text(&self.settings.location),
            "protocols" => Some(transports_to_flags(&self.settings.transports)),
            "user-id" => text(self.settings.user_id.as_deref().unwrap_or("")),
            "user-pw" => text(&self.settings.user_pw),
            "user-agent" => text(&self.settings.user_agent),
            "tcp-timeout" => Some(PropValue::Uint(self.settings.tcp_timeout_us)),
            "do-rtsp-keep-alive" => Some(PropValue::Bool(self.settings.keep_alive)),
            "rtcp-sr-interval" => Some(PropValue::Uint(self.settings.report_interval_ms)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_control_goes_ahead_of_the_query() {
        assert_eq!(
            stream_control_url("rtsp://host/live?token=x", 0),
            "rtsp://host/live/streamid=0?token=x"
        );
        assert_eq!(
            stream_control_url("rtsp://host/live/", 1),
            "rtsp://host/live/streamid=1"
        );
    }
}
