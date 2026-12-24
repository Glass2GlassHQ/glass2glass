// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared receive-side core for the distributed-graph source elements.
//!
//! [`RemoteSrc`](crate::remotesrc) (TCP), [`RemoteWsSrc`](crate::remotewssrc)
//! (WebSocket) and [`RemoteWtSrc`](crate::remotewtsrc) (WebTransport) are the same
//! element: a server that listens, accepts one client, discovers the media type
//! from the stream's leading `CapsChanged` ([`g2g_core::wire`]), then re-emits
//! that packet and every subsequent one until the sender's `Eos` (or a clean
//! close). With `keep_listening` a client that drops without `Eos` is replaced
//! instead of ending the stream. They differ only in the transport primitive: what
//! a listening socket is, how a client is accepted (plus any handshake), and how
//! one packet is read.
//!
//! `RemoteSource<T>` holds the shared machinery; a [`PacketTransport`] supplies the
//! transport-specific `listen` / `accept` / `recv` plus the element's identity.
//! `RemoteSrc` / `RemoteWsSrc` / `RemoteWtSrc` are type aliases over it.

use core::future::{poll_fn, Future};
use core::pin::{pin, Pin};
use core::task::Poll;

use alloc::boxed::Box;
use alloc::collections::VecDeque;

use std::net::{SocketAddr, TcpListener as StdTcpListener};
use std::time::Duration;

use g2g_core::clock::ClockSync;
use g2g_core::g2g_warn;
use g2g_core::log::Target;
use g2g_core::query::LatencyReport;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError, NetworkFailure,
    OutputSink, PipelinePacket, PropError, PropValue, PropertySpec, PushOutcome, Reconfigure,
};

use crate::arrivalstamp::SenderTimelineShift;
use crate::filesink::io_err;
use crate::packetclient::TransportFuture;
use crate::remotetls::{HANDSHAKE_TIMEOUT, LOG_CATEGORY};

/// Transport-specific hooks for [`RemoteSource`]. Implemented by `TcpTransport`,
/// `WsTransport` and `WtTransport`.
pub trait PacketTransport: Default + Send + Sync + 'static {
    /// The live client connection this transport accepts and reads from.
    type Conn: Send;
    /// The bound listening socket a client is accepted on (a TCP listener, a QUIC
    /// endpoint, ...).
    type Listener: Send;
    /// `ElementMetadata` long name.
    const NAME: &'static str;
    /// `ElementMetadata` description.
    const DESCRIPTION: &'static str;
    /// The element's runtime property specs (`address` / `port` / `keep-listening`
    /// plus any transport-specific knob; the `port` help text names the transport,
    /// so it varies).
    const PROPERTIES: &'static [PropertySpec];

    /// Bind the listening socket on `bind`. `adopt` is an already-bound TCP
    /// listener from [`RemoteSource::from_listener`], which only the TCP-based
    /// transports can take (that constructor is constrained to them).
    fn listen(
        &mut self,
        bind: SocketAddr,
        adopt: Option<StdTcpListener>,
    ) -> TransportFuture<'_, Self::Listener>;
    /// The address the listener actually bound (a `bind` of port 0 resolves to an
    /// ephemeral one only once listening).
    fn listen_addr(listener: &Self::Listener) -> Option<SocketAddr>;
    /// Accept one client on `listener`, perform any handshake, read the leading
    /// `CapsChanged`, and return the live connection plus the discovered caps. A
    /// listening transport drops a client that fails on the way there and goes on.
    fn accept<'a>(
        &'a self,
        listener: &'a mut Self::Listener,
    ) -> TransportFuture<'a, (Self::Conn, Caps)>;
    fn dials(&self) -> bool {
        false
    }
    /// Read the next decoded packet, or `Ok(None)` on a clean close at a message
    /// boundary (the stream's natural end).
    fn recv(conn: &mut Self::Conn) -> TransportFuture<'_, Option<PipelinePacket>>;
    /// Ask the sender for a keyframe. Only the QUIC carrier has a channel back
    /// to the sender, the others have nothing to send it on.
    fn request_keyframe(_conn: &mut Self::Conn) -> TransportFuture<'_, ()> {
        Box::pin(async { Ok(()) })
    }

    fn latency(_conn: &Self::Conn) -> LatencyReport {
        LatencyReport::live(0, None)
    }

    fn stop_receiving(_conn: &mut Self::Conn) -> TransportFuture<'_, ()> {
        Box::pin(async { Ok(()) })
    }

    // what the source adds to the sender's timestamps, computed once, when the first frame arrives
    fn timeline_offset_ns(&self, first_frame_offset_ns: i128) -> i128 {
        first_frame_offset_ns
    }

    fn stream_ended(&self) {}

    /// Handle the transport-specific half of `set_property`; `None` if `name` is
    /// not one of this transport's knobs (the caller's `match` falls through).
    fn set_transport_prop(
        &mut self,
        _name: &str,
        _value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        None
    }
    /// Handle the transport-specific half of `get_property`.
    fn get_transport_prop(&self, _name: &str) -> Option<PropValue> {
        None
    }
}

pub(crate) const CLIENTS_OPENING_AT_ONCE: usize = 16;

pub(crate) async fn first_to_open<Client, Accepting, Opening, Opened>(
    at_once: usize,
    accept: impl Fn() -> Accepting,
    open: impl Fn(Client) -> Opening,
) -> Result<Opened, G2gError>
where
    Accepting: Future<Output = Result<(Client, SocketAddr), G2gError>>,
    Opening: Future<Output = Result<Opened, G2gError>>,
{
    enum Step<Client, Opened> {
        Accepted(Result<(Client, SocketAddr), G2gError>),
        Opened(usize, Result<Opened, G2gError>),
    }
    struct OpeningClient<Opening> {
        peer: SocketAddr,
        replaceable_at: tokio::time::Instant,
        opening: Pin<Box<Opening>>,
    }
    let mut clients: VecDeque<OpeningClient<Opening>> = VecDeque::new();
    loop {
        let full = clients.len() >= at_once;
        let room_at = clients.front().map(|oldest| oldest.replaceable_at);
        let step = {
            let mut accepting = pin!(async {
                // remotesink connects when it is configured, long before its first packet, so silence alone drops no client
                if let Some(room_at) = room_at.filter(|_| full) {
                    tokio::time::sleep_until(room_at).await;
                }
                accept().await
            });
            poll_fn(|cx| {
                for (index, client) in clients.iter_mut().enumerate() {
                    if let Poll::Ready(opened) = client.opening.as_mut().poll(cx) {
                        return Poll::Ready(Step::Opened(index, opened));
                    }
                }
                accepting.as_mut().poll(cx).map(Step::Accepted)
            })
            .await
        };
        match step {
            Step::Opened(_, Ok(opened)) => return Ok(opened),
            // a sender of another g2g release fails the same way each time it connects
            Step::Opened(_, Err(e @ G2gError::Network(NetworkFailure::WireVersion))) => {
                return Err(e)
            }
            Step::Opened(index, Err(e)) => {
                let failed = clients.remove(index).expect("the client just polled");
                g2g_warn!(
                    Target::category(LOG_CATEGORY),
                    "dropped {}, which failed before the stream started: {e:?}",
                    failed.peer
                );
            }
            Step::Accepted(accepted) => {
                let (client, peer) = accepted?;
                if full {
                    let silent = clients
                        .pop_front()
                        .expect("a full queue has an oldest client");
                    g2g_warn!(
                        Target::category(LOG_CATEGORY),
                        "dropped {}, which sent nothing, for {peer}",
                        silent.peer
                    );
                }
                clients.push_back(OpeningClient {
                    peer,
                    replaceable_at: tokio::time::Instant::now() + HANDSHAKE_TIMEOUT,
                    opening: Box::pin(open(client)),
                });
            }
        }
    }
}

/// Promote a std TCP listener (pre-bound by [`RemoteSource::from_listener`], or
/// freshly bound on `bind`) to the tokio one the TCP-based transports accept on.
#[cfg(any(feature = "remote", feature = "remote-ws"))]
pub(crate) async fn listen_tcp(
    bind: SocketAddr,
    adopt: Option<StdTcpListener>,
) -> Result<tokio::net::TcpListener, G2gError> {
    match adopt {
        Some(l) => {
            l.set_nonblocking(true).map_err(io_err)?;
            tokio::net::TcpListener::from_std(l).map_err(io_err)
        }
        None => tokio::net::TcpListener::bind(bind).await.map_err(io_err),
    }
}

/// Distributed-graph source generic over a [`PacketTransport`]. See module docs.
pub struct RemoteSource<T: PacketTransport> {
    bind: SocketAddr,
    transport: T,
    /// A pre-bound listener (so a test can pick an ephemeral port before the
    /// sender connects); otherwise caps discovery binds `bind`.
    std_listener: Option<StdTcpListener>,
    /// The bound listener, kept alive after the first accept so a dropped client
    /// can be replaced (`keep_listening`).
    listener: Option<T::Listener>,
    /// The accepted client connection, established during caps discovery.
    conn: Option<T::Conn>,
    /// Caps read from the first wire packet; memoized so a repeated
    /// `intercept_caps` / `caps_constraint` does not accept a second connection.
    discovered: Option<Caps>,
    configured: bool,
    frame_limit: u64,
    /// When set, a client that drops without a clean `Eos` is not the end of the
    /// stream: the source waits for a replacement client (which re-sends its
    /// leading caps) and continues. Only an explicit `Eos` (or `frame_limit`) ends
    /// it.
    keep_listening: bool,
    clock_sync: Option<ClockSync>,
}

impl<T: PacketTransport> core::fmt::Debug for RemoteSource<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RemoteSource")
            .field("name", &T::NAME)
            .field("bind", &self.bind)
            .field("configured", &self.configured)
            .field("keep_listening", &self.keep_listening)
            .finish_non_exhaustive()
    }
}

impl<T: PacketTransport> RemoteSource<T> {
    /// Listen for a sender on `bind` (e.g. `0.0.0.0:9600`).
    pub fn new(bind: SocketAddr) -> Self {
        Self {
            bind,
            transport: T::default(),
            std_listener: None,
            listener: None,
            conn: None,
            discovered: None,
            configured: false,
            frame_limit: 0,
            keep_listening: false,
            clock_sync: None,
        }
    }

    /// Bind the listening socket now, before the pipeline runs, and return the
    /// address it actually bound: a caller that asked for port 0 learns the
    /// ephemeral port this way, and a peer can connect before `accept` runs.
    pub async fn listen(&mut self) -> Result<SocketAddr, G2gError> {
        self.ensure_listener().await?;
        self.listener
            .as_ref()
            .and_then(T::listen_addr)
            .ok_or(G2gError::NotConfigured)
    }

    async fn ensure_listener(&mut self) -> Result<(), G2gError> {
        if self.listener.is_none() {
            let listener = self
                .transport
                .listen(self.bind, self.std_listener.take())
                .await?;
            self.listener = Some(listener);
        }
        Ok(())
    }

    /// Tolerate a sender that drops without a clean `Eos`: keep the listener open
    /// and accept a replacement client (which re-sends its leading caps) instead
    /// of ending the stream. Pairs with the sink's `with_reconnect`.
    pub fn with_reconnect(mut self) -> Self {
        self.keep_listening = true;
        self
    }

    async fn accept_replacement(&mut self) -> Result<(T::Conn, Caps), G2gError> {
        const REDIAL_DELAY: Duration = Duration::from_secs(1);
        let listener = self.listener.as_mut().ok_or(G2gError::NotConfigured)?;
        loop {
            match self.transport.accept(listener).await {
                Err(e) if self.transport.dials() => {
                    g2g_warn!(
                        Target::category(T::NAME),
                        "no replacement sender yet: {e:?}"
                    );
                    tokio::time::sleep(REDIAL_DELAY).await;
                }
                Err(G2gError::Network(NetworkFailure::WireVersion)) => {}
                accepted => return accepted,
            }
        }
    }

    #[cfg(feature = "webtransport")]
    pub(crate) fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    /// Stop after `n` data frames and emit EOS (the bounded / test path).
    pub fn with_frame_limit(mut self, n: u64) -> Self {
        self.frame_limit = n;
        self
    }

    /// The bound port, once a listener exists.
    pub fn local_port(&self) -> Option<u16> {
        self.std_listener
            .as_ref()
            .and_then(|l| l.local_addr().ok())
            .or_else(|| self.listener.as_ref().and_then(T::listen_addr))
            .map(|a| a.port())
    }

    /// Bind / reuse the listener, accept the sender, and read its first packet
    /// (the caps). Idempotent: once discovered, returns the cached caps without
    /// accepting again.
    async fn ensure_connected(&mut self) -> Result<Caps, G2gError> {
        if let Some(caps) = &self.discovered {
            return Ok(caps.clone());
        }
        self.ensure_listener().await?;
        // Keep the listener after the accept so a dropped client can be replaced
        // (keep_listening).
        let listener = self.listener.as_mut().ok_or(G2gError::NotConfigured)?;
        let (conn, caps) = self
            .transport
            .accept(listener)
            .await
            .map_err(G2gError::during_connect)?;
        self.conn = Some(conn);
        self.discovered = Some(caps.clone());
        Ok(caps)
    }
}

impl<T: PacketTransport<Listener = tokio::net::TcpListener>> RemoteSource<T> {
    /// Use an already-bound listener (so a test can bind port 0 and read the
    /// actual port before the sender connects). Only the TCP-based transports
    /// have a std listener to adopt; the others bind in [`listen`](Self::listen).
    pub fn from_listener(listener: StdTcpListener) -> Result<Self, G2gError> {
        let bind = listener.local_addr().map_err(io_err)?;
        Ok(Self {
            std_listener: Some(listener),
            ..Self::new(bind)
        })
    }
}

impl<T: PacketTransport> SourceLoop for RemoteSource<T> {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = Pin<Box<dyn Future<Output = Result<Caps, G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        Box::pin(async move { self.ensure_connected().await })
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        Box::pin(async move {
            let caps = self.ensure_connected().await?;
            Ok(CapsConstraint::Produces(CapsSet::one(caps)))
        })
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        // The connection is already established (caps discovery); just arm.
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn latency(&self) -> LatencyReport {
        self.conn
            .as_ref()
            .map_or(LatencyReport::live(0, None), T::latency)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            T::NAME,
            "Source/Network",
            T::DESCRIPTION,
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        T::PROPERTIES
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(r) = crate::netprop::set_addr_prop(&mut self.bind, "address", name, &value) {
            return r;
        }
        match name {
            "keep-listening" => {
                self.keep_listening = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            _ => self
                .transport
                .set_transport_prop(name, &value)
                .unwrap_or(Err(PropError::Unknown)),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some(v) = crate::netprop::get_addr_prop(&self.bind, "address", name) {
            return Some(v);
        }
        match name {
            "keep-listening" => Some(PropValue::Bool(self.keep_listening)),
            _ => self.transport.get_transport_prop(name),
        }
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            // Re-emit the discovered caps as the leading ordered CapsChanged.
            let caps = self.discovered.clone().ok_or(G2gError::NotConfigured)?;
            out.push(PipelinePacket::CapsChanged(caps)).await?;

            let limit = self.frame_limit;
            let mut emitted = 0u64;
            let mut timeline = SenderTimelineShift::new(self.clock_sync.clone());
            loop {
                let conn = self.conn.as_mut().ok_or(G2gError::NotConfigured)?;
                let received = match T::recv(conn).await {
                    Ok(received) => received,
                    Err(e) if self.keep_listening => {
                        g2g_warn!(
                            Target::category(T::NAME),
                            "the sender's connection failed: {e:?}"
                        );
                        None
                    }
                    Err(e) => return Err(e),
                };
                out.latency_changed(T::latency(conn));
                let pkt = match received {
                    Some(p) => p,
                    // Sender closed the connection without a clean Eos.
                    None => {
                        if self.keep_listening {
                            // Wait for a replacement client and continue. It
                            // re-sends its leading caps, which we forward so a
                            // downstream re-negotiates if they changed.
                            let (conn, caps) = self.accept_replacement().await?;
                            self.conn = Some(conn);
                            out.push(PipelinePacket::CapsChanged(caps)).await?;
                            continue;
                        }
                        out.push(PipelinePacket::Eos).await?;
                        break;
                    }
                };
                match pkt {
                    PipelinePacket::Eos => {
                        let conn = self.conn.as_mut().ok_or(G2gError::NotConfigured)?;
                        T::stop_receiving(conn).await?;
                        out.push(PipelinePacket::Eos).await?;
                        break;
                    }
                    PipelinePacket::DataFrame(mut frame) => {
                        if timeline.offset_ns().is_none() {
                            let offset_ns = timeline.arrival_offset_ns(frame.timing.dts_ns);
                            let offset_ns = self.transport.timeline_offset_ns(offset_ns);
                            timeline.set_offset_ns(offset_ns);
                        }
                        frame.timing = timeline.apply(frame.timing);
                        let outcome = out.push(PipelinePacket::DataFrame(frame)).await?;
                        if outcome == PushOutcome::Reconfigure(Reconfigure::ForceKeyframe) {
                            let conn = self.conn.as_mut().ok_or(G2gError::NotConfigured)?;
                            T::request_keyframe(conn).await?;
                        }
                        emitted += 1;
                        if limit != 0 && emitted >= limit {
                            let conn = self.conn.as_mut().ok_or(G2gError::NotConfigured)?;
                            T::stop_receiving(conn).await?;
                            out.push(PipelinePacket::Eos).await?;
                            break;
                        }
                    }
                    // CapsChanged / Segment / Flush forwarded unchanged.
                    other => {
                        out.push(other).await?;
                    }
                }
            }
            self.transport.stream_ended();
            Ok(emitted)
        })
    }
}
