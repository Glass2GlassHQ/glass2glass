// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared send-side core for the distributed-graph sink elements.
//!
//! [`RemoteSink`](crate::remotesink) (TCP) and [`RemoteWsSink`](crate::remotewssink)
//! (WebSocket) are the same element: a client that dials a `Remote*Src` server,
//! sends the negotiated caps as the stream's leading `CapsChanged`, then forwards
//! every subsequent `PipelinePacket` ([`g2g_core::wire`]-serialized). Both dedup
//! the caps against the last sent, and both optionally reconnect: a failed connect
//! or send is retried with a short backoff (re-sending caps and segment on the new
//! connection), tolerating a late-starting or restarting peer. They differ only in
//! the transport primitive: how the connection is dialed, how one packet is sent,
//! and the destination knob (a host/port vs a WebSocket URL).
//!
//! `RemoteClient<T>` holds the shared machinery; a [`PacketClient`] supplies the
//! transport. `RemoteSink` / `RemoteWsSink` are type aliases over it, each adding a
//! transport-specific `new` constructor.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use tokio::time::sleep;

use g2g_core::clock::{ClockCandidate, ClockSync};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, G2gError, OutputSink,
    PadTemplate, PadTemplates, PipelinePacket, PropError, PropValue, PropertySpec, Reconfigure,
    Segment,
};

use g2g_core::memory::DomainSet;
use g2g_core::wire::ENCODABLE_DOMAINS;

use crate::packetclient::PacketClient;
use crate::remotewire::PeerCaps;

/// Backoff between reconnect attempts. Short and fixed: the common case is a
/// downstream node coming up within a second or two, not a long outage.
const RECONNECT_BACKOFF: core::time::Duration = core::time::Duration::from_millis(50);

pub trait PacketSink: PacketClient {
    /// `ElementMetadata` long name.
    const NAME: &'static str;
    /// `ElementMetadata` description.
    const DESCRIPTION: &'static str;
    /// The element's transport-specific runtime property specs (`host`/`port` or
    /// `location`); the shared `reconnect-attempts` is added by [`RemoteClient`].
    const PROPERTIES: &'static [PropertySpec];
}

/// Distributed-graph sink generic over a [`PacketSink`]. See module docs.
pub struct RemoteClient<T: PacketSink> {
    transport: T,
    /// The caps the runner last handed `configure_pipeline`. Sent over the wire
    /// (deduped) before the next data frame, so the far side always sees the
    /// current caps as an ordered `CapsChanged`.
    caps: PeerCaps,
    // the segment in force, and whether this connection's peer has it
    segment: Option<Segment>,
    segment_sent: bool,
    wants_keyframe: bool,
    configured: bool,
    sent: u64,
    /// Reconnect budget: 0 (default) = no reconnect (a failure is a hard error);
    /// N = retry the connect / a failed send up to N times with a short backoff.
    reconnect_attempts: u32,
}

impl<T: PacketSink + core::fmt::Debug> core::fmt::Debug for RemoteClient<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RemoteClient")
            .field("transport", &self.transport)
            .field("configured", &self.configured)
            .field("sent", &self.sent)
            .field("reconnect_attempts", &self.reconnect_attempts)
            .finish_non_exhaustive()
    }
}

impl<T: PacketSink> RemoteClient<T> {
    /// Build a sink around `transport` (called by the per-transport `new`).
    pub(crate) fn from_transport(transport: T) -> Self {
        Self {
            transport,
            caps: PeerCaps::default(),
            segment: None,
            segment_sent: false,
            wants_keyframe: false,
            configured: false,
            sent: 0,
            reconnect_attempts: 0,
        }
    }

    /// Tolerate a late-starting or restarting peer: retry the connect and any
    /// failed send up to `attempts` times (with a short backoff), re-sending the
    /// current caps and segment on each new connection. `0` restores the default (a failure
    /// ends the pipeline).
    pub fn with_reconnect(mut self, attempts: u32) -> Self {
        self.reconnect_attempts = attempts;
        self
    }

    /// Count of wire packets sent (caps + data + control). Useful in tests.
    pub fn sent(&self) -> u64 {
        self.sent
    }

    #[cfg(feature = "webtransport")]
    pub(crate) fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    pub async fn connect(&mut self) -> Result<(), G2gError> {
        self.transport
            .connect()
            .await
            .map_err(G2gError::during_connect)?;
        // A new connection needs the caps re-sent as its first packet.
        self.caps.forget_sent();
        self.segment_sent = false;
        // a receiver that missed the frames before a reconnect decodes from the next keyframe
        self.wants_keyframe = self.sent > 0;
        Ok(())
    }

    /// Ensure the connection is up and the current caps and segment are sent, then send
    /// `packet` (when `Some`). On any failure, if reconnect is enabled and the
    /// budget is not spent, drop the connection, back off, and retry the whole
    /// cycle (reconnect + caps + segment + packet); otherwise return the error.
    async fn deliver(&mut self, packet: Option<&PipelinePacket>) -> Result<(), G2gError> {
        let mut tries = 0u32;
        loop {
            let attempt = async {
                if !self.transport.is_connected() {
                    self.connect().await?;
                }
                if let Some(caps) = self.caps.take_unsent() {
                    self.transport
                        .send(&PipelinePacket::CapsChanged(caps))
                        .await?;
                    self.sent += 1;
                }
                if let Some(segment) = self.segment.filter(|_| !self.segment_sent) {
                    self.transport
                        .send(&PipelinePacket::Segment(segment))
                        .await?;
                    self.segment_sent = true;
                    self.sent += 1;
                }
                if let Some(p) = packet {
                    self.transport.send(p).await?;
                    self.sent += 1;
                }
                Ok::<(), G2gError>(())
            }
            .await;
            match attempt {
                Ok(()) => return Ok(()),
                Err(e) => {
                    self.transport.reset();
                    self.caps.forget_sent();
                    if self.transport.reopened_elsewhere() {
                        continue;
                    }
                    if tries >= self.reconnect_attempts {
                        return Err(e);
                    }
                    tries += 1;
                    sleep(RECONNECT_BACKOFF).await;
                }
            }
        }
    }
}

impl<T: PacketSink> AsyncElement for RemoteClient<T> {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        // A generic transport: whatever upstream produces is what we ship.
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn input_domains(&self) -> DomainSet {
        ENCODABLE_DOMAINS
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        // Without reconnect, connect eagerly so a connect failure surfaces at
        // configure time; with reconnect, defer so it can be retried against a
        // late-starting peer. (A transport with an async handshake always defers.)
        self.transport
            .configure_connect(self.reconnect_attempts == 0)?;
        // The caps send is deferred to `process`; record the current caps so the
        // next send emits them if they changed.
        self.caps.set_current(absolute_caps.clone());
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            // `deliver` (re)connects on first use, emits the current caps as an
            // ordered leading `CapsChanged` (deduped), then
            // sends the packet, retrying the whole cycle on failure when reconnect
            // is enabled.
            match packet {
                PipelinePacket::CapsChanged(caps) => {
                    // Mid-stream refinement: adopt it as the current caps and let
                    // `deliver` send it (deduped). No trailing data packet.
                    self.caps.set_current(caps);
                    self.deliver(None).await?;
                }
                PipelinePacket::Segment(segment) => {
                    self.segment = Some(segment);
                    self.segment_sent = false;
                    self.deliver(None).await?;
                }
                PipelinePacket::Eos => {
                    self.deliver(Some(&PipelinePacket::Eos)).await?;
                    // Half-close so the far side reads the end after draining Eos.
                    self.transport.close().await?;
                }
                other => self.deliver(Some(&other)).await?,
            }
            Ok(())
        })
    }

    fn take_reconfigure(&mut self) -> Option<Reconfigure> {
        let requested = self.transport.take_keyframe_request();
        (core::mem::take(&mut self.wants_keyframe) || requested)
            .then_some(Reconfigure::ForceKeyframe)
    }

    fn take_bitrate(&mut self) -> Option<u32> {
        self.transport.take_bitrate()
    }

    fn provide_clock(&self) -> Option<ClockCandidate> {
        self.transport.provide_clock()
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.transport.set_clock_sync(sync);
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(T::NAME, "Sink/Network", T::DESCRIPTION, crate::AARON_BOXER)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        T::PROPERTIES
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name == "reconnect-attempts" {
            let n = value.as_uint().ok_or(PropError::Type)?;
            self.reconnect_attempts = n.min(u32::MAX as u64) as u32;
            return Ok(());
        }
        // the transports serve the transforms too, and a setting only they read would be ignored here
        if !self.properties().iter().any(|spec| spec.name == name) {
            return Err(PropError::Unknown);
        }
        self.transport
            .set_transport_prop(name, &value)
            .unwrap_or(Err(PropError::Unknown))
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if name == "reconnect-attempts" {
            return Some(PropValue::Uint(self.reconnect_attempts as u64));
        }
        self.transport.get_transport_prop(name)
    }
}

impl<T: PacketSink> PadTemplates for RemoteClient<T> {
    /// Wildcard sink: accepts any caps (a media-agnostic transport), matching
    /// `caps_constraint_as_sink` of `AcceptsAny`.
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink_any()])
    }
}
