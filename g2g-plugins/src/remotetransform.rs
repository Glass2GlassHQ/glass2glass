// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared core for the distributed-graph *remote transform* elements.
//!
//! Where a `Remote*Sink` / `Remote*Src` pair cuts an edge one-way (the whole
//! downstream subgraph runs remotely), a remote transform keeps the graph shape
//! and offloads a single middle stage: it ships each input packet to a remote peer
//! over one connection and emits the processed packet it gets back. That is the
//! shape a browser detection offload needs, where the stages *around* the remote
//! one (decode, overlay, present) must stay local. The element knows nothing about
//! the stage it offloads; the peer runs whatever g2g subgraph it likes and returns
//! a processed packet.
//!
//! Caps are identity (pixels and geometry pass through; the remote stage may
//! attach `metadata`, e.g. `AnalyticsMeta` detections, which crosses the wire in
//! band). Protocol over the single connection, kept strictly FIFO so each
//! per-frame read pairs with its own frame:
//!   client -> peer: the leading `CapsChanged` (config, no reply), then one
//!                   `DataFrame` per frame, then `Eos`.
//!   peer -> client: exactly one processed `DataFrame` per `DataFrame` received;
//!                   no echoed caps / segment / control.
//! `Segment` / `Flush` therefore pass through locally (they are not sent to the
//! peer), so the reply stream stays one-packet-per-frame. Per-frame timing still
//! crosses (the wire codec carries each frame's `FrameTiming`).
//!
//! Bandwidth note: a full round trip carries the whole frame both ways, the
//! honest cost of a generic packet-in / packet-out transform. `meta-only` halves
//! it for a stage that only attaches metadata (inference, analytics): the client
//! keeps its own frame, the peer replies with an empty payload carrying the meta
//! alone, and the client emits its retained frame with that meta on it. Both ends
//! have to agree, so a payload arriving in that mode is a protocol error rather
//! than something to discard.
//!
//! `RemoteTransform<T>` holds the shared machinery; a [`PacketDuplex`] transport
//! supplies the connection. [`RemoteWsTransform`](crate::remotewstransform) and
//! [`RemoteWtTransform`](crate::remotewttransform) are type aliases over it.

use core::future::Future;
use core::num::NonZeroU32;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;

use futures_util::FutureExt;

use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    HardwareError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec,
};

use g2g_core::memory::DomainSet;
use g2g_core::wire::ENCODABLE_DOMAINS;

use crate::metaonly::{merge_meta, META_ONLY_PROPERTY};
use crate::packetclient::{PacketClient, TransportFuture};
use crate::remotewire::PeerCaps;

pub const IN_FLIGHT_PROPERTY: PropertySpec = PropertySpec::new(
    "in-flight",
    PropKind::Uint,
    "frames sent to the peer before the oldest reply is awaited",
)
.with_default("1")
.with_range("1", "4294967295");

/// A [`PacketClient`] whose connection is also read back, as the remote-transform
/// round trip needs. The client-role identity (`NAME` / `PROPERTIES`) describes
/// the sink; these consts describe the same transport in the transform role.
pub trait PacketDuplex: PacketClient {
    /// `ElementMetadata` long name.
    const NAME: &'static str;
    /// `ElementMetadata` description.
    const DESCRIPTION: &'static str;
    /// The transform's runtime property specs (no `reconnect-attempts`: the
    /// round-trip protocol has no resend semantics for an in-flight frame).
    const PROPERTIES: &'static [PropertySpec];

    /// Read the peer's next packet. `Ok(None)` on a clean close.
    fn recv(&mut self) -> TransportFuture<'_, Option<PipelinePacket>>;
}

/// Distributed-graph remote transform generic over a [`PacketDuplex`]. See module
/// docs.
pub struct RemoteTransform<T: PacketDuplex> {
    transport: T,
    /// Whether the peer returns metadata alone (see [`META_ONLY_PROPERTY`]).
    meta_only: bool,
    in_flight: NonZeroU32,
    awaiting_reply: VecDeque<Option<PipelinePacket>>,
    /// Caps recorded in `configure_pipeline`, sent to the peer (deduped) as the
    /// leading `CapsChanged` so its subgraph configures.
    caps: PeerCaps,
    configured: bool,
    emitted: u64,
}

impl<T: PacketDuplex + core::fmt::Debug> core::fmt::Debug for RemoteTransform<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RemoteTransform")
            .field("transport", &self.transport)
            .field("configured", &self.configured)
            .field("emitted", &self.emitted)
            .field("in_flight", &self.in_flight)
            .field("awaiting_reply", &self.awaiting_reply.len())
            .finish_non_exhaustive()
    }
}

impl<T: PacketDuplex> RemoteTransform<T> {
    /// Build a transform around `transport` (called by the per-transport `new`).
    pub(crate) fn from_transport(transport: T) -> Self {
        Self {
            transport,
            meta_only: false,
            in_flight: NonZeroU32::MIN,
            awaiting_reply: VecDeque::new(),
            caps: PeerCaps::default(),
            configured: false,
            emitted: 0,
        }
    }

    /// Count of processed frames emitted downstream. Useful in tests.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    /// Take the peer's metadata alone and keep each frame locally, for a stage
    /// that leaves the pixels alone. The peer has to agree: a reply carrying a
    /// payload fails the run.
    pub fn with_meta_only(mut self, meta_only: bool) -> Self {
        self.meta_only = meta_only;
        self
    }

    /// Whether metadata-only replies are expected.
    pub fn meta_only(&self) -> bool {
        self.meta_only
    }

    pub fn with_in_flight(mut self, frames: NonZeroU32) -> Self {
        self.in_flight = frames;
        self
    }

    async fn emit_reply(
        &mut self,
        retained: Option<PipelinePacket>,
        received: Result<Option<PipelinePacket>, G2gError>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let processed = received?.ok_or(G2gError::Hardware(HardwareError::Other))?;
        self.emitted += 1;
        let emit = match retained {
            Some(sent) => merge_meta(sent, processed)?,
            None => processed,
        };
        out.push(emit).await?;
        Ok(())
    }

    async fn wait_for_replies(
        &mut self,
        keep_awaiting: usize,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let owed = self.awaiting_reply.len().saturating_sub(keep_awaiting);
        let oldest: Vec<_> = self.awaiting_reply.drain(..owed).collect();
        for retained in oldest {
            let received = self.transport.recv().await;
            self.emit_reply(retained, received, out).await?;
        }
        Ok(())
    }

    async fn emit_ready_replies(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        while let Some(retained) = self.awaiting_reply.pop_front() {
            // every PacketDuplex recv is cancel-safe, so dropping a pending poll loses no bytes
            let Some(received) = self.transport.recv().now_or_never() else {
                self.awaiting_reply.push_front(retained);
                return Ok(());
            };
            self.emit_reply(retained, received, out).await?;
        }
        Ok(())
    }

    /// Send the current caps to the peer unless it already has them, so its
    /// subgraph configures before the first frame.
    async fn send_caps_if_new(&mut self) -> Result<(), G2gError> {
        if let Some(caps) = self.caps.take_unsent() {
            self.transport
                .send(&PipelinePacket::CapsChanged(caps))
                .await?;
        }
        Ok(())
    }
}

impl<T: PacketDuplex> AsyncElement for RemoteTransform<T> {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        // Identity, media-agnostic: whatever arrives is what flows on (the remote
        // stage may attach metadata but does not change the format).
        Ok(upstream_caps.clone())
    }

    fn input_domains(&self) -> DomainSet {
        ENCODABLE_DOMAINS
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| CapsSet::one(input.clone())))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        // Every transport here has an async handshake, so the connect is deferred
        // to `process`; record the caps for the leading wire CapsChanged.
        self.caps.set_current(absolute_caps.clone());
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            // Open the connection once, on first use.
            if !self.transport.is_connected() {
                self.transport
                    .connect()
                    .await
                    .map_err(G2gError::during_connect)?;
            }
            // The peer's subgraph must see the caps before the first frame.
            self.send_caps_if_new().await?;

            match packet {
                PipelinePacket::DataFrame(frame) => {
                    // Sent by reference, so the frame is still here to emit when
                    // the peer returns metadata alone.
                    let sent = PipelinePacket::DataFrame(frame);
                    self.transport.send(&sent).await?;
                    // Exactly one processed packet comes back per frame (the peer
                    // never echoes control), so replies pair with frames in order.
                    self.awaiting_reply
                        .push_back(self.meta_only.then_some(sent));
                    let keep_awaiting = self.in_flight.get() as usize - 1;
                    self.wait_for_replies(keep_awaiting, out).await?;
                    self.emit_ready_replies(out).await?;
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.wait_for_replies(0, out).await?;
                    // Forward mid-stream refinement to the peer (deduped) and
                    // downstream. The dedup above already sent it if unchanged.
                    self.caps.set_current(caps.clone());
                    self.send_caps_if_new().await?;
                    out.push(PipelinePacket::CapsChanged(caps)).await?;
                }
                PipelinePacket::Eos => {
                    self.wait_for_replies(0, out).await?;
                    // Tell the peer we are done and close; the runner's transform
                    // arm forwards EOS downstream, so we do not push it.
                    let _ = self.transport.send(&PipelinePacket::Eos).await;
                    let _ = self.transport.close().await;
                }
                // Segment / Flush pass through locally (not sent to the peer, so
                // the reply stream stays one packet per frame).
                other => {
                    self.wait_for_replies(0, out).await?;
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            <T as PacketDuplex>::NAME,
            "Filter/Network",
            <T as PacketDuplex>::DESCRIPTION,
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        <T as PacketDuplex>::PROPERTIES
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name == META_ONLY_PROPERTY.name {
            self.meta_only = value.as_bool().ok_or(PropError::Type)?;
            return Ok(());
        }
        if name == IN_FLIGHT_PROPERTY.name {
            let frames = value.as_uint().ok_or(PropError::Type)?;
            self.in_flight = u32::try_from(frames)
                .ok()
                .and_then(NonZeroU32::new)
                .ok_or(PropError::Value)?;
            return Ok(());
        }
        // the transports serve the sinks too, and a sink-only setting such as `listen` would be ignored here
        if !self.properties().iter().any(|spec| spec.name == name) {
            return Err(PropError::Unknown);
        }
        self.transport
            .set_transport_prop(name, &value)
            .unwrap_or(Err(PropError::Unknown))
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if name == META_ONLY_PROPERTY.name {
            return Some(PropValue::Bool(self.meta_only));
        }
        if name == IN_FLIGHT_PROPERTY.name {
            return Some(PropValue::Uint(u64::from(self.in_flight.get())));
        }
        self.transport.get_transport_prop(name)
    }
}

impl<T: PacketDuplex> PadTemplates for RemoteTransform<T> {
    /// Wildcard sink (media-agnostic); the identity source side is expressed at
    /// runtime by `caps_constraint_as_transform`, so only the sink is declared
    /// statically (a wildcard source pad is degenerate).
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink_any()])
    }
}
