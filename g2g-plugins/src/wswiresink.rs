// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Browser WebSocket sink for the distributed-graph primitive (`web`):
//! the wasm send half, the browser sibling of the native
//! [`RemoteWsSink`](crate::remotewssink).
//!
//! `WsWireSink` accepts *any* caps and forwards the whole `PipelinePacket`
//! stream (the leading `CapsChanged`, `Segment`, every `DataFrame`, mid-stream
//! caps refinement, `Eos`) over a browser `WebSocket`, each packet serialized by
//! [`g2g_core::wire`] and sent as one binary message. It speaks the *identical*
//! wire protocol as the native pair, so a browser graph can cut an edge and ship
//! its downstream subgraph to a native [`RemoteWsSrc`](crate::remotewssrc)
//! server: `... -> WsWireSink` in the browser, `RemoteWsSrc -> ...` on the
//! server. This is the media-agnostic generalization of the bespoke
//! `WebRemoteDetect` shim (which hand-rolled a browser->server frame protocol);
//! the wire codec compiles on wasm32 with no changes, so the browser and a native
//! peer literally share the serializer.
//!
//! Unlike the raw-bytes [`WebSocketSink`](crate::websocketsink) (which ships an
//! H.264 elementary stream, one access unit per message, for a specific demo),
//! this ships wire-encoded `PipelinePacket`s: caps + timing + sequence +
//! per-frame metadata all cross the boundary, so the far side reconstructs the
//! exact stream. Only CPU-memory frames serialize; a device-resident frame
//! yields [`G2gError::UnsupportedDomain`](g2g_core::G2gError), as the wire codec
//! requires.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;

use g2g_core::wire::{encode_packet, ENCODABLE_DOMAINS};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, ConfigureOutcome, G2gError, OutputSink, PadTemplate,
    PadTemplates, PipelinePacket, PropError, PropValue, PropertySpec,
};

use alloc::vec::Vec;

use crate::remotepassphrase::{self, Passphrase, PASSPHRASE_PROP};
use crate::remotewire::{map_wire, PeerCaps};
use crate::wswireconnection::WsWireConnection;

/// # Example
///
/// ```ignore
/// use g2g_plugins::wswiresink::WsWireSink;
///
/// let sink = WsWireSink::new("ws://127.0.0.1:9000");
/// ```
pub struct WsWireSink {
    url: String,
    passphrase: Option<Passphrase>,
    connection: Option<WsWireConnection>,
    configured: bool,
    /// The caps the runner handed `configure_pipeline`, sent (deduped) as the
    /// leading wire `CapsChanged` before the first frame.
    caps: PeerCaps,
    sent: u64,
}

impl core::fmt::Debug for WsWireSink {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WsWireSink")
            .field("url", &self.url)
            .field("configured", &self.configured)
            .field("connected", &self.connection.is_some())
            .field("sent", &self.sent)
            .finish_non_exhaustive()
    }
}

impl WsWireSink {
    /// Ship the packet stream to `url` (a native `RemoteWsSrc`, e.g.
    /// `ws://host:port`). The first send opens the socket.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            passphrase: None,
            connection: None,
            configured: false,
            caps: PeerCaps::default(),
            sent: 0,
        }
    }

    /// Count of wire packets sent (caps + data + control). Useful in tests.
    pub fn sent(&self) -> u64 {
        self.sent
    }

    async fn send(&mut self, packet: &PipelinePacket) -> Result<(), G2gError> {
        let body: Vec<u8> = encode_packet(packet).map_err(map_wire)?;
        if self.connection.is_none() {
            let connection = WsWireConnection::open(&self.url, self.passphrase.as_ref()).await?;
            self.connection = Some(connection);
        }
        let connection = self.connection.as_ref().ok_or(G2gError::NotConfigured)?;
        connection.send(&body)?;
        self.sent += 1;
        Ok(())
    }
}

impl AsyncElement for WsWireSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        ENCODABLE_DOMAINS
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        // A generic transport: whatever upstream produces is what we ship.
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn properties(&self) -> &'static [PropertySpec] {
        &[PASSPHRASE_PROP]
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        remotepassphrase::set_passphrase(&mut self.passphrase, name, &value)
            .unwrap_or(Err(PropError::Unknown))
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        remotepassphrase::get_passphrase(&self.passphrase, name)
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        // the leading wire CapsChanged in `process` carries these caps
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
            // Emit the current caps as the leading ordered `CapsChanged` before any
            // data, deduped so a repeated configure (or the runner-forwarded
            // mid-stream `CapsChanged` packet) sends the caps exactly once.
            if let Some(caps) = self.caps.take_unsent() {
                self.send(&PipelinePacket::CapsChanged(caps)).await?;
            }
            match packet {
                PipelinePacket::CapsChanged(caps) => {
                    self.caps.set_current(caps);
                    if let Some(caps) = self.caps.take_unsent() {
                        self.send(&PipelinePacket::CapsChanged(caps)).await?;
                    }
                }
                PipelinePacket::Eos => {
                    self.send(&PipelinePacket::Eos).await?;
                    if let Some(connection) = self.connection.as_ref() {
                        connection.close();
                    }
                }
                other => self.send(&other).await?,
            }
            Ok(())
        })
    }
}

impl PadTemplates for WsWireSink {
    /// Wildcard sink: accepts any caps (a media-agnostic transport), matching
    /// `caps_constraint_as_sink` of `AcceptsAny`.
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink_any()])
    }
}
