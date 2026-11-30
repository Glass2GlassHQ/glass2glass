// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Browser remote transform for the distributed-graph primitive (`web`):
//! the wasm twin of the native [`RemoteWsTransform`](crate::remotewstransform),
//! and the generic replacement for the bespoke `WebRemoteDetect` shim.
//!
//! `WsWireTransform` offloads a single middle graph stage to a remote peer: it
//! ships each input packet to `url` over one `WebSocket` (serialized by
//! [`g2g_core::wire`]) and emits the processed packet the peer returns, so the
//! stages *around* it (decode, overlay, canvas) stay in the browser while the
//! offloaded one (e.g. detection inference) runs on a native server. Where
//! `WebRemoteDetect` hand-rolled an RGBA-up / boxes-down protocol that knew about
//! detection, this knows nothing about the stage: it round-trips whole
//! `PipelinePacket`s (metadata included, e.g. `AnalyticsMeta` detections), so the
//! browser element is reusable for any remote stage and the server may run any
//! g2g subgraph behind a `RemoteWsSrc`-style intake.
//!
//! Caps are identity (the remote stage may attach metadata but does not change
//! the format). The protocol matches the native transform, kept strictly FIFO so
//! each per-frame read pairs with its frame: the leading `CapsChanged` (config,
//! no reply), then one `DataFrame` per frame (one processed reply each), then
//! `Eos`; `Segment` / `Flush` pass through locally. `in-flight` sets how many
//! frames are sent before the oldest reply is awaited.
//!
//! Bandwidth note: this round-trips the whole frame both ways, the honest cost of
//! a generic packet-in / packet-out transform. `with_meta_only` drops the return
//! pixels for a stage that only attaches metadata, see [`crate::metaonly`].

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use g2g_core::wire::{decode_packet, encode_packet};
use g2g_core::{G2gError, PipelinePacket, PropError, PropKind, PropValue, PropertySpec};

use crate::packetclient::{PacketClient, TransportFuture};
use crate::remotepassphrase::{self, Passphrase};
use crate::remotetransform::{PacketDuplex, RemoteTransform};
use crate::remotewire::map_wire;
use crate::wswireconnection::WsWireConnection;

pub type WsWireTransform = RemoteTransform<WsWireClient>;

impl WsWireTransform {
    pub fn new(url: impl Into<String>) -> Self {
        RemoteTransform::from_transport(WsWireClient {
            url: url.into(),
            passphrase: None,
            connection: None,
        })
    }
}

pub struct WsWireClient {
    url: String,
    passphrase: Option<Passphrase>,
    connection: Option<WsWireConnection>,
}

impl core::fmt::Debug for WsWireClient {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WsWireClient")
            .field("url", &self.url)
            .field("connected", &self.connection.is_some())
            .finish()
    }
}

impl PacketClient for WsWireClient {
    fn is_connected(&self) -> bool {
        self.connection.is_some()
    }

    fn connect(&mut self) -> TransportFuture<'_, ()> {
        Box::pin(async move {
            let connection = WsWireConnection::open(&self.url, self.passphrase.as_ref()).await?;
            self.connection = Some(connection);
            Ok(())
        })
    }

    fn send<'a>(&'a mut self, packet: &'a PipelinePacket) -> TransportFuture<'a, ()> {
        Box::pin(async move {
            let connection = self.connection.as_ref().ok_or(G2gError::NotConfigured)?;
            let body: Vec<u8> = encode_packet(packet).map_err(map_wire)?;
            connection.send(&body)
        })
    }

    fn reset(&mut self) {
        self.connection = None;
    }

    fn close(&mut self) -> TransportFuture<'_, ()> {
        Box::pin(async move {
            if let Some(connection) = self.connection.as_ref() {
                connection.close();
            }
            Ok(())
        })
    }

    fn configure_connect(&mut self, _eager: bool) -> Result<(), G2gError> {
        Ok(())
    }

    fn set_transport_prop(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        if name != "location" {
            return remotepassphrase::set_passphrase(&mut self.passphrase, name, value);
        }
        Some(match value.as_str() {
            Some(url) => {
                self.url = url.to_string();
                Ok(())
            }
            None => Err(PropError::Type),
        })
    }

    fn get_transport_prop(&self, name: &str) -> Option<PropValue> {
        if name != "location" {
            return remotepassphrase::get_passphrase(&self.passphrase, name);
        }
        Some(PropValue::Str(self.url.clone()))
    }
}

impl PacketDuplex for WsWireClient {
    const NAME: &'static str = "Browser WebSocket transform";
    const DESCRIPTION: &'static str = "Offloads a middle stage from the browser: ships each frame to a remote peer over a WebSocket and emits the processed frame it returns";
    const PROPERTIES: &'static [PropertySpec] = &[
        PropertySpec::new(
            "location",
            PropKind::Str,
            "WebSocket URL of the remote stage server (e.g. ws://host:port)",
        )
        .with_default("ws://127.0.0.1:9602"),
        crate::metaonly::META_ONLY_PROPERTY,
        crate::remotetransform::IN_FLIGHT_PROPERTY,
        crate::remotepassphrase::PASSPHRASE_PROP,
    ];

    fn recv(&mut self) -> TransportFuture<'_, Option<PipelinePacket>> {
        Box::pin(async move {
            let connection = self.connection.as_ref().ok_or(G2gError::NotConfigured)?;
            let Some(bytes) = connection.next_message().await else {
                return Ok(None);
            };
            decode_packet(&bytes).map(Some).map_err(map_wire)
        })
    }
}
