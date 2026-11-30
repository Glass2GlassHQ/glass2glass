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
use g2g_core::{
    G2gError, HardwareError, NetworkFailure, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec,
};

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{BinaryType, CloseEvent, Event, MessageEvent, WebSocket};

use crate::packetclient::{PacketClient, TransportFuture};
use crate::remotetransform::{PacketDuplex, RemoteTransform};
use crate::remotewire::map_wire;
use crate::webutil::Inbox;

pub type WsWireTransform = RemoteTransform<WsWireClient>;

impl WsWireTransform {
    pub fn new(url: impl Into<String>) -> Self {
        RemoteTransform::from_transport(WsWireClient {
            url: url.into(),
            connection: None,
        })
    }
}

fn socket_err() -> G2gError {
    G2gError::Hardware(HardwareError::Other)
}

struct WsWireConnection {
    socket: WebSocket,
    replies: Inbox<Vec<u8>>,
    _on_open: Closure<dyn FnMut(Event)>,
    _on_message: Closure<dyn FnMut(MessageEvent)>,
    _on_close: Closure<dyn FnMut(CloseEvent)>,
}

impl Drop for WsWireConnection {
    fn drop(&mut self) {
        // browsers keep calling the handlers of an open socket, and a dropped Closure throws when called
        self.socket.set_onopen(None);
        self.socket.set_onmessage(None);
        self.socket.set_onclose(None);
        let _ = self.socket.close();
    }
}

pub struct WsWireClient {
    url: String,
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
            let socket = WebSocket::new(&self.url).map_err(|_| socket_err())?;
            socket.set_binary_type(BinaryType::Arraybuffer);

            let opened: Inbox<()> = Inbox::new();
            let on_open = {
                let tx = opened.sender();
                Closure::<dyn FnMut(Event)>::new(move |_e: Event| tx.push(()))
            };
            socket.set_onopen(Some(on_open.as_ref().unchecked_ref()));

            let replies: Inbox<Vec<u8>> = Inbox::new();
            let on_message = {
                let tx = replies.sender();
                Closure::<dyn FnMut(MessageEvent)>::new(move |e: MessageEvent| {
                    if let Ok(buf) = e.data().dyn_into::<js_sys::ArrayBuffer>() {
                        let bytes = js_sys::Uint8Array::new(buf.as_ref()).to_vec();
                        if !bytes.is_empty() {
                            tx.push(bytes);
                        }
                    }
                })
            };
            socket.set_onmessage(Some(on_message.as_ref().unchecked_ref()));

            // browsers fire close without open when the connection fails
            let on_close = {
                let opened = opened.sender();
                let replies = replies.sender();
                Closure::<dyn FnMut(CloseEvent)>::new(move |_e: CloseEvent| {
                    opened.close();
                    replies.close();
                })
            };
            socket.set_onclose(Some(on_close.as_ref().unchecked_ref()));

            let connection = WsWireConnection {
                socket,
                replies,
                _on_open: on_open,
                _on_message: on_message,
                _on_close: on_close,
            };
            opened
                .next()
                .await
                .ok_or(G2gError::Network(NetworkFailure::Connect))?;
            self.connection = Some(connection);
            Ok(())
        })
    }

    fn send<'a>(&'a mut self, packet: &'a PipelinePacket) -> TransportFuture<'a, ()> {
        Box::pin(async move {
            let connection = self.connection.as_ref().ok_or(G2gError::NotConfigured)?;
            let body: Vec<u8> = encode_packet(packet).map_err(map_wire)?;
            connection
                .socket
                .send_with_u8_array(&body)
                .map_err(|_| socket_err())
        })
    }

    fn reset(&mut self) {
        self.connection = None;
    }

    fn close(&mut self) -> TransportFuture<'_, ()> {
        Box::pin(async move {
            if let Some(connection) = self.connection.as_ref() {
                let _ = connection.socket.close();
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
            return None;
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
        (name == "location").then(|| PropValue::Str(self.url.clone()))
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
    ];

    fn recv(&mut self) -> TransportFuture<'_, Option<PipelinePacket>> {
        Box::pin(async move {
            let connection = self.connection.as_ref().ok_or(G2gError::NotConfigured)?;
            let Some(bytes) = connection.replies.next().await else {
                return Ok(None);
            };
            decode_packet(&bytes).map(Some).map_err(map_wire)
        })
    }
}
