// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Browser WebSocket source for the distributed-graph primitive (`web`): the
//! wasm receive half, the browser sibling of the native
//! [`RemoteWsSrc`](crate::remotewssrc) and the inverse of
//! [`WsWireSink`](crate::wswiresink).
//!
//! A browser can only dial out, so the native peer is the listening side
//! (`RemoteWsSink listen=true`) and pushes its stream down the accepted socket.
//! `WsWireSrc` opens the socket, reads the leading `CapsChanged` to discover
//! what the stream is, and emits every packet after it: frames with their
//! timing, sequence and metadata intact, ending on the sender's `Eos` or a
//! clean close.
//!
//! Unlike the raw-bytes [`WebSocketSrc`](crate::websocketsrc) (whose caps the
//! caller has to declare, since a byte stream carries none), this reconstructs
//! the exact `PipelinePacket` stream the sender serialized, so a native graph
//! can cut an edge and hand the rest to a browser.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;

use g2g_core::clock::ClockSync;
use g2g_core::query::LatencyReport;
use g2g_core::runtime::SourceLoop;
use g2g_core::wire::decode_packet;
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, G2gError, HardwareError, OutputSink,
    PipelinePacket, PropError, PropValue, PropertySpec,
};

use crate::arrivalstamp::SenderTimelineShift;
use crate::remotepassphrase::{self, Passphrase, PASSPHRASE_PROP};
use crate::remotewire::map_wire;
use crate::wswireconnection::WsWireConnection;

/// # Example
///
/// ```ignore
/// use g2g_plugins::wswiresrc::WsWireSrc;
///
/// let src = WsWireSrc::new("ws://localhost:9601");
/// ```
pub struct WsWireSrc {
    url: String,
    passphrase: Option<Passphrase>,
    connection: Option<WsWireConnection>,
    /// The caps read off the wire in `intercept_caps`, re-emitted as the
    /// leading packet of `run`.
    discovered: Option<Caps>,
    configured: bool,
    clock_sync: Option<ClockSync>,
}

impl core::fmt::Debug for WsWireSrc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WsWireSrc")
            .field("url", &self.url)
            .field("discovered", &self.discovered)
            .field("configured", &self.configured)
            .finish_non_exhaustive()
    }
}

impl WsWireSrc {
    /// Read the packet stream a peer serves at `url` (a native
    /// `RemoteWsSink listen=true`, e.g. `ws://127.0.0.1:9601`).
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            passphrase: None,
            connection: None,
            discovered: None,
            configured: false,
            clock_sync: None,
        }
    }

    async fn open(&mut self) -> Result<(), G2gError> {
        if self.connection.is_none() {
            let connection = WsWireConnection::open(&self.url, self.passphrase.as_ref()).await?;
            self.connection = Some(connection);
        }
        Ok(())
    }

    /// The next packet off the wire, `None` once the socket closes.
    async fn next_packet(&mut self) -> Result<Option<PipelinePacket>, G2gError> {
        let connection = self.connection.as_ref().ok_or(G2gError::NotConfigured)?;
        match connection.next_message().await {
            Some(bytes) => Ok(Some(decode_packet(&bytes).map_err(map_wire)?)),
            None => Ok(None),
        }
    }
}

impl SourceLoop for WsWireSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;
    type CapsFuture<'a>
        = Pin<Box<dyn Future<Output = Result<Caps, G2gError>> + 'a>>
    where
        Self: 'a;

    /// Discovers the media from the wire: the sender's leading `CapsChanged` is
    /// the first message, so negotiation waits for it (the async caps-discovery
    /// pattern `RemoteWsSrc` uses).
    fn latency(&self) -> LatencyReport {
        LatencyReport::live(0, None)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        Box::pin(async move {
            if let Some(caps) = self.discovered.clone() {
                return Ok(caps);
            }
            self.open().await?;
            let caps = match self.next_packet().await? {
                Some(PipelinePacket::CapsChanged(caps)) => caps,
                // Anything else leading the stream breaks the protocol.
                _ => return Err(G2gError::Hardware(HardwareError::Other)),
            };
            self.discovered = Some(caps.clone());
            Ok(caps)
        })
    }

    async fn caps_constraint(&mut self) -> Result<CapsConstraint<'_>, G2gError> {
        let caps = self.intercept_caps().await?;
        Ok(CapsConstraint::Produces(CapsSet::one(caps)))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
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

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            // The caps discovered during negotiation lead the stream downstream,
            // the way the sender sent them.
            if let Some(caps) = self.discovered.clone() {
                out.push(PipelinePacket::CapsChanged(caps)).await?;
            }
            let mut frames = 0u64;
            let mut timeline = SenderTimelineShift::new(self.clock_sync.clone());
            // A failed push must not return early: the callbacks are still
            // installed on the socket, so they are detached below either way.
            let mut push_result = Ok(());
            loop {
                let packet = match self.next_packet().await {
                    Ok(Some(packet)) => packet,
                    // A clean close ends the stream, as the sender's Eos does.
                    Ok(None) => break,
                    Err(e) => {
                        push_result = Err(e);
                        break;
                    }
                };
                if matches!(packet, PipelinePacket::Eos) {
                    break;
                }
                let packet = match packet {
                    PipelinePacket::DataFrame(mut frame) => {
                        frame.timing = timeline.apply(frame.timing);
                        PipelinePacket::DataFrame(frame)
                    }
                    other => other,
                };
                let is_frame = matches!(packet, PipelinePacket::DataFrame(_));
                if let Err(e) = out.push(packet).await {
                    push_result = Err(e);
                    break;
                }
                if is_frame {
                    frames += 1;
                }
            }
            self.connection = None;
            push_result?;
            out.push(PipelinePacket::Eos).await?;
            Ok(frames)
        })
    }
}
