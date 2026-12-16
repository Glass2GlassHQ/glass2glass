// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;

use g2g_core::clock::{ClockCandidate, ClockSync};
use g2g_core::{ElementBound, G2gError, PipelinePacket, PropError, PropValue};

pub type TransportFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, G2gError>> + 'a>>;

pub trait PacketClient: ElementBound {
    /// Whether a live connection exists.
    fn is_connected(&self) -> bool;
    /// (Re)establish the connection. Called only when [`is_connected`](Self::is_connected)
    /// is false; on return a fresh connection exists and the caller re-sends caps.
    fn connect(&mut self) -> TransportFuture<'_, ()>;
    /// Serialize and send one packet over the live connection.
    fn send<'a>(&'a mut self, packet: &'a PipelinePacket) -> TransportFuture<'a, ()>;
    /// Drop the connection so the next [`connect`](Self::connect) reconnects.
    fn reset(&mut self);
    fn reopened_elsewhere(&self) -> bool {
        false
    }
    /// Whether the receiving peer asked for a keyframe since the last call.
    /// Only the QUIC carrier has a channel back from the receiver.
    fn take_keyframe_request(&mut self) -> bool {
        false
    }
    fn take_bitrate(&mut self) -> Option<u32> {
        None
    }
    fn provide_clock(&self) -> Option<ClockCandidate> {
        None
    }
    fn set_clock_sync(&mut self, _sync: ClockSync) {}
    /// Half-close the connection after `Eos` so the far side reads the end.
    fn close(&mut self) -> TransportFuture<'_, ()>;
    /// Connect eagerly at configure time when `eager` (a synchronous dial, so a
    /// failure surfaces at configure). A transport whose handshake must be async
    /// is a no-op here and defers the connect to the first send.
    fn configure_connect(&mut self, eager: bool) -> Result<(), G2gError>;
    /// Handle the transport-specific half of `set_property`; `None` if `name` is
    /// not one of this transport's knobs (the caller's `match` falls through).
    fn set_transport_prop(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>>;
    /// Handle the transport-specific half of `get_property`.
    fn get_transport_prop(&self, name: &str) -> Option<PropValue>;
}
