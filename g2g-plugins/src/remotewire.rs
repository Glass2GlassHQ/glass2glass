// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared helpers for the distributed-graph transport elements (the `remote` TCP
//! pair, the `remote-ws` WebSocket pair and the `webtransport` QUIC family):
//! mapping a [`WireError`] from the `g2g-core` codec to the pipeline error type,
//! and the length-framed read / write the byte-stream transports share. All three
//! serialize the identical `PipelinePacket` stream through [`g2g_core::wire`];
//! only the byte transport under it differs.

use g2g_core::g2g_error;
use g2g_core::log::Target;
use g2g_core::wire::{WireError, WIRE_VERSION};

// 8K RGBA at 16 bits a channel is 265 MB, so a larger claimed length is no frame
#[cfg(any(
    feature = "remote",
    feature = "webtransport",
    all(unix, feature = "ipcpipeline")
))]
pub(crate) const MAX_WIRE_BODY: usize = 512 << 20;

// receivers behind a full pipeline read `Eos` only after their downstream takes the frames before it
#[cfg(any(feature = "remote-ws", feature = "webtransport"))]
pub(crate) const END_OF_STREAM_RECEIPT_TIMEOUT: core::time::Duration =
    core::time::Duration::from_secs(5);
use g2g_core::{Caps, G2gError, NetworkFailure};
#[cfg(any(
    feature = "remote",
    feature = "remote-ws",
    feature = "webtransport",
    all(unix, feature = "ipcpipeline")
))]
use g2g_core::{HardwareError, PipelinePacket};

/// Map a [`WireError`] to the pipeline error type. A device / foreign memory
/// domain surfaces as `UnsupportedDomain` (the same error a CPU sink raises);
/// anything else is a truncated or unknown message, which breaks the session.
pub(crate) fn map_wire(e: WireError) -> G2gError {
    match e {
        WireError::UnsupportedDomain => G2gError::UnsupportedDomain,
        WireError::VersionMismatch { peer } => {
            log_version_mismatch(peer);
            G2gError::Network(NetworkFailure::WireVersion)
        }
        _ => G2gError::Network(NetworkFailure::Stream),
    }
}

pub(crate) fn log_version_mismatch(peer: u8) {
    g2g_error!(
        Target::category("remote"),
        "the peer sends wire version {peer} and this build reads version {WIRE_VERSION}, run the same g2g release on both ends"
    );
}

/// The leading wire packet must be the sender's `CapsChanged`: that is how the
/// source discovers its output caps. Anything else violates the protocol.
#[cfg(any(
    feature = "remote",
    feature = "remote-ws",
    feature = "webtransport",
    all(unix, feature = "ipcpipeline")
))]
pub(crate) fn leading_caps(packet: Option<PipelinePacket>) -> Result<Caps, G2gError> {
    match packet.ok_or(G2gError::NotConfigured)? {
        PipelinePacket::CapsChanged(caps) => Ok(caps),
        _ => Err(G2gError::Hardware(HardwareError::Other)),
    }
}

// the current caps and the last ones the far side was sent
#[derive(Debug, Default)]
pub(crate) struct PeerCaps {
    current: Option<Caps>,
    sent: Option<Caps>,
}

impl PeerCaps {
    pub(crate) fn set_current(&mut self, caps: Caps) {
        self.current = Some(caps);
    }

    // a new connection has seen nothing yet
    #[cfg(any(feature = "remote", feature = "remote-ws", feature = "webtransport"))]
    pub(crate) fn forget_sent(&mut self) {
        self.sent = None;
    }

    // the current caps when the far side does not have them, recorded as sent
    pub(crate) fn take_unsent(&mut self) -> Option<Caps> {
        let current = self.current.as_ref()?;
        if self.sent.as_ref() == Some(current) {
            return None;
        }
        self.sent = Some(current.clone());
        self.sent.clone()
    }
}

/// Length framing for the byte-stream transports (TCP, and a WebTransport
/// bidirectional stream): neither delimits messages, so one wire body is a `u32`
/// LE length followed by that many bytes. WebSocket needs none of this (it is
/// already message-framed).
#[cfg(any(
    feature = "remote",
    feature = "webtransport",
    all(unix, feature = "ipcpipeline")
))]
mod framed {
    use alloc::vec::Vec;
    use std::io::{self, IoSlice};

    use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

    use g2g_core::wire::WireError;
    #[cfg(any(feature = "remote", feature = "webtransport"))]
    use g2g_core::{
        wire::{decode_packet, encode_packet},
        PipelinePacket,
    };
    use g2g_core::{G2gError, NetworkFailure};

    use crate::filesink::io_err;
    use crate::remotewire::map_wire;

    const LENGTH_PREFIX_LEN: usize = 4;
    // bounds what a peer's claimed length can make us allocate before its bytes arrive
    const MAX_READ_RESERVE: usize = 1 << 20;

    /// Serialize `packet` and write it length-framed.
    #[cfg(any(feature = "remote", feature = "webtransport"))]
    pub(crate) async fn send_framed<W: AsyncWrite + Unpin>(
        sink: &mut W,
        packet: &PipelinePacket,
    ) -> Result<(), G2gError> {
        let body: Vec<u8> = encode_packet(packet).map_err(map_wire)?;
        send_frame_bytes(sink, &body).await
    }

    pub(crate) async fn send_frame_bytes<W: AsyncWrite + Unpin>(
        sink: &mut W,
        body: &[u8],
    ) -> Result<(), G2gError> {
        let length = u32::try_from(body.len())
            .map_err(|_| G2gError::Network(NetworkFailure::Stream))?
            .to_le_bytes();
        // prefix and body in one write, two writes let Nagle hold the body back
        let mut written = 0;
        while written < LENGTH_PREFIX_LEN {
            let parts = [IoSlice::new(&length[written..]), IoSlice::new(body)];
            let n = sink.write_vectored(&parts).await.map_err(io_err)?;
            if n == 0 {
                return Err(io_err(io::ErrorKind::WriteZero.into()));
            }
            written += n;
        }
        sink.write_all(&body[written - LENGTH_PREFIX_LEN..])
            .await
            .map_err(io_err)?;
        // rustls keeps the tail that a full socket did not take until the next write
        sink.flush().await.map_err(io_err)
    }

    /// Reader for the length framing, holding the partly-read frame across calls.
    /// That is what makes it cancel-safe: the WebTransport carrier polls it in a
    /// `select!` against the session's datagram flow, so the read future is
    /// dropped whenever a datagram wins the race, and the bytes already off the
    /// stream must survive that.
    #[derive(Debug, Default)]
    pub(crate) struct FramedRead {
        /// The current frame so far: the 4-byte length prefix, then its body.
        buf: Vec<u8>,
        /// The frame in `buf` was handed out whole, so the next read starts over.
        delivered: bool,
    }

    impl FramedRead {
        /// Read until `buf` holds `target` bytes; `false` on a clean end. Never
        /// reads past `target`, so nothing of a later frame is left behind, and
        /// the buffer only grows by what actually arrived.
        async fn fill_to<R: AsyncRead + Unpin>(
            &mut self,
            src: &mut R,
            target: usize,
        ) -> Result<bool, G2gError> {
            while self.buf.len() < target {
                let remaining = target - self.buf.len();
                self.buf.reserve(remaining.min(MAX_READ_RESERVE));
                // A single `read_buf` is cancel-safe: dropped before it resolves,
                // it has taken nothing off the stream.
                let n = (&mut *src)
                    .take(remaining as u64)
                    .read_buf(&mut self.buf)
                    .await
                    .map_err(io_err)?;
                if n == 0 {
                    return Ok(false);
                }
            }
            Ok(true)
        }

        /// Read the next length-framed packet, decoded. `Ok(None)` on a clean
        /// close at a frame boundary (the stream's natural end).
        #[cfg(any(feature = "remote", feature = "webtransport"))]
        pub(crate) async fn recv<R: AsyncRead + Unpin>(
            &mut self,
            src: &mut R,
        ) -> Result<Option<PipelinePacket>, G2gError> {
            match self.recv_bytes(src, super::MAX_WIRE_BODY).await? {
                Some(body) => Ok(Some(decode_packet(body).map_err(map_wire)?)),
                None => Ok(None),
            }
        }

        /// Read the next length-framed body. A peer that claims more than
        /// `max_body` bytes fails the read before any of the body is taken.
        pub(crate) async fn recv_bytes<R: AsyncRead + Unpin>(
            &mut self,
            src: &mut R,
            max_body: usize,
        ) -> Result<Option<&[u8]>, G2gError> {
            if core::mem::take(&mut self.delivered) {
                self.buf.clear();
            }
            if !self.fill_to(src, LENGTH_PREFIX_LEN).await? {
                return Ok(None);
            }
            // The length is peer-supplied: nothing is sized on it up front, and a
            // stream that ends short of it fails as a truncation.
            let n =
                u32::from_le_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]) as usize;
            if n > max_body {
                return Err(G2gError::Network(NetworkFailure::Stream));
            }
            if !self
                .fill_to(src, n.saturating_add(LENGTH_PREFIX_LEN))
                .await?
            {
                return Err(map_wire(WireError::Truncated));
            }
            self.delivered = true;
            Ok(Some(&self.buf[LENGTH_PREFIX_LEN..]))
        }
    }
}

#[cfg(any(
    feature = "webtransport",
    all(unix, feature = "ipcpipeline"),
    all(test, feature = "remote")
))]
pub(crate) use framed::send_frame_bytes;
#[cfg(any(feature = "remote", feature = "webtransport"))]
pub(crate) use framed::send_framed;
#[cfg(any(
    feature = "remote",
    feature = "webtransport",
    all(unix, feature = "ipcpipeline")
))]
pub(crate) use framed::FramedRead;

#[cfg(all(test, any(feature = "remote", feature = "webtransport")))]
mod tests {
    use super::*;
    use g2g_core::frame::Frame;
    use g2g_core::memory::MemoryDomain;
    use g2g_core::{FrameTiming, PipelinePacket};

    // forces partial writes and reads, so every frame boundary is crossed mid-call
    const PIPE_CAPACITY: usize = 3;

    fn frame(len: usize, sequence: u64) -> PipelinePacket {
        let bytes: alloc::vec::Vec<u8> = (0..len).map(|i| i as u8).collect();
        PipelinePacket::DataFrame(Frame::from_system_bytes(
            bytes,
            FrameTiming::default(),
            sequence,
        ))
    }

    #[test]
    fn peer_caps_are_sent_once_per_change_and_connection() {
        let caps = |format| g2g_core::Caps::Text { format };
        let mut peer = PeerCaps::default();
        assert_eq!(peer.take_unsent(), None, "nothing configured yet");
        peer.set_current(caps(g2g_core::TextFormat::Utf8));
        assert_eq!(peer.take_unsent(), Some(caps(g2g_core::TextFormat::Utf8)));
        peer.set_current(caps(g2g_core::TextFormat::Utf8));
        assert_eq!(peer.take_unsent(), None, "unchanged caps are not resent");
        peer.forget_sent();
        assert_eq!(peer.take_unsent(), Some(caps(g2g_core::TextFormat::Utf8)));
        peer.set_current(caps(g2g_core::TextFormat::PangoMarkup));
        assert_eq!(
            peer.take_unsent(),
            Some(caps(g2g_core::TextFormat::PangoMarkup))
        );
    }

    #[tokio::test]
    async fn framed_packets_survive_partial_writes_and_reads() {
        const FRAME_LENS: [usize; 3] = [0, 1, 5000];
        let (mut writer, mut reader) = tokio::io::duplex(PIPE_CAPACITY);
        let sending = tokio::spawn(async move {
            for (sequence, len) in FRAME_LENS.into_iter().enumerate() {
                send_framed(&mut writer, &frame(len, sequence as u64))
                    .await
                    .unwrap();
            }
            send_framed(&mut writer, &PipelinePacket::Eos)
                .await
                .unwrap();
        });
        let mut framed = FramedRead::default();
        for (sequence, len) in FRAME_LENS.into_iter().enumerate() {
            let Some(PipelinePacket::DataFrame(received)) = framed.recv(&mut reader).await.unwrap()
            else {
                panic!("frame {sequence} missing");
            };
            assert_eq!(received.sequence, sequence as u64);
            let MemoryDomain::System(bytes) = &received.domain else {
                panic!("system memory frame");
            };
            let expected: alloc::vec::Vec<u8> = (0..len).map(|i| i as u8).collect();
            assert_eq!(bytes.as_slice(), expected.as_slice());
        }
        assert!(matches!(
            framed.recv(&mut reader).await.unwrap(),
            Some(PipelinePacket::Eos)
        ));
        assert!(framed.recv(&mut reader).await.unwrap().is_none());
        sending.await.unwrap();
    }

    #[tokio::test]
    async fn a_frame_a_buffering_stream_holds_back_is_flushed() {
        const FRAME_LEN: usize = 1000;
        let (writer, mut reader) = tokio::io::duplex(2 * FRAME_LEN);
        let mut writer = tokio::io::BufWriter::with_capacity(2 * FRAME_LEN, writer);
        send_framed(&mut writer, &frame(FRAME_LEN, 0))
            .await
            .unwrap();
        let received = tokio::time::timeout(
            core::time::Duration::from_secs(5),
            FramedRead::default().recv(&mut reader),
        )
        .await
        .expect("the frame arrives with no frame behind it");
        assert!(matches!(
            received.unwrap(),
            Some(PipelinePacket::DataFrame(_))
        ));
    }

    #[tokio::test]
    async fn framed_bytes_arrive_whole_and_a_length_over_the_cap_fails() {
        const MAX_BODY: usize = 4;
        let (mut writer, mut reader) = tokio::io::duplex(PIPE_CAPACITY);
        let sending = tokio::spawn(async move {
            send_frame_bytes(&mut writer, b"ab").await.unwrap();
            send_frame_bytes(&mut writer, b"").await.unwrap();
            // the reader stops at the length prefix, so this body never drains
            let _ = send_frame_bytes(&mut writer, b"abcde").await;
        });
        let mut framed = FramedRead::default();
        let first = framed.recv_bytes(&mut reader, MAX_BODY).await.unwrap();
        assert_eq!(first, Some(&b"ab"[..]));
        let second = framed.recv_bytes(&mut reader, MAX_BODY).await.unwrap();
        assert_eq!(second, Some(&b""[..]));
        assert_eq!(
            framed.recv_bytes(&mut reader, MAX_BODY).await,
            Err(G2gError::Network(NetworkFailure::Stream))
        );
        drop(reader);
        sending.await.unwrap();
    }

    #[tokio::test]
    async fn a_packet_length_over_the_wire_cap_fails() {
        use tokio::io::AsyncWriteExt;
        let (mut writer, mut reader) = tokio::io::duplex(PIPE_CAPACITY);
        let claimed = u32::try_from(super::MAX_WIRE_BODY + 1).unwrap();
        let sending = tokio::spawn(async move {
            writer.write_all(&claimed.to_le_bytes()).await.unwrap();
            writer
        });
        let mut framed = FramedRead::default();
        // without the cap the read waits for the claimed bytes forever
        let refused =
            tokio::time::timeout(core::time::Duration::from_secs(5), framed.recv(&mut reader))
                .await
                .expect("the claimed length fails the read at once");
        assert_eq!(
            refused.map(|_| ()),
            Err(G2gError::Network(NetworkFailure::Stream))
        );
        sending.await.unwrap();
    }
}
