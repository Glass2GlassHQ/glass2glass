// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Concurrent multi-publisher RTSP ingest (`RtspServerSrcN`, `rtsp-server`
//! feature): one RTSP endpoint, N output pads, one recording publisher per pad.
//! The fan-out sibling of [`RtspServerSrc`](crate::rtspserversrc), which serves
//! publishers *sequentially* on its single pad. Both drive the same per-session
//! machinery (`rtspingest`): ANNOUNCE / SETUP / RECORD over the TCP
//! control channel, then RTP over unicast UDP or TCP-interleaved, depayloaded to
//! Annex-B H.264 access units.
//!
//! Shape: a [`MultiOutputSource`] driven by
//! [`run_fanout_session`](g2g_core::runtime::run_fanout_session), so a
//! contribution server can ingest several encoders at once
//! (`rtspserversrcn name=s port=8554  s. ! ...  s. ! ...`).
//!
//! With `audio=true` each publisher records onto two pads, its video and then
//! its first AAC track as ADTS, so publisher k owns pads 2k and 2k+1.
//!
//! Pad lifecycle: the pad count is fixed at construction (`max-sessions`, the
//! linked pad count on a launch line). One acceptor binds each new publisher to
//! the first free pad and hands it to that pad's session; the pads then run
//! concurrently, so a slow handshake or a departing publisher on one never stalls
//! another. A publisher arriving with every pad busy is refused with `503 Service
//! Unavailable` rather than queued in the accept backlog. When a publisher
//! leaves, its pad is freed for the next one **without** an `Eos`: the pad's
//! downstream branch stays live and PTS continues forward across the handover, as
//! on the single-pad element. `Eos` is per pad and final: on `num-buffers` for
//! that pad, and on every remaining pad when the element stops.
//!
//! The pad sessions are polled concurrently in one task and push through a
//! channel the `run` loop drains into the outputs, since only one holder of the
//! [`MultiOutputSink`] can exist.

use core::cell::Cell;
use core::future::Future;
use core::pin::Pin;
use core::time::Duration;

use alloc::boxed::Box;
use alloc::vec::Vec;

use std::net::{SocketAddr, TcpListener as StdTcpListener};

use tokio::sync::mpsc;

use g2g_core::element::BoxFuture;
use g2g_core::log::Target;
use g2g_core::query::LatencyReport;
use g2g_core::runtime::join_all;
use g2g_core::{
    g2g_error, Caps, G2gError, MultiOutputSink, MultiOutputSource, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec,
};

use crate::filesink::io_err;
use crate::padforward::{forward_pads, PadSink, PAD_QUEUE};
use crate::rtpdepay::ADTS_AAC_CAPS;
use crate::rtpjitter::JitterConfig;
use crate::rtspingest::{
    end_session, finish_pads, handshake, inactive_for, ingest_pads, ingest_property_table,
    pad_outcomes, receive_session, refuse_one, IngestFormat, IngestServer, PadOutcomes, SessionEnd,
};

/// # Example
///
/// ```no_run
/// use g2g_plugins::rtspserversrcn::RtspServerSrcN;
///
/// let src = RtspServerSrcN::new("0.0.0.0:8554".parse().unwrap(), 4)
///     .with_video_size(1920, 1080)
///     .with_framerate(30);
/// ```
#[derive(Debug)]
pub struct RtspServerSrcN {
    server: IngestServer,
    // the output pad count, the linked pad count on a launch line
    outputs: usize,
    // set by `max-sessions`, which then fixes the pad count whatever `audio` is set to
    max_sessions: Option<usize>,
    // each publisher's AAC track rides the pad after its video pad
    audio: bool,
    /// Publishers that reached RECORD, and connections refused (503) because
    /// every pad was busy. Readable once `run` returns.
    sessions_served: u64,
    sessions_refused: u64,
}

impl RtspServerSrcN {
    /// Listen for publishers on `rtsp_addr` (e.g. `0.0.0.0:8554`), serving up to
    /// `pads` of them at once, one per output pad.
    pub fn new(rtsp_addr: SocketAddr, pads: usize) -> Self {
        Self {
            server: IngestServer::new(rtsp_addr),
            outputs: pads.max(1),
            max_sessions: None,
            audio: false,
            sessions_served: 0,
            sessions_refused: 0,
        }
    }

    /// Use an already-bound listener (so a test can pick an ephemeral port).
    pub fn from_listener(listener: StdTcpListener, pads: usize) -> Result<Self, G2gError> {
        let addr = listener.local_addr().map_err(io_err)?;
        let mut source = Self::new(addr, pads);
        source.server.listener = Some(listener);
        Ok(source)
    }

    /// Set the RTP payload type and the base SSRC negotiated in SETUP. Each pad
    /// answers with its own SSRC derived from this one.
    pub fn with_rtp(mut self, payload_type: u8, ssrc: u32) -> Self {
        self.server.set_rtp(payload_type, ssrc);
        self
    }

    /// Declared output geometry (a negotiation hint; SPS is authoritative).
    pub fn with_video_size(mut self, width: u32, height: u32) -> Self {
        self.server.width = width;
        self.server.height = height;
        self
    }

    /// Declared output frame rate (a negotiation hint).
    pub fn with_framerate(mut self, fps: u32) -> Self {
        self.server.fps = fps;
        self
    }

    /// Stop each pad after `n` access units and emit EOS on it; the element ends
    /// once every pad has (0 emits EOS on every pad without receiving). Without
    /// this the source runs until downstream shuts down (RTP has no in-band end
    /// marker).
    pub fn with_frame_limit(mut self, n: u64) -> Self {
        self.server.frame_limit = n;
        self
    }

    /// Tune the receive-side jitter buffer for every pad: hold a gap up to
    /// `max_hold_ms` before declaring it lost, buffering at most `max_depth`
    /// packets. A `max_depth` of 0 disables reordering (in-order passthrough).
    pub fn with_jitter(mut self, max_hold_ms: u64, max_depth: usize) -> Self {
        self.server.recv.jitter = JitterConfig::new(max_hold_ms, max_depth);
        self
    }

    /// Enable RTCP receiver reports (every `rr_interval_ms`, 0 disables) and
    /// Generic NACK (when `nack`) on each session's RTP socket. Off by default:
    /// it is only useful once the publisher muxes RTCP onto the RTP port
    /// (RFC 5761), which a classic RTSP publisher does not do.
    pub fn with_rtcp(mut self, rr_interval_ms: u64, nack: bool) -> Self {
        self.server.recv.rtcp_rr_interval_ms = rr_interval_ms;
        self.server.recv.nack_enabled = nack;
        self
    }

    /// Serve `n` publishers concurrently, each on its own output pads. Takes
    /// effect on the next run; on a launch line the pad count is the number of
    /// linked pads.
    pub fn with_max_sessions(mut self, n: usize) -> Self {
        self.max_sessions = Some(n.max(1));
        self
    }

    /// Record each publisher's first AAC track, as ADTS, on the pad after its
    /// video pad.
    pub fn with_audio(mut self, audio: bool) -> Self {
        self.audio = audio;
        self
    }

    fn pads_per_publisher(&self) -> usize {
        1 + usize::from(self.audio)
    }

    fn publisher_formats(&self) -> Vec<IngestFormat> {
        let video = IngestFormat::Video(self.server.video_codec());
        if self.audio {
            alloc::vec![video, IngestFormat::Aac]
        } else {
            alloc::vec![video]
        }
    }

    /// Per-session inactivity timeout: a publisher that sends neither media nor a
    /// control request within it is torn down and its pad freed, so a peer that
    /// vanishes without closing its TCP connection cannot pin a pad. A zero
    /// duration disables reaping.
    pub fn with_session_timeout(mut self, timeout: Duration) -> Self {
        self.server.set_session_timeout(timeout);
        self
    }

    /// The TCP control port actually bound, once a listener exists (ephemeral
    /// lookup for tests).
    pub fn local_port(&self) -> Option<u16> {
        self.server.local_port()
    }

    /// Publishers that reached RECORD during the last `run`.
    pub fn sessions_served(&self) -> u64 {
        self.sessions_served
    }

    /// Publishers refused with 503 because every pad was busy.
    pub fn sessions_refused(&self) -> u64 {
        self.sessions_refused
    }
}

/// Serve one publisher's pads, starting at `first_port`: take each publisher the
/// acceptor binds to them, drive the handshake, receive until that publisher
/// leaves, then free the pads for the next one. Returns, per pad, the access
/// units it emitted and whether it already pushed its `Eos` (the `num-buffers`
/// path does).
async fn publisher_worker(
    first_port: usize,
    formats: &[IngestFormat],
    mut inbox: mpsc::Receiver<tokio::net::TcpStream>,
    busy: &Cell<bool>,
    served: &Cell<u64>,
    server: &IngestServer,
    tx: g2g_core::runtime::Sender<(usize, PipelinePacket)>,
) -> Result<PadOutcomes, G2gError> {
    let mut sinks: Vec<PadSink> = (first_port..first_port + formats.len())
        .map(|port| PadSink::new(port, tx.clone()))
        .collect();
    drop(tx);
    if server.frame_limit == 0 {
        for sink in &mut sinks {
            crate::numbuffers::finished_at_zero_limit(server.frame_limit, sink).await?;
        }
        return Ok(alloc::vec![(0, true); formats.len()]);
    }
    let activity = Cell::new(g2g_core::metrics::monotonic_ns());
    let frame_limit = server.frame_limit;
    let timeout_ns = server.session_timeout_ns;
    let mut pads = ingest_pads(&mut sinks, formats, &activity, server.frame_period_ns());

    loop {
        let Some(control) = inbox.recv().await else {
            return Ok(pad_outcomes(&pads, frame_limit)); // no further publisher can arrive
        };
        activity.set(g2g_core::metrics::monotonic_ns());
        let session = tokio::select! {
            r = handshake(control, server.responder(first_port), &activity) => r?,
            _ = inactive_for(&activity, timeout_ns) => None,
        };
        let Some(session) = session else {
            busy.set(false); // gone before RECORD: the pad is free again
            continue;
        };
        served.set(served.get().saturating_add(1));

        let end = tokio::select! {
            r = receive_session(session, &mut pads, &server.recv, frame_limit, &activity) => r?,
            _ = inactive_for(&activity, timeout_ns) => SessionEnd::PeerGone,
        };
        match end {
            // `AccessUnitEmitter::push` already emitted the EOS of each pad at `num-buffers`.
            SessionEnd::Limit => return Ok(pad_outcomes(&pads, frame_limit)),
            SessionEnd::PeerGone => {
                end_session(&mut pads);
                busy.set(false);
            }
        }
    }
}

/// Accept publishers and bind each to the first free pad, handing the control
/// connection to that pad's session (the handshake runs there, so a slow
/// publisher never holds up the next accept). With every pad busy there is
/// nowhere to put a new publisher, so it is answered with `503 Service
/// Unavailable` (RFC 2326 §7.1.1) instead of sitting in the backlog. Loops
/// forever; the caller runs it alongside the pads and drops it when they finish.
async fn accept_loop(
    listener: &tokio::net::TcpListener,
    dispatch: &[mpsc::Sender<tokio::net::TcpStream>],
    busy: &[Cell<bool>],
    refused: &Cell<u64>,
) {
    loop {
        let Ok((sock, _peer)) = listener.accept().await else {
            // A listener that cannot accept right now must not spin the task.
            tokio::time::sleep(Duration::from_millis(10)).await;
            continue;
        };
        // Refusals answer on a detached task: one must not delay the next accept,
        // and a publisher that connected as a pad freed up still gets an answer
        // rather than a silently closed connection.
        match busy.iter().position(|b| !b.get()) {
            Some(port) => {
                busy[port].set(true);
                if let Err(gone) = dispatch[port].send(sock).await {
                    // That pad has finished for good (num-buffers), so it stays
                    // marked busy and is never picked again.
                    refused.set(refused.get().saturating_add(1));
                    tokio::spawn(refuse_one(gone.0));
                }
            }
            None => {
                refused.set(refused.get().saturating_add(1));
                tokio::spawn(refuse_one(sock));
            }
        }
    }
}

static SRCN_PROPS: &[PropertySpec] = ingest_property_table!(
    address: "IP to listen for RTSP publishers on",
    ssrc: "base RTP synchronization source id",
    num_buffers: "access units to emit per pad then EOS (-1 = until downstream stops)",
    own: [
        PropertySpec::new(
            "max-sessions",
            PropKind::Uint,
            "publishers served at once, each on its own output pads (the linked pad count)",
        )
        .with_default("2")
        .with_range("1", "65535"),
        PropertySpec::new(
            "audio",
            PropKind::Bool,
            "record each publisher's first AAC track, as ADTS, on the pad after its video pad",
        )
        .with_default("false"),
    ],
);

impl MultiOutputSource for RtspServerSrcN {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    fn output_count(&self) -> usize {
        match self.max_sessions {
            Some(publishers) => publishers * self.pads_per_publisher(),
            None => self.outputs,
        }
    }

    /// Every video pad declares the same `encoding-name` hint caps; a downstream
    /// decoder corrects the geometry from the in-band SPS.
    fn output_caps(&self, output: usize) -> Result<Caps, G2gError> {
        if output >= self.output_count() {
            return Err(G2gError::CapsMismatch);
        }
        match self.publisher_formats()[output % self.pads_per_publisher()] {
            IngestFormat::Video(_) => Ok(self.server.caps()),
            IngestFormat::Aac => Ok(ADTS_AAC_CAPS),
        }
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(self.server.frame_period_ns(), None)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        SRCN_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "max-sessions" => {
                let n = value.as_uint().ok_or(PropError::Type)?;
                if n == 0 || n > u16::MAX as u64 {
                    return Err(PropError::Value);
                }
                self.max_sessions = Some(n as usize);
                Ok(())
            }
            "audio" => {
                self.audio = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            _ => self.server.set_property(name, value),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "max-sessions" => Some(PropValue::Uint(
                (self.output_count() / self.pads_per_publisher()) as u64,
            )),
            "audio" => Some(PropValue::Bool(self.audio)),
            _ => self.server.get_property(name),
        }
    }

    /// Bind the listener, then run one accept loop and N pad sessions
    /// concurrently, draining what the pads receive into their outputs. Ends when
    /// every pad has hit `num-buffers` (or downstream stops), emitting the `Eos`
    /// each pad has not already sent.
    fn run<'a>(&'a mut self, out: &'a mut dyn MultiOutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let listener = self.server.take_listener()?;

            let outputs = self.output_count();
            let pads_per_publisher = self.pads_per_publisher();
            if !outputs.is_multiple_of(pads_per_publisher) {
                g2g_error!(
                    Target::category("rtspserversrcn"),
                    "audio=true takes two pads per publisher, but {outputs} pads are linked"
                );
                return Err(G2gError::NotConfigured);
            }
            let publishers = outputs / pads_per_publisher;
            let formats = self.publisher_formats();
            let busy: Vec<Cell<bool>> = (0..publishers).map(|_| Cell::new(false)).collect();
            let served = Cell::new(0u64);
            let refused = Cell::new(0u64);

            // Per-pad handover of an accepted control connection, and the shared
            // channel every pad pushes its packets onto.
            let mut dispatch = Vec::with_capacity(publishers);
            let mut inboxes = Vec::with_capacity(publishers);
            for _ in 0..publishers {
                let (tx, rx) = mpsc::channel::<tokio::net::TcpStream>(1);
                dispatch.push(tx);
                inboxes.push(rx);
            }
            let (tx, rx) =
                g2g_core::runtime::bounded::<(usize, PipelinePacket)>(PAD_QUEUE * outputs);
            let workers: Vec<BoxFuture<'_, Result<PadOutcomes, G2gError>>> = inboxes
                .into_iter()
                .enumerate()
                .map(|(publisher, inbox)| {
                    Box::pin(publisher_worker(
                        publisher * pads_per_publisher,
                        &formats,
                        inbox,
                        &busy[publisher],
                        &served,
                        &self.server,
                        tx.clone(),
                    )) as BoxFuture<'_, _>
                })
                .collect();
            // Only the pads hold senders now, so the drain ends when they do.
            drop(tx);

            // The pads are the producers; the acceptor only feeds them, so it is
            // dropped once every pad has finished.
            let producers = async {
                tokio::select! {
                    outcomes = join_all(workers) => outcomes,
                    _ = accept_loop(&listener, &dispatch, &busy, &refused) => {
                        unreachable!("the acceptor never ends")
                    }
                }
            };

            let result: Result<u64, G2gError> = async {
                let outcomes = forward_pads(producers, &rx, out).await?;
                let mut all_outcomes = Vec::with_capacity(outputs);
                for outcome in outcomes {
                    all_outcomes.extend(outcome?);
                }
                finish_pads(all_outcomes, out).await
            }
            .await;

            self.sessions_served = served.get();
            self.sessions_refused = refused.get();
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::VideoCodec;

    fn src(pads: usize) -> RtspServerSrcN {
        RtspServerSrcN::new("0.0.0.0:8554".parse().unwrap(), pads)
    }

    #[test]
    fn pads_are_output_ports() {
        let s = src(3);
        assert_eq!(s.output_count(), 3);
        assert!(matches!(
            s.output_caps(2),
            Ok(Caps::CompressedVideo {
                codec: VideoCodec::H264,
                ..
            })
        ));
        assert!(s.output_caps(3).is_err());
        // A pad count of zero would leave the element with no output at all.
        assert_eq!(src(0).output_count(), 1);
    }

    #[test]
    fn audio_gives_each_publisher_a_video_pad_then_an_aac_pad() {
        let s = src(4).with_audio(true);
        let caps: Vec<Caps> = (0..s.output_count())
            .map(|port| s.output_caps(port).unwrap())
            .collect();
        assert_eq!(
            caps,
            [
                s.server.caps(),
                ADTS_AAC_CAPS,
                s.server.caps(),
                ADTS_AAC_CAPS
            ]
        );
        assert_eq!(s.get_property("max-sessions"), Some(PropValue::Uint(2)));
    }

    #[test]
    fn max_sessions_counts_publishers_whichever_property_comes_first() {
        const PUBLISHERS: u64 = 3;
        let mut audio_last = src(1);
        audio_last
            .set_property("max-sessions", PropValue::Uint(PUBLISHERS))
            .unwrap();
        audio_last
            .set_property("audio", PropValue::Bool(true))
            .unwrap();
        let mut audio_first = src(1);
        audio_first
            .set_property("audio", PropValue::Bool(true))
            .unwrap();
        audio_first
            .set_property("max-sessions", PropValue::Uint(PUBLISHERS))
            .unwrap();
        assert_eq!(audio_last.output_count(), 2 * PUBLISHERS as usize);
        assert_eq!(audio_first.output_count(), 2 * PUBLISHERS as usize);
    }

    #[test]
    fn each_pad_gets_its_own_session_identity() {
        let server = src(2).with_rtp(96, 0x1234_5678).server;
        assert_ne!(
            server.responder(0).session_id(),
            server.responder(1).session_id()
        );
    }
}
