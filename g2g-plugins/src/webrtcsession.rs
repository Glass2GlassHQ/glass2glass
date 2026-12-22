// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Multi-track WebRTC egress session (`WebRtcSessionSink`): publishes a video
//! **and** an audio track over a single WHIP PeerConnection, the `webrtcbin`
//! analog for A/V-on-one-connection. Where [`crate::webrtcsink::WebRtcSink`] is
//! one track per element (one `Rtc` per element), this owns one `Rtc` carrying
//! both a video m-line (any carried codec) and an Opus audio m-line, so the two share one
//! ICE/DTLS/SRTP session, one WHIP handshake, and one bundle.
//!
//! Shape: a [`MultiInputElement`] (input 0 + input 1) driven by the terminal
//! fan-in runner [`run_fanin_session`](g2g_core::runtime::run_fanin_session) (no
//! trailing sink, the session is the destination). Each input is negotiated
//! independently; the session reads the track (video codec vs Opus audio)
//! from each input's caps, so the pad order does not matter. On the first frame
//! it performs the WHIP handshake offering both send-only m-lines, then spawns a
//! task that owns the `Rtc` + `UdpSocket` and routes each access unit to the
//! matching track writer. STUN / TURN NAT traversal mirror `WebRtcSink`.
//!
//! Status: on-network validated against a local mediamtx, behind the
//! `webrtc` feature: A/V published over one PeerConnection and read back via
//! `WebRtcWhepSessionSrc` (`webrtc_av_session_loopback`), mediamtx logging the
//! path as `2 tracks (Opus, H264)`. Reverse signals (keyframe-request / BWE) are
//! not yet routed per-input through the multi-track runner, and bidirectional
//! sendrecv on one connection is a follow-up.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use std::net::SocketAddr;
use std::time::Instant;

use tokio::net::UdpSocket;
use tokio::sync::mpsc;

use str0m::change::SdpPendingOffer;
use str0m::crypto::from_feature_flags;
use str0m::media::{Direction, MediaKind, Mid, Pt, Rid};
use str0m::rtp::AbsCaptureTime;
use str0m::{Event, IceConnectionState, Input, Output, Rtc, RtcConfig};

use core::time::Duration;

use str0m::bwe::Bitrate;

use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, G2gError, HardwareError, MultiInputElement,
    OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec, ReverseChannel,
};

use crate::datachannel::DataChannelEnds;
use crate::filesink::io_err;
use crate::turn::{self, TurnSet};
use crate::webrtc_codec::{
    enable_tracks, frame_capture_time, sink_caps_alternatives, stamp_capture_time, Track,
    WebRtcVideoCodec,
};
use crate::webrtc_receive::UDP_RECV_BYTES;
use crate::webrtc_simulcast::{
    rids_high_to_low, send_simulcast, KeyframeRoutes, LayerAllocator, SimulcastPads,
};
use crate::webrtc_util::{
    add_host_candidate, drain_pacer, estimate_bps, feed_datagram, ice_restart, negotiate_over_http,
    select_host_ip, send_transmit, trickle_candidates, wait_rtc_timeout, ResourceHandle,
    TricklePatch, TurnConfig, ICE_RESTART_TIMEOUT, STUN_SERVER_PROP, TURN_PASS_PROP,
    TURN_SERVER_PROP, TURN_USER_PROP,
};
use crate::webrtcdata::{stage_outgoing, DataChannelLane};

/// Default bounded depth of the element->session media channel (per direction).
const DEFAULT_QUEUE_DEPTH: usize = 256;

/// One encoded access unit handed to the session task, tagged with its track
/// (and simulcast rid, when layered) so the task picks the matching writer.
#[derive(Debug)]
struct MediaUnit {
    track: Track,
    rid: Option<Rid>,
    pts_ns: u64,
    capture_time: Option<AbsCaptureTime>,
    data: Vec<u8>,
}

/// Multi-track WHIP-publishing WebRTC egress session. See the module docs.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::webrtcsession::WebRtcSessionSink;
///
/// let sink = WebRtcSessionSink::new("http://127.0.0.1:8889/live/whip")
///     .with_bearer("secret-token")
///     .with_stun_server("stun.l.google.com:19302");
/// assert_eq!(sink.frames_sent(), 0);
/// ```
pub struct WebRtcSessionSink {
    whip_url: String,
    bearer: Option<String>,
    stun_server: Option<String>,
    turn_server: Option<String>,
    turn_user: String,
    turn_pass: String,
    queue_depth: usize,
    /// Aggregate send-bitrate cap (bits/second, 0 = uncapped) for the simulcast
    /// layer allocator, as on `LiveKitSink`.
    max_send_bitrate: u64,
    /// Video-layer / audio pad bookkeeping (shared with `LiveKitSink`); the
    /// per-input reverse channels live here.
    pads: SimulcastPads,
    /// Per-input wire target `(track, rid)`, resolved in `start_session`.
    pad_wire: Vec<Option<(Track, Option<Rid>)>>,
    /// Set on the first frame, after the WHIP handshake spawns the session task.
    tx: Option<mpsc::Sender<MediaUnit>>,
    /// WHIP resource URL, so the element DELETEs it synchronously on EOS (RFC
    /// 9725 teardown); the detached task cannot reliably finish a DELETE on clean
    /// end. Shared with the task, which tears down instead when the session ends
    /// first, so exactly one DELETE goes out. See `WebRtcSink`.
    resource: ResourceHandle,
    frames_sent: u64,
    data_channel: Option<DataChannelLane>,
}

impl core::fmt::Debug for WebRtcSessionSink {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WebRtcSessionSink")
            .field("whip_url", &self.whip_url)
            .field("tracks", &self.pads.tracks)
            .field("frames_sent", &self.frames_sent)
            .finish()
    }
}

impl WebRtcSessionSink {
    /// Publish A/V to the given WHIP endpoint over one PeerConnection. Two input
    /// pads: connect the video stream to one and the Opus audio stream to
    /// the other (either order, the track kind is read from the caps).
    pub fn new(whip_url: impl Into<String>) -> Self {
        let mut pads = SimulcastPads::new();
        // The A/V session's historical shape: one video + one audio pad.
        pads.set_audio(true);
        let n = pads.input_count();
        Self {
            whip_url: whip_url.into(),
            bearer: None,
            stun_server: None,
            turn_server: None,
            turn_user: String::new(),
            turn_pass: String::new(),
            queue_depth: DEFAULT_QUEUE_DEPTH,
            max_send_bitrate: 0,
            pads,
            pad_wire: alloc::vec![None; n],
            tx: None,
            resource: ResourceHandle::default(),
            frames_sent: 0,
            data_channel: None,
        }
    }

    /// Publish the video as `layers` simulcast layers on one m-line (each an
    /// input pad, pad 0 = highest resolution), alongside the audio pad. Two or
    /// more layers offer `a=rid`/`a=simulcast`, exactly as on `LiveKitSink`.
    /// NOTE: the receiving WHIP server must support simulcast ingest
    /// (mediamtx does not).
    pub fn with_simulcast(mut self, layers: usize) -> Self {
        self.pads.set_video_layers(layers);
        self.pad_wire = alloc::vec![None; self.pads.input_count()];
        self
    }

    /// Shape by bare input-pad count (the launch-registry fan-in path): track
    /// kinds are read from each pad's caps, video pads group as simulcast
    /// layers in pad order (pad 0 = highest resolution).
    pub fn with_inputs(mut self, n: usize) -> Self {
        self.pads.set_pad_count(n);
        self.pad_wire = alloc::vec![None; self.pads.input_count()];
        self
    }

    /// Cap the aggregate send bitrate (bits/second, 0 = uncapped) budgeted by
    /// the simulcast layer allocator.
    pub fn with_max_send_bitrate(mut self, bps: u64) -> Self {
        self.max_send_bitrate = bps;
        self
    }

    pub fn open_data_channel(&mut self, label: impl Into<String>) -> DataChannelEnds {
        let (application, lane) = DataChannelLane::open(label);
        self.data_channel = Some(lane);
        application
    }

    /// Attach a bearer token for the WHIP POST.
    pub fn with_bearer(mut self, token: impl Into<String>) -> Self {
        self.bearer = Some(token.into());
        self
    }

    /// Set a STUN server (`host:port`) for ICE NAT traversal (see `WebRtcSink`).
    pub fn with_stun_server(mut self, server: impl Into<String>) -> Self {
        self.stun_server = Some(server.into());
        self
    }

    /// Set a TURN relay (`host:port`) + long-term credentials (see `WebRtcSink`).
    pub fn with_turn_server(
        mut self,
        server: impl Into<String>,
        username: impl Into<String>,
        password: impl Into<String>,
    ) -> Self {
        self.turn_server = Some(server.into());
        self.turn_user = username.into();
        self.turn_pass = password.into();
        self
    }

    /// Access units handed to the session so far.
    pub fn frames_sent(&self) -> u64 {
        self.frames_sent
    }

    /// True once every input pad has been configured (so both track kinds are
    /// known and the offer can carry both m-lines).
    fn all_configured(&self) -> bool {
        self.pads.all_configured()
    }

    /// Build the `Rtc` with one m-line per configured track, do the WHIP
    /// offer/answer, and spawn the session task. Runs on the first frame.
    async fn start_session(&mut self) -> Result<(), G2gError> {
        let host_ip = select_host_ip();
        let socket = UdpSocket::bind((host_ip, 0)).await.map_err(io_err)?;
        let local = socket.local_addr().map_err(io_err)?;

        // One send-only m-line per distinct track kind present on the inputs;
        // the video layers group as rid-tagged simulcast on one m-line (M723).
        let video_inputs = self.pads.video_inputs();
        let layers = self.pads.layers();
        let rids = rids_high_to_low(video_inputs.len());
        let simulcast = layers.len() >= 2;
        let has_video = !video_inputs.is_empty();
        // Derived from the configured caps (not the builder shape), so the
        // bare-pad-count launch path works too (M725).
        let has_audio = self.pads.audio_input().is_some();
        // Simulcast enables BWE so the aggregate estimate can budget the layer
        // set; the estimate is clamped to `max-send-bitrate` when set.
        let bwe_init = simulcast.then(|| {
            Bitrate::bps(LayerAllocator::new(&layers, self.max_send_bitrate).initial_bps())
        });

        // Every layer rides one m-line, so the video pads must share a codec.
        self.pads.video_codec()?;
        // Enable each configured track's codec so one Rtc carries them all.
        let config = RtcConfig::new()
            .set_crypto_provider(Arc::new(from_feature_flags()))
            .clear_codecs()
            .enable_bwe(bwe_init);
        let mut rtc = enable_tracks(config, self.pads.tracks()).build(Instant::now());

        // Trickle ICE: the offer carries the host candidate only; reflexive /
        // relay candidates are gathered after the POST and trickled by PATCH.
        add_host_candidate(&mut rtc, &socket)?;
        let (offer_sdp, pending, video_mid, audio_mid): (
            String,
            SdpPendingOffer,
            Option<Mid>,
            Option<Mid>,
        ) = {
            let mut api = rtc.sdp_api();
            let video_mid = has_video.then(|| {
                api.add_media(
                    MediaKind::Video,
                    Direction::SendOnly,
                    None,
                    None,
                    // One m-line groups every layer as a rid-tagged simulcast
                    // stream (`None` for a plain single stream), M723.
                    send_simulcast(&layers),
                )
            });
            let audio_mid = has_audio
                .then(|| api.add_media(MediaKind::Audio, Direction::SendOnly, None, None, None));
            if let Some(lane) = &self.data_channel {
                lane.add_to_offer(&mut api);
            }
            let (offer, pending) = api
                .apply()
                .ok_or(G2gError::Hardware(HardwareError::Other))?;
            (offer.to_sdp_string(), pending, video_mid, audio_mid)
        };

        let session = negotiate_over_http(
            &mut rtc,
            pending,
            &self.whip_url,
            self.bearer.as_deref(),
            &offer_sdp,
        )
        .await?;

        // Gather reflexive / relay candidates and trickle them to the resource.
        let turn: TurnSet = trickle_candidates(
            &mut rtc,
            &socket,
            &offer_sdp,
            &session,
            self.bearer.as_deref(),
            self.stun_server.as_deref(),
            TurnConfig {
                server: self.turn_server.as_deref(),
                user: &self.turn_user,
                pass: &self.turn_pass,
            },
        )
        .await;

        // Per-(mid,rid) keyframe routes + per-layer reverse channels, so a
        // remote PLI or the allocator's per-layer target reaches exactly the
        // source feeding that layer (the LiveKit sink's model, M723).
        let mut routes = KeyframeRoutes::new();
        let mut layer_reverse: Vec<(Option<Rid>, ReverseChannel)> = Vec::new();
        for (li, &i) in video_inputs.iter().enumerate() {
            if let (Some(mid), Some(track)) = (video_mid, self.pads.tracks[i]) {
                let rid = simulcast.then(|| Rid::from(rids[li]));
                self.pad_wire[i] = Some((track, rid));
                routes.push(mid, rid, self.pads.reverse[i].clone());
                layer_reverse.push((rid, self.pads.reverse[i].clone()));
            }
        }
        if let Some(ai) = self.pads.audio_input() {
            if let Some(mid) = audio_mid {
                self.pad_wire[ai] = Some((Track::Audio, None));
                routes.push(mid, None, self.pads.reverse[ai].clone());
            }
        }
        let allocator = simulcast.then(|| LayerAllocator::new(&layers, self.max_send_bitrate));

        // One handle for the resource, shared by the element (clean-EOS DELETE)
        // and the session task (disconnect / error teardown).
        self.resource = ResourceHandle::new(session.resource);
        let (tx, rx) = mpsc::channel::<MediaUnit>(self.queue_depth);
        tokio::spawn(run_session(SessionArgs {
            rtc,
            socket,
            local,
            video_mid,
            audio_mid,
            keyframe_routes: routes,
            layer_reverse,
            allocator,
            turn,
            resource: self.resource.clone(),
            etag: session.etag,
            bearer: self.bearer.clone(),
            rx,
            data_channel: self.data_channel.take(),
        }));
        self.tx = Some(tx);
        Ok(())
    }
}

/// Settable properties, mirroring `WebRtcSink` (so a `gst-launch` line can target
/// a server without the builder).
static WEBRTCSESSION_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "location",
        PropKind::Str,
        "WHIP endpoint URL to publish A/V to",
    ),
    PropertySpec::new(
        "auth-token",
        PropKind::Str,
        "optional Authorization: Bearer token",
    ),
    STUN_SERVER_PROP,
    TURN_SERVER_PROP,
    TURN_USER_PROP,
    TURN_PASS_PROP,
    PropertySpec::new(
        "max-send-bitrate",
        PropKind::Uint,
        "aggregate send-bitrate cap in bits/second budgeted by the simulcast layer allocator (0 = uncapped)",
    ),
];

fn h264_any() -> Caps {
    WebRtcVideoCodec::H264.caps_any()
}

impl MultiInputElement for WebRtcSessionSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Copies each frame's bytes into the media unit it hands the session task,
    /// so every pad takes system frames only. The allocation cascade turns that
    /// into a download demand on a GPU encoder.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        self.pads.input_count()
    }

    fn metadata(&self) -> g2g_core::ElementMetadata {
        g2g_core::ElementMetadata::new(
            "WebRTC session sink",
            "Sink/Network/WebRTC",
            "Publishes a multi-track WHIP session (video simulcast layers + audio) via str0m",
            crate::AARON_BOXER,
        )
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match Track::from_caps(upstream_caps) {
            Some(_) => Ok(upstream_caps.clone()),
            None => Err(G2gError::CapsMismatch),
        }
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::from_alternatives(sink_caps_alternatives()))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        self.pads.configure(input, absolute_caps)?;
        Ok(ConfigureOutcome::Accepted)
    }

    /// Terminal session: there is no merged output (the network is the
    /// destination), so this is never consulted by `run_fanin_session`. A
    /// placeholder keeps the trait total for any muxer-style wiring.
    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(h264_any())
    }

    fn reverse_channel(&self, input: usize) -> Option<ReverseChannel> {
        self.pads.reverse.get(input).cloned()
    }

    fn is_terminal(&self) -> bool {
        true
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    // Start the session once every track is known (so the offer
                    // carries both m-lines), on the first frame from any input.
                    if self.tx.is_none() {
                        if !self.all_configured() {
                            return Err(G2gError::NotConfigured);
                        }
                        self.start_session().await?;
                    }
                    let (track, rid) = self
                        .pad_wire
                        .get(input)
                        .copied()
                        .flatten()
                        .ok_or(G2gError::NotConfigured)?;
                    let unit = MediaUnit {
                        track,
                        rid,
                        pts_ns: frame.timing.pts_ns,
                        capture_time: frame_capture_time(&frame),
                        data: slice.to_vec(),
                    };
                    if let Some(tx) = &self.tx {
                        tx.send(unit).await.map_err(|_| G2gError::Shutdown)?;
                    }
                    self.frames_sent += 1;
                }
                // Clean end: DELETE the WHIP resource (RFC 9725 teardown) here in
                // the element so it completes before the runtime tears the session
                // task down (as for `WebRtcSink`).
                PipelinePacket::Eos => {
                    self.resource.delete_once(self.bearer.as_deref()).await;
                }
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Flush => {}
                PipelinePacket::Segment(_) => {}
                // future PipelinePacket variants: no-op (terminal sink).
                _ => {}
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        WEBRTCSESSION_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "location" | "whip-url" => {
                self.whip_url = value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            "auth-token" => {
                let t = value.as_str().ok_or(PropError::Type)?;
                self.bearer = if t.is_empty() { None } else { Some(t.into()) };
                Ok(())
            }
            "stun-server" => {
                let s = value.as_str().ok_or(PropError::Type)?;
                self.stun_server = if s.is_empty() { None } else { Some(s.into()) };
                Ok(())
            }
            "turn-server" => {
                let s = value.as_str().ok_or(PropError::Type)?;
                self.turn_server = if s.is_empty() { None } else { Some(s.into()) };
                Ok(())
            }
            "turn-user" => {
                self.turn_user = value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            "turn-pass" => {
                self.turn_pass = value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            "max-send-bitrate" => {
                self.max_send_bitrate = value.as_uint().ok_or(PropError::Type)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "location" | "whip-url" => Some(PropValue::Str(self.whip_url.clone())),
            "auth-token" => Some(PropValue::Str(self.bearer.clone().unwrap_or_default())),
            "stun-server" => Some(PropValue::Str(self.stun_server.clone().unwrap_or_default())),
            "turn-server" => Some(PropValue::Str(self.turn_server.clone().unwrap_or_default())),
            "turn-user" => Some(PropValue::Str(self.turn_user.clone())),
            "turn-pass" => Some(PropValue::Str(self.turn_pass.clone())),
            "max-send-bitrate" => Some(PropValue::Uint(self.max_send_bitrate)),
            _ => None,
        }
    }
}

/// Everything the spawned session task owns.
struct SessionArgs {
    rtc: Rtc,
    socket: UdpSocket,
    local: SocketAddr,
    video_mid: Option<Mid>,
    audio_mid: Option<Mid>,
    /// Per-(mid, rid) keyframe routing to each layer's reverse channel.
    keyframe_routes: KeyframeRoutes,
    /// Per video layer `(rid, reverse channel)` for BWE targets.
    layer_reverse: Vec<(Option<Rid>, ReverseChannel)>,
    /// Simulcast layer allocator (`None` for a single video stream).
    allocator: Option<LayerAllocator>,
    turn: TurnSet,
    resource: ResourceHandle,
    etag: Option<String>,
    bearer: Option<String>,
    rx: mpsc::Receiver<MediaUnit>,
    data_channel: Option<DataChannelLane>,
}

/// The sans-IO driving loop for the multi-track session: owns the `Rtc` + socket,
/// drains `poll_output` (routing relay datagrams through TURN, per-(mid,rid) PLI
/// and per-layer BWE targets back to the sources), and routes each incoming
/// `MediaUnit` to its track writer (rid-tagged for a simulcast layer). Mirrors
/// the LiveKit sink's loop with WHIP signalling (HTTP PATCH trickle / restart)
/// instead of a WebSocket.
async fn run_session(mut a: SessionArgs) {
    let mut buf = alloc::vec![0u8; UDP_RECV_BYTES];
    // Negotiated payload type per track, discovered once each writer exists.
    let mut video_pt: Option<Pt> = None;
    let mut audio_pt: Option<Pt> = None;
    let mut refresh_at = Instant::now() + turn::REFRESH_INTERVAL;
    let mut disconnected_since: Option<Instant> = None;
    // Re-tick the allocator with the last estimate (BWE only emits deltas and
    // retargeted encoders settle exactly on it, freezing the hysteresis).
    let mut last_estimate: Option<u64> = None;
    let mut alloc_tick = Instant::now() + Duration::from_secs(1);

    loop {
        if a.data_channel
            .as_mut()
            .is_some_and(|lane| lane.flush(&mut a.rtc).is_err())
        {
            a.resource.delete_once(a.bearer.as_deref()).await;
            return;
        }
        let deadline = loop {
            match a.rtc.poll_output() {
                // after a DTLS close_notify str0m returns a timeout that never fires
                Ok(Output::Timeout(_)) if !a.rtc.is_alive() => {
                    a.resource.delete_once(a.bearer.as_deref()).await;
                    return;
                }
                Ok(Output::Timeout(t)) => break t,
                Ok(Output::Transmit(t)) => send_transmit(&a.socket, &mut a.turn, &t).await,
                Ok(Output::Event(Event::IceConnectionStateChange(state))) => match state {
                    IceConnectionState::Disconnected => {
                        disconnected_since.get_or_insert_with(Instant::now);
                    }
                    IceConnectionState::Connected | IceConnectionState::Completed => {
                        disconnected_since = None;
                    }
                    _ => {}
                },
                // Remote PLI: only the named (mid, rid) layer's source is asked
                // for an IDR.
                Ok(Output::Event(Event::KeyframeRequest(req))) => {
                    a.keyframe_routes.request_keyframe(req.mid, req.rid);
                }
                // Congestion-control estimate (whole-connection): budget the
                // simulcast layer set and hand each layer its share (0 = shed
                // idle); a single stream gets the whole estimate.
                Ok(Output::Event(Event::EgressBitrateEstimate(kind))) => {
                    let bps = estimate_bps(&kind);
                    match (bps, a.allocator.as_mut()) {
                        (Some(bps), Some(alloc)) => {
                            last_estimate = Some(bps);
                            let _ = alloc.update(Instant::now(), bps);
                            send_layer_targets(alloc, bps, &a.layer_reverse);
                        }
                        (Some(bps), None) => {
                            if let Some((_, rc)) = a.layer_reverse.first() {
                                rc.set_bitrate(bps.min(u32::MAX as u64) as u32);
                            }
                        }
                        _ => {}
                    }
                }
                Ok(Output::Event(
                    event @ (Event::ChannelOpen(..)
                    | Event::ChannelData(_)
                    | Event::ChannelClose(_)),
                )) => {
                    if let Some(lane) = &mut a.data_channel {
                        lane.handle_event(event);
                    }
                }
                Ok(Output::Event(_)) => {}
                Err(_) => {
                    a.resource.delete_once(a.bearer.as_deref()).await;
                    return;
                }
            }
        };

        // Sustained ICE disconnect: attempt an ICE restart against the resource.
        if disconnected_since.is_some_and(|t| t.elapsed() >= ICE_RESTART_TIMEOUT) {
            disconnected_since = None;
            match a.resource.url().as_deref() {
                Some(res) => {
                    if !matches!(
                        ice_restart(&mut a.rtc, res, a.bearer.as_deref(), a.etag.as_deref()).await,
                        TricklePatch::Accepted
                    ) {
                        a.resource.delete_once(a.bearer.as_deref()).await;
                        return;
                    }
                }
                None => return,
            }
        }

        let mut timeout = deadline.saturating_duration_since(Instant::now());
        if let Some(lane) = &a.data_channel {
            timeout = lane.limit_timeout(timeout);
        }
        tokio::select! {
            () = stage_outgoing(&mut a.data_channel) => {}
            r = a.socket.recv_from(&mut buf) => {
                let Ok((n, source)) = r else {
                    a.resource.delete_once(a.bearer.as_deref()).await;
                    return;
                };
                if !feed_datagram(&mut a.rtc, &mut a.turn, a.local, &buf[..n], source) {
                    a.resource.delete_once(a.bearer.as_deref()).await;
                    return;
                }
            }
            // A closed channel = element drop. Normally the element already
            // deleted the resource on `Eos`, which makes the call below a no-op;
            // it still covers an element dropped without one.
            unit = a.rx.recv() => {
                let Some(unit) = unit else {
                    // Clean end: flush the pacer tail before dropping the socket.
                    drain_pacer(&mut a.rtc, &a.socket, &mut a.turn).await;
                    a.resource.delete_once(a.bearer.as_deref()).await;
                    return;
                };
                // Pick this unit's track writer (by mid), discovering the codec's
                // negotiated payload type on first use.
                let (mid, pt_slot) = match unit.track {
                    Track::Video(_) => (a.video_mid, &mut video_pt),
                    Track::Audio => (a.audio_mid, &mut audio_pt),
                };
                let Some(mid) = mid else { continue };
                if pt_slot.is_none() {
                    if let Some(writer) = a.rtc.writer(mid) {
                        *pt_slot = writer
                            .payload_params()
                            .find(|p| p.spec().codec == unit.track.codec())
                            .map(|p| p.pt());
                    }
                }
                // A starved simulcast layer is shed whole: skip its units.
                let layer_on = match (unit.rid, a.allocator.as_ref()) {
                    (Some(rid), Some(alloc)) => alloc.is_on(rid),
                    _ => true,
                };
                if let Some(p) = *pt_slot {
                    if !layer_on {
                        continue;
                    }
                    let rtp_time = unit.track.media_time(unit.pts_ns);
                    if let Some(writer) = a.rtc.writer(mid) {
                        // Tag the write with the layer's rid so str0m routes it
                        // to that simulcast stream's SSRC.
                        let writer = match unit.rid {
                            Some(rid) => writer.rid(rid),
                            None => writer,
                        };
                        let _ = stamp_capture_time(writer, unit.capture_time).write(
                            p,
                            Instant::now(),
                            rtp_time,
                            unit.data,
                        );
                    }
                }
            }
            _ = tokio::time::sleep_until(tokio::time::Instant::from_std(alloc_tick)), if a.allocator.is_some() && last_estimate.is_some() => {
                alloc_tick = Instant::now() + Duration::from_secs(1);
                if let (Some(alloc), Some(bps)) = (a.allocator.as_mut(), last_estimate) {
                    if alloc.update(Instant::now(), bps) {
                        send_layer_targets(alloc, bps, &a.layer_reverse);
                    }
                }
            }
            _ = tokio::time::sleep_until(tokio::time::Instant::from_std(refresh_at)), if !a.turn.is_empty() => {
                a.turn.refresh_all(&a.socket).await;
                refresh_at = Instant::now() + turn::REFRESH_INTERVAL;
            }
            _ = wait_rtc_timeout(timeout) => {
                if a.rtc.handle_input(Input::Timeout(Instant::now())).is_err() {
                    a.resource.delete_once(a.bearer.as_deref()).await;
                    return;
                }
            }
        }
    }
}

/// Hand each video layer its share of the estimate (0 = shed-layer idle).
fn send_layer_targets(
    alloc: &LayerAllocator,
    bps: u64,
    layer_reverse: &[(Option<Rid>, ReverseChannel)],
) {
    for (rid, target) in alloc.targets(bps) {
        if let Some((_, rc)) = layer_reverse.iter().find(|(r, _)| *r == Some(rid)) {
            rc.set_bitrate(target);
        }
    }
}

#[cfg(test)]
mod simulcast_tests {
    use super::*;
    use crate::webrtc_codec::opus_caps;
    use g2g_core::{Dim, Rate, VideoCodec};

    #[test]
    fn with_simulcast_groups_layers_and_audio() {
        let mut s = WebRtcSessionSink::new("http://h/whip").with_simulcast(2);
        assert_eq!(s.input_count(), 3, "2 video layers + audio");
        let hi = Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        let lo = Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(320),
            height: Dim::Fixed(240),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        MultiInputElement::configure_pipeline(&mut s, 0, &hi).unwrap();
        MultiInputElement::configure_pipeline(&mut s, 1, &lo).unwrap();
        MultiInputElement::configure_pipeline(&mut s, 2, &opus_caps(2)).unwrap();
        assert!(s.all_configured());
        let layers = s.pads.layers();
        assert_eq!(layers.len(), 2);
        assert_eq!((layers[0].width, layers[0].height), (640, 480));
        assert_eq!((layers[1].width, layers[1].height), (320, 240));
        assert_eq!(s.pads.audio_input(), Some(2));
    }

    #[test]
    fn max_send_bitrate_is_a_property() {
        let mut s = WebRtcSessionSink::new("http://h/whip");
        MultiInputElement::set_property(&mut s, "max-send-bitrate", PropValue::Uint(400_000))
            .unwrap();
        assert_eq!(
            MultiInputElement::get_property(&s, "max-send-bitrate"),
            Some(PropValue::Uint(400_000))
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::webrtc_codec::opus_caps;
    use g2g_core::{Dim, Rate};

    #[test]
    fn two_inputs_take_video_and_audio_by_caps() {
        let mut s = WebRtcSessionSink::new("http://h/whip");
        assert_eq!(s.input_count(), 2);
        // Either pad order works; the track is read from the caps.
        assert!(s.configure_pipeline(0, &h264_any()).is_ok());
        assert!(s.configure_pipeline(1, &opus_caps(2)).is_ok());
        assert_eq!(
            s.pads.tracks,
            alloc::vec![
                Some(Track::Video(WebRtcVideoCodec::H264)),
                Some(Track::Audio)
            ]
        );
        assert!(s.all_configured());
    }

    #[test]
    fn per_input_reverse_channel_is_shared_with_the_runner() {
        // The fan-in runner obtains each input's reverse channel via
        // reverse_channel(i); a signal the session posts on its own handle must
        // be visible on that same (Arc-shared) channel, and each input's channel
        // is independent so a PLI for one track never fires the other's.
        let s = WebRtcSessionSink::new("http://h/whip");
        let rc0 = s.reverse_channel(0).expect("input 0 has a reverse channel");
        let rc1 = s.reverse_channel(1).expect("input 1 has a reverse channel");
        assert!(
            s.reverse_channel(2).is_none(),
            "no channel past the track count"
        );

        // The session posts a keyframe request for input 0; the runner-side
        // handle for input 0 sees it (once), input 1's does not.
        s.pads.reverse[0].request_keyframe();
        assert!(
            matches!(rc0.take(), Some(g2g_core::PushOutcome::Reconfigure(_))),
            "input 0's channel surfaces the keyframe request"
        );
        assert!(rc0.take().is_none(), "the request is consumed once");
        assert!(rc1.take().is_none(), "input 1's channel is untouched");

        // A BWE estimate posted for input 0 surfaces as a bitrate outcome.
        s.pads.reverse[0].set_bitrate(1_200_000);
        assert!(matches!(
            rc0.take(),
            Some(g2g_core::PushOutcome::Bitrate(1_200_000))
        ));
    }

    #[test]
    fn rejects_non_av_caps() {
        let s = WebRtcSessionSink::new("http://h/whip");
        let raw = Caps::RawVideo {
            format: g2g_core::RawVideoFormat::I420,
            width: Dim::Fixed(2),
            height: Dim::Fixed(2),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert_eq!(s.intercept_caps(0, &raw), Err(G2gError::CapsMismatch));
        assert!(s.intercept_caps(0, &h264_any()).is_ok());
        assert!(s.intercept_caps(1, &opus_caps(2)).is_ok());
    }

    #[test]
    fn properties_round_trip() {
        let mut s = WebRtcSessionSink::new("http://h/whip")
            .with_bearer("tok")
            .with_turn_server("relay:3478", "u", "p");
        assert_eq!(s.bearer.as_deref(), Some("tok"));
        assert_eq!(s.turn_server.as_deref(), Some("relay:3478"));
        s.set_property("location", PropValue::Str("http://srv/whip".into()))
            .unwrap();
        assert_eq!(
            s.get_property("location"),
            Some(PropValue::Str("http://srv/whip".into()))
        );
        s.set_property("stun-server", PropValue::Str("stun:3478".into()))
            .unwrap();
        assert_eq!(s.stun_server.as_deref(), Some("stun:3478"));
        assert_eq!(
            s.set_property("nope", PropValue::Str("x".into())),
            Err(PropError::Unknown)
        );
    }
}
