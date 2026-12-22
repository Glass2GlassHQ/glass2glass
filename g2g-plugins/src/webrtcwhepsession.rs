// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Multi-track WebRTC ingest session (`WebRtcWhepSessionSrc`): subscribes to a
//! WHEP endpoint and emits the received video (`video-codec`, H.264 by default) **and** Opus audio on two
//! output pads, from one PeerConnection. The receive-side mirror of
//! [`crate::webrtcsession::WebRtcSessionSink`], and the multi-track counterpart
//! of the one-track [`crate::webrtcwhepsrc::WebRtcWhepSrc`].
//!
//! Shape: a [`MultiOutputSource`] (output 0 = video, output 1 = Opus
//! audio) driven by the terminal fan-out runner
//! [`run_fanout_session`](g2g_core::runtime::run_fanout_session) (no upstream,
//! the session generates both streams from the network). It offers two recv-only
//! m-lines in the WHEP handshake, drives str0m's loop on a tokio `UdpSocket`, and
//! routes each `Event::MediaData` to the matching output by its `Mid` (video AUs
//! are Annex-B from str0m's depayloader; audio is forwarded as Opus packets).
//! STUN / TURN NAT traversal mirror [`crate::webrtcwhepsrc::WebRtcWhepSrc`].
//!
//! Status: on-network validated against a local mediamtx, behind the
//! `webrtc` feature: subscribes to a WHEP session publishing both tracks
//! (`webrtc_av_session_loopback`) and emits video + audio on its two outputs,
//! mediamtx logging the read as `2 tracks (H264, Opus)`.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use std::time::Instant;

use tokio::net::UdpSocket;

use str0m::crypto::from_feature_flags;
use str0m::media::{Direction, MediaData};
use str0m::{Event, IceConnectionState, Input, Output, RtcConfig};

use g2g_core::clock::ClockSync;
use g2g_core::query::LatencyReport;
use g2g_core::{
    Caps, G2gError, HardwareError, MultiOutputSink, MultiOutputSource, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec,
};

use crate::arrivalstamp::ArrivalStamp;
use crate::datachannel::DataChannelEnds;
use crate::filesink::io_err;
use crate::turn::{self, TurnSet};
use crate::webrtc_codec::{
    enable_tracks, get_video_codec_property, opus_caps, set_video_codec_property, Track,
    WebRtcVideoCodec, VIDEO_CODEC_PROP,
};
use crate::webrtc_receive::{capture_time_meta, media_capture_unix_ns, UDP_RECV_BYTES};
use crate::webrtc_stats::{WebRtcStatsHandle, STATS_INTERVAL};
use crate::webrtc_util::{
    add_host_candidate, delete_resource, feed_datagram, ice_restart, negotiate_over_http,
    select_host_ip, send_transmit, trickle_candidates, wait_rtc_timeout, TricklePatch, TurnConfig,
    ICE_RESTART_TIMEOUT, STUN_SERVER_PROP, TURN_PASS_PROP, TURN_SERVER_PROP, TURN_USER_PROP,
};
use crate::webrtcdata::{stage_outgoing, DataChannelLane};

/// Output port for the video track.
const VIDEO_PORT: usize = 0;
/// Output port for the Opus audio track.
const AUDIO_PORT: usize = 1;

/// Multi-track WHEP-subscribing WebRTC ingest session. See the module docs.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::webrtcwhepsession::WebRtcWhepSessionSrc;
///
/// let source = WebRtcWhepSessionSrc::new("https://example.com/whep")
///     .with_bearer("token")
///     .with_stun_server("stun.example.com:3478");
/// ```
pub struct WebRtcWhepSessionSrc {
    whep_url: String,
    bearer: Option<String>,
    stun_server: Option<String>,
    turn_server: Option<String>,
    turn_user: String,
    turn_pass: String,
    /// The video codec offered and emitted on output 0.
    video_codec: WebRtcVideoCodec,
    /// Stop after this many access units across both tracks and emit EOS
    /// (`u64::MAX` = unbounded). For tests / bounded runs.
    frame_limit: u64,
    stats: WebRtcStatsHandle,
    clock_sync: Option<ClockSync>,
    data_channel: Option<DataChannelLane>,
}

impl core::fmt::Debug for WebRtcWhepSessionSrc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WebRtcWhepSessionSrc")
            .field("whep_url", &self.whep_url)
            .finish()
    }
}

impl WebRtcWhepSessionSrc {
    /// Subscribe to the given WHEP endpoint, emitting video on output 0 and audio
    /// on output 1.
    pub fn new(whep_url: impl Into<String>) -> Self {
        Self {
            whep_url: whep_url.into(),
            bearer: None,
            stun_server: None,
            turn_server: None,
            turn_user: String::new(),
            turn_pass: String::new(),
            video_codec: WebRtcVideoCodec::default(),
            frame_limit: u64::MAX,
            stats: WebRtcStatsHandle::default(),
            clock_sync: None,
            data_channel: None,
        }
    }

    pub fn open_data_channel(&mut self, label: impl Into<String>) -> DataChannelEnds {
        let (application, lane) = DataChannelLane::open(label);
        self.data_channel = Some(lane);
        application
    }

    /// Live counters of the WHEP session, readable during the run.
    pub fn stats_handle(&self) -> WebRtcStatsHandle {
        self.stats.clone()
    }

    /// Offer video in `codec` instead of H.264 (the `video-codec` property).
    pub fn with_video_codec(mut self, codec: WebRtcVideoCodec) -> Self {
        self.video_codec = codec;
        self
    }

    /// Attach a bearer token for the WHEP POST.
    pub fn with_bearer(mut self, token: impl Into<String>) -> Self {
        self.bearer = Some(token.into());
        self
    }

    /// Set a STUN server (`host:port`) for ICE NAT traversal.
    pub fn with_stun_server(mut self, server: impl Into<String>) -> Self {
        self.stun_server = Some(server.into());
        self
    }

    /// Set a TURN relay (`host:port`) + long-term credentials.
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

    /// Stop after `n` access units across both tracks (then EOS on both). 0
    /// emits EOS without subscribing.
    pub fn with_frame_limit(mut self, n: u64) -> Self {
        self.frame_limit = n;
        self
    }
}

static WHEPSESSION_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "location",
        PropKind::Str,
        "WHEP endpoint URL to subscribe to",
    ),
    PropertySpec::new(
        "auth-token",
        PropKind::Str,
        "optional Authorization: Bearer token for the WHEP POST",
    ),
    STUN_SERVER_PROP,
    TURN_SERVER_PROP,
    TURN_USER_PROP,
    TURN_PASS_PROP,
    VIDEO_CODEC_PROP,
    crate::numbuffers::num_buffers_property(
        "access units across both tracks then EOS (-1 = unbounded)",
    ),
];

impl MultiOutputSource for WebRtcWhepSessionSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    fn output_count(&self) -> usize {
        2
    }

    fn output_caps(&self, output: usize) -> Result<Caps, G2gError> {
        match output {
            VIDEO_PORT => Ok(self.video_codec.caps_placeholder()),
            AUDIO_PORT => Ok(opus_caps(2)),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn properties(&self) -> &'static [PropertySpec] {
        WHEPSESSION_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name == "num-buffers" {
            return crate::numbuffers::set_num_buffers(&mut self.frame_limit, &value);
        }
        if name == "video-codec" {
            return set_video_codec_property(&mut self.video_codec, &value);
        }
        let v = value.as_str().ok_or(PropError::Type)?;
        // The optional fields take an empty string as "unset", so a launch line
        // can clear one without a separate property.
        let opt = || (!v.is_empty()).then(|| v.into());
        match name {
            "location" => self.whep_url = v.into(),
            "auth-token" => self.bearer = opt(),
            "stun-server" => self.stun_server = opt(),
            "turn-server" => self.turn_server = opt(),
            "turn-user" => self.turn_user = v.into(),
            "turn-pass" => self.turn_pass = v.into(),
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "location" => Some(PropValue::Str(self.whep_url.clone())),
            "auth-token" => Some(PropValue::Str(self.bearer.clone().unwrap_or_default())),
            "stun-server" => Some(PropValue::Str(self.stun_server.clone().unwrap_or_default())),
            "turn-server" => Some(PropValue::Str(self.turn_server.clone().unwrap_or_default())),
            "turn-user" => Some(PropValue::Str(self.turn_user.clone())),
            "turn-pass" => Some(PropValue::Str(self.turn_pass.clone())),
            "video-codec" => Some(get_video_codec_property(self.video_codec)),
            "num-buffers" => Some(crate::numbuffers::get_num_buffers(self.frame_limit)),
            _ => None,
        }
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(0, None)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn MultiOutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if crate::numbuffers::finished_at_zero_limit_multi(
                self.frame_limit,
                self.output_count(),
                out,
            )
            .await?
            {
                return Ok(0);
            }
            let mut data_channel = self.data_channel.take();
            let host_ip = select_host_ip();
            let socket = UdpSocket::bind((host_ip, 0)).await.map_err(io_err)?;
            let local = socket.local_addr().map_err(io_err)?;

            let video_codec = self.video_codec;
            let config = RtcConfig::new()
                .set_crypto_provider(alloc::sync::Arc::new(from_feature_flags()))
                .set_stats_interval(Some(STATS_INTERVAL))
                .clear_codecs();
            let mut rtc = enable_tracks(config, [Track::Video(video_codec), Track::Audio])
                .build(Instant::now());
            // Trickle ICE: the offer carries the host candidate only; reflexive /
            // relay candidates are gathered after the POST and trickled by PATCH.
            add_host_candidate(&mut rtc, &socket)?;

            // WHEP: offer recv-only video + audio m-lines, POST, apply answer.
            let (offer_sdp, pending, video_mid, audio_mid) = {
                let mut api = rtc.sdp_api();
                let video_mid = api.add_media(
                    str0m::media::MediaKind::Video,
                    Direction::RecvOnly,
                    None,
                    None,
                    None,
                );
                let audio_mid = api.add_media(
                    str0m::media::MediaKind::Audio,
                    Direction::RecvOnly,
                    None,
                    None,
                    None,
                );
                if let Some(lane) = &data_channel {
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
                &self.whep_url,
                self.bearer.as_deref(),
                &offer_sdp,
            )
            .await?;

            // Gather reflexive / relay candidates and trickle them to the resource.
            let mut turn: TurnSet = trickle_candidates(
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
            let resource = session.resource;
            let etag = session.etag;
            let bearer = self.bearer.clone();
            let mut disconnected_since: Option<Instant> = None;
            let mut refresh_at = Instant::now() + turn::REFRESH_INTERVAL;

            // Announce each output's caps before its first frame.
            out.push_to(
                VIDEO_PORT,
                PipelinePacket::CapsChanged(video_codec.caps_placeholder()),
            )
            .await?;
            out.push_to(AUDIO_PORT, PipelinePacket::CapsChanged(opus_caps(2)))
                .await?;

            let mut buf = alloc::vec![0u8; UDP_RECV_BYTES];
            let mut seq = 0u64;
            let mut stamp = ArrivalStamp::new(self.clock_sync.clone());
            // Emit EOS to both outputs, DELETE the WHEP resource (RFC 9725
            // teardown), and finish.
            macro_rules! finish {
                () => {{
                    if let Some(res) = resource.as_deref() {
                        delete_resource(res, bearer.as_deref()).await;
                    }
                    out.push_to(VIDEO_PORT, PipelinePacket::Eos).await?;
                    out.push_to(AUDIO_PORT, PipelinePacket::Eos).await?;
                    return Ok(seq);
                }};
            }

            loop {
                if data_channel
                    .as_mut()
                    .is_some_and(|lane| lane.flush(&mut rtc).is_err())
                {
                    finish!();
                }

                // (port, media) collected while draining poll_output.
                let mut frames: Vec<(usize, MediaData)> = Vec::new();
                let deadline = loop {
                    match rtc.poll_output() {
                        // after a DTLS close_notify str0m returns a timeout that never fires
                        Ok(Output::Timeout(_)) if !rtc.is_alive() => finish!(),
                        Ok(Output::Timeout(t)) => break t,
                        Ok(Output::Transmit(t)) => send_transmit(&socket, &mut turn, &t).await,
                        Ok(Output::Event(Event::MediaData(d))) => {
                            let port = if d.mid == video_mid {
                                VIDEO_PORT
                            } else if d.mid == audio_mid {
                                AUDIO_PORT
                            } else {
                                continue;
                            };
                            frames.push((port, d));
                        }
                        Ok(Output::Event(Event::IceConnectionStateChange(state))) => match state {
                            IceConnectionState::Disconnected => {
                                disconnected_since.get_or_insert_with(Instant::now);
                            }
                            IceConnectionState::Connected | IceConnectionState::Completed => {
                                disconnected_since = None;
                            }
                            _ => {}
                        },
                        Ok(Output::Event(
                            event @ (Event::ChannelOpen(..)
                            | Event::ChannelData(_)
                            | Event::ChannelClose(_)),
                        )) => {
                            if let Some(lane) = &mut data_channel {
                                lane.handle_event(event);
                            }
                        }
                        Ok(Output::Event(event)) => self.stats.record(&event),
                        Err(_) => finish!(),
                    }
                };

                // Sustained ICE disconnect: attempt an ICE restart; a server that
                // rejects it ends the source.
                if disconnected_since.is_some_and(|t| t.elapsed() >= ICE_RESTART_TIMEOUT) {
                    disconnected_since = None;
                    match resource.as_deref() {
                        Some(res) => {
                            if !matches!(
                                ice_restart(&mut rtc, res, bearer.as_deref(), etag.as_deref())
                                    .await,
                                TricklePatch::Accepted
                            ) {
                                finish!();
                            }
                        }
                        None => finish!(),
                    }
                }

                for (port, media) in frames {
                    let data = if port == VIDEO_PORT {
                        video_codec.pipeline_unit(&media.data)
                    } else {
                        media.data.to_vec()
                    };
                    let keyframe = port == VIDEO_PORT && video_codec.is_keyframe(&data);
                    let meta = capture_time_meta(media_capture_unix_ns(&media));
                    let frame = stamp.frame(data, keyframe, seq, meta);
                    out.push_to(port, PipelinePacket::DataFrame(frame)).await?;
                    seq += 1;
                    if seq >= self.frame_limit {
                        finish!();
                    }
                }

                let mut timeout = deadline.saturating_duration_since(Instant::now());
                if let Some(lane) = &data_channel {
                    timeout = lane.limit_timeout(timeout);
                }
                tokio::select! {
                    () = stage_outgoing(&mut data_channel) => {}
                    r = socket.recv_from(&mut buf) => {
                        let Ok((n, source)) = r else { finish!() };
                        let _ = feed_datagram(&mut rtc, &mut turn, local, &buf[..n], source);
                    }
                    _ = tokio::time::sleep_until(tokio::time::Instant::from_std(refresh_at)), if !turn.is_empty() => {
                        turn.refresh_all(&socket).await;
                        refresh_at = Instant::now() + turn::REFRESH_INTERVAL;
                    }
                    _ = wait_rtc_timeout(timeout) => {
                        let _ = rtc.handle_input(Input::Timeout(Instant::now()));
                    }
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::{AudioFormat, VideoCodec};

    #[test]
    fn two_outputs_video_then_audio() {
        let src = WebRtcWhepSessionSrc::new("http://h/whep");
        assert_eq!(src.output_count(), 2);
        assert!(matches!(
            src.output_caps(VIDEO_PORT),
            Ok(Caps::CompressedVideo {
                codec: VideoCodec::H264,
                ..
            })
        ));
        assert!(matches!(
            src.output_caps(AUDIO_PORT),
            Ok(Caps::Audio {
                format: AudioFormat::Opus,
                ..
            })
        ));
        assert!(src.output_caps(2).is_err());
    }

    #[test]
    fn video_codec_property_selects_the_video_output() {
        let mut src = WebRtcWhepSessionSrc::new("http://h/whep");
        src.set_property("video-codec", PropValue::Str("av1".into()))
            .unwrap();
        assert!(matches!(
            src.output_caps(VIDEO_PORT),
            Ok(Caps::CompressedVideo {
                codec: VideoCodec::Av1,
                ..
            })
        ));
        assert_eq!(
            src.get_property("video-codec"),
            Some(PropValue::Str("av1".into()))
        );
    }

    #[test]
    fn builders_set_fields() {
        let src = WebRtcWhepSessionSrc::new("http://h/whep")
            .with_bearer("tok")
            .with_turn_server("relay:3478", "u", "p")
            .with_frame_limit(20);
        assert_eq!(src.bearer.as_deref(), Some("tok"));
        assert_eq!(src.turn_server.as_deref(), Some("relay:3478"));
        assert_eq!(src.frame_limit, 20);
    }
}
