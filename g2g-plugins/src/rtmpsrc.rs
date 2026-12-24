// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! RTMP ingest source (RtmpSrc, `rtmp` feature): accepts one RTMP publisher
//! (ffmpeg / OBS pushing `rtmp://host/app/key`) over TCP and streams the demuxed
//! FLV byte stream downstream as `Caps::ByteStream{Flv}` for `flvdemux`, then
//! `Eos`. The [`rtmp`](crate::rtmp) sans-IO session does the protocol work
//! (handshake, chunk stream, AMF0 publish flow, audio/video -> FLV); this element
//! is the tokio TCP I/O around it.
//!
//! Scope: one publisher / one connection, the simple handshake, H.264 + AAC. The
//! socket is bound in `configure_pipeline` (or supplied pre-bound via
//! `from_listener` so a test can pick an ephemeral port) and promoted to a tokio
//! listener in `run`.
//!
//! With `location` set, the element instead connects to an RTMP server and
//! plays that stream, as gst's `rtmpsrc` does, through
//! [`RtmpPlayer`](crate::rtmp::RtmpPlayer). It sends EOS when the server closes
//! the connection or reports the stream stopped.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;

use std::net::{SocketAddr, TcpListener as StdTcpListener};

use alloc::string::{String, ToString};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use g2g_core::frame::Frame;
use g2g_core::query::LatencyReport;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata,
    FrameTiming, G2gError, OutputSink, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec,
};

use g2g_core::log::Target;
use g2g_core::NetworkFailure;

use crate::acceptclient::accept_client;
use crate::filesink::io_err;
use crate::rtmp::{RtmpPlayer, RtmpRefusal, RtmpSession};
use crate::rtmpsink::{before_start_timeout, parse_rtmp_url};

/// TCP read buffer; one RTMP chunk fragment is at most the negotiated chunk size,
/// well under this.
const READ_BUF: usize = 65_536;

// the RTMP port on every interface
const DEFAULT_BIND: SocketAddr = SocketAddr::new(
    core::net::IpAddr::V4(core::net::Ipv4Addr::UNSPECIFIED),
    1935,
);

/// # Example
///
/// ```no_run
/// use std::net::SocketAddr;
///
/// use g2g_plugins::rtmpsrc::RtmpSrc;
///
/// let src = RtmpSrc::new("0.0.0.0:1935".parse::<SocketAddr>().unwrap());
/// ```
#[derive(Debug)]
pub struct RtmpSrc {
    mode: RtmpSrcMode,
    configured: bool,
}

#[derive(Debug)]
enum RtmpSrcMode {
    Listen {
        bind: SocketAddr,
        /// Bound in `configure_pipeline`, or supplied pre-bound; promoted to tokio in
        /// `run`.
        listener: Option<StdTcpListener>,
    },
    // connect to the server at `location` and play its stream, as gst's rtmpsrc does
    Play {
        location: String,
    },
}

const LOG_CATEGORY: &str = "rtmpsrc";

impl RtmpSrc {
    /// Listen for a publisher on `bind` (e.g. `0.0.0.0:1935`, the RTMP port).
    pub fn new(bind: SocketAddr) -> Self {
        Self {
            mode: RtmpSrcMode::Listen {
                bind,
                listener: None,
            },
            configured: false,
        }
    }

    /// Use an already-bound listener instead of binding `bind`, so a caller (a
    /// test) can pick an ephemeral port and learn it up front.
    pub fn from_listener(listener: StdTcpListener) -> Result<Self, G2gError> {
        let bind = listener.local_addr().map_err(io_err)?;
        // A pre-bound listener is already all `configure_pipeline` would set up,
        // so mark it configured (matching `RtspServerSrc::from_listener`); a
        // redundant `configure_pipeline` call stays harmless (idempotent).
        Ok(Self {
            mode: RtmpSrcMode::Listen {
                bind,
                listener: Some(listener),
            },
            configured: true,
        })
    }

    fn output_caps() -> Caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::Flv,
        }
    }
}

fn flv_frame(bytes: alloc::vec::Vec<u8>, sequence: u64) -> Frame {
    Frame::from_system_bytes(
        bytes,
        FrameTiming {
            arrival_ns: g2g_core::metrics::monotonic_ns(),
            ..FrameTiming::default()
        },
        sequence,
    )
}

impl RtmpSrc {
    fn set_location(&mut self, location: &str) -> Result<(), PropError> {
        match &self.mode {
            _ if location.is_empty() => {
                self.mode = RtmpSrcMode::Listen {
                    bind: DEFAULT_BIND,
                    listener: None,
                };
            }
            RtmpSrcMode::Listen {
                bind,
                listener: None,
            } if *bind == DEFAULT_BIND => {
                self.mode = RtmpSrcMode::Play {
                    location: location.to_string(),
                };
            }
            RtmpSrcMode::Play { .. } => {
                self.mode = RtmpSrcMode::Play {
                    location: location.to_string(),
                };
            }
            RtmpSrcMode::Listen { .. } => {
                g2g_core::g2g_warn!(
                    Target::category(LOG_CATEGORY),
                    "location plays from a server, but address and port already set a listener"
                );
                return Err(PropError::Value);
            }
        }
        Ok(())
    }
}

impl Default for RtmpSrc {
    fn default() -> Self {
        Self::new(DEFAULT_BIND)
    }
}

fn play_refused(location: &str, refusal: RtmpRefusal) -> G2gError {
    g2g_core::g2g_error!(
        Target::category(LOG_CATEGORY),
        "{location} refused the play: {} {}",
        refusal.code,
        refusal.description
    );
    G2gError::Network(NetworkFailure::Connect)
}

async fn play(location: &str, out: &mut dyn OutputSink) -> Result<u64, G2gError> {
    let target = parse_rtmp_url(location)?;
    let connect = TcpStream::connect((target.host.as_str(), target.port));
    let mut stream = before_start_timeout(connect).await?;
    let mut player = RtmpPlayer::new(target.app, target.tc_url, target.stream_key);
    let mut sequence = 0u64;
    let mut buf = [0u8; READ_BUF];
    loop {
        let request = player.take_outbound();
        if !request.is_empty() {
            stream.write_all(&request).await.map_err(io_err)?;
        }
        let flv = player.take_flv();
        if !flv.is_empty() {
            out.push(PipelinePacket::DataFrame(flv_frame(flv, sequence)))
                .await?;
            sequence += 1;
        }
        if player.is_finished() {
            break;
        }
        let n = if player.play_sent() {
            stream.read(&mut buf).await.map_err(io_err)?
        } else {
            before_start_timeout(stream.read(&mut buf)).await?
        };
        if n == 0 {
            break;
        }
        player
            .push(&buf[..n])
            .map_err(|refusal| play_refused(location, refusal))?;
    }
    out.push(PipelinePacket::Eos).await?;
    Ok(sequence)
}

impl SourceLoop for RtmpSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(0, None)
    }

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(Self::output_caps()))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(
            Self::output_caps(),
        ))))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        match &mut self.mode {
            RtmpSrcMode::Listen {
                bind,
                listener: listener @ None,
            } => *listener = Some(StdTcpListener::bind(*bind).map_err(io_err)?),
            RtmpSrcMode::Listen { .. } => {}
            RtmpSrcMode::Play { location } => {
                let target = parse_rtmp_url(location)?;
                if target.credentials.is_some() {
                    g2g_core::g2g_error!(
                        Target::category(LOG_CATEGORY),
                        "{location}: playing has no authentication, drop the user name and password"
                    );
                    return Err(G2gError::Network(NetworkFailure::Connect));
                }
            }
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "RTMP ingest source",
            "Source/Network",
            "Accepts an RTMP publisher, or plays a stream from an RTMP server, and emits an FLV byte stream",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[
            PropertySpec::new(
                "address",
                PropKind::Str,
                "local bind address (IP to listen on)",
            )
            .with_default("0.0.0.0"),
            PropertySpec::new(
                "port",
                PropKind::Uint,
                "local TCP port to accept the publisher on",
            )
            .with_range("0", "65535")
            .with_default("1935"),
            PropertySpec::new(
                "location",
                PropKind::Str,
                "rtmp://host[:port]/app/stream to play instead of listening (empty = listen on address and port)",
            ),
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name == "location" {
            return self.set_location(value.as_str().ok_or(PropError::Type)?);
        }
        let RtmpSrcMode::Listen { bind, .. } = &mut self.mode else {
            g2g_core::g2g_warn!(
                Target::category(LOG_CATEGORY),
                "`{name}` sets the listener, but location plays from a server"
            );
            return Err(PropError::Value);
        };
        crate::netprop::set_addr_prop(bind, "address", name, &value)
            .unwrap_or(Err(PropError::Unknown))
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match (&self.mode, name) {
            (RtmpSrcMode::Play { location }, "location") => Some(PropValue::Str(location.clone())),
            (RtmpSrcMode::Listen { .. }, "location") => Some(PropValue::Str(String::new())),
            (RtmpSrcMode::Listen { bind, .. }, _) => {
                crate::netprop::get_addr_prop(bind, "address", name)
            }
            (RtmpSrcMode::Play { .. }, _) => None,
        }
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let std_listener = match &mut self.mode {
                RtmpSrcMode::Listen { listener, .. } => {
                    listener.take().ok_or(G2gError::NotConfigured)?
                }
                RtmpSrcMode::Play { location } => return play(location, out).await,
            };
            std_listener.set_nonblocking(true).map_err(io_err)?;
            let listener = tokio::net::TcpListener::from_std(std_listener).map_err(io_err)?;
            let (mut stream, _) = accept_client(|| listener.accept()).await;

            let mut session = RtmpSession::new();
            let mut sequence = 0u64;
            let mut buf = [0u8; READ_BUF];
            loop {
                let n = stream.read(&mut buf).await.map_err(io_err)?;
                if n == 0 {
                    break; // publisher closed the connection
                }
                session.push(&buf[..n]);
                let response = session.take_outbound();
                if !response.is_empty() {
                    stream.write_all(&response).await.map_err(io_err)?;
                }
                let flv = session.take_flv();
                if !flv.is_empty() {
                    out.push(PipelinePacket::DataFrame(flv_frame(flv, sequence)))
                        .await?;
                    sequence += 1;
                }
            }

            out.push(PipelinePacket::Eos).await?;
            Ok(sequence)
        })
    }
}
