// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use core::time::Duration;

use std::net::{Ipv4Addr, SocketAddr, TcpListener as StdTcpListener};

use g2g_core::log::Target;
use g2g_core::query::LatencyReport;
use g2g_core::{g2g_error, g2g_warn};
use g2g_core::{Caps, G2gError, PipelinePacket, PropError, PropKind, PropValue, PropertySpec};

use crate::datagrammessage::lock;
use crate::packetclient::{PacketClient, TransportFuture};
use crate::remoteclient::{PacketSink, RemoteClient};
use crate::remotesource::{PacketTransport, RemoteSource};
use crate::remotewire::leading_caps;
use crate::remotewtconnection::{
    ConnectionEnd, JoinedConnection, OwnedConnection, SharedConnection, CONNECTION_NAME,
    JOINED_CONNECTION_PROP, MAIN_CAMERA,
};
use crate::remotewtio::{VideoSettings, WtLink, WtStream};
use crate::remotewtsink::{
    VideoOptions, FRAME_TIMEOUT_PROP, MAX_BITRATE_PROP, MIN_BITRATE_PROP, VIDEO_MODE_PROP,
};
use crate::remotewtsrc::{missing_frame_settings, MISSING_FRAME_TIMEOUT_PROP};

const CAMERA: &str = "camera";

const CAMERA_PROP: PropertySpec = PropertySpec::new(
    CAMERA,
    PropKind::Uint,
    "number of the camera, the same on both ends (required, the remotewtsink or remotewtsrc is camera 0)",
)
.with_range("1", "255");

#[derive(Debug, Default)]
struct JoinedCamera {
    name: Option<PropValue>,
    camera: Option<u8>,
    joined: JoinedConnection<u8>,
}

impl JoinedCamera {
    fn to(owner: &OwnedConnection, camera: u8) -> Self {
        assert_ne!(camera, MAIN_CAMERA, "the sink or source is camera 0");
        assert!(
            owner.lock().claim_camera(camera),
            "camera {camera} is already open"
        );
        Self {
            name: None,
            camera: Some(camera),
            joined: JoinedConnection::to(owner, camera),
        }
    }

    fn set_property(&mut self, name: &str, value: &PropValue) -> Option<Result<(), PropError>> {
        match name {
            CONNECTION_NAME => self.name = Some(value.clone()),
            CAMERA => {
                let Some(number) = value.as_uint() else {
                    return Some(Err(PropError::Type));
                };
                match u8::try_from(number) {
                    Ok(camera) if camera != MAIN_CAMERA => self.camera = Some(camera),
                    _ => return Some(Err(PropError::Value)),
                }
            }
            _ => return None,
        }
        // both are needed before the number can be taken, and a launch line sets them in any order
        let (Some(name), Some(camera)) = (&self.name, self.camera) else {
            return Some(Ok(()));
        };
        if let Some((connection, claimed)) = self.joined.take() {
            lock(&connection).forget_camera(claimed);
        }
        Some(self.joined.join(name, |connection| {
            connection.claim_camera(camera).then_some(camera)
        }))
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            CONNECTION_NAME => Some(self.joined.name()),
            CAMERA => self.camera.map(|camera| PropValue::Uint(camera.into())),
            _ => None,
        }
    }

    fn check(&self, end: ConnectionEnd) -> Result<(), G2gError> {
        if self.camera.is_none() {
            g2g_error!(
                Target::category("remotewt"),
                "camera is required, a number from 1 to 255"
            );
            return Err(G2gError::NotConfigured);
        }
        self.joined.check_end(Some(end))
    }

    fn connection(&self) -> Result<(SharedConnection, u8), G2gError> {
        self.joined.connection().ok_or(G2gError::NotConfigured)
    }
}

impl Drop for JoinedCamera {
    fn drop(&mut self) {
        if let Some((connection, camera)) = self.joined.take() {
            lock(&connection).end_camera(camera);
        }
    }
}

async fn next_link(
    connection: &SharedConnection,
    failed: Option<&WtLink>,
) -> Result<WtLink, G2gError> {
    let is_new = |link: &WtLink| failed.is_none_or(|failed| !failed.is(link));
    let mut state = lock(connection).watch_link();
    let state = state
        .wait_for(|state| !state.owner_running || state.link.as_ref().is_some_and(is_new))
        .await
        .map_err(crate::remotewtio::wt_err)?;
    let link = state.link.clone();
    link.filter(is_new)
        .ok_or(G2gError::Network(g2g_core::NetworkFailure::Stream))
}

pub type RemoteWtCameraSink = RemoteClient<CameraClient>;

impl Default for RemoteWtCameraSink {
    fn default() -> Self {
        RemoteClient::from_transport(CameraClient::default())
    }
}

pub(crate) fn camera_sink(owner: &OwnedConnection, camera: u8) -> RemoteWtCameraSink {
    RemoteClient::from_transport(CameraClient {
        joined: JoinedCamera::to(owner, camera),
        ..CameraClient::default()
    })
}

#[derive(Debug, Default)]
pub struct CameraClient {
    joined: JoinedCamera,
    video: VideoOptions,
    link: Option<WtLink>,
    stream: Option<WtStream>,
}

impl PacketSink for CameraClient {
    const NAME: &'static str = "Remote WebTransport camera sink";
    const DESCRIPTION: &'static str =
        "Sends the video of another camera on the connection of a remotewtsink";
    const PROPERTIES: &'static [PropertySpec] = &[
        JOINED_CONNECTION_PROP,
        CAMERA_PROP,
        VIDEO_MODE_PROP,
        FRAME_TIMEOUT_PROP,
        MAX_BITRATE_PROP,
        MIN_BITRATE_PROP,
    ];
}

impl PacketClient for CameraClient {
    fn is_connected(&self) -> bool {
        self.stream.is_some()
    }

    fn connect(&mut self) -> TransportFuture<'_, ()> {
        Box::pin(async move {
            let (connection, camera) = self.joined.connection()?;
            let link = next_link(&connection, self.link.as_ref()).await?;
            self.link = Some(link.clone());
            let settings = self.video.settings()?;
            self.stream = Some(link.open_camera(camera, settings).await?);
            Ok(())
        })
    }

    fn reopened_elsewhere(&self) -> bool {
        self.joined
            .connection()
            .is_ok_and(|(connection, _)| lock(&connection).owner_running())
    }

    fn send<'a>(&'a mut self, packet: &'a PipelinePacket) -> TransportFuture<'a, ()> {
        Box::pin(async move {
            let stream = self.stream.as_mut().ok_or(G2gError::NotConfigured)?;
            stream.send(packet).await
        })
    }

    fn reset(&mut self) {
        self.stream = None;
    }

    fn take_keyframe_request(&mut self) -> bool {
        self.stream
            .as_mut()
            .is_some_and(WtStream::take_keyframe_request)
    }

    fn take_bitrate(&mut self) -> Option<u32> {
        self.stream.as_mut().and_then(WtStream::take_bitrate)
    }

    fn close(&mut self) -> TransportFuture<'_, ()> {
        Box::pin(async move {
            let (connection, camera) = self.joined.connection()?;
            crate::remotewtconnection::finish_camera(&connection, camera, self.stream.as_mut())
                .await
        })
    }

    fn configure_connect(&mut self, _eager: bool) -> Result<(), G2gError> {
        self.video.settings()?;
        self.joined.check(ConnectionEnd::VideoSender)
    }

    fn set_transport_prop(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        self.joined
            .set_property(name, value)
            .or_else(|| self.video.set_property(name, value))
    }

    fn get_transport_prop(&self, name: &str) -> Option<PropValue> {
        self.joined
            .get_property(name)
            .or_else(|| self.video.get_property(name))
    }
}

pub type RemoteWtCameraSrc = RemoteSource<CameraTransport>;

impl Default for RemoteWtCameraSrc {
    fn default() -> Self {
        // the camera has no socket of its own, it arrives on the RemoteWtSrc connection
        RemoteSource::new(SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0)))
    }
}

pub(crate) fn camera_source(owner: &OwnedConnection, camera: u8) -> RemoteWtCameraSrc {
    let mut source = RemoteWtCameraSrc::default();
    source.transport_mut().joined = JoinedCamera::to(owner, camera);
    source
}

#[derive(Debug, Default)]
pub struct CameraTransport {
    joined: JoinedCamera,
    frame_timeout_ms: u64,
}

#[derive(Debug)]
pub struct CameraConnection {
    connection: SharedConnection,
    camera: u8,
    settings: VideoSettings,
    link: WtLink,
    stream: WtStream,
}

impl CameraConnection {
    async fn recv(&mut self) -> Option<PipelinePacket> {
        loop {
            let received = match self.stream.probe_round_trip().await {
                Ok(()) => self.stream.recv().await,
                Err(error) => Err(error),
            };
            match received {
                Ok(Some(packet)) => return Some(packet),
                Ok(None) => {}
                Err(error) => g2g_warn!(
                    Target::category("remotewt"),
                    "camera {} stopped: {error:?}",
                    self.camera
                ),
            }
            // remotewtsrc redials or accepts the next connection, and once it has ended there is none
            self.link = next_link(&self.connection, Some(&self.link)).await.ok()?;
            match self.link.accept_camera(self.camera, self.settings).await {
                Ok(stream) => self.stream = stream,
                // a connection that failed again ends in the next recv
                Err(G2gError::Network(_)) => {}
                Err(_) => return None,
            }
        }
    }
}

impl PacketTransport for CameraTransport {
    type Conn = CameraConnection;
    type Listener = ();
    const NAME: &'static str = "Remote WebTransport camera source";
    const DESCRIPTION: &'static str =
        "Receives the video of another camera on the connection of a remotewtsrc";
    const PROPERTIES: &'static [PropertySpec] = &[
        JOINED_CONNECTION_PROP,
        CAMERA_PROP,
        MISSING_FRAME_TIMEOUT_PROP,
    ];

    fn listen(
        &mut self,
        _bind: SocketAddr,
        _adopt: Option<StdTcpListener>,
    ) -> TransportFuture<'_, Self::Listener> {
        Box::pin(core::future::ready(
            self.joined.check(ConnectionEnd::VideoReceiver),
        ))
    }

    fn listen_addr(_listener: &Self::Listener) -> Option<SocketAddr> {
        None
    }

    fn accept<'a>(
        &'a self,
        _listener: &'a mut Self::Listener,
    ) -> TransportFuture<'a, (Self::Conn, Caps)> {
        Box::pin(async move {
            let (connection, camera) = self.joined.connection()?;
            let settings = missing_frame_settings(Duration::from_millis(self.frame_timeout_ms));
            let mut failed = None;
            let (link, stream) = loop {
                let link = next_link(&connection, failed.as_ref()).await?;
                match link.accept_camera(camera, settings).await {
                    Ok(stream) => break (link, stream),
                    Err(G2gError::Network(_)) => failed = Some(link),
                    Err(error) => return Err(error),
                }
            };
            let mut arrivals = CameraConnection {
                connection,
                camera,
                settings,
                link,
                stream,
            };
            let caps = leading_caps(arrivals.recv().await)?;
            Ok((arrivals, caps))
        })
    }

    fn recv(conn: &mut Self::Conn) -> TransportFuture<'_, Option<PipelinePacket>> {
        Box::pin(async move { Ok(conn.recv().await) })
    }

    fn request_keyframe(conn: &mut Self::Conn) -> TransportFuture<'_, ()> {
        Box::pin(async move { conn.stream.request_keyframe().await })
    }

    fn stop_receiving(conn: &mut Self::Conn) -> TransportFuture<'_, ()> {
        Box::pin(async move {
            conn.stream.stop_receiving().await;
            Ok(())
        })
    }

    fn latency(conn: &Self::Conn) -> LatencyReport {
        conn.stream.latency()
    }

    fn timeline_offset_ns(&self, first_frame_offset_ns: i128) -> i128 {
        match self.joined.connection() {
            Ok((connection, _)) => lock(&connection).timeline_offset_ns(first_frame_offset_ns),
            Err(_) => first_frame_offset_ns,
        }
    }

    fn stream_ended(&self) {
        if let Ok((connection, camera)) = self.joined.connection() {
            lock(&connection).end_camera(camera);
        }
    }

    fn set_transport_prop(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        if name != MISSING_FRAME_TIMEOUT_PROP.name {
            return self.joined.set_property(name, value);
        }
        let milliseconds = value.as_uint().ok_or(PropError::Type);
        Some(milliseconds.map(|milliseconds| self.frame_timeout_ms = milliseconds))
    }

    fn get_transport_prop(&self, name: &str) -> Option<PropValue> {
        if name == MISSING_FRAME_TIMEOUT_PROP.name {
            return Some(PropValue::Uint(self.frame_timeout_ms));
        }
        self.joined.get_property(name)
    }
}
