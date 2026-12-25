// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Native WebTransport and raw QUIC <-> wire-codec I/O shared by the `webtransport` elements
//! (`RemoteWtSink`, `RemoteWtSrc`, `RemoteWtTransform`): dial or accept a session,
//! and carry the [`PipelinePacket`] stream over the single bidirectional stream it
//! opens.
//!
//! A WebTransport stream is a QUIC stream, so it is a *byte* stream with no
//! message boundaries: the framing is the `remote` TCP pair's `u32` length prefix
//! (shared with it in `crate::remotewire`), not the WebSocket pair's
//! one-message-per-packet.
//!
//! The other video modes ride the same session. `stream-per-frame` puts every
//! packet after the leading caps on its own unidirectional stream, and a
//! keyframe resets the frame streams not yet acknowledged. `datagrams` splits each
//! data frame into Reed-Solomon shards, one QUIC datagram each, plus repair shards
//! sized to the path's loss, and sends anything else as a unidirectional stream.
//! Once datagrams sit unsent for the sink's `frame-timeout`, the sender drops
//! every data frame until quinn's datagram queue empties, then asks for a
//! keyframe and resumes with it.
//! Each packet carries a `PacketOrder`, from which the receiver restores send order and skips frames that will not arrive. Receiving
//! is mode-free, `QuicStream::recv` takes packets from whichever the peer used.
//! The receiver writes keyframe requests on its half of the bidirectional stream.
//!
//! A data channel (`open_data_channel` on the sink and source) is a second
//! bidirectional stream carrying length-framed byte messages, opened by the
//! source and accepted by the sink.
//!
//! A sensor channel (`open_sensor_channel` on the sink and source) carries each
//! reading in one datagram that is never resent, and an operator command channel
//! (`open_operator_command_channel`) carries commands the other way the same way.
//! Every datagram starts with one kind byte, video shard, sensor reading or
//! command, and a separate task sorts them, so readings and commands arrive while
//! the receiving graph is stalled.
//!
//! Every bidirectional stream the sender opens starts with a length-framed header:
//! the wire version, then a kind byte. Kind 0 is the packet stream of a camera,
//! followed by the camera number. Kind 1 is the track `open_track` adds, a second
//! length-framed packet stream that never waits behind the video. Camera 0 is the
//! sink itself and `open_camera` adds the others. The number 0 is followed by the
//! numbers of the others, so a source for a camera the sender does not have fails.
//! Each unidirectional stream starts with its camera number, and a video datagram
//! has it after the kind byte.

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::pin;
use core::task::{Context, Poll, Waker};
use core::time::Duration;

use bytes::Bytes;
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio::task::{JoinError, JoinSet};
use tokio::time::Instant;
use web_transport_quinn::proto::ConnectRequest;
use web_transport_quinn::quinn::rustls::pki_types::{CertificateDer, PrivateKeyDer};

use web_transport_quinn::quinn::crypto::rustls::{
    HandshakeData, QuicClientConfig, QuicServerConfig,
};
use web_transport_quinn::quinn::rustls;
use web_transport_quinn::quinn::{self, Connection, Endpoint};
use web_transport_quinn::{
    crypto, Client, CongestionControl, ReadToEndError, RecvStream, Request, SendStream, Session,
};

use g2g_core::caps::framerate_q16_period_ns;
use g2g_core::log::Target;
use g2g_core::query::LatencyReport;
use g2g_core::{g2g_debug, g2g_error, g2g_warn};
use g2g_core::{
    Caps, G2gError, NetworkFailure, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
    Rate,
};

use crate::abortondrop::AbortOnDrop;
use crate::acceptclient::accept_client;
use crate::datachannel::{DataChannelTransportEnds, MAX_MESSAGE_SIZE};
use crate::datagrammessage::{lock, DatagramOutbox};
use crate::remotecertificate::{
    check_key, client_tls, parse_cert_hashes, parse_certificate, passphrase_refused,
    receive_key_message, send_key_message,
};
use crate::remotepassphrase::{Passphrase, KEY_LEN, PASSPHRASE_ACCEPTED};
use crate::remotesource::{first_to_open, CLIENTS_OPENING_AT_ONCE};
use crate::remotewire::{
    log_version_mismatch, send_frame_bytes, send_framed, FramedRead, END_OF_STREAM_RECEIPT_TIMEOUT,
    MAX_WIRE_BODY,
};
use crate::remotewtcommand::{OperatorCommandInbox, OperatorCommandIntake, OperatorCommandOutbox};
use crate::remotewtconnection::{ConnectionEnd, MAIN_CAMERA};
use crate::remotewtfec::{shard_frame, PathCounts, PathLoss, ShardAssembly, VIDEO_DATAGRAM};
use crate::remotewtrate::{
    acknowledged_bytes, AcknowledgedByteCounterFactory, BitrateAdaptation, BitrateLimits,
    PathSample,
};
use crate::remotewtsensor::{SensorInbox, SensorIntake, SensorOutbox};
use crate::remotewttrack::{
    deliver_track_packet, SharedTrackOutgoing, TrackArrival, TRACK_STREAM, VIDEO_STREAM,
};
use crate::remotewtvideo::{
    NextPacket, PacketOrder, PacketReorder, VideoMode, END_OF_STREAM_RECEIVED, KEYFRAME_REQUEST,
    ROUND_TRIP_PROBE,
};
use crate::remotewtws::{TlsWebSocket, WsLink, WsStream, WEBSOCKET_SCHEME};
use crate::textencoding::hex_encode;
use g2g_core::wire::WIRE_VERSION;

/// Any WebTransport / QUIC / TLS failure ends the session.
pub(crate) fn wt_err<E>(_: E) -> G2gError {
    G2gError::Network(NetworkFailure::Stream)
}

/// How long a half-close waits for the peer to acknowledge what was already
/// written. Closing a QUIC connection discards anything unacknowledged, so
/// without this the trailing `Eos` can be lost; bounded so a peer that stopped
/// reading cannot wedge the pipeline.
const FLUSH_TIMEOUT: Duration = Duration::from_millis(500);

#[derive(Debug, Clone)]
pub(crate) enum WtLink {
    Quic(Arc<QuicLink>),
    WebSocket(Arc<WsLink>),
}

impl WtLink {
    pub(crate) async fn new(
        connected: Connected,
        end: ConnectionEnd,
        cameras: &BTreeSet<u8>,
        channels: ConnectionChannels,
    ) -> Self {
        match connected {
            Connected::Quic(session) => {
                Self::Quic(Arc::new(QuicLink::new(*session, end, cameras, channels)))
            }
            Connected::WebSocket(websocket) => Self::WebSocket(Arc::new(
                WsLink::new(*websocket, end, cameras, channels).await,
            )),
        }
    }

    pub(crate) fn is(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Quic(link), Self::Quic(other)) => Arc::ptr_eq(link, other),
            (Self::WebSocket(link), Self::WebSocket(other)) => Arc::ptr_eq(link, other),
            _ => false,
        }
    }

    pub(crate) async fn open_camera(
        &self,
        camera: u8,
        settings: VideoSettings,
    ) -> Result<WtStream, G2gError> {
        Ok(match self {
            Self::Quic(link) => {
                WtStream::Quic(Box::new(QuicStream::open(link, camera, settings).await?))
            }
            Self::WebSocket(link) => WtStream::WebSocket(WsStream::take(link, camera)?),
        })
    }

    pub(crate) async fn accept_camera(
        &self,
        camera: u8,
        settings: VideoSettings,
    ) -> Result<WtStream, G2gError> {
        let sender_cameras = match self {
            Self::Quic(link) => &link.sender_cameras,
            Self::WebSocket(link) => &link.sender_cameras,
        };
        check_sender_has(camera, sender_cameras.clone()).await?;
        Ok(match self {
            Self::Quic(link) => {
                WtStream::Quic(Box::new(QuicStream::accept(link, camera, settings).await?))
            }
            Self::WebSocket(link) => WtStream::WebSocket(WsStream::take(link, camera)?),
        })
    }

    pub(crate) async fn close(&self) {
        match self {
            // the receiver read every stream before it answered, so closing loses nothing
            Self::Quic(link) => link.session.close(0, b"eos"),
            Self::WebSocket(link) => link.close(FLUSH_TIMEOUT).await,
        }
    }

    pub(crate) fn abandon(&self) {
        match self {
            Self::Quic(link) => link.session.close(0, b"abandoned"),
            Self::WebSocket(link) => link.abandon(),
        }
    }
}

pub(crate) type SenderCameras = Option<Result<BTreeSet<u8>, G2gError>>;

async fn check_sender_has(
    camera: u8,
    mut sender_cameras: watch::Receiver<SenderCameras>,
) -> Result<(), G2gError> {
    let listed = sender_cameras
        .wait_for(Option::is_some)
        .await
        .map_err(wt_err)?;
    let cameras = match &*listed {
        Some(Err(refusal)) => return Err(refusal.clone()),
        cameras => cameras.iter().flatten().flatten(),
    };
    if cameras.clone().any(|&listed| listed == camera) {
        return Ok(());
    }
    g2g_error!(
        Target::category("remotewt"),
        "the sender has no camera {camera}, its cameras are {:?}",
        cameras.collect::<Vec<_>>()
    );
    Err(G2gError::NotConfigured)
}

pub(crate) fn cameras_besides_main(cameras: &BTreeSet<u8>) -> Vec<u8> {
    cameras
        .iter()
        .copied()
        .filter(|&camera| camera != MAIN_CAMERA)
        .collect()
}

pub(crate) fn with_main_camera(others: &[u8]) -> BTreeSet<u8> {
    others.iter().copied().chain([MAIN_CAMERA]).collect()
}

pub(crate) fn camera_not_open(camera: u8) -> G2gError {
    g2g_error!(
        Target::category("remotewt"),
        "camera {camera} joined after the connection opened"
    );
    G2gError::NotConfigured
}

pub(crate) fn warn_camera_unwanted(camera: u8) {
    g2g_warn!(
        Target::category("remotewt"),
        "the receiver has no source for camera {camera}, its video is dropped"
    );
}

#[derive(Debug)]
pub enum WtStream {
    Quic(Box<QuicStream>),
    WebSocket(WsStream),
}

impl WtStream {
    pub(crate) async fn send(&mut self, packet: &PipelinePacket) -> Result<(), G2gError> {
        match self {
            WtStream::Quic(stream) => stream.send(packet).await,
            WtStream::WebSocket(stream) => stream.send(packet).await,
        }
    }

    pub(crate) fn take_keyframe_request(&mut self) -> bool {
        match self {
            WtStream::Quic(stream) => stream.take_keyframe_request(),
            WtStream::WebSocket(stream) => stream.take_keyframe_request(),
        }
    }

    pub(crate) fn take_bitrate(&mut self) -> Option<u32> {
        match self {
            WtStream::Quic(stream) => stream.take_bitrate(),
            WtStream::WebSocket(_) => None,
        }
    }

    pub(crate) async fn request_keyframe(&mut self) -> Result<(), G2gError> {
        match self {
            WtStream::Quic(stream) => stream.request_keyframe().await,
            WtStream::WebSocket(stream) => stream.request_keyframe(),
        }
    }

    pub(crate) async fn probe_round_trip(&mut self) -> Result<(), G2gError> {
        match self {
            WtStream::Quic(stream) => stream.probe_round_trip().await,
            WtStream::WebSocket(_) => Ok(()),
        }
    }

    pub(crate) fn latency(&self) -> LatencyReport {
        match self {
            WtStream::Quic(stream) => stream.latency(),
            WtStream::WebSocket(_) => LatencyReport::live(0, None),
        }
    }

    pub(crate) async fn recv(&mut self) -> Result<Option<PipelinePacket>, G2gError> {
        match self {
            WtStream::Quic(stream) => stream.recv().await,
            WtStream::WebSocket(stream) => stream.recv().await,
        }
    }

    pub(crate) async fn stop_receiving(&mut self) {
        let confirm = async {
            match self {
                WtStream::Quic(stream) => stream.confirm_end_of_stream().await,
                WtStream::WebSocket(stream) => stream.confirm_end_of_stream().await,
            }
        };
        // the process can exit after this, so the sender gets only what was sent by then
        let _ = tokio::time::timeout(FLUSH_TIMEOUT, confirm).await;
    }

    pub(crate) async fn finish(&mut self) -> Result<(), G2gError> {
        let acknowledged = match self {
            WtStream::Quic(stream) => stream.finish().await,
            WtStream::WebSocket(stream) => stream.finish().await,
        };
        if acknowledged {
            return Ok(());
        }
        g2g_error!(
            Target::category("remotewt"),
            "the receiver did not confirm the end of the stream within {END_OF_STREAM_RECEIPT_TIMEOUT:?}"
        );
        Err(G2gError::Network(NetworkFailure::Stream))
    }
}

/// One camera on a WebTransport session: the bidirectional stream carrying the wire
/// codec, plus the camera's datagrams and unidirectional streams.
#[derive(Debug)]
pub struct QuicStream {
    link: Arc<QuicLink>,
    camera: u8,
    refused_by_receiver: bool,
    tx: SendStream,
    rx: RecvStream,
    /// Stream-side read state, kept across calls so [`Self::recv`] survives being
    /// cancelled by the other branches of its `select!`.
    reader: FramedRead,
    /// Whether the first packet, the negotiated caps, is still outstanding. It
    /// always travels on the bidirectional stream.
    leading: bool,
    sending: SendOrdering,
    receiving: ReceiveOrdering,
    // the receiver wrote END_OF_STREAM_RECEIVED on the back channel
    receiver_finished: bool,
}

impl Drop for QuicStream {
    fn drop(&mut self) {
        lock(&self.link.bitrate).remove_camera(self.camera);
    }
}

#[derive(Debug)]
struct SendOrdering {
    mode: VideoMode,
    stall_timeout: Option<Duration>,
    frames_sent: u64,
    controls_sent: u64,
    unacknowledged: VecDeque<UnacknowledgedStream>,
    stall_keyframe_requested: bool,
    path_loss: PathLoss,
    datagram_pacing: DatagramPacing,
}

#[derive(Debug)]
struct UnacknowledgedStream {
    stream: SendStream,
    // None for a control packet, which is never reset
    frame_sent_at: Option<Instant>,
}

const FRAME_SUPERSEDED: u32 = 0;

impl SendOrdering {
    fn forget_acknowledged(&mut self) {
        let mut context = Context::from_waker(Waker::noop());
        self.unacknowledged.retain(|entry| {
            let stopped = pin!(entry.stream.stopped());
            stopped.poll(&mut context).is_pending()
        });
    }

    fn reset_unfinished_frames(&mut self) {
        self.stall_keyframe_requested = false;
        self.unacknowledged.retain_mut(|entry| {
            if entry.frame_sent_at.is_none() {
                return true;
            }
            // quinn refuses a reset once every byte is acknowledged, and the frame then arrived anyway
            let _ = entry.stream.reset(FRAME_SUPERSEDED);
            false
        });
    }

    fn stalled(&mut self) -> bool {
        let Some(timeout) = self.stall_timeout else {
            return false;
        };
        if self.stall_keyframe_requested {
            return false;
        }
        let oldest = self
            .unacknowledged
            .iter()
            .find_map(|entry| entry.frame_sent_at);
        self.stall_keyframe_requested = oldest.is_some_and(|sent| sent.elapsed() >= timeout);
        self.stall_keyframe_requested
    }
}

#[derive(Debug)]
struct DatagramQueue {
    empty_space: usize,
    emptied_at: Instant,
    backlog_since: Option<Instant>,
}

impl DatagramQueue {
    fn backlog_since(&mut self, last_checked: Instant, space: usize) -> Option<Instant> {
        let now = Instant::now();
        if space >= self.empty_space {
            self.emptied_at = now;
            self.backlog_since = None;
        } else {
            self.backlog_since.get_or_insert(now);
        }
        // quinn sends queued datagrams only after this task yields, so a camera that sends right after another never finds the queue empty itself
        if self.emptied_at > last_checked {
            return None;
        }
        self.backlog_since
    }
}

#[derive(Debug)]
struct DatagramPacing {
    checked_at: Instant,
    backlog_since: Option<Instant>,
    draining: bool,
    keyframe_requested: bool,
}

impl DatagramPacing {
    fn observe(&mut self, queue: &mut DatagramQueue, queue_space: usize) {
        self.backlog_since = queue.backlog_since(self.checked_at, queue_space);
        self.checked_at = Instant::now();
    }

    fn admits(&mut self, keyframe: bool, stall_timeout: Option<Duration>) -> bool {
        let stalled = self
            .backlog_since
            .zip(stall_timeout)
            .is_some_and(|(since, timeout)| since.elapsed() >= timeout);
        self.draining |= stalled;
        if !self.draining {
            return true;
        }
        if self.backlog_since.is_some() || !keyframe {
            return false;
        }
        self.draining = false;
        self.keyframe_requested = false;
        true
    }

    fn take_keyframe_wanted(&mut self) -> bool {
        if !self.draining || self.backlog_since.is_some() || self.keyframe_requested {
            return false;
        }
        self.keyframe_requested = true;
        true
    }
}

#[derive(Debug)]
struct ReceiveOrdering {
    video_datagrams: broadcast::Receiver<Bytes>,
    uni_streams: mpsc::UnboundedReceiver<RecvStream>,
    frame_timeout: Option<Duration>,
    reorder: PacketReorder,
    shards: ShardAssembly,
    reads: JoinSet<Result<Vec<u8>, ReadToEndError>>,
    ordered: bool,
    datagrams_seen: bool,
    stream_done: bool,
    datagrams_closed: bool,
    uni_closed: bool,
    round_trip_probed_at: Option<Instant>,
}

#[derive(Debug)]
enum ReceiveEvent {
    Datagram(Result<Bytes, broadcast::error::RecvError>),
    UniStream(Option<RecvStream>),
    UniRead(Result<Result<Vec<u8>, ReadToEndError>, JoinError>),
    Stream(Result<Option<PipelinePacket>, G2gError>),
    Deadline,
}

impl ReceiveOrdering {
    fn insert(&mut self, bytes: &[u8]) -> Result<(), G2gError> {
        let (order, packet) = PacketOrder::decode(bytes)?;
        self.reorder.insert(order, packet)
    }

    fn insert_read(
        &mut self,
        read: Result<Result<Vec<u8>, ReadToEndError>, JoinError>,
    ) -> Result<(), G2gError> {
        match read.map_err(wt_err)? {
            Ok(bytes) => self.insert(&bytes),
            Err(ReadToEndError::TooLong) => Err(G2gError::Network(NetworkFailure::Stream)),
            // senders reset a frame stream that a newer keyframe replaces
            Err(_) => Ok(()),
        }
    }

    fn missing_frame_timeout(&self) -> Result<Option<Duration>, G2gError> {
        if !self.datagrams_seen {
            return Ok(None);
        }
        if self.frame_timeout.is_none() {
            g2g_warn!(
                Target::category("remotewt"),
                "datagram video needs frame-timeout when the caps have no fixed framerate"
            );
        }
        self.frame_timeout.map(Some).ok_or(G2gError::NotConfigured)
    }

    fn finished(&self) -> bool {
        self.stream_done && self.datagrams_closed && self.uni_closed && self.reads.is_empty()
    }
}

// as many full datagrams as quinn's 1.25 MB receive buffer holds
const RECEIVED_SHARDS: usize = 1024;
const SENSOR_DATAGRAM: u8 = 1;
const COMMAND_DATAGRAM: u8 = 2;
const MALFORMED_DATAGRAM: u32 = 1;
// dropping a stream stops it with code 0
const CAMERA_UNWANTED: u32 = 1;

#[derive(Debug, Clone, Default)]
pub(crate) struct ConnectionChannels {
    pub(crate) data_channel: Option<SharedDataChannel>,
    pub(crate) track_outgoing: Option<SharedTrackOutgoing>,
    pub(crate) track_incoming: Option<mpsc::Sender<TrackArrival>>,
    pub(crate) sensor_outbox: Option<Arc<SensorOutbox>>,
    pub(crate) sensor_inbox: Option<Arc<SensorInbox>>,
    pub(crate) command_outbox: Option<Arc<OperatorCommandOutbox>>,
    pub(crate) command_inbox: Option<Arc<OperatorCommandInbox>>,
}

impl ConnectionChannels {
    pub(crate) fn sensor_intake(&self) -> SensorIntake {
        SensorIntake::new(self.sensor_inbox.clone())
    }

    pub(crate) fn command_intake(&self) -> OperatorCommandIntake {
        OperatorCommandIntake::new(self.command_inbox.clone())
    }
}

fn sort_datagrams(
    session: &Session,
    video: BTreeMap<u8, broadcast::Sender<Bytes>>,
    mut sensors: SensorIntake,
    mut commands: OperatorCommandIntake,
) -> AbortOnDrop {
    let session = session.clone();
    AbortOnDrop(tokio::spawn(async move {
        while let Ok(datagram) = session.read_datagram().await {
            let well_formed = match *datagram {
                [VIDEO_DATAGRAM, camera, ..] => {
                    if let Some(shards) = video.get(&camera) {
                        // the send fails once the camera's stream ended
                        let _ = shards.send(datagram);
                    }
                    true
                }
                [SENSOR_DATAGRAM, ref reading @ ..] => sensors.receive(reading).is_ok(),
                [COMMAND_DATAGRAM, ref command @ ..] => commands.receive(command).is_ok(),
                _ => false,
            };
            if !well_formed {
                g2g_warn!(
                    Target::category("remotewt"),
                    "closing the connection on a malformed datagram"
                );
                session.close(MALFORMED_DATAGRAM, b"malformed datagram");
                return;
            }
        }
    }))
}

async fn read_camera(mut stream: RecvStream) -> Option<(u8, RecvStream)> {
    let mut camera = [0u8; 1];
    // a sender that resets the stream before its first byte arrived has dropped the frame
    stream.read_exact(&mut camera).await.ok()?;
    Some((camera[0], stream))
}

fn sort_uni_streams(
    session: &Session,
    cameras: BTreeMap<u8, mpsc::UnboundedSender<RecvStream>>,
) -> AbortOnDrop {
    let session = session.clone();
    AbortOnDrop(tokio::spawn(async move {
        let mut headers = JoinSet::new();
        loop {
            let header = tokio::select! {
                accepted = session.accept_uni() => {
                    let Ok(stream) = accepted else {
                        return;
                    };
                    headers.spawn(read_camera(stream));
                    continue;
                }
                Some(header) = headers.join_next(), if !headers.is_empty() => header,
            };
            let Ok(Some((camera, stream))) = header else {
                continue;
            };
            if let Some(streams) = cameras.get(&camera) {
                // the send fails once the camera's stream ended
                let _ = streams.send(stream);
            }
        }
    }))
}

#[derive(Debug)]
struct CameraArrivals {
    stream: oneshot::Receiver<(SendStream, RecvStream)>,
    datagrams: broadcast::Receiver<Bytes>,
    uni_streams: mpsc::UnboundedReceiver<RecvStream>,
}

#[derive(Debug)]
pub(crate) struct QuicLink {
    session: Session,
    cameras: BTreeSet<u8>,
    sender_cameras: watch::Receiver<SenderCameras>,
    untaken_arrivals: Mutex<BTreeMap<u8, CameraArrivals>>,
    datagram_queue: Mutex<DatagramQueue>,
    bitrate: Mutex<BitrateAdaptation>,
    _tasks: Vec<AbortOnDrop>,
}

impl QuicLink {
    fn new(
        session: Session,
        end: ConnectionEnd,
        cameras: &BTreeSet<u8>,
        channels: ConnectionChannels,
    ) -> Self {
        let mut arrivals = BTreeMap::new();
        let mut streams = BTreeMap::new();
        let mut datagrams = BTreeMap::new();
        let mut uni_streams = BTreeMap::new();
        for &camera in cameras {
            let (stream_in, stream) = oneshot::channel();
            let (shards_in, shards) = broadcast::channel(RECEIVED_SHARDS);
            let (uni_streams_in, camera_uni_streams) = mpsc::unbounded_channel();
            streams.insert(camera, stream_in);
            datagrams.insert(camera, shards_in);
            uni_streams.insert(camera, uni_streams_in);
            let camera_arrivals = CameraArrivals {
                stream,
                datagrams: shards,
                uni_streams: camera_uni_streams,
            };
            arrivals.insert(camera, camera_arrivals);
        }
        let mut tasks = vec![
            sort_datagrams(
                &session,
                datagrams,
                channels.sensor_intake(),
                channels.command_intake(),
            ),
            sort_uni_streams(&session, uni_streams),
        ];
        let (list_arrived, sender_cameras) = watch::channel(None);
        match end {
            ConnectionEnd::VideoSender => {
                let data_channel = channels.data_channel;
                tasks.extend(data_channel.map(|channel| accept_data_channel(&session, channel)));
                let track = channels.track_outgoing;
                tasks.extend(track.map(|outgoing| send_track(&session, outgoing)));
            }
            ConnectionEnd::VideoReceiver => {
                let data_channel = channels.data_channel;
                tasks.extend(data_channel.map(|channel| open_data_channel(&session, channel)));
                tasks.push(sort_streams(
                    &session,
                    streams,
                    list_arrived,
                    channels.track_incoming,
                ));
            }
        }
        tasks.extend(
            channels
                .sensor_outbox
                .map(|outbox| send_newest_messages(&session, outbox, SENSOR_DATAGRAM)),
        );
        tasks.extend(
            channels
                .command_outbox
                .map(|outbox| send_newest_messages(&session, outbox, COMMAND_DATAGRAM)),
        );
        let datagram_queue = DatagramQueue {
            empty_space: session.datagram_send_buffer_space(),
            emptied_at: Instant::now(),
            backlog_since: None,
        };
        Self {
            session,
            cameras: cameras.clone(),
            sender_cameras,
            untaken_arrivals: Mutex::new(arrivals),
            datagram_queue: Mutex::new(datagram_queue),
            bitrate: Mutex::default(),
            _tasks: tasks,
        }
    }

    fn take_arrivals(&self, camera: u8) -> Result<CameraArrivals, G2gError> {
        let arrivals = lock(&self.untaken_arrivals).remove(&camera);
        arrivals.ok_or_else(|| camera_not_open(camera))
    }
}

impl QuicStream {
    async fn open(
        link: &Arc<QuicLink>,
        camera: u8,
        settings: VideoSettings,
    ) -> Result<Self, G2gError> {
        // `Session::max_datagram_size` panics on a peer that refused datagram
        // support, so the configured mode is checked once here rather than per frame.
        if settings.mode == VideoMode::Datagrams
            && Connection::max_datagram_size(&link.session).is_none()
        {
            return Err(G2gError::NotConfigured);
        }
        let arrivals = link.take_arrivals(camera)?;
        let (mut tx, rx) = link.session.open_bi().await.map_err(wt_err)?;
        let mut header = vec![WIRE_VERSION, VIDEO_STREAM, camera];
        if camera == MAIN_CAMERA {
            header.extend(cameras_besides_main(&link.cameras));
        }
        send_frame_bytes(&mut tx, &header).await?;
        if let Some(limits) = settings.bitrate_limits {
            lock(&link.bitrate).add_camera(camera, limits);
        }
        Ok(Self::new(link, camera, (tx, rx), settings, arrivals))
    }

    async fn accept(
        link: &Arc<QuicLink>,
        camera: u8,
        settings: VideoSettings,
    ) -> Result<Self, G2gError> {
        let mut arrivals = link.take_arrivals(camera)?;
        let stream = (&mut arrivals.stream).await.map_err(wt_err)?;
        Ok(Self::new(link, camera, stream, settings, arrivals))
    }

    fn new(
        link: &Arc<QuicLink>,
        camera: u8,
        (tx, rx): (SendStream, RecvStream),
        settings: VideoSettings,
        arrivals: CameraArrivals,
    ) -> Self {
        Self {
            link: link.clone(),
            camera,
            refused_by_receiver: false,
            tx,
            rx,
            reader: FramedRead::default(),
            leading: true,
            sending: SendOrdering {
                mode: settings.mode,
                stall_timeout: settings.stall_timeout,
                frames_sent: 0,
                controls_sent: 0,
                unacknowledged: VecDeque::new(),
                stall_keyframe_requested: false,
                path_loss: PathLoss::new(Instant::now()),
                datagram_pacing: DatagramPacing {
                    checked_at: Instant::now(),
                    backlog_since: None,
                    draining: false,
                    keyframe_requested: false,
                },
            },
            receiving: ReceiveOrdering {
                video_datagrams: arrivals.datagrams,
                uni_streams: arrivals.uni_streams,
                frame_timeout: settings.missing_frame_timeout,
                reorder: PacketReorder::default(),
                shards: ShardAssembly::default(),
                reads: JoinSet::new(),
                ordered: false,
                datagrams_seen: false,
                stream_done: false,
                datagrams_closed: false,
                uni_closed: false,
                round_trip_probed_at: None,
            },
            receiver_finished: false,
        }
    }

    pub(crate) async fn send(&mut self, packet: &PipelinePacket) -> Result<(), G2gError> {
        if self.refused_by_receiver {
            return Ok(());
        }
        let sent = self.send_wanted(packet).await;
        let mut context = Context::from_waker(Waker::noop());
        let stopped = pin!(self.tx.stopped()).poll(&mut context);
        if !matches!(stopped, Poll::Ready(Ok(Some(CAMERA_UNWANTED)))) {
            return sent;
        }
        warn_camera_unwanted(self.camera);
        self.refused_by_receiver = true;
        lock(&self.link.bitrate).remove_camera(self.camera);
        Ok(())
    }

    /// Serialize and send one packet. The leading caps and every packet in
    /// `stream` mode go length-framed on the bidirectional stream. In the other
    /// modes each packet carries a [`PacketOrder`] and goes on its own
    /// unidirectional stream, or as datagram shards for a data frame in
    /// `datagrams` mode.
    async fn send_wanted(&mut self, packet: &PipelinePacket) -> Result<(), G2gError> {
        self.sending.forget_acknowledged();
        if self.leading || self.sending.mode == VideoMode::Stream {
            self.leading = false;
            return send_framed(&mut self.tx, packet).await;
        }
        let order = PacketOrder {
            frames_before: self.sending.frames_sent,
            controls_before: self.sending.controls_sent,
        };
        let bytes = order.encode(packet)?;
        let PipelinePacket::DataFrame(frame) = packet else {
            self.sending.controls_sent += 1;
            let stream = self.send_on_new_stream(&bytes).await?;
            self.sending.unacknowledged.push_back(UnacknowledgedStream {
                stream,
                frame_sent_at: None,
            });
            return Ok(());
        };
        self.sending.frames_sent += 1;
        if frame.timing.keyframe {
            self.sending.reset_unfinished_frames();
        }
        if self.sending.mode == VideoMode::Datagrams {
            // quinn cannot drop a datagram it has queued, so a slow link ages every frame behind the backlog
            let pacing = &mut self.sending.datagram_pacing;
            let queue_space = self.link.session.datagram_send_buffer_space();
            pacing.observe(&mut lock(&self.link.datagram_queue), queue_space);
            if !pacing.admits(frame.timing.keyframe, self.sending.stall_timeout) {
                return Ok(());
            }
            let path = Connection::stats(&self.link.session).path;
            self.sending.path_loss.observe(
                Instant::now(),
                PathCounts {
                    lost_packets: path.lost_packets,
                    sent_packets: path.sent_packets,
                },
            );
            let max_datagram_len = self.link.session.max_datagram_size();
            let shards = shard_frame(
                self.camera,
                order.frames_before,
                &bytes,
                max_datagram_len,
                &self.sending.path_loss,
            )?;
            lock(&self.link.bitrate)
                .count_datagram_frame(bytes.len(), shards.iter().map(Bytes::len).sum());
            for shard in shards {
                self.link.session.send_datagram(shard).map_err(wt_err)?;
            }
            return Ok(());
        }
        let stream = self.send_on_new_stream(&bytes).await?;
        self.sending.unacknowledged.push_back(UnacknowledgedStream {
            stream,
            frame_sent_at: Some(Instant::now()),
        });
        Ok(())
    }

    async fn send_on_new_stream(&mut self, bytes: &[u8]) -> Result<SendStream, G2gError> {
        let mut stream = self.link.session.open_uni().await.map_err(wt_err)?;
        stream.write_all(&[self.camera]).await.map_err(wt_err)?;
        stream.write_all(bytes).await.map_err(wt_err)?;
        stream.finish().map_err(wt_err)?;
        Ok(stream)
    }

    /// Whether the receiver asked for a keyframe, or a frame stream has gone
    /// unacknowledged past the stall timeout, since the last call.
    pub(crate) fn take_keyframe_request(&mut self) -> bool {
        let requested = self.read_keyframe_requests();
        self.sending.forget_acknowledged();
        let drained = self.sending.datagram_pacing.take_keyframe_wanted();
        self.sending.stalled() || requested || drained
    }

    fn read_keyframe_requests(&mut self) -> bool {
        let mut context = Context::from_waker(Waker::noop());
        let mut bytes = [0u8; 64];
        let mut requested = false;
        loop {
            let polled = pin!(self.rx.read(&mut bytes)).poll(&mut context);
            let Poll::Ready(Ok(Some(count))) = polled else {
                return requested;
            };
            let received = &bytes[..count];
            if received.iter().any(|byte| {
                ![KEYFRAME_REQUEST, END_OF_STREAM_RECEIVED, ROUND_TRIP_PROBE].contains(byte)
            }) {
                g2g_warn!(
                    Target::category("remotewt"),
                    "ignoring unknown bytes on the keyframe request stream"
                );
            }
            requested |= received.contains(&KEYFRAME_REQUEST);
            self.receiver_finished |= received.contains(&END_OF_STREAM_RECEIVED);
        }
    }

    pub(crate) async fn request_keyframe(&mut self) -> Result<(), G2gError> {
        self.tx.write_all(&[KEYFRAME_REQUEST]).await.map_err(wt_err)
    }

    pub(crate) async fn probe_round_trip(&mut self) -> Result<(), G2gError> {
        // quinn's keep-alive restarts on every received packet, so a receiver of steady video takes no round-trip samples
        const ROUND_TRIP_PROBE_INTERVAL: Duration = Duration::from_millis(100);
        let due = self
            .receiving
            .round_trip_probed_at
            .is_none_or(|probed_at| probed_at.elapsed() >= ROUND_TRIP_PROBE_INTERVAL);
        if !due {
            return Ok(());
        }
        self.tx
            .write_all(&[ROUND_TRIP_PROBE])
            .await
            .map_err(wt_err)?;
        self.receiving.round_trip_probed_at = Some(Instant::now());
        Ok(())
    }

    pub(crate) fn take_bitrate(&mut self) -> Option<u32> {
        let mut adaptation = lock(&self.link.bitrate);
        let stats = Connection::stats(&self.link.session);
        adaptation.observe(PathSample {
            at: Instant::now(),
            delivered_bytes: acknowledged_bytes(&self.link.session),
            rtt: stats.path.rtt,
            min_rtt: stats.path.min_rtt,
            congestion_events: stats.path.congestion_events,
            backlogged: self.sending.datagram_pacing.backlog_since.is_some()
                || self.sending.stall_keyframe_requested,
        });
        let target = adaptation.take_target(self.camera)?;
        g2g_debug!(
            Target::category("remotewt"),
            "camera {} bitrate target {target} bit/s, rtt {:?} over {:?}, {} of {} packets lost",
            self.camera,
            stats.path.rtt,
            stats.path.min_rtt,
            stats.path.lost_packets,
            stats.path.sent_packets
        );
        Some(target)
    }

    /// Read the next packet, from the bidirectional stream or, once the peer
    /// sends in another video mode, from its unidirectional streams and
    /// datagrams in send order. `Ok(None)` once the peer finishes sending.
    pub(crate) fn latency(&self) -> LatencyReport {
        let held_ns = match (self.receiving.datagrams_seen, self.receiving.frame_timeout) {
            (true, Some(timeout)) => timeout.as_nanos() as u64,
            _ => 0,
        };
        LatencyReport::live(held_ns, None)
    }

    pub(crate) async fn recv(&mut self) -> Result<Option<PipelinePacket>, G2gError> {
        let mut packet = self.recv_packet().await?;
        let stamped = match &mut packet {
            Some(PipelinePacket::DataFrame(frame)) if frame.timing.arrival_ns != 0 => Some(frame),
            _ => None,
        };
        if let Some(frame) = stamped {
            // the wire age stops at the sender, quinn's smoothed round trip covers the path
            let one_way_ns =
                u64::try_from((self.link.session.rtt() / 2).as_nanos()).unwrap_or(u64::MAX);
            frame.timing.arrival_ns = frame.timing.arrival_ns.saturating_sub(one_way_ns).max(1);
        }
        Ok(packet)
    }

    async fn confirm_end_of_stream(&mut self) {
        // the sender's `finish` waits for this byte, and a sender that already left fails the write
        let _ = self.tx.write_all(&[END_OF_STREAM_RECEIVED]).await;
        let _ = self.tx.finish();
        let _ = self.tx.stopped().await;
    }

    async fn recv_packet(&mut self) -> Result<Option<PipelinePacket>, G2gError> {
        if self.leading {
            let packet = self.reader.recv(&mut self.rx).await?;
            self.leading = false;
            if let Some(PipelinePacket::CapsChanged(caps)) = &packet {
                if self.receiving.frame_timeout.is_none() {
                    self.receiving.frame_timeout = frame_period(caps);
                }
            }
            return Ok(packet);
        }
        loop {
            while let Some(read) = self.receiving.reads.try_join_next() {
                self.receiving.insert_read(read)?;
            }
            let timeout = self.receiving.missing_frame_timeout()?;
            let next = self.receiving.reorder.pop(Instant::now(), timeout);
            if self.receiving.reorder.take_keyframe_wanted() {
                self.request_keyframe().await?;
            }
            let deadline = match next {
                NextPacket::Ready(packet) => return Ok(Some(packet)),
                NextPacket::Wait { deadline } => deadline,
            };
            if self.receiving.finished() {
                return Ok(None);
            }
            match self.next_event(deadline).await {
                ReceiveEvent::Datagram(Ok(bytes)) => {
                    self.receiving.ordered = true;
                    self.receiving.datagrams_seen = true;
                    let next_frame = self.receiving.reorder.next_frame();
                    if let Some(packet) = self.receiving.shards.insert(&bytes, next_frame)? {
                        self.receiving.insert(&packet)?;
                    }
                }
                // the oldest shards of a stalled receiver were overwritten, their frames count as lost
                ReceiveEvent::Datagram(Err(broadcast::error::RecvError::Lagged(_))) => {}
                ReceiveEvent::Datagram(Err(broadcast::error::RecvError::Closed)) => {
                    self.receiving.datagrams_closed = true
                }
                ReceiveEvent::UniStream(Some(mut stream)) => {
                    self.receiving.ordered = true;
                    self.receiving
                        .reads
                        .spawn(async move { stream.read_to_end(MAX_WIRE_BODY).await });
                }
                ReceiveEvent::UniStream(None) => self.receiving.uni_closed = true,
                ReceiveEvent::UniRead(read) => self.receiving.insert_read(read)?,
                ReceiveEvent::Stream(Ok(Some(packet))) => return Ok(Some(packet)),
                ReceiveEvent::Stream(Ok(None)) => {
                    self.receiving.stream_done = true;
                    if !self.receiving.ordered {
                        return Ok(None);
                    }
                }
                ReceiveEvent::Stream(Err(error)) => return Err(error),
                ReceiveEvent::Deadline => {}
            }
        }
    }

    async fn next_event(&mut self, deadline: Option<Instant>) -> ReceiveEvent {
        let Self {
            rx,
            reader,
            receiving,
            ..
        } = self;
        let ReceiveOrdering {
            video_datagrams,
            uni_streams,
            reads,
            stream_done,
            datagrams_closed,
            uni_closed,
            ..
        } = receiving;
        let wake_at = deadline.unwrap_or_else(Instant::now);
        tokio::select! {
            // Datagrams first: a stream keeps whatever it buffered until it is
            // read, while an undrained datagram queue loses frames.
            biased;
            datagram = video_datagrams.recv(), if !*datagrams_closed => ReceiveEvent::Datagram(datagram),
            Some(read) = reads.join_next(), if !reads.is_empty() => ReceiveEvent::UniRead(read),
            stream = uni_streams.recv(), if !*uni_closed => ReceiveEvent::UniStream(stream),
            framed = reader.recv(rx), if !*stream_done => ReceiveEvent::Stream(framed),
            () = tokio::time::sleep_until(wake_at), if deadline.is_some() => ReceiveEvent::Deadline,
        }
    }

    /// Half-close: finish our send direction and wait (bounded) for the peer to
    /// read the stream to its `Eos` and say so on the back channel. True once it did.
    pub(crate) async fn finish(&mut self) -> bool {
        let _ = self.tx.finish();
        self.refused_by_receiver || self.receiver_finished || {
            let read = read_end_of_stream_receipt(&mut self.rx);
            tokio::time::timeout(END_OF_STREAM_RECEIPT_TIMEOUT, read)
                .await
                .unwrap_or(false)
        }
    }
}

async fn read_end_of_stream_receipt(rx: &mut RecvStream) -> bool {
    let mut bytes = [0u8; 64];
    while let Ok(Some(count)) = rx.read(&mut bytes).await {
        if bytes[..count].contains(&END_OF_STREAM_RECEIVED) {
            return true;
        }
    }
    false
}

fn frame_period(caps: &Caps) -> Option<Duration> {
    let Rate::Fixed(q16) = caps.framerate() else {
        return None;
    };
    framerate_q16_period_ns(q16).map(Duration::from_nanos)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct VideoSettings {
    pub(crate) mode: VideoMode,
    pub(crate) stall_timeout: Option<Duration>,
    pub(crate) missing_frame_timeout: Option<Duration>,
    pub(crate) bitrate_limits: Option<BitrateLimits>,
}

fn send_newest_messages(
    session: &Session,
    outbox: Arc<impl DatagramOutbox>,
    kind: u8,
) -> AbortOnDrop {
    const BUSY_LINK_POLL: Duration = Duration::from_millis(1);
    let session = session.clone();
    let empty_queue_space = session.datagram_send_buffer_space();
    AbortOnDrop(tokio::spawn(async move {
        loop {
            outbox.wait_for_unsent().await;
            // quinn cannot replace a queued datagram, so a message waits where a newer one still can
            while session.datagram_send_buffer_space() < empty_queue_space {
                tokio::time::sleep(BUSY_LINK_POLL).await;
            }
            for message in outbox.take_tagged(kind) {
                if let Err(error) = session.send_datagram(message.into()) {
                    g2g_warn!(
                        Target::category("remotewt"),
                        "messages of datagram kind {kind} stop, a datagram failed: {error}"
                    );
                    return;
                }
            }
        }
    }))
}

fn send_track(session: &Session, outgoing: SharedTrackOutgoing) -> AbortOnDrop {
    let session = session.clone();
    AbortOnDrop(tokio::spawn(async move {
        let Ok((mut tx, _rx)) = session.open_bi().await else {
            return;
        };
        let header = [WIRE_VERSION, TRACK_STREAM];
        if send_frame_bytes(&mut tx, &header).await.is_err() {
            return;
        }
        // tokio releases the lock when a replaced connection's task is aborted
        let mut outgoing = outgoing.lock().await;
        while let Some(body) = outgoing.recv().await {
            if send_frame_bytes(&mut tx, &body).await.is_err() {
                return;
            }
        }
        let _ = tx.finish();
    }))
}

// web-transport-quinn returns a WebTransport stream once its header arrives, so streams are accepted in arrival order, not open order
fn sort_streams(
    session: &Session,
    mut cameras: BTreeMap<u8, oneshot::Sender<(SendStream, RecvStream)>>,
    list_arrived: watch::Sender<SenderCameras>,
    track: Option<mpsc::Sender<TrackArrival>>,
) -> AbortOnDrop {
    let session = session.clone();
    AbortOnDrop(tokio::spawn(async move {
        let mut track_reads = JoinSet::new();
        loop {
            let accepted = tokio::select! {
                accepted = session.accept_bi() => accepted,
                Some(_) = track_reads.join_next(), if !track_reads.is_empty() => continue,
            };
            let Ok((tx, mut rx)) = accepted else {
                return;
            };
            let mut reader = FramedRead::default();
            let Ok(Some(header)) = reader.recv_bytes(&mut rx, MAX_WIRE_BODY).await else {
                continue;
            };
            match header {
                // g2g 0.20 sends no stream header, and its first packet starts with its wire version too
                [peer, ..] if *peer != WIRE_VERSION => {
                    log_version_mismatch(*peer);
                    let refusal = G2gError::Network(NetworkFailure::WireVersion);
                    list_arrived.send_replace(Some(Err(refusal)));
                    return;
                }
                [_, VIDEO_STREAM, camera, others @ ..] => {
                    if *camera == MAIN_CAMERA {
                        list_arrived.send_replace(Some(Ok(with_main_camera(others))));
                    }
                    match cameras.remove(camera) {
                        Some(found) => {
                            let _ = found.send((tx, rx));
                        }
                        None => {
                            let _ = rx.stop(CAMERA_UNWANTED);
                        }
                    }
                }
                [_, TRACK_STREAM] => {
                    if let Some(track) = &track {
                        track_reads.spawn(receive_track(rx, track.clone()));
                    }
                }
                header => g2g_warn!(
                    Target::category("remotewt"),
                    "ignoring a stream of unknown kind {:?}",
                    header.get(1)
                ),
            }
        }
    }))
}

async fn receive_track(mut rx: RecvStream, track: mpsc::Sender<TrackArrival>) {
    let mut reader = FramedRead::default();
    while let Ok(Some(packet)) = reader.recv(&mut rx).await {
        if deliver_track_packet(&track, packet).await.is_err() {
            return;
        }
    }
}

pub(crate) type SharedDataChannel = Arc<tokio::sync::Mutex<DataChannelTransportEnds>>;

fn open_data_channel(session: &Session, channel: SharedDataChannel) -> AbortOnDrop {
    let session = session.clone();
    AbortOnDrop(tokio::spawn(async move {
        if let Ok((tx, rx)) = session.open_bi().await {
            carry_messages(tx, rx, channel).await;
        }
    }))
}

fn accept_data_channel(session: &Session, channel: SharedDataChannel) -> AbortOnDrop {
    let session = session.clone();
    AbortOnDrop(tokio::spawn(async move {
        if let Ok((tx, rx)) = session.accept_bi().await {
            carry_messages(tx, rx, channel).await;
        }
    }))
}

async fn carry_messages(mut tx: SendStream, mut rx: RecvStream, channel: SharedDataChannel) {
    // tokio releases the lock when a replaced connection's task is aborted
    let mut ends = channel.lock().await;
    if let Some(greeting) = ends.greeting_for_new_connection() {
        if send_frame_bytes(&mut tx, greeting).await.is_err() {
            return;
        }
    }
    let DataChannelTransportEnds {
        outgoing, incoming, ..
    } = &mut *ends;
    let mut reader = FramedRead::default();
    let mut sending = true;
    let mut receiving = true;
    // while it waits for the application nothing more is read, and QUIC flow control holds the peer back
    let mut undelivered: Option<Vec<u8>> = None;
    // a peer can finish its send side and keep receiving
    while sending || receiving || undelivered.is_some() {
        tokio::select! {
            message = outgoing.recv(), if sending => match message {
                Some(message) => {
                    if send_frame_bytes(&mut tx, &message).await.is_err() {
                        return;
                    }
                }
                None => {
                    let _ = tx.finish();
                    sending = false;
                }
            },
            room = incoming.reserve(), if undelivered.is_some() => {
                let message = undelivered.take();
                // an application that only sends has dropped its receiver
                if let (Ok(room), Some(message)) = (room, message) {
                    room.send(message);
                }
            }
            received = reader.recv_bytes(&mut rx, MAX_MESSAGE_SIZE), if receiving && undelivered.is_none() => match received {
                Ok(Some(message)) => undelivered = Some(message.to_vec()),
                Ok(None) => receiving = false,
                Err(error) => {
                    g2g_warn!(
                        Target::category("remotewt"),
                        "data channel closed on a bad message: {error:?}"
                    );
                    return;
                }
            },
        }
    }
}

pub(crate) const RAW_QUIC_ALPN: &str = "g2g-remote";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuicMode {
    Caller,
    Listener,
}

impl QuicMode {
    pub(crate) fn name(self) -> &'static str {
        match self {
            QuicMode::Caller => "caller",
            QuicMode::Listener => "listener",
        }
    }

    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "caller" => Some(QuicMode::Caller),
            "listener" => Some(QuicMode::Listener),
            _ => None,
        }
    }
}

pub(crate) fn set_mode(target: &mut QuicMode, value: &PropValue) -> Result<(), PropError> {
    let name = value.as_str().ok_or(PropError::Type)?;
    *target = QuicMode::from_name(name).ok_or(PropError::Value)?;
    Ok(())
}

pub(crate) fn url_host(url: &url::Url) -> Result<&str, G2gError> {
    // url leaves the host of a non-special scheme such as quic:// unparsed, brackets included
    let host = url.host_str().ok_or(G2gError::NotConfigured)?;
    Ok(host.trim_start_matches('[').trim_end_matches(']'))
}

pub(crate) fn bind_address(location: &str) -> Result<SocketAddr, G2gError> {
    let url = url::Url::parse(location).map_err(|_| G2gError::NotConfigured)?;
    let port = url.port().ok_or(G2gError::NotConfigured)?;
    let ip: core::net::IpAddr = url_host(&url)?
        .parse()
        .map_err(|_| G2gError::NotConfigured)?;
    Ok(SocketAddr::new(ip, port))
}
const RAW_QUIC_SCHEME: &str = "quic";

// a peer that vanishes without a close ends its session after this long
const IDLE_TIMEOUT: Duration = Duration::from_secs(5);
// quinn's idle timer restarts on any packet from the peer, and keep-alives make an idle peer send one
const KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(1);

fn congestion_controllers(congestion: &str) -> Arc<AcknowledgedByteCounterFactory> {
    let controllers: Arc<dyn quinn::congestion::ControllerFactory + Send + Sync> =
        match congestion_control(congestion) {
            CongestionControl::LowLatency => Arc::new(quinn::congestion::BbrConfig::default()),
            CongestionControl::Default | CongestionControl::Throughput => {
                Arc::new(quinn::congestion::CubicConfig::default())
            }
        };
    Arc::new(AcknowledgedByteCounterFactory { controllers })
}

fn transport_config(congestion: &str) -> Arc<quinn::TransportConfig> {
    let mut transport = quinn::TransportConfig::default();
    transport
        .keep_alive_interval(Some(KEEP_ALIVE_INTERVAL))
        .max_idle_timeout(Some(
            quinn::IdleTimeout::try_from(IDLE_TIMEOUT).expect("5 s fits a QUIC varint"),
        ))
        .congestion_controller_factory(congestion_controllers(congestion));
    Arc::new(transport)
}

fn client_config(
    hashes: &str,
    alpn: &str,
    transport: Arc<quinn::TransportConfig>,
) -> Result<quinn::ClientConfig, G2gError> {
    let mut tls = client_tls(parse_cert_hashes(hashes)?)?;
    tls.alpn_protocols = vec![alpn.as_bytes().to_vec()];
    let mut config =
        quinn::ClientConfig::new(Arc::new(QuicClientConfig::try_from(tls).map_err(wt_err)?));
    config.transport_config(transport);
    Ok(config)
}

async fn dial_raw(url: &url::Url, hashes: &str, congestion: &str) -> Result<Session, G2gError> {
    let host = url_host(url)?;
    let port = url.port().ok_or(G2gError::NotConfigured)?;
    let address = tokio::net::lookup_host((host, port))
        .await
        .map_err(wt_err)?
        .next()
        .ok_or(G2gError::Network(NetworkFailure::Stream))?;
    let config = client_config(hashes, RAW_QUIC_ALPN, transport_config(congestion))?;
    let unspecified: SocketAddr = match address {
        SocketAddr::V4(_) => (Ipv4Addr::UNSPECIFIED, 0).into(),
        SocketAddr::V6(_) => (Ipv6Addr::UNSPECIFIED, 0).into(),
    };
    // quinn keeps the endpoint running while any of its connections is open
    let endpoint = Endpoint::client(unspecified).map_err(wt_err)?;
    let connection = endpoint
        .connect_with(config, address, host)
        .map_err(wt_err)?
        .await
        .map_err(wt_err)?;
    Ok(Session::raw(connection))
}

pub(crate) fn listen(
    bind: SocketAddr,
    chain: Vec<CertificateDer<'static>>,
    key: PrivateKeyDer<'static>,
    congestion: &str,
) -> Result<Endpoint, G2gError> {
    let mut tls = rustls::ServerConfig::builder_with_provider(crypto::default_provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(wt_err)?
        .with_no_client_auth()
        .with_single_cert(chain, key)
        .map_err(wt_err)?;
    tls.alpn_protocols = vec![
        web_transport_quinn::ALPN.as_bytes().to_vec(),
        RAW_QUIC_ALPN.as_bytes().to_vec(),
    ];
    let mut config = quinn::ServerConfig::with_crypto(Arc::new(
        QuicServerConfig::try_from(tls).map_err(wt_err)?,
    ));
    config.transport_config(transport_config(congestion));
    Endpoint::server(config, bind).map_err(wt_err)
}

#[derive(Debug)]
pub(crate) struct Listeners {
    quic: Endpoint,
    tcp: tokio::net::TcpListener,
    tls: Arc<rustls::ServerConfig>,
}

impl Listeners {
    pub(crate) fn local_addr(&self) -> Result<SocketAddr, G2gError> {
        self.quic.local_addr().map_err(wt_err)
    }
}

// a port the OS picked for UDP can already be taken on TCP
const SAME_PORT_ATTEMPTS: usize = 8;

pub(crate) fn listen_with_fallback(
    bind: SocketAddr,
    chain: Vec<CertificateDer<'static>>,
    key: PrivateKeyDer<'static>,
    congestion: &str,
) -> Result<Listeners, G2gError> {
    let tls = crate::remotecertificate::server_tls(chain.clone(), key.clone_key())?;
    let attempts = if bind.port() == 0 {
        SAME_PORT_ATTEMPTS
    } else {
        1
    };
    let mut last_error = G2gError::NotConfigured;
    for _ in 0..attempts {
        let quic = listen(bind, chain.clone(), key.clone_key(), congestion)?;
        let port = quic.local_addr().map_err(wt_err)?.port();
        match std::net::TcpListener::bind(SocketAddr::new(bind.ip(), port)) {
            Ok(tcp) => {
                tcp.set_nonblocking(true).map_err(wt_err)?;
                let tcp = tokio::net::TcpListener::from_std(tcp).map_err(wt_err)?;
                return Ok(Listeners { quic, tcp, tls });
            }
            Err(error) => last_error = wt_err(error),
        }
    }
    Err(last_error)
}

#[derive(Debug)]
pub(crate) enum Connected {
    Quic(Box<Session>),
    WebSocket(Box<TlsWebSocket<tokio::net::TcpStream>>),
}

pub(crate) async fn accept_quic(
    endpoint: &Endpoint,
) -> Result<(quinn::Incoming, SocketAddr), G2gError> {
    let incoming = endpoint.accept().await.ok_or(G2gError::NotConfigured)?;
    let peer = incoming.remote_address();
    Ok((incoming, peer))
}

pub(crate) async fn accept_either(
    listeners: &Listeners,
    passphrase: Option<&Passphrase>,
) -> Result<Connected, G2gError> {
    let quic = first_to_open(
        CLIENTS_OPENING_AT_ONCE,
        || accept_quic(&listeners.quic),
        async |incoming| {
            let mut connected = Connected::Quic(Box::new(accept(incoming).await?));
            receive_key(&mut connected, passphrase).await?;
            Ok(connected)
        },
    );
    let websocket = first_to_open(
        CLIENTS_OPENING_AT_ONCE,
        async || Ok(accept_client(|| listeners.tcp.accept()).await),
        async |tcp| {
            let websocket = crate::remotewtws::accept(tcp, &listeners.tls).await?;
            let mut connected = Connected::WebSocket(Box::new(websocket));
            receive_key(&mut connected, passphrase).await?;
            Ok(connected)
        },
    );
    tokio::select! {
        connected = quic => connected,
        connected = websocket => connected,
    }
}

async fn send_key(connected: &mut Connected, passphrase: &Passphrase) -> Result<(), G2gError> {
    match connected {
        Connected::Quic(session) => {
            let (mut tx, mut rx) = session.open_bi().await.map_err(wt_err)?;
            tx.write_all(&passphrase.key).await.map_err(wt_err)?;
            let mut reply = [0u8; 1];
            rx.read_exact(&mut reply).await.map_err(wt_err)?;
            if reply[0] != PASSPHRASE_ACCEPTED {
                return Err(passphrase_refused());
            }
            Ok(())
        }
        Connected::WebSocket(websocket) => send_key_message(websocket, passphrase).await,
    }
}

pub(crate) async fn receive_key(
    connected: &mut Connected,
    passphrase: Option<&Passphrase>,
) -> Result<(), G2gError> {
    let Some(passphrase) = passphrase else {
        return Ok(());
    };
    match connected {
        Connected::Quic(session) => {
            let (mut tx, mut rx) = session.accept_bi().await.map_err(wt_err)?;
            let mut key = [0u8; KEY_LEN];
            rx.read_exact(&mut key).await.map_err(wt_err)?;
            check_key(passphrase, &key)?;
            tx.write_all(&[PASSPHRASE_ACCEPTED]).await.map_err(wt_err)?;
            tx.finish().map_err(wt_err)
        }
        Connected::WebSocket(websocket) => receive_key_message(websocket, passphrase).await,
    }
}

pub(crate) async fn prove_passphrase(
    connected: &mut Connected,
    passphrase: Option<&Passphrase>,
) -> Result<(), G2gError> {
    let Some(passphrase) = passphrase else {
        return Ok(());
    };
    crate::remotecertificate::prove_passphrase(send_key(connected, passphrase)).await
}

async fn dial_websocket(
    url: &url::Url,
    hashes: &str,
) -> Result<TlsWebSocket<tokio::net::TcpStream>, G2gError> {
    if url.scheme() != WEBSOCKET_SCHEME {
        return Err(G2gError::NotConfigured);
    }
    crate::remotewtws::dial(url, client_tls(parse_cert_hashes(hashes)?)?).await
}

const FALLBACK_DELAY: Duration = Duration::from_secs(1);

pub(crate) async fn dial_with_fallback(
    location: &str,
    fallback_location: &str,
    hashes: &str,
    congestion: &str,
) -> Result<Connected, G2gError> {
    let url = url::Url::parse(location).map_err(wt_err)?;
    if url.scheme() == WEBSOCKET_SCHEME {
        return dial_websocket(&url, hashes)
            .await
            .map(|websocket| Connected::WebSocket(Box::new(websocket)));
    }
    if fallback_location.is_empty() {
        return dial(location, hashes, &[], congestion)
            .await
            .map(|session| Connected::Quic(Box::new(session)));
    }
    let fallback = url::Url::parse(fallback_location).map_err(wt_err)?;
    let mut quic = pin!(dial(location, hashes, &[], congestion));
    let mut websocket = pin!(async {
        tokio::time::sleep(FALLBACK_DELAY).await;
        dial_websocket(&fallback, hashes).await
    });
    tokio::select! {
        session = &mut quic => match session {
            Ok(session) => Ok(Connected::Quic(Box::new(session))),
            Err(_) => websocket.await.map(|websocket| Connected::WebSocket(Box::new(websocket))),
        },
        websocket_dialed = &mut websocket => match websocket_dialed {
            Ok(websocket) => Ok(Connected::WebSocket(Box::new(websocket))),
            Err(_) => quic.await.map(|session| Connected::Quic(Box::new(session))),
        },
    }
}

fn negotiated_alpn(connection: &Connection) -> Option<Vec<u8>> {
    connection
        .handshake_data()?
        .downcast::<HandshakeData>()
        .ok()?
        .protocol
}

pub(crate) async fn accept(incoming: quinn::Incoming) -> Result<Session, G2gError> {
    let connection = incoming.await.map_err(wt_err)?;
    if negotiated_alpn(&connection).as_deref() == Some(RAW_QUIC_ALPN.as_bytes()) {
        return Ok(Session::raw(connection));
    }
    let request = Request::accept(connection).await.map_err(wt_err)?;
    request.ok().await.map_err(wt_err)
}

/// Dial `url` and complete the HTTP/3 CONNECT handshake, or the raw QUIC
/// handshake for a `quic://` URL, leaving stream opening to the caller. `hashes`
/// is the `server-certificate-hashes` property: empty accepts any certificate a
/// system root signs, otherwise only the listed certificates. `protocols` names the WebTransport subprotocols offered in
/// preference order, which is how a protocol layered on the carrier (MoQT's
/// `moqt-16` / `moqt-18`) states its version, since the QUIC ALPN is always
/// `h3`. The server's pick is `session.response().protocol`. `congestion` is a
/// [`CONGESTION_PROP`] nick.
pub(crate) async fn dial(
    url: &str,
    hashes: &str,
    protocols: &[&str],
    congestion: &str,
) -> Result<Session, G2gError> {
    let url = url::Url::parse(url).map_err(wt_err)?;
    if url.scheme() == RAW_QUIC_SCHEME {
        // raw QUIC states its version in the ALPN, so it has no subprotocols to offer
        if !protocols.is_empty() {
            return Err(G2gError::NotConfigured);
        }
        return dial_raw(&url, hashes, congestion).await;
    }
    let mut transport = quinn::TransportConfig::default();
    transport.congestion_controller_factory(congestion_controllers(congestion));
    let config = client_config(hashes, web_transport_quinn::ALPN, Arc::new(transport))?;
    let endpoint = Endpoint::client((Ipv6Addr::UNSPECIFIED, 0).into()).map_err(wt_err)?;
    let client = Client::new(endpoint, config);
    let mut request = ConnectRequest::new(url);
    for protocol in protocols {
        request = request.with_protocol(*protocol);
    }
    client.connect(request).await.map_err(wt_err)
}

/// The `congestion-control` spec, shared by the WebTransport client and server
/// elements (`web-transport-quinn` takes the same choice on both builders).
pub(crate) const CONGESTION_PROP: PropertySpec = PropertySpec::new(
    "congestion-control",
    PropKind::Str,
    "QUIC congestion controller: default or throughput (CUBIC), low-latency (BBR)",
)
.with_default("default")
.with_enum_values("default | throughput | low-latency");

/// Map a `congestion-control` nick to the algorithm both builders take. `None`
/// for anything else, which is how [`set_congestion`] rejects it.
fn congestion(nick: &str) -> Option<CongestionControl> {
    match nick {
        "default" => Some(CongestionControl::Default),
        "throughput" => Some(CongestionControl::Throughput),
        "low-latency" => Some(CongestionControl::LowLatency),
        _ => None,
    }
}

/// The stored nick as an algorithm, for a builder. Unknown text never gets
/// stored, so the fallback only covers a never-set value.
pub(crate) fn congestion_control(nick: &str) -> CongestionControl {
    congestion(nick).unwrap_or(CongestionControl::Default)
}

/// The `congestion-control` half of `set_property`: store the nick if it names
/// an algorithm. A launch line is checked against `enum_values` before it gets
/// here, a direct `set_property` call is not.
pub(crate) fn set_congestion(target: &mut String, value: &PropValue) -> Result<(), PropError> {
    let nick = value.as_str().ok_or(PropError::Type)?;
    congestion(nick).ok_or(PropError::Value)?;
    *target = nick.to_string();
    Ok(())
}

#[derive(Clone)]
pub struct SelfSignedCertificate {
    pub certificate_pem: String,
    pub private_key_pem: String,
    pub sha256_hex: String,
}

impl core::fmt::Debug for SelfSignedCertificate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SelfSignedCertificate")
            .field("sha256_hex", &self.sha256_hex)
            .finish_non_exhaustive()
    }
}

// browsers accept a serverCertificateHashes certificate only when it is valid for at most 14 days
const CERTIFICATE_LIFETIME: time::Duration = time::Duration::days(13);
// clients whose clock runs behind the host's still see the certificate as valid
const CERTIFICATE_BACKDATE: time::Duration = time::Duration::hours(1);

pub fn generate_certificate() -> Result<SelfSignedCertificate, rcgen::Error> {
    let mut params = rcgen::CertificateParams::new(vec!["localhost".to_string()])?;
    let now = time::OffsetDateTime::now_utc();
    params.not_before = now - CERTIFICATE_BACKDATE;
    params.not_after = now + CERTIFICATE_LIFETIME;
    let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256)?;
    let certificate = params.self_signed(&key)?;
    let digest = crypto::sha256(&crypto::default_provider(), certificate.der());
    Ok(SelfSignedCertificate {
        certificate_pem: certificate.pem(),
        private_key_pem: key.serialize_pem(),
        sha256_hex: hex_encode(digest.as_ref()),
    })
}

pub fn certificate_from_pem(
    certificate_pem: String,
    private_key_pem: String,
) -> Result<SelfSignedCertificate, G2gError> {
    let (chain, _) = parse_certificate(certificate_pem.as_bytes(), private_key_pem.as_bytes())?;
    let digest = crypto::sha256(&crypto::default_provider(), &chain[0]);
    Ok(SelfSignedCertificate {
        certificate_pem,
        private_key_pem,
        sha256_hex: hex_encode(digest.as_ref()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn a_saved_certificate_loads_with_its_generated_hash() {
        let generated = generate_certificate().unwrap();
        let loaded = certificate_from_pem(
            generated.certificate_pem.clone(),
            generated.private_key_pem.clone(),
        )
        .unwrap();
        assert_eq!(loaded.sha256_hex, generated.sha256_hex);
        assert!(certificate_from_pem(String::new(), generated.private_key_pem).is_err());
    }

    #[test]
    fn a_camera_that_sends_right_after_another_sees_the_queue_the_other_found_empty() {
        const EMPTY: usize = 1000;
        const BACKLOGGED: usize = 10;
        let start = Instant::now();
        let mut queue = DatagramQueue {
            empty_space: EMPTY,
            emptied_at: start,
            backlog_since: None,
        };
        let last_checked = Instant::now();
        std::thread::sleep(Duration::from_millis(1));
        assert_eq!(queue.backlog_since(last_checked, EMPTY), None);
        assert_eq!(queue.backlog_since(last_checked, BACKLOGGED), None);
        std::thread::sleep(Duration::from_millis(1));
        let next_check = Instant::now();
        let backlog = queue.backlog_since(next_check, BACKLOGGED);
        assert!(backlog.is_some_and(|since| since <= next_check));
    }

    async fn wait_until(mut condition: impl FnMut() -> bool) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while !condition() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the condition holds within 5 s");
    }

    async fn forward(from: &tokio::net::UdpSocket, to: &tokio::net::UdpSocket) {
        let mut packet = vec![0u8; 65536];
        loop {
            let length = from.recv(&mut packet).await.unwrap();
            to.send(&packet[..length]).await.unwrap();
        }
    }

    #[tokio::test]
    async fn packets_the_peer_never_acknowledged_are_not_delivered() {
        const PAYLOAD: usize = 8_000;
        for scheme in ["quic", "https"] {
            let generated = generate_certificate().unwrap();
            let (chain, key) = parse_certificate(
                generated.certificate_pem.as_bytes(),
                generated.private_key_pem.as_bytes(),
            )
            .unwrap();
            let listener = listen("127.0.0.1:0".parse().unwrap(), chain, key, "default").unwrap();
            let receiver = tokio::spawn({
                let listener = listener.clone();
                async move {
                    let session = accept(listener.accept().await.unwrap()).await.unwrap();
                    let mut stream = session.accept_uni().await.unwrap();
                    let _ = stream.read_to_end(usize::MAX).await;
                }
            });
            let sender_side = Arc::new(tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap());
            let receiver_side = Arc::new(tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap());
            receiver_side
                .connect(listener.local_addr().unwrap())
                .await
                .unwrap();
            let location = format!("{scheme}://{}", sender_side.local_addr().unwrap());
            let link = tokio::spawn({
                let (sender_side, receiver_side) = (sender_side.clone(), receiver_side.clone());
                async move {
                    let (_, sender) = sender_side.peek_from(&mut [0u8; 1]).await.unwrap();
                    sender_side.connect(sender).await.unwrap();
                    tokio::join!(
                        forward(&sender_side, &receiver_side),
                        forward(&receiver_side, &sender_side),
                    );
                }
            });

            let session = dial(&location, &generated.sha256_hex, &[], "default")
                .await
                .unwrap();
            let mut stream = session.open_uni().await.unwrap();
            let before = acknowledged_bytes(&session);
            stream.write_all(&[0u8; PAYLOAD]).await.unwrap();
            wait_until(|| acknowledged_bytes(&session) >= before + PAYLOAD as u64).await;

            link.abort();
            let acknowledged = acknowledged_bytes(&session);
            let sent_minus_lost = || {
                let stats = Connection::stats(&session);
                stats.udp_tx.bytes - stats.path.lost_bytes
            };
            let sent = sent_minus_lost();
            stream.write_all(&[0u8; PAYLOAD]).await.unwrap();
            wait_until(|| sent_minus_lost() >= sent + PAYLOAD as u64).await;
            // the acknowledgement of an earlier packet can still arrive after the link is cut
            assert!(
                acknowledged_bytes(&session) < acknowledged + PAYLOAD as u64,
                "{scheme}"
            );
            receiver.abort();
        }
    }

    #[test]
    fn listener_location_binds_an_ip_literal_for_either_scheme() {
        let v4: SocketAddr = "127.0.0.1:4433".parse().unwrap();
        let v6: SocketAddr = "[::1]:4433".parse().unwrap();
        assert_eq!(bind_address("quic://127.0.0.1:4433"), Ok(v4));
        assert_eq!(bind_address("https://127.0.0.1:4433"), Ok(v4));
        assert_eq!(bind_address("quic://[::1]:4433"), Ok(v6));
        assert_eq!(bind_address("https://[::1]:4433/path"), Ok(v6));
        // a listener binds an address, so a name or a missing port is refused
        assert_eq!(
            bind_address("quic://localhost:4433"),
            Err(G2gError::NotConfigured)
        );
        assert_eq!(
            bind_address("quic://127.0.0.1"),
            Err(G2gError::NotConfigured)
        );
    }
}
