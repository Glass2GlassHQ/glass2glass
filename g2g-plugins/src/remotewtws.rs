// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use core::time::Duration;

use std::sync::Mutex;

use futures_util::stream::{self, BoxStream, SelectAll};
use futures_util::{SinkExt, StreamExt};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::WebSocketStream;
use web_transport_quinn::quinn::rustls;

use g2g_core::g2g_warn;
use g2g_core::log::Target;
use g2g_core::wire::{decode_packet, encode_packet};
use g2g_core::{G2gError, NetworkFailure, PipelinePacket};

use crate::abortondrop::AbortOnDrop;
use crate::acceptclient::accept_client;
use crate::datachannel::{DataChannelTransportEnds, MAX_MESSAGE_SIZE, MAX_UNREAD_MESSAGES};
use crate::datagrammessage::{lock, DatagramOutbox};
use crate::remotecertificate::{accept_tls, dial_tls};
use crate::remotetls::HANDSHAKE_TIMEOUT;
use crate::remotewire::{map_wire, END_OF_STREAM_RECEIPT_TIMEOUT};
use crate::remotewtconnection::ConnectionEnd;
use crate::remotewtio::{
    camera_not_open, cameras_besides_main, warn_camera_unwanted, with_main_camera, wt_err,
    ConnectionChannels, SenderCameras,
};
use crate::remotewttrack::deliver_track_packet;

pub(crate) const WEBSOCKET_SCHEME: &str = "wss";

const VIDEO_TAG: u8 = 0;
const MESSAGE_TAG: u8 = 1;
const KEYFRAME_REQUEST_TAG: u8 = 2;
const TRACK_TAG: u8 = 3;
// the receiver read the sender's Eos
const END_OF_STREAM_RECEIVED_TAG: u8 = 4;
const SENSOR_TAG: u8 = 5;
const COMMAND_TAG: u8 = 6;
const CAMERA_UNWANTED_TAG: u8 = 7;
const CAMERA_LIST_TAG: u8 = 8;

const QUEUED_VIDEO_PACKETS: usize = 1;
const RECEIVED_VIDEO_PACKETS: usize = 2;

pub(crate) type TlsWebSocket<S> = WebSocketStream<tokio_rustls::TlsStream<S>>;

pub(crate) async fn accept(
    listener: &TcpListener,
    tls: &Arc<rustls::ServerConfig>,
) -> Result<TlsWebSocket<TcpStream>, G2gError> {
    let (tcp, _) = accept_client(|| listener.accept()).await;
    let stream = accept_tls(tcp, tls).await?;
    tokio_tungstenite::accept_async(stream)
        .await
        .map_err(wt_err)
}

pub(crate) async fn dial(
    url: &url::Url,
    tls: rustls::ClientConfig,
) -> Result<TlsWebSocket<TcpStream>, G2gError> {
    let host = crate::remotewtio::url_host(url)?;
    let port = url.port().ok_or(G2gError::NotConfigured)?;
    let handshake = async {
        let stream = dial_tls(host, port, tls).await?;
        let (websocket, _) = tokio_tungstenite::client_async(url.as_str(), stream)
            .await
            .map_err(wt_err)?;
        Ok(websocket)
    };
    // a server that accepts the connection and never answers stalls the dial
    tokio::time::timeout(HANDSHAKE_TIMEOUT, handshake)
        .await
        .map_err(|_| G2gError::Network(NetworkFailure::Connect))?
}

fn tagged(tag: u8, payload: &[u8]) -> Message {
    let mut bytes = Vec::with_capacity(1 + payload.len());
    bytes.push(tag);
    bytes.extend_from_slice(payload);
    Message::Binary(bytes)
}

fn camera_tagged(tag: u8, camera: u8, payload: &[u8]) -> Message {
    let mut bytes = Vec::with_capacity(2 + payload.len());
    bytes.extend_from_slice(&[tag, camera]);
    bytes.extend_from_slice(payload);
    Message::Binary(bytes)
}

#[derive(Debug)]
struct CameraEnds {
    video: mpsc::Sender<Vec<u8>>,
    received_video: mpsc::Receiver<Vec<u8>>,
    keyframe_requested: Arc<AtomicBool>,
    refused_by_receiver: Arc<AtomicBool>,
    end_of_stream_received: oneshot::Receiver<()>,
}

#[derive(Debug)]
struct CameraIntake {
    received_video: mpsc::Sender<Vec<u8>>,
    keyframe_requested: Arc<AtomicBool>,
    refused_by_receiver: Arc<AtomicBool>,
    end_of_stream_receipt: Option<oneshot::Sender<()>>,
}

type OutgoingVideo = SelectAll<BoxStream<'static, (u8, Vec<u8>)>>;

#[derive(Debug)]
struct EndOfStreamReceipt {
    camera: u8,
    written: oneshot::Sender<()>,
}

#[derive(Debug)]
pub(crate) struct WsLink {
    pub(crate) sender_cameras: watch::Receiver<SenderCameras>,
    untaken_cameras: Mutex<BTreeMap<u8, CameraEnds>>,
    requests: mpsc::UnboundedSender<Message>,
    end_of_stream_receipts: mpsc::UnboundedSender<EndOfStreamReceipt>,
    writer: Mutex<Option<JoinHandle<()>>>,
    reader: AbortOnDrop,
}

impl WsLink {
    pub(crate) async fn new<S>(
        websocket: TlsWebSocket<S>,
        end: ConnectionEnd,
        cameras: &BTreeSet<u8>,
        channels: ConnectionChannels,
    ) -> Self
    where
        S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    {
        let (socket_sink, socket_stream) = websocket.split();
        let (requests, requests_out) = mpsc::unbounded_channel();
        let (end_of_stream_receipts, receipts_out) = mpsc::unbounded_channel();
        if end == ConnectionEnd::VideoSender {
            let list = tagged(CAMERA_LIST_TAG, &cameras_besides_main(cameras));
            requests.send(list).expect("the writer has not started");
        }
        let (list_arrived, sender_cameras) = watch::channel(None);
        let mut ends = BTreeMap::new();
        let mut intakes = BTreeMap::new();
        let mut outgoing_video = OutgoingVideo::new();
        for &camera in cameras {
            let (video, mut video_out) = mpsc::channel(QUEUED_VIDEO_PACKETS);
            let (received_video_in, received_video) = mpsc::channel(RECEIVED_VIDEO_PACKETS);
            let (end_of_stream_receipt, end_of_stream_received) = oneshot::channel();
            let keyframe_requested = Arc::new(AtomicBool::new(false));
            let refused_by_receiver = Arc::new(AtomicBool::new(false));
            outgoing_video.push(
                stream::poll_fn(move |cx| video_out.poll_recv(cx))
                    .map(move |body| (camera, body))
                    .boxed(),
            );
            let intake = CameraIntake {
                received_video: received_video_in,
                keyframe_requested: keyframe_requested.clone(),
                refused_by_receiver: refused_by_receiver.clone(),
                end_of_stream_receipt: Some(end_of_stream_receipt),
            };
            intakes.insert(camera, intake);
            let camera_ends = CameraEnds {
                video,
                received_video,
                keyframe_requested,
                refused_by_receiver,
                end_of_stream_received,
            };
            ends.insert(camera, camera_ends);
        }
        let messages_in = match &channels.data_channel {
            Some(channel) => Some(channel.lock().await.incoming.clone()),
            None => None,
        };
        let writer = tokio::spawn(write_socket(
            socket_sink,
            outgoing_video,
            requests_out,
            receipts_out,
            channels.clone(),
        ));
        let reader = tokio::spawn(read_socket(
            socket_stream,
            intakes,
            list_arrived,
            messages_in,
            channels,
            requests.clone(),
        ));
        Self {
            sender_cameras,
            untaken_cameras: Mutex::new(ends),
            requests,
            end_of_stream_receipts,
            writer: Mutex::new(Some(writer)),
            reader: AbortOnDrop(reader),
        }
    }

    pub(crate) async fn close(&self, flush_timeout: Duration) {
        // the writer closes the socket once no camera can send
        lock(&self.untaken_cameras).clear();
        let writer = lock(&self.writer).take();
        if let Some(writer) = writer {
            let _ = tokio::time::timeout(flush_timeout, writer).await;
        }
    }

    pub(crate) fn abandon(&self) {
        self.reader.0.abort();
        if let Some(writer) = lock(&self.writer).take() {
            writer.abort();
        }
    }
}

#[derive(Debug)]
pub struct WsStream {
    link: Arc<WsLink>,
    camera: u8,
    video: Option<mpsc::Sender<Vec<u8>>>,
    received_video: mpsc::Receiver<Vec<u8>>,
    keyframe_requested: Arc<AtomicBool>,
    refused_by_receiver: Arc<AtomicBool>,
    refusal_logged: bool,
    delta_dropped: bool,
    dropping_until_keyframe: bool,
    end_of_stream_received: Option<oneshot::Receiver<()>>,
}

impl WsStream {
    pub(crate) fn take(link: &Arc<WsLink>, camera: u8) -> Result<Self, G2gError> {
        let ends = lock(&link.untaken_cameras).remove(&camera);
        let ends = ends.ok_or_else(|| camera_not_open(camera))?;
        Ok(Self {
            link: link.clone(),
            camera,
            video: Some(ends.video),
            received_video: ends.received_video,
            keyframe_requested: ends.keyframe_requested,
            refused_by_receiver: ends.refused_by_receiver,
            refusal_logged: false,
            delta_dropped: false,
            dropping_until_keyframe: false,
            end_of_stream_received: Some(ends.end_of_stream_received),
        })
    }

    pub(crate) async fn send(&mut self, packet: &PipelinePacket) -> Result<(), G2gError> {
        if self.refused_by_receiver.load(Ordering::Relaxed) {
            if !self.refusal_logged {
                warn_camera_unwanted(self.camera);
                self.refusal_logged = true;
            }
            return Ok(());
        }
        let body = encode_packet(packet).map_err(map_wire)?;
        let video = self.video.as_ref().ok_or(G2gError::NotConfigured)?;
        let keyframe = match packet {
            PipelinePacket::DataFrame(frame) => frame.timing.keyframe,
            _ => return video.send(body).await.map_err(wt_err),
        };
        if keyframe {
            self.dropping_until_keyframe = false;
            return video.send(body).await.map_err(wt_err);
        }
        if self.dropping_until_keyframe {
            return Ok(());
        }
        match video.try_send(body) {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Full(_)) => {
                // later delta frames reference this one
                self.dropping_until_keyframe = true;
                self.delta_dropped = true;
                Ok(())
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Err(G2gError::Network(NetworkFailure::Stream))
            }
        }
    }

    pub(crate) fn take_keyframe_request(&mut self) -> bool {
        let requested = self.keyframe_requested.swap(false, Ordering::Relaxed);
        core::mem::take(&mut self.delta_dropped) || requested
    }

    pub(crate) fn request_keyframe(&mut self) -> Result<(), G2gError> {
        self.link
            .requests
            .send(camera_tagged(KEYFRAME_REQUEST_TAG, self.camera, &[]))
            .map_err(wt_err)
    }

    pub(crate) async fn recv(&mut self) -> Result<Option<PipelinePacket>, G2gError> {
        match self.received_video.recv().await {
            Some(body) => Ok(Some(decode_packet(&body).map_err(map_wire)?)),
            None => Ok(None),
        }
    }

    pub(crate) async fn confirm_end_of_stream(&self) {
        let (written, receipt_written) = oneshot::channel();
        let receipt = EndOfStreamReceipt {
            camera: self.camera,
            written,
        };
        // a sender that already left has dropped the writer, and nothing waits for this message then
        let _ = self.link.end_of_stream_receipts.send(receipt);
        let _ = receipt_written.await;
    }

    pub(crate) async fn finish(&mut self) -> bool {
        let received = self.end_of_stream_received.take();
        // the socket stays open until the receipt arrives, a close frame first stops the receiver replying
        let acknowledged = match received {
            Some(received) => tokio::time::timeout(END_OF_STREAM_RECEIPT_TIMEOUT, received)
                .await
                .is_ok_and(|receipt| receipt.is_ok()),
            None => false,
        };
        self.video = None;
        acknowledged || self.refused_by_receiver.load(Ordering::Relaxed)
    }
}

async fn newest_messages(outbox: Option<&Arc<impl DatagramOutbox>>, tag: u8) -> Vec<Vec<u8>> {
    let Some(outbox) = outbox else {
        return core::future::pending().await;
    };
    outbox.wait_for_unsent().await;
    outbox.take_tagged(tag)
}

async fn send_all<S>(
    socket: &mut futures_util::stream::SplitSink<TlsWebSocket<S>, Message>,
    messages: Vec<Vec<u8>>,
) -> Result<(), G2gError>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    for message in messages {
        socket
            .send(Message::Binary(message))
            .await
            .map_err(wt_err)?;
    }
    Ok(())
}

async fn write_socket<S>(
    mut socket: futures_util::stream::SplitSink<TlsWebSocket<S>, Message>,
    mut video: OutgoingVideo,
    mut requests: mpsc::UnboundedReceiver<Message>,
    mut end_of_stream_receipts: mpsc::UnboundedReceiver<EndOfStreamReceipt>,
    channels: ConnectionChannels,
) where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let mut ends = match &channels.data_channel {
        Some(channel) => Some(channel.lock().await),
        None => None,
    };
    let greeting = ends
        .as_mut()
        .and_then(|ends| ends.greeting_for_new_connection())
        .map(|greeting| tagged(MESSAGE_TAG, greeting));
    if let Some(greeting) = greeting {
        if socket.send(greeting).await.is_err() {
            return;
        }
    }
    let mut messages_open = ends.is_some();
    let mut track = match &channels.track_outgoing {
        Some(track) => Some(track.lock().await),
        None => None,
    };
    let mut track_open = track.is_some();
    loop {
        let message = tokio::select! {
            biased;
            Some(request) = requests.recv() => request,
            Some(receipt) = end_of_stream_receipts.recv() => {
                let message = camera_tagged(END_OF_STREAM_RECEIVED_TAG, receipt.camera, &[]);
                if socket.send(message).await.is_err() {
                    return;
                }
                let _ = receipt.written.send(());
                continue;
            }
            message = async {
                let DataChannelTransportEnds { outgoing, .. } = &mut **ends.as_mut()?;
                outgoing.recv().await
            }, if messages_open => match message {
                Some(message) => tagged(MESSAGE_TAG, &message),
                None => {
                    messages_open = false;
                    continue;
                }
            },
            commands = newest_messages(channels.command_outbox.as_ref(), COMMAND_TAG) => {
                if send_all(&mut socket, commands).await.is_err() {
                    return;
                }
                continue;
            }
            readings = newest_messages(channels.sensor_outbox.as_ref(), SENSOR_TAG) => {
                if send_all(&mut socket, readings).await.is_err() {
                    return;
                }
                continue;
            }
            body = async { track.as_mut()?.recv().await }, if track_open => match body {
                Some(body) => tagged(TRACK_TAG, &body),
                None => {
                    track_open = false;
                    continue;
                }
            },
            body = video.next() => match body {
                Some((camera, body)) => camera_tagged(VIDEO_TAG, camera, &body),
                None => {
                    let _ = socket.close().await;
                    return;
                }
            },
        };
        if socket.send(message).await.is_err() {
            return;
        }
    }
}

async fn read_socket<S>(
    mut socket: futures_util::stream::SplitStream<TlsWebSocket<S>>,
    mut cameras: BTreeMap<u8, CameraIntake>,
    list_arrived: watch::Sender<SenderCameras>,
    mut messages: Option<mpsc::Sender<Vec<u8>>>,
    channels: ConnectionChannels,
    requests: mpsc::UnboundedSender<Message>,
) where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let mut sensors = channels.sensor_intake();
    let mut commands = channels.command_intake();
    let mut refused_cameras = BTreeSet::new();
    loop {
        let bytes = match socket.next().await {
            None | Some(Ok(Message::Close(_))) => return,
            Some(Ok(Message::Binary(bytes))) => bytes,
            Some(Ok(_)) => continue,
            Some(Err(_)) => break,
        };
        let Some((&tag, payload)) = bytes.split_first() else {
            break;
        };
        match tag {
            VIDEO_TAG | KEYFRAME_REQUEST_TAG | END_OF_STREAM_RECEIVED_TAG | CAMERA_UNWANTED_TAG => {
                let Some((&camera, body)) = payload.split_first() else {
                    break;
                };
                let Some(intake) = cameras.get_mut(&camera) else {
                    if tag == VIDEO_TAG && refused_cameras.insert(camera) {
                        // the send fails once the writer stopped, and the connection is closing then
                        let _ = requests.send(camera_tagged(CAMERA_UNWANTED_TAG, camera, &[]));
                    }
                    continue;
                };
                match tag {
                    VIDEO_TAG => {
                        // the send fails once the camera's stream ended
                        let _ = intake.received_video.send(body.to_vec()).await;
                    }
                    KEYFRAME_REQUEST_TAG => {
                        intake.keyframe_requested.store(true, Ordering::Relaxed)
                    }
                    CAMERA_UNWANTED_TAG => {
                        intake.refused_by_receiver.store(true, Ordering::Relaxed);
                        // a finished camera waits for this receipt
                        intake.end_of_stream_receipt = None;
                    }
                    _ => {
                        if let Some(receipt) = intake.end_of_stream_receipt.take() {
                            let _ = receipt.send(());
                        }
                    }
                }
            }
            CAMERA_LIST_TAG => {
                list_arrived.send_replace(Some(with_main_camera(payload)));
            }
            MESSAGE_TAG if payload.len() <= MAX_MESSAGE_SIZE => {
                let queued = messages
                    .as_ref()
                    .map(|messages| messages.try_send(payload.to_vec()));
                // a websocket has no flow control for one channel, so waiting here stops the video too
                if let Some(Err(TrySendError::Full(_))) = queued {
                    g2g_warn!(
                        Target::category("remotewt"),
                        "no more messages are delivered, the application left {MAX_UNREAD_MESSAGES} messages unread"
                    );
                    messages = None;
                }
            }
            SENSOR_TAG => {
                if sensors.receive(payload).is_err() {
                    break;
                }
            }
            COMMAND_TAG => {
                if commands.receive(payload).is_err() {
                    break;
                }
            }
            TRACK_TAG => {
                let Ok(packet) = decode_packet(payload) else {
                    break;
                };
                if let Some(track) = &channels.track_incoming {
                    if deliver_track_packet(track, packet).await.is_err() {
                        return;
                    }
                }
            }
            _ => break,
        }
    }
    g2g_warn!(
        Target::category("remotewt"),
        "websocket closed on a read error or a malformed message"
    );
}
