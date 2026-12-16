// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use core::time::Duration;

use futures_util::{SinkExt, StreamExt};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::WebSocketStream;
use web_transport_quinn::quinn::rustls;

use g2g_core::g2g_warn;
use g2g_core::log::Target;
use g2g_core::wire::{decode_packet, encode_packet};
use g2g_core::{G2gError, NetworkFailure, PipelinePacket};

use crate::abortondrop::AbortOnDrop;
use crate::datachannel::{DataChannelTransportEnds, MAX_MESSAGE_SIZE};
use crate::datagrammessage::DatagramOutbox;
use crate::remotecertificate::{accept_tls, dial_tls};
use crate::remotetls::HANDSHAKE_TIMEOUT;
use crate::remotewire::{map_wire, END_OF_STREAM_RECEIPT_TIMEOUT};
use crate::remotewtio::{wt_err, ConnectionChannels};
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

const QUEUED_VIDEO_PACKETS: usize = 1;
const RECEIVED_VIDEO_PACKETS: usize = 2;

pub(crate) type TlsWebSocket<S> = WebSocketStream<tokio_rustls::TlsStream<S>>;

pub(crate) async fn accept(
    listener: &TcpListener,
    tls: &Arc<rustls::ServerConfig>,
) -> Result<TlsWebSocket<TcpStream>, G2gError> {
    let (tcp, _) = listener.accept().await.map_err(wt_err)?;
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

#[derive(Debug)]
pub struct WsLink {
    video: Option<mpsc::Sender<Vec<u8>>>,
    keyframe_requests: mpsc::UnboundedSender<Message>,
    received_video: mpsc::Receiver<Vec<u8>>,
    keyframe_requested: Arc<AtomicBool>,
    delta_dropped: bool,
    dropping_until_keyframe: bool,
    writer: Option<JoinHandle<()>>,
    end_of_stream_received: Option<oneshot::Receiver<()>>,
    _reader: AbortOnDrop,
}

impl WsLink {
    pub(crate) async fn new<S>(websocket: TlsWebSocket<S>, channels: ConnectionChannels) -> Self
    where
        S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    {
        let (socket_sink, socket_stream) = websocket.split();
        let (video, video_out) = mpsc::channel(QUEUED_VIDEO_PACKETS);
        let (keyframe_requests, requests_out) = mpsc::unbounded_channel();
        let (received_video_in, received_video) = mpsc::channel(RECEIVED_VIDEO_PACKETS);
        let keyframe_requested = Arc::new(AtomicBool::new(false));
        let (end_of_stream_receipt, end_of_stream_received) = oneshot::channel();
        let messages_in = match &channels.data_channel {
            Some(channel) => Some(channel.lock().await.incoming.clone()),
            None => None,
        };
        let writer = tokio::spawn(write_socket(
            socket_sink,
            video_out,
            requests_out,
            channels.clone(),
        ));
        let reader = tokio::spawn(read_socket(
            socket_stream,
            received_video_in,
            messages_in,
            channels,
            keyframe_requested.clone(),
            end_of_stream_receipt,
        ));
        Self {
            video: Some(video),
            keyframe_requests,
            received_video,
            keyframe_requested,
            delta_dropped: false,
            dropping_until_keyframe: false,
            writer: Some(writer),
            end_of_stream_received: Some(end_of_stream_received),
            _reader: AbortOnDrop(reader),
        }
    }

    pub(crate) async fn send(&mut self, packet: &PipelinePacket) -> Result<(), G2gError> {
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
        self.keyframe_requests
            .send(tagged(KEYFRAME_REQUEST_TAG, &[]))
            .map_err(wt_err)
    }

    pub(crate) async fn recv(&mut self) -> Result<Option<PipelinePacket>, G2gError> {
        let packet = match self.received_video.recv().await {
            Some(body) => Some(decode_packet(&body).map_err(map_wire)?),
            None => None,
        };
        if matches!(packet, Some(PipelinePacket::Eos)) {
            self.stop_receiving();
        }
        Ok(packet)
    }

    pub(crate) fn stop_receiving(&self) {
        // a sender that already left has dropped the writer, and nothing waits for this message then
        let _ = self
            .keyframe_requests
            .send(tagged(END_OF_STREAM_RECEIVED_TAG, &[]));
    }

    pub(crate) async fn finish(&mut self, flush_timeout: Duration) -> bool {
        let received = self.end_of_stream_received.take();
        // the socket stays open until the receipt arrives, a close frame first stops the receiver replying
        let acknowledged = match received {
            Some(received) => tokio::time::timeout(END_OF_STREAM_RECEIPT_TIMEOUT, received)
                .await
                .is_ok_and(|receipt| receipt.is_ok()),
            None => false,
        };
        self.video = None;
        if let Some(writer) = self.writer.take() {
            let _ = tokio::time::timeout(flush_timeout, writer).await;
        }
        acknowledged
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
    mut video: mpsc::Receiver<Vec<u8>>,
    mut requests: mpsc::UnboundedReceiver<Message>,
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
            body = video.recv() => match body {
                Some(body) => tagged(VIDEO_TAG, &body),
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
    video: mpsc::Sender<Vec<u8>>,
    messages: Option<mpsc::UnboundedSender<Vec<u8>>>,
    channels: ConnectionChannels,
    keyframe_requested: Arc<AtomicBool>,
    end_of_stream_receipt: oneshot::Sender<()>,
) where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let mut sensors = channels.sensor_intake();
    let mut commands = channels.command_intake();
    let mut end_of_stream_receipt = Some(end_of_stream_receipt);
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
            VIDEO_TAG => {
                if video.send(payload.to_vec()).await.is_err() {
                    return;
                }
            }
            MESSAGE_TAG if payload.len() <= MAX_MESSAGE_SIZE => {
                if let Some(messages) = &messages {
                    let _ = messages.send(payload.to_vec());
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
            KEYFRAME_REQUEST_TAG => keyframe_requested.store(true, Ordering::Relaxed),
            END_OF_STREAM_RECEIVED_TAG => {
                if let Some(receipt) = end_of_stream_receipt.take() {
                    let _ = receipt.send(());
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
