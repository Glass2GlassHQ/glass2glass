// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::sync::{Mutex, PoisonError};

use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::UnixStream;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, Mutex as AsyncMutex};
use tokio::task::JoinHandle;
use tokio::time::{Duration, Instant};

use g2g_core::bus::{Bus, BusMessage};
use g2g_core::frame::Frame;
use g2g_core::runtime::{PipelineProgress, SeekOutcome, SeekRefusal, StateController};
use g2g_core::segment::Seek;
use g2g_core::wire::{
    decode_bus_message, decode_packet, decode_seek, encode_bus_message, encode_packet, encode_seek,
};
use g2g_core::{
    Caps, Dim, G2gError, LatencyReport, NetworkFailure, PipelinePacket, PipelineState, PropError,
    PropKind, PropValue, PropertySpec,
};

use crate::filesink::io_err;
use crate::remotewire::{map_wire, send_frame_bytes, FramedRead, MAX_WIRE_BODY};

const DATA_TAG: u8 = 0;
const STATE_TAG: u8 = 1;
const ERROR_TAG: u8 = 2;
const LATENCY_TAG: u8 = 3;
const SEEK_TAG: u8 = 4;
const SEEK_ANSWER_TAG: u8 = 5;
const BUS_TAG: u8 = 6;
const POSITION_TAG: u8 = 7;
const DURATION_TAG: u8 = 8;

pub(crate) const PROPERTIES: &[PropertySpec] = &[
    PropertySpec::new("fdin", PropKind::Int, "file descriptor to read from")
        .with_range("-1", "2147483647")
        .with_default("-1"),
    PropertySpec::new("fdout", PropKind::Int, "file descriptor to write to")
        .with_range("-1", "2147483647")
        .with_default("-1"),
    PropertySpec::new(
        "max-width",
        PropKind::Uint,
        "widest video the peer may announce, in pixels",
    )
    .with_range("1", "4294967295")
    .with_default("16384"),
    PropertySpec::new(
        "max-height",
        PropKind::Uint,
        "tallest video the peer may announce, in pixels",
    )
    .with_range("1", "4294967295")
    .with_default("16384"),
    PropertySpec::new(
        "max-packet-size",
        PropKind::Uint,
        "largest message the peer may send, in bytes",
    )
    .with_range("1", "4294967295")
    .with_default("536870912"),
    PropertySpec::new(
        "max-message-size",
        PropKind::Uint,
        "longest error text the peer may send, in bytes",
    )
    .with_range("1", "4294967295")
    .with_default("4096"),
    PropertySpec::new(
        "max-control-rate",
        PropKind::Uint,
        "most control messages the peer may send per second",
    )
    .with_range("1", "4294967295")
    .with_default("200"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IpcLimits {
    pub(crate) max_width: u32,
    pub(crate) max_height: u32,
    pub(crate) max_packet_size: u32,
    pub(crate) max_message_size: u32,
    pub(crate) max_control_rate: u32,
}

impl Default for IpcLimits {
    fn default() -> Self {
        Self {
            max_width: 16384,
            max_height: 16384,
            max_packet_size: MAX_WIRE_BODY as u32,
            max_message_size: 4096,
            max_control_rate: 200,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IpcFds {
    pub(crate) fdin: RawFd,
    pub(crate) fdout: RawFd,
}

impl Default for IpcFds {
    fn default() -> Self {
        Self {
            fdin: -1,
            fdout: -1,
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct IpcSettings {
    pub(crate) fds: IpcFds,
    pub(crate) limits: IpcLimits,
}

fn positive_u32(value: &PropValue) -> Result<u32, PropError> {
    let wide = value.as_uint().ok_or(PropError::Type)?;
    u32::try_from(wide)
        .ok()
        .filter(|&narrow| narrow > 0)
        .ok_or(PropError::Value)
}

fn fd_of(value: &PropValue) -> Result<RawFd, PropError> {
    let wide = value.as_int().ok_or(PropError::Type)?;
    RawFd::try_from(wide)
        .ok()
        .filter(|&fd| fd >= -1)
        .ok_or(PropError::Value)
}

impl IpcSettings {
    pub(crate) fn set(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        match name {
            "fdin" => self.fds.fdin = fd_of(value)?,
            "fdout" => self.fds.fdout = fd_of(value)?,
            "max-width" => self.limits.max_width = positive_u32(value)?,
            "max-height" => self.limits.max_height = positive_u32(value)?,
            "max-packet-size" => self.limits.max_packet_size = positive_u32(value)?,
            "max-message-size" => self.limits.max_message_size = positive_u32(value)?,
            "max-control-rate" => self.limits.max_control_rate = positive_u32(value)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    pub(crate) fn get(&self, name: &str) -> Option<PropValue> {
        let value = match name {
            "fdin" => PropValue::Int(i64::from(self.fds.fdin)),
            "fdout" => PropValue::Int(i64::from(self.fds.fdout)),
            "max-width" => PropValue::Uint(u64::from(self.limits.max_width)),
            "max-height" => PropValue::Uint(u64::from(self.limits.max_height)),
            "max-packet-size" => PropValue::Uint(u64::from(self.limits.max_packet_size)),
            "max-message-size" => PropValue::Uint(u64::from(self.limits.max_message_size)),
            "max-control-rate" => PropValue::Uint(u64::from(self.limits.max_control_rate)),
            _ => return None,
        };
        Some(value)
    }
}

#[derive(Debug)]
pub(crate) enum IpcMessage {
    Data(PipelinePacket),
    State(PipelineState),
    Error(String),
    Latency(LatencyReport),
    Seek { id: u32, seek: Seek },
    SeekAnswer { id: u32, outcome: SeekOutcome },
    Bus(BusMessage),
    Position(u64),
    Duration(u64),
}

fn violation() -> G2gError {
    G2gError::Network(NetworkFailure::Stream)
}

pub(crate) fn encode_message(message: &IpcMessage) -> Result<Vec<u8>, G2gError> {
    let mut body = Vec::new();
    match message {
        IpcMessage::Data(packet) => {
            body.push(DATA_TAG);
            body.extend_from_slice(&encode_packet(packet).map_err(map_wire)?);
        }
        IpcMessage::State(state) => body.extend_from_slice(&[STATE_TAG, state.as_u8()]),
        IpcMessage::Error(text) => {
            body.push(ERROR_TAG);
            body.extend_from_slice(text.as_bytes());
        }
        IpcMessage::Latency(latency) => {
            body.extend_from_slice(&[LATENCY_TAG, u8::from(latency.live)]);
            body.extend_from_slice(&latency.min_ns.to_le_bytes());
            body.push(u8::from(latency.max_ns.is_some()));
            body.extend_from_slice(&latency.max_ns.unwrap_or(0).to_le_bytes());
        }
        IpcMessage::Seek { id, seek } => {
            body.push(SEEK_TAG);
            body.extend_from_slice(&id.to_le_bytes());
            body.extend_from_slice(&encode_seek(seek));
        }
        IpcMessage::SeekAnswer { id, outcome } => {
            body.push(SEEK_ANSWER_TAG);
            body.extend_from_slice(&id.to_le_bytes());
            put_outcome(&mut body, *outcome)?;
        }
        IpcMessage::Bus(message) => {
            body.push(BUS_TAG);
            body.extend_from_slice(&encode_bus_message(message).map_err(map_wire)?);
        }
        IpcMessage::Position(ns) => {
            body.push(POSITION_TAG);
            body.extend_from_slice(&ns.to_le_bytes());
        }
        IpcMessage::Duration(ns) => {
            body.push(DURATION_TAG);
            body.extend_from_slice(&ns.to_le_bytes());
        }
    }
    Ok(body)
}

fn put_outcome(body: &mut Vec<u8>, outcome: SeekOutcome) -> Result<(), G2gError> {
    let code = match outcome {
        SeekOutcome::Served => 0,
        SeekOutcome::Superseded => 1,
        SeekOutcome::Refused(SeekRefusal::NonFlushing) => 2,
        SeekOutcome::Refused(SeekRefusal::OutsideLiveWindow { start_ns, stop_ns }) => {
            body.push(3);
            body.extend_from_slice(&start_ns.to_le_bytes());
            body.extend_from_slice(&stop_ns.to_le_bytes());
            return Ok(());
        }
        SeekOutcome::Refused(SeekRefusal::NoLiveWindow) => 4,
        SeekOutcome::Refused(SeekRefusal::UnknownDuration) => 5,
        SeekOutcome::Refused(SeekRefusal::NothingSeekable) => 6,
        SeekOutcome::Refused(_) => return Err(G2gError::SeekRefused),
    };
    body.push(code);
    Ok(())
}

fn get_outcome(bytes: &[u8]) -> Result<SeekOutcome, G2gError> {
    let refused = |refusal| Ok(SeekOutcome::Refused(refusal));
    match bytes {
        [0] => Ok(SeekOutcome::Served),
        [1] => Ok(SeekOutcome::Superseded),
        [2] => refused(SeekRefusal::NonFlushing),
        [3, window @ ..] if window.len() == 16 => refused(SeekRefusal::OutsideLiveWindow {
            start_ns: u64_at(window, 0)?,
            stop_ns: u64_at(window, 8)?,
        }),
        [4] => refused(SeekRefusal::NoLiveWindow),
        [5] => refused(SeekRefusal::UnknownDuration),
        [6] => refused(SeekRefusal::NothingSeekable),
        _ => Err(violation()),
    }
}

fn u64_at(bytes: &[u8], offset: usize) -> Result<u64, G2gError> {
    let field = bytes.get(offset..offset + 8).ok_or_else(violation)?;
    Ok(u64::from_le_bytes(
        field.try_into().map_err(|_| violation())?,
    ))
}

fn exact_u64(bytes: &[u8]) -> Result<u64, G2gError> {
    let field: [u8; 8] = bytes.try_into().map_err(|_| violation())?;
    Ok(u64::from_le_bytes(field))
}

fn u32_at(bytes: &[u8]) -> Result<(u32, &[u8]), G2gError> {
    let (field, rest) = bytes.split_first_chunk::<4>().ok_or_else(violation)?;
    Ok((u32::from_le_bytes(*field), rest))
}

fn get_latency(bytes: &[u8]) -> Result<LatencyReport, G2gError> {
    let [live, rest @ ..] = bytes else {
        return Err(violation());
    };
    if rest.len() != 17 {
        return Err(violation());
    }
    let live = match live {
        0 => false,
        1 => true,
        _ => return Err(violation()),
    };
    let max_ns = match rest[8] {
        0 => None,
        1 => Some(u64_at(rest, 9)?),
        _ => return Err(violation()),
    };
    Ok(LatencyReport {
        live,
        min_ns: u64_at(rest, 0)?,
        max_ns,
    })
}

pub(crate) fn decode_message(body: &[u8], limits: &IpcLimits) -> Result<IpcMessage, G2gError> {
    let (&tag, rest) = body.split_first().ok_or_else(violation)?;
    match tag {
        DATA_TAG => Ok(IpcMessage::Data(decode_packet(rest).map_err(map_wire)?)),
        STATE_TAG => {
            let state = match rest {
                [0] => PipelineState::Null,
                [1] => PipelineState::Ready,
                [2] => PipelineState::Paused,
                [3] => PipelineState::Playing,
                _ => return Err(violation()),
            };
            Ok(IpcMessage::State(state))
        }
        ERROR_TAG => {
            if rest.len() > limits.max_message_size as usize {
                return Err(violation());
            }
            let text = core::str::from_utf8(rest).map_err(|_| violation())?;
            Ok(IpcMessage::Error(text.into()))
        }
        LATENCY_TAG => Ok(IpcMessage::Latency(get_latency(rest)?)),
        SEEK_TAG => {
            let (id, seek) = u32_at(rest)?;
            let seek = decode_seek(seek).map_err(map_wire)?;
            Ok(IpcMessage::Seek { id, seek })
        }
        SEEK_ANSWER_TAG => {
            let (id, outcome) = u32_at(rest)?;
            let outcome = get_outcome(outcome)?;
            Ok(IpcMessage::SeekAnswer { id, outcome })
        }
        BUS_TAG => Ok(IpcMessage::Bus(decode_bus_message(rest).map_err(map_wire)?)),
        POSITION_TAG => Ok(IpcMessage::Position(exact_u64(rest)?)),
        DURATION_TAG => Ok(IpcMessage::Duration(exact_u64(rest)?)),
        _ => Err(violation()),
    }
}

fn fixed_within(dim: &Dim, max: u32) -> bool {
    match dim {
        Dim::Fixed(value) => *value <= max,
        Dim::Range { max: upper, .. } => *upper <= max,
        Dim::Any => false,
    }
}

pub(crate) fn check_caps(caps: &Caps, limits: &IpcLimits) -> Result<(), G2gError> {
    let Some((width, height, _)) = caps.dims() else {
        return Ok(());
    };
    if fixed_within(width, limits.max_width) && fixed_within(height, limits.max_height) {
        return Ok(());
    }
    Err(violation())
}

pub(crate) fn check_frame(frame: &Frame, caps: Option<&Caps>) -> Result<(), G2gError> {
    let Some(Caps::RawVideo {
        format,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        ..
    }) = caps
    else {
        return Ok(());
    };
    let Some(stride) = format.row_stride(*width) else {
        return Ok(());
    };
    let Some(needed) = format.frame_bytes(u64::from(stride), u64::from(*height)) else {
        return Ok(());
    };
    let carried = frame
        .domain
        .as_system_slice()
        .map_or(0, |bytes| bytes.len());
    if (carried as u64) < needed {
        return Err(violation());
    }
    Ok(())
}

#[derive(Debug)]
pub(crate) struct ControlRate {
    window_start: Option<Instant>,
    count: u32,
}

impl ControlRate {
    pub(crate) fn new() -> Self {
        Self {
            window_start: None,
            count: 0,
        }
    }

    pub(crate) fn admit(&mut self, limits: &IpcLimits) -> Result<(), G2gError> {
        let now = Instant::now();
        let window_open = self
            .window_start
            .is_some_and(|start| now.duration_since(start) < Duration::from_secs(1));
        if !window_open {
            self.window_start = Some(now);
            self.count = 0;
        }
        self.count += 1;
        if self.count > limits.max_control_rate {
            return Err(violation());
        }
        Ok(())
    }
}

fn stream_of(fd: RawFd) -> Result<UnixStream, G2gError> {
    if fd < 0 {
        return Err(G2gError::NotConfigured);
    }
    // SAFETY: `fdin` / `fdout` hand this element a descriptor nothing else in the process uses, as gst's ipcpipeline elements require
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    let stream = std::os::unix::net::UnixStream::from(owned);
    stream.set_nonblocking(true).map_err(io_err)?;
    UnixStream::from_std(stream).map_err(io_err)
}

#[derive(Debug)]
pub(crate) struct IpcWriter {
    half: OwnedWriteHalf,
    sent_state: Option<PipelineState>,
    sent_latency: Option<LatencyReport>,
    sent_duration: Option<u64>,
}

#[derive(Debug)]
pub(crate) struct IpcConnection {
    pub(crate) reader: OwnedReadHalf,
    pub(crate) writer: Arc<AsyncMutex<IpcWriter>>,
}

pub(crate) fn connect(fds: IpcFds) -> Result<IpcConnection, G2gError> {
    let (reader, writer) = if fds.fdin == fds.fdout {
        stream_of(fds.fdin)?.into_split()
    } else {
        let (reader, _) = stream_of(fds.fdin)?.into_split();
        let (_, writer) = stream_of(fds.fdout)?.into_split();
        (reader, writer)
    };
    let writer = IpcWriter {
        half: writer,
        sent_state: None,
        sent_latency: None,
        sent_duration: None,
    };
    Ok(IpcConnection {
        reader,
        writer: Arc::new(AsyncMutex::new(writer)),
    })
}

pub(crate) fn follows(state: Option<&StateController>) -> bool {
    state.is_some_and(StateController::is_externally_driven)
}

fn relayed_state(state: Option<&StateController>) -> PipelineState {
    state.map_or(PipelineState::Playing, StateController::state)
}

impl IpcWriter {
    pub(crate) async fn send(&mut self, message: &IpcMessage) -> Result<(), G2gError> {
        let body = encode_message(message)?;
        self.send_body(&body).await
    }

    async fn send_body(&mut self, body: &[u8]) -> Result<(), G2gError> {
        send_frame_bytes(&mut self.half, body).await
    }

    pub(crate) async fn send_state(
        &mut self,
        state: Option<&StateController>,
    ) -> Result<PipelineState, G2gError> {
        let current = relayed_state(state);
        if self.sent_state != Some(current) {
            self.send(&IpcMessage::State(current)).await?;
            self.sent_state = Some(current);
        }
        Ok(current)
    }

    pub(crate) async fn send_latency(&mut self, latency: LatencyReport) -> Result<(), G2gError> {
        if self.sent_latency == Some(latency) {
            return Ok(());
        }
        self.send(&IpcMessage::Latency(latency)).await?;
        self.sent_latency = Some(latency);
        Ok(())
    }

    pub(crate) async fn send_duration(
        &mut self,
        progress: Option<&PipelineProgress>,
    ) -> Result<(), G2gError> {
        let duration = progress.and_then(PipelineProgress::duration);
        let Some(ns) = duration.filter(|_| duration != self.sent_duration) else {
            return Ok(());
        };
        self.send(&IpcMessage::Duration(ns)).await?;
        self.sent_duration = duration;
        Ok(())
    }
}

pub(crate) async fn receive(
    reader: &mut OwnedReadHalf,
    framed: &mut FramedRead,
    limits: &IpcLimits,
) -> Result<Option<IpcMessage>, G2gError> {
    match framed
        .recv_bytes(reader, limits.max_packet_size as usize)
        .await?
    {
        Some(body) => Ok(Some(decode_message(body, limits)?)),
        None => Ok(None),
    }
}

pub(crate) fn spawn_state_relay(
    writer: Arc<AsyncMutex<IpcWriter>>,
    state: Option<StateController>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        loop {
            let sent = writer.lock().await.send_state(state.as_ref()).await;
            let (Ok(sent), Some(controller)) = (sent, &state) else {
                return;
            };
            controller.changed_from(sent).await;
        }
    })
}

const POSITION_INTERVAL: Duration = Duration::from_millis(100);

#[derive(Debug)]
pub(crate) struct FollowerRelay {
    flushes: UnboundedSender<oneshot::Sender<()>>,
}

impl FollowerRelay {
    pub(crate) async fn flush(&self) {
        let (done, flushed) = oneshot::channel();
        if self.flushes.send(done).is_ok() {
            let _ = flushed.await;
        }
    }
}

static UNFINISHED_RELAYS: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());

pub async fn finish_ipc_follower_relays() {
    let relays = core::mem::take(
        &mut *UNFINISHED_RELAYS
            .lock()
            .unwrap_or_else(PoisonError::into_inner),
    );
    for relay in relays {
        let _ = relay.await;
    }
}

pub(crate) fn spawn_follower_relay(
    writer: Arc<AsyncMutex<IpcWriter>>,
    copies: Option<Bus>,
    progress: Option<PipelineProgress>,
) -> FollowerRelay {
    let (flushes, requests) = unbounded_channel();
    let relay = RelayTask {
        writer,
        copies,
        progress,
        sent_position: None,
    };
    let task = tokio::spawn(relay.run(requests));
    let mut unfinished = UNFINISHED_RELAYS
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    unfinished.retain(|relay| !relay.is_finished());
    unfinished.push(task);
    FollowerRelay { flushes }
}

async fn next_copy(copies: Option<&Bus>) -> BusMessage {
    match copies {
        Some(copies) => match copies.recv().await {
            Some(message) => message,
            None => core::future::pending().await,
        },
        None => core::future::pending().await,
    }
}

struct RelayTask {
    writer: Arc<AsyncMutex<IpcWriter>>,
    copies: Option<Bus>,
    progress: Option<PipelineProgress>,
    sent_position: Option<u64>,
}

impl RelayTask {
    async fn run(mut self, mut requests: UnboundedReceiver<oneshot::Sender<()>>) {
        let mut ticks = tokio::time::interval(POSITION_INTERVAL);
        loop {
            let relayed = tokio::select! {
                message = next_copy(self.copies.as_ref()) => self.forward(message).await,
                _ = ticks.tick(), if self.progress.is_some() => self.send_position().await,
                request = requests.recv() => {
                    let drained = self.drain().await;
                    let Some(done) = request else {
                        // the requests close when the element drops at the end of its run
                        let _ = self.send_position().await;
                        return;
                    };
                    let _ = done.send(());
                    drained
                }
            };
            if relayed.is_err() {
                return;
            }
        }
    }

    async fn forward(&mut self, message: BusMessage) -> Result<(), G2gError> {
        // `encode_bus_message` refuses state, end of stream, errors, duration and run-local messages
        let Ok(body) = encode_message(&IpcMessage::Bus(message)) else {
            return Ok(());
        };
        self.writer.lock().await.send_body(&body).await
    }

    async fn drain(&mut self) -> Result<(), G2gError> {
        while let Some(message) = self.copies.as_ref().and_then(Bus::try_recv) {
            self.forward(message).await?;
        }
        Ok(())
    }

    async fn send_position(&mut self) -> Result<(), G2gError> {
        let position = self.progress.as_ref().and_then(PipelineProgress::position);
        let Some(ns) = position.filter(|_| position != self.sent_position) else {
            return Ok(());
        };
        self.writer
            .lock()
            .await
            .send(&IpcMessage::Position(ns))
            .await?;
        self.sent_position = position;
        Ok(())
    }
}
