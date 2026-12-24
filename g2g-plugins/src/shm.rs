// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! GStreamer's shared-memory IPC pair (`shm` feature): [`ShmSink`] and
//! [`ShmSrc`] speak the `shmpipe` protocol of `sys/shm/` in gst-plugins-bad, so
//! either end can be a `gst-launch-1.0` process. The wire itself is in
//! [`crate::shmpipe`].
//!
//! The sink owns a unix control socket and a shared-memory area, copies each
//! frame's bytes into a block of that area, and tells every connected client
//! where the block is. A block is reused once every client that was told about
//! it has acknowledged it. The source opens the announced area read-only, copies
//! each announced block into a fresh `Frame`, and acknowledges at once. That
//! copy is what keeps the sink's area from filling behind a slow downstream: a
//! zero-copy lend would have to hold the acknowledgement until the frame is
//! dropped, which needs a frame-lifetime hook the domain does not have.
//!
//! The protocol carries no caps, exactly as in GStreamer, where a receiver
//! spells them out with a `capsfilter`. Here the source declares them itself,
//! through `bytestream-format` for a container or `caps` for anything the
//! `capsfilter` syntax can name.
//!
//! GStreamer has no `shm` plugin on Windows. There the pair speaks the same
//! protocol over a named pipe, and the area is a named file mapping. Only the
//! user running the sink can open either.
//!
//! Two deviations from the gst elements, both noted on the properties: gst's
//! `buffer-time` blocks until the oldest unacknowledged buffer is within that
//! much stream time of the new one and never drops, while here it bounds the
//! wait for space in the area and in the clients' sockets and then drops the
//! frame; and the source retries its connect
//! for [`CONNECT_RETRY_WINDOW`] instead of failing outright, so the two halves
//! of a pipeline can start in either order.

use core::future::Future;
use core::pin::pin;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};
use core::time::Duration;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use std::io::{Error as IoError, ErrorKind};
use std::path::{Path, PathBuf};

use tokio::io::{AsyncReadExt, AsyncWriteExt};

use g2g_core::frame::Frame;
use g2g_core::log::io_err;
use g2g_core::query::LatencyReport;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ClockSync, ConfigureOutcome, ElementMetadata,
    FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec,
};

use crate::arrivalstamp::ArrivalStamp;
use crate::bytestream::{DeclaredSourceCaps, BYTESTREAM_FORMAT_PROPERTY, CAPS_PROPERTY};
use crate::shmpipe::{
    buffer_range, AreaAllocator, Command, MappedArea, COMMAND_BYTES, MAX_AREA_BYTES,
    MAX_AREA_NAME_BYTES,
};
#[cfg(unix)]
use crate::shmposix as platform;
#[cfg(windows)]
use crate::shmwindows as platform;

/// gst `shmsink`'s `shm-size` default, 64 MiB.
const DEFAULT_SHM_SIZE: usize = 67_108_864;
/// The id of the one area a sink creates. gst counts from 1 as well.
const FIRST_AREA_ID: i32 = 1;
/// Areas a source will hold open at once. A sink announces a second one only
/// while resizing, so this is only a bound on a peer that keeps announcing.
const MAX_MAPPED_AREAS: usize = 8;
/// How long the source keeps retrying a connect the sink has not accepted yet,
/// so the two halves of a pipeline can start in either order.
pub const CONNECT_RETRY_WINDOW: Duration = Duration::from_secs(5);
/// Gap between those connect attempts.
const CONNECT_RETRY_GAP: Duration = Duration::from_millis(20);
/// How long the clients get to acknowledge the buffers still out when the
/// stream ends, before the area is torn down anyway.
const EOS_DRAIN_WINDOW: Duration = Duration::from_secs(2);
/// Bytes read from a client socket per syscall. Only acknowledgements come back
/// upstream, so one command's worth at a time is enough.
const ACK_READ_CHUNK: usize = COMMAND_BYTES;

/// [`DEFAULT_SHM_SIZE`] as text, since a property spec takes a `&'static str`.
const DEFAULT_SHM_SIZE_TEXT: &str = "67108864";
/// [`platform::DEFAULT_ACCESS`] as text, in the decimal gst prints.
#[cfg(unix)]
const DEFAULT_PERMS_TEXT: &str = "416";
/// Every mode bit, the top of the 0 - 4095 range gst's `perms` declares.
#[cfg(unix)]
const MAX_PERMS: u32 = 0o7777;
#[cfg(unix)]
const MAX_PERMS_TEXT: &str = "4095";
/// The `shm-size` ceiling: gst's property is a `guint`, so no gst peer can name
/// a larger area either.
const MAX_SHM_SIZE_TEXT: &str = "4294967295";
/// The `buffer-time` value that means "wait as long as it takes".
const BUFFER_TIME_DISABLED_TEXT: &str = "-1";
const MAX_INT64_TEXT: &str = "9223372036854775807";

fn protocol_error(reason: &'static str) -> G2gError {
    io_err(IoError::new(ErrorKind::InvalidData, reason))
}

/// A frame carrying `bytes`, stamped and sequenced the way the other byte
/// sources stamp a chunk.
fn byte_frame(bytes: Vec<u8>, sequence: u64) -> Frame {
    Frame::from_system_bytes(
        bytes,
        FrameTiming {
            arrival_ns: g2g_core::metrics::monotonic_ns(),
            ..FrameTiming::default()
        },
        sequence,
    )
}

/// A client attached to the sink's control socket.
#[derive(Debug)]
struct Client {
    id: u64,
    stream: platform::ServerStream,
    /// Acknowledgement bytes that did not complete a command yet.
    partial: Vec<u8>,
    // the rest of a command the socket had no room for
    unsent: Vec<u8>,
}

impl Client {
    // `false` means the socket is gone
    fn send_unsent(&mut self) -> bool {
        while !self.unsent.is_empty() {
            match self.stream.try_write(&self.unsent) {
                Ok(0) => return false,
                Ok(written) => drop(self.unsent.drain(..written)),
                Err(e) if e.kind() == ErrorKind::WouldBlock => return true,
                Err(_) => return false,
            }
        }
        true
    }
}

/// A block the sink handed out and the clients that have not acknowledged it.
#[derive(Debug)]
struct SentBuffer {
    offset: usize,
    awaiting: Vec<u64>,
}

/// The sink's half of the pipe: the control socket, the shared-memory area, the
/// allocator over it, and the buffers still in flight.
#[derive(Debug)]
struct ShmServer {
    listener: platform::ControlListener,
    area: MappedArea,
    allocator: AreaAllocator,
    sent: Vec<SentBuffer>,
    clients: Vec<Client>,
    next_client_id: u64,
}

impl ShmServer {
    fn create(
        socket_path: &Path,
        shm_size: usize,
        access: platform::Access,
    ) -> Result<Self, G2gError> {
        let listener = platform::ControlListener::bind(socket_path, access)?;
        let area = MappedArea::create(FIRST_AREA_ID, shm_size, access).map_err(io_err)?;
        Ok(Self {
            listener,
            allocator: AreaAllocator::new(area.len()),
            area,
            sent: Vec::new(),
            clients: Vec::new(),
            next_client_id: 0,
        })
    }

    /// Greet a new client with the area it is to map, and keep it if that got
    /// through.
    async fn attach(&mut self, mut stream: platform::ServerStream) {
        let mut name = Vec::from(self.area.name().as_bytes());
        name.push(0);
        let command = Command::NewShmArea {
            area_id: self.area.id(),
            size: self.area.len() as u64,
            path_size: name.len() as u32,
        };
        if stream.write_all(&command.encode()).await.is_err()
            || stream.write_all(&name).await.is_err()
        {
            return;
        }
        let id = self.next_client_id;
        self.next_client_id += 1;
        self.clients.push(Client {
            id,
            stream,
            partial: Vec::new(),
            unsent: Vec::new(),
        });
    }

    /// Take every client already waiting in the listen backlog, without ever
    /// blocking on there being one.
    async fn accept_pending(&mut self) -> Result<(), G2gError> {
        loop {
            let mut cx = Context::from_waker(Waker::noop());
            let accepted = pin!(self.listener.accept()).poll(&mut cx);
            let Poll::Ready(stream) = accepted else {
                return Ok(());
            };
            let stream = stream?;
            self.attach(stream).await;
        }
    }

    /// Send what a client socket has room for, then read every acknowledgement
    /// waiting on it and free the blocks they release. A client that closed,
    /// errored, or sent something other than an acknowledgement is dropped.
    fn exchange_commands(&mut self) {
        let mut index = 0;
        while index < self.clients.len() {
            if self.clients[index].send_unsent() && self.read_acks(index) {
                index += 1;
            } else {
                let client = self.clients.swap_remove(index);
                self.forget_client(client.id);
            }
        }
    }

    /// `false` means this client is finished with, for any reason.
    fn read_acks(&mut self, index: usize) -> bool {
        loop {
            let mut chunk = [0u8; ACK_READ_CHUNK];
            let filled = match self.clients[index].stream.try_read(&mut chunk) {
                Ok(0) => return false,
                Ok(filled) => filled,
                Err(e) if e.kind() == ErrorKind::WouldBlock => return true,
                Err(_) => return false,
            };
            self.clients[index]
                .partial
                .extend_from_slice(&chunk[..filled]);
            while self.clients[index].partial.len() >= COMMAND_BYTES {
                let raw: Vec<u8> = self.clients[index].partial.drain(..COMMAND_BYTES).collect();
                let client_id = self.clients[index].id;
                match Command::decode(&raw) {
                    Some(Command::AckBuffer { area_id, offset }) if area_id == self.area.id() => {
                        self.acknowledge(client_id, offset);
                    }
                    // gst's sp_writer_recv treats anything else on this
                    // direction as fatal for the client.
                    _ => return false,
                }
            }
        }
    }

    /// One client is done with the block at `offset`; free it once they all are.
    fn acknowledge(&mut self, client_id: u64, offset: u64) {
        let Some(index) = self.sent.iter().position(|b| b.offset as u64 == offset) else {
            return;
        };
        self.sent[index].awaiting.retain(|id| *id != client_id);
        if self.sent[index].awaiting.is_empty() {
            let buffer = self.sent.remove(index);
            self.allocator.free(buffer.offset);
        }
    }

    /// A gone client owes nothing, so its buffers free as soon as the rest have
    /// acknowledged them.
    fn forget_client(&mut self, client_id: u64) {
        let mut index = 0;
        while index < self.sent.len() {
            self.sent[index].awaiting.retain(|id| *id != client_id);
            if self.sent[index].awaiting.is_empty() {
                let buffer = self.sent.remove(index);
                self.allocator.free(buffer.offset);
            } else {
                index += 1;
            }
        }
    }

    // a client that stops reading leaves a command in its queue
    fn every_client_has_room(&self) -> bool {
        self.clients.iter().all(|client| client.unsent.is_empty())
    }

    /// Wake on the next thing that can make room: an acknowledgement from a
    /// client, space in the socket of one that had none, or a client arriving. An accepted client is attached here, so a
    /// caller waiting for its first one gets it by waiting.
    async fn wait_for_progress(&mut self) -> Result<(), G2gError> {
        let accepted = {
            let Self {
                listener, clients, ..
            } = self;
            let mut accept = pin!(listener.accept());
            core::future::poll_fn(|cx| {
                for client in clients.iter() {
                    let writable =
                        !client.unsent.is_empty() && client.stream.poll_write_ready(cx).is_ready();
                    if writable || client.stream.poll_read_ready(cx).is_ready() {
                        return Poll::Ready(Ok(None));
                    }
                }
                accept.as_mut().poll(cx).map(|stream| stream.map(Some))
            })
            .await?
        };
        if let Some(stream) = accepted {
            self.attach(stream).await;
        }
        Ok(())
    }

    /// Tell every client about the block at `offset`, and remember who owes an
    /// acknowledgement. Frees the block again when nobody took it.
    fn send_buffer(&mut self, offset: usize, size: usize) {
        if self.clients.is_empty() {
            self.allocator.free(offset);
            return;
        }
        self.sent.push(SentBuffer {
            offset,
            awaiting: self.clients.iter().map(|client| client.id).collect(),
        });
        self.send_command(Command::NewBuffer {
            area_id: self.area.id(),
            offset: offset as u64,
            size: size as u64,
        });
    }

    fn send_command(&mut self, command: Command) {
        for client in &mut self.clients {
            client.unsent.extend_from_slice(&command.encode());
        }
        self.exchange_commands();
    }

    async fn wait_until(&mut self, deadline: tokio::time::Instant, settled: fn(&Self) -> bool) {
        loop {
            self.exchange_commands();
            if self.clients.is_empty() || settled(self) {
                return;
            }
            match tokio::time::timeout_at(deadline, self.wait_for_progress()).await {
                Ok(Ok(())) => {}
                Ok(Err(_)) | Err(_) => return,
            }
        }
    }

    /// Let the clients acknowledge what is still out, then tell them the area is
    /// going away.
    async fn close(&mut self) {
        let deadline = tokio::time::Instant::now() + EOS_DRAIN_WINDOW;
        self.wait_until(deadline, |server| server.sent.is_empty())
            .await;
        // gst's shmsrc crashes when it frees a buffer of an area it was told to close, and its filesink holds the last one
        if self.sent.is_empty() {
            self.send_command(Command::CloseShmArea {
                area_id: self.area.id(),
            });
        }
        self.wait_until(deadline, Self::every_client_has_room).await;
        for client in &mut self.clients {
            let _ = client.stream.shutdown().await;
        }
        self.clients.clear();
        self.sent.clear();
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::shm::ShmSink;
///
/// // gst-launch equivalent: shmsink socket-path=/tmp/g2g-shm wait-for-connection=true
/// let sink = ShmSink::new("/tmp/g2g-shm");
/// ```
#[derive(Debug)]
pub struct ShmSink {
    socket_path: PathBuf,
    shm_size: usize,
    access: platform::Access,
    wait_for_connection: bool,
    /// `None` is gst's `-1`: wait for space as long as it takes.
    buffer_time_ns: Option<u64>,
    server: Option<ShmServer>,
    frames_sent: u64,
    frames_dropped: u64,
}

impl Default for ShmSink {
    fn default() -> Self {
        Self {
            socket_path: PathBuf::new(),
            shm_size: DEFAULT_SHM_SIZE,
            access: platform::DEFAULT_ACCESS,
            wait_for_connection: true,
            buffer_time_ns: None,
            server: None,
            frames_sent: 0,
            frames_dropped: 0,
        }
    }
}

impl ShmSink {
    /// Serve the incoming frames through a control socket at `socket_path`.
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            ..Self::default()
        }
    }

    pub fn with_shm_size(mut self, bytes: usize) -> Self {
        self.shm_size = bytes;
        self
    }

    pub fn with_wait_for_connection(mut self, wait: bool) -> Self {
        self.wait_for_connection = wait;
        self
    }

    /// Create the control socket and the shared-memory area now, so a peer can
    /// connect before the pipeline runs. Idempotent; `configure_pipeline` calls
    /// it when nothing is open yet.
    pub fn open(&mut self) -> Result<(), G2gError> {
        if self.server.is_some() {
            return Ok(());
        }
        if self.socket_path.as_os_str().is_empty() {
            return Err(G2gError::NotConfigured);
        }
        self.server = Some(ShmServer::create(
            &self.socket_path,
            self.shm_size,
            self.access,
        )?);
        Ok(())
    }

    /// The generated name of the shared-memory area, once it exists.
    pub fn shm_area_name(&self) -> Option<&str> {
        self.server.as_ref().map(|s| s.area.name())
    }

    /// Clients currently attached.
    pub fn client_count(&self) -> usize {
        self.server.as_ref().map_or(0, |s| s.clients.len())
    }

    pub fn frames_sent(&self) -> u64 {
        self.frames_sent
    }

    /// Frames given up on because `buffer-time` elapsed with the area or a
    /// client's socket full.
    pub fn frames_dropped(&self) -> u64 {
        self.frames_dropped
    }

    /// The offset of a block for `size` bytes, or `None` when `buffer-time`
    /// elapsed with the area or a client's socket still full.
    async fn claim_block(&mut self, size: usize) -> Result<Option<usize>, G2gError> {
        let deadline = self
            .buffer_time_ns
            .map(|ns| tokio::time::Instant::now() + Duration::from_nanos(ns));
        let server = self.server.as_mut().ok_or(G2gError::NotConfigured)?;
        loop {
            server.accept_pending().await?;
            server.exchange_commands();
            if server.every_client_has_room() {
                if let Some(offset) = server.allocator.alloc(size) {
                    return Ok(Some(offset));
                }
            }
            match deadline {
                None => server.wait_for_progress().await?,
                Some(deadline) => {
                    match tokio::time::timeout_at(deadline, server.wait_for_progress()).await {
                        Ok(result) => result?,
                        Err(_) => return Ok(None),
                    }
                }
            }
        }
    }

    async fn send_frame(&mut self, bytes: &[u8]) -> Result<(), G2gError> {
        // the area has no block of 0 bytes to hand out
        if bytes.is_empty() {
            return Ok(());
        }
        {
            let server = self.server.as_mut().ok_or(G2gError::NotConfigured)?;
            server.accept_pending().await?;
            if bytes.len() > server.area.len() {
                return Err(io_err(IoError::new(
                    ErrorKind::InvalidInput,
                    "frame is larger than the whole shm area",
                )));
            }
            while self.wait_for_connection && server.clients.is_empty() {
                server.wait_for_progress().await?;
            }
        }
        let Some(offset) = self.claim_block(bytes.len()).await? else {
            self.frames_dropped += 1;
            return Ok(());
        };
        let server = self.server.as_mut().ok_or(G2gError::NotConfigured)?;
        server.area.write(offset, bytes).map_err(io_err)?;
        server.send_buffer(offset, bytes.len());
        self.frames_sent += 1;
        Ok(())
    }
}

impl AsyncElement for ShmSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Copies host memory into the area, so it takes system frames only.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    /// The area carries opaque bytes, and the protocol has no field for caps.
    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.open()?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let bytes = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.send_frame(bytes).await?;
                }
                PipelinePacket::Eos => {
                    if let Some(server) = self.server.as_mut() {
                        server.close().await;
                    }
                    self.server = None;
                }
                // The protocol has no field for caps, segments or flushes, and
                // a buffer already announced stays announced.
                _ => {}
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        SINK_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Shared memory sink",
            "Sink/IPC",
            "Sends frames over shared memory to a shmsrc, GStreamer's included",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "socket-path" => {
                self.socket_path = PathBuf::from(value.as_str().ok_or(PropError::Type)?);
                Ok(())
            }
            "shm-size" => {
                let bytes = value.as_uint().ok_or(PropError::Type)?;
                if bytes == 0 || bytes > MAX_AREA_BYTES {
                    return Err(PropError::Value);
                }
                self.shm_size = bytes as usize;
                Ok(())
            }
            #[cfg(unix)]
            "perms" => {
                let perms = value.as_uint().ok_or(PropError::Type)?;
                if perms > MAX_PERMS as u64 {
                    return Err(PropError::Value);
                }
                self.access = perms as u32;
                Ok(())
            }
            "wait-for-connection" => {
                self.wait_for_connection = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "buffer-time" => {
                let ns = value.as_int().ok_or(PropError::Type)?;
                self.buffer_time_ns = (ns >= 0).then_some(ns as u64);
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "socket-path" => Some(PropValue::Str(
                self.socket_path.to_string_lossy().into_owned(),
            )),
            "shm-size" => Some(PropValue::Uint(self.shm_size as u64)),
            #[cfg(unix)]
            "perms" => Some(PropValue::Uint(u64::from(self.access))),
            "wait-for-connection" => Some(PropValue::Bool(self.wait_for_connection)),
            "buffer-time" => Some(PropValue::Int(
                self.buffer_time_ns.map_or(-1, |ns| ns as i64),
            )),
            "shm-area-name" => Some(PropValue::Str(
                self.shm_area_name().unwrap_or_default().to_string(),
            )),
            _ => None,
        }
    }
}

static SINK_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "socket-path",
        PropKind::Str,
        "path of the unix control socket the clients connect to, on Windows the name of a named pipe",
    ),
    PropertySpec::new(
        "shm-size",
        PropKind::Uint,
        "bytes in the shared memory area the buffers are allocated from",
    )
    .with_default(DEFAULT_SHM_SIZE_TEXT)
    .with_range("1", MAX_SHM_SIZE_TEXT),
    #[cfg(unix)]
    PropertySpec::new(
        "perms",
        PropKind::Uint,
        "mode bits set on the shm area and the control socket",
    )
    .with_default(DEFAULT_PERMS_TEXT)
    .with_range("0", MAX_PERMS_TEXT),
    PropertySpec::new(
        "wait-for-connection",
        PropKind::Bool,
        "hold the stream until a client connects",
    )
    .with_default("true"),
    PropertySpec::new(
        "buffer-time",
        PropKind::Int,
        "nanoseconds to wait for room in the area and in every client's socket before dropping a frame (-1 = wait)",
    )
    .with_default(BUFFER_TIME_DISABLED_TEXT)
    .with_range(BUFFER_TIME_DISABLED_TEXT, MAX_INT64_TEXT),
    PropertySpec::new(
        "shm-area-name",
        PropKind::Str,
        "generated name of the shared memory area, empty until it is created",
    )
    .read_only(),
];

impl PadTemplates for ShmSink {
    /// Wildcard sink, matching the runtime `AcceptsAny` constraint.
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink_any()])
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::shm::ShmSrc;
///
/// // gst-launch equivalent: shmsrc socket-path=/tmp/g2g-shm
/// let source = ShmSrc::new("/tmp/g2g-shm");
/// ```
#[derive(Debug)]
pub struct ShmSrc {
    socket_path: PathBuf,
    declared: DeclaredSourceCaps,
    frame_limit: u64,
    area_name: Option<String>,
    configured: bool,
    is_live: bool,
    clock_sync: Option<ClockSync>,
}

impl Default for ShmSrc {
    fn default() -> Self {
        Self {
            socket_path: PathBuf::new(),
            declared: DeclaredSourceCaps::default(),
            frame_limit: u64::MAX,
            area_name: None,
            configured: false,
            is_live: false,
            clock_sync: None,
        }
    }
}

impl ShmSrc {
    /// Read the frames a sink serves on the control socket at `socket_path`.
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            ..Self::default()
        }
    }

    /// Declare what the bytes are, for the receiver of a producer that cannot
    /// say so on the wire.
    pub fn with_caps(mut self, caps: Caps) -> Self {
        self.declared = DeclaredSourceCaps::of(caps);
        self
    }

    /// The name of the area the sink announced, once it has.
    pub fn shm_area_name(&self) -> Option<&str> {
        self.area_name.as_deref()
    }

    async fn connect(&self) -> Result<platform::ClientStream, G2gError> {
        let deadline = tokio::time::Instant::now() + CONNECT_RETRY_WINDOW;
        loop {
            match platform::connect(&self.socket_path).await {
                Ok(stream) => return Ok(stream),
                Err(error) if tokio::time::Instant::now() >= deadline => return Err(io_err(error)),
                Err(_) => tokio::time::sleep(CONNECT_RETRY_GAP).await,
            }
        }
    }

    /// Read the area name that follows a `NewShmArea` command and map it.
    async fn map_area(
        &mut self,
        stream: &mut platform::ClientStream,
        area_id: i32,
        size: u64,
        path_size: u32,
    ) -> Result<MappedArea, G2gError> {
        if path_size == 0 || path_size as usize > MAX_AREA_NAME_BYTES {
            return Err(protocol_error("shm area name length is out of range"));
        }
        if size == 0 || size > MAX_AREA_BYTES {
            return Err(protocol_error("shm area size is out of range"));
        }
        let mut raw = alloc::vec![0u8; path_size as usize];
        stream.read_exact(&mut raw).await.map_err(io_err)?;
        let end = raw.iter().position(|b| *b == 0).unwrap_or(raw.len());
        let name = core::str::from_utf8(&raw[..end])
            .map_err(|_| protocol_error("shm area name is not utf-8"))?;
        self.area_name = Some(name.to_string());
        MappedArea::open_readonly(area_id, name, size as usize).map_err(io_err)
    }
}

impl SourceLoop for ShmSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn latency(&self) -> LatencyReport {
        if self.is_live {
            LatencyReport::live(0, None)
        } else {
            LatencyReport::ZERO
        }
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(self.declared.caps().clone()))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(
            self.declared.caps().clone(),
        ))))
    }

    fn configured_output_caps(&self) -> Option<Caps> {
        Some(self.declared.caps().clone())
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if self.socket_path.as_os_str().is_empty() {
            return Err(G2gError::NotConfigured);
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            if crate::numbuffers::finished_at_zero_limit(self.frame_limit, out).await? {
                return Ok(0);
            }
            let mut stream = self.connect().await?;
            let mut areas: Vec<MappedArea> = Vec::new();
            let mut sequence = 0u64;
            let mut arrival_stamp = self
                .is_live
                .then(|| ArrivalStamp::new(self.clock_sync.clone()));
            while sequence < self.frame_limit {
                let mut raw = [0u8; COMMAND_BYTES];
                match stream.read_exact(&mut raw).await {
                    Ok(_) => {}
                    Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
                    Err(e) => return Err(io_err(e)),
                }
                let command = Command::decode(&raw)
                    .ok_or_else(|| protocol_error("unknown shmpipe command"))?;
                match command {
                    Command::NewShmArea {
                        area_id,
                        size,
                        path_size,
                    } => {
                        if areas.len() >= MAX_MAPPED_AREAS {
                            return Err(protocol_error("peer announced too many shm areas"));
                        }
                        let area = self.map_area(&mut stream, area_id, size, path_size).await?;
                        areas.push(area);
                    }
                    Command::CloseShmArea { area_id } => areas.retain(|a| a.id() != area_id),
                    Command::NewBuffer {
                        area_id,
                        offset,
                        size,
                    } => {
                        let area = areas
                            .iter()
                            .find(|a| a.id() == area_id)
                            .ok_or_else(|| protocol_error("buffer names an unmapped shm area"))?;
                        let range = buffer_range(area.len(), offset, size)
                            .ok_or_else(|| protocol_error("buffer lies outside the shm area"))?;
                        let bytes = area.read(range).map_err(io_err)?;
                        // The copy above is what lets this acknowledgement go out
                        // now instead of when the frame is dropped downstream.
                        stream
                            .write_all(&Command::AckBuffer { area_id, offset }.encode())
                            .await
                            .map_err(io_err)?;
                        let mut frame = byte_frame(bytes, sequence);
                        if let Some(arrival_stamp) = &mut arrival_stamp {
                            frame.timing = arrival_stamp.stamp(frame.timing);
                        }
                        out.push(PipelinePacket::DataFrame(frame)).await?;
                        sequence += 1;
                    }
                    // Only a client sends this, and this is the client.
                    Command::AckBuffer { .. } => {
                        return Err(protocol_error("sink sent an acknowledgement"))
                    }
                }
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(sequence)
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        SRC_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Shared memory source",
            "Source/IPC",
            "Reads the frames a shmsink, GStreamer's included, serves over shared memory",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(result) = self.declared.set_property(name, &value) {
            return result;
        }
        match name {
            "socket-path" => {
                self.socket_path = PathBuf::from(value.as_str().ok_or(PropError::Type)?);
                Ok(())
            }
            "num-buffers" => crate::numbuffers::set_num_buffers(&mut self.frame_limit, &value),
            "is-live" => {
                self.is_live = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some(value) = self.declared.get_property(name) {
            return Some(value);
        }
        match name {
            "socket-path" => Some(PropValue::Str(
                self.socket_path.to_string_lossy().into_owned(),
            )),
            "num-buffers" => Some(crate::numbuffers::get_num_buffers(self.frame_limit)),
            "is-live" => Some(PropValue::Bool(self.is_live)),
            "shm-area-name" => Some(PropValue::Str(
                self.shm_area_name().unwrap_or_default().to_string(),
            )),
            _ => None,
        }
    }
}

static SRC_PROPS: &[PropertySpec] = &[
    crate::livesource::IS_LIVE_PROPERTY,
    PropertySpec::new(
        "socket-path",
        PropKind::Str,
        "path of the unix control socket the sink serves on, on Windows the name of its named pipe",
    ),
    BYTESTREAM_FORMAT_PROPERTY,
    CAPS_PROPERTY,
    crate::numbuffers::num_buffers_property("frames to emit then EOS (-1 = until the sink closes)"),
    PropertySpec::new(
        "shm-area-name",
        PropKind::Str,
        "name of the shared memory area the sink announced, empty until it does",
    )
    .read_only(),
];
