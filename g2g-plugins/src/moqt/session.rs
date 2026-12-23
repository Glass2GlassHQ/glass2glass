// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! MoQ Transport draft-16 session over the WebTransport carrier: the
//! SETUP exchange, the control stream, and opening subgroup data streams.
//!
//! The QUIC ALPN for WebTransport is always `h3`, so draft-16 states its
//! version as the WebTransport subprotocol [`MOQT_PROTOCOL`] on the HTTP/3
//! CONNECT request; the SETUP payloads carry parameters only
//! (`moq-native-ietf/src/quic.rs` requests the same subprotocol, and
//! `moq-transport/src/setup/client.rs` documents the payload change).
//!
//! The control stream is the session's first bidirectional stream. Its read
//! half runs in its own task so a SUBSCRIBE is decoded as it arrives rather
//! than when the element next has a frame to push; the write half stays with
//! the caller, which is the only thing that sends control messages.
//!
//! A subscriber also needs the data plane, which is many unidirectional streams
//! at once: [`MoqtSession::start_data_reader`] accepts them and reads each in
//! its own task, funnelling whole objects into one channel. The same call reads
//! datagram objects onto that channel, so both carriages reorder together.
//! Ordering is the receiver's problem, not the reader's (see
//! [`super::reassembly`]).

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use tokio::sync::mpsc;
use web_transport_quinn::{RecvStream, SendStream, Session};

use g2g_core::{G2gError, NetworkFailure};

use crate::remotewtio::{dial, wt_err};

use super::coding::{setup_param, MoqtError, Params};
use super::data::SubgroupHeader;
use super::datagram::DatagramObject;
use super::fetch::{FetchItem, FetchStreamDecoder, FetchWriter, FETCH_HEADER_TYPE};
use super::message::ControlMessage;
use super::reassembly::{
    ReceivedObject, SubgroupDecoder, SubgroupItem, SubgroupStreamHeader, DATA_READ_CHUNK,
};
use super::{coding_err, read_stream_type, MoqtVersion};

/// The WebTransport subprotocol that names draft-16
/// (`moq-transport/src/setup/mod.rs`).
pub const MOQT_PROTOCOL: &str = "moqt-16";

/// Draft version this session speaks, for the record: `0xff000010`.
pub const MOQT_VERSION: u32 = 0xff00_0010;

/// Read size for the control stream. Control messages are 16-bit-length
/// bounded, so this only affects how often the reader syscalls.
const CONTROL_READ_CHUNK: usize = 8192;

/// One event off the data plane. A stream's events arrive in order (`Opened`,
/// its objects, `Closed`); events from different streams interleave freely,
/// which is exactly what makes reassembly necessary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataEvent {
    StreamOpened {
        track_alias: u64,
        group_id: u64,
    },
    Object {
        track_alias: u64,
        object: ReceivedObject,
    },
    /// The stream ended, cleanly or by a reset or a framing violation: either
    /// way it will deliver nothing more.
    StreamClosed {
        track_alias: u64,
        group_id: u64,
    },
    /// One object off a FETCH response stream. A fetch response is ordered on
    /// the wire and names its request rather than a track, so it needs neither
    /// reassembly nor a track alias.
    FetchObject {
        request_id: u64,
        object: ReceivedObject,
    },
    /// The FETCH response stream ended, cleanly or by a reset.
    FetchClosed {
        request_id: u64,
    },
}

/// A connected MoQ Transport session: the SETUP exchange has completed and the
/// control stream is live.
#[derive(Debug)]
pub struct MoqtSession {
    session: Session,
    control_tx: SendStream,
    /// `None` once a caller took the receiver to read it from its own task (see
    /// [`MoqtSession::take_control_receiver`]).
    inbound: Option<mpsc::UnboundedReceiver<ControlMessage>>,
    /// `MAX_REQUEST_ID` the peer advertised: request ids we may allocate stay
    /// below it.
    peer_max_request_id: u64,
    /// Next request id to allocate. A client uses even ids (§6.2).
    next_request_id: u64,
    /// Set once the control stream ends or fails.
    closed: bool,
}

impl MoqtSession {
    /// Dial `url`, complete the CONNECT handshake requesting [`MOQT_PROTOCOL`],
    /// open the control stream, and exchange CLIENT_SETUP / SERVER_SETUP.
    ///
    /// `cert_hashes` is the `server-certificate-hashes` form the WebTransport carrier
    /// takes (empty means "a system root must sign it"). `max_request_id` is
    /// the limit we advertise to the peer; `implementation` is the optional
    /// MOQT_IMPLEMENTATION string.
    pub async fn connect(
        url: &str,
        cert_hashes: &str,
        max_request_id: u64,
        implementation: &str,
    ) -> Result<Self, G2gError> {
        let session = dial(url, cert_hashes, &[MOQT_PROTOCOL], "default").await?;
        Self::connect_over(session, max_request_id, implementation).await
    }

    /// Complete the draft-16 handshake over an already dialled WebTransport
    /// session. The caller dials when the version is negotiated per session
    /// (the `versions` property offers several subprotocols and the server's
    /// pick decides which handshake runs).
    pub async fn connect_over(
        session: Session,
        max_request_id: u64,
        implementation: &str,
    ) -> Result<Self, G2gError> {
        let (mut control_tx, control_rx) = session.open_bi().await.map_err(wt_err)?;

        let mut params = Params::new();
        params.set_int(setup_param::MAX_REQUEST_ID, max_request_id);
        if !implementation.is_empty() {
            params.set_bytes(
                setup_param::MOQT_IMPLEMENTATION,
                implementation.as_bytes().to_vec(),
            );
        }
        // WebTransport carries the path in the CONNECT URL, so PATH / AUTHORITY
        // are only sent on a raw-QUIC session (§9.3.1.1).
        write_message(&mut control_tx, &ControlMessage::ClientSetup { params }).await?;

        let (inbound_tx, mut inbound) = mpsc::unbounded_channel();
        tokio::spawn(read_control(control_rx, inbound_tx));

        let server_params = match inbound.recv().await {
            Some(ControlMessage::ServerSetup { params }) => params,
            // Anything before SERVER_SETUP, or a closed stream, fails the dial.
            _ => return Err(G2gError::Network(NetworkFailure::Connect)),
        };
        let peer_max_request_id = server_params
            .get_int(setup_param::MAX_REQUEST_ID)
            .unwrap_or(0);

        Ok(Self {
            session,
            control_tx,
            inbound: Some(inbound),
            peer_max_request_id,
            next_request_id: 0,
            closed: false,
        })
    }

    /// Whether the control stream has ended.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Take the next client request id (even, §6.2), or `None` when the peer's
    /// MAX_REQUEST_ID leaves no room.
    pub fn allocate_request_id(&mut self) -> Option<u64> {
        if self.next_request_id >= self.peer_max_request_id {
            return None;
        }
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.saturating_add(2);
        Some(id)
    }

    /// Raise the peer's advertised request-id limit (MAX_REQUEST_ID never
    /// decreases).
    pub fn set_peer_max_request_id(&mut self, max: u64) {
        self.peer_max_request_id = self.peer_max_request_id.max(max);
    }

    pub async fn send(&mut self, msg: &ControlMessage) -> Result<(), G2gError> {
        write_message(&mut self.control_tx, msg).await
    }

    /// Await the next control message. `None` once the control stream ends, or
    /// straight away when the receiver was taken.
    pub async fn next_control(&mut self) -> Option<ControlMessage> {
        let msg = match self.inbound.as_mut() {
            Some(inbound) => inbound.recv().await,
            None => None,
        };
        if msg.is_none() {
            self.closed = true;
        }
        msg
    }

    /// Take the inbound control-message receiver, so a caller can answer control
    /// messages from its own task rather than when it next has work to do (the
    /// publisher's control pump). Afterwards [`next_control`](Self::next_control)
    /// and [`poll_control`](Self::poll_control) yield nothing: whoever holds the
    /// receiver is the only reader.
    pub fn take_control_receiver(&mut self) -> Option<mpsc::UnboundedReceiver<ControlMessage>> {
        self.inbound.take()
    }

    /// Start accepting the session's unidirectional streams and decoding the
    /// subgroups on them, and reading datagram objects off the same session.
    /// `max_object_bytes` bounds a single object, so a peer cannot make one
    /// stream or one datagram allocate without limit.
    ///
    /// Both carriages produce the same [`DataEvent::Object`], so the receiver
    /// reorders them together: a datagram object is an object like any other,
    /// it just arrives without a stream to open or close.
    ///
    /// Call once: a second reader would race the first for streams.
    pub fn start_data_reader(&self, max_object_bytes: usize) -> mpsc::UnboundedReceiver<DataEvent> {
        let (tx, rx) = mpsc::unbounded_channel();
        let streams = self.session.clone();
        let stream_tx = tx.clone();
        tokio::spawn(async move {
            while let Ok(mut stream) = streams.accept_uni().await {
                // The type varint says whether this is a subgroup of a
                // subscription or the response to a FETCH (§10.4).
                let Ok((code, prefix)) = read_stream_type(MoqtVersion::V16, &mut stream).await
                else {
                    continue;
                };
                let tx = stream_tx.clone();
                if code == FETCH_HEADER_TYPE {
                    tokio::spawn(read_fetch(
                        MoqtVersion::V16,
                        stream,
                        prefix,
                        tx,
                        max_object_bytes,
                    ));
                } else {
                    tokio::spawn(read_subgroup::<SubgroupHeader>(
                        stream,
                        prefix,
                        tx,
                        max_object_bytes,
                    ));
                }
            }
        });
        tokio::spawn(read_datagrams(self.session.clone(), tx, move |bytes| {
            let object = DatagramObject::decode(bytes, max_object_bytes).ok()?;
            Some((object.track_alias, object.into_received()))
        }));
        rx
    }

    /// Send one datagram object. Fails when the encoded object does not fit the
    /// path MTU, or when the peer accepts no datagrams at all: either way the
    /// caller has to carry the object on a stream instead.
    pub fn send_datagram(&self, object: &DatagramObject) -> Result<(), G2gError> {
        let mut bytes = Vec::new();
        object.encode(&mut bytes).map_err(coding_err)?;
        self.session
            .send_datagram(bytes.into())
            .map_err(wt_err)
            .map(|_| ())
    }

    /// The next control message already decoded by the reader task, or `None`
    /// when none is waiting. Never blocks on the network.
    pub fn poll_control(&mut self) -> Option<ControlMessage> {
        match self.inbound.as_mut()?.try_recv() {
            Ok(msg) => Some(msg),
            Err(mpsc::error::TryRecvError::Empty) => None,
            Err(mpsc::error::TryRecvError::Disconnected) => {
                self.closed = true;
                None
            }
        }
    }

    /// Open a unidirectional stream and write a subgroup header on it. The
    /// caller then writes object headers and payloads.
    pub async fn open_subgroup(&mut self, header: &SubgroupHeader) -> Result<SendStream, G2gError> {
        let mut bytes = Vec::new();
        header.encode(&mut bytes).map_err(coding_err)?;
        let mut stream = self.session.open_uni().await.map_err(wt_err)?;
        // Smaller publisher priority is sent first, and QUIC send priority runs
        // the other way, so the stream priority is the negated byte.
        let _ = stream.set_priority(-i32::from(header.publisher_priority));
        stream.write_all(&bytes).await.map_err(wt_err)?;
        Ok(stream)
    }

    /// Open a unidirectional stream for a FETCH response and write its header.
    /// The caller then writes the objects.
    pub async fn open_fetch(
        &mut self,
        request_id: u64,
        priority: u8,
    ) -> Result<SendStream, G2gError> {
        open_fetch_stream(&self.session, MoqtVersion::V16, request_id, priority).await
    }

    /// Finish the control stream and close the QUIC connection.
    pub async fn close(&mut self, reason: &str) {
        let _ = self.control_tx.finish();
        self.session.close(0, reason.as_bytes());
        self.closed = true;
    }
}

async fn write_message(stream: &mut SendStream, msg: &ControlMessage) -> Result<(), G2gError> {
    let mut bytes = Vec::new();
    msg.encode(&mut bytes).map_err(coding_err)?;
    stream.write_all(&bytes).await.map_err(wt_err)
}

/// Decode control messages off the control stream until it ends or a peer
/// violates the framing. Dropping the sender is how the session learns it
/// ended.
async fn read_control(mut stream: RecvStream, out: mpsc::UnboundedSender<ControlMessage>) {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = vec![0u8; CONTROL_READ_CHUNK];
    loop {
        // Drain every whole message already buffered before reading again.
        loop {
            match ControlMessage::decode(&buf) {
                Ok((msg, used)) => {
                    buf.drain(..used);
                    if out.send(msg).is_err() {
                        return;
                    }
                }
                Err(MoqtError::Incomplete) => break,
                // A malformed control message is a PROTOCOL_VIOLATION: stop
                // reading rather than resynchronizing on a stream whose framing
                // we no longer trust.
                Err(MoqtError::Malformed) => return,
            }
        }
        match stream.read(&mut chunk).await {
            Ok(Some(n)) if n > 0 => buf.extend_from_slice(&chunk[..n]),
            // `Ok(None)` is a clean finish; a zero read or an error ends it too.
            _ => return,
        }
    }
}

/// Read one subgroup stream to its end, reporting the header, each whole
/// object, and the close. A malformed stream ends here with a `StreamClosed`
/// rather than failing the session: both drafts let a publisher reset an
/// individual data stream, so the subscription survives losing one.
pub(crate) async fn read_subgroup<H: SubgroupStreamHeader>(
    mut stream: RecvStream,
    prefix: Vec<u8>,
    out: mpsc::UnboundedSender<DataEvent>,
    max_object_bytes: usize,
) {
    let mut decoder = SubgroupDecoder::<H>::new(max_object_bytes);
    if decoder.push(&prefix).is_err() {
        return;
    }
    let mut chunk = vec![0u8; DATA_READ_CHUNK];
    let mut route: Option<(u64, u64)> = None;
    'read: loop {
        loop {
            match decoder.next_item() {
                Ok(Some(SubgroupItem::Header(header))) => {
                    let (track_alias, group_id) = (header.track_alias(), header.group_id());
                    route = Some((track_alias, group_id));
                    if out
                        .send(DataEvent::StreamOpened {
                            track_alias,
                            group_id,
                        })
                        .is_err()
                    {
                        return;
                    }
                }
                Ok(Some(SubgroupItem::Object(object))) => {
                    let Some((track_alias, _)) = route else {
                        break 'read; // an object before the header is impossible
                    };
                    if out
                        .send(DataEvent::Object {
                            track_alias,
                            object,
                        })
                        .is_err()
                    {
                        return;
                    }
                }
                Ok(None) => break,
                Err(_) => break 'read,
            }
        }
        match stream.read(&mut chunk).await {
            Ok(Some(n)) if n > 0 => {
                if decoder.push(&chunk[..n]).is_err() {
                    break;
                }
            }
            // A clean finish, a zero read, or a reset: the stream is over.
            _ => break,
        }
    }
    if let Some((track_alias, group_id)) = route {
        let _ = out.send(DataEvent::StreamClosed {
            track_alias,
            group_id,
        });
    }
}

/// Read datagram objects onto the data channel, so both carriages reorder
/// together. `decode` returns the track alias and the object, or `None` for a
/// datagram to skip.
pub(crate) async fn read_datagrams(
    session: Session,
    out: mpsc::UnboundedSender<DataEvent>,
    decode: impl Fn(&[u8]) -> Option<(u64, ReceivedObject)>,
) {
    while let Ok(bytes) = session.read_datagram().await {
        // A datagram that does not decode is one lost object on a carriage that
        // already loses them: dropping it keeps the rest of the session, where
        // killing it would lose everything.
        let Some((track_alias, object)) = decode(&bytes) else {
            continue;
        };
        let event = DataEvent::Object {
            track_alias,
            object,
        };
        if out.send(event).is_err() {
            return;
        }
    }
}

/// Read one FETCH response stream to its end, reporting each object in the
/// order the publisher wrote it and then the close. Shared by both drafts: only
/// the integer flavour differs, and [`MoqtVersion`] carries that.
///
/// A malformed stream ends here rather than failing the session, the way a
/// malformed subgroup does: the fetch is one request among many.
pub(crate) async fn read_fetch(
    version: MoqtVersion,
    mut stream: RecvStream,
    prefix: Vec<u8>,
    out: mpsc::UnboundedSender<DataEvent>,
    max_object_bytes: usize,
) {
    let mut decoder = FetchStreamDecoder::new(version, max_object_bytes);
    if decoder.push(&prefix).is_err() {
        return;
    }
    let mut chunk = vec![0u8; DATA_READ_CHUNK];
    let mut request_id = None;
    'read: loop {
        loop {
            match decoder.next_item() {
                Ok(Some(FetchItem::Header { request_id: id })) => request_id = Some(id),
                Ok(Some(FetchItem::Object(object))) => {
                    let Some(request_id) = request_id else {
                        break 'read; // an object before the header is impossible
                    };
                    if out
                        .send(DataEvent::FetchObject { request_id, object })
                        .is_err()
                    {
                        return;
                    }
                }
                // A range the publisher will not serialize: nothing to emit.
                Ok(Some(FetchItem::Gap { .. })) => {}
                Ok(None) => break,
                Err(_) => break 'read,
            }
        }
        match stream.read(&mut chunk).await {
            Ok(Some(n)) if n > 0 => {
                if decoder.push(&chunk[..n]).is_err() {
                    break;
                }
            }
            // A clean finish, a zero read, or a reset: the response is over.
            _ => break,
        }
    }
    if let Some(request_id) = request_id {
        let _ = out.send(DataEvent::FetchClosed { request_id });
    }
}

/// Open a unidirectional stream for a FETCH response and write its header. The
/// caller then writes the objects. Shared by both drafts, like [`read_fetch`].
pub(crate) async fn open_fetch_stream(
    session: &Session,
    version: MoqtVersion,
    request_id: u64,
    priority: u8,
) -> Result<SendStream, G2gError> {
    let mut bytes = Vec::new();
    FetchWriter::new(version).header(request_id, &mut bytes);
    let mut stream = session.open_uni().await.map_err(wt_err)?;
    // Smaller publisher priority is sent first, and QUIC send priority runs the
    // other way, so the stream priority is the negated byte.
    let _ = stream.set_priority(-i32::from(priority));
    stream.write_all(&bytes).await.map_err(wt_err)?;
    Ok(stream)
}

/// The MOQT_IMPLEMENTATION string this build advertises.
pub fn implementation_name() -> String {
    String::from(concat!("glass2glass/", env!("CARGO_PKG_VERSION")))
}
