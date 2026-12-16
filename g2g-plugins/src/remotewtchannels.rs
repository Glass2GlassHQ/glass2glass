// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use tokio::sync::mpsc;

use g2g_core::clock::ClockSync;
use g2g_core::frame::Frame;
use g2g_core::g2g_error;
use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::memory::DomainSet;
use g2g_core::runtime::SourceLoop;
use g2g_core::wire::ENCODABLE_DOMAINS;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, LatencyReport, NetworkFailure, OutputSink, PadTemplate,
    PadTemplates, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
};

use crate::datachannel::MAX_MESSAGE_SIZE;
use crate::remotewtcommand::{OperatorCommandReceiver, OperatorCommandSender};
use crate::remotewtconnection::{
    Connection, ConnectionEnd, JoinedConnection, CONNECTION_NAME, JOINED_CONNECTION_PROP,
};
use crate::remotewtsensor::{SensorReceiver, SensorSender};

const OUTPUT_CAPS: Caps = Caps::ByteStream {
    encoding: ByteStreamEncoding::Raw,
};
const SENSOR: &str = "sensor";
const COMMAND_ID: &str = "command-id";

const SENSOR_PROP: PropertySpec = PropertySpec::new(
    SENSOR,
    PropKind::Uint,
    "number of the sensor, a newer reading replaces an unsent one of the same sensor",
)
.with_range("0", "65535")
.with_default("0");
const COMMAND_ID_PROP: PropertySpec = PropertySpec::new(
    COMMAND_ID,
    PropKind::Uint,
    "id of the command, a newer command replaces an unsent one of the same id",
)
.with_range("0", "65535")
.with_default("0");
const NUM_BUFFERS_PROP: PropertySpec = crate::numbuffers::num_buffers_property(
    "messages to emit then EOS (-1 = until the video ends)",
);

static MESSAGE_PROPERTIES: &[PropertySpec] = &[JOINED_CONNECTION_PROP];
static SENSOR_PROPERTIES: &[PropertySpec] = &[JOINED_CONNECTION_PROP, SENSOR_PROP];
static COMMAND_PROPERTIES: &[PropertySpec] = &[JOINED_CONNECTION_PROP, COMMAND_ID_PROP];
static MESSAGE_SOURCE_PROPERTIES: &[PropertySpec] = &[JOINED_CONNECTION_PROP, NUM_BUFFERS_PROP];
static SENSOR_SOURCE_PROPERTIES: &[PropertySpec] =
    &[JOINED_CONNECTION_PROP, SENSOR_PROP, NUM_BUFFERS_PROP];
static COMMAND_SOURCE_PROPERTIES: &[PropertySpec] =
    &[JOINED_CONNECTION_PROP, COMMAND_ID_PROP, NUM_BUFFERS_PROP];

fn set_id(id: &mut u16, value: &PropValue) -> Result<(), PropError> {
    let wanted = value.as_uint().ok_or(PropError::Type)?;
    *id = u16::try_from(wanted).map_err(|_| PropError::Value)?;
    Ok(())
}

#[derive(Debug)]
enum OutgoingChannel {
    Messages(JoinedConnection<mpsc::UnboundedSender<Vec<u8>>>),
    Readings(JoinedConnection<SensorSender>),
    Commands(JoinedConnection<OperatorCommandSender>),
}

#[derive(Debug)]
pub struct RemoteWtChannelSink {
    channel: OutgoingChannel,
    id: u16,
    log_name: LogName,
}

impl RemoteWtChannelSink {
    fn new(channel: OutgoingChannel) -> Self {
        Self {
            channel,
            id: 0,
            log_name: LogName::default(),
        }
    }

    pub fn messages() -> Self {
        Self::new(OutgoingChannel::Messages(JoinedConnection::default()))
    }

    pub fn readings() -> Self {
        Self::new(OutgoingChannel::Readings(JoinedConnection::default()))
    }

    pub fn commands() -> Self {
        Self::new(OutgoingChannel::Commands(JoinedConnection::default()))
    }

    fn send(&mut self, frame: &Frame) -> Result<(), G2gError> {
        let bytes = frame
            .domain
            .as_system_slice()
            .ok_or(G2gError::UnsupportedDomain)?;
        let sent = match &mut self.channel {
            OutgoingChannel::Messages(_) if bytes.len() > MAX_MESSAGE_SIZE => Err(alloc::format!(
                "a message of {} bytes is over the {MAX_MESSAGE_SIZE} byte limit",
                bytes.len()
            )),
            OutgoingChannel::Messages(joined) => {
                // the send fails once the peer closed the channel, and the video can still be running
                let _ = joined.channel()?.send(bytes.to_vec());
                Ok(())
            }
            OutgoingChannel::Readings(joined) => joined
                .channel()?
                .send_at_pts(self.id, frame.timing.pts_ns, bytes)
                .map_err(|error| error.to_string()),
            OutgoingChannel::Commands(joined) => joined
                .channel()?
                .send(self.id, bytes)
                .map_err(|error| error.to_string()),
        };
        sent.map_err(|error| {
            g2g_error!(self, "{error}");
            G2gError::InputRefused
        })
    }
}

impl AsyncElement for RemoteWtChannelSink {
    type ProcessFuture<'a>
        = core::future::Ready<Result<(), G2gError>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        let (name, description) = match &self.channel {
            OutgoingChannel::Messages(_) => (
                "Remote WebTransport data channel sink",
                "Sends each frame's bytes as one reliable message on a remotewtsink or remotewtsrc connection",
            ),
            OutgoingChannel::Readings(_) => (
                "Remote WebTransport sensor sink",
                "Sends each frame's bytes as a sensor reading on a remotewtsink connection, newest wins",
            ),
            OutgoingChannel::Commands(_) => (
                "Remote WebTransport command sink",
                "Sends each frame's bytes as an operator command on a remotewtsrc connection, newest wins",
            ),
        };
        ElementMetadata::new(name, "Sink/Network", description, crate::AARON_BOXER)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn input_domains(&self) -> DomainSet {
        ENCODABLE_DOMAINS
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        match &self.channel {
            OutgoingChannel::Messages(joined) => joined.check_end(None),
            OutgoingChannel::Readings(joined) => joined.check_end(Some(ConnectionEnd::VideoSender)),
            OutgoingChannel::Commands(joined) => {
                joined.check_end(Some(ConnectionEnd::VideoReceiver))
            }
        }?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        core::future::ready(match packet {
            PipelinePacket::DataFrame(frame) => self.send(&frame),
            _ => Ok(()),
        })
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn properties(&self) -> &'static [PropertySpec] {
        match &self.channel {
            OutgoingChannel::Messages(_) => MESSAGE_PROPERTIES,
            OutgoingChannel::Readings(_) => SENSOR_PROPERTIES,
            OutgoingChannel::Commands(_) => COMMAND_PROPERTIES,
        }
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match (name, &mut self.channel) {
            (CONNECTION_NAME, OutgoingChannel::Messages(joined)) => {
                joined.join(&value, Connection::claim_outgoing_messages)
            }
            (CONNECTION_NAME, OutgoingChannel::Readings(joined)) => {
                joined.join(&value, |connection| Some(connection.sensor_sender()))
            }
            (CONNECTION_NAME, OutgoingChannel::Commands(joined)) => {
                joined.join(&value, |connection| Some(connection.command_sender()))
            }
            (SENSOR, OutgoingChannel::Readings(_)) | (COMMAND_ID, OutgoingChannel::Commands(_)) => {
                set_id(&mut self.id, &value)
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match (name, &self.channel) {
            (CONNECTION_NAME, OutgoingChannel::Messages(joined)) => Some(joined.name()),
            (CONNECTION_NAME, OutgoingChannel::Readings(joined)) => Some(joined.name()),
            (CONNECTION_NAME, OutgoingChannel::Commands(joined)) => Some(joined.name()),
            (SENSOR, OutgoingChannel::Readings(_)) | (COMMAND_ID, OutgoingChannel::Commands(_)) => {
                Some(PropValue::Uint(self.id.into()))
            }
            _ => None,
        }
    }
}

impl LogSource for RemoteWtChannelSink {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

impl PadTemplates for RemoteWtChannelSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink_any()])
    }
}

#[derive(Debug)]
enum IncomingChannel {
    Messages(JoinedConnection<mpsc::UnboundedReceiver<Vec<u8>>>),
    Readings(JoinedConnection<SensorReceiver>),
    Commands(JoinedConnection<OperatorCommandReceiver>),
}

struct Received {
    // None for a message with no capture time, stamped with its arrival
    pts_ns: Option<u64>,
    bytes: Vec<u8>,
}

impl IncomingChannel {
    async fn recv(&mut self, id: u16) -> Result<Option<Received>, G2gError> {
        Ok(match self {
            Self::Messages(joined) => joined.channel()?.recv().await.map(|bytes| Received {
                pts_ns: None,
                bytes,
            }),
            Self::Readings(joined) => {
                let readings = joined.channel()?;
                loop {
                    match readings.recv().await {
                        Some(reading) if reading.sensor != id => {}
                        reading => {
                            break reading.map(|reading| Received {
                                pts_ns: Some(reading.pts_ns),
                                bytes: reading.bytes,
                            })
                        }
                    }
                }
            }
            Self::Commands(joined) => {
                let commands = joined.channel()?;
                loop {
                    match commands.recv().await {
                        Some(command) if command.command_id != id => {}
                        command => {
                            break command.map(|command| Received {
                                pts_ns: None,
                                bytes: command.bytes,
                            })
                        }
                    }
                }
            }
        })
    }
}

#[derive(Debug)]
pub struct RemoteWtChannelSrc {
    channel: IncomingChannel,
    id: u16,
    message_limit: u64,
    clock_sync: Option<ClockSync>,
    log_name: LogName,
}

impl RemoteWtChannelSrc {
    fn new(channel: IncomingChannel) -> Self {
        Self {
            channel,
            id: 0,
            message_limit: u64::MAX,
            clock_sync: None,
            log_name: LogName::default(),
        }
    }

    pub fn messages() -> Self {
        Self::new(IncomingChannel::Messages(JoinedConnection::default()))
    }

    pub fn readings() -> Self {
        Self::new(IncomingChannel::Readings(JoinedConnection::default()))
    }

    pub fn commands() -> Self {
        Self::new(IncomingChannel::Commands(JoinedConnection::default()))
    }

    async fn receive(&mut self, out: &mut dyn OutputSink) -> Result<u64, G2gError> {
        let sync = self.clock_sync.clone().ok_or(G2gError::NotConfigured)?;
        let mut ended = match &self.channel {
            IncomingChannel::Messages(joined) => joined.ended(),
            IncomingChannel::Readings(joined) => joined.ended(),
            IncomingChannel::Commands(joined) => joined.ended(),
        }?;
        let mut received = 0;
        while received < self.message_limit {
            let message = tokio::select! {
                biased;
                message = self.channel.recv(self.id) => message?,
                ended = ended.wait_for(|ended| *ended) => {
                    ended.map_err(|_| G2gError::Network(NetworkFailure::Stream))?;
                    None
                }
            };
            let Some(message) = message else {
                break;
            };
            let arrived_ns = sync.now_ns().saturating_sub(sync.base_time());
            let frame = Frame::from_system_bytes(
                message.bytes,
                FrameTiming {
                    pts_ns: message.pts_ns.unwrap_or(arrived_ns),
                    arrival_ns: g2g_core::metrics::monotonic_ns(),
                    ..FrameTiming::default()
                },
                received,
            );
            received += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(received)
    }
}

impl SourceLoop for RemoteWtChannelSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;
    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(OUTPUT_CAPS))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(OUTPUT_CAPS))))
    }

    fn configured_output_caps(&self) -> Option<Caps> {
        Some(OUTPUT_CAPS)
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        match &self.channel {
            IncomingChannel::Messages(joined) => joined.check_end(None),
            IncomingChannel::Readings(joined) => {
                joined.check_end(Some(ConnectionEnd::VideoReceiver))
            }
            IncomingChannel::Commands(joined) => joined.check_end(Some(ConnectionEnd::VideoSender)),
        }?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        let (name, description) = match &self.channel {
            IncomingChannel::Messages(_) => (
                "Remote WebTransport data channel source",
                "Emits each reliable message of a remotewtsink or remotewtsrc connection as a frame",
            ),
            IncomingChannel::Readings(_) => (
                "Remote WebTransport sensor source",
                "Emits each sensor reading of a remotewtsrc connection as a frame whose pts matches the video",
            ),
            IncomingChannel::Commands(_) => (
                "Remote WebTransport command source",
                "Emits each operator command of a remotewtsink connection as a frame, newest wins",
            ),
        };
        ElementMetadata::new(name, "Source/Network", description, crate::AARON_BOXER)
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(0, None)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let received = self.receive(out).await?;
            out.push(PipelinePacket::Eos).await?;
            Ok(received)
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        match &self.channel {
            IncomingChannel::Messages(_) => MESSAGE_SOURCE_PROPERTIES,
            IncomingChannel::Readings(_) => SENSOR_SOURCE_PROPERTIES,
            IncomingChannel::Commands(_) => COMMAND_SOURCE_PROPERTIES,
        }
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match (name, &mut self.channel) {
            ("num-buffers", _) => {
                crate::numbuffers::set_num_buffers(&mut self.message_limit, &value)
            }
            (CONNECTION_NAME, IncomingChannel::Messages(joined)) => {
                joined.join(&value, Connection::claim_incoming_messages)
            }
            (CONNECTION_NAME, IncomingChannel::Readings(joined)) => {
                joined.join(&value, |connection| Some(connection.sensor_receiver()))
            }
            (CONNECTION_NAME, IncomingChannel::Commands(joined)) => {
                joined.join(&value, |connection| Some(connection.command_receiver()))
            }
            (SENSOR, IncomingChannel::Readings(_)) | (COMMAND_ID, IncomingChannel::Commands(_)) => {
                set_id(&mut self.id, &value)
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match (name, &self.channel) {
            ("num-buffers", _) => Some(crate::numbuffers::get_num_buffers(self.message_limit)),
            (CONNECTION_NAME, IncomingChannel::Messages(joined)) => Some(joined.name()),
            (CONNECTION_NAME, IncomingChannel::Readings(joined)) => Some(joined.name()),
            (CONNECTION_NAME, IncomingChannel::Commands(joined)) => Some(joined.name()),
            (SENSOR, IncomingChannel::Readings(_)) | (COMMAND_ID, IncomingChannel::Commands(_)) => {
                Some(PropValue::Uint(self.id.into()))
            }
            _ => None,
        }
    }
}

impl LogSource for RemoteWtChannelSrc {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

impl PadTemplates for RemoteWtChannelSrc {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::source(CapsSet::one(OUTPUT_CAPS))])
    }
}
