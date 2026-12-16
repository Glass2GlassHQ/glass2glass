// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;

use std::sync::{Mutex, MutexGuard};

use tokio::sync::{mpsc, watch};

use g2g_core::g2g_error;
use g2g_core::log::Target;
use g2g_core::{G2gError, PropError, PropKind, PropValue, PropertySpec};

use crate::datachannel::{data_channel, DataChannelEnds};
use crate::datagrammessage::lock;
use crate::remotewtcommand::{
    operator_command_receiver, operator_command_sender, OperatorCommandReceiver,
    OperatorCommandSender,
};
use crate::remotewtio::ConnectionChannels;
use crate::remotewtsensor::{sensor_receiver, sensor_sender, SensorReceiver, SensorSender};
use crate::remotewttrack::{track_queue, track_receiver, TrackArrival};

pub(crate) const CONNECTION_NAME: &str = "connection-name";

pub(crate) const CONNECTION_NAME_PROP: PropertySpec = PropertySpec::new(
    CONNECTION_NAME,
    PropKind::Str,
    "name the channel and track elements of this process use to join this connection",
);

pub(crate) const JOINED_CONNECTION_PROP: PropertySpec = PropertySpec::new(
    CONNECTION_NAME,
    PropKind::Str,
    "connection-name of the remotewtsink or remotewtsrc whose connection carries this stream",
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConnectionEnd {
    VideoSender,
    VideoReceiver,
}

impl ConnectionEnd {
    fn element(self) -> &'static str {
        match self {
            Self::VideoSender => "remotewtsink",
            Self::VideoReceiver => "remotewtsrc",
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct Connection {
    pub(crate) channels: ConnectionChannels,
    end: Option<ConnectionEnd>,
    unclaimed_outgoing: Option<mpsc::UnboundedSender<Vec<u8>>>,
    unclaimed_incoming: Option<mpsc::UnboundedReceiver<Vec<u8>>>,
    ended: watch::Sender<bool>,
}

impl Connection {
    pub(crate) fn open_data_channel(&mut self, greeting: Option<Vec<u8>>) -> DataChannelEnds {
        let (application, mut transport) = data_channel();
        transport.greeting = greeting;
        self.channels.data_channel = Some(Arc::new(tokio::sync::Mutex::new(transport)));
        application
    }

    fn open_data_channel_halves(&mut self) {
        if self.channels.data_channel.is_none() {
            let ends = self.open_data_channel(None);
            self.unclaimed_outgoing = Some(ends.outgoing);
            self.unclaimed_incoming = Some(ends.incoming);
        }
    }

    pub(crate) fn claim_outgoing_messages(&mut self) -> Option<mpsc::UnboundedSender<Vec<u8>>> {
        self.open_data_channel_halves();
        self.unclaimed_outgoing.take()
    }

    pub(crate) fn claim_incoming_messages(&mut self) -> Option<mpsc::UnboundedReceiver<Vec<u8>>> {
        self.open_data_channel_halves();
        self.unclaimed_incoming.take()
    }

    pub(crate) fn sensor_sender(&mut self) -> SensorSender {
        let outbox = self.channels.sensor_outbox.get_or_insert_default();
        sensor_sender(outbox)
    }

    pub(crate) fn sensor_receiver(&mut self) -> SensorReceiver {
        let inbox = self.channels.sensor_inbox.get_or_insert_default();
        sensor_receiver(inbox)
    }

    pub(crate) fn command_sender(&mut self) -> OperatorCommandSender {
        let outbox = self.channels.command_outbox.get_or_insert_default();
        operator_command_sender(outbox)
    }

    pub(crate) fn command_receiver(&mut self) -> OperatorCommandReceiver {
        let inbox = self.channels.command_inbox.get_or_insert_default();
        operator_command_receiver(inbox)
    }

    pub(crate) fn claim_outgoing_track(&mut self) -> Option<mpsc::Sender<Vec<u8>>> {
        if self.channels.track_outgoing.is_some() {
            return None;
        }
        let (track, transport) = track_queue();
        self.channels.track_outgoing = Some(transport);
        Some(track)
    }

    pub(crate) fn claim_incoming_track(&mut self) -> Option<mpsc::Receiver<TrackArrival>> {
        if self.channels.track_incoming.is_some() {
            return None;
        }
        let (track, incoming) = track_receiver();
        self.channels.track_incoming = Some(incoming);
        Some(track)
    }

    pub(crate) fn channels_to_carry(&mut self) -> ConnectionChannels {
        // the half no element sends on finishes, which also shows the channel to a peer that only sends
        self.unclaimed_outgoing = None;
        self.unclaimed_incoming = None;
        self.channels.clone()
    }

    pub(crate) fn end(&self) {
        self.ended.send_replace(true);
    }
}

type SharedConnection = Arc<Mutex<Connection>>;

static NAMED_CONNECTIONS: Mutex<BTreeMap<String, Weak<Mutex<Connection>>>> =
    Mutex::new(BTreeMap::new());

fn named(name: &str) -> SharedConnection {
    let mut connections = lock(&NAMED_CONNECTIONS);
    connections.retain(|_, connection| connection.strong_count() > 0);
    if let Some(connection) = connections.get(name).and_then(Weak::upgrade) {
        return connection;
    }
    let connection = SharedConnection::default();
    connections.insert(name.to_string(), Arc::downgrade(&connection));
    connection
}

fn name_of(value: &PropValue) -> Result<&str, PropError> {
    let name = value.as_str().ok_or(PropError::Type)?;
    if name.is_empty() {
        return Err(PropError::Value);
    }
    Ok(name)
}

#[derive(Debug)]
pub(crate) struct OwnedConnection {
    name: String,
    end: ConnectionEnd,
    shared: SharedConnection,
}

impl OwnedConnection {
    pub(crate) fn new(end: ConnectionEnd) -> Self {
        let shared = SharedConnection::default();
        lock(&shared).end = Some(end);
        Self {
            name: String::new(),
            end,
            shared,
        }
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, Connection> {
        lock(&self.shared)
    }

    pub(crate) fn set_name(&mut self, value: &PropValue) -> Result<(), PropError> {
        let name = name_of(value)?;
        let connection = named(name);
        {
            let mut connection = lock(&connection);
            if let Some(taken) = connection.end {
                g2g_error!(
                    Target::category("remotewt"),
                    "connection-name={name} already belongs to a {} in this process",
                    taken.element()
                );
                return Err(PropError::Value);
            }
            connection.end = Some(self.end);
        }
        self.name = name.to_string();
        self.shared = connection;
        Ok(())
    }

    pub(crate) fn name(&self) -> PropValue {
        PropValue::Str(self.name.clone())
    }
}

#[derive(Debug)]
pub(crate) struct JoinedConnection<C> {
    joined: Option<Joined<C>>,
}

#[derive(Debug)]
struct Joined<C> {
    name: String,
    connection: SharedConnection,
    channel: C,
}

impl<C> Default for JoinedConnection<C> {
    fn default() -> Self {
        Self { joined: None }
    }
}

impl<C> JoinedConnection<C> {
    pub(crate) fn to(owner: &OwnedConnection, channel: C) -> Self {
        Self {
            joined: Some(Joined {
                name: owner.name.clone(),
                connection: owner.shared.clone(),
                channel,
            }),
        }
    }

    pub(crate) fn join(
        &mut self,
        value: &PropValue,
        claim: impl FnOnce(&mut Connection) -> Option<C>,
    ) -> Result<(), PropError> {
        let name = name_of(value)?;
        let connection = named(name);
        let claimed = claim(&mut lock(&connection));
        let Some(channel) = claimed else {
            g2g_error!(
                Target::category("remotewt"),
                "another element already uses this channel of connection-name={name}"
            );
            return Err(PropError::Value);
        };
        self.joined = Some(Joined {
            name: name.to_string(),
            connection,
            channel,
        });
        Ok(())
    }

    pub(crate) fn name(&self) -> PropValue {
        let name = self.joined.as_ref().map(|joined| joined.name.clone());
        PropValue::Str(name.unwrap_or_default())
    }

    pub(crate) fn channel(&mut self) -> Result<&mut C, G2gError> {
        self.joined
            .as_mut()
            .map(|joined| &mut joined.channel)
            .ok_or(G2gError::NotConfigured)
    }

    pub(crate) fn ended(&self) -> Result<watch::Receiver<bool>, G2gError> {
        let joined = self.joined.as_ref().ok_or(G2gError::NotConfigured)?;
        Ok(lock(&joined.connection).ended.subscribe())
    }

    pub(crate) fn check_end(&self, wanted: Option<ConnectionEnd>) -> Result<(), G2gError> {
        let Some(joined) = &self.joined else {
            g2g_error!(
                Target::category("remotewt"),
                "connection-name is required, the name set on a remotewtsink or remotewtsrc"
            );
            return Err(G2gError::NotConfigured);
        };
        let end = lock(&joined.connection).end;
        let Some(end) = end else {
            g2g_error!(
                Target::category("remotewt"),
                "no remotewtsink or remotewtsrc has connection-name={}",
                joined.name
            );
            return Err(G2gError::NotConfigured);
        };
        match wanted {
            Some(wanted) if wanted != end => {
                g2g_error!(
                    Target::category("remotewt"),
                    "this element joins the connection of a {}, and connection-name={} is a {}",
                    wanted.element(),
                    joined.name,
                    end.element()
                );
                Err(G2gError::NotConfigured)
            }
            _ => Ok(()),
        }
    }
}
