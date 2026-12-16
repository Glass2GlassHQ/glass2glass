// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::BTreeMap;
use alloc::sync::Arc;
use alloc::vec::Vec;

use tokio::sync::watch;

use g2g_core::wire::WireError;

use crate::datagrammessage::{
    check_message_len, DatagramMessageTooLong, DatagramOutbox, NewestReceived, NewestUnsent,
    ReceivedMessage,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorCommand {
    pub command_id: u16,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Default)]
pub(crate) struct OperatorCommandOutbox {
    unsent: NewestUnsent<Vec<u8>>,
}

impl OperatorCommandOutbox {
    pub(crate) fn discard_unsent(&self) {
        self.unsent.take();
    }
}

impl DatagramOutbox for OperatorCommandOutbox {
    async fn wait_for_unsent(&self) {
        self.unsent.wait().await;
    }

    fn take_tagged(&self, tag: u8) -> Vec<Vec<u8>> {
        self.unsent
            .take()
            .into_iter()
            .map(|command| {
                let mut tagged = command.tagged_header(tag, command.message.len());
                tagged.extend_from_slice(&command.message);
                tagged
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct OperatorCommandSender {
    outbox: Arc<OperatorCommandOutbox>,
}

impl OperatorCommandSender {
    pub fn send(&self, command_id: u16, bytes: &[u8]) -> Result<(), DatagramMessageTooLong> {
        check_message_len(bytes)?;
        self.outbox.unsent.replace(command_id, bytes.to_vec());
        Ok(())
    }
}

pub(crate) fn operator_command_sender(
    outbox: &Arc<OperatorCommandOutbox>,
) -> OperatorCommandSender {
    let outbox = outbox.clone();
    OperatorCommandSender { outbox }
}

#[derive(Debug, Default)]
struct NewestCommands {
    arrivals: u64,
    by_id: BTreeMap<u16, ArrivedCommand>,
}

#[derive(Debug)]
struct ArrivedCommand {
    arrival: u64,
    bytes: Vec<u8>,
}

#[derive(Debug, Default)]
pub(crate) struct OperatorCommandInbox {
    newest: watch::Sender<NewestCommands>,
}

#[derive(Debug)]
pub struct OperatorCommandReceiver {
    newest: watch::Receiver<NewestCommands>,
    last_read_arrival: u64,
}

impl OperatorCommandReceiver {
    // None once the sink is dropped
    pub async fn recv(&mut self) -> Option<OperatorCommand> {
        loop {
            let last_read_arrival = self.last_read_arrival;
            let unread = self
                .newest
                .borrow_and_update()
                .by_id
                .iter()
                .filter(|(_, command)| command.arrival > last_read_arrival)
                .min_by_key(|(_, command)| command.arrival)
                .map(|(&command_id, command)| {
                    let bytes = command.bytes.clone();
                    (command.arrival, OperatorCommand { command_id, bytes })
                });
            if let Some((arrival, command)) = unread {
                self.last_read_arrival = arrival;
                return Some(command);
            }
            self.newest.changed().await.ok()?;
        }
    }
}

pub(crate) fn operator_command_receiver(inbox: &OperatorCommandInbox) -> OperatorCommandReceiver {
    OperatorCommandReceiver {
        newest: inbox.newest.subscribe(),
        last_read_arrival: 0,
    }
}

#[derive(Debug)]
pub(crate) struct OperatorCommandIntake {
    inbox: Option<Arc<OperatorCommandInbox>>,
    newest: NewestReceived,
}

impl OperatorCommandIntake {
    pub(crate) fn new(inbox: Option<Arc<OperatorCommandInbox>>) -> Self {
        Self {
            inbox,
            newest: NewestReceived::default(),
        }
    }

    pub(crate) fn receive(&mut self, encoded: &[u8]) -> Result<(), WireError> {
        let command = ReceivedMessage::decode(encoded)?;
        let Some(inbox) = &self.inbox else {
            return Ok(());
        };
        if !self.newest.accept(&command) {
            return Ok(());
        }
        inbox.newest.send_modify(|newest| {
            newest.arrivals += 1;
            newest.by_id.insert(
                command.id,
                ArrivedCommand {
                    arrival: newest.arrivals,
                    bytes: command.body.to_vec(),
                },
            );
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    const TAG: u8 = 9;
    const WHEELS: u16 = 1;
    const ARM: u16 = 2;

    fn block_on<F: core::future::Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(future)
    }

    fn command(command_id: u16, value: u8) -> Option<OperatorCommand> {
        Some(OperatorCommand {
            command_id,
            bytes: vec![value],
        })
    }

    #[test]
    fn a_robot_that_was_busy_gets_only_the_newest_command_of_each_id() {
        let outbox = Arc::new(OperatorCommandOutbox::default());
        let sender = operator_command_sender(&outbox);
        let inbox = Arc::new(OperatorCommandInbox::default());
        let mut receiver = operator_command_receiver(&inbox);
        let mut intake = OperatorCommandIntake::new(Some(inbox.clone()));
        for (command_id, value) in [(WHEELS, 1), (ARM, 7), (WHEELS, 2)] {
            sender.send(command_id, &[value]).unwrap();
            for tagged in outbox.take_tagged(TAG) {
                intake.receive(&tagged[1..]).unwrap();
            }
        }
        block_on(async {
            assert_eq!(receiver.recv().await, command(ARM, 7));
            assert_eq!(receiver.recv().await, command(WHEELS, 2));
            drop(intake);
            drop(inbox);
            assert_eq!(receiver.recv().await, None);
        });
    }

    #[test]
    fn a_command_that_arrives_after_a_newer_one_is_dropped() {
        let outbox = Arc::new(OperatorCommandOutbox::default());
        let sender = operator_command_sender(&outbox);
        let mut sent = Vec::new();
        for value in [1u8, 2] {
            sender.send(WHEELS, &[value]).unwrap();
            sent.extend(outbox.take_tagged(TAG));
        }
        let inbox = Arc::new(OperatorCommandInbox::default());
        let mut receiver = operator_command_receiver(&inbox);
        let mut intake = OperatorCommandIntake::new(Some(inbox.clone()));
        intake.receive(&sent[1][1..]).unwrap();
        assert_eq!(block_on(receiver.recv()), command(WHEELS, 2));
        intake.receive(&sent[0][1..]).unwrap();
        drop(intake);
        drop(inbox);
        assert_eq!(block_on(receiver.recv()), None);
    }

    #[test]
    fn a_restarted_operator_counts_from_zero_and_is_still_read() {
        let inbox = Arc::new(OperatorCommandInbox::default());
        let mut receiver = operator_command_receiver(&inbox);
        for (connection, commands) in [(1u8, 3u8), (2, 1)] {
            let outbox = Arc::new(OperatorCommandOutbox::default());
            let sender = operator_command_sender(&outbox);
            let mut intake = OperatorCommandIntake::new(Some(inbox.clone()));
            for _ in 0..commands {
                sender.send(WHEELS, &[connection]).unwrap();
                for tagged in outbox.take_tagged(TAG) {
                    intake.receive(&tagged[1..]).unwrap();
                }
            }
            assert_eq!(block_on(receiver.recv()), command(WHEELS, connection));
        }
    }
}
