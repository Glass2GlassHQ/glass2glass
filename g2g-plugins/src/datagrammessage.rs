// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::future::Future;

use std::sync::{Mutex, MutexGuard, PoisonError};

use tokio::sync::Notify;

use g2g_core::wire::WireError;

// with its headers this fits the 1200-byte packet every QUIC path carries
pub const MAX_DATAGRAM_MESSAGE_LEN: usize = 1024;

const ID_LEN: usize = 2;
const SEQUENCE_LEN: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatagramMessageTooLong {
    pub len: usize,
}

impl core::fmt::Display for DatagramMessageTooLong {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "a message of {} bytes is over the {MAX_DATAGRAM_MESSAGE_LEN} byte limit",
            self.len
        )
    }
}

impl core::error::Error for DatagramMessageTooLong {}

pub(crate) fn check_message_len(bytes: &[u8]) -> Result<(), DatagramMessageTooLong> {
    if bytes.len() > MAX_DATAGRAM_MESSAGE_LEN {
        return Err(DatagramMessageTooLong { len: bytes.len() });
    }
    Ok(())
}

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) trait DatagramOutbox: Send + Sync + 'static {
    fn wait_for_unsent(&self) -> impl Future<Output = ()> + Send;
    fn take_tagged(&self, tag: u8) -> Vec<Vec<u8>>;
}

#[derive(Debug)]
pub(crate) struct Unsent<T> {
    pub(crate) id: u16,
    sequence: u64,
    pub(crate) message: T,
}

impl<T> Unsent<T> {
    pub(crate) fn tagged_header(&self, tag: u8, body_len: usize) -> Vec<u8> {
        let mut tagged = Vec::with_capacity(1 + ID_LEN + SEQUENCE_LEN + body_len);
        tagged.push(tag);
        tagged.extend_from_slice(&self.id.to_le_bytes());
        tagged.extend_from_slice(&self.sequence.to_le_bytes());
        tagged
    }
}

#[derive(Debug)]
struct NewestUnsentState<T> {
    next_sequence: BTreeMap<u16, u64>,
    unsent: BTreeMap<u16, Unsent<T>>,
}

#[derive(Debug)]
pub(crate) struct NewestUnsent<T> {
    state: Mutex<NewestUnsentState<T>>,
    added: Notify,
}

impl<T> Default for NewestUnsent<T> {
    fn default() -> Self {
        Self {
            state: Mutex::new(NewestUnsentState {
                next_sequence: BTreeMap::new(),
                unsent: BTreeMap::new(),
            }),
            added: Notify::new(),
        }
    }
}

impl<T> NewestUnsent<T> {
    pub(crate) fn replace(&self, id: u16, message: T) {
        {
            let mut state = lock(&self.state);
            let next_sequence = state.next_sequence.entry(id).or_default();
            let sequence = *next_sequence;
            *next_sequence += 1;
            state.unsent.insert(
                id,
                Unsent {
                    id,
                    sequence,
                    message,
                },
            );
        }
        self.added.notify_one();
    }

    pub(crate) async fn wait(&self) {
        while lock(&self.state).unsent.is_empty() {
            self.added.notified().await;
        }
    }

    pub(crate) fn take(&self) -> Vec<Unsent<T>> {
        core::mem::take(&mut lock(&self.state).unsent)
            .into_values()
            .collect()
    }
}

#[derive(Debug)]
pub(crate) struct ReceivedMessage<'a> {
    pub(crate) id: u16,
    pub(crate) sequence: u64,
    pub(crate) body: &'a [u8],
}

impl<'a> ReceivedMessage<'a> {
    pub(crate) fn decode(encoded: &'a [u8]) -> Result<Self, WireError> {
        let (id, rest) = encoded
            .split_first_chunk::<ID_LEN>()
            .ok_or(WireError::Truncated)?;
        let (sequence, body) = rest
            .split_first_chunk::<SEQUENCE_LEN>()
            .ok_or(WireError::Truncated)?;
        Ok(Self {
            id: u16::from_le_bytes(*id),
            sequence: u64::from_le_bytes(*sequence),
            body,
        })
    }
}

// one per connection, a restarted sender counts from zero again
#[derive(Debug, Default)]
pub(crate) struct NewestReceived {
    sequences: BTreeMap<u16, u64>,
}

impl NewestReceived {
    pub(crate) fn accept(&mut self, message: &ReceivedMessage<'_>) -> bool {
        let newest = self.sequences.get(&message.id);
        if newest.is_some_and(|&newest| message.sequence <= newest) {
            return false;
        }
        self.sequences.insert(message.id, message.sequence);
        true
    }
}
