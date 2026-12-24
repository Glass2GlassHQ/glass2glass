// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::time::Duration;
use std::net::SocketAddr;
use std::sync::{Mutex, MutexGuard};

use g2g_core::G2gError;
use tokio::net::UdpSocket;

use crate::abortondrop::AbortOnDrop;
use crate::filesink::io_err;

// the protocol state of a sender whose peers ask for lost packets
pub(crate) trait AnswersPeers: Send + 'static {
    // drains what the peers sent and returns the datagrams due to them
    fn answer_peers(&mut self, sockets: &[UdpSocket]) -> Result<Vec<Datagram>, G2gError>;

    // how long the peers may stay silent before a datagram is due to them
    fn next_answer_in(&self) -> Duration;
}

#[derive(Debug)]
pub(crate) struct Datagram {
    // the index of the socket it leaves from
    pub(crate) socket: usize,
    // `None` goes to the peer the socket is connected to
    pub(crate) destination: Option<SocketAddr>,
    pub(crate) bytes: Vec<u8>,
}

#[cfg(feature = "srt")]
impl Datagram {
    pub(crate) fn to_connected_peer(bytes: Vec<u8>) -> Self {
        Self {
            socket: 0,
            destination: None,
            bytes,
        }
    }
}

#[derive(Debug)]
struct Shared<State> {
    sockets: Vec<UdpSocket>,
    state: Mutex<State>,
    // what ended the task, for the next frame to report
    failure: Mutex<Option<G2gError>>,
}

impl<State: AnswersPeers> Shared<State> {
    async fn send(&self, datagram: &Datagram) -> Result<(), G2gError> {
        let socket = &self.sockets[datagram.socket];
        match datagram.destination {
            Some(destination) => socket.send_to(&datagram.bytes, destination).await,
            None => socket.send(&datagram.bytes).await,
        }
        .map_err(io_err)?;
        Ok(())
    }

    async fn answer(&self) -> Result<(), G2gError> {
        let answers = self.state.lock().unwrap().answer_peers(&self.sockets)?;
        for datagram in &answers {
            self.send(datagram).await?;
        }
        Ok(())
    }

    async fn answer_until_failure(self: Arc<Self>) {
        loop {
            let next_answer_in = self.state.lock().unwrap().next_answer_in();
            let _ = tokio::time::timeout(next_answer_in, any_readable(self.sockets.iter())).await;
            if let Err(failure) = self.answer().await {
                *self.failure.lock().unwrap() = Some(failure);
                return;
            }
        }
    }
}

// a sender's sockets, with a task that answers the peers while no frame is being sent
#[derive(Debug)]
pub(crate) struct AnsweredSockets<State> {
    shared: Arc<Shared<State>>,
    _between_frames: AbortOnDrop,
}

impl<State: AnswersPeers> AnsweredSockets<State> {
    pub(crate) fn new(sockets: Vec<UdpSocket>, state: State) -> Self {
        let shared = Arc::new(Shared {
            sockets,
            state: Mutex::new(state),
            failure: Mutex::new(None),
        });
        Self {
            _between_frames: AbortOnDrop(tokio::spawn(shared.clone().answer_until_failure())),
            shared,
        }
    }

    pub(crate) fn state(&self) -> MutexGuard<'_, State> {
        self.shared.state.lock().unwrap()
    }

    pub(crate) async fn send(&self, datagram: &Datagram) -> Result<(), G2gError> {
        self.shared.send(datagram).await
    }

    pub(crate) async fn answer(&self) -> Result<(), G2gError> {
        if let Some(failure) = self.shared.failure.lock().unwrap().take() {
            return Err(failure);
        }
        self.shared.answer().await
    }
}

pub(crate) async fn any_readable<'a, Sockets>(sockets: Sockets) -> std::io::Result<()>
where
    Sockets: Iterator<Item = &'a UdpSocket> + Clone,
{
    core::future::poll_fn(|context| {
        for socket in sockets.clone() {
            if let core::task::Poll::Ready(result) = socket.poll_recv_ready(context) {
                return core::task::Poll::Ready(result);
            }
        }
        core::task::Poll::Pending
    })
    .await
}
