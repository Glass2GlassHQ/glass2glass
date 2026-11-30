// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::{G2gError, HardwareError, NetworkFailure};

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{BinaryType, CloseEvent, Event, MessageEvent, WebSocket};

use crate::remotepassphrase::{Passphrase, PASSPHRASE_ACCEPTED};
use crate::webutil::Inbox;

fn socket_err() -> G2gError {
    G2gError::Hardware(HardwareError::Other)
}

pub(crate) struct WsWireConnection {
    socket: WebSocket,
    messages: Inbox<Vec<u8>>,
    _on_open: Closure<dyn FnMut(Event)>,
    _on_message: Closure<dyn FnMut(MessageEvent)>,
    _on_close: Closure<dyn FnMut(CloseEvent)>,
}

impl core::fmt::Debug for WsWireConnection {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WsWireConnection")
            .field("url", &self.socket.url())
            .finish_non_exhaustive()
    }
}

impl Drop for WsWireConnection {
    fn drop(&mut self) {
        // browsers keep calling the handlers of an open socket, and a dropped Closure throws when called
        self.socket.set_onopen(None);
        self.socket.set_onmessage(None);
        self.socket.set_onclose(None);
        let _ = self.socket.close();
    }
}

impl WsWireConnection {
    pub(crate) async fn open(url: &str, passphrase: Option<&Passphrase>) -> Result<Self, G2gError> {
        let socket = WebSocket::new(url).map_err(|_| socket_err())?;
        socket.set_binary_type(BinaryType::Arraybuffer);

        let opened: Inbox<()> = Inbox::new();
        let on_open = {
            let tx = opened.sender();
            Closure::<dyn FnMut(Event)>::new(move |_e: Event| tx.push(()))
        };
        socket.set_onopen(Some(on_open.as_ref().unchecked_ref()));

        let messages: Inbox<Vec<u8>> = Inbox::new();
        let on_message = {
            let tx = messages.sender();
            Closure::<dyn FnMut(MessageEvent)>::new(move |e: MessageEvent| {
                if let Ok(buf) = e.data().dyn_into::<js_sys::ArrayBuffer>() {
                    let bytes = js_sys::Uint8Array::new(buf.as_ref()).to_vec();
                    if !bytes.is_empty() {
                        tx.push(bytes);
                    }
                }
            })
        };
        socket.set_onmessage(Some(on_message.as_ref().unchecked_ref()));

        // browsers fire close without open when the connection fails
        let on_close = {
            let opened = opened.sender();
            let messages = messages.sender();
            Closure::<dyn FnMut(CloseEvent)>::new(move |_e: CloseEvent| {
                opened.close();
                messages.close();
            })
        };
        socket.set_onclose(Some(on_close.as_ref().unchecked_ref()));

        let connection = Self {
            socket,
            messages,
            _on_open: on_open,
            _on_message: on_message,
            _on_close: on_close,
        };
        opened
            .next()
            .await
            .ok_or(G2gError::Network(NetworkFailure::Connect))?;
        if let Some(passphrase) = passphrase {
            connection.send(&passphrase.key)?;
            if connection.next_message().await.as_deref() != Some(&[PASSPHRASE_ACCEPTED]) {
                return Err(G2gError::Network(NetworkFailure::Connect));
            }
        }
        Ok(connection)
    }

    pub(crate) fn send(&self, body: &[u8]) -> Result<(), G2gError> {
        self.socket
            .send_with_u8_array(body)
            .map_err(|_| socket_err())
    }

    // `None` once the socket closes
    pub(crate) async fn next_message(&self) -> Option<Vec<u8>> {
        self.messages.next().await
    }

    pub(crate) fn close(&self) {
        let _ = self.socket.close();
    }
}
