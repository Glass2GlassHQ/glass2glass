// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::time::Duration;

use g2g_core::g2g_warn;
use g2g_core::log::Target;
use tokio::net::{TcpListener, TcpStream};

const RETRY_DELAY: Duration = Duration::from_millis(10);

#[cfg(any(feature = "webrtc", feature = "http-server", feature = "observe"))]
pub(crate) const REQUEST_DEADLINE: Duration = Duration::from_secs(10);

pub(crate) async fn accept_client(listener: &TcpListener) -> TcpStream {
    let mut reported = false;
    loop {
        match listener.accept().await {
            Ok((stream, _peer)) => return stream,
            Err(error) if !reported => {
                reported = true;
                g2g_warn!(
                    &Target::category("accept"),
                    "accept failed, trying again: {error}"
                );
            }
            Err(_) => {}
        }
        // linux fails every accept at once until a descriptor is free
        tokio::time::sleep(RETRY_DELAY).await;
    }
}
