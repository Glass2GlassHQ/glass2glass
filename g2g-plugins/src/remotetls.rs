// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::time::Duration;
use std::net::SocketAddr;

use g2g_core::g2g_error;
use g2g_core::log::Target;
use g2g_core::G2gError;

use crate::remotepassphrase::Passphrase;

pub(crate) const LOG_CATEGORY: &str = "remotetls";
pub(crate) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) fn check_listener(
    bind: SocketAddr,
    passphrase: Option<&Passphrase>,
) -> Result<(), G2gError> {
    if passphrase.is_some() || bind.ip().is_loopback() {
        return Ok(());
    }
    g2g_error!(
        Target::category(LOG_CATEGORY),
        "refusing to listen on {bind} without a passphrase, anyone who reaches the port could send or read the stream"
    );
    Err(G2gError::NotConfigured)
}
