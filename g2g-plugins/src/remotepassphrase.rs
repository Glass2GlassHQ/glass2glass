// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use core::ops::RangeInclusive;
use core::time::Duration;
use std::net::SocketAddr;

use hmac::Hmac;
use sha2::Sha256;

use g2g_core::g2g_error;
use g2g_core::log::Target;
use g2g_core::{G2gError, PropError, PropKind, PropValue, PropertySpec};

pub(crate) const LOG_CATEGORY: &str = "remotetls";

pub(crate) const PASSPHRASE_PROP: PropertySpec = PropertySpec::new(
    "passphrase",
    PropKind::Str,
    "secret shared by both ends and checked over TLS, 10 to 79 characters, required to listen beyond loopback",
);

// srt's passphrase rule
const PASSPHRASE_LENGTH: RangeInclusive<usize> = 10..=79;
const PASSPHRASE_SALT: &[u8] = b"g2g remote passphrase";
const PASSPHRASE_ROUNDS: u32 = 100_000;
pub(crate) const KEY_LEN: usize = 32;
#[cfg(any(feature = "remote-ws", feature = "webtransport"))]
pub(crate) const PASSPHRASE_ACCEPTED: u8 = 1;
pub(crate) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone)]
pub struct Passphrase {
    text: String,
    pub(crate) key: [u8; KEY_LEN],
}

impl core::fmt::Debug for Passphrase {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Passphrase(..)")
    }
}

impl Passphrase {
    pub fn new(text: &str) -> Result<Self, PropError> {
        if !PASSPHRASE_LENGTH.contains(&text.chars().count()) {
            return Err(PropError::Value);
        }
        let mut key = [0u8; KEY_LEN];
        pbkdf2::pbkdf2::<Hmac<Sha256>>(
            text.as_bytes(),
            PASSPHRASE_SALT,
            PASSPHRASE_ROUNDS,
            &mut key,
        )
        .map_err(|_| PropError::Value)?;
        Ok(Self {
            text: text.into(),
            key,
        })
    }
}

pub(crate) fn set_passphrase(
    slot: &mut Option<Passphrase>,
    name: &str,
    value: &PropValue,
) -> Option<Result<(), PropError>> {
    if name != PASSPHRASE_PROP.name {
        return None;
    }
    let text = match value.as_str() {
        Some(text) => text,
        None => return Some(Err(PropError::Type)),
    };
    Some(Passphrase::new(text).map(|passphrase| *slot = Some(passphrase)))
}

pub(crate) fn get_passphrase(slot: &Option<Passphrase>, name: &str) -> Option<PropValue> {
    (name == PASSPHRASE_PROP.name)
        .then(|| PropValue::Str(slot.as_ref().map_or_else(String::new, |p| p.text.clone())))
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_passphrase_outside_srt_lengths_is_refused() {
        assert_eq!(Passphrase::new("short").err(), Some(PropError::Value));
        assert_eq!(
            Passphrase::new(&"x".repeat(80)).err(),
            Some(PropError::Value)
        );
    }
}
