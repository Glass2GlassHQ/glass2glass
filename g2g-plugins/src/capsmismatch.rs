// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::g2g_log_at;
use g2g_core::log::{LogLevel, LogSource};
use g2g_core::G2gError;

pub(crate) fn caps_mismatch(
    source: &dyn LogSource,
    level: LogLevel,
    reason: impl core::fmt::Display,
) -> G2gError {
    g2g_log_at!(level, source, "{reason}");
    G2gError::CapsMismatch
}
