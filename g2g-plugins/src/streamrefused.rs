// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

/// A bitstream a hardware decoder refuses before it reaches the GPU. The string
/// names the coding tool the decoders do not implement or the syntax structure
/// that failed to parse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamRefused(pub &'static str);
