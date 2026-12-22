// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// gst-libav's `lowres`, each level halves both dimensions
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lowres {
    #[default]
    Full,
    Half,
    Quarter,
}

impl Lowres {
    pub(crate) fn level(self) -> u8 {
        match self {
            Self::Full => 0,
            Self::Half => 1,
            Self::Quarter => 2,
        }
    }

    pub fn nick(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Half => "1/2-size",
            Self::Quarter => "1/4-size",
        }
    }

    pub(crate) fn from_nick(nick: &str) -> Option<Self> {
        match nick {
            "full" => Some(Self::Full),
            "1/2-size" => Some(Self::Half),
            "1/4-size" => Some(Self::Quarter),
            _ => None,
        }
    }
}
