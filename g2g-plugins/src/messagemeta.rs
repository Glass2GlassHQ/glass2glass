// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::meta::FrameMetaSet;
#[cfg(feature = "metadata")]
use g2g_core::meta::{CaptionMeta, SeiUserDataMeta};

#[cfg(feature = "metadata")]
use crate::st291::AncillaryMeta;

pub(crate) fn next_output_meta(input: &mut FrameMetaSet) -> FrameMetaSet {
    let output = input.clone();
    #[cfg(feature = "metadata")]
    {
        // caption decoders type the text of a second copy again
        input.remove::<CaptionMeta>();
        input.remove::<SeiUserDataMeta>();
        input.remove::<AncillaryMeta>();
    }
    output
}

#[cfg(not(feature = "metadata"))]
pub(crate) fn append_messages(_to: &mut FrameMetaSet, _from: &FrameMetaSet) {}

#[cfg(feature = "metadata")]
pub(crate) fn append_messages(to: &mut FrameMetaSet, from: &FrameMetaSet) {
    if let Some(more) = from.get::<CaptionMeta>() {
        let mut captions = to.get::<CaptionMeta>().cloned().unwrap_or_default();
        captions.triples.extend_from_slice(&more.triples);
        to.attach(captions);
    }
    if let Some(more) = from.get::<SeiUserDataMeta>() {
        let mut messages = to.get::<SeiUserDataMeta>().cloned().unwrap_or_default();
        messages.messages.extend_from_slice(&more.messages);
        to.attach(messages);
    }
    if let Some(more) = from.get::<AncillaryMeta>() {
        let mut packets = to.get::<AncillaryMeta>().cloned().unwrap_or_default();
        packets.packets.extend_from_slice(&more.packets);
        to.attach(packets);
    }
}
