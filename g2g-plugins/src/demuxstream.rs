// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;

use g2g_core::runtime::PadKind;
use g2g_core::{Caps, CapsSet, StreamType};

// a decoder's sink template can pin a channel count and rate the stream states only once
// parsed, so a consumer takes a stream by its codec
pub(crate) fn takes(accepted: &CapsSet, carried: &Caps) -> bool {
    accepted
        .alternatives()
        .iter()
        .any(|caps| same_codec(caps, carried))
}

pub(crate) fn named_stream_type(pad: PadKind) -> Option<StreamType> {
    match pad {
        PadKind::Video => Some(StreamType::Video),
        PadKind::Audio => Some(StreamType::Audio),
        PadKind::Text | PadKind::Any => None,
    }
}

// the first of `streams` that is of the pad's kind and that the consumer takes, any for
// `accepted` `None`, where a pad that names no kind selects nothing
pub(crate) fn stream_for_pad<S>(
    streams: impl IntoIterator<Item = (S, Caps)>,
    accepted: Option<&CapsSet>,
    pad: PadKind,
) -> Option<S> {
    let kind = named_stream_type(pad);
    if kind.is_none() && accepted.is_none() {
        return None;
    }
    streams
        .into_iter()
        .find(|(_, caps)| {
            kind.is_none_or(|kind| StreamType::of(caps) == kind)
                && accepted.is_none_or(|accepted| takes(accepted, caps))
        })
        .map(|(stream, _)| stream)
}

fn same_codec(a: &Caps, b: &Caps) -> bool {
    match (a, b) {
        (Caps::CompressedVideo { codec: x, .. }, Caps::CompressedVideo { codec: y, .. }) => x == y,
        (Caps::Audio { format: x, .. }, Caps::Audio { format: y, .. }) => x == y,
        _ => a == b,
    }
}

// the first of `streams` the consumer takes, `None` while the demux's default caps
// already fit it, so a line that negotiates today keeps its stream
pub(crate) fn stream_for_consumer<S>(
    default: &CapsSet,
    streams: impl IntoIterator<Item = (S, Caps)>,
    accepted: &CapsSet,
) -> Option<S> {
    if default
        .alternatives()
        .iter()
        .any(|caps| takes(accepted, caps))
    {
        return None;
    }
    streams
        .into_iter()
        .find(|(_, caps)| takes(accepted, caps))
        .map(|(stream, _)| stream)
}

pub fn demux_stream(name: &str, accepted: &CapsSet) -> Option<String> {
    match name {
        "tsdemux" => crate::tsdemux::stream_for_consumer(accepted),
        "matroskademux" => crate::mkvdemux::stream_for_consumer(accepted),
        "qtdemux" => crate::mp4demux::stream_for_consumer(accepted),
        "flvdemux" => crate::flvdemux::stream_for_consumer(accepted),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flvdemux::FlvStream;
    use crate::tsdemux::TsStream;

    #[test]
    fn the_pad_name_picks_the_stream_of_a_consumer_that_takes_any_caps() {
        for (pad, ts, flv) in [
            (PadKind::Video, Some(TsStream::H264), Some(FlvStream::H264)),
            (PadKind::Audio, Some(TsStream::Aac), Some(FlvStream::Aac)),
            (PadKind::Any, None, None),
        ] {
            assert_eq!(crate::tsdemux::stream_carrying(None, pad), ts);
            assert_eq!(crate::flvdemux::stream_carrying(None, pad), flv);
        }
    }
}
