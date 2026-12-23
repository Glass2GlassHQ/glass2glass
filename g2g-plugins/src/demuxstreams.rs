// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! What the demuxers of every container do the same way with their streams:
//! announce them on the bus once, and take the application's choice of them.

use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::runtime::StreamSelectController;
use g2g_core::{BusHandle, BusMessage, Stream, StreamCollection};

/// Announce `streams` as a [`BusMessage::StreamCollection`], unless `posted`
/// says that happened. Nothing is posted while there are none.
pub(crate) fn post_collection(
    posted: &mut bool,
    bus: Option<&BusHandle>,
    collection_id: &str,
    streams: impl Iterator<Item = Stream>,
) {
    if *posted {
        return;
    }
    let streams: Vec<Stream> = streams.collect();
    if streams.is_empty() {
        return;
    }
    *posted = true;
    if let Some(bus) = bus {
        let collection = StreamCollection::new(collection_id, streams);
        bus.try_post(BusMessage::StreamCollection(collection));
    }
}

/// The ids the application selected since the last call. A selection stays
/// pending until `streams_known`, since its ids name streams of the header.
pub(crate) fn take_selection(
    select: Option<&StreamSelectController>,
    streams_known: bool,
) -> Option<Vec<String>> {
    select.filter(|_| streams_known)?.take_pending()
}

/// Confirm the selected streams that are active.
pub(crate) fn confirm_selection(bus: Option<&BusHandle>, ids: Vec<String>) {
    if let Some(bus) = bus.filter(|_| !ids.is_empty()) {
        bus.try_post(BusMessage::StreamsSelected { ids });
    }
}

/// Give port `i` the stream the `i`-th id names. `map_port` returns whether the
/// id named a stream, and the ids that did are returned.
pub(crate) fn map_ports(
    ids: &[String],
    ports: usize,
    mut map_port: impl FnMut(usize, &str) -> bool,
) -> Vec<String> {
    ids.iter()
        .take(ports)
        .enumerate()
        .filter(|(port, id)| map_port(*port, id))
        .map(|(_, id)| id.clone())
        .collect()
}
