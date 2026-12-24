// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::runtime::StreamSelectController;
use g2g_core::{BusHandle, BusMessage, Frame, FrameTiming, Stream, StreamCollection};

pub(crate) fn config_frame(blob: Vec<u8>, pts_ns: u64, seq: u64) -> Frame {
    Frame::from_system_bytes(
        blob,
        FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            ..FrameTiming::default()
        },
        seq,
    )
}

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

pub(crate) fn take_selection(
    select: Option<&StreamSelectController>,
    streams_known: bool,
) -> Option<Vec<String>> {
    select.filter(|_| streams_known)?.take_pending()
}

pub(crate) fn confirm_selection(bus: Option<&BusHandle>, ids: Vec<String>) {
    if let Some(bus) = bus.filter(|_| !ids.is_empty()) {
        bus.try_post(BusMessage::StreamsSelected { ids });
    }
}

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
