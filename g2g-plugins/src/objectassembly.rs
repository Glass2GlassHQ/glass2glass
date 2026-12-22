// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::ops::Range;

use crate::fetch::MAX_SEGMENT_BYTES;
use crate::route::AlcPacket;

// a file transfer whose packets stop arriving is dropped once this many newer ones start
const MAX_OBJECTS_IN_FLIGHT: usize = 16;

#[derive(Debug)]
struct PartialObject {
    tsi: u32,
    toi: u32,
    transfer_length: Option<usize>,
    bytes: Vec<u8>,
    // received byte ranges, sorted and merged
    received: Vec<(usize, usize)>,
}

impl PartialObject {
    fn add(&mut self, start: usize, payload: &[u8]) {
        let end = start + payload.len();
        if self.bytes.len() < end {
            self.bytes.resize(end, 0);
        }
        self.bytes[start..end].copy_from_slice(payload);
        self.received.push((start, end));
        self.received.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.received.len());
        for &(start, end) in &self.received {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        self.received = merged;
    }

    fn complete(&self) -> bool {
        self.transfer_length
            .is_some_and(|length| self.received.as_slice() == [(0, length)])
    }

    // the bytes from the start of the object up to its first gap
    fn leading_bytes(&self) -> &[u8] {
        match self.received.first() {
            Some(&(0, end)) => &self.bytes[..end],
            _ => &[],
        }
    }

    fn reserved_len(&self) -> usize {
        self.transfer_length.unwrap_or(0).max(self.bytes.len())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Assembled {
    Partly,
    Whole(Vec<u8>),
}

// the LCT objects whose packets are still arriving
#[derive(Debug, Default)]
pub(crate) struct ObjectAssembly {
    // the one a packet last arrived for is at the back
    objects: VecDeque<PartialObject>,
}

impl ObjectAssembly {
    fn object_for(&mut self, packet: &AlcPacket) -> Option<&mut PartialObject> {
        let within_cap = |length: u64| {
            usize::try_from(length)
                .ok()
                .filter(|&length| length <= MAX_SEGMENT_BYTES)
        };
        let end = within_cap(u64::from(packet.start_offset) + packet.payload.len() as u64)?;
        let transfer_length = match packet.transfer_length {
            Some(length) => Some(within_cap(length)?),
            None => None,
        };
        if transfer_length.is_some_and(|length| end > length) {
            return None;
        }
        let found = self
            .objects
            .iter()
            .position(|object| object.tsi == packet.tsi && object.toi == packet.toi);
        let past_known_length = found
            .and_then(|index| self.objects[index].transfer_length)
            .is_some_and(|length| transfer_length.is_none() && end > length);
        if past_known_length {
            return None;
        }
        let known = found.and_then(|index| self.objects.remove(index));
        // a sender reusing a TOI for a file of another length restarts it
        let same_file = known.filter(|object| match (object.transfer_length, transfer_length) {
            (Some(known), Some(length)) => known == length,
            (None, Some(length)) => object.bytes.len() <= length,
            (_, None) => true,
        });
        let mut object = same_file.unwrap_or_else(|| PartialObject {
            tsi: packet.tsi,
            toi: packet.toi,
            transfer_length: None,
            bytes: Vec::new(),
            received: Vec::new(),
        });
        object.transfer_length = object.transfer_length.or(transfer_length);
        self.make_room(object.reserved_len().max(end));
        // the object that packets still arrive for is the last one dropped
        self.objects.push_back(object);
        self.objects.back_mut()
    }

    fn make_room(&mut self, length: usize) {
        let mut buffered: usize = self.objects.iter().map(PartialObject::reserved_len).sum();
        while self.objects.len() >= MAX_OBJECTS_IN_FLIGHT
            || buffered.saturating_add(length) > MAX_SEGMENT_BYTES
        {
            let Some(oldest) = self.objects.pop_front() else {
                break;
            };
            buffered -= oldest.reserved_len();
        }
    }

    // `None` for a packet that does not fit its object
    pub(crate) fn add(&mut self, packet: &AlcPacket) -> Option<Assembled> {
        let object = self.object_for(packet)?;
        object.add(packet.start_offset as usize, packet.payload);
        if !object.complete() {
            return Some(Assembled::Partly);
        }
        self.objects
            .pop_back()
            .map(|object| Assembled::Whole(object.bytes))
    }

    pub(crate) fn leading_bytes(&self, tsi: u32, toi: u32) -> &[u8] {
        self.objects
            .iter()
            .find(|object| object.tsi == tsi && object.toi == toi)
            .map_or(&[], PartialObject::leading_bytes)
    }

    // the byte ranges of an object of this length that no packet has brought
    pub(crate) fn missing(&self, tsi: u32, toi: u32, length: usize) -> Vec<Range<usize>> {
        let received = self
            .objects
            .iter()
            .find(|object| object.tsi == tsi && object.toi == toi)
            .map_or(&[][..], |object| &object.received);
        let starts = received.iter().map(|(start, _)| *start).chain([length]);
        let ends = [0].into_iter().chain(received.iter().map(|(_, end)| *end));
        ends.zip(starts)
            .map(|(end, start)| end..start)
            .filter(|gap| !gap.is_empty())
            .collect()
    }

    pub(crate) fn discard(&mut self, tsi: u32, toi: u32) {
        self.objects
            .retain(|object| object.tsi != tsi || object.toi != toi);
    }

    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> usize {
        self.objects.len()
    }
}
