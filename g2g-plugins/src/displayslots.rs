// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;

use g2g_core::frame::FrameTiming;
use g2g_core::VideoCodec;

use crate::annexb::nal_units_any;
use crate::mpeg4videoparse::{shown_as, VopDisplay};
use crate::poc::AccessUnitPoc;
use crate::presentationorder::PresentationOrder;
use crate::video_pts_synth::{
    frames_to_measure_reorder, reorder_depth, sps_geometry, ReorderDepth,
};

#[derive(Debug)]
pub(crate) struct Placed<T> {
    pub(crate) pts_ns: u64,
    // `None` for a picture that decodes ahead of the first slot
    pub(crate) dts_ns: Option<u64>,
    pub(crate) item: T,
}

#[derive(Debug)]
struct HeldPicture<T> {
    pts_ns: Option<u64>,
    item: T,
}

#[derive(Debug)]
struct OrderCounted {
    codec: VideoCodec,
    counts: AccessUnitPoc,
    latest_count: i32,
    order: PresentationOrder<usize>,
}

impl OrderCounted {
    fn push(&mut self, access_unit: &[u8], index: usize) -> Vec<usize> {
        let nals: Vec<&[u8]> = nal_units_any(access_unit).collect();
        if let Some(params) = sps_geometry(self.codec, &nals).and_then(|sps| sps.poc) {
            self.counts.set_sps(params);
        }
        if let Some(count) = self.counts.push_access_unit(self.codec, access_unit) {
            self.latest_count = count;
        }
        let place = FrameTiming {
            pts_ns: place_of_order_count(self.latest_count),
            ..FrameTiming::default()
        };
        self.order.push(access_unit, &place, index)
    }
}

#[derive(Debug)]
enum DisplayOrder {
    OrderCount(Box<OrderCounted>),
    Vops {
        // a reference VOP is shown when the next one arrives
        waiting_reference: Option<usize>,
        packed: bool,
    },
}

impl DisplayOrder {
    // the pictures now due, by their place in decode order
    fn push(&mut self, access_unit: &[u8], index: usize) -> Vec<usize> {
        match self {
            Self::OrderCount(counted) => counted.push(access_unit, index),
            Self::Vops {
                waiting_reference,
                packed,
            } => {
                let display = shown_as(access_unit);
                *packed |= display == VopDisplay::PackedWithBFrame;
                if *packed {
                    return waiting_reference
                        .take()
                        .into_iter()
                        .chain([index])
                        .collect();
                }
                match display {
                    VopDisplay::BeforeWaitingReference => Vec::from([index]),
                    _ => waiting_reference.replace(index).into_iter().collect(),
                }
            }
        }
    }

    fn flush(&mut self) -> Vec<usize> {
        match self {
            Self::OrderCount(counted) => counted.order.flush(),
            Self::Vops {
                waiting_reference, ..
            } => waiting_reference.take().into_iter().collect(),
        }
    }
}

// `PresentationOrder` shows a picture at once when it is a frame period after the last one, and one count is further apart than any period
fn place_of_order_count(count: i32) -> u64 {
    const COUNT_SHIFT: u32 = 32;
    ((i64::from(count) - i64::from(i32::MIN)) as u64) << COUNT_SHIFT
}

// Places the pictures of a container that stores only a time slot per picture in decode order: the picture shown n-th takes the n-th slot, as gst's decoders do.
#[derive(Debug)]
pub(crate) struct DisplaySlots<T> {
    codec: VideoCodec,
    order: DisplayOrder,
    // the slots from picture `first_slot` on
    slots_ns: VecDeque<u64>,
    first_slot: usize,
    held: VecDeque<HeldPicture<T>>,
    decoded: usize,
    shown: usize,
    released: usize,
    // the most places a picture is shown ahead of its place in decode order
    reorder_frames: usize,
    // the first picture is held until this many follow it
    frames_to_measure: usize,
    latest_dts_ns: u64,
}

impl<T> DisplaySlots<T> {
    // `None` for a codec whose display order is not read
    pub(crate) fn new(codec: VideoCodec) -> Option<Self> {
        const MOST_REORDERED_VOPS: u64 = 1;
        let (order, frames_to_measure) = match codec {
            VideoCodec::H264 => (
                DisplayOrder::OrderCount(Box::new(OrderCounted {
                    codec,
                    counts: AccessUnitPoc::default(),
                    latest_count: 0,
                    order: PresentationOrder::new(codec),
                })),
                0,
            ),
            VideoCodec::Mpeg4Part2 => (
                DisplayOrder::Vops {
                    waiting_reference: None,
                    packed: false,
                },
                frames_to_measure_reorder(MOST_REORDERED_VOPS) as usize,
            ),
            _ => return None,
        };
        Some(Self {
            codec,
            order,
            slots_ns: VecDeque::new(),
            first_slot: 0,
            held: VecDeque::new(),
            decoded: 0,
            shown: 0,
            released: 0,
            reorder_frames: 0,
            frames_to_measure,
            latest_dts_ns: 0,
        })
    }

    pub(crate) fn push(
        &mut self,
        item: T,
        slot_ns: u64,
        access_unit_of: impl Fn(&T) -> &[u8],
    ) -> Vec<Placed<T>> {
        let access_unit = access_unit_of(&item);
        self.read_reorder_depth(access_unit);
        let due = self.order.push(access_unit, self.decoded);
        self.decoded += 1;
        self.slots_ns.push_back(slot_ns);
        self.held.push_back(HeldPicture { pts_ns: None, item });
        for shown in due {
            self.show(shown);
        }
        if self.decoded <= self.frames_to_measure {
            return Vec::new();
        }
        self.release()
    }

    // the end of the stream
    pub(crate) fn finish(&mut self) -> Vec<Placed<T>> {
        for shown in self.order.flush() {
            self.show(shown);
        }
        self.release()
    }

    fn read_reorder_depth(&mut self, access_unit: &[u8]) {
        let nals: Vec<&[u8]> = nal_units_any(access_unit).collect();
        match reorder_depth(self.codec, &nals) {
            Some(ReorderDepth::Declared(frames)) => {
                self.reorder_frames = self.reorder_frames.max(usize::from(frames));
            }
            Some(ReorderDepth::AtMost(frames)) if frames > 0 => {
                self.frames_to_measure = frames_to_measure_reorder(u64::from(frames)) as usize;
            }
            _ => {}
        }
    }

    fn show(&mut self, index: usize) {
        self.held[index - self.released].pts_ns = Some(self.slot_ns(self.shown));
        self.reorder_frames = self.reorder_frames.max(index.saturating_sub(self.shown));
        self.shown += 1;
    }

    fn slot_ns(&self, index: usize) -> u64 {
        self.slots_ns[index - self.first_slot]
    }

    fn release(&mut self) -> Vec<Placed<T>> {
        let mut placed = Vec::new();
        while let Some(pts_ns) = self.held.front().and_then(|held| held.pts_ns) {
            let HeldPicture { item, .. } = self.held.pop_front().expect("the front was read");
            let decode_slot = self.released.checked_sub(self.reorder_frames);
            let dts_ns = decode_slot
                .filter(|slot| *slot >= self.first_slot)
                .map(|slot| self.slot_ns(slot).max(self.latest_dts_ns))
                .filter(|dts_ns| *dts_ns <= pts_ns);
            self.latest_dts_ns = dts_ns.unwrap_or(self.latest_dts_ns);
            self.released += 1;
            placed.push(Placed {
                pts_ns,
                dts_ns,
                item,
            });
        }
        // H.264 caps the reorder depth at 16 frames, each up to two pictures
        const MOST_REORDERED: usize = 32;
        while self.first_slot + MOST_REORDERED < self.released {
            self.slots_ns.pop_front();
            self.first_slot += 1;
        }
        placed
    }
}
