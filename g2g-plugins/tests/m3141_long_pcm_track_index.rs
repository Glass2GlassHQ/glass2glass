// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/audio_mp4.rs"]
mod audio_mp4;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll};

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{block_on, SeekController};
use g2g_core::{G2gError, MultiOutputElement, MultiOutputSink, PushOutcome};
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};

use audio_mp4::{moov_first_quicktime_pcm_mov, sound_entry, CHANNELS, SAMPLE_RATE};

struct LargestAllocation;

static LARGEST: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to the system allocator with the layout it was given.
unsafe impl GlobalAlloc for LargestAllocation {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, allocated: *mut u8, layout: Layout) {
        // SAFETY: `allocated` came from `alloc` above with this layout.
        unsafe { System.dealloc(allocated, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: LargestAllocation = LargestAllocation;

const FRAME_BYTES: usize = CHANNELS as usize * 2;
const OPENING_FRAMES: usize = SAMPLE_RATE as usize / 10;
const TRACK_SECONDS: u32 = 2 * 3600;
// one PCM frame for each stsz sample, so any table per sample is larger than this
const MOST_BYTES: usize = 1 << 20;

fn put_be32(file: &mut [u8], kind: &[u8; 4], at: usize, value: u32) {
    let box_at = file.windows(4).position(|window| window == kind).unwrap();
    file[box_at + at..box_at + at + 4].copy_from_slice(&value.to_be_bytes());
}

// ffmpeg's layout, a chunk of a tenth of a second and one with the rest of two hours
fn two_hour_head() -> Vec<u8> {
    let entry = sound_entry(b"sowt", 16);
    let opening = vec![7u8; OPENING_FRAMES * FRAME_BYTES];
    let chunks = [opening, vec![0u8; FRAME_BYTES]];
    let mut file = moov_first_quicktime_pcm_mov(&entry, &chunks, FRAME_BYTES);
    let frames = TRACK_SECONDS * SAMPLE_RATE;
    put_be32(&mut file, b"stsz", 12, frames);
    put_be32(&mut file, b"stts", 12, frames);
    // the second stsc entry's samples per chunk
    put_be32(&mut file, b"stsc", 28, frames - OPENING_FRAMES as u32);
    file
}

#[derive(Default)]
struct Timings(Vec<FrameTiming>);

impl MultiOutputSink for Timings {
    fn port_count(&self) -> usize {
        1
    }

    fn poll_push_to(
        &mut self,
        _cx: &mut Context<'_>,
        _port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            self.0.push(frame.timing);
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

#[test]
fn a_two_hour_pcm_track_is_indexed_by_chunk() {
    let head = two_hour_head();
    let stream = forwardable_streams(&head).remove(0);
    let mut demux = Mp4DemuxN::new(vec![Mp4Port {
        track_id: stream.track_id,
        caps: stream.caps,
    }]);
    let upstream = SeekController::new();
    upstream.set_stream_len(u64::from(TRACK_SECONDS * SAMPLE_RATE) * FRAME_BYTES as u64);
    MultiOutputElement::set_seek(&mut demux, SeekController::new(), upstream);

    let mut out = Timings::default();
    let packet =
        PipelinePacket::DataFrame(Frame::from_system_bytes(head, FrameTiming::default(), 0));
    LARGEST.store(0, Ordering::Relaxed);
    block_on(demux.process(packet, &mut out)).unwrap();
    let largest = LARGEST.load(Ordering::Relaxed);
    assert!(largest <= MOST_BYTES, "{largest} bytes in one allocation");

    let timings: Vec<(u64, u64)> = out
        .0
        .iter()
        .map(|timing| (timing.pts_ns, timing.duration_ns))
        .collect();
    assert_eq!(timings, [(0, 100_000_000)]);
}
