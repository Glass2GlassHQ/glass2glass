// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/text_overlay.rs"]
mod text_overlay;

use collect_sink::CollectSink;
use g2g_core::{MultiInputElement, PipelinePacket, MOST_FRAMES_BEFORE_A_RESTART};
use g2g_plugins::mux::InterleaveMux;
use text_overlay::{at, black_picture, rgba};

const FLUSH: Option<u64> = None;

fn picture(input: usize, index: usize) -> (usize, PipelinePacket) {
    (input, black_picture(at(index)))
}

fn flush(input: usize) -> (usize, PipelinePacket) {
    (input, PipelinePacket::Flush)
}

// the pts of each picture that leaves the funnel, in pictures
async fn sent(
    funnel: &mut InterleaveMux,
    packets: impl IntoIterator<Item = (usize, PipelinePacket)>,
) -> Vec<Option<u64>> {
    let mut sink = CollectSink::default();
    for (input, packet) in packets {
        funnel.process(input, packet, &mut sink).await.unwrap();
    }
    let packets = sink.packets.iter();
    packets
        .map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns / at(1)),
            PipelinePacket::Flush => FLUSH,
            other => panic!("{other:?}"),
        })
        .collect()
}

#[tokio::test]
async fn a_seek_sends_one_flush_and_no_frame_from_before_it() {
    for (before, after) in [(90, 0), (0, 90)] {
        let mut funnel = InterleaveMux::new(2, rgba());
        let packets = [
            picture(0, before),
            picture(0, before + 1),
            flush(0),
            picture(0, after),
            // from before the seek
            picture(1, before),
            flush(1),
            picture(1, after),
            (0, PipelinePacket::Eos),
        ];
        assert_eq!(
            sent(&mut funnel, packets).await,
            [FLUSH, Some(after as u64), Some(after as u64)]
        );
    }
}

#[tokio::test]
async fn an_input_that_flushes_alone_goes_on_beside_the_other() {
    let mut funnel = InterleaveMux::new(2, rgba());
    assert_eq!(sent(&mut funnel, [flush(0)]).await, [FLUSH]);
    let pictures = MOST_FRAMES_BEFORE_A_RESTART + 1;
    let both = (0..pictures).flat_map(|index| [picture(0, index), picture(1, index)]);
    let packets = both.chain([(0, PipelinePacket::Eos), (1, PipelinePacket::Eos)]);
    assert_eq!(sent(&mut funnel, packets).await.len(), 2 * pictures);
    assert_eq!(sent(&mut funnel, [flush(0)]).await, [FLUSH]);
}
