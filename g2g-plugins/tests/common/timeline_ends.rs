// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::{AsyncElement, Caps, PipelinePacket, Segment};

use crate::element_in_a_graph::sent_in_a_graph;

type SentFrame = (u64, Vec<u8>);

fn frames(packets: &[PipelinePacket]) -> Vec<SentFrame> {
    packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => {
                let bytes = frame.domain.as_system_slice().unwrap().to_vec();
                Some((frame.timing.pts_ns, bytes))
            }
            _ => None,
        })
        .collect()
}

async fn frames_of(
    element: impl AsyncElement,
    caps: &Caps,
    frames_in: impl Iterator<Item = PipelinePacket>,
) -> Vec<SentFrame> {
    let packets = frames_in.chain([PipelinePacket::Eos]).collect();
    frames(&sent_in_a_graph(element, caps, packets).await)
}

// compared without the bytes, which are too long to print
#[track_caller]
fn assert_same(sent: &[SentFrame], expected: &[SentFrame], what: &str) {
    let times = |frames: &[SentFrame]| -> Vec<(u64, usize)> {
        frames
            .iter()
            .map(|(pts_ns, bytes)| (*pts_ns, bytes.len()))
            .collect()
    };
    assert!(!expected.is_empty());
    assert_eq!(times(sent), times(expected), "{what}");
    assert!(sent == expected, "{what}: the contents differ");
}

// each pass of a loop comes out as it does when played alone, on its side of the `Segment`
pub(crate) async fn assert_ends_before_a_segment<E: AsyncElement>(
    new_element: impl Fn() -> E,
    caps: &Caps,
    input: impl Fn() -> Vec<PipelinePacket>,
) {
    let looped = Segment {
        base: 1,
        ..Segment::new()
    };
    let mut packets = input();
    packets.push(PipelinePacket::Segment(looped));
    packets.extend(input());
    packets.push(PipelinePacket::Eos);
    let sent = sent_in_a_graph(new_element(), caps, packets).await;
    let change = sent
        .iter()
        .position(|packet| matches!(packet, PipelinePacket::Segment(segment) if *segment == looped))
        .expect("the segment is passed on");
    let alone = frames_of(new_element(), caps, input().into_iter()).await;
    assert_same(&frames(&sent[..change]), &alone, "the first pass");
    assert_same(&frames(&sent[change..]), &alone, "the second pass");
}

// each of two inputs comes out as it does when played alone, on its side of the new caps
pub(crate) async fn assert_ends_before_new_caps<E: AsyncElement>(
    new_element: impl Fn() -> E,
    [first, second]: [(&Caps, &dyn Fn() -> Vec<PipelinePacket>); 2],
) {
    let mut packets = first.1();
    packets.push(PipelinePacket::CapsChanged(second.0.clone()));
    packets.extend(second.1());
    packets.push(PipelinePacket::Eos);
    let sent = sent_in_a_graph(new_element(), first.0, packets).await;
    let change = sent
        .iter()
        .rposition(|packet| matches!(packet, PipelinePacket::CapsChanged(_)))
        .expect("the new caps are passed on");
    let first_alone = frames_of(new_element(), first.0, first.1().into_iter()).await;
    let second_alone = frames_of(new_element(), second.0, second.1().into_iter()).await;
    assert_same(&frames(&sent[..change]), &first_alone, "the first input");
    assert_same(&frames(&sent[change..]), &second_alone, "the second input");
}

// the same caps again and a segment that only lowers its start change nothing that is sent
pub(crate) async fn assert_runs_on<E: AsyncElement>(
    new_element: impl Fn() -> E,
    caps: &Caps,
    input: impl Fn() -> Vec<PipelinePacket>,
) {
    let opening = PipelinePacket::Segment(Segment {
        start: 1,
        ..Segment::new()
    });
    let mut packets = input();
    let middle = packets.len() / 2;
    let repeated = [
        PipelinePacket::CapsChanged(caps.clone()),
        PipelinePacket::Segment(Segment::new()),
    ];
    packets.splice(middle..middle, repeated);
    packets.insert(0, opening);
    let sent = frames_of(new_element(), caps, packets.into_iter()).await;
    let undisturbed = frames_of(new_element(), caps, input().into_iter()).await;
    assert_same(&sent, &undisturbed, "the stream");
}
