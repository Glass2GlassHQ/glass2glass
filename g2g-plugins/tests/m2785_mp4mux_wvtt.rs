// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::fanout::MultiOutputSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, Caps, G2gError, MultiInputElement, MultiOutputElement, OutputSink, PushOutcome,
    TextFormat,
};
use g2g_plugins::mp4demuxn::{Mp4DemuxN, Mp4Port};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::subparse::SubParse;

const SRT: &str = "1\n\
00:00:01,000 --> 00:00:03,500\n\
Hello world\n\
\n\
2\n\
00:00:05,000 --> 00:00:06,000\n\
Second cue\n";

#[derive(Debug, Clone, PartialEq, Eq)]
struct Cue {
    text: String,
    pts_ns: u64,
    duration_ns: u64,
}

fn frame_text(frame: &Frame) -> Option<Cue> {
    let bytes = frame.domain.as_system_slice()?;
    Some(Cue {
        text: String::from_utf8_lossy(bytes).into_owned(),
        pts_ns: frame.timing.pts_ns,
        duration_ns: frame.timing.duration_ns,
    })
}

#[derive(Default)]
struct Collect {
    bytes: Vec<u8>,
    cues: Vec<Cue>,
}
impl OutputSink for Collect {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            if let Some(cue) = frame_text(&frame) {
                self.bytes.extend_from_slice(cue.text.as_bytes());
                self.cues.push(cue);
            }
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}
impl MultiOutputSink for Collect {
    fn poll_push_to(
        &mut self,
        cx: &mut core::task::Context<'_>,
        _port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.poll_push(cx, packet_slot)
    }
    fn port_count(&self) -> usize {
        1
    }
}

#[derive(Default)]
struct Bytes(Vec<u8>);
impl OutputSink for Bytes {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            self.0
                .extend_from_slice(frame.domain.as_system_slice().unwrap_or_default());
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn text_caps() -> Caps {
    Caps::Text {
        format: TextFormat::Utf8,
    }
}

fn data_frame(bytes: Vec<u8>, pts_ns: u64, duration_ns: u64) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        bytes,
        FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            duration_ns,
            ..FrameTiming::default()
        },
        0,
    ))
}

async fn parsed_cues() -> Vec<Cue> {
    let mut parse = SubParse::new();
    parse
        .configure_pipeline(&Caps::Text {
            format: TextFormat::Srt,
        })
        .unwrap();
    let mut sink = Collect::default();
    parse
        .process(data_frame(SRT.as_bytes().to_vec(), 0, 0), &mut sink)
        .await
        .unwrap();
    parse.process(PipelinePacket::Eos, &mut sink).await.unwrap();
    sink.cues
}

async fn mux_text(mut mux: Mp4MuxN, cues: &[Cue]) -> Vec<u8> {
    mux.configure_pipeline(0, &text_caps()).unwrap();
    let mut sink = Bytes::default();
    for cue in cues {
        mux.process(
            0,
            data_frame(cue.text.as_bytes().to_vec(), cue.pts_ns, cue.duration_ns),
            &mut sink,
        )
        .await
        .unwrap();
    }
    mux.process(0, PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    sink.0
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

async fn demuxed_cues(file: Vec<u8>) -> Vec<Cue> {
    let mut demux = Mp4DemuxN::new(Vec::from([Mp4Port {
        track_id: 1,
        caps: text_caps(),
    }]));
    let mut sink = Collect::default();
    demux
        .process(data_frame(file, 0, 0), &mut sink)
        .await
        .unwrap();
    demux.process(PipelinePacket::Eos, &mut sink).await.unwrap();
    sink.cues
}

#[tokio::test]
async fn overlapping_cues_do_not_move_the_later_ones() {
    const SECOND_NS: u64 = 1_000_000_000;
    let cues: Vec<Cue> = [
        ("one", 0, 5),
        ("two", 2, 6),
        ("three", 10, 12),
        ("four", 11, 13),
        ("five", 20, 21),
    ]
    .into_iter()
    .map(|(text, start_s, end_s)| Cue {
        text: text.into(),
        pts_ns: start_s * SECOND_NS,
        duration_ns: (end_s - start_s) * SECOND_NS,
    })
    .collect();
    let cut = [(0, 2), (2, 6), (10, 11), (11, 13), (20, 21)];
    // each cue leaves at once as a fragment, so the earlier one stays whole
    let sent_whole = [(0, 5), (5, 9), (10, 12), (12, 14), (20, 21)];
    for (mux, expected) in [
        (Mp4MuxN::new(1).with_cmaf(true), cut),
        (Mp4MuxN::new(1).with_fragmented(false), cut),
        (Mp4MuxN::new(1), sent_whole),
    ] {
        let written: Vec<(u64, u64)> = demuxed_cues(mux_text(mux, &cues).await)
            .await
            .into_iter()
            .filter(|cue| !cue.text.is_empty())
            .map(|cue| {
                let end_ns = cue.pts_ns + cue.duration_ns;
                (cue.pts_ns / SECOND_NS, end_ns / SECOND_NS)
            })
            .collect();
        assert_eq!(written, expected);
    }
}

#[tokio::test]
async fn a_cmaf_text_track_is_wvtt_and_round_trips_with_empty_gap_cues() {
    let cues = parsed_cues().await;
    let file = mux_text(Mp4MuxN::new(1).with_cmaf(true), &cues).await;
    assert!(contains(&file, b"cwvt"), "the CMAF WebVTT brand is listed");
    assert!(contains(&file, b"wvtt") && contains(&file, b"vttCWEBVTT"));
    assert!(!contains(&file, b"tx3g"), "CMAF allows no tx3g track");

    assert_eq!(
        demuxed_cues(file)
            .await
            .iter()
            .map(|cue| (cue.text.as_str(), cue.pts_ns, cue.duration_ns))
            .collect::<Vec<_>>(),
        Vec::from([
            ("", 0, 1_000_000_000),
            ("Hello world", 1_000_000_000, 2_500_000_000),
            ("", 3_500_000_000, 1_500_000_000),
            ("Second cue", 5_000_000_000, 1_000_000_000),
        ]),
        "vtte samples fill the lead-in and the gap between cues"
    );
}
