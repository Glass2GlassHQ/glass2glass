// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

use g2g_core::fanout::MultiOutputSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, Caps, G2gError, MultiInputElement, MultiOutputElement, OutputSink, PropValue,
    PushOutcome, TextFormat,
};
use g2g_plugins::mp4demuxn::{Mp4DemuxN, Mp4Port};
use g2g_plugins::mp4muxn::Mp4MuxN;
use g2g_plugins::subparse::{parse_ttml, SubParse};
use g2g_plugins::ttmlenc::TtmlEnc;

const SRT: &str = "1\n\
00:00:01,000 --> 00:00:03,500\n\
Fish & chips\n\
\n\
2\n\
00:00:05,000 --> 00:00:06,000\n\
Second\n\
line\n";

#[derive(Debug, Clone, PartialEq, Eq)]
struct TimedText {
    text: String,
    pts_ns: u64,
    duration_ns: u64,
}

#[derive(Default)]
struct Collect {
    bytes: Vec<u8>,
    texts: Vec<TimedText>,
}
impl OutputSink for Collect {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            if let Some(bytes) = frame.domain.as_system_slice() {
                self.bytes.extend_from_slice(bytes);
                self.texts.push(TimedText {
                    text: String::from_utf8_lossy(bytes).into_owned(),
                    pts_ns: frame.timing.pts_ns,
                    duration_ns: frame.timing.duration_ns,
                });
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

fn text_caps(format: TextFormat) -> Caps {
    Caps::Text { format }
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

async fn run<E: AsyncElement>(element: &mut E, inputs: Vec<TimedText>) -> Vec<TimedText> {
    let mut sink = Collect::default();
    for input in inputs {
        let frame = data_frame(input.text.into_bytes(), input.pts_ns, input.duration_ns);
        element.process(frame, &mut sink).await.unwrap();
    }
    element
        .process(PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    sink.texts
}

async fn ttml_documents() -> Vec<TimedText> {
    let mut parse = SubParse::new();
    parse
        .configure_pipeline(&text_caps(TextFormat::Srt))
        .unwrap();
    let srt = TimedText {
        text: String::from(SRT),
        pts_ns: 0,
        duration_ns: 0,
    };
    let cues = run(&mut parse, Vec::from([srt])).await;
    let mut encoder = TtmlEnc::new();
    encoder
        .configure_pipeline(&text_caps(TextFormat::Utf8))
        .unwrap();
    run(&mut encoder, cues).await
}

async fn mux(muxer: Mp4MuxN, documents: &[TimedText]) -> Vec<u8> {
    let mut muxer = muxer;
    muxer
        .configure_pipeline(0, &text_caps(TextFormat::Ttml))
        .unwrap();
    let mut sink = Collect::default();
    for document in documents {
        muxer
            .process(
                0,
                data_frame(
                    document.text.clone().into_bytes(),
                    document.pts_ns,
                    document.duration_ns,
                ),
                &mut sink,
            )
            .await
            .unwrap();
    }
    muxer
        .process(0, PipelinePacket::Eos, &mut sink)
        .await
        .unwrap();
    sink.bytes
}

async fn demux(file: Vec<u8>) -> Vec<TimedText> {
    let mut demux = Mp4DemuxN::new(Vec::from([Mp4Port {
        track_id: 1,
        caps: text_caps(TextFormat::Ttml),
    }]));
    let mut sink = Collect::default();
    demux
        .process(data_frame(file, 0, 0), &mut sink)
        .await
        .unwrap();
    demux.process(PipelinePacket::Eos, &mut sink).await.unwrap();
    sink.texts
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

#[derive(Debug, PartialEq, Eq)]
struct Sample {
    pts_ns: u64,
    duration_ns: u64,
    // (text, begin, end) of each paragraph in the sample's document
    cues: Vec<(String, u64, u64)>,
}

fn sample_cues(samples: &[TimedText]) -> Vec<Sample> {
    samples
        .iter()
        .map(|sample| Sample {
            pts_ns: sample.pts_ns,
            duration_ns: sample.duration_ns,
            cues: parse_ttml(&sample.text)
                .into_iter()
                .map(|cue| (cue.text, cue.start_ns, cue.end_ns))
                .collect(),
        })
        .collect()
}

fn expected_samples() -> Vec<Sample> {
    let sample = |pts_ns: u64, duration_ns: u64, text: Option<&str>| Sample {
        pts_ns,
        duration_ns,
        cues: text
            .map(|text| (String::from(text), pts_ns, pts_ns + duration_ns))
            .into_iter()
            .collect(),
    };
    Vec::from([
        sample(0, 1_000_000_000, None),
        sample(1_000_000_000, 2_500_000_000, Some("Fish & chips")),
        sample(3_500_000_000, 1_500_000_000, None),
        sample(5_000_000_000, 1_000_000_000, Some("Second\nline")),
    ])
}

#[tokio::test]
async fn ttmlenc_writes_one_imsc1_document_per_cue() {
    let documents = ttml_documents().await;
    assert_eq!(documents.len(), 2);
    for document in &documents {
        assert!(document.text.starts_with("<?xml"));
        assert!(document
            .text
            .contains("ttp:profile=\"http://www.w3.org/ns/ttml/profile/imsc1/text\""));
        assert_eq!(document.text.matches("<tt ").count(), 1);
    }
    assert_eq!(
        sample_cues(&documents)[1].cues,
        expected_samples()[3].cues,
        "a two-line cue is one paragraph with a line break"
    );
}

#[tokio::test]
async fn stpp_samples_cover_the_track_with_empty_documents_between_cues() {
    let documents = ttml_documents().await;
    for muxer in [Mp4MuxN::new(1), Mp4MuxN::new(1).with_fragmented(false)] {
        let file = mux(muxer, &documents).await;
        assert!(contains(&file, b"stpp") && contains(&file, b"sthd"));
        assert!(contains(&file, b"subt"), "ISO/IEC 14496-30 TTML handler");
        assert!(contains(&file, b"application/ttml+xml;codecs=im1t"));
        assert_eq!(sample_cues(&demux(file).await), expected_samples());
    }
}

#[tokio::test]
async fn a_cmaf_ttml_track_lists_the_imsc1_text_brand() {
    let documents = ttml_documents().await;
    let file = mux(Mp4MuxN::new(1).with_cmaf(true), &documents).await;
    assert!(contains(&file, b"im1t"));
    assert!(!contains(&file, b"cwvt") && !contains(&file, b"wvtt"));
    assert_eq!(sample_cues(&demux(file).await), expected_samples());
}

#[tokio::test]
async fn the_timestamp_property_shifts_the_written_paragraph() {
    let mut encoder = TtmlEnc::new();
    encoder
        .set_property("timestamp", PropValue::Int(500_000_000))
        .unwrap();
    encoder
        .configure_pipeline(&text_caps(TextFormat::Utf8))
        .unwrap();
    let cue = TimedText {
        text: String::from("Shifted"),
        pts_ns: 1_000_000_000,
        duration_ns: 1_000_000_000,
    };
    let documents = run(&mut encoder, Vec::from([cue])).await;
    let cues = &sample_cues(&documents)[0].cues;
    assert_eq!(
        cues,
        &Vec::from([(String::from("Shifted"), 1_500_000_000, 2_500_000_000)])
    );
}
