// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;

use collect_sink::{feed_in_chunks, CollectSink};
use g2g_core::caps::St2038Alignment;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::meta::CaptionMeta;
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, ClosedCaptionFormat, Dim, MultiInputElement, PropValue,
    Rate, RawVideoFormat, Segment, TextFormat, VideoCodec,
};
use g2g_plugins::cccombiner::CcCombiner;
use g2g_plugins::ccinsert::CcInsert;
use g2g_plugins::cea::{extract_cc_data, Cea608, Cea708};
use g2g_plugins::cea608mux::Cea608Mux;
use g2g_plugins::codecccextractor::H264CcExtractor;
use g2g_plugins::h264parse::H264Parse;
use g2g_plugins::st2038::{parse_st2038, write_st2038};
use g2g_plugins::st2038ancmux::St2038AncMux;
use g2g_plugins::st2038combiner::St2038Combiner;
use g2g_plugins::st291::{AncPacket, AncillaryMeta};
use g2g_plugins::tsdemux::TsDemux;
use g2g_plugins::typefind::elementary_video_caps;

const SECOND_NS: u64 = 1_000_000_000;
const FRAME_NS: u64 = SECOND_NS / 25;
const BEFORE_SEEK_NS: u64 = 60 * SECOND_NS;
const AFTER_SEEK_NS: u64 = 10 * SECOND_NS;

fn frame(pts_ns: u64, duration_ns: u64, bytes: &[u8]) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        duration_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes.to_vec(), timing, 0))
}

async fn feed(
    element: &mut impl MultiInputElement,
    steps: impl IntoIterator<Item = (usize, PipelinePacket)>,
) -> Vec<PipelinePacket> {
    let mut sink = CollectSink::default();
    for (input, packet) in steps {
        element.process(input, packet, &mut sink).await.unwrap();
    }
    sink.packets
}

fn frames(packets: &[PipelinePacket]) -> impl Iterator<Item = &Frame> {
    packets.iter().filter_map(|packet| match packet {
        PipelinePacket::DataFrame(frame) => Some(frame),
        _ => None,
    })
}

fn flushes(packets: &[PipelinePacket]) -> usize {
    let is_flush = |packet: &&PipelinePacket| matches!(packet, PipelinePacket::Flush);
    packets.iter().filter(is_flush).count()
}

fn payloads(packets: &[PipelinePacket]) -> Vec<(u64, Vec<u8>)> {
    frames(packets)
        .map(|frame| {
            let bytes = frame.domain.as_system_slice().unwrap();
            (frame.timing.pts_ns, bytes.to_vec())
        })
        .collect()
}

fn pictures(start_ns: u64, count: u64) -> impl Iterator<Item = (usize, PipelinePacket)> {
    const IDR_SLICE: [u8; 8] = [0, 0, 0, 1, 0x65, 0x88, 0x84, 0];
    (0..count).map(move |index| {
        let picture = frame(start_ns + index * FRAME_NS, FRAME_NS, &IDR_SLICE);
        (CcInsert::VIDEO, picture)
    })
}

fn configured(mut inserter: CcInsert) -> CcInsert {
    inserter
        .configure_pipeline(CcInsert::VIDEO, &elementary_video_caps(VideoCodec::H264))
        .unwrap();
    let text = Caps::Text {
        format: TextFormat::Utf8,
    };
    inserter.configure_pipeline(CcInsert::CUE, &text).unwrap();
    inserter
}

// what a television that sees every picture shows, as the index of the pictures and the text
fn shown_cea608(packets: &[PipelinePacket]) -> Vec<(u64, u64, String)> {
    let mut decoder = Cea608::new();
    let mut last = 0;
    for (index, picture) in (0..).zip(frames(packets)) {
        for triple in extract_cc_data(picture.domain.as_system_slice().unwrap(), VideoCodec::H264) {
            decoder.push_pair(triple.b0, triple.b1, index);
        }
        last = index;
    }
    decoder.flush(last + 1);
    let cues = decoder.take_cues().into_iter();
    cues.map(|cue| (cue.start_ns, cue.end_ns, cue.text))
        .collect()
}

fn cue(start_ns: u64, duration_ns: u64, text: &str) -> (usize, PipelinePacket) {
    (CcInsert::CUE, frame(start_ns, duration_ns, text.as_bytes()))
}

#[tokio::test]
async fn ccinsert_drops_the_rest_of_a_caption_at_a_seek() {
    let half_sent = 6;
    for cue_pad_first in [false, true] {
        let mut steps = vec![cue(BEFORE_SEEK_NS, 4 * SECOND_NS, "FROM BEFORE THE SEEK")];
        steps.extend(pictures(BEFORE_SEEK_NS, half_sent));
        let new_cue = cue(AFTER_SEEK_NS, SECOND_NS, "NEW");
        let flush = |input| (input, PipelinePacket::Flush);
        if cue_pad_first {
            steps.extend([flush(CcInsert::CUE), new_cue, flush(CcInsert::VIDEO)]);
        } else {
            steps.extend([flush(CcInsert::VIDEO), flush(CcInsert::CUE), new_cue]);
        }
        steps.extend(pictures(AFTER_SEEK_NS, 60));
        steps.push((CcInsert::VIDEO, PipelinePacket::Eos));
        let sent = feed(&mut configured(CcInsert::new()), steps).await;
        let shown = shown_cea608(&sent);
        let texts: Vec<&str> = shown.iter().map(|(_, _, text)| text.as_str()).collect();
        assert_eq!(texts, ["NEW"], "cue pad first: {cue_pad_first}");
    }
}

#[tokio::test]
async fn ccinsert_erases_the_caption_on_screen_at_a_seek() {
    let before = 30;
    let mut steps = vec![cue(BEFORE_SEEK_NS, 4 * SECOND_NS, "OLD")];
    steps.extend(pictures(BEFORE_SEEK_NS, before));
    steps.push((CcInsert::VIDEO, PipelinePacket::Flush));
    steps.push((CcInsert::CUE, PipelinePacket::Flush));
    steps.extend(pictures(AFTER_SEEK_NS, 30));
    steps.push((CcInsert::VIDEO, PipelinePacket::Eos));

    let sent = feed(&mut configured(CcInsert::new()), steps.split_off(0)).await;
    let shown = shown_cea608(&sent);
    let [(_, erased_at, text)] = &shown[..] else {
        panic!("{shown:?}");
    };
    // the picture held at the seek is dropped by it
    assert_eq!((text.as_str(), *erased_at), ("OLD", before));
}

#[tokio::test]
async fn ccinsert_erases_a_cea708_caption_at_a_seek() {
    let before = 60;
    let mut steps = vec![cue(BEFORE_SEEK_NS, 4 * SECOND_NS, "OLD")];
    steps.extend(pictures(BEFORE_SEEK_NS, before));
    steps.push((CcInsert::VIDEO, PipelinePacket::Flush));
    steps.push((CcInsert::CUE, PipelinePacket::Flush));
    steps.extend(pictures(AFTER_SEEK_NS, 30));
    steps.push((CcInsert::VIDEO, PipelinePacket::Eos));
    let sent = feed(&mut configured(CcInsert::cea708(1)), steps).await;
    let mut decoder = Cea708::new();
    for (index, picture) in (0..).zip(frames(&sent)) {
        for triple in extract_cc_data(picture.domain.as_system_slice().unwrap(), VideoCodec::H264) {
            decoder.push_triple(triple.cc_type, triple.b0, triple.b1, index);
        }
    }
    let cues = decoder.take_cues();
    assert_eq!(cues.len(), 1, "erased before the end");
    assert_eq!((cues[0].text.as_str(), cues[0].end_ns), ("OLD", before));
}

// one frame a period on each input, `letters` naming the input
fn two_streams(
    start_ns: u64,
    payload: impl Fn(usize, u64) -> Vec<u8>,
) -> [Vec<(usize, PipelinePacket)>; 2] {
    [0, 1].map(|input| {
        (0..5)
            .map(|index| {
                let pts_ns = start_ns + index * FRAME_NS;
                (input, frame(pts_ns, FRAME_NS, &payload(input, index)))
            })
            .collect()
    })
}

// the output after a seek has to be that of a muxer that starts at the target, whichever input is flushed first
async fn compare_seek_with_a_fresh_start<M: MultiInputElement>(
    new_mux: impl Fn() -> M,
    payload: impl Fn(usize, u64) -> Vec<u8>,
) {
    let ends = || [0, 1].map(|input| (input, PipelinePacket::Eos));
    let [first, second] = two_streams(AFTER_SEEK_NS, &payload);
    let fresh = feed(
        &mut new_mux(),
        first.into_iter().chain(second).chain(ends()),
    )
    .await;
    assert!(!payloads(&fresh).is_empty());

    for first_flushed in [0, 1] {
        let last_flushed = 1 - first_flushed;
        let mut mux = new_mux();
        let [mut old_first, old_second] = two_streams(BEFORE_SEEK_NS, &payload);
        // input 1 has a frame that input 0 has not reached yet
        old_first.truncate(3);
        let stale = frame(
            BEFORE_SEEK_NS + SECOND_NS,
            FRAME_NS,
            &payload(last_flushed, 9),
        );
        let before = old_first.into_iter().chain(old_second);
        feed(&mut mux, before).await;

        let mut streams = two_streams(AFTER_SEEK_NS, &payload);
        let last_stream = streams[last_flushed].split_off(0);
        let first_stream = streams[first_flushed].split_off(0);
        let mut steps = vec![(first_flushed, PipelinePacket::Flush)];
        steps.push((last_flushed, stale));
        if first_flushed == 1 {
            // input 1's new frames are in before input 0's flush
            steps.extend(first_stream);
            steps.push((last_flushed, PipelinePacket::Flush));
            steps.extend(last_stream);
        } else {
            steps.push((last_flushed, PipelinePacket::Flush));
            steps.extend(first_stream);
            steps.extend(last_stream);
        }
        steps.extend(ends());
        let sent = feed(&mut mux, steps).await;
        assert_eq!(flushes(&sent), 1);
        let flush = sent
            .iter()
            .position(|packet| matches!(packet, PipelinePacket::Flush))
            .unwrap();
        assert_eq!(
            payloads(&sent[flush..]),
            payloads(&fresh),
            "input {first_flushed} flushed first"
        );
    }
}

fn looped(input: usize, base: u64) -> (usize, PipelinePacket) {
    let segment = Segment {
        base,
        ..Segment::new()
    };
    (input, PipelinePacket::Segment(segment))
}

#[tokio::test]
async fn ccinsert_ends_a_caption_where_the_video_loops() {
    let pictures_per_pass: u64 = 40;
    let pass_ns = pictures_per_pass * FRAME_NS;
    let half_sent_ns = pass_ns - 6 * FRAME_NS;
    let mut steps = vec![looped(CcInsert::VIDEO, 0)];
    for (pass, text) in [(0, "FIRST"), (1, "SECOND")] {
        if pass > 0 {
            steps.push(looped(CcInsert::VIDEO, pass * pass_ns));
        }
        steps.push(cue(0, 20 * FRAME_NS, text));
        steps.extend(pictures(0, 30));
        steps.push(cue(
            half_sent_ns,
            6 * FRAME_NS,
            "TOO LATE TO BE SHOWN IN TIME",
        ));
        steps.extend(pictures(30 * FRAME_NS, 10));
    }
    steps.push((CcInsert::VIDEO, PipelinePacket::Eos));
    let sent = feed(&mut configured(CcInsert::new()), steps).await;
    let shown = shown_cea608(&sent);
    let texts: Vec<&str> = shown.iter().map(|(_, _, text)| text.as_str()).collect();
    assert_eq!(texts, ["FIRST", "SECOND"]);
}

fn cea608_mux(start: &str) -> Cea608Mux {
    let mut mux = Cea608Mux::new(2);
    mux.set_property("framerate", PropValue::Fraction(25, 1))
        .unwrap();
    mux.set_property("start-time-selection", PropValue::Str(start.into()))
        .unwrap();
    mux
}

#[tokio::test]
async fn cea608mux_sends_both_fields_after_a_seek() {
    let pair = |input, index| {
        let base = if input == 0 { b'A' } else { b'1' };
        vec![base + index as u8, base + index as u8]
    };
    compare_seek_with_a_fresh_start(|| cea608_mux("first"), pair).await;
    compare_seek_with_a_fresh_start(|| cea608_mux("zero"), pair).await;
}

// a source that loops alone next to one that plays on
#[tokio::test]
async fn cea608mux_goes_on_when_one_input_loops_alone() {
    const PAIRS: u64 = 80;
    let pair = |input: usize, index: u64| {
        let bytes = [b'A' + (index % 26) as u8; 2];
        (input, frame(index * FRAME_NS, FRAME_NS, &bytes))
    };
    let mut mux = cea608_mux("zero");
    let mut steps = vec![looped(0, 0), looped(1, 0), pair(0, 0), pair(1, 0)];
    steps.push(looped(1, FRAME_NS));
    steps.push(pair(1, 0));
    steps.extend((1..PAIRS).map(|index| pair(0, index)));
    steps.push((1, PipelinePacket::Eos));
    let sent = feed(&mut mux, steps).await;
    let times: Vec<u64> = frames(&sent).map(|frame| frame.timing.pts_ns).collect();
    let expected: Vec<u64> = (0..PAIRS - 1).map(|index| index * FRAME_NS).collect();
    assert_eq!(times, expected);
}

fn ancillary(line_number: u16, byte: u8) -> AncPacket {
    let mut packet = AncPacket::from_bytes(0x60, 0x60, &[byte]);
    packet.line_number = line_number;
    packet.horizontal_offset = 0;
    packet
}

#[tokio::test]
async fn st2038ancmux_merges_both_inputs_after_a_seek() {
    let packet = |input: usize, index: u64| {
        write_st2038(&[ancillary(9 + input as u16, index as u8)]).unwrap()
    };
    let new_mux = || {
        let mut mux = St2038AncMux::new(2);
        mux.configure_output(&Caps::St2038 {
            alignment: St2038Alignment::Frame,
            framerate: Rate::Fixed(25 << 16),
        })
        .unwrap();
        mux
    };
    compare_seek_with_a_fresh_start(new_mux, packet).await;
}

#[tokio::test]
async fn st2038combiner_keeps_data_that_is_in_before_the_video_flush() {
    let mut combiner = St2038Combiner::new();
    let old_video = frame(BEFORE_SEEK_NS, FRAME_NS, &[0]);
    let new_video = frame(AFTER_SEEK_NS, FRAME_NS, &[0]);
    let data = |pts_ns, byte| frame(pts_ns, 0, &write_st2038(&[ancillary(9, byte)]).unwrap());
    let sent = feed(
        &mut combiner,
        [
            (St2038Combiner::VIDEO, old_video),
            (St2038Combiner::ST2038, PipelinePacket::Flush),
            (St2038Combiner::ST2038, data(AFTER_SEEK_NS, 7)),
            (St2038Combiner::VIDEO, PipelinePacket::Flush),
            (St2038Combiner::VIDEO, new_video),
            (St2038Combiner::ST2038, PipelinePacket::Eos),
        ],
    )
    .await;
    let last = frames(&sent).last().unwrap();
    assert_eq!(last.timing.pts_ns, AFTER_SEEK_NS);
    let meta = last.meta.get::<AncillaryMeta>().expect("the packet");
    let expected = write_st2038(&[ancillary(9, 7)]).unwrap();
    assert_eq!(meta.packets, parse_st2038(&expected).unwrap());
}

#[tokio::test]
async fn st2038combiner_drops_data_from_before_a_seek() {
    let mut combiner = St2038Combiner::new();
    let data = |pts_ns, byte| frame(pts_ns, 0, &write_st2038(&[ancillary(9, byte)]).unwrap());
    let sent = feed(
        &mut combiner,
        [
            (St2038Combiner::VIDEO, PipelinePacket::Flush),
            // still on its way when the video was flushed
            (St2038Combiner::ST2038, data(BEFORE_SEEK_NS, 1)),
            (St2038Combiner::ST2038, PipelinePacket::Flush),
            (St2038Combiner::ST2038, data(AFTER_SEEK_NS, 2)),
            (St2038Combiner::VIDEO, frame(AFTER_SEEK_NS, FRAME_NS, &[0])),
            (St2038Combiner::ST2038, PipelinePacket::Eos),
        ],
    )
    .await;
    let meta = frames(&sent).last().unwrap().meta.get::<AncillaryMeta>();
    assert_eq!(meta.expect("the packet").packets.len(), 1);
}

#[tokio::test]
async fn cccombiner_drops_captions_from_before_a_seek() {
    let video_caps = Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(1),
        height: Dim::Fixed(1),
        framerate: Rate::Any,
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    };
    let caption_caps = Caps::ClosedCaption {
        format: ClosedCaptionFormat::Cea608Raw,
    };
    for caption_pad_first in [false, true] {
        let mut combiner = CcCombiner::new();
        combiner
            .configure_pipeline(CcCombiner::VIDEO, &video_caps)
            .unwrap();
        combiner
            .configure_pipeline(CcCombiner::CAPTION, &caption_caps)
            .unwrap();
        let old = (CcCombiner::CAPTION, frame(BEFORE_SEEK_NS, 0, b"OO"));
        let new = (CcCombiner::CAPTION, frame(AFTER_SEEK_NS, 0, b"NN"));
        let video_flush = (CcCombiner::VIDEO, PipelinePacket::Flush);
        let caption_flush = (CcCombiner::CAPTION, PipelinePacket::Flush);
        let mut steps = vec![old];
        if caption_pad_first {
            steps.extend([caption_flush, new, video_flush]);
        } else {
            steps.extend([video_flush, caption_flush, new]);
        }
        steps.push((CcCombiner::VIDEO, frame(AFTER_SEEK_NS, FRAME_NS, &[0; 4])));
        let sent = feed(&mut combiner, steps).await;
        let meta = frames(&sent).last().unwrap().meta.get::<CaptionMeta>();
        let pairs: Vec<[u8; 2]> = meta
            .expect("captions")
            .iter()
            .map(|triple| {
                let triple = g2g_plugins::cea::CcTriple::from(*triple);
                [triple.b0, triple.b1]
            })
            .collect();
        assert_eq!(pairs, [*b"NN"], "caption pad first: {caption_pad_first}");
    }
}

#[tokio::test]
async fn cea608mux_timestamps_rise_when_the_second_input_starts_earlier() {
    let mut mux = cea608_mux("first");
    mux.configure_liveness(true);
    let mut sent = feed(&mut mux, [(0, frame(SECOND_NS, 0, b"AA"))]).await;
    // past the deadline of the first output frame
    std::thread::sleep(std::time::Duration::from_nanos(FRAME_NS * 3 / 2));
    sent.extend(feed(&mut mux, [(0, PipelinePacket::Tick)]).await);
    assert_eq!(payloads(&sent)[0].0, SECOND_NS);
    let late = frame(SECOND_NS - FRAME_NS / 2, 0, b"11");
    let rest = [
        (1, late),
        (0, PipelinePacket::Eos),
        (1, PipelinePacket::Eos),
    ];
    sent.extend(feed(&mut mux, rest).await);
    let times: Vec<u64> = payloads(&sent).iter().map(|(pts_ns, _)| *pts_ns).collect();
    let expected: Vec<u64> = (0..times.len() as u64)
        .map(|index| SECOND_NS + index * FRAME_NS)
        .collect();
    assert_eq!(times, expected);
    assert!(times.len() > 1);
}

// x264 with open-gop=1 bframes=3 b-pyramid=normal, cut in front of its second I picture and with bitstream_restriction_flag cleared
const OPEN_GOP_TS: &[u8] = include_bytes!("fixtures/h264_open_gop_mid_join.ts");

#[tokio::test]
async fn an_open_gop_joined_mid_stream_gives_captions_in_display_order() {
    let mut demux = TsDemux::new();
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegTs,
        })
        .unwrap();
    let mut demuxed = CollectSink::default();
    feed_in_chunks(&mut demux, OPEN_GOP_TS, &mut demuxed).await;

    let caps = elementary_video_caps(VideoCodec::H264);
    let mut parser = H264Parse::reframing();
    parser.configure_pipeline(&caps).unwrap();
    let mut extractor = H264CcExtractor::new();
    extractor.configure_pipeline(&caps).unwrap();
    let mut parsed = CollectSink::default();
    for packet in demuxed.packets {
        if matches!(packet, PipelinePacket::DataFrame(_)) {
            parser.process(packet, &mut parsed).await.unwrap();
        }
    }
    parser
        .process(PipelinePacket::Eos, &mut parsed)
        .await
        .unwrap();
    let mut extracted = CollectSink::default();
    for packet in parsed.packets {
        if matches!(packet, PipelinePacket::DataFrame(_)) {
            extractor.process(packet, &mut extracted).await.unwrap();
        }
    }
    extractor
        .process(PipelinePacket::Eos, &mut extracted)
        .await
        .unwrap();
    // each picture without captions is a gap at its timestamp
    let shown: Vec<u64> = extracted
        .packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::Gap { pts_ns, .. } => Some(*pts_ns),
            _ => None,
        })
        .collect();
    let mut displayed = shown.clone();
    displayed.sort_unstable();
    assert_eq!(shown.len(), 27);
    assert_eq!(shown, displayed);
}
