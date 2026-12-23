// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
#[allow(dead_code)] // the helpers for byte streams are not used here
mod collect_sink;
#[path = "common/demux_ports.rs"]
mod demux_ports;

use collect_sink::CollectSink;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{GaplessController, SeekController, SourceLoop};
use g2g_core::{
    ByteStreamEncoding, MultiInputElement, PropValue, Seek, SeekFlags, SeekType, Segment,
    StreamType,
};
use g2g_plugins::fallbackswitch::FallbackSwitch;
use g2g_plugins::gaplesssrc::GaplessSrc;
use g2g_plugins::inputselector::InputSelector;
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use g2g_plugins::mp4src::Mp4Src;
use g2g_plugins::splitmuxsrc::SplitMuxSrc;

const MS: u64 = 1_000_000;
const FRAME_NS: u64 = 40 * MS;

// 30 pictures at 25 fps with B-frames, the first shown at 80 ms
const EDITED: &str = "h264_64x48_bframes_elst.mp4";
// ffprobe -count_frames and its elst, which starts between two keyframes
const EDITED_PICTURES: usize = 18;
const EDIT_START_NS: u64 = 280 * MS;
const EDIT_LEN_NS: u64 = 710 * MS;
// 25 pictures at 25 fps without an edit list
const UNEDITED: &str = "h264_64x48_25fps_trex_duration_frag.mp4";
const UNEDITED_PICTURES: usize = 25;

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

async fn play(source: &mut impl SourceLoop) -> CollectSink {
    let caps = source.intercept_caps().await.unwrap();
    source.configure_pipeline(&caps).unwrap();
    let mut sink = CollectSink::default();
    source.run(&mut sink).await.unwrap();
    sink
}

async fn play_seeking(name: &str, seek: Seek) -> CollectSink {
    let controller = SeekController::new();
    controller.seek(seek);
    play(&mut Mp4Src::new(fixture(name)).with_seek(controller)).await
}

fn segments(sink: &CollectSink) -> Vec<Segment> {
    let segment = |packet: &PipelinePacket| match packet {
        PipelinePacket::Segment(segment) => Some(*segment),
        _ => None,
    };
    sink.packets.iter().filter_map(segment).collect()
}

fn pts_sent(sink: &CollectSink) -> Vec<u64> {
    let pts = |packet: &PipelinePacket| match packet {
        PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns),
        _ => None,
    };
    sink.packets.iter().filter_map(pts).collect()
}

// the running time of each picture a decoder keeps, in the order they are shown
fn shown_at(sink: &CollectSink) -> Vec<u64> {
    let mut segment = Segment::new();
    let mut shown = Vec::new();
    for packet in &sink.packets {
        match packet {
            PipelinePacket::Segment(sent) => segment = *sent,
            PipelinePacket::DataFrame(frame) if segment.presents(frame.timing.pts_ns) => {
                shown.extend(segment.to_running_time(frame.timing.pts_ns));
            }
            _ => {}
        }
    }
    shown.sort_unstable();
    shown
}

fn every_frame_from(start_ns: u64, count: usize) -> Vec<u64> {
    (0..count as u64)
        .map(|index| start_ns + index * FRAME_NS)
        .collect()
}

async fn demuxed(name: &str, seek: Option<Seek>) -> demux_ports::Port {
    let file = std::fs::read(fixture(name)).unwrap();
    let video = forwardable_streams(&file)
        .into_iter()
        .find(|stream| StreamType::of(&stream.caps) == StreamType::Video)
        .unwrap();
    let demux = Mp4DemuxN::new(vec![Mp4Port {
        track_id: video.track_id,
        caps: video.caps,
    }]);
    let mut ports = demux_ports::play(demux, ByteStreamEncoding::IsoBmff, &file, seek, 0).await;
    ports.remove(0)
}

#[tokio::test]
async fn only_the_pictures_of_the_edit_are_shown() {
    let mut source = Mp4Src::new(fixture(EDITED));
    let sink = play(&mut source).await;
    assert_eq!(shown_at(&sink), every_frame_from(0, EDITED_PICTURES));
    // the five cut pictures at the start are references, and none is sent once the decode time is past the end
    assert_eq!(pts_sent(&sink).len(), 25);
    let [segment] = segments(&sink)[..] else {
        panic!("{:?}", segments(&sink));
    };
    assert_eq!(segment.start, EDIT_START_NS);
    assert_eq!(segment.stop, Some(EDIT_START_NS + EDIT_LEN_NS));
    assert_eq!(segment.to_stream_time(EDIT_START_NS), Some(0));
    assert_eq!(source.query_duration(), Some(EDIT_LEN_NS));
}

#[tokio::test]
async fn mp4src_times_pictures_as_mp4demux_does() {
    for name in [
        EDITED,
        UNEDITED,
        "av1_321x181_24fps_elst.mp4",
        "h264_64x48_negative_cts.mp4",
        "h264_64x48_negative_cts_frag.mp4",
        "h264_8_bframes_aac.mp4",
    ] {
        let sink = play(&mut Mp4Src::new(fixture(name))).await;
        let demuxed = demuxed(name, None).await;
        let segment = segments(&sink).pop().unwrap_or_default();
        let edges = |segment: Segment| (segment.start, segment.stop, segment.time);
        assert_eq!(edges(segment), edges(demuxed.segment), "{name}");
        let sent = pts_sent(&sink);
        let (same, past_the_end) = demuxed.pts_ns.split_at(sent.len());
        assert_eq!(sent, same, "{name}");
        let presented = |pts_ns: &u64| segment.presents(*pts_ns);
        assert!(!past_the_end.iter().any(presented), "{name}");
    }
}

#[tokio::test]
async fn a_seek_counts_from_the_start_of_the_edit() {
    let target_ns = 5 * FRAME_NS;
    let sink = play_seeking(EDITED, Seek::flush_to(target_ns)).await;
    assert_eq!(shown_at(&sink), every_frame_from(0, EDITED_PICTURES - 5));
    let segment = segments(&sink).pop().unwrap();
    let start_ns = EDIT_START_NS + target_ns;
    assert_eq!(segment.start, start_ns);
    assert_eq!(segment.stop, Some(EDIT_START_NS + EDIT_LEN_NS));
    assert_eq!(segment.to_stream_time(start_ns), Some(target_ns));
    let demuxed = demuxed(EDITED, Some(Seek::flush_to(target_ns))).await;
    assert_eq!(segment, demuxed.segment);
}

#[tokio::test]
async fn a_seek_past_the_edit_sends_nothing() {
    // the media goes on for another 250 ms
    let sink = play_seeking(EDITED, Seek::flush_to(EDIT_LEN_NS + 2 * FRAME_NS)).await;
    assert!(pts_sent(&sink).is_empty());
}

#[tokio::test]
async fn reverse_playback_shows_the_edit() {
    let sink = play_seeking(EDITED, Seek::reverse(0, 2 * EDIT_LEN_NS)).await;
    // from the end of the edit back to its start
    let mut shown: Vec<u64> = (0..EDITED_PICTURES as u64)
        .map(|index| EDIT_LEN_NS - index * FRAME_NS)
        .collect();
    shown.reverse();
    assert_eq!(shown_at(&sink), shown);
}

#[tokio::test]
async fn a_loop_repeats_the_edit() {
    const LOOPS: usize = 3;
    let whole = |flags| Seek {
        rate: 1.0,
        flags: SeekFlags::SEGMENT | flags,
        start_type: SeekType::Set,
        start: 0,
        stop_type: SeekType::None,
        stop: 0,
    };
    let controller = SeekController::new();
    controller.seek(whole(SeekFlags::FLUSH));
    let mut source = Mp4Src::new(fixture(EDITED)).with_seek(controller.clone());
    let app = async {
        for finished in 1..=LOOPS {
            while controller.segment_done_count() < finished as u64 {
                tokio::task::yield_now().await;
            }
            assert_eq!(controller.take_segment_done(), Some(EDIT_LEN_NS));
            if finished < LOOPS {
                controller.seek(whole(SeekFlags::NONE));
            }
        }
        controller.shutdown();
    };
    let (sink, ()) = tokio::join!(play(&mut source), app);
    let shown: Vec<u64> = (0..LOOPS as u64)
        .flat_map(|repeat| every_frame_from(repeat * EDIT_LEN_NS, EDITED_PICTURES))
        .collect();
    assert_eq!(shown_at(&sink), shown);
}

#[tokio::test]
async fn a_gapless_playlist_plays_each_edit_after_the_one_before() {
    let controller = GaplessController::new();
    for name in [EDITED, UNEDITED, EDITED] {
        controller.enqueue(Box::new(Mp4Src::new(fixture(name))));
    }
    controller.finish();
    let first = Box::new(Mp4Src::new(fixture(EDITED)));
    let sink = play(&mut GaplessSrc::new(first, controller)).await;
    let unedited_start_ns = 2 * EDIT_LEN_NS;
    let last_start_ns = unedited_start_ns + UNEDITED_PICTURES as u64 * FRAME_NS;
    let shown = [
        every_frame_from(0, EDITED_PICTURES),
        every_frame_from(EDIT_LEN_NS, EDITED_PICTURES),
        every_frame_from(unedited_start_ns, UNEDITED_PICTURES),
        every_frame_from(last_start_ns, EDITED_PICTURES),
    ]
    .concat();
    assert_eq!(shown_at(&sink), shown);
}

#[tokio::test]
async fn the_edit_list_of_one_part_does_not_end_the_next() {
    let sink = play(&mut SplitMuxSrc::new(fixture("splitmuxsink_gst_part*.mp4"))).await;
    assert_eq!(pts_sent(&sink).len(), 30);
    assert_eq!(shown_at(&sink).len(), 30);
}

async fn switched(mut switch: impl MultiInputElement) -> CollectSink {
    let mut sink = CollectSink::default();
    let picture = |pts_ns| {
        let timing = FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        };
        PipelinePacket::DataFrame(Frame::from_system_bytes(vec![0], timing, 0))
    };
    let edit = Segment {
        stop: Some(EDIT_LEN_NS),
        ..Segment::new()
    };
    for (input, packet) in [
        (0, PipelinePacket::Segment(edit)),
        (0, picture(0)),
        (1, picture(FRAME_NS)),
    ] {
        switch.process(input, packet, &mut sink).await.unwrap();
    }
    switch
        .set_property("active-pad", PropValue::Uint(1))
        .unwrap();
    for pts_ns in [EDIT_LEN_NS, EDIT_LEN_NS + FRAME_NS] {
        switch.process(1, picture(pts_ns), &mut sink).await.unwrap();
    }
    sink
}

#[tokio::test]
async fn a_switch_leaves_the_segment_of_the_input_before() {
    for sink in [
        switched(InputSelector::new(2)).await,
        switched(FallbackSwitch::new(2).with_auto_switch(false)).await,
    ] {
        let expected = [0, EDIT_LEN_NS, EDIT_LEN_NS + FRAME_NS];
        assert_eq!(shown_at(&sink), expected);
    }
}
