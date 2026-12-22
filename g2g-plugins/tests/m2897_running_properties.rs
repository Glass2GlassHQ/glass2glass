// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "dash"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/hevc_tiles.rs"]
mod hevc_tiles;

use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};

use g2g_core::runtime::{run_graph_mutable, GraphNode, MutationError};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, Frame, FrameTiming, Graph, PipelinePacket, PropError,
    PropValue,
};
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::dashtiles::VisibleRegionController;
use g2g_plugins::filesink::FileSink;
use g2g_plugins::mp4demux::Mp4Demux;
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};

use collect_sink::CollectSink;
use hevc_tiles::{fixture, pictures, serve, ZeroClock, TILES};

// tools/h265-tiles-fixture.sh: ten pictures in GPAC's DASH package, two segments that open with an IDR
const SOURCE: &str = "h265_320x192_tiles_2x2.hevc";
const GPAC_PACKAGE: &str = "h265_tiles_dash_gpac";
const PICTURES_PER_SEGMENT: usize = 5;
const INSIDE_TILE_1: &str = "200,10,64,64";
const BOTTOM_ROW: &str = "0,130,320,32";
// enough polls of the run for a queued set to reach the demuxer
const POLLS_UNTIL_QUEUED: usize = 16;

// an HTTP request held back until the test lets it go
struct HeldRequest {
    arrived: Receiver<()>,
    answer: Sender<()>,
}

impl HeldRequest {
    async fn arrival(&self) {
        while self.arrived.try_recv() == Err(TryRecvError::Empty) {
            tokio::task::yield_now().await;
        }
    }
}

fn hold(path: &'static str) -> (HeldRequest, impl Fn(&str) + Send + 'static) {
    let (arrive, arrived) = channel();
    let (answer, answered) = channel();
    let on_request = move |requested: &str| {
        if requested == path {
            arrive.send(()).unwrap();
            answered.recv().unwrap();
        }
    };
    (HeldRequest { arrived, answer }, on_request)
}

fn text(value: &str) -> PropValue {
    PropValue::Str(value.into())
}

fn init_segment() -> Vec<u8> {
    std::fs::read(fixture(GPAC_PACKAGE).join("tile_track1_init.mp4")).unwrap()
}

#[tokio::test]
async fn a_running_source_and_demuxer_take_new_values() {
    let (first_segment, on_first_segment) = hold("/tile_track3_0.m4s");
    let (second_segment, on_second_segment) = hold("/tile_track1_5.m4s");
    let (url, requests) = serve(&fixture(GPAC_PACKAGE), "tiles.mpd", move |path| {
        on_first_segment(path);
        on_second_segment(path);
    });
    let output = std::env::temp_dir().join(format!("g2g-m2897-{}.hevc", std::process::id()));

    let visible = VisibleRegionController::default();
    visible.show(Some(INSIDE_TILE_1.parse().unwrap()));
    let mut graph: Graph<GraphNode> = Graph::new();
    let source = graph.add_source(GraphNode::source(
        DashSrc::new(url).with_visible_region(visible),
    ));
    graph.set_node_name(source, "source".into());
    let ports = forwardable_streams(&init_segment())
        .into_iter()
        .map(|stream| Mp4Port {
            track_id: stream.track_id,
            caps: stream.caps,
        })
        .collect();
    let demuxer = graph.add_demux(GraphNode::demux(Mp4DemuxN::new(ports)), 1);
    graph.set_node_name(demuxer.node(), "demuxer".into());
    let sink = graph.add_sink(GraphNode::element(FileSink::new(&output)));
    graph.link(source, demuxer.input()).unwrap();
    graph.link(demuxer.out(0), sink).unwrap();

    let (mutator, run) = run_graph_mutable(graph, &ZeroClock, 4);
    let viewer = async {
        first_segment.arrival().await;
        let fixed = mutator.set_property("source", "location", text("other.mpd"));
        let rejected = |error| Err(MutationError::PropertyRejected(error));
        assert_eq!(fixed.await, rejected(PropError::NotWhileRunning));
        let unknown = mutator.set_property("source", "nope", text(""));
        assert_eq!(unknown.await, rejected(PropError::Unknown));
        let moved = mutator.set_property("source", "visible-region", text(BOTTOM_ROW));
        assert_eq!(moved.await, Ok(()));
        let read_back = mutator.get_property("source", "visible-region").await;
        assert_eq!(read_back, Ok(Some(text(BOTTOM_ROW))));
        first_segment.answer.send(()).unwrap();

        second_segment.arrival().await;
        let (dropped, ()) = tokio::join!(
            mutator.set_property("demuxer", "tile-drop", text("3")),
            async {
                for _ in 0..POLLS_UNTIL_QUEUED {
                    tokio::task::yield_now().await;
                }
                second_segment.answer.send(()).unwrap();
            }
        );
        assert_eq!(dropped, Ok(()));
    };
    let (stats, ()) = tokio::join!(run, viewer);
    stats.expect("the tile set plays");

    let requested: [usize; TILES] =
        core::array::from_fn(|tile| requests.starting_with(&format!("/tile_track{}_", tile + 2)));
    assert_eq!(requested, [0, 1, 1, 1]);
    let played = pictures(&std::fs::read(&output).unwrap());
    std::fs::remove_file(&output).unwrap();
    let source = pictures(&std::fs::read(fixture(SOURCE)).unwrap());
    let kept: Vec<usize> = played
        .iter()
        .zip(&source)
        .map(|(played, source)| {
            let kept: Vec<usize> = (0..TILES)
                .filter(|&tile| played[tile] == source[tile])
                .collect();
            assert_eq!(kept.len(), 1, "one tile of each picture is the source's");
            kept[0]
        })
        .collect();
    let expected = [[1; PICTURES_PER_SEGMENT], [2; PICTURES_PER_SEGMENT]].concat();
    assert_eq!(kept, expected);
}

#[tokio::test]
async fn a_demuxer_refuses_another_track_once_it_picked_one() {
    let mut demuxer = Mp4Demux::new();
    demuxer
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
        .unwrap();
    assert_eq!(demuxer.set_property("track-id", PropValue::Uint(1)), Ok(()));
    let init = Frame::from_system_bytes(init_segment(), FrameTiming::default(), 0);
    demuxer
        .process(PipelinePacket::DataFrame(init), &mut CollectSink::default())
        .await
        .unwrap();
    let another_track = demuxer.set_property("track-id", PropValue::Uint(2));
    assert_eq!(another_track, Err(PropError::NotWhileRunning));
}
