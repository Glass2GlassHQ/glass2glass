// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "dash"))]

#[path = "common/annexb.rs"]
mod annexb;
#[path = "common/http_routes.rs"]
mod http_routes;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use g2g_core::fanout::{MultiOutputElement, MultiOutputSink};
use g2g_core::frame::Frame;
use g2g_core::runtime::{parse_launch, run_graph, SourceLoop};
use g2g_core::{
    ByteStreamEncoding, Caps, Dim, FrameTiming, G2gError, OutputSink, PipelineClock,
    PipelinePacket, PushOutcome,
};
use g2g_plugins::dashsrc::DashSrc;
use g2g_plugins::dashtiles::{VisibleRegion, VisibleRegionController};
use g2g_plugins::mp4demuxn::{forwardable_streams, Mp4DemuxN, Mp4Port};
use g2g_plugins::registry::default_registry;

use annexb::nal_payloads;

// tools/h265-tiles-fixture.sh: a 2x2 grid, ten pictures, an IDR every fifth, and GPAC's DASH package of it
const SOURCE: &str = "h265_320x192_tiles_2x2.hevc";
const GPAC_PACKAGE: &str = "h265_tiles_dash_gpac";
const PICTURES_PER_SEGMENT: usize = 5;
const SEGMENTS: usize = 2;
const LAST_VCL_TYPE: u8 = 31;
const TILES: usize = 4;
const INSIDE_TILE_1: VisibleRegion = VisibleRegion {
    x: 200,
    y: 10,
    width: 64,
    height: 64,
};
const INSIDE_TILE_2: VisibleRegion = VisibleRegion {
    x: 0,
    y: 130,
    width: 64,
    height: 32,
};

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

struct Package {
    manifest: &'static str,
    dir: PathBuf,
    // the number naming a tile's segments, tiles in raster order
    tile_segment: fn(tile: usize, path: &str) -> bool,
}

fn gpac_package() -> Package {
    Package {
        manifest: "tiles.mpd",
        dir: fixture(GPAC_PACKAGE),
        tile_segment: |tile, path| path.starts_with(&format!("/tile_track{}_", tile + 2)),
    }
}

async fn g2g_package(name: &str) -> Package {
    let dir = std::env::temp_dir().join(format!("g2g-m2868-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let branches: String = (0..=TILES)
        .map(|port| format!(" s.src_{port} ! m."))
        .collect();
    run(&format!(
        "filesrc location={} ! h265parse ! h265tilesplit name=s{branches} \
         mp4mux name=m ! dashsink mpd-root-path={} target-duration=0",
        fixture(SOURCE).display(),
        dir.display()
    ))
    .await;
    Package {
        manifest: "dash.mpd",
        dir,
        tile_segment: |tile, path| path.starts_with(&format!("/video_0_{}_", tile + 2)),
    }
}

async fn run(line: &str) {
    let graph = parse_launch(&default_registry(), line).expect("pipeline parses");
    run_graph(graph, &ZeroClock, 4)
        .await
        .expect("pipeline runs");
}

type Requests = Arc<Mutex<Vec<String>>>;

// `on_request` runs before the answer is sent
fn serve(package: &Package, on_request: impl Fn(&str) + Send + 'static) -> (String, Requests) {
    let requests = Requests::default();
    let (dir, seen) = (package.dir.clone(), requests.clone());
    let origin = http_routes::serve(move |path| {
        seen.lock().unwrap().push(path.to_string());
        on_request(path);
        std::fs::read(dir.join(path.trim_start_matches('/'))).ok()
    });
    (format!("{origin}/{}", package.manifest), requests)
}

fn tile_requests(package: &Package, requests: &Requests, tile: usize) -> usize {
    let requests = requests.lock().unwrap();
    requests
        .iter()
        .filter(|path| (package.tile_segment)(tile, path))
        .count()
}

#[derive(Default)]
struct Bodies {
    frames: Vec<Vec<u8>>,
    caps: Vec<Caps>,
}

impl OutputSink for Bodies {
    fn poll_push(
        &mut self,
        _cx: &mut Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        match packet.take() {
            Some(PipelinePacket::DataFrame(frame)) => self
                .frames
                .push(frame.domain.as_system_slice().unwrap().to_vec()),
            Some(PipelinePacket::CapsChanged(caps)) => self.caps.push(caps),
            _ => {}
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

impl MultiOutputSink for Bodies {
    fn port_count(&self) -> usize {
        1
    }

    fn poll_push_to(
        &mut self,
        cx: &mut Context<'_>,
        _port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        self.poll_push(cx, packet)
    }
}

const BYTE_STREAM: Caps = Caps::ByteStream {
    encoding: ByteStreamEncoding::IsoBmff,
};

// the init segment, then one frame per segment
async fn download(url: &str, visible: VisibleRegionController) -> Vec<Vec<u8>> {
    let mut source = DashSrc::new(url).with_visible_region(visible);
    source.configure_pipeline(&BYTE_STREAM).unwrap();
    let mut frames = Bodies::default();
    source
        .run(&mut frames)
        .await
        .expect("the tile set downloads");
    frames.frames
}

fn byte_frame(bytes: Vec<u8>) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, FrameTiming::default(), 0))
}

// the pictures each segment gives before the next one arrives
async fn pictures_by_segment(frames: Vec<Vec<u8>>) -> Vec<Vec<Vec<u8>>> {
    let streams = forwardable_streams(&frames[0]);
    assert_eq!(streams.len(), 1, "the tile tracks are no streams");
    let mut demux = Mp4DemuxN::new(vec![Mp4Port {
        track_id: streams[0].track_id,
        caps: streams[0].caps.clone(),
    }]);
    demux.configure_pipeline(&BYTE_STREAM).unwrap();
    let mut segments = Vec::new();
    for bytes in frames {
        let mut pictures = Bodies::default();
        demux
            .process(byte_frame(bytes), &mut pictures)
            .await
            .unwrap();
        segments.push(pictures.frames);
    }
    assert!(
        segments.remove(0).is_empty(),
        "the init segment has no picture"
    );
    segments
}

fn is_slice(nal: &[u8]) -> bool {
    (nal[0] >> 1) & 0x3F <= LAST_VCL_TYPE
}

// slices by picture, then by tile
fn source_slices() -> Vec<Vec<Vec<u8>>> {
    let slices: Vec<Vec<u8>> = nal_payloads(&std::fs::read(fixture(SOURCE)).unwrap())
        .into_iter()
        .filter(|nal| is_slice(nal))
        .collect();
    slices.chunks(TILES).map(<[Vec<u8>]>::to_vec).collect()
}

fn assert_only_tile_is_kept(picture: &[u8], source: &[Vec<u8>], kept: usize) {
    let slices: Vec<Vec<u8>> = nal_payloads(picture)
        .into_iter()
        .filter(|nal| is_slice(nal))
        .collect();
    assert_eq!(slices.len(), TILES);
    for (tile, slice) in slices.iter().enumerate() {
        assert_eq!(*slice == source[tile], tile == kept, "tile {tile}");
    }
}

#[tokio::test]
async fn a_whole_tile_set_plays_as_the_source_stream() {
    for package in [gpac_package(), g2g_package("whole").await] {
        let (url, _) = serve(&package, |_| {});
        let output = std::env::temp_dir().join(format!("g2g-m2868-{}.hevc", std::process::id()));
        run(&format!(
            "dashsrc location={url} ! qtdemux ! filesink location={}",
            output.display()
        ))
        .await;
        let played = nal_payloads(&std::fs::read(&output).unwrap());
        std::fs::remove_file(&output).unwrap();
        let source = nal_payloads(&std::fs::read(fixture(SOURCE)).unwrap());
        assert_eq!(played, source, "{}", package.manifest);
    }
}

#[tokio::test]
async fn only_the_visible_tiles_are_fetched_and_the_region_moves_while_playing() {
    for package in [gpac_package(), g2g_package("visible").await] {
        let visible = VisibleRegionController::default();
        visible.show(Some(INSIDE_TILE_1));
        let (mover, is_tile_segment) = (visible.clone(), package.tile_segment);
        let (url, requests) = serve(&package, move |path| {
            if is_tile_segment(1, path) {
                mover.show(Some(INSIDE_TILE_2));
            }
        });
        let frames = download(&url, visible).await;
        let requested: Vec<usize> = (0..TILES)
            .map(|tile| tile_requests(&package, &requests, tile))
            .collect();
        assert_eq!(requested, [0, 1, 1, 0], "{}", package.manifest);

        let source = source_slices();
        let segments = pictures_by_segment(frames).await;
        assert_eq!(segments.len(), SEGMENTS);
        for (segment, (pictures, kept)) in segments.iter().zip([1, 2]).enumerate() {
            assert_eq!(pictures.len(), PICTURES_PER_SEGMENT, "segment {segment}");
            for (index, picture) in pictures.iter().enumerate() {
                let source = &source[segment * PICTURES_PER_SEGMENT + index];
                assert_only_tile_is_kept(picture, source, kept);
            }
        }
    }
}

#[tokio::test]
async fn visible_region_is_a_launch_property() {
    let package = gpac_package();
    let (url, requests) = serve(&package, |_| {});
    run(&format!(
        "dashsrc location={url} visible-region=100,100,50,50 ! fakesink"
    ))
    .await;
    let requested: Vec<usize> = (0..TILES)
        .map(|tile| tile_requests(&package, &requests, tile))
        .collect();
    assert_eq!(requested, [SEGMENTS, 0, SEGMENTS, 0]);
}

#[tokio::test]
async fn an_init_segment_inside_the_stream_replaces_the_tracks() {
    const HEIGHT_BY_CLIP: [(&str, u32); 2] =
        [("h264_320x180.h264", 180), ("h264_320x192.h264", 192)];
    let mut stream = Vec::new();
    for (clip, _) in HEIGHT_BY_CLIP {
        let output =
            std::env::temp_dir().join(format!("g2g-m2868-{}-{clip}.mp4", std::process::id()));
        run(&format!(
            "filesrc location={} ! h264parse ! mp4mux fragmented=true ! filesink location={}",
            fixture(clip).display(),
            output.display()
        ))
        .await;
        stream.extend(std::fs::read(&output).unwrap());
        std::fs::remove_file(&output).unwrap();
    }
    let streams = forwardable_streams(&stream);
    let mut demux = Mp4DemuxN::new(vec![Mp4Port {
        track_id: streams[0].track_id,
        caps: streams[0].caps.clone(),
    }]);
    demux.configure_pipeline(&BYTE_STREAM).unwrap();
    let mut output = Bodies::default();
    demux
        .process(byte_frame(stream), &mut output)
        .await
        .unwrap();
    let heights: Vec<Dim> = output
        .caps
        .iter()
        .map(|caps| match caps {
            Caps::CompressedVideo { height, .. } => height.clone(),
            caps => panic!("not video: {caps:?}"),
        })
        .collect();
    assert_eq!(
        heights,
        HEIGHT_BY_CLIP.map(|(_, height)| Dim::Fixed(height))
    );
}
