// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2891: heifmux writes the tiles of one picture as a grid item, which qtdemux
// reads back tile by tile and decodebin joins into the picture.

#![cfg(all(feature = "std", feature = "metadata"))]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AsyncElement, BitstreamAlignment, ByteStreamEncoding, Caps, Colorimetry, Dim, G2gError,
    MultiOutputElement, MultiOutputSink, PixelAspect, PushOutcome, Rate, VideoCodec,
};
use g2g_plugins::heif::HeifMux;
use g2g_plugins::mp4demuxn::{Mp4DemuxN, Mp4Port};
use g2g_plugins::tilegridassembler::{GridTile, TileGrid};

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

const HEVC_GRID: &[u8] = include_bytes!("fixtures/hevc_grid_mp4box.heic");
const AV1_GRID: &[u8] = include_bytes!("fixtures/av1_grid_mp4box.avif");
// the grid item tools/heif-grid-fixture.sh gives MP4Box, and the one heifmux writes
const MP4BOX_GRID_ID: u32 = 7;
const HEIFMUX_GRID_ID: u32 = 1;
const GRID: TileGrid = TileGrid {
    rows: 2,
    columns: 3,
    tile_width: 32,
    tile_height: 24,
    output_width: 92,
    output_height: 46,
};

fn tile_caps(codec: VideoCodec) -> Caps {
    Caps::CompressedVideo {
        codec,
        width: Dim::Fixed(GRID.tile_width),
        height: Dim::Fixed(GRID.tile_height),
        framerate: Rate::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::AccessUnit,
    }
}

#[derive(Default)]
struct Frames(Vec<Frame>);

impl MultiOutputSink for Frames {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        _port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            self.0.push(frame);
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        1
    }
}

async fn demux(file: &[u8], item_id: u32, codec: VideoCodec) -> Vec<Frame> {
    let mut demux = Mp4DemuxN::new(vec![Mp4Port {
        track_id: item_id,
        caps: tile_caps(codec),
    }]);
    demux
        .configure_pipeline(&Caps::ByteStream {
            encoding: ByteStreamEncoding::Mp4,
        })
        .unwrap();
    let mut out = Frames::default();
    let file = Frame::from_system_bytes(file.to_vec(), FrameTiming::default(), 0);
    for packet in [PipelinePacket::DataFrame(file), PipelinePacket::Eos] {
        demux.process(packet, &mut out).await.unwrap();
    }
    out.0
}

async fn mux(codec: VideoCodec, tiles: Vec<Frame>) -> Result<Vec<u8>, G2gError> {
    let mut mux = HeifMux::new();
    mux.configure_pipeline(&tile_caps(codec))?;
    let mut out = CollectSink::default();
    for tile in tiles {
        mux.process(PipelinePacket::DataFrame(tile), &mut out)
            .await?;
    }
    mux.process(PipelinePacket::Eos, &mut out).await?;
    let written = out.packets.into_iter().find_map(|packet| match packet {
        PipelinePacket::DataFrame(frame) => Some(frame.domain.as_system_slice()?.to_vec()),
        _ => None,
    });
    Ok(written.expect("a file"))
}

fn tiles_and_places(frames: &[Frame]) -> Vec<(Vec<u8>, GridTile)> {
    frames
        .iter()
        .map(|frame| {
            (
                frame.domain.as_system_slice().unwrap().to_vec(),
                *frame.meta.get::<GridTile>().expect("a grid tile"),
            )
        })
        .collect()
}

#[tokio::test]
async fn a_rewritten_grid_reads_back_the_same_tiles() {
    for (source, codec) in [(HEVC_GRID, VideoCodec::H265), (AV1_GRID, VideoCodec::Av1)] {
        let tiles = demux(source, MP4BOX_GRID_ID, codec).await;
        let expected = tiles_and_places(&tiles);
        assert_eq!(expected.len(), GRID.tile_count() as usize);
        assert_eq!(
            expected[5].1,
            GridTile {
                index: 5,
                grid: GRID
            }
        );
        let file = mux(codec, tiles).await.unwrap();
        let read = tiles_and_places(&demux(&file, HEIFMUX_GRID_ID, codec).await);
        assert!(read == expected, "{codec:?}");
    }
}

#[tokio::test]
async fn an_incomplete_or_overfull_grid_is_refused() {
    let codec = VideoCodec::H265;
    let mut short = demux(HEVC_GRID, MP4BOX_GRID_ID, codec).await;
    short.pop();
    assert!(mux(codec, short).await.is_err());
    let mut long = demux(HEVC_GRID, MP4BOX_GRID_ID, codec).await;
    long.extend(demux(HEVC_GRID, MP4BOX_GRID_ID, codec).await);
    assert!(mux(codec, long).await.is_err());
}

#[tokio::test]
async fn tiles_of_another_size_than_the_grid_are_refused() {
    let mut tiles = demux(AV1_GRID, MP4BOX_GRID_ID, VideoCodec::Av1).await;
    for (index, tile) in (0u32..).zip(&mut tiles) {
        let grid = TileGrid {
            tile_width: 2 * GRID.tile_width,
            ..GRID
        };
        tile.meta.attach(GridTile { index, grid });
    }
    assert!(mux(VideoCodec::Av1, tiles).await.is_err());
}

#[cfg(all(feature = "av1-encode", feature = "rav1d"))]
mod encoded {
    use g2g_core::runtime::{parse_launch, run_graph};
    use g2g_core::PipelineClock;
    use g2g_plugins::registry::default_registry;

    struct ZeroClock;
    impl PipelineClock for ZeroClock {
        fn now_ns(&self) -> u64 {
            0
        }
    }

    async fn run(line: &str) {
        let graph = parse_launch(&default_registry(), line)
            .unwrap_or_else(|error| panic!("parses `{line}`: {error}"));
        run_graph(graph, &ZeroClock, 4)
            .await
            .unwrap_or_else(|error| panic!("runs `{line}`: {error:?}"));
    }

    #[tokio::test]
    async fn an_encoded_grid_decodes_to_the_picture() {
        const SOURCE: &str =
            "videotestsrc num-buffers=1 ! video/x-raw,format=I420,width=300,height=140";
        let path = |name: &str| {
            std::env::temp_dir()
                .join(format!("g2g-m2891-{}-{name}", std::process::id()))
                .display()
                .to_string()
        };
        let (source, file, decoded) = (path("source.yuv"), path("grid.avif"), path("decoded.yuv"));
        run(&format!("{SOURCE} ! filesink location={source}")).await;
        run(&format!(
            "{SOURCE} ! tilegridsplitter tile-width=128 tile-height=64 \
             ! av1enc max-key-frame-interval=1 quantizer=40 ! av1parse ! heifmux \
             ! filesink location={file}"
        ))
        .await;
        run(&format!(
            "filesrc location={file} ! decodebin ! videoconvert ! video/x-raw,format=I420 \
             ! filesink location={decoded}"
        ))
        .await;
        let read = |path: &str| {
            let bytes = std::fs::read(path).unwrap();
            std::fs::remove_file(path).unwrap();
            bytes
        };
        let (source, decoded) = (read(&source), read(&decoded));
        std::fs::remove_file(&file).unwrap();
        assert_eq!(decoded.len(), 300 * 140 * 3 / 2);
        let squared_error: u64 = source
            .iter()
            .zip(&decoded)
            .map(|(a, b)| u64::from(a.abs_diff(*b)).pow(2))
            .sum();
        // a tile in the wrong place of the test pattern is off by far more than coding noise
        let mean_squared_error = squared_error / source.len() as u64;
        assert!(mean_squared_error < 30, "{mean_squared_error}");
    }
}
