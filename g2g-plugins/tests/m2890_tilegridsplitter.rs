// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2890: tilegridsplitter cuts a picture into the tiles tilegridassembler joins
// back, and repeats the picture's edge in the part of a tile past it.

#![cfg(all(feature = "std", feature = "metadata"))]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{AsyncElement, Caps, Dim, G2gError, PropError, PropValue, Rate, RawVideoFormat};
use g2g_plugins::tilegridassembler::{GridTile, TileGrid, TileGridAssembler};
use g2g_plugins::tilegridsplitter::TileGridSplitter;

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

const WIDTH: u32 = 150;
const HEIGHT: u32 = 70;
const TILE_WIDTH: u32 = 64;
const TILE_HEIGHT: u32 = 66;
const GRID: TileGrid = TileGrid {
    rows: 2,
    columns: 3,
    tile_width: TILE_WIDTH,
    tile_height: TILE_HEIGHT,
    output_width: WIDTH,
    output_height: HEIGHT,
};
const PTS_NS: u64 = 40_000_000;

fn raw_caps(format: RawVideoFormat, width: u32, height: u32) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Any,
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

fn picture(format: RawVideoFormat) -> Vec<u8> {
    let len = format.unpadded_frame_bytes(WIDTH, HEIGHT).unwrap() as usize;
    // a prime period, so no two rows or tiles repeat each other
    (0..len).map(|at| (at % 251) as u8).collect()
}

async fn split(format: RawVideoFormat, pixels: Vec<u8>) -> Result<CollectSink, G2gError> {
    let mut splitter = TileGridSplitter::new();
    for (name, size) in [("tile-width", TILE_WIDTH), ("tile-height", TILE_HEIGHT)] {
        splitter
            .set_property(name, PropValue::Uint(u64::from(size)))
            .unwrap();
    }
    splitter.configure_pipeline(&raw_caps(format, WIDTH, HEIGHT))?;
    let mut out = CollectSink::default();
    let timing = FrameTiming {
        pts_ns: PTS_NS,
        ..FrameTiming::default()
    };
    let frame = Frame::from_system_bytes(pixels, timing, 0);
    splitter
        .process(PipelinePacket::DataFrame(frame), &mut out)
        .await?;
    Ok(out)
}

fn frames(sink: CollectSink) -> Vec<Frame> {
    sink.packets
        .into_iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn the_assembler_joins_the_tiles_back_into_the_picture() {
    for format in [
        RawVideoFormat::I420,
        RawVideoFormat::Nv12,
        RawVideoFormat::P010,
        RawVideoFormat::I422p10,
        RawVideoFormat::I444,
        RawVideoFormat::Rgb8,
        RawVideoFormat::Rgba8,
    ] {
        let source = picture(format);
        let tiles = frames(split(format, source.clone()).await.unwrap());
        assert_eq!(tiles.len(), GRID.tile_count() as usize);
        for (index, tile) in (0u32..).zip(&tiles) {
            assert_eq!(
                tile.meta.get::<GridTile>(),
                Some(&GridTile { index, grid: GRID })
            );
            assert_eq!(tile.timing.pts_ns, PTS_NS);
        }
        let mut assembler = TileGridAssembler::new();
        assembler
            .configure_pipeline(&raw_caps(format, TILE_WIDTH, TILE_HEIGHT))
            .unwrap();
        let mut joined = CollectSink::default();
        for tile in tiles {
            assembler
                .process(PipelinePacket::DataFrame(tile), &mut joined)
                .await
                .unwrap();
        }
        let joined = frames(joined);
        assert_eq!(joined.len(), 1);
        assert!(
            joined[0].domain.as_system_slice().unwrap() == source,
            "{format:?}"
        );
    }
}

#[tokio::test]
async fn a_tile_past_the_edge_repeats_the_last_column_and_row() {
    const BYTES_PER_PIXEL: usize = 4;
    let source = picture(RawVideoFormat::Rgba8);
    let tiles = frames(split(RawVideoFormat::Rgba8, source.clone()).await.unwrap());
    let corner = tiles[5].domain.as_system_slice().unwrap();
    let pixel = |bytes: &[u8], width: u32, x: u32, y: u32| -> [u8; BYTES_PER_PIXEL] {
        let at = (y * width + x) as usize * BYTES_PER_PIXEL;
        bytes[at..at + BYTES_PER_PIXEL].try_into().unwrap()
    };
    let last = pixel(&source, WIDTH, WIDTH - 1, HEIGHT - 1);
    assert_eq!(
        pixel(corner, TILE_WIDTH, TILE_WIDTH - 1, TILE_HEIGHT - 1),
        last
    );
    let (inside_x, inside_y) = (WIDTH - 2 * TILE_WIDTH, HEIGHT - TILE_HEIGHT);
    assert_eq!(
        pixel(corner, TILE_WIDTH, TILE_WIDTH - 1, 0),
        pixel(corner, TILE_WIDTH, inside_x - 1, 0)
    );
    assert_eq!(
        pixel(corner, TILE_WIDTH, 0, TILE_HEIGHT - 1),
        pixel(corner, TILE_WIDTH, 0, inside_y - 1)
    );
}

#[tokio::test]
async fn sizes_a_grid_cannot_have_are_refused() {
    let mut splitter = TileGridSplitter::new();
    assert_eq!(
        splitter.set_property("tile-width", PropValue::Uint(32)),
        Err(PropError::Value)
    );
    // 65 pixels split a 4:2:0 chroma sample
    splitter
        .set_property("tile-width", PropValue::Uint(65))
        .unwrap();
    assert!(splitter
        .configure_pipeline(&raw_caps(RawVideoFormat::I420, WIDTH, HEIGHT))
        .is_err());
    // 256 columns of 64 pixels reach 16384
    splitter
        .set_property("tile-width", PropValue::Uint(64))
        .unwrap();
    assert!(splitter
        .configure_pipeline(&raw_caps(RawVideoFormat::I420, 16386, HEIGHT))
        .is_err());
    assert!(split(RawVideoFormat::I420, vec![0; 16]).await.is_err());
}
