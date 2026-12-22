// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2833: tilegridassembler joins the decoded tiles of a grid image into the
// output picture, cropping into the last column and row, and fails on a tile it
// cannot place.

#![cfg(all(feature = "std", feature = "metadata"))]

use core::task::{Context, Poll};

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::meta::{CropMeta, CropRectangle};
use g2g_core::{AsyncElement, Caps, Dim, G2gError, OutputSink, PushOutcome, RawVideoFormat};
use g2g_plugins::tilegridassembler::{GridTile, TileGrid, TileGridAssembler};

const GRID: TileGrid = TileGrid {
    rows: 2,
    columns: 3,
    tile_width: 4,
    tile_height: 4,
    output_width: 10,
    output_height: 6,
};
const PTS_NS: u64 = 40_000_000;

#[derive(Default)]
struct Capture {
    packets: Vec<PipelinePacket>,
}

impl OutputSink for Capture {
    fn poll_push(
        &mut self,
        _cx: &mut Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        self.packets
            .push(packet_slot.take().expect("poll_push without a packet"));
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn i420_caps(width: u32, height: u32) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: g2g_core::Rate::Any,
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

// every sample of tile `index` in plane `plane` holds the same value
fn sample_value(index: u32, plane: u32) -> u8 {
    (10 * index + plane + 1) as u8
}

fn tile(index: u32, grid: TileGrid) -> Frame {
    let luma = (grid.tile_width * grid.tile_height) as usize;
    let mut pixels = vec![sample_value(index, 0); luma];
    pixels.extend(vec![sample_value(index, 1); luma / 4]);
    pixels.extend(vec![sample_value(index, 2); luma / 4]);
    let timing = FrameTiming {
        pts_ns: PTS_NS,
        ..FrameTiming::default()
    };
    let mut frame = Frame::from_system_bytes(pixels, timing, u64::from(index));
    frame.meta.attach(GridTile { index, grid });
    frame.meta.attach(CropMeta {
        rectangle: CropRectangle {
            left: 2,
            top: 2,
            width: 6,
            height: 2,
        },
    });
    frame
}

// the picture the tiles make, each sample taking the value of the tile it falls in
fn expected_picture() -> Vec<u8> {
    let mut picture = Vec::new();
    for (plane, subsampling) in [(0, 1), (1, 2), (2, 2)] {
        let tile_width = GRID.tile_width / subsampling;
        let tile_height = GRID.tile_height / subsampling;
        for y in 0..GRID.output_height.div_ceil(subsampling) {
            for x in 0..GRID.output_width.div_ceil(subsampling) {
                let index = y / tile_height * u32::from(GRID.columns) + x / tile_width;
                picture.push(sample_value(index, plane));
            }
        }
    }
    picture
}

async fn assemble(tiles: Vec<Frame>, tile_caps: Caps) -> (Result<(), G2gError>, Capture) {
    let mut assembler = TileGridAssembler::new();
    assembler
        .configure_pipeline(&tile_caps)
        .expect("takes I420 tiles");
    let mut out = Capture::default();
    for frame in tiles {
        let pushed = assembler
            .process(PipelinePacket::DataFrame(frame), &mut out)
            .await;
        if pushed.is_err() {
            return (pushed, out);
        }
    }
    let ended = assembler.process(PipelinePacket::Eos, &mut out).await;
    (ended, out)
}

fn all_tiles(grid: TileGrid) -> Vec<Frame> {
    (0..grid.tile_count())
        .map(|index| tile(index, grid))
        .collect()
}

#[tokio::test]
async fn tiles_join_into_the_cropped_output_picture() {
    let (result, out) = assemble(all_tiles(GRID), i420_caps(4, 4)).await;
    result.expect("assembles the picture");
    let [PipelinePacket::CapsChanged(caps), PipelinePacket::DataFrame(picture)] =
        out.packets.as_slice()
    else {
        panic!("one caps change then one picture");
    };
    assert_eq!(*caps, i420_caps(GRID.output_width, GRID.output_height));
    assert!(picture.domain.as_system_slice().unwrap() == expected_picture().as_slice());
    assert_eq!(picture.timing.pts_ns, PTS_NS);
    assert!(picture.meta.get::<GridTile>().is_none());
    // the clean aperture is a rectangle of the output picture, so the videocrop after it still reads it
    assert!(picture.meta.get::<CropMeta>().is_some());
}

#[tokio::test]
async fn a_missing_tile_fails() {
    let mut tiles = all_tiles(GRID);
    tiles.remove(2);
    let (result, out) = assemble(tiles, i420_caps(4, 4)).await;
    assert!(result.is_err());
    assert!(out.packets.is_empty());
}

#[tokio::test]
async fn a_tile_of_the_wrong_size_fails() {
    let (result, _) = assemble(all_tiles(GRID), i420_caps(4, 2)).await;
    assert!(result.is_err());
}

#[tokio::test]
async fn a_layout_whose_tiles_do_not_cover_the_output_fails() {
    let wider = TileGrid {
        output_width: GRID.output_width + GRID.tile_width,
        ..GRID
    };
    let (result, _) = assemble(all_tiles(wider), i420_caps(4, 4)).await;
    assert!(result.is_err());
}

#[tokio::test]
async fn the_stream_ending_mid_picture_fails() {
    let mut tiles = all_tiles(GRID);
    tiles.truncate(3);
    let (result, _) = assemble(tiles, i420_caps(4, 4)).await;
    assert!(result.is_err());
}
