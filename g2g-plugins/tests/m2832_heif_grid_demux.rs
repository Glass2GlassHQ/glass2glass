// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// M2832: qtdemux reads a HEIF grid primary item as its tiles, one frame each in
// raster order, every frame carrying its place in the grid. The fixtures come
// from tools/heif-grid-fixture.sh.

#![cfg(all(feature = "std", feature = "metadata"))]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    ByteStreamEncoding, Caps, Dim, G2gError, MultiOutputElement, MultiOutputSink, PushOutcome,
    VideoCodec,
};
use g2g_plugins::mp4demuxn::{Mp4DemuxN, Mp4Port};
use g2g_plugins::tilegridassembler::{GridTile, TileGrid};

const HEVC_GRID: &[u8] = include_bytes!("fixtures/hevc_grid_mp4box.heic");
const AV1_GRID: &[u8] = include_bytes!("fixtures/av1_grid_mp4box.avif");
const GRID_ITEM_ID: u32 = 7;
// the layout tools/heif-grid-fixture.sh gives MP4Box
const GRID: TileGrid = TileGrid {
    rows: 2,
    columns: 3,
    tile_width: 32,
    tile_height: 24,
    output_width: 92,
    output_height: 46,
};

#[derive(Default)]
struct PortTap {
    caps: Vec<Caps>,
    frames: Vec<Frame>,
}

impl MultiOutputSink for PortTap {
    fn poll_push_to(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        _port: usize,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        match packet_slot.take().expect("poll_push without a packet") {
            PipelinePacket::CapsChanged(caps) => self.caps.push(caps),
            PipelinePacket::DataFrame(frame) => self.frames.push(frame),
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }

    fn port_count(&self) -> usize {
        1
    }
}

async fn demux(file: &[u8], codec: VideoCodec) -> Result<PortTap, G2gError> {
    let port = Mp4Port {
        track_id: GRID_ITEM_ID,
        caps: Caps::CompressedVideo {
            codec,
            width: Dim::Any,
            height: Dim::Any,
            framerate: g2g_core::Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::AccessUnit,
        },
    };
    let mut demux = Mp4DemuxN::new(vec![port]);
    demux.configure_pipeline(&Caps::ByteStream {
        encoding: ByteStreamEncoding::Mp4,
    })?;
    let mut tap = PortTap::default();
    let bytes = Frame::from_system_bytes(file.to_vec(), FrameTiming::default(), 0);
    demux
        .process(PipelinePacket::DataFrame(bytes), &mut tap)
        .await?;
    demux.process(PipelinePacket::Eos, &mut tap).await?;
    Ok(tap)
}

fn assert_tiles_in_raster_order(tap: &PortTap, codec: VideoCodec) {
    let Caps::CompressedVideo {
        codec: caps_codec,
        width,
        height,
        ..
    } = &tap.caps[0]
    else {
        panic!("compressed video caps, got {:?}", tap.caps[0]);
    };
    assert_eq!(
        (*caps_codec, width, height),
        (
            codec,
            &Dim::Fixed(GRID.tile_width),
            &Dim::Fixed(GRID.tile_height)
        ),
        "the caps describe one tile"
    );
    let tiles: Vec<GridTile> = tap
        .frames
        .iter()
        .map(|frame| *frame.meta.get::<GridTile>().expect("every tile is placed"))
        .collect();
    let expected: Vec<GridTile> = (0..GRID.tile_count())
        .map(|index| GridTile { index, grid: GRID })
        .collect();
    assert_eq!(tiles, expected);
    assert!(tap.frames.iter().all(|frame| frame.timing.pts_ns == 0));
}

#[tokio::test]
async fn hevc_grid_comes_out_as_its_tiles() {
    let tap = demux(HEVC_GRID, VideoCodec::H265).await.expect("demux");
    assert_tiles_in_raster_order(&tap, VideoCodec::H265);
}

#[tokio::test]
async fn av1_grid_comes_out_as_its_tiles() {
    let tap = demux(AV1_GRID, VideoCodec::Av1).await.expect("demux");
    assert_tiles_in_raster_order(&tap, VideoCodec::Av1);
}

fn find(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
        .expect("box present")
}

// the ImageGrid MP4Box writes into the mdat: version, flags, rows minus one, columns minus one, then 16-bit output size
fn with_grid_field(field: usize, value: u8) -> Vec<u8> {
    let mut image_grid = vec![0, 0, GRID.rows as u8 - 1, GRID.columns as u8 - 1];
    image_grid.extend_from_slice(&(GRID.output_width as u16).to_be_bytes());
    image_grid.extend_from_slice(&(GRID.output_height as u16).to_be_bytes());
    let mut file = HEVC_GRID.to_vec();
    let payload = find(&file, &image_grid);
    file[payload + field] = value;
    file
}

#[tokio::test]
async fn a_grid_whose_rows_disagree_with_its_tiles_fails_the_parse() {
    const ROWS_MINUS_ONE: usize = 2;
    let file = with_grid_field(ROWS_MINUS_ONE, GRID.rows as u8);
    assert!(demux(&file, VideoCodec::H265).await.is_err());
}

#[tokio::test]
async fn an_output_the_tiles_do_not_cover_fails_the_parse() {
    // the ispe of the grid item has to change with it, or the size mismatch fails first
    const OUTPUT_WIDTH_LOW_BYTE: usize = 5;
    let wider = u8::try_from(GRID.output_width + GRID.tile_width).unwrap();
    let mut file = with_grid_field(OUTPUT_WIDTH_LOW_BYTE, wider);
    let grid_ispe = file
        .windows(4)
        .enumerate()
        .filter(|(_, window)| window == b"ispe")
        .map(|(at, _)| at)
        .find(|&at| {
            let width_at = at + 8;
            file[width_at..width_at + 4] == GRID.output_width.to_be_bytes()
        })
        .expect("the grid item's ispe");
    file[grid_ispe + 8..grid_ispe + 12].copy_from_slice(&u32::from(wider).to_be_bytes());
    assert!(demux(&file, VideoCodec::H265).await.is_err());
}

#[tokio::test]
async fn a_missing_tile_reference_fails_the_parse() {
    let mut file = HEVC_GRID.to_vec();
    // iref version 0: from_item_ID, reference_count, then 16-bit to_item_IDs
    let reference_count = find(&file, b"dimg") + 6;
    file[reference_count + 1] -= 1;
    assert!(demux(&file, VideoCodec::H265).await.is_err());
}
