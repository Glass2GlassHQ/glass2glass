// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/annexb.rs"]
mod annexb;

use std::task::{Context, Poll};

use g2g_core::fanout::{MultiOutputElement, MultiOutputSink};
use g2g_core::frame::Frame;
use g2g_core::{
    BitstreamAlignment, Caps, Colorimetry, Dim, FrameTiming, G2gError, PipelinePacket, PixelAspect,
    PropValue, PushOutcome, Rate, VideoCodec,
};
use g2g_plugins::h265tilesplit::H265TileSplit;

use annexb::nal_payloads;

// tools/h265-tiles-fixture.sh: a 2x2 grid with one slice per tile and an IDR every fifth picture
const STREAM: &[u8] = include_bytes!("fixtures/h265_320x192_tiles_2x2.hevc");
const TILES: usize = 4;
const LAST_VCL_TYPE: u8 = 31;
const IDR_TYPES: [u8; 2] = [19, 20];

#[derive(Default)]
struct Ports {
    frames: Vec<Vec<Vec<u8>>>,
}

impl MultiOutputSink for Ports {
    fn port_count(&self) -> usize {
        self.frames.len()
    }

    fn poll_push_to(
        &mut self,
        _cx: &mut Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet.take() {
            self.frames[port].push(frame.domain.as_system_slice().unwrap().to_vec());
        }
        Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn nal_type(nal: &[u8]) -> u8 {
    (nal[0] >> 1) & 0x3F
}

struct Picture {
    access_unit: Vec<u8>,
    slices: Vec<Vec<u8>>,
    is_idr: bool,
}

// every picture ends with a suffix SEI
fn pictures() -> Vec<Picture> {
    const SUFFIX_SEI: u8 = 40;
    nal_payloads(STREAM)
        .split_inclusive(|nal| nal_type(nal) == SUFFIX_SEI)
        .map(|nals| {
            let slices: Vec<Vec<u8>> = nals
                .iter()
                .filter(|nal| nal_type(nal) <= LAST_VCL_TYPE)
                .cloned()
                .collect();
            Picture {
                access_unit: nals
                    .iter()
                    .flat_map(|nal| [&[0, 0, 0, 1], nal.as_slice()].concat())
                    .collect(),
                is_idr: IDR_TYPES.contains(&nal_type(&slices[0])),
                slices,
            }
        })
        .collect()
}

fn splitter(outputs: usize, tile_drop: &str) -> H265TileSplit {
    let mut splitter = H265TileSplit::new(outputs);
    splitter
        .configure_pipeline(&Caps::CompressedVideo {
            codec: VideoCodec::H265,
            width: Dim::Fixed(320),
            height: Dim::Fixed(192),
            framerate: Rate::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            alignment: BitstreamAlignment::AccessUnit,
        })
        .unwrap();
    set_tile_drop(&mut splitter, tile_drop);
    splitter
}

fn set_tile_drop(splitter: &mut H265TileSplit, tiles: &str) {
    let value = PropValue::Str(tiles.into());
    splitter.set_property("tile-drop", value.clone()).unwrap();
    assert_eq!(splitter.get_property("tile-drop"), Some(value));
}

fn frame(picture: &Picture) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        picture.access_unit.clone(),
        FrameTiming::default(),
        0,
    ))
}

#[tokio::test]
async fn tiles_kept_take_the_ports_in_raster_order_and_change_at_an_idr() {
    let mut splitter = splitter(3, "0,3");
    let mut ports = Ports {
        frames: vec![Vec::new(); 3],
    };
    let pictures = pictures();
    let mut kept = [1, 2];
    let mut expected: [Vec<Vec<u8>>; 2] = Default::default();
    for (index, picture) in pictures.iter().enumerate() {
        if index == 2 {
            set_tile_drop(&mut splitter, "1,2");
        } else if index > 2 && picture.is_idr {
            kept = [0, 3];
        }
        for (port, &tile) in kept.iter().enumerate() {
            expected[port].push(picture.slices[tile].clone());
        }
        splitter.process(frame(picture), &mut ports).await.unwrap();
    }
    assert_eq!(kept, [0, 3], "the stream has a second IDR");
    assert_eq!(ports.frames[0].len(), pictures.len());
    for (frames, expected) in ports.frames[1..].iter().zip(expected) {
        let slices: Vec<Vec<u8>> = frames.iter().flat_map(|unit| nal_payloads(unit)).collect();
        assert_eq!(slices, expected);
    }
}

#[tokio::test]
async fn a_port_count_other_than_the_tiles_kept_fails() {
    let mut splitter = splitter(1 + TILES, "2");
    let mut ports = Ports {
        frames: vec![Vec::new(); 1 + TILES],
    };
    let first = &pictures()[0];
    assert_eq!(
        splitter.process(frame(first), &mut ports).await,
        Err(G2gError::PortCountMismatch {
            ports: TILES,
            streams: TILES - 1
        })
    );
}
