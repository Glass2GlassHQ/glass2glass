// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;

use g2g_core::{Caps, CodecTag, Dim, TagNamespace, VideoCodec};
use g2g_plugins::mxfdemux::forwardable_tracks;
use launch::{fixture, launch};

// written by tools/mxf-fixtures.sh
const FILES: [(&str, usize); 2] = [("mxf_dv25.mxf", 1), ("mxf_dv25_opatom.mxf", 2)];
const DV25_NTSC_FRAME_BYTES: usize = 120_000;
// smpte st 314: a frame opens with a header section block, section type 0 of dif sequence 0
const FRAME_START: [u8; 3] = [0x1F, 0x07, 0x00];
const BITMAPINFOHEADER_BYTES: usize = 40;
const COMPRESSION_AT: std::ops::Range<usize> = 16..20;

#[tokio::test]
async fn each_dv_frame_follows_the_header_its_decoder_reads() {
    for (name, frame_count) in FILES {
        let file = std::fs::read(fixture(name)).unwrap();
        let tracks = forwardable_tracks(&file);
        assert!(
            matches!(
                tracks[0].caps,
                Caps::CompressedVideo {
                    codec: VideoCodec::Tagged(CodecTag {
                        namespace: TagNamespace::Riff,
                        ..
                    }),
                    width: Dim::Fixed(720),
                    height: Dim::Fixed(480),
                    ..
                }
            ),
            "{:?}",
            tracks[0].caps
        );
        let units = launch(&format!(
            "filesrc location={} ! mxfdemux stream=dv",
            fixture(name)
        ))
        .await;
        let (header, frames) = units.split_first().unwrap();
        assert_eq!(header.len(), BITMAPINFOHEADER_BYTES);
        assert_eq!(&header[COMPRESSION_AT], b"dvsd");
        assert_eq!(frames.len(), frame_count, "{name}");
        // an OP-Atom clip stores its frames back to back
        let at = file
            .windows(FRAME_START.len())
            .position(|bytes| bytes == FRAME_START)
            .unwrap();
        let stored = &file[at..at + frame_count * DV25_NTSC_FRAME_BYTES];
        assert!(frames.concat() == stored, "{name}");
        for frame in frames {
            assert_eq!(frame.len(), DV25_NTSC_FRAME_BYTES);
        }
    }
}
