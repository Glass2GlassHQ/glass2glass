// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/launch.rs"]
mod launch;

use g2g_core::caps::framerate_q16_from_fraction;
use g2g_core::{Caps, Dim, Rate, RawVideoFormat};
use g2g_plugins::mxfdemux::forwardable_tracks;
use launch::{fixture, launch, try_launch_sinks};

// each file is two 16x8 pictures from gst's mxfmux in the format of its name, by tools/mxf-fixtures.sh
const FILES: [(&str, RawVideoFormat); 7] = [
    ("UYVY", RawVideoFormat::Uyvy),
    ("YUY2", RawVideoFormat::Yuyv),
    ("RGB", RawVideoFormat::Rgb8),
    ("BGR", RawVideoFormat::Bgr8),
    ("RGBA", RawVideoFormat::Rgba8),
    ("BGRA", RawVideoFormat::Bgra8),
    ("BGRx", RawVideoFormat::Bgrx8),
];
const WIDTH: u32 = 16;
const HEIGHT: u32 = 8;
const PICTURES: usize = 2;

fn file_name(gst_format: &str) -> String {
    format!("mxf_raw_{gst_format}.mxf")
}

#[tokio::test]
async fn each_format_leaves_the_demuxer_as_gst_stored_it() {
    for (gst_format, format) in FILES {
        let name = file_name(gst_format);
        let file = std::fs::read(fixture(&name)).unwrap();
        let tracks = forwardable_tracks(&file);
        let Caps::RawVideo {
            format: read,
            width,
            height,
            framerate,
            ..
        } = &tracks[0].caps
        else {
            panic!("{name}: {:?}", tracks[0].caps);
        };
        assert_eq!(*read, format, "{name}");
        assert_eq!(
            (width, height),
            (&Dim::Fixed(WIDTH), &Dim::Fixed(HEIGHT)),
            "{name}"
        );
        assert_eq!(
            *framerate,
            Rate::Fixed(framerate_q16_from_fraction(25, 1).unwrap())
        );
        let line = format!(
            "filesrc location={} ! mxfdemux stream=raw-{}",
            fixture(&name),
            gst_format.to_lowercase()
        );
        let pictures = launch(&line).await;
        assert_eq!(pictures.len(), PICTURES, "{name}");
        let mut rest = file.as_slice();
        for picture in &pictures {
            assert_eq!(
                Some(picture.len() as u64),
                format.unpadded_frame_bytes(WIDTH, HEIGHT)
            );
            let at = rest
                .windows(picture.len())
                .position(|stored| stored == picture)
                .expect("the picture is in the file");
            rest = &rest[at + picture.len()..];
        }
    }
}

#[tokio::test]
async fn decodebin_passes_the_pictures_on() {
    let line = format!(
        "filesrc location={} ! decodebin ! videoconvert ! video/x-raw,format=RGBA ! {{sink}}",
        fixture(&file_name("BGRA"))
    );
    let converted = try_launch_sinks(&line).await.unwrap().remove(0);
    let rgba = launch(&format!(
        "filesrc location={} ! mxfdemux stream=raw-rgba",
        fixture(&file_name("RGBA"))
    ))
    .await;
    assert!(converted.len() == PICTURES && converted == rgba);
}

// gst's mxfmux writes no ARGB, and ffmpeg reads this layout as argb
#[test]
fn an_argb_pixel_layout_is_argb() {
    const RGBA_LAYOUT: &[u8] = b"R\x08G\x08B\x08A\x08";
    const ARGB_LAYOUT: &[u8] = b"A\x08R\x08G\x08B\x08";
    let mut file = std::fs::read(fixture(&file_name("RGBA"))).unwrap();
    let at = file
        .windows(RGBA_LAYOUT.len())
        .position(|bytes| bytes == RGBA_LAYOUT)
        .unwrap();
    file[at..at + ARGB_LAYOUT.len()].copy_from_slice(ARGB_LAYOUT);
    assert!(matches!(
        forwardable_tracks(&file)[0].caps,
        Caps::RawVideo {
            format: RawVideoFormat::Argb8,
            ..
        }
    ));
}
