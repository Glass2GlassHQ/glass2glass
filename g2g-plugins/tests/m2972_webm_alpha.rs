// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(feature = "std", feature = "metadata"))]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/launch.rs"]
mod launch;

use g2g_core::{
    Caps, Colorimetry, Dim, Frame, FrameTiming, Interlace, MultiInputElement, PipelinePacket,
    PixelAspect, Rate, RawVideoFormat,
};
use g2g_plugins::codecalpha::AlphaCombine;
use launch::{fixture, try_launch_sinks};

// every file is written by tools/webm-alpha-fixtures.sh
const FRAMES: usize = 15;
const WIDTH: usize = 64;
const HEIGHT: usize = 48;
const LUMA: usize = WIDTH * HEIGHT;
const I420: usize = LUMA * 3 / 2;

fn read(name: &str) -> Vec<u8> {
    std::fs::read(fixture(name)).unwrap()
}

#[tokio::test]
async fn both_demuxers_split_the_colour_and_alpha_streams_as_gst_does() {
    for codec in ["vp8", "vp9"] {
        let file = format!("{codec}_alpha_ffmpeg.webm");
        for demuxer in ["matroskademux", "matroskademux name=d d.video_0"] {
            let line = format!(
                "filesrc location={} ! {demuxer} ! codecalphademux name=a a.alpha ! {{sink}} a.src ! {{sink}}",
                fixture(&file)
            );
            let streams = try_launch_sinks(&line).await.unwrap();
            assert_eq!(streams[0].len(), FRAMES);
            assert_eq!(streams[1].len(), FRAMES);
            assert!(
                streams[0].concat() == read(&format!("{file}.alpha")),
                "{line}"
            );
            assert!(
                streams[1].concat() == read(&format!("{file}.color")),
                "{line}"
            );
        }
    }
}

#[tokio::test]
async fn combined_pictures_match_the_libvpx_decode() {
    let expected = read("vp9_alpha_ffmpeg.webm.yuva420p");
    let (pictures, _) = expected.as_chunks::<{ I420 + LUMA }>();
    let dir = std::env::temp_dir().join(format!("g2g-m2972-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| launch::launch_path(&dir.join(name));
    let color: Vec<u8> = pictures
        .iter()
        .flat_map(|picture| &picture[..I420])
        .copied()
        .collect();
    // the alpha decoder's I420 output, its chroma flat
    let alpha: Vec<u8> = pictures
        .iter()
        .flat_map(|picture| [&picture[I420..], &[0x80; I420 - LUMA]].concat())
        .collect();
    std::fs::write(path("color"), color).unwrap();
    std::fs::write(path("alpha"), alpha).unwrap();
    let raw = format!("format=I420 width={WIDTH} height={HEIGHT} framerate=25/1");
    // the alpha branch comes first, so the pad names decide which input is which
    let line = format!(
        "filesrc location={} ! rawvideoparse {raw} ! c.alpha \
         filesrc location={} ! rawvideoparse {raw} ! c.sink \
         alphacombine name=c ! {{sink}}",
        path("alpha"),
        path("color")
    );
    let combined = try_launch_sinks(&line).await.unwrap().remove(0);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(combined.len(), pictures.len());
    assert!(combined.concat() == expected);
}

fn frame_at(pts_ns: u64, byte: u8, len: usize) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(vec![byte; len], timing, 0))
}

fn gap_at(pts_ns: u64) -> PipelinePacket {
    PipelinePacket::Gap {
        pts_ns,
        duration_ns: 1,
    }
}

#[tokio::test]
async fn a_frame_waits_for_its_alpha_and_a_gap_repeats_the_last_one() {
    const COLOR: usize = 0;
    const ALPHA: usize = 1;
    let mut combine = AlphaCombine::new();
    let caps = Caps::RawVideo {
        format: RawVideoFormat::I420,
        width: Dim::Fixed(WIDTH as u32),
        height: Dim::Fixed(HEIGHT as u32),
        framerate: Rate::Any,
        interlace: Interlace::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    };
    for input in [COLOR, ALPHA] {
        combine.configure_pipeline(input, &caps).unwrap();
    }
    let mut out = collect_sink::CollectSink::default();
    let steps = [
        (ALPHA, gap_at(0), 0),
        (COLOR, frame_at(0, 1, I420), 1),
        (COLOR, frame_at(10, 1, I420), 1),
        (ALPHA, frame_at(10, 7, I420), 2),
        (ALPHA, frame_at(30, 9, I420), 2),
        (COLOR, frame_at(20, 1, I420), 3),
        (COLOR, frame_at(30, 1, I420), 4),
    ];
    for (input, packet, released) in steps {
        combine.process(input, packet, &mut out).await.unwrap();
        assert_eq!(pictures(&out).len(), released);
    }
    let caps = out.packets.iter().find_map(|packet| match packet {
        PipelinePacket::CapsChanged(caps) => Some(caps),
        _ => None,
    });
    assert!(matches!(
        caps,
        Some(Caps::RawVideo {
            format: RawVideoFormat::A420,
            width: Dim::Fixed(64),
            height: Dim::Fixed(48),
            ..
        })
    ));
    let alphas: Vec<u8> = pictures(&out).iter().map(|picture| picture[I420]).collect();
    assert_eq!(alphas, [0xFF, 7, 7, 9]);
}

fn pictures(out: &collect_sink::CollectSink) -> Vec<&[u8]> {
    out.packets
        .iter()
        .filter_map(|packet| match packet {
            PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
            _ => None,
        })
        .inspect(|picture| assert_eq!(picture.len(), I420 + LUMA))
        .collect()
}
