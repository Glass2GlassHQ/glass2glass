// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
use collect_sink::CollectSink;

use g2g_core::caps_parse::parse_raw_format;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::runtime::{parse_launch, run_graph};
use g2g_core::wire::{raw_format_from_u8, raw_format_to_u8};
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, Interlace, MatrixCoefficients, PipelineClock,
    PixelAspect, PropValue, Rate, RawVideoFormat,
};
use g2g_plugins::registry::default_registry;
use g2g_plugins::smptealpha::SmpteAlpha;
use g2g_plugins::videoconvert::VideoConvert;

const WIDTH: usize = 8;

fn raw_caps(format: RawVideoFormat, height: usize, matrix: MatrixCoefficients) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(WIDTH as u32),
        height: Dim::Fixed(height as u32),
        framerate: Rate::Fixed(1 << 16),
        interlace: Interlace::Progressive,
        colorimetry: Colorimetry {
            matrix,
            ..Colorimetry::UNKNOWN
        },
        pixel_aspect: PixelAspect::Any,
    }
}

async fn one_frame<E: AsyncElement>(element: &mut E, pixels: &[u8]) -> (Caps, Vec<u8>) {
    let frame = Frame::from_system_bytes(pixels.to_vec(), FrameTiming::default(), 0);
    let mut out = CollectSink::default();
    element
        .process(PipelinePacket::DataFrame(frame), &mut out)
        .await
        .unwrap();
    let [PipelinePacket::CapsChanged(caps), PipelinePacket::DataFrame(frame)] =
        out.packets.as_slice()
    else {
        panic!("one caps packet and one frame");
    };
    let pixels = frame.domain.as_system_slice().unwrap().to_vec();
    (caps.clone(), pixels)
}

async fn alphacolor(
    from: RawVideoFormat,
    to: RawVideoFormat,
    matrix: MatrixCoefficients,
    pixels: &[u8],
) -> Vec<u8> {
    let mut element = VideoConvert::alphacolor();
    element
        .configure_pipeline(&raw_caps(from, 1, matrix))
        .unwrap();
    element.configure_output(&raw_caps(to, 1, matrix)).unwrap();
    let (caps, converted) = one_frame(&mut element, pixels).await;
    assert!(matches!(caps, Caps::RawVideo { format, .. } if format == to));
    converted
}

const RGBA: [u8; 4 * WIDTH] = [
    255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0, 255, 255, 255, 7, 0, 0, 0, 9, 18, 200, 77, 99,
    200, 30, 140, 250, 128, 128, 128, 64,
];

// `alphacolor` of gst-launch-1.0 1.28 over the RGBA row above
#[tokio::test]
async fn ayuv_matches_gstreamer_in_both_matrices() {
    const ROUNDING: u8 = 1;
    let recorded: [(MatrixCoefficients, [u8; 4 * WIDTH]); 2] = [
        (
            MatrixCoefficients::Bt601,
            [
                255, 81, 90, 239, 128, 144, 54, 34, 0, 40, 239, 110, 7, 235, 128, 128, 9, 16, 128,
                128, 99, 128, 101, 57, 250, 96, 150, 194, 64, 126, 128, 128,
            ],
        ),
        (
            MatrixCoefficients::Bt709,
            [
                255, 62, 102, 239, 128, 172, 41, 26, 0, 31, 239, 118, 7, 235, 127, 128, 9, 16, 128,
                128, 99, 146, 91, 53, 250, 79, 158, 198, 64, 126, 127, 128,
            ],
        ),
    ];
    let (rgba, ayuv) = (RawVideoFormat::Rgba8, RawVideoFormat::Ayuv);
    for (matrix, gst) in recorded {
        let ours = alphacolor(rgba, ayuv, matrix, &RGBA).await;
        for (index, (ours, gst)) in ours.iter().zip(gst).enumerate() {
            assert!(
                ours.abs_diff(gst) <= ROUNDING,
                "{matrix:?} byte {index}: {ours}, gst {gst}"
            );
        }
        let back = alphacolor(ayuv, rgba, matrix, &ours).await;
        for (index, (back, original)) in back.iter().zip(RGBA).enumerate() {
            assert!(back.abs_diff(original) <= 4, "{matrix:?} byte {index}");
        }
        let alpha = |pixels: &[u8], at: usize| -> Vec<u8> {
            pixels.iter().skip(at).step_by(4).copied().collect()
        };
        assert_eq!(alpha(&ours, 0), alpha(&RGBA, 3));
        assert_eq!(alpha(&back, 3), alpha(&RGBA, 3));
    }
}

#[tokio::test]
async fn rgb_orders_swap_without_loss() {
    let argb = alphacolor(
        RawVideoFormat::Rgba8,
        RawVideoFormat::Argb8,
        MatrixCoefficients::Unknown,
        &RGBA,
    )
    .await;
    assert_eq!(argb[..8], [255, 255, 0, 0, 128, 0, 255, 0]);
}

#[test]
fn a_format_without_alpha_is_refused() {
    let caps = raw_caps(RawVideoFormat::I420, 1, MatrixCoefficients::Unknown);
    let mut element = VideoConvert::alphacolor();
    assert!(element.intercept_caps(&caps).is_err());
    assert!(element.configure_pipeline(&caps).is_err());
}

#[test]
fn ayuv_has_gstreamers_name_and_a_wire_code() {
    assert_eq!(parse_raw_format("AYUV"), Some(RawVideoFormat::Ayuv));
    assert_eq!(RawVideoFormat::Ayuv.gst_name(), "AYUV");
    assert_eq!(RawVideoFormat::Ayuv.unpadded_frame_bytes(5, 3), Some(60));
    let code = raw_format_to_u8(RawVideoFormat::Ayuv);
    assert_eq!(raw_format_from_u8(code).unwrap(), RawVideoFormat::Ayuv);
}

// gst-launch-1.0 1.28 `smptealpha position=0.25 border=16384 ! video/x-raw,format=AYUV`
#[tokio::test]
async fn smptealpha_gives_i420_an_alpha_channel_as_gstreamer_does() {
    const HEIGHT: usize = 4;
    const EDGE_ALPHA: [u8; WIDTH] = [0, 63, 191, 255, 255, 255, 255, 255];
    let luma = (0..WIDTH * HEIGHT).map(|index| 20 + 6 * index as u8);
    let i420: Vec<u8> = luma.chain(60..68).chain(200..208).collect();
    let expected: Vec<u8> = (0..WIDTH * HEIGHT)
        .flat_map(|index| {
            let (x, y) = (index % WIDTH, index / WIDTH);
            let chroma = (y / 2 * WIDTH / 2 + x / 2) as u8;
            [
                EDGE_ALPHA[x],
                20 + 6 * index as u8,
                60 + chroma,
                200 + chroma,
            ]
        })
        .collect();
    let mut element = SmpteAlpha::new().with_position(0.25);
    element
        .set_property("border", PropValue::Int(16384))
        .unwrap();
    let matrix = MatrixCoefficients::Bt709;
    element
        .configure_pipeline(&raw_caps(RawVideoFormat::I420, HEIGHT, matrix))
        .unwrap();
    let (caps, pixels) = one_frame(&mut element, &i420).await;
    assert_eq!(caps, raw_caps(RawVideoFormat::Ayuv, HEIGHT, matrix));
    assert_eq!(pixels, expected);
}

struct ZeroClock;
impl PipelineClock for ZeroClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

#[tokio::test]
async fn a_launch_line_wipes_i420_into_rgba() {
    let path = std::env::temp_dir().join(format!("m3102-{}.rgba", std::process::id()));
    let line = format!(
        "videotestsrc num-buffers=1 ! video/x-raw,format=I420,width=16,height=4,framerate=1/1 \
         ! smptealpha position=0.5 ! alphacolor ! video/x-raw,format=RGBA ! filesink location={}",
        path.to_str().unwrap().replace('\\', "/")
    );
    let graph = parse_launch(&default_registry(), &line).unwrap();
    run_graph(graph, &ZeroClock, 4).await.unwrap();
    let written = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(written.len(), 16 * 4 * 4);
    let alpha: Vec<u8> = written[..64].iter().skip(3).step_by(4).copied().collect();
    assert_eq!(alpha, [[0; 8], [255; 8]].concat());
}
