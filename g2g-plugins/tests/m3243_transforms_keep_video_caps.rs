// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/collect_sink.rs"]
mod collect_sink;
#[path = "common/element_in_a_graph.rs"]
mod element_in_a_graph;
#[path = "common/launch.rs"]
mod launch;
#[path = "common/scripted_source.rs"]
mod scripted_source;

use element_in_a_graph::sent_in_a_graph;
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::meta::Orientation;
use g2g_core::{
    AspectRatio, AsyncElement, Caps, Colorimetry, Dim, Interlace, PixelAspect, Rate, RawVideoFormat,
};
use g2g_plugins::aspectratiocrop::AspectRatioCrop;
use g2g_plugins::clockoverlay::ClockOverlay;
use g2g_plugins::colorspace::Colorspace;
use g2g_plugins::imagefreeze::ImageFreeze;
use g2g_plugins::timeoverlay::TimeOverlay;
use g2g_plugins::videobox::{Fill, VideoBox};
use g2g_plugins::videoconvert::VideoConvert;
use g2g_plugins::videocrop::VideoCrop;
use g2g_plugins::videoflip::VideoFlip;
use g2g_plugins::videoscale::VideoScale;

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const RATE: Rate = Rate::Fixed(25 << 16);

fn ratio(numerator: u32, denominator: u32) -> PixelAspect {
    PixelAspect::Exact(AspectRatio::new(numerator, denominator).unwrap())
}

// the pixel aspect of PAL at 4:3
fn pal() -> PixelAspect {
    ratio(16, 15)
}

fn tagged(format: RawVideoFormat, width: u32, height: u32, pixel_aspect: PixelAspect) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: RATE,
        interlace: Interlace::Interleaved,
        colorimetry: Colorimetry::BT709,
        pixel_aspect,
    }
}

// the caps in force when the element sends its first frame
async fn caps_of_the_first_frame(element: impl AsyncElement, input: Caps, bytes: usize) -> Caps {
    let picture = Frame::from_system_bytes(vec![0; bytes], FrameTiming::default(), 0);
    let sent = sent_in_a_graph(element, &input, vec![PipelinePacket::DataFrame(picture)]).await;
    let first_frame = sent
        .iter()
        .position(|packet| matches!(packet, PipelinePacket::DataFrame(_)))
        .expect("a frame");
    sent[..first_frame]
        .iter()
        .rev()
        .find_map(|packet| match packet {
            PipelinePacket::CapsChanged(caps) => Some(caps.clone()),
            _ => None,
        })
        .expect("caps ahead of the frame")
}

async fn assert_nv12_output(
    element: impl AsyncElement,
    width: u32,
    height: u32,
    pixel_aspect: PixelAspect,
) {
    let input = tagged(RawVideoFormat::Nv12, WIDTH, HEIGHT, pal());
    let bytes = (WIDTH * HEIGHT * 3 / 2) as usize;
    assert_eq!(
        caps_of_the_first_frame(element, input, bytes).await,
        tagged(RawVideoFormat::Nv12, width, height, pixel_aspect)
    );
}

async fn assert_rgba_output(element: impl AsyncElement, width: u32, height: u32) {
    let input = tagged(RawVideoFormat::Rgba8, WIDTH, HEIGHT, pal());
    let bytes = (WIDTH * HEIGHT * 4) as usize;
    assert_eq!(
        caps_of_the_first_frame(element, input, bytes).await,
        tagged(RawVideoFormat::Rgba8, width, height, pal())
    );
}

#[tokio::test]
async fn geometry_elements_keep_the_colour_and_the_scan() {
    assert_nv12_output(VideoScale::new(32, 48), 32, 48, ratio(32, 15)).await;
    assert_nv12_output(VideoCrop::new(8, 8, 0, 16), 48, 32, pal()).await;
    assert_nv12_output(
        AspectRatioCrop::new().with_aspect_ratio(1, 1),
        48,
        48,
        pal(),
    )
    .await;
    assert_rgba_output(
        VideoBox::new().with_borders(4, 4, 8, 8, Fill::Black),
        80,
        56,
    )
    .await;
}

#[tokio::test]
async fn a_quarter_turn_also_turns_the_pixels() {
    let flip = |method| VideoFlip::new(method);
    assert_nv12_output(flip(Orientation::Rotate90Cw), HEIGHT, WIDTH, ratio(15, 16)).await;
    assert_nv12_output(flip(Orientation::Rotate180), WIDTH, HEIGHT, pal()).await;
}

#[tokio::test]
async fn overlays_and_a_freeze_keep_the_video_caps() {
    assert_rgba_output(TimeOverlay::new(), WIDTH, HEIGHT).await;
    assert_rgba_output(ClockOverlay::new(), WIDTH, HEIGHT).await;
    let freeze = ImageFreeze::new().with_framerate(25, 1).with_num_buffers(1);
    assert_rgba_output(freeze, WIDTH, HEIGHT).await;
}

#[cfg(feature = "analytics")]
#[tokio::test]
async fn trackcrop_keeps_the_video_caps() {
    let crop = g2g_plugins::trackcrop::TrackCrop::new(16, 24);
    assert_nv12_output(crop, 16, 24, pal()).await;
}

#[tokio::test]
async fn converters_keep_the_scan() {
    let input = || tagged(RawVideoFormat::Nv12, WIDTH, HEIGHT, pal());
    let bytes = (WIDTH * HEIGHT * 3 / 2) as usize;
    assert_eq!(
        caps_of_the_first_frame(VideoConvert::new(RawVideoFormat::I420), input(), bytes).await,
        tagged(RawVideoFormat::I420, WIDTH, HEIGHT, pal())
    );
    let caps = caps_of_the_first_frame(Colorspace::to(Colorimetry::BT601), input(), bytes).await;
    assert!(
        matches!(
            caps,
            Caps::RawVideo {
                interlace: Interlace::Interleaved,
                ..
            }
        ),
        "{caps:?}"
    );
}

// the middle of the top row, which is in the green bar
async fn middle_pixel(element: &str, width: usize) -> [u8; 4] {
    let line = format!(
        "videotestsrc num-buffers=1 pattern=smpte ! video/x-raw,format=RGBA,width=64,height=48 \
         ! videoconvert ! video/x-raw,format=NV12,colorimetry=bt709 ! {element} \
         ! videoconvert ! video/x-raw,format=RGBA"
    );
    let picture = launch::launch(&line).await.remove(0);
    picture.as_chunks::<4>().0[width / 2]
}

#[tokio::test]
async fn green_stays_green_behind_a_geometry_element() {
    let green = middle_pixel("identity", 64).await;
    assert!(
        green[1] > 150 && green[0] < 10 && green[2] < 10,
        "{green:?}"
    );
    for (element, width) in [
        ("videoscale ! video/x-raw,width=32,height=24", 32),
        ("videocrop left=8 right=8", 48),
        ("videoflip method=horizontal-flip", 64),
    ] {
        assert_eq!(middle_pixel(element, width).await, green, "{element}");
    }
}

#[cfg(all(feature = "png", feature = "mjpeg", feature = "mjpeg-encode"))]
#[tokio::test]
async fn still_codecs_keep_the_pixel_aspect() {
    use g2g_plugins::mjpegenc::MjpegEnc;
    use g2g_plugins::pngdec::PngDec;
    use g2g_plugins::pngenc::PngEnc;
    use g2g_plugins::pnm::{PnmDec, PnmEnc};

    async fn first_output(
        element: impl AsyncElement,
        caps: &Caps,
        bytes: Vec<u8>,
    ) -> (PixelAspect, Caps, Vec<u8>) {
        let picture = Frame::from_system_bytes(bytes, FrameTiming::default(), 0);
        let sent = sent_in_a_graph(element, caps, vec![PipelinePacket::DataFrame(picture)]).await;
        let mut output = None;
        for packet in sent {
            match packet {
                PipelinePacket::CapsChanged(caps) => output = Some(caps),
                PipelinePacket::DataFrame(frame) => {
                    let caps = output.expect("caps ahead of the frame");
                    let (Caps::RawVideo { pixel_aspect, .. }
                    | Caps::CompressedVideo { pixel_aspect, .. }) = &caps
                    else {
                        panic!("video caps, not {caps:?}");
                    };
                    let bytes = frame.domain.as_system_slice().unwrap().to_vec();
                    return (*pixel_aspect, caps, bytes);
                }
                _ => {}
            }
        }
        panic!("no frame");
    }

    let input = tagged(RawVideoFormat::Rgba8, WIDTH, HEIGHT, pal());
    let picture = vec![0; (WIDTH * HEIGHT * 4) as usize];
    let (encoded, png, file) = first_output(PngEnc::new(), &input, picture.clone()).await;
    assert_eq!(encoded, pal());
    assert_eq!(first_output(PngDec::new(), &png, file).await.0, pal());
    let (encoded, pnm, file) = first_output(PnmEnc::new(), &input, picture.clone()).await;
    assert_eq!(encoded, pal());
    assert_eq!(first_output(PnmDec::new(), &pnm, file).await.0, pal());
    assert_eq!(
        first_output(MjpegEnc::new(), &input, picture).await.0,
        pal()
    );
}
