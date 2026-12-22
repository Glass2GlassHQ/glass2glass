// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "jpeg2000")]

use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, FrameTiming, G2gError, Interlace, OutputSink,
    PipelinePacket, PixelAspect, PropValue, PushOutcome, Rate, RawVideoFormat,
};
use g2g_plugins::jpeg2000dec::Jpeg2000Dec;
use g2g_plugins::jpeg2000enc::Jpeg2000Enc;
use g2g_plugins::stillparse::Jpeg2000Parse;

const WIDTH: u32 = 65;
const HEIGHT: u32 = 49;
const FRAMES_PER_SECOND: u32 = 24;

#[derive(Default)]
struct CaptureSink {
    caps: Vec<Caps>,
    frames: Vec<Vec<u8>>,
}

impl OutputSink for CaptureSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        match packet_slot.take().expect("poll_push without a packet") {
            PipelinePacket::CapsChanged(caps) => self.caps.push(caps),
            PipelinePacket::DataFrame(frame) => self
                .frames
                .push(frame.domain.as_system_slice().expect("system").to_vec()),
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn raw_caps(format: RawVideoFormat, framerate: Rate) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Fixed(WIDTH),
        height: Dim::Fixed(HEIGHT),
        framerate,
        interlace: Interlace::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

fn picture(format: RawVideoFormat) -> Vec<u8> {
    let bytes = format
        .unpadded_frame_bytes(WIDTH, HEIGHT)
        .expect("frame size") as usize;
    let smooth = |sample: usize| (sample * 5 + sample / WIDTH as usize * 3) as u32;
    if format.bytes_per_sample() == 1 {
        return (0..bytes).map(|sample| smooth(sample) as u8).collect();
    }
    let mask = (1u32 << format.bit_depth()) - 1;
    (0..bytes / 2)
        .flat_map(|sample| ((smooth(sample) & mask) as u16).to_le_bytes())
        .collect()
}

async fn run<E: AsyncElement>(element: &mut E, caps: &Caps, bytes: Vec<u8>) -> (Caps, Vec<u8>) {
    element.configure_pipeline(caps).expect("the caps fit");
    let mut sink = CaptureSink::default();
    let frame = Frame::from_system_bytes(bytes, FrameTiming::default(), 0);
    element
        .process(PipelinePacket::DataFrame(frame), &mut sink)
        .await
        .expect("the frame processes");
    (
        sink.caps.pop().expect("caps"),
        sink.frames.pop().expect("a frame"),
    )
}

fn set(encoder: &mut Jpeg2000Enc, name: &str, value: PropValue) {
    encoder.set_property(name, value).expect("a valid value");
}

fn film_rate() -> Rate {
    Rate::Fixed(FRAMES_PER_SECOND << 16)
}

#[tokio::test]
async fn lossless_pictures_come_back_unchanged() {
    use RawVideoFormat::*;
    for format in [
        I420, I422, I444, I420p10, I422p10, I444p10, I420p12, I422p12, I444p12, Rgb8, Rgba8,
        Gbr10Le,
    ] {
        let source = picture(format);
        let mut encoder = Jpeg2000Enc::new();
        let (coded_caps, codestream) =
            run(&mut encoder, &raw_caps(format, film_rate()), source.clone()).await;
        let (parsed_caps, parsed) = run(&mut Jpeg2000Parse::new(), &coded_caps, codestream).await;
        let (decoded_caps, decoded) = run(&mut Jpeg2000Dec::new(), &parsed_caps, parsed).await;
        assert!(
            matches!(decoded_caps, Caps::RawVideo { format: found, .. } if found == format),
            "{format:?} came back as {decoded_caps:?}"
        );
        assert!(decoded == source, "{format:?} differs");
    }
}

#[tokio::test]
async fn bitrate_bounds_every_picture() {
    const BITS_PER_SECOND: u64 = 400_000;
    let source = picture(RawVideoFormat::Rgb8);
    let mut encoder = Jpeg2000Enc::new().with_bitrate(BITS_PER_SECOND);
    let caps = raw_caps(RawVideoFormat::Rgb8, film_rate());
    let (_, codestream) = run(&mut encoder, &caps, source.clone()).await;
    let picture_bytes = (BITS_PER_SECOND / 8 / u64::from(FRAMES_PER_SECOND)) as usize;
    assert!(
        codestream.len() <= picture_bytes && codestream.len() * 10 > picture_bytes * 9,
        "{} bytes of {picture_bytes}",
        codestream.len()
    );

    let (_, lossless) = run(&mut Jpeg2000Enc::new(), &caps, source).await;
    assert!(lossless.len() > picture_bytes);
    let without_rate = encoder.configure_pipeline(&raw_caps(RawVideoFormat::Rgb8, Rate::Any));
    assert!(without_rate.is_err());
}

#[tokio::test]
async fn the_coding_properties_reach_the_codestream() {
    let mut encoder = Jpeg2000Enc::new();
    set(&mut encoder, "num-layers", PropValue::Uint(3));
    set(&mut encoder, "num-resolutions", PropValue::Uint(4));
    set(
        &mut encoder,
        "progression-order",
        PropValue::Str("rpcl".into()),
    );
    set(&mut encoder, "tile-width", PropValue::Uint(32));
    let caps = raw_caps(RawVideoFormat::I420, film_rate());
    let source = picture(RawVideoFormat::I420);
    let (coded_caps, codestream) = run(&mut encoder, &caps, source.clone()).await;

    let segment = |marker: [u8; 2]| {
        let at = codestream.windows(2).position(|pair| pair == marker);
        &codestream[at.expect("the segment")..]
    };
    let (image_size, coding_style) = (segment([0xFF, 0x51]), segment([0xFF, 0x52]));
    const RPCL: u8 = 2;
    assert_eq!(image_size[22..30], [0, 0, 0, 32, 0, 0, 0, HEIGHT as u8]);
    assert_eq!(coding_style[5], RPCL);
    assert_eq!(coding_style[6..8], [0, 3]);
    assert_eq!(coding_style[9], 3, "wavelet levels");
    let (_, decoded) = run(&mut Jpeg2000Dec::new(), &coded_caps, codestream).await;
    assert!(decoded == source);
}
