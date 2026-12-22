// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// The fixture is 40 frames of testsrc2 at 322x182, 25 fps, encoded by libvvenc
// (ffmpeg -pix_fmt yuv420p10le -c:v libvvenc -preset faster -qp 45
// -vvenc-params sdr=sdr_709): Main 10, an IDR with leading pictures, six
// sub-layers, a conformance window, and HRD timing plus a VUI in the SPS.
#![cfg(feature = "std")]

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{
    AspectRatio, AsyncElement, BitstreamAlignment, Caps, Colorimetry, Dim, G2gError, OutputSink,
    PixelAspect, PushOutcome, Rate, VideoCodec,
};
use g2g_plugins::h266parse::{H266Codec, H266Parse};
use g2g_plugins::nalparse::NalCodec;

const FIXTURE: &[u8] = include_bytes!("fixtures/h266_322x182_main10.266");
const FRAMES: u64 = 40;
const FRAME_PERIOD_NS: u64 = 40_000_000;
// CICP 1 for the primaries, transfer and matrix, limited range
const BT709: u8 = 1;

#[derive(Default)]
struct CaptureSink {
    caps: Vec<Caps>,
    frames: Vec<FrameTiming>,
}

impl OutputSink for CaptureSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        match packet_slot.take().expect("poll_push without a packet") {
            PipelinePacket::DataFrame(frame) => self.frames.push(frame.timing),
            PipelinePacket::CapsChanged(caps) => self.caps.push(caps),
            _ => {}
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn any_h266() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::H266,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    }
}

#[tokio::test]
async fn reframes_pictures_and_stamps_them_in_display_order() {
    let mut parse = H266Parse::reframing();
    parse.configure_pipeline(&any_h266()).unwrap();
    let mut sink = CaptureSink::default();
    // uneven chunks split access units and NAL units across buffers
    for (seq, chunk) in FIXTURE.chunks(777).enumerate() {
        let frame = Frame::from_system_bytes(chunk.to_vec(), FrameTiming::default(), seq as u64);
        parse
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
    }
    parse.process(PipelinePacket::Eos, &mut sink).await.unwrap();

    assert_eq!(
        sink.caps,
        vec![Caps::CompressedVideo {
            codec: VideoCodec::H266,
            width: Dim::Fixed(322),
            height: Dim::Fixed(182),
            framerate: Rate::Fixed(25 << 16),
            colorimetry: Colorimetry::from_cicp(BT709, BT709, BT709, false),
            pixel_aspect: PixelAspect::Exact(AspectRatio::new(1, 1).unwrap()),
            alignment: BitstreamAlignment::AccessUnit,
        }]
    );
    assert_eq!(sink.frames.len() as u64, FRAMES, "one buffer per picture");
    let keyframes: Vec<bool> = sink.frames.iter().map(|timing| timing.keyframe).collect();
    assert!(keyframes[0], "the IDR opens the stream");
    assert_eq!(keyframes.iter().filter(|&&key| key).count(), 1);
    // the IDR is coded first and shown 24th, its leading pictures fill the slots before it
    let mut pts: Vec<u64> = sink.frames.iter().map(|timing| timing.pts_ns).collect();
    assert_eq!(pts[0], 23 * FRAME_PERIOD_NS);
    pts.sort_unstable();
    let display_grid: Vec<u64> = (0..FRAMES).map(|frame| frame * FRAME_PERIOD_NS).collect();
    assert_eq!(pts, display_grid);
}

#[test]
fn typefind_names_the_stream_with_its_picture_size() {
    let caps = g2g_plugins::typefind::sniff_caps(FIXTURE).expect("a VVC stream");
    let Caps::CompressedVideo {
        codec,
        width,
        height,
        ..
    } = caps
    else {
        panic!("compressed video, got {caps:?}");
    };
    assert_eq!(codec, VideoCodec::H266);
    assert_eq!((width, height), (Dim::Fixed(322), Dim::Fixed(182)));
}

#[test]
fn damaged_parameter_sets_fail_the_parse_without_panicking() {
    let first_slice = FIXTURE
        .windows(5)
        .position(|window| window[..3] == [0, 0, 1] && window[4] >> 3 == 7)
        .expect("an IDR slice");
    let parameter_sets = &FIXTURE[..first_slice];
    assert!(H266Codec::extract_sps_info(parameter_sets).is_some());
    for end in 0..parameter_sets.len() {
        let _ = H266Codec::extract_sps_info(&parameter_sets[..end]);
    }
    for at in 0..parameter_sets.len() {
        for value in [0x00, 0xFF] {
            let mut damaged = parameter_sets.to_vec();
            damaged[at] = value;
            let _ = H266Codec::extract_sps_info(&damaged);
        }
    }
}
