// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::dav1d_api_decoder::dav1d_api_decoder;
use crate::dav2d;

dav1d_api_decoder!(
    element: Dav2dDec,
    backend: dav2d,
    codec: Av2,
    output_formats: [I420, I420p10, I422, I422p10, I444, I444p10],
    signal_end_of_stream: Decoder::signal_end_of_stream,
    long_name: "AV2 decoder (dav2d)",
    description: "Decodes AV2 to planar YUV at 8 or 10 bits via libdav2d",
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conformance::fnv1a_64;
    use crate::testutil::{data_bytes, first_caps, run};

    fn av2_caps() -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::Av2,
            width: Dim::Fixed(66),
            height: Dim::Fixed(70),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    #[test]
    fn decodes_the_same_samples_as_avmdec() {
        for (stream, expected_format, bytes_per_picture, avmdec_digest) in [
            (
                include_bytes!("../tests/fixtures/av2_66x70.obu").as_slice(),
                RawVideoFormat::I420,
                6930,
                0xaa4b_7603_a703_7da1,
            ),
            (
                include_bytes!("../tests/fixtures/av2_66x70_422_10bit.obu").as_slice(),
                RawVideoFormat::I422p10,
                18480,
                0x4482_21b4_da4f_9c4f,
            ),
        ] {
            let decoded = run(&mut Dav2dDec::new(), &av2_caps(), &[stream]);
            let Some(Caps::RawVideo {
                format,
                width: Dim::Fixed(66),
                height: Dim::Fixed(70),
                ..
            }) = first_caps(&decoded.packets)
            else {
                panic!("66x70 raw video caps");
            };
            assert_eq!(format, expected_format);
            let samples = data_bytes(&decoded.packets);
            assert_eq!(samples.len(), 12 * bytes_per_picture, "{format:?}");
            assert_eq!(fnv1a_64(&samples), avmdec_digest, "{format:?}");
        }
    }

    #[test]
    fn decoding_continues_past_a_corrupt_stream() {
        let stream = include_bytes!("../tests/fixtures/av2_66x70.obu").as_slice();
        let cut_short = &stream[..stream.len() / 2];
        let inverted: Vec<u8> = stream.iter().map(|byte| !byte).collect();
        let decoded = run(
            &mut Dav2dDec::new(),
            &av2_caps(),
            &[cut_short, &inverted, &[], stream],
        );
        let intact = run(&mut Dav2dDec::new(), &av2_caps(), &[stream]);
        assert!(data_bytes(&decoded.packets).ends_with(&data_bytes(&intact.packets)));
    }

    #[cfg(feature = "svt-av2")]
    mod with_svtav2enc {
        use super::*;
        use crate::svtav2enc::SvtAv2Enc;
        use crate::testutil::{frame, run_packets};
        use g2g_core::PropValue;

        const FRAME_NS: u64 = 40_000_000;
        const PICTURES: u64 = 40;

        fn every_pts() -> Vec<u64> {
            const LATE_PICTURE_NS: u64 = 7_000_000;
            (0..PICTURES)
                .map(|number| number * FRAME_NS + number % 3 * LATE_PICTURE_NS)
                .collect()
        }

        fn encode(parameters: &str) -> Vec<PipelinePacket> {
            let mut encoder = SvtAv2Enc::new();
            for (name, value) in [
                ("parameters-string", PropValue::Str(parameters.into())),
                ("intra-period-length", PropValue::Int(24)),
            ] {
                encoder.set_property(name, value).unwrap();
            }
            let caps = Caps::RawVideo {
                format: RawVideoFormat::I420,
                width: Dim::Fixed(64),
                height: Dim::Fixed(64),
                framerate: Rate::Fixed(25 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
            };
            let pictures = (0..PICTURES).zip(every_pts()).map(|(number, pts_ns)| {
                let luma = (0..64 * 64).map(|at| (at % 64 * 3 + at / 64 + number * 5) as u8);
                let mut picture = frame(luma.chain([128; 64 * 32]).collect());
                picture.timing.pts_ns = pts_ns;
                PipelinePacket::DataFrame(picture)
            });
            run_packets(&mut encoder, &caps, pictures).packets
        }

        fn pts(packets: &[PipelinePacket]) -> Vec<u64> {
            let frame_pts = |packet: &PipelinePacket| match packet {
                PipelinePacket::DataFrame(frame) => Some(frame.timing.pts_ns),
                _ => None,
            };
            packets.iter().filter_map(frame_pts).collect()
        }

        fn decode(packets: Vec<PipelinePacket>) -> Vec<PipelinePacket> {
            let stream = packets
                .into_iter()
                .filter(|packet| !matches!(packet, PipelinePacket::Eos));
            run_packets(&mut Dav2dDec::new(), &av2_caps(), stream).packets
        }

        #[test]
        fn every_picture_comes_back_at_its_own_pts() {
            for (parameters, is_reordered) in [("pred-struct=2", true), ("pred-struct=1", false)] {
                let units = encode(parameters);
                let mut unit_pts = pts(&units);
                assert_eq!(!unit_pts.is_sorted(), is_reordered, "{parameters}");
                unit_pts.sort_unstable();
                assert_eq!(unit_pts, every_pts(), "{parameters}");
                assert_eq!(pts(&decode(units)), every_pts(), "{parameters}");
            }
        }

        #[test]
        fn each_picture_has_the_duration_and_keyframe_flag_of_its_unit() {
            let mut units = encode("pred-struct=2");
            for packet in &mut units {
                if let PipelinePacket::DataFrame(unit) = packet {
                    unit.timing.duration_ns = unit.timing.pts_ns + 1;
                }
            }
            let timings = |packets: &[PipelinePacket]| {
                let timing = |packet: &PipelinePacket| match packet {
                    PipelinePacket::DataFrame(Frame { timing, .. }) => {
                        Some((timing.pts_ns, timing.duration_ns, timing.keyframe))
                    }
                    _ => None,
                };
                packets.iter().filter_map(timing).collect::<Vec<_>>()
            };
            let mut expected = timings(&units);
            expected.sort_unstable();
            assert!(expected.iter().any(|(.., keyframe)| !keyframe));
            assert_eq!(timings(&decode(units)), expected);
        }

        #[test]
        fn a_flush_drops_the_pictures_from_before_it() {
            let restarted = encode("pred-struct=2");
            let last_unit = pts(&restarted).len() / 2;
            let before_flush = encode("pred-struct=2")
                .into_iter()
                .filter(|packet| matches!(packet, PipelinePacket::DataFrame(_)))
                .take(last_unit);
            let packets = before_flush
                .chain([PipelinePacket::Flush])
                .chain(restarted)
                .collect();
            let decoded = decode(packets);
            let flush = decoded
                .iter()
                .position(|packet| matches!(packet, PipelinePacket::Flush))
                .expect("the decoder forwards the Flush");
            assert_eq!(pts(&decoded[flush..]), every_pts());
        }
    }
}
