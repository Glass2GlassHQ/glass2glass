// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "std")]

#[path = "common/mxf_klvs.rs"]
mod mxf_klvs;
use mxf_klvs::{header_set, item, klvs, Written};

use g2g_core::{
    AudioFormat, BitstreamAlignment, Caps, ChannelLayout, Colorimetry, Dim, Frame, FrameTiming,
    G2gError, MultiInputElement, PipelinePacket, PixelAspect, PropValue, Rate, VideoCodec,
};
use g2g_plugins::mxfmux::MxfMux;

const GRID: usize = 512;
const SYSTEM_ITEM: [u8; 4] = [0x04, 0x01, 0x01, 0x00];
const PICTURE_ITEM: [u8; 4] = [0x05, 0x01, 0x01, 0x01];
const SOUND_ITEM: [u8; 4] = [0x06, 0x01, 0x10, 0x01];
const COMPONENT_VIDEO_DESCRIPTOR: u8 = 0x28;
const GENERIC_SOUND_DESCRIPTOR: u8 = 0x42;
const MULTIPLE_DESCRIPTOR: u8 = 0x44;

#[derive(Clone, Copy)]
struct Raster {
    lines: u32,
    shown_lines: u32,
    frame_rate_code: u8,
    framerate_q16: u32,
    frame_ns: u64,
    samples_per_second: u64,
}

const PAL: Raster = Raster {
    lines: 608,
    shown_lines: 576,
    frame_rate_code: 3,
    framerate_q16: 25 << 16,
    frame_ns: 40_000_000,
    samples_per_second: 48_000,
};
const NTSC: Raster = Raster {
    lines: 512,
    shown_lines: 486,
    frame_rate_code: 4,
    framerate_q16: 1_964_115,
    frame_ns: 33_366_666,
    samples_per_second: 48_000,
};

// the headers of an I-picture of the 4:2:2 profile at main level, 4:3
fn picture(raster: Raster, megabits: u32) -> Vec<u8> {
    let size = 720 << 12 | raster.lines;
    let mut picture = vec![0, 0, 1, 0xB3];
    picture.extend_from_slice(&size.to_be_bytes()[1..]);
    picture.push(2 << 4 | raster.frame_rate_code);
    picture.extend_from_slice(&((megabits * 2500) << 14 | 1 << 13).to_be_bytes());
    picture.extend_from_slice(&[0, 0, 1, 0xB5, 0x18, 0x54, 0, 1, 0, 0]);
    picture.extend_from_slice(&[0, 0, 1, 0, 0, 8, 0, 0]);
    picture.extend_from_slice(&[0, 0, 1, 1, 0x13, 0xF8, 0x7D]);
    picture
}

struct Sound {
    format: AudioFormat,
    channels: u8,
    // the samples of one channel, the same in every other one
    first_bytes: Vec<u8>,
}

fn frame(bytes: Vec<u8>, pts_ns: u64, keyframe: bool) -> PipelinePacket {
    let timing = FrameTiming {
        pts_ns,
        dts_ns: pts_ns,
        keyframe,
        ..FrameTiming::default()
    };
    PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0))
}

async fn muxed(
    raster: Raster,
    pictures: Vec<(Vec<u8>, bool)>,
    sounds: &[Sound],
) -> Result<Vec<u8>, G2gError> {
    let mut mux = MxfMux::new(1 + sounds.len());
    mux.set_property("d-10", PropValue::Bool(true)).unwrap();
    mux.configure_pipeline(
        0,
        &Caps::CompressedVideo {
            codec: VideoCodec::Mpeg2,
            width: Dim::Fixed(720),
            // what mxfdemux states for a D-10 file
            height: Dim::Fixed(raster.shown_lines),
            framerate: Rate::Fixed(raster.framerate_q16),
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            alignment: BitstreamAlignment::Unspecified,
        },
    )?;
    let mut written = Written::default();
    for (input, sound) in (1..).zip(sounds) {
        mux.configure_pipeline(
            input,
            &Caps::Audio {
                format: sound.format,
                channels: sound.channels,
                sample_rate: 48_000,
                channel_layout: ChannelLayout::UNSPECIFIED,
            },
        )?;
    }
    for (input, sound) in (1..).zip(sounds) {
        mux.process(
            input,
            frame(sound.first_bytes.clone(), 0, true),
            &mut written,
        )
        .await?;
    }
    for (index, (picture, keyframe)) in (0..).zip(pictures) {
        let packet = frame(picture, index * raster.frame_ns, keyframe);
        mux.process(0, packet, &mut written).await?;
    }
    for input in 0..=sounds.len() {
        mux.process(input, PipelinePacket::Eos, &mut written)
            .await?;
    }
    Ok(written.0)
}

fn is_essence(key: &[u8], item: [u8; 4]) -> bool {
    key[8..12] == [0x0d, 0x01, 0x03, 0x01] && key[12..] == item
}

fn index_segments(file: &[u8]) -> Vec<Vec<u8>> {
    klvs(file)
        .iter()
        .filter(|(_, key, _)| key[4..6] == [0x02, 0x53] && key[12..14] == [1, 0x10])
        .map(|(_, _, value)| value.to_vec())
        .collect()
}

#[tokio::test]
async fn every_edit_unit_has_one_size_on_the_grid() {
    let samples: Vec<u8> = (0..3 * 1920u32)
        .flat_map(|sample| {
            let [low, middle, high, _] = (sample * 256 + 0x12).to_le_bytes();
            [low, middle, high, 0, 0, 0x40]
        })
        .collect();
    let sound = Sound {
        format: AudioFormat::PcmS24Le,
        channels: 2,
        first_bytes: samples,
    };
    let pictures = vec![(picture(PAL, 50), true); 3];
    let file = muxed(PAL, pictures, &[sound]).await.unwrap();
    let all = klvs(&file);

    let at = |wanted: [u8; 4]| -> Vec<usize> {
        all.iter()
            .filter(|(_, key, _)| is_essence(key, wanted))
            .map(|(at, _, _)| *at)
            .collect()
    };
    let (systems, pictures, sounds) = (at(SYSTEM_ITEM), at(PICTURE_ITEM), at(SOUND_ITEM));
    // the content package ffmpeg writes for the same operating point
    const UNIT_BYTES: usize = 0x4c600;
    for unit in 0..3 {
        assert_eq!(systems[unit], systems[0] + unit * UNIT_BYTES);
        assert_eq!(pictures[unit], systems[unit] + 0x200);
        assert_eq!(sounds[unit], systems[unit] + 0x3d400);
        assert_eq!(systems[unit] % GRID, 0);
    }
    for (partition, _, value) in all
        .iter()
        .filter(|(_, key, _)| key[4..13] == PARTITION && (2..=4).contains(&key[13]))
    {
        assert_eq!(partition % GRID, 0);
        assert_eq!(value[4..8], (GRID as u32).to_be_bytes());
    }

    // in the header and again in the footer
    let segments = index_segments(&file);
    assert_eq!(segments.len(), 2);
    for segment in &segments {
        assert_eq!(
            item(segment, 0x3f05),
            Some((UNIT_BYTES as u32).to_be_bytes().as_slice())
        );
        let deltas = [
            [0, 0, 0, 3, 0, 0, 0, 6].as_slice(),
            &[0, 0, 0, 0, 0, 0],
            &[0, 0, 0, 0, 2, 0],
            &[0, 0, 0, 3, 0xd4, 0],
        ]
        .concat();
        assert_eq!(item(segment, 0x3f09), Some(deltas.as_slice()));
    }

    let value_at = |wanted: usize| all.iter().find(|(at, _, _)| *at == wanted).unwrap().2;
    let stored = value_at(pictures[2]);
    assert_eq!(stored.len(), 250_000);
    let coded = picture(PAL, 50);
    assert!(stored[..coded.len()] == coded && stored[coded.len()..].iter().all(|b| *b == 0));

    let element = value_at(sounds[1]);
    // no five-frame sequence, 1920 samples, channels 1 and 2 valid
    assert_eq!(element[..4], [0, 0x80, 0x07, 0b11]);
    assert_eq!(element.len(), 4 + 1920 * 8 * 4);
    let word = |at: usize| u32::from_le_bytes(element[4 + at * 4..][..4].try_into().unwrap());
    assert_eq!(word(0), (1920 * 256 + 0x12) << 4);
    assert_eq!(word(1), 0x40_0000 << 4 | 1);
    assert_eq!(word(7), 7);

    let system = value_at(systems[2]);
    // a label, a picture and a sound, 25 packages a second, package 2
    assert_eq!(system[..7], [0x4c, 4, 0, 0, 0, 0, 2]);
    let descriptor = header_set(&file, COMPONENT_VIDEO_DESCRIPTOR).unwrap();
    assert_eq!(item(&descriptor, 0x3004), Some(&system[7..23]));
    // stored and shown field heights, and the first line shown
    for (tag, lines) in [(0x3202, 304u32), (0x3208, 288), (0x320b, 16)] {
        assert_eq!(item(&descriptor, tag), Some(lines.to_be_bytes().as_slice()));
    }
    assert_eq!(
        item(&descriptor, 0x320e),
        Some([0, 0, 0, 4, 0, 0, 0, 3].as_slice())
    );
    let sound = header_set(&file, GENERIC_SOUND_DESCRIPTOR).unwrap();
    let multiple = header_set(&file, MULTIPLE_DESCRIPTOR).unwrap();
    for descriptor in [&sound, &multiple] {
        assert_eq!(item(descriptor, 0x3004), Some(&system[7..23]));
    }
    assert_eq!(item(&sound, 0x3d07), Some([0, 0, 0, 4].as_slice()));
}

const PARTITION: [u8; 9] = [0x02, 0x05, 0x01, 0x01, 0x0d, 0x01, 0x02, 0x01, 0x01];

#[tokio::test]
async fn ntsc_sound_counts_its_five_frame_sequence() {
    let samples = (NTSC.samples_per_second / 4) as usize;
    let sound = Sound {
        format: AudioFormat::PcmS16Le,
        channels: 6,
        first_bytes: vec![1; samples * 6 * 2],
    };
    let pictures = vec![(picture(NTSC, 30), true); 6];
    let file = muxed(NTSC, pictures, &[sound]).await.unwrap();
    let all = klvs(&file);
    let elements: Vec<(u8, u16)> = all
        .iter()
        .filter(|(_, key, _)| is_essence(key, SOUND_ITEM))
        .map(|(_, _, value)| (value[0], u16::from_le_bytes([value[1], value[2]])))
        .collect();
    // SMPTE ST 331 7.1
    assert_eq!(
        elements,
        [
            (1, 1602),
            (2, 1601),
            (3, 1602),
            (4, 1601),
            (5, 1602),
            (1, 1602)
        ]
    );
    let picture_bytes = all
        .iter()
        .find(|(_, key, _)| is_essence(key, PICTURE_ITEM))
        .unwrap()
        .2
        .len();
    assert_eq!(picture_bytes, 125_125);
    let descriptor = header_set(&file, COMPONENT_VIDEO_DESCRIPTOR).unwrap();
    // 525 lines at 30 Mb/s is operating point 6
    assert_eq!(item(&descriptor, 0x3004).unwrap()[14], 6);
    assert_eq!(item(&descriptor, 0x3201).unwrap()[15], 6);
}

#[tokio::test]
async fn what_a_d10_file_cannot_have_is_refused() {
    let one = |picture: Vec<u8>, keyframe| vec![(picture, keyframe)];
    let sound = |format: AudioFormat, channels| Sound {
        format,
        channels,
        first_bytes: vec![0; 4 * 1920 * usize::from(channels)],
    };
    let intra = || one(picture(PAL, 50), true);
    assert!(muxed(PAL, intra(), &[]).await.is_ok());
    assert!(muxed(PAL, one(picture(PAL, 25), true), &[]).await.is_err());
    assert!(muxed(PAL, one(picture(PAL, 50), false), &[]).await.is_err());
    let mut oversized = picture(PAL, 50);
    oversized.resize(250_001, 0);
    assert!(muxed(PAL, one(oversized, true), &[]).await.is_err());
    let s16 = || sound(AudioFormat::PcmS16Le, 2);
    assert!(muxed(PAL, intra(), &[s16(), s16()]).await.is_err());
    for refused in [
        sound(AudioFormat::PcmS32Le, 2),
        sound(AudioFormat::PcmS16Le, 9),
    ] {
        assert!(muxed(PAL, intra(), &[refused]).await.is_err());
    }
}

async fn vc3_muxed(frame: Vec<u8>, width: u32, height: u32) -> Result<Vec<u8>, G2gError> {
    let mut mux = MxfMux::new(1);
    mux.configure_pipeline(
        0,
        &Caps::CompressedVideo {
            codec: VideoCodec::DnxHd,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate: Rate::Fixed(25 << 16),
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            alignment: BitstreamAlignment::Unspecified,
        },
    )?;
    let mut written = Written::default();
    mux.process(0, self::frame(frame, 0, false), &mut written)
        .await?;
    mux.process(0, PipelinePacket::Eos, &mut written).await?;
    Ok(written.0)
}

const VC3_ITEM: [u8; 4] = [0x15, 0x01, 0x0c, 0x01];

#[tokio::test]
async fn a_vc3_picture_is_described_as_ffmpeg_describes_it() {
    let fixture = |name: &str| {
        let directory = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        std::fs::read(format!("{directory}/{name}")).unwrap()
    };
    let essence = fixture("mxf_dnxhr.mxf.v.data");
    let theirs = fixture("mxf_dnxhr.mxf");
    let picture = klvs(&theirs)
        .iter()
        .find(|(_, key, _)| key[8..13] == [0x0d, 0x01, 0x03, 0x01, 0x15])
        .unwrap()
        .2
        .to_vec();
    assert!(essence.starts_with(&picture));
    let ours = vc3_muxed(picture.clone(), 256, 120).await.unwrap();
    let stored: Vec<&[u8]> = klvs(&ours)
        .iter()
        .filter(|(_, key, _)| is_essence(key, VC3_ITEM))
        .map(|(_, _, value)| *value)
        .collect();
    assert_eq!(stored, [picture.as_slice()]);
    let ours = header_set(&ours, COMPONENT_VIDEO_DESCRIPTOR).unwrap();
    let theirs = header_set(&theirs, COMPONENT_VIDEO_DESCRIPTOR).unwrap();
    // the edit rate, the essence container, the sizes, the frame layout, the depth and the subsampling
    for tag in [
        0x3001, 0x3004, 0x3202, 0x3203, 0x3208, 0x3209, 0x320c, 0x3301, 0x3302, 0x3308,
    ] {
        assert_eq!(item(&ours, tag), item(&theirs, tag), "{tag:#x}");
    }
    // the two disagree on the registry version of the picture coding label, byte 7
    let coding = |set: &[u8]| item(set, 0x3201).unwrap()[8..].to_vec();
    assert_eq!(coding(&ours), coding(&theirs));
}

fn vc3_header(compression_id: u32, depth_code: u8, interlaced: bool, color: u8) -> Vec<u8> {
    let mut header = vec![0; 640];
    header[..5].copy_from_slice(&[0, 0, 2, 0x80, 1]);
    header[0x21] = depth_code << 5;
    header[0x22] = u8::from(interlaced) << 2;
    header[0x28..0x2c].copy_from_slice(&compression_id.to_be_bytes());
    header[0x2c] = color;
    header
}

#[tokio::test]
async fn the_vc3_header_gives_the_scan_and_the_components() {
    // SMPTE ST 2019-4 tables 4 to 6
    let interlaced = vc3_muxed(vc3_header(1241, 2, true, 0), 1920, 1080)
        .await
        .unwrap();
    let descriptor = header_set(&interlaced, COMPONENT_VIDEO_DESCRIPTOR).unwrap();
    assert_eq!(item(&descriptor, 0x3201).unwrap()[12..], [0x71, 7, 0, 0]);
    assert_eq!(item(&descriptor, 0x320c), Some([1].as_slice()));
    for (tag, value) in [(0x3202, 540u32), (0x3301, 10), (0x3302, 2)] {
        assert_eq!(item(&descriptor, tag), Some(value.to_be_bytes().as_slice()));
    }

    let unknown_id = vc3_header(1300, 2, false, 0);
    let no_depth = vc3_header(1235, 0, false, 0);
    let mut with_alpha = vc3_header(1271, 2, false, 0);
    with_alpha[7] = 1;
    let full_chroma = vc3_header(1270, 2, false, 2 << 5);
    for refused in [unknown_id, no_depth, with_alpha, full_chroma, vec![0; 20]] {
        assert!(vc3_muxed(refused, 1920, 1080).await.is_err());
    }
}
