// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::runtime::Registry;
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    AudioFormat, BayerFormat, BayerPattern, BayerSampleFormat, ByteStreamEncoding, Caps,
    ClosedCaptionFormat, FrameTiming, PropValue, Rate, RawVideoFormat, TextFormat, VideoCodec,
};
use g2g_plugins::teletext::{encode_payload, DataUnit};
use g2g_plugins::typefind::{elementary_audio_caps, elementary_video_caps};

use super::run::{run_transform, Event, Step};
use crate::raw_convert::read_fixture;
use crate::registered_elements::{audio_caps, raw_video_caps};

#[derive(Debug, Clone)]
pub(crate) struct Unit {
    pub(crate) bytes: Vec<u8>,
    pub(crate) timing: FrameTiming,
}

impl Unit {
    pub(crate) fn later_by(&self, shift_ns: u64) -> Self {
        let mut unit = self.clone();
        unit.timing.pts_ns += shift_ns;
        if let Some(dts_ns) = self.timing.dts() {
            unit.timing.dts_ns = dts_ns + shift_ns;
        }
        unit
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Carriage {
    // each unit is one timed frame
    Frames,
    // pieces of a container file, untimed
    ContainerFile,
    // pieces of a coded stream that only a parser can cut into frames
    ElementaryFile,
}

#[derive(Debug, Clone)]
pub(crate) struct Media {
    pub(crate) name: &'static str,
    pub(crate) carriage: Carriage,
    // the fixture a file is read from
    pub(crate) fixture: Option<&'static str>,
    pub(crate) caps: Caps,
    pub(crate) units: Vec<Unit>,
    // what the stream changes to in mid-stream
    pub(crate) changed: Option<(Caps, Vec<Unit>)>,
}

impl Media {
    pub(crate) fn end_ns(&self) -> u64 {
        self.units
            .iter()
            .map(|unit| frame_end_ns(&unit.timing))
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn unit_duration_ns(&self) -> u64 {
        self.units
            .iter()
            .map(|unit| frame_duration_ns(&unit.timing))
            .max()
            .unwrap_or(0)
    }
}

const VIDEO_FRAME_NS: u64 = 40_000_000;

// a Matroska frame states no duration
fn frame_duration_ns(timing: &FrameTiming) -> u64 {
    match timing.duration_ns {
        0 => VIDEO_FRAME_NS,
        duration_ns => duration_ns,
    }
}

pub(crate) fn frame_end_ns(timing: &FrameTiming) -> u64 {
    timing.pts_ns + frame_duration_ns(timing)
}

// odd, so that an element pairing pictures or fields has one left
const VIDEO_FRAMES: usize = 9;
const WIDTH: usize = 64;
const HEIGHT: usize = 48;
const CHANGED_WIDTH: usize = 48;
const CHANGED_HEIGHT: usize = 32;

fn pictures(format: RawVideoFormat, width: usize, height: usize) -> Vec<Unit> {
    let frame_len = format
        .unpadded_frame_bytes(width as u32, height as u32)
        .expect("a small picture") as usize;
    (0..VIDEO_FRAMES)
        .map(|index| {
            let bytes = (0..frame_len)
                .map(|offset| (offset * 7 + offset / width * 3 + index * 29) as u8)
                .collect();
            let pts_ns = index as u64 * VIDEO_FRAME_NS;
            Unit {
                bytes,
                timing: FrameTiming {
                    pts_ns,
                    dts_ns: pts_ns,
                    duration_ns: VIDEO_FRAME_NS,
                    keyframe: true,
                    ..FrameTiming::default()
                },
            }
        })
        .collect()
}

fn raw_video(name: &'static str, format: RawVideoFormat) -> Media {
    let caps = |width: usize, height: usize| raw_video_caps(format, width as u32, height as u32);
    Media {
        name,
        carriage: Carriage::Frames,
        fixture: None,
        caps: caps(WIDTH, HEIGHT),
        units: pictures(format, WIDTH, HEIGHT),
        changed: Some((
            caps(CHANGED_WIDTH, CHANGED_HEIGHT),
            pictures(format, CHANGED_WIDTH, CHANGED_HEIGHT),
        )),
    }
}

// no divisor of the block sizes the elements cut audio into
const SAMPLES_PER_BUFFER: u64 = 1000;
const AUDIO_BUFFERS: u64 = 25;
const TONE_HZ: f64 = 440.0;

fn sample_bytes(format: AudioFormat, value: f64) -> Vec<u8> {
    let quantized = (value * f64::from(i16::MAX)) as i16;
    match format {
        AudioFormat::PcmS16Le => quantized.to_le_bytes().to_vec(),
        AudioFormat::PcmF32Le => (value as f32).to_le_bytes().to_vec(),
        AudioFormat::Alaw | AudioFormat::Mulaw => vec![(quantized >> 8) as u8],
        other => panic!("no generated samples for {other:?}"),
    }
}

fn tone(format: AudioFormat, channels: u8, sample_rate: u32) -> Vec<Unit> {
    let time_ns = |sample: u64| ticks_to_ns(sample, sample_rate);
    (0..AUDIO_BUFFERS)
        .map(|buffer| {
            let first = buffer * SAMPLES_PER_BUFFER;
            let end = first + SAMPLES_PER_BUFFER;
            let bytes = (first..end)
                .flat_map(|sample| {
                    let seconds = sample as f64 / f64::from(sample_rate);
                    let phase = seconds * TONE_HZ * std::f64::consts::TAU;
                    (0..channels).flat_map(move |channel| {
                        let gain = 0.1 + seconds / f64::from(channel + 1);
                        sample_bytes(format, phase.sin() * gain)
                    })
                })
                .collect();
            Unit {
                bytes,
                timing: FrameTiming {
                    pts_ns: time_ns(first),
                    dts_ns: time_ns(first),
                    duration_ns: time_ns(end) - time_ns(first),
                    keyframe: true,
                    ..FrameTiming::default()
                },
            }
        })
        .collect()
}

fn pcm(name: &'static str, format: AudioFormat, channels: u8, rates: [u32; 2]) -> Media {
    let [rate, changed_rate] = rates;
    Media {
        name,
        carriage: Carriage::Frames,
        fixture: None,
        caps: audio_caps(format, channels, rate),
        units: tone(format, channels, rate),
        changed: Some((
            audio_caps(format, channels, changed_rate),
            tone(format, channels, changed_rate),
        )),
    }
}

const PIECE_LEN: usize = 1021;

fn pieces(bytes: &[u8]) -> Vec<Unit> {
    bytes
        .chunks(PIECE_LEN)
        .map(|piece| Unit {
            bytes: piece.to_vec(),
            timing: FrameTiming::default(),
        })
        .collect()
}

fn file(name: &'static str, caps: Caps, bytes: &[u8]) -> Media {
    let carriage = match caps {
        Caps::ByteStream { .. } => Carriage::ContainerFile,
        _ => Carriage::ElementaryFile,
    };
    Media {
        name,
        carriage,
        fixture: None,
        caps,
        units: pieces(bytes),
        changed: None,
    }
}

fn fixture_file(name: &'static str, caps: Caps, fixture: &'static str) -> Media {
    Media {
        fixture: Some(fixture),
        ..file(name, caps, &read_fixture(fixture))
    }
}

const CODED_UNITS: usize = 25;

// the sink that collects the frames gets 1 fps for a framerate the demuxer does not know
fn at_25_fps(mut caps: Caps) -> Caps {
    if let Caps::CompressedVideo { framerate, .. } = &mut caps {
        *framerate = Rate::Fixed(25 << 16);
    }
    caps
}

// what `element` makes of a stream
async fn units_from(
    registry: &Registry,
    element: &str,
    stream: Option<&str>,
    input: &Media,
) -> (Caps, Vec<Unit>) {
    let mut built = registry.make_element(element).expect(element);
    if let Some(stream) = stream {
        built
            .set_property("stream", PropValue::Str(stream.into()))
            .unwrap_or_else(|error| panic!("{element} stream={stream}: {error:?}"));
    }
    let mut steps: Vec<Step> = input.units.iter().cloned().map(Step::Unit).collect();
    steps.push(Step::Eos);
    let events = run_transform(built, &input.caps, &steps)
        .await
        .unwrap_or_else(|error| panic!("{element} on {}: {error}", input.name));
    let mut caps = None;
    let mut units = Vec::new();
    for event in events.into_iter().flatten() {
        match event {
            Event::Caps(sent) => caps = Some(sent),
            Event::Frame(frame) => units.push(Unit {
                bytes: frame.bytes.expect("coded frames are in system memory"),
                timing: frame.timing,
            }),
            _ => {}
        }
    }
    units.truncate(CODED_UNITS);
    assert!(
        !units.is_empty(),
        "{element} on {} gave nothing",
        input.name
    );
    let caps = caps.unwrap_or_else(|| panic!("{element} on {} sent no caps", input.name));
    (at_25_fps(caps), units)
}

async fn coded_with(registry: &Registry, name: &'static str, encoder: &str, input: Media) -> Media {
    let changed = match &input.changed {
        Some((caps, units)) => {
            let changed = frames(input.name, caps.clone(), units.clone());
            Some(units_from(registry, encoder, None, &changed).await)
        }
        None => None,
    };
    let (caps, units) = units_from(registry, encoder, None, &input).await;
    Media {
        changed,
        ..frames(name, caps, units)
    }
}

fn container(encoding: ByteStreamEncoding) -> Caps {
    Caps::ByteStream { encoding }
}

// a fixture with the element, and the stream it selects, that splits it into frames
struct Coded {
    fixture: &'static str,
    caps: Caps,
    splitter: &'static str,
    stream: Option<&'static str>,
}

impl Coded {
    async fn units(&self, registry: &Registry) -> (Caps, Vec<Unit>) {
        let input = fixture_file(self.fixture, self.caps.clone(), self.fixture);
        units_from(registry, self.splitter, self.stream, &input).await
    }
}

async fn coded(
    registry: &Registry,
    name: &'static str,
    first: Coded,
    changed: Option<Coded>,
) -> Media {
    let (caps, units) = first.units(registry).await;
    let changed = match changed {
        Some(changed) => Some(changed.units(registry).await),
        None => None,
    };
    Media {
        name,
        carriage: Carriage::Frames,
        fixture: None,
        caps,
        units,
        changed,
    }
}

const CUE_NS: u64 = 400_000_000;

fn timed_units(contents: impl IntoIterator<Item = Vec<u8>>, spacing_ns: u64) -> Vec<Unit> {
    contents
        .into_iter()
        .zip(0u64..)
        .map(|(bytes, index)| Unit {
            bytes,
            timing: FrameTiming {
                pts_ns: index * spacing_ns,
                dts_ns: index * spacing_ns,
                duration_ns: spacing_ns,
                keyframe: true,
                ..FrameTiming::default()
            },
        })
        .collect()
}

fn frames(name: &'static str, caps: Caps, units: Vec<Unit>) -> Media {
    Media {
        name,
        carriage: Carriage::Frames,
        fixture: None,
        caps,
        units,
        changed: None,
    }
}

// a field 1 pop-on caption reading HI, shown and erased, with the parity bit set, one pair in each picture
fn line_21_captions() -> Vec<Vec<u8>> {
    const POP_ON: [[u8; 2]; 6] = [
        [0x94, 0x20],
        [0x94, 0x70],
        [0xc8, 0x49],
        [0x94, 0x2f],
        [0x80, 0x80],
        [0x94, 0x2c],
    ];
    const FIELD_1: u8 = 0xfc;
    POP_ON
        .iter()
        .cycle()
        .take(POP_ON.len() * 3)
        .map(|[first, second]| vec![FIELD_1, *first, *second])
        .collect()
}

// two pages, the first one erased, the second one still on screen at the end
fn teletext_pages() -> Vec<Unit> {
    const SUBTITLE_PAGE: u16 = 888;
    const OTHER_PAGE: u16 = 801;
    const MAGAZINE: u8 = 8;
    const ROW: u8 = 20;
    let page = |text: &str| {
        encode_payload(&[
            DataUnit::page_header(SUBTITLE_PAGE, 0, true),
            DataUnit::text_row(MAGAZINE, ROW, text),
        ])
    };
    let header = |page| encode_payload(&[DataUnit::page_header(page, 0, true)]);
    let payloads = [
        page("FIRST"),
        header(SUBTITLE_PAGE),
        page("SECOND"),
        header(OTHER_PAGE),
    ];
    timed_units(payloads, CUE_NS)
}

pub(crate) async fn all_media(registry: &Registry) -> Vec<Media> {
    use ByteStreamEncoding as Bytes;
    let h264_mkv = |fixture| Coded {
        fixture,
        caps: container(Bytes::Matroska),
        splitter: "matroskademux",
        stream: Some("h264"),
    };
    let video = |fixture, codec, splitter| Coded {
        fixture,
        caps: elementary_video_caps(codec),
        splitter,
        stream: None,
    };
    let audio = |fixture, format, splitter| Coded {
        fixture,
        caps: elementary_audio_caps(format),
        splitter,
        stream: None,
    };
    let in_container = |fixture, encoding, splitter, stream| Coded {
        fixture,
        caps: container(encoding),
        splitter,
        stream: Some(stream),
    };
    let ivf = |fixture, stream| in_container(fixture, Bytes::Ivf, "ivfdemux", stream);

    let mut media = vec![
        raw_video("i420", RawVideoFormat::I420),
        raw_video("nv12", RawVideoFormat::Nv12),
        raw_video("rgba", RawVideoFormat::Rgba8),
        raw_video("bgra", RawVideoFormat::Bgra8),
        raw_video("argb", RawVideoFormat::Argb8),
        raw_video("gray8", RawVideoFormat::Gray8),
        raw_video(
            "bayer",
            RawVideoFormat::Bayer(BayerFormat {
                pattern: BayerPattern::Bggr,
                sample: BayerSampleFormat::Bits8,
            }),
        ),
        pcm("s16", AudioFormat::PcmS16Le, 2, [48_000, 44_100]),
        pcm("s16-mono", AudioFormat::PcmS16Le, 1, [48_000, 44_100]),
        pcm("f32", AudioFormat::PcmF32Le, 2, [48_000, 44_100]),
        pcm("alaw", AudioFormat::Alaw, 1, [8_000, 16_000]),
        pcm("mulaw", AudioFormat::Mulaw, 1, [8_000, 16_000]),
        frames(
            "text",
            Caps::Text {
                format: TextFormat::Utf8,
            },
            timed_units(
                ["one", "two", "three", "four"].map(|cue| cue.as_bytes().to_vec()),
                CUE_NS,
            ),
        ),
        frames(
            "cea608",
            Caps::ClosedCaption {
                format: ClosedCaptionFormat::Cea608,
            },
            timed_units(line_21_captions(), VIDEO_FRAME_NS),
        ),
        frames(
            "cea608-raw",
            Caps::ClosedCaption {
                format: ClosedCaptionFormat::Cea608Raw,
            },
            timed_units(
                line_21_captions()
                    .into_iter()
                    .map(|triplet| triplet[1..].to_vec()),
                VIDEO_FRAME_NS,
            ),
        ),
        coded(
            registry,
            "h264",
            h264_mkv("h264_64x48_25fps_gop10.mkv"),
            Some(video("h264_320x180.h264", VideoCodec::H264, "h264parse")),
        )
        .await,
        coded(
            registry,
            "h264-bframes",
            h264_mkv("h264_64x48_25fps_gop10_bframes_offset.mkv"),
            Some(video("h264_320x180.h264", VideoCodec::H264, "h264parse")),
        )
        .await,
        coded(
            registry,
            "h264-captions",
            video(
                "h264_64x48_25fps_bframes_cea608_gst.h264",
                VideoCodec::H264,
                "h264parse",
            ),
            None,
        )
        .await,
        coded(
            registry,
            "h265-captions",
            video(
                "h265_64x48_25fps_bframes_cea608_gst.h265",
                VideoCodec::H265,
                "h265parse",
            ),
            None,
        )
        .await,
        coded(
            registry,
            "h265",
            video(
                "h265_64x48_25fps_bframes_cea608_gst_uncaptioned.h265",
                VideoCodec::H265,
                "h265parse",
            ),
            Some(video("h265_320x180.hevc", VideoCodec::H265, "h265parse")),
        )
        .await,
        coded(
            registry,
            "av1",
            in_container(
                "av1_321x181_24fps.mkv",
                Bytes::Matroska,
                "matroskademux",
                "av1",
            ),
            None,
        )
        .await,
        coded(registry, "vp8", ivf("vp8_160x120.ivf", "vp8"), None).await,
        coded(registry, "vp9", ivf("vp9_320x240.ivf", "vp9"), None).await,
        coded(
            registry,
            "mpeg2",
            video(
                "mpeg2_64x48_25fps_bframes.m2v",
                VideoCodec::Mpeg2,
                "mpegvideoparse",
            ),
            None,
        )
        .await,
        coded(
            registry,
            "mjpeg",
            in_container("avi_mjpeg_pcm.avi", Bytes::Avi, "avidemux", "mjpeg"),
            None,
        )
        .await,
        coded(
            registry,
            "aac",
            audio("aac_stereo_44100_adts.aac", AudioFormat::Aac, "aacparse"),
            None,
        )
        .await,
        coded(
            registry,
            "mp3",
            audio(
                "mp3_stereo_44100_id3v2.mp3",
                AudioFormat::Mp3,
                "mpegaudioparse",
            ),
            Some(audio(
                "mp3_mono_44100_id3v1.mp3",
                AudioFormat::Mp3,
                "mpegaudioparse",
            )),
        )
        .await,
        coded(
            registry,
            "ac3",
            audio("ac3_stereo_48000.ac3", AudioFormat::Ac3, "ac3parse"),
            None,
        )
        .await,
        coded(
            registry,
            "opus",
            in_container("opus_stereo_48k.opus", Bytes::Ogg, "oggdemux", "opus"),
            None,
        )
        .await,
        coded(
            registry,
            "vorbis",
            in_container("vorbis_stereo_48k.ogg", Bytes::Ogg, "oggdemux", "vorbis"),
            None,
        )
        .await,
        coded(
            registry,
            "flac",
            in_container(
                "flac_stereo_48k.mka",
                Bytes::Matroska,
                "matroskademux",
                "flac",
            ),
            None,
        )
        .await,
    ];

    let s16 = pcm("s16", AudioFormat::PcmS16Le, 2, [48_000, 44_100]);
    media.push(coded_with(registry, "adpcm", "adpcmenc", s16).await);
    #[cfg(feature = "gif")]
    {
        let rgba = raw_video("rgba", RawVideoFormat::Rgba8);
        media.push(coded_with(registry, "gif", "gifenc", rgba).await);
    }
    media.push(frames(
        "teletext",
        Caps::Text {
            format: TextFormat::Teletext,
        },
        teletext_pages(),
    ));
    for (name, stream, fixture) in [
        ("dvbsub", "dvbsub", "dvbsub_720x576.mkv"),
        ("pgs", "pgs", "pgs_1280x720.mkv"),
        ("vobsub", "vobsub", "vobsub_720x576.mkv"),
    ] {
        let subtitles = in_container(fixture, Bytes::Matroska, "matroskademux", stream);
        media.push(coded(registry, name, subtitles, None).await);
    }

    let containers = [
        ("mpegts-file", Bytes::MpegTs, "av_seek_h264_aac.ts"),
        ("matroska-file", Bytes::Matroska, "av_seek_h264_aac.mkv"),
        ("ogg-file", Bytes::Ogg, "vorbis_stereo_48k.ogg"),
        ("flv-file", Bytes::Flv, "av_seek_h264_aac.flv"),
        ("fmp4-file", Bytes::IsoBmff, "h264_64x48_bframes_frag.mp4"),
        ("mp4-file", Bytes::Mp4, "av_seek_h264_aac.mp4"),
        ("ivf-file", Bytes::Ivf, "vp9_320x240.ivf"),
        ("mpegps-file", Bytes::MpegPs, "av_seek_mpeg2_mp2.mpg"),
        ("wav-file", Bytes::Wav, "sine_8k_mono_s16le.wav"),
        ("avi-file", Bytes::Avi, "av_seek_h264_mp3.avi"),
        ("y4m-file", Bytes::Y4m, "y4m_64x48_i420.y4m"),
        ("mxf-file", Bytes::Mxf, "mxf_h264.mxf"),
        (
            "multipart-file",
            Bytes::Multipart,
            "multipart_64x48_jpeg.mjpg",
        ),
    ];
    media.extend(
        containers
            .map(|(name, encoding, fixture)| fixture_file(name, container(encoding), fixture)),
    );
    for (name, encoding, muxer) in [
        ("aiff-file", Bytes::Aiff, "aiffmux"),
        ("au-file", Bytes::Au, "avmux_au"),
    ] {
        let samples = pcm(name, AudioFormat::PcmS16Le, 2, [48_000, 44_100]);
        let (_, written) = units_from(registry, muxer, None, &samples).await;
        let bytes: Vec<u8> = written.into_iter().flat_map(|unit| unit.bytes).collect();
        media.push(file(name, container(encoding), &bytes));
    }
    let coded_files = [
        (
            "h264-file",
            elementary_video_caps(VideoCodec::H264),
            "h264_64x48_bframes.h264",
        ),
        (
            "raw-file",
            container(ByteStreamEncoding::Raw),
            "nv12_64x48.raw",
        ),
        (
            "h265-file",
            elementary_video_caps(VideoCodec::H265),
            "h265_320x180.hevc",
        ),
        (
            "av1-file",
            elementary_video_caps(VideoCodec::Av1),
            "av1_321x181.obu",
        ),
        (
            "mpeg2-file",
            elementary_video_caps(VideoCodec::Mpeg2),
            "mpeg2_64x48_25fps_bframes.m2v",
        ),
        (
            "png-file",
            elementary_video_caps(VideoCodec::Png),
            "still_64x48_pal8.png",
        ),
        (
            "aac-file",
            elementary_audio_caps(AudioFormat::Aac),
            "aac_stereo_44100_adts.aac",
        ),
        (
            "mp3-file",
            elementary_audio_caps(AudioFormat::Mp3),
            "mp3_stereo_44100_id3v2.mp3",
        ),
        (
            "ac3-file",
            elementary_audio_caps(AudioFormat::Ac3),
            "ac3_stereo_48000.ac3",
        ),
        (
            "eac3-file",
            elementary_audio_caps(AudioFormat::Eac3),
            "eac3_5_1_48000.eac3",
        ),
        (
            "dts-file",
            elementary_audio_caps(AudioFormat::Dts),
            "dts_5_1_48000.dts",
        ),
        (
            "wavpack-file",
            elementary_audio_caps(AudioFormat::Wavpack),
            "wavpack_stereo_37800.wv",
        ),
        (
            "srt-file",
            Caps::Text {
                format: TextFormat::Srt,
            },
            "silent_text.srt",
        ),
        (
            "ttml-file",
            Caps::Text {
                format: TextFormat::Ttml,
            },
            "ttml_ffmpeg.ttml",
        ),
    ];
    media.extend(coded_files.map(|(name, caps, fixture)| fixture_file(name, caps, fixture)));
    media
}
