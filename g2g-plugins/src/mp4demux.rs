// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Progressive / whole-file MP4 demuxer (Mp4Demux): `ByteStream{Mp4}` in,
//! one track's access units out, a one-port [`Mp4DemuxN`](crate::mp4demuxn) run
//! as a single-output element. The whole-file sibling of
//! [`Fmp4Demux`](crate::fmp4demux) (which streams a live fragmented
//! `ByteStream{IsoBmff}`): a progressive `.mp4` / `.mov` keeps its `moov` sample
//! tables (`stbl`) and an `mdat`, and the `moov` may sit at the *end* of the file
//! with absolute `stco` chunk offsets, so such a file is buffered whole before the
//! `fmp4::parse_progressive_multi` pass runs at `Eos`.
//!
//! This is what a bare `filesrc location=movie.mp4 ! decodebin` auto-plugs: a file
//! source types itself `ByteStream{Mp4}`, the auto-plugger picks this
//! whole-file demuxer for it, and the fragmented `fmp4demux` still serves the
//! streaming `IsoBmff` that HLS / DASH produce. Multi-track fan-out (video, audio,
//! text) stays on [`Mp4DemuxN`](crate::mp4demuxn) via `qtdemux name=d ...`; this
//! element emits one stream, the video track by default (`stream=av1` etc. names
//! its codec for truthful startup caps), or the audio track when
//! `stream=aac`, the one stream a linear `decodebin` chain decodes.

use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::caps::ALL_RAW_VIDEO_FORMATS;
use g2g_core::runtime::PadKind;
use g2g_core::{
    AudioFormat, ByteStreamEncoding, Caps, CapsSet, LosslessCompression, PadTemplate, PadTemplates,
    ProResVariant, PropKind, PropertySpec, RawVideoFormat, StreamType, VideoCodec,
};

use crate::avidemux::{is_pcm, pcm_alternatives};
use crate::codectag::{
    audio_from_stream_name, audio_stream_name, video_from_stream_name, video_stream_name,
};
use crate::fmp4::TrackKind;
use crate::mkvdemux::{prores_stream_from_str, prores_stream_str};
use crate::mp4demuxn::Mp4DemuxN;
use crate::oneport::OnePortElement;
use crate::typefind::container_video_caps;
use crate::uncompressedvideo::{raw_video_formats, raw_video_placeholder_caps};

/// Which track the single-output demux emits: the video track (the
/// default, so `filesrc ! qtdemux ! ...` is unchanged), the video track with its
/// codec named (`stream=av1` etc., so a codec-specific decoder negotiates
/// truthful startup caps instead of the nominal H.264), or the audio track,
/// which a bare `decodebin` on an audio-only file selects via the primary-stream
/// hook (`stream=aac`, `stream=pcm-s16le`, ...), named by its format.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum StreamSelect {
    Video,
    VideoNamed(VideoCodec),
    RawVideo {
        format: RawVideoFormat,
        compression: Option<LosslessCompression>,
    },
    Audio(AudioFormat),
    OnvifMetadata,
}

const ONVIF_METADATA_STREAM: &str = "onvif-metadata";

impl StreamSelect {
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        if name == "video" {
            return Some(Self::Video);
        }
        if name == ONVIF_METADATA_STREAM {
            return Some(Self::OnvifMetadata);
        }
        audio_from_stream_name(AUDIO_STREAM_NAMES, name)
            .map(Self::Audio)
            .or_else(|| mp4_video_stream_from_str(name).map(Self::VideoNamed))
            .or_else(|| raw_stream_from_str(name))
    }

    pub(crate) fn name(self) -> String {
        match self {
            Self::Video => String::from("video"),
            // constructed from the same table, so the name is always there
            Self::VideoNamed(codec) => {
                mp4_video_stream_str(codec).unwrap_or_else(|| String::from("video"))
            }
            Self::RawVideo {
                format,
                compression,
            } => mp4_raw_stream_str(format, compression),
            Self::Audio(format) => {
                mp4_audio_stream_str(format).unwrap_or_else(|| String::from("aac"))
            }
            Self::OnvifMetadata => String::from(ONVIF_METADATA_STREAM),
        }
    }

    pub(crate) fn matches(self, kind: &TrackKind) -> bool {
        match (self, kind) {
            (Self::Video, TrackKind::Video { codec, .. }) => *codec != VideoCodec::H265Tile,
            (Self::VideoNamed(named), TrackKind::Video { codec, .. }) => named == *codec,
            (
                Self::RawVideo {
                    format: selected,
                    compression: selected_compression,
                },
                TrackKind::RawVideo {
                    format,
                    compression,
                    ..
                },
            ) => selected == *format && selected_compression == *compression,
            (Self::Audio(selected), TrackKind::Audio { format, .. }) => selected == *format,
            (Self::OnvifMetadata, TrackKind::OnvifMetadata) => true,
            _ => false,
        }
    }

    // Video defaults to H.264, refined from the moov via CapsChanged, but a
    // downstream that names another codec (an `h265parse`) can pick it, so the
    // other codecs follow the default as alternatives. A codec-named selection
    // (M961) negotiates that codec alone; audio negotiates its selected format
    // with a wildcard layout, refined the same way.
    pub(crate) fn nego_caps(self) -> CapsSet {
        match self {
            Self::Video => CapsSet::from_alternatives(
                VIDEO_STREAM_NAMES
                    .iter()
                    .map(|(_, codec)| container_video_caps(*codec))
                    .collect(),
            ),
            Self::VideoNamed(codec) => CapsSet::one(container_video_caps(codec)),
            Self::RawVideo {
                format,
                compression,
            } => {
                let raw = raw_video_placeholder_caps(format);
                CapsSet::one(match compression {
                    Some(compression) => Caps::LosslesslyCompressed {
                        compression,
                        original: Some(alloc::boxed::Box::new(raw)),
                    },
                    None => raw,
                })
            }
            Self::Audio(format) => CapsSet::from_alternatives(audio_nego_caps(format)),
            Self::OnvifMetadata => CapsSet::one(Caps::OnvifMetadata),
        }
    }
}

/// The `stream=` names for a codec-named video selection, the set
/// [`parse_all_tracks`](crate::fmp4) can read from a `moov` sample entry. Shared
/// with the bare-`decodebin` primary-stream hook, which names the file's actual
/// codec through this table. H.264 leads, as the default video selection's
/// negotiation caps.
const VIDEO_STREAM_NAMES: &[(&str, VideoCodec)] = &[
    ("h264", VideoCodec::H264),
    ("h265", VideoCodec::H265),
    ("h266", VideoCodec::H266),
    ("av1", VideoCodec::Av1),
    ("av2", VideoCodec::Av2),
    ("mpeg4part2", VideoCodec::Mpeg4Part2),
    ("mpeg2", VideoCodec::Mpeg2),
    ("vp8", VideoCodec::Vp8),
    ("mjpeg", VideoCodec::Mjpeg),
    ("dnxhd", VideoCodec::DnxHd),
];

/// The `stream=` names for the audio formats [`parse_all_tracks`](crate::fmp4)
/// reads from a `moov` sample entry.
const AUDIO_STREAM_NAMES: &[(&str, AudioFormat)] = &[
    ("aac", AudioFormat::Aac),
    ("opus", AudioFormat::Opus),
    ("mp3", AudioFormat::Mp3),
    ("ac3", AudioFormat::Ac3),
    ("eac3", AudioFormat::Eac3),
    ("dts", AudioFormat::Dts),
    ("ac4", AudioFormat::Ac4),
    ("alac", AudioFormat::Alac),
    ("flac", AudioFormat::Flac),
    ("mpegh", AudioFormat::MpeghMhas),
    ("mpegh-raw", AudioFormat::MpeghRaw),
    ("pcm-u8", AudioFormat::PcmU8),
    ("pcm-s16le", AudioFormat::PcmS16Le),
    ("pcm-s24le", AudioFormat::PcmS24Le),
    ("pcm-s32le", AudioFormat::PcmS32Le),
    ("pcm-f32le", AudioFormat::PcmF32Le),
    ("alaw", AudioFormat::Alaw),
    ("mulaw", AudioFormat::Mulaw),
    ("vorbis", AudioFormat::Vorbis),
];

// each codec the demuxer names, with the caps it negotiates
fn named_streams() -> impl Iterator<Item = (StreamSelect, Caps)> {
    let video = VIDEO_STREAM_NAMES
        .iter()
        .map(|(_, codec)| StreamSelect::VideoNamed(*codec));
    let audio = AUDIO_STREAM_NAMES
        .iter()
        .map(|(_, format)| StreamSelect::Audio(*format));
    let named = video.chain(audio).chain([StreamSelect::OnvifMetadata]);
    named.flat_map(|select| {
        select
            .nego_caps()
            .alternatives()
            .iter()
            .map(|caps| (select, caps.clone()))
            .collect::<Vec<_>>()
    })
}

pub(crate) fn stream_for_consumer(accepted: &CapsSet) -> Option<String> {
    crate::demuxstream::stream_for_consumer(
        &StreamSelect::Video.nego_caps(),
        named_streams(),
        accepted,
    )
    .map(StreamSelect::name)
}

pub(crate) fn stream_carrying(accepted: &CapsSet, pad: PadKind) -> Option<StreamSelect> {
    crate::demuxstream::stream_for_pad(named_streams(), Some(accepted), pad)
}

pub(crate) fn caps_of_kind(kind: StreamType) -> CapsSet {
    CapsSet::from_alternatives(
        named_streams()
            .map(|(_, caps)| caps)
            .filter(|caps| StreamType::of(caps) == kind)
            .collect(),
    )
}

fn compression_stream_prefix(compression: LosslessCompression) -> &'static str {
    match compression {
        LosslessCompression::Zlib => "zlib",
        LosslessCompression::Deflate => "deflate",
        LosslessCompression::Brotli => "brotli",
    }
}

pub(crate) fn mp4_raw_stream_str(
    format: RawVideoFormat,
    compression: Option<LosslessCompression>,
) -> String {
    let raw = alloc::format!("raw-{}", format.gst_name().to_ascii_lowercase());
    match compression {
        Some(compression) => alloc::format!("{}-{raw}", compression_stream_prefix(compression)),
        None => raw,
    }
}

fn raw_stream_from_str(name: &str) -> Option<StreamSelect> {
    let compressed = LosslessCompression::ALL
        .into_iter()
        .find_map(|compression| {
            let raw = name
                .strip_prefix(compression_stream_prefix(compression))?
                .strip_prefix('-')?;
            Some((Some(compression), raw))
        });
    let (compression, raw) = compressed.unwrap_or((None, name));
    let gst_name = raw.strip_prefix("raw-")?;
    let format = ALL_RAW_VIDEO_FORMATS
        .iter()
        .find(|format| format.gst_name().eq_ignore_ascii_case(gst_name))?;
    Some(StreamSelect::RawVideo {
        format: *format,
        compression,
    })
}

pub(crate) fn mp4_audio_stream_str(format: AudioFormat) -> Option<String> {
    audio_stream_name(AUDIO_STREAM_NAMES, format)
}

pub(crate) fn mp4_video_stream_str(codec: VideoCodec) -> Option<String> {
    if let VideoCodec::ProRes { variant } = codec {
        return Some(String::from(prores_stream_str(variant)));
    }
    video_stream_name(VIDEO_STREAM_NAMES, codec)
}

fn mp4_video_stream_from_str(name: &str) -> Option<VideoCodec> {
    video_from_stream_name(VIDEO_STREAM_NAMES, name)
        .or_else(|| prores_stream_from_str(name).map(|variant| VideoCodec::ProRes { variant }))
}

/// The audio negotiation placeholder: the format with a channels /
/// sample-rate wildcard (`0`), refined to the concrete `moov` layout via
/// `CapsChanged`. PCM leads with a concrete layout, as `AviDemux` does, since
/// a lone wildcard cannot fixate.
fn audio_nego_caps(format: AudioFormat) -> Vec<Caps> {
    if is_pcm(format) {
        return pcm_alternatives(format);
    }
    Vec::from([Caps::Audio {
        format,
        channels: 0,
        sample_rate: 0,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }])
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::mp4demux::Mp4Demux;
///
/// // gst-launch equivalent: filesrc location=clip.mp4 ! mp4demux ! decodebin
/// let demux = Mp4Demux::new();
/// ```
pub type Mp4Demux = OnePortElement<Mp4DemuxN>;

impl Default for Mp4Demux {
    fn default() -> Self {
        Self::new()
    }
}

impl Mp4Demux {
    pub fn new() -> Self {
        Self::wrap(Mp4DemuxN::whole_file(StreamSelect::Video), "Mp4Demux")
    }
}

/// `Mp4Demux`'s settable properties. `stream` picks the emitted track, the
/// single-stream analog of [`TsDemux`](crate::tsdemux::TsDemux)'s `stream`.
pub(crate) static MP4DEMUX_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "stream",
        PropKind::Str,
        "track to emit: video (the default) | h264 | h265 | h266 | av1 | av2 | mpeg4part2 | mpeg2 | vp8 | mjpeg | dnxhd | prores-proxy | prores-lt | prores-standard | prores-hq | prores-4444 | prores-4444xq (the video track by codec) | raw-<format> (the uncompressed video track by GStreamer format name: raw-i420, raw-rggb, ...) | zlib-raw-<format> | deflate-raw-<format> | brotli-raw-<format> (one a lossless compressor wrapped) | aac | opus | mp3 | ac3 | eac3 | dts | ac4 | alac | flac | pcm-u8 | pcm-s16le | pcm-s24le | pcm-s32le | pcm-f32le | alaw | mulaw | vorbis | mpegh | mpegh-raw (the audio track by format) | onvif-metadata (the ONVIF XML track) | video-mov-<fourcc> | audio-mov-<fourcc> (a codec known only by its sample entry, with ffmpeg-long-tail)",
    ),
    PropertySpec::new(
        "track-id",
        PropKind::Uint,
        "tkhd track_ID of the track to emit among those `stream` matches (0 = the first of them)",
    ),
    crate::h265tilesplit::DroppedTiles::PROPERTY,
    #[cfg(feature = "mp4-cenc")]
    crate::cenc::DecryptionKeys::KEY_SPEC,
    #[cfg(feature = "mp4-cenc")]
    crate::cenc::DecryptionKeys::KEYS_SPEC,
];

impl PadTemplates for Mp4Demux {
    fn pad_templates() -> Vec<PadTemplate> {
        let mut source = Vec::from([
            container_video_caps(VideoCodec::H264),
            container_video_caps(VideoCodec::H265),
            container_video_caps(VideoCodec::H266),
            container_video_caps(VideoCodec::Av1),
            container_video_caps(VideoCodec::Av2),
            container_video_caps(VideoCodec::Mpeg4Part2),
            container_video_caps(VideoCodec::Mpeg2),
            container_video_caps(VideoCodec::Vp8),
            container_video_caps(VideoCodec::Mjpeg),
            container_video_caps(VideoCodec::DnxHd),
        ]);
        source.extend(
            ProResVariant::ALL.map(|variant| container_video_caps(VideoCodec::ProRes { variant })),
        );
        source.extend(raw_video_formats().map(raw_video_placeholder_caps));
        source.extend(crate::uncv::formats().map(raw_video_placeholder_caps));
        source.extend(
            LosslessCompression::ALL.map(|compression| Caps::LosslesslyCompressed {
                compression,
                original: None,
            }),
        );
        for (_, format) in AUDIO_STREAM_NAMES {
            source.extend(audio_nego_caps(*format));
        }
        source.push(Caps::OnvifMetadata);
        Vec::from([
            PadTemplate::sink(CapsSet::one(Caps::ByteStream {
                encoding: ByteStreamEncoding::Mp4,
            })),
            PadTemplate::source(CapsSet::from_alternatives(source)),
        ])
    }
}
