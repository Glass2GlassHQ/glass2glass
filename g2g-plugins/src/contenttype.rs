// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::{AudioFormat, ByteStreamEncoding, Caps, TextFormat, VideoCodec};

use crate::audiocontainer::audio_caps;
use crate::pcmendian::PcmWire;
use crate::typefind::{elementary_audio_caps, elementary_video_caps};

#[derive(Debug, Clone, Copy)]
enum Media {
    Container(ByteStreamEncoding),
    Audio(AudioFormat),
    Image(VideoCodec),
    Text(TextFormat),
}

const MEDIA_TYPES: [(&str, Media); 36] = [
    ("audio/mpeg", Media::Audio(AudioFormat::Mp3)),
    ("audio/mp3", Media::Audio(AudioFormat::Mp3)),
    ("audio/x-mp3", Media::Audio(AudioFormat::Mp3)),
    ("audio/x-mpeg", Media::Audio(AudioFormat::Mp3)),
    ("audio/aac", Media::Audio(AudioFormat::Aac)),
    ("audio/aacp", Media::Audio(AudioFormat::Aac)),
    ("audio/x-aac", Media::Audio(AudioFormat::Aac)),
    ("audio/ac3", Media::Audio(AudioFormat::Ac3)),
    ("audio/eac3", Media::Audio(AudioFormat::Eac3)),
    ("audio/flac", Media::Audio(AudioFormat::Flac)),
    ("audio/x-flac", Media::Audio(AudioFormat::Flac)),
    ("audio/ogg", Media::Container(ByteStreamEncoding::Ogg)),
    ("video/ogg", Media::Container(ByteStreamEncoding::Ogg)),
    ("application/ogg", Media::Container(ByteStreamEncoding::Ogg)),
    ("audio/wav", Media::Container(ByteStreamEncoding::Wav)),
    ("audio/wave", Media::Container(ByteStreamEncoding::Wav)),
    ("audio/x-wav", Media::Container(ByteStreamEncoding::Wav)),
    ("audio/vnd.wave", Media::Container(ByteStreamEncoding::Wav)),
    ("video/mp2t", Media::Container(ByteStreamEncoding::MpegTs)),
    // one progressive or fragmented resource, where IsoBmff is the segment form HLS and DASH fetch
    ("video/mp4", Media::Container(ByteStreamEncoding::Mp4)),
    ("audio/mp4", Media::Container(ByteStreamEncoding::Mp4)),
    ("audio/x-m4a", Media::Container(ByteStreamEncoding::Mp4)),
    ("video/quicktime", Media::Container(ByteStreamEncoding::Mp4)),
    ("video/webm", Media::Container(ByteStreamEncoding::Matroska)),
    ("audio/webm", Media::Container(ByteStreamEncoding::Matroska)),
    (
        "video/x-matroska",
        Media::Container(ByteStreamEncoding::Matroska),
    ),
    (
        "audio/x-matroska",
        Media::Container(ByteStreamEncoding::Matroska),
    ),
    ("video/x-flv", Media::Container(ByteStreamEncoding::Flv)),
    ("video/x-msvideo", Media::Container(ByteStreamEncoding::Avi)),
    (
        "multipart/x-mixed-replace",
        Media::Container(ByteStreamEncoding::Multipart),
    ),
    ("image/jpeg", Media::Image(VideoCodec::Mjpeg)),
    ("image/png", Media::Image(VideoCodec::Png)),
    ("image/webp", Media::Image(VideoCodec::WebP)),
    ("image/gif", Media::Image(VideoCodec::Gif)),
    ("text/vtt", Media::Text(TextFormat::WebVtt)),
    ("application/ttml+xml", Media::Text(TextFormat::Ttml)),
];

// RFC 2586: big-endian 16-bit PCM
const LINEAR_PCM: &str = "audio/L16";

fn split_parameters(content_type: &str) -> (&str, &str) {
    let (media_type, parameters) = content_type.split_once(';').unwrap_or((content_type, ""));
    (media_type.trim(), parameters)
}

fn parameter<'a>(parameters: &'a str, name: &str) -> Option<&'a str> {
    parameters.split(';').find_map(|parameter| {
        let (key, value) = parameter.split_once('=')?;
        key.trim()
            .eq_ignore_ascii_case(name)
            .then(|| value.trim().trim_matches('"'))
    })
}

pub(crate) fn linear_pcm(content_type: &str) -> Option<PcmWire> {
    // gst's defaults for a type without the parameters
    const DEFAULT_CHANNELS: u8 = 2;
    const DEFAULT_SAMPLE_RATE: u32 = 44_100;
    let (media_type, parameters) = split_parameters(content_type);
    if !media_type.eq_ignore_ascii_case(LINEAR_PCM) {
        return None;
    }
    let channels = parameter(parameters, "channels")
        .map_or(Some(DEFAULT_CHANNELS), |channels| channels.parse().ok())
        .filter(|channels| *channels > 0)?;
    let sample_rate = parameter(parameters, "rate")
        .map_or(Some(DEFAULT_SAMPLE_RATE), |rate| rate.parse().ok())
        .filter(|rate| *rate > 0)?;
    Some(PcmWire {
        format: AudioFormat::PcmS16Le,
        channels,
        sample_rate,
        big_endian: true,
    })
}

// `None` for a type that names no media format, `application/octet-stream` among them
pub(crate) fn content_type_caps(content_type: &str) -> Option<Caps> {
    if let Some(pcm) = linear_pcm(content_type) {
        return Some(audio_caps(pcm.format, pcm.channels, pcm.sample_rate));
    }
    let (media_type, _) = split_parameters(content_type);
    let (_, media) = MEDIA_TYPES
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(media_type))?;
    Some(match *media {
        Media::Container(encoding) => Caps::ByteStream { encoding },
        Media::Audio(format) => elementary_audio_caps(format),
        Media::Image(codec) => elementary_video_caps(codec),
        Media::Text(format) => Caps::Text { format },
    })
}
