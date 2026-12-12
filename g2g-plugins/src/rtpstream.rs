// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::mediaclock::MediaClock;
use g2g_core::rtp::CaptureTimeExtensionIds;
use g2g_core::{AudioFormat, Caps, G2gError, VideoCodec};

use crate::aacparse::{
    audio_specific_config_info, is_leading_aac_config, muxer_access_unit,
    muxer_audio_specific_config,
};
use crate::annexb::{parameter_sets, split_annexb};
use crate::opusparse::{is_opus_config, parse_opus_head, parse_toc};
use crate::rtppay::{RtpAacPacketizer, RtpH264Packetizer, RtpH265Packetizer, RtpOpusPacketizer};
use crate::sdp::OPUS_CLOCK_HZ;
#[cfg(feature = "udp-egress")]
use crate::sdp::{aac_fmtp, h264_fmtp, h265_fmtp, opus_fmtp};
#[cfg(feature = "rtsp-client-sink")]
use crate::sdp::{aac_media_section, h264_media_section, h265_media_section, opus_media_section};

const MAX_OPUS_CHANNELS: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamCodec {
    H264,
    H265,
    Aac,
    // zero when the caps leave the count to the stream
    Opus { channels: u8 },
}

impl StreamCodec {
    pub(crate) fn from_caps(caps: &Caps) -> Option<Self> {
        match caps {
            Caps::CompressedVideo {
                codec: VideoCodec::H264,
                ..
            } => Some(StreamCodec::H264),
            Caps::CompressedVideo {
                codec: VideoCodec::H265,
                ..
            } => Some(StreamCodec::H265),
            Caps::Audio {
                format: AudioFormat::Aac,
                ..
            } => Some(StreamCodec::Aac),
            Caps::Audio {
                format: AudioFormat::Opus,
                channels,
                ..
            } if *channels <= MAX_OPUS_CHANNELS => Some(StreamCodec::Opus {
                channels: *channels,
            }),
            _ => None,
        }
    }
}

// what the ANNOUNCE describes for one stream, read from its first frame
#[derive(Debug, Clone)]
pub(crate) enum StreamConfig {
    H264 {
        sps: Vec<u8>,
        pps: Vec<u8>,
    },
    H265 {
        vps: Vec<u8>,
        sps: Vec<u8>,
        pps: Vec<u8>,
    },
    Aac {
        audio_specific_config: Vec<u8>,
        sample_rate: u32,
        channels: u8,
    },
    Opus {
        channels: u8,
    },
}

impl StreamConfig {
    // `category` names the element in the log line a malformed AAC config gets
    pub(crate) fn from_first_frame(
        codec: StreamCodec,
        frame: &[u8],
        category: &'static str,
    ) -> Result<Self, G2gError> {
        match codec {
            StreamCodec::H264 => {
                let sets = parameter_sets(VideoCodec::H264, &split_annexb(frame))?;
                Ok(StreamConfig::H264 {
                    sps: sets[0].to_vec(),
                    pps: sets[1].to_vec(),
                })
            }
            StreamCodec::H265 => {
                let sets = parameter_sets(VideoCodec::H265, &split_annexb(frame))?;
                Ok(StreamConfig::H265 {
                    vps: sets[0].to_vec(),
                    sps: sets[1].to_vec(),
                    pps: sets[2].to_vec(),
                })
            }
            StreamCodec::Aac => {
                let audio_specific_config =
                    muxer_audio_specific_config(frame, category)?.ok_or(G2gError::CapsMismatch)?;
                let info = audio_specific_config_info(&audio_specific_config)
                    .ok_or(G2gError::CapsMismatch)?;
                Ok(StreamConfig::Aac {
                    audio_specific_config,
                    sample_rate: info.sample_rate,
                    channels: info.channels,
                })
            }
            StreamCodec::Opus { channels } if channels != 0 => Ok(StreamConfig::Opus { channels }),
            // a demuxer leaves the count unknown, a leading OpusHead or the TOC byte says it
            StreamCodec::Opus { .. } => {
                let channels = if is_opus_config(frame) {
                    parse_opus_head(frame).map(|(channels, _)| channels)
                } else {
                    parse_toc(frame).map(|toc| toc.channels)
                };
                let channels = channels
                    .filter(|channels| *channels <= MAX_OPUS_CHANNELS)
                    .ok_or(G2gError::CapsMismatch)?;
                Ok(StreamConfig::Opus { channels })
            }
        }
    }

    // a demuxed stream's leading config frame describes the stream and is not sent as media
    pub(crate) fn is_config_frame(&self, frame: &[u8]) -> bool {
        match self {
            StreamConfig::Aac {
                audio_specific_config,
                ..
            } => is_leading_aac_config(audio_specific_config, frame),
            StreamConfig::Opus { .. } => is_opus_config(frame),
            StreamConfig::H264 { .. } | StreamConfig::H265 { .. } => false,
        }
    }

    // a video stream before any frame has carried its parameter sets, `None` for audio
    #[cfg(feature = "udp-egress")]
    pub(crate) fn without_parameter_sets(codec: StreamCodec) -> Option<Self> {
        match codec {
            StreamCodec::H264 => Some(StreamConfig::H264 {
                sps: Vec::new(),
                pps: Vec::new(),
            }),
            StreamCodec::H265 => Some(StreamConfig::H265 {
                vps: Vec::new(),
                sps: Vec::new(),
                pps: Vec::new(),
            }),
            StreamCodec::Aac | StreamCodec::Opus { .. } => None,
        }
    }

    #[cfg(feature = "udp-egress")]
    pub(crate) fn lacks_parameter_sets(&self) -> bool {
        match self {
            StreamConfig::H264 { sps, .. } | StreamConfig::H265 { sps, .. } => sps.is_empty(),
            StreamConfig::Aac { .. } | StreamConfig::Opus { .. } => false,
        }
    }

    #[cfg(feature = "udp-egress")]
    pub(crate) fn fmtp(&self) -> Option<String> {
        if self.lacks_parameter_sets() {
            return None;
        }
        match self {
            StreamConfig::H264 { sps, pps } => h264_fmtp(Some(sps), Some(pps)),
            StreamConfig::H265 { vps, sps, pps } => Some(h265_fmtp(vps, sps, pps)),
            StreamConfig::Aac {
                audio_specific_config,
                ..
            } => Some(aac_fmtp(audio_specific_config)),
            StreamConfig::Opus { channels } => opus_fmtp(*channels),
        }
    }

    #[cfg(feature = "rtsp-client-sink")]
    pub(crate) fn media_section(&self, payload_type: u8, stream_id: usize) -> String {
        match self {
            StreamConfig::H264 { sps, pps } => {
                h264_media_section(payload_type, Some(sps), Some(pps), stream_id)
            }
            StreamConfig::H265 { vps, sps, pps } => {
                h265_media_section(payload_type, vps, sps, pps, stream_id)
            }
            StreamConfig::Aac {
                audio_specific_config,
                sample_rate,
                channels,
            } => aac_media_section(
                payload_type,
                audio_specific_config,
                *sample_rate,
                *channels,
                stream_id,
            ),
            StreamConfig::Opus { channels } => {
                opus_media_section(payload_type, *channels, stream_id)
            }
        }
    }

    pub(crate) fn video_codec(&self) -> Option<VideoCodec> {
        match self {
            StreamConfig::H264 { .. } => Some(VideoCodec::H264),
            StreamConfig::H265 { .. } => Some(VideoCodec::H265),
            StreamConfig::Aac { .. } | StreamConfig::Opus { .. } => None,
        }
    }

    // only the video packetizers write capture time
    pub(crate) fn capture_time_ids(
        &self,
        requested: CaptureTimeExtensionIds,
    ) -> CaptureTimeExtensionIds {
        match self.video_codec() {
            Some(_) => requested,
            None => CaptureTimeExtensionIds::default(),
        }
    }

    pub(crate) fn clock_rate(&self) -> u32 {
        match self {
            StreamConfig::H264 { .. } | StreamConfig::H265 { .. } => MediaClock::VIDEO_RATE_HZ,
            StreamConfig::Aac { sample_rate, .. } => *sample_rate,
            StreamConfig::Opus { .. } => OPUS_CLOCK_HZ,
        }
    }

    pub(crate) fn packetizer(
        &self,
        payload_type: u8,
        ssrc: u32,
        max_payload: usize,
    ) -> StreamPacketizer {
        match self {
            StreamConfig::H264 { .. } => StreamPacketizer::H264(
                RtpH264Packetizer::new(payload_type, ssrc).with_max_payload(max_payload),
            ),
            StreamConfig::H265 { .. } => StreamPacketizer::H265(
                RtpH265Packetizer::new(payload_type, ssrc).with_max_payload(max_payload),
            ),
            StreamConfig::Aac {
                audio_specific_config,
                ..
            } => StreamPacketizer::Aac {
                packetizer: RtpAacPacketizer::new(payload_type, ssrc).with_max_payload(max_payload),
                audio_specific_config: audio_specific_config.clone(),
            },
            // RFC 7587 sends each Opus packet whole
            StreamConfig::Opus { .. } => {
                StreamPacketizer::Opus(RtpOpusPacketizer::new(payload_type, ssrc))
            }
        }
    }
}

#[derive(Debug)]
pub(crate) enum StreamPacketizer {
    H264(RtpH264Packetizer),
    H265(RtpH265Packetizer),
    Aac {
        packetizer: RtpAacPacketizer,
        audio_specific_config: Vec<u8>,
    },
    Opus(RtpOpusPacketizer),
}

impl StreamPacketizer {
    // `capture_time_ids` is empty for audio, see `StreamConfig::capture_time_ids`
    pub(crate) fn packetize(
        &mut self,
        frame: &[u8],
        rtp_timestamp: u32,
        capture_time_ids: CaptureTimeExtensionIds,
        capture_ntp: u64,
    ) -> Option<Vec<Vec<u8>>> {
        match self {
            StreamPacketizer::H264(p) => Some(p.packetize_with_capture_time(
                frame,
                rtp_timestamp,
                capture_time_ids,
                capture_ntp,
            )),
            StreamPacketizer::H265(p) => Some(p.packetize_with_capture_time(
                frame,
                rtp_timestamp,
                capture_time_ids,
                capture_ntp,
            )),
            StreamPacketizer::Aac {
                packetizer,
                audio_specific_config,
            } => packetizer.packetize(
                muxer_access_unit(audio_specific_config, frame),
                rtp_timestamp,
            ),
            StreamPacketizer::Opus(p) => Some(p.packetize_with_capture_time(
                frame,
                rtp_timestamp,
                capture_time_ids,
                capture_ntp,
            )),
        }
    }
}
