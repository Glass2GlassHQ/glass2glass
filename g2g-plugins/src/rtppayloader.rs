// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::log::short_type_name;
use g2g_core::mediaclock::MediaClock;
use g2g_core::memory::{DomainSet, MemoryDomain, MemoryDomainKind, SystemSlice};
use g2g_core::rtp::{CaptureTimeExtensionIds, RTP_HEADER_LEN};
use g2g_core::{
    AsyncElement, AudioFormat, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata,
    Frame, G2gError, OutputSink, PadTemplate, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, RtpPayloadFormat, VideoCodec, ANY_CHANNELS, ANY_SAMPLE_RATE,
};

use crate::firstsegment::FirstSegmentTimeline;
use crate::rist::random_u32;
use crate::rtpcapturetime::{
    get_capture_time_prop, set_capture_time_prop, CaptureClock, ABS_CAPTURE_TIME_ID_PROPERTY,
    NTP_64_ID_PROPERTY,
};
use crate::rtpklv::rtp_timestamp_at_clock;
use crate::rtpstream::{StreamCodec, StreamConfig, StreamPacketizer};
use crate::sdp::OPUS_CLOCK_HZ;

// gst rtpbasepayload defaults
const DEFAULT_PAYLOAD_TYPE: u8 = 96;
const DEFAULT_MTU: usize = 1400;
const MAX_DYNAMIC_PAYLOAD_TYPE: u64 = 127;
// gst rtpbasepayload's smallest mtu
const MIN_MTU: u64 = 28;
const MAX_MTU: u64 = 65_507;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PayloadedCodec {
    H264,
    H265,
    Opus,
    Aac,
}

impl PayloadedCodec {
    pub fn input_caps(self) -> Caps {
        match self {
            PayloadedCodec::H264 => Caps::any_compressed_video(VideoCodec::H264),
            PayloadedCodec::H265 => Caps::any_compressed_video(VideoCodec::H265),
            PayloadedCodec::Opus => any_audio(AudioFormat::Opus),
            PayloadedCodec::Aac => any_audio(AudioFormat::Aac),
        }
    }

    pub fn payload_format(self) -> RtpPayloadFormat {
        match self {
            PayloadedCodec::H264 => RtpPayloadFormat::H264,
            PayloadedCodec::H265 => RtpPayloadFormat::H265,
            PayloadedCodec::Opus => RtpPayloadFormat::Opus,
            PayloadedCodec::Aac => RtpPayloadFormat::Mpeg4Generic,
        }
    }

    // `None` while the stream has not said its AAC sample rate
    fn clock_rate(self, input: &Caps) -> Option<u32> {
        match (self, input) {
            (PayloadedCodec::H264 | PayloadedCodec::H265, _) => Some(MediaClock::VIDEO_RATE_HZ),
            (PayloadedCodec::Opus, _) => Some(OPUS_CLOCK_HZ),
            (PayloadedCodec::Aac, Caps::Audio { sample_rate, .. }) => {
                (*sample_rate != ANY_SAMPLE_RATE).then_some(*sample_rate)
            }
            (PayloadedCodec::Aac, _) => None,
        }
    }

    fn element_name(self) -> &'static str {
        match self {
            PayloadedCodec::H264 => "RTP H.264 payloader",
            PayloadedCodec::H265 => "RTP H.265 payloader",
            PayloadedCodec::Opus => "RTP Opus payloader",
            PayloadedCodec::Aac => "RTP MPEG4-GENERIC AAC payloader",
        }
    }

    pub fn pad_templates(self) -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(self.input_caps())),
            PadTemplate::source(CapsSet::one(Caps::Rtp {
                format: Some(self.payload_format()),
                payload_type: None,
                clock_rate: None,
                fmtp: None,
                media: None,
            })),
        ])
    }
}

// an audio stream's first frame states the channel count, and AAC's the sample rate
fn media_with_stream_shape(input: &Caps, config: &StreamConfig) -> Caps {
    match (input, config) {
        (
            Caps::Audio {
                format,
                channel_layout,
                ..
            },
            StreamConfig::Aac {
                sample_rate,
                channels,
                ..
            },
        ) => Caps::Audio {
            format: *format,
            channels: *channels,
            sample_rate: *sample_rate,
            channel_layout: *channel_layout,
        },
        (
            Caps::Audio {
                format,
                sample_rate,
                channel_layout,
                ..
            },
            StreamConfig::Opus { channels },
        ) => Caps::Audio {
            format: *format,
            channels: *channels,
            sample_rate: *sample_rate,
            channel_layout: *channel_layout,
        },
        _ => input.clone(),
    }
}

fn any_audio(format: AudioFormat) -> Caps {
    Caps::Audio {
        format,
        channels: ANY_CHANNELS,
        sample_rate: ANY_SAMPLE_RATE,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

#[derive(Debug)]
pub struct RtpPayloader {
    codec: PayloadedCodec,
    payload_type: u8,
    ssrc: u32,
    mtu: usize,
    capture_time_ids: CaptureTimeExtensionIds,
    capture_clock: CaptureClock,
    timeline: FirstSegmentTimeline,
    input: Option<Caps>,
    config: Option<StreamConfig>,
    packetizer: Option<StreamPacketizer>,
    announced: Option<Caps>,
    packets_pushed: u64,
}

impl RtpPayloader {
    pub fn new(codec: PayloadedCodec) -> Self {
        Self {
            codec,
            payload_type: DEFAULT_PAYLOAD_TYPE,
            ssrc: random_u32(),
            mtu: DEFAULT_MTU,
            capture_time_ids: CaptureTimeExtensionIds::default(),
            capture_clock: CaptureClock::default(),
            timeline: FirstSegmentTimeline::default(),
            input: None,
            config: None,
            packetizer: None,
            announced: None,
            packets_pushed: 0,
        }
    }

    fn output_caps(&self, input: &Caps) -> Caps {
        let Some(config) = &self.config else {
            return Caps::Rtp {
                format: Some(self.codec.payload_format()),
                payload_type: Some(self.payload_type),
                clock_rate: self.codec.clock_rate(input),
                fmtp: None,
                media: Some(Box::new(input.clone())),
            };
        };
        Caps::Rtp {
            format: Some(self.codec.payload_format()),
            payload_type: Some(self.payload_type),
            clock_rate: Some(config.clock_rate()),
            fmtp: config.fmtp(),
            media: Some(Box::new(media_with_stream_shape(input, config))),
        }
    }

    async fn announce(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let input = self.input.as_ref().ok_or(G2gError::NotConfigured)?;
        let caps = self.output_caps(input);
        if self.announced.as_ref() == Some(&caps) {
            return Ok(());
        }
        out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
        self.announced = Some(caps);
        Ok(())
    }

    async fn send_frame(
        &mut self,
        mut frame: Frame,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let timing = frame.timing;
        self.timeline.move_to_first_segment(&mut frame.timing);
        let category = short_type_name::<Self>();
        let slice = frame.domain.require_system_slice(category)?;
        if self
            .config
            .as_ref()
            .is_none_or(StreamConfig::lacks_parameter_sets)
        {
            let input = self.input.as_ref().ok_or(G2gError::NotConfigured)?;
            let codec = StreamCodec::from_caps(input).ok_or(G2gError::CapsMismatch)?;
            // gst rtph264pay sends video before its parameter sets and states them once they come
            let config = match StreamConfig::from_first_frame(codec, slice, category) {
                Ok(config) => config,
                Err(error) => StreamConfig::without_parameter_sets(codec).ok_or(error)?,
            };
            if self.packetizer.is_none() {
                self.packetizer = Some(config.packetizer(
                    self.payload_type,
                    self.ssrc,
                    self.mtu - RTP_HEADER_LEN,
                ));
            }
            self.config = Some(config);
        }
        let config = self.config.as_ref().ok_or(G2gError::NotConfigured)?;
        if config.is_config_frame(slice) {
            return Ok(());
        }
        let clock_rate = config.clock_rate();
        let capture_time_ids = config.capture_time_ids(self.capture_time_ids);
        let capture_ntp = if capture_time_ids.is_empty() {
            0
        } else {
            self.capture_clock.capture_ntp(&frame)
        };
        let rtp_timestamp = rtp_timestamp_at_clock(frame.timing.pts_ns, u64::from(clock_rate));
        let packetizer = self.packetizer.as_mut().ok_or(G2gError::NotConfigured)?;
        let packets = packetizer
            .packetize(slice, rtp_timestamp, capture_time_ids, capture_ntp)
            .ok_or_else(|| {
                g2g_core::g2g_error!(
                    self,
                    "an access unit is larger than one RTP AU header allows"
                );
                G2gError::InputRefused
            })?;
        self.announce(out).await?;
        for packet in packets {
            let domain = MemoryDomain::System(SystemSlice::from_boxed(packet.into_boxed_slice()));
            out.push(PipelinePacket::DataFrame(Frame::new(
                domain,
                timing,
                self.packets_pushed,
            )))
            .await?;
            self.packets_pushed += 1;
        }
        Ok(())
    }
}

impl g2g_core::log::LogSource for RtpPayloader {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }
}

impl AsyncElement for RtpPayloader {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            self.codec.element_name(),
            "Codec/Payloader/Network/RTP",
            "Cuts each encoded frame into RTP packets, one packet per output frame",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[
            PropertySpec::new("pt", PropKind::Uint, "RTP payload type")
                .with_default("96")
                .with_range("0", "127"),
            PropertySpec::new(
                "ssrc",
                PropKind::Uint,
                "RTP synchronization source, random by default",
            ),
            PropertySpec::new(
                "mtu",
                PropKind::Uint,
                "largest RTP packet in bytes, header included",
            )
            .with_default("1400")
            .with_range("28", "65507"),
            ABS_CAPTURE_TIME_ID_PROPERTY,
            NTP_64_ID_PROPERTY,
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(result) = set_capture_time_prop(&mut self.capture_time_ids, name, &value) {
            return result;
        }
        let number = value.as_uint().ok_or(PropError::Type);
        match name {
            "pt" => {
                self.payload_type = u8::try_from(number?)
                    .ok()
                    .filter(|pt| u64::from(*pt) <= MAX_DYNAMIC_PAYLOAD_TYPE)
                    .ok_or(PropError::Value)?;
            }
            "ssrc" => self.ssrc = u32::try_from(number?).map_err(|_| PropError::Value)?,
            "mtu" => {
                self.mtu = Some(number?)
                    .filter(|mtu| (MIN_MTU..=MAX_MTU).contains(mtu))
                    .ok_or(PropError::Value)? as usize;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some(value) = get_capture_time_prop(&self.capture_time_ids, name) {
            return Some(value);
        }
        match name {
            "pt" => Some(PropValue::Uint(u64::from(self.payload_type))),
            "ssrc" => Some(PropValue::Uint(u64::from(self.ssrc))),
            "mtu" => Some(PropValue::Uint(self.mtu as u64)),
            _ => None,
        }
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        let input = upstream_caps.intersect(&self.codec.input_caps())?;
        Ok(self.output_caps(&input))
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Mapping(Vec::from([(
            CapsSet::one(self.codec.input_caps()),
            CapsSet::one(Caps::Rtp {
                format: Some(self.codec.payload_format()),
                payload_type: Some(self.payload_type),
                clock_rate: None,
                fmtp: None,
                media: None,
            }),
        )]))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        // the packetizer keeps its sequence numbers across a mid-stream caps change
        self.input = Some(absolute_caps.intersect(&self.codec.input_caps())?);
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => self.send_frame(frame, out).await?,
                // the runner hands a transform its own solved output caps
                PipelinePacket::CapsChanged(caps @ Caps::Rtp { .. }) => {
                    out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                    self.announced = Some(caps);
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.input = Some(caps.intersect(&self.codec.input_caps())?);
                    self.announce(out).await?;
                }
                PipelinePacket::Flush => {
                    self.capture_clock.restart();
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(segment) => {
                    self.timeline.note_segment(segment);
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rtppay::{RtpH264Packetizer, RtpOpusPacketizer};
    use crate::testutil::CollectSink;
    use g2g_core::rtp::RtpHeader;
    use g2g_core::FrameTiming;

    const SSRC: u32 = 0x1234_5678;
    const ONE_SECOND_NS: u64 = 1_000_000_000;
    const SPS: &[u8] = &[0x67, 0x42, 0x00, 0x1e, 0x95, 0xa8];
    const PPS: &[u8] = &[0x68, 0xce, 0x38, 0x80];

    fn annexb(nals: &[&[u8]]) -> Vec<u8> {
        nals.iter()
            .flat_map(|nal| [&[0, 0, 0, 1][..], nal].concat())
            .collect()
    }

    fn keyframe(body_len: usize) -> Vec<u8> {
        let idr: Vec<u8> = [0x65]
            .into_iter()
            .chain((0..body_len).map(|i| i as u8))
            .collect();
        annexb(&[SPS, PPS, &idr])
    }

    fn payloader(codec: PayloadedCodec) -> RtpPayloader {
        let mut payloader = RtpPayloader::new(codec);
        payloader
            .set_property("ssrc", PropValue::Uint(u64::from(SSRC)))
            .unwrap();
        payloader
    }

    async fn push(payloader: &mut RtpPayloader, bytes: Vec<u8>, pts_ns: u64) -> CollectSink {
        let timing = FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        };
        let mut sink = CollectSink::default();
        payloader
            .process(
                PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, timing, 0)),
                &mut sink,
            )
            .await
            .unwrap();
        sink
    }

    fn rtp_packets(sink: &CollectSink) -> Vec<Vec<u8>> {
        sink.packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => {
                    frame.domain.as_system_slice().map(<[u8]>::to_vec)
                }
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn h264_packets_match_the_packetizer_and_the_caps_state_the_stream() {
        let mut pay = payloader(PayloadedCodec::H264);
        pay.set_property("mtu", PropValue::Uint(200)).unwrap();
        pay.configure_pipeline(&PayloadedCodec::H264.input_caps())
            .unwrap();
        let access_unit = keyframe(1000);
        let sink = push(&mut pay, access_unit.clone(), ONE_SECOND_NS).await;

        let expected = RtpH264Packetizer::new(DEFAULT_PAYLOAD_TYPE, SSRC)
            .with_max_payload(200 - RTP_HEADER_LEN)
            .packetize(&access_unit, 90_000);
        assert!(expected.len() > 1, "the access unit fragments");
        assert_eq!(rtp_packets(&sink), expected);
        let Some(Caps::Rtp {
            format,
            payload_type,
            clock_rate,
            fmtp,
            media,
        }) = crate::testutil::first_caps(&sink.packets)
        else {
            panic!("RTP caps come before the first packet");
        };
        assert_eq!(format, Some(RtpPayloadFormat::H264));
        assert_eq!(payload_type, Some(DEFAULT_PAYLOAD_TYPE));
        assert_eq!(clock_rate, Some(MediaClock::VIDEO_RATE_HZ));
        assert!(
            fmtp.is_some_and(|fmtp| fmtp.contains("sprop-parameter-sets")),
            "the parameter sets ride in the caps"
        );
        assert_eq!(media.as_deref(), Some(&PayloadedCodec::H264.input_caps()));
    }

    #[tokio::test]
    async fn the_sequence_continues_across_a_mid_stream_caps_change() {
        let mut pay = payloader(PayloadedCodec::H264);
        let mut sequences = Vec::new();
        for _ in 0..2 {
            pay.configure_pipeline(&PayloadedCodec::H264.input_caps())
                .unwrap();
            let sink = push(&mut pay, keyframe(8), 0).await;
            for packet in rtp_packets(&sink) {
                sequences.push(RtpHeader::parse(&packet).unwrap().header.sequence);
            }
        }
        crate::testutil::assert_consecutive(&sequences);
    }

    #[tokio::test]
    async fn video_before_its_parameter_sets_is_sent_and_the_sets_are_stated_once_they_come() {
        let mut pay = payloader(PayloadedCodec::H264);
        pay.configure_pipeline(&PayloadedCodec::H264.input_caps())
            .unwrap();
        let before = push(&mut pay, annexb(&[&[0x41, 0x9a, 0x02]]), 0).await;
        assert_eq!(
            rtp_packets(&before).len(),
            1,
            "a slice without SPS still goes out"
        );
        let fmtp_of = |sink: &CollectSink| match crate::testutil::first_caps(&sink.packets) {
            Some(Caps::Rtp { fmtp, .. }) => fmtp,
            other => panic!("RTP caps, got {other:?}"),
        };
        assert_eq!(fmtp_of(&before), None);
        let after = push(&mut pay, keyframe(8), 0).await;
        assert!(fmtp_of(&after).is_some_and(|fmtp| fmtp.contains("sprop-parameter-sets")));
    }

    #[tokio::test]
    async fn opus_is_stamped_on_the_48_khz_clock() {
        let mut pay = payloader(PayloadedCodec::Opus);
        pay.configure_pipeline(&PayloadedCodec::Opus.input_caps())
            .unwrap();
        // TOC byte of a 20 ms stereo CELT frame
        let opus_packet = alloc::vec![0xfc, 0x01, 0x02];
        let twenty_ms_ns = 20_000_000;
        let sink = push(&mut pay, opus_packet.clone(), twenty_ms_ns).await;
        let expected =
            RtpOpusPacketizer::new(DEFAULT_PAYLOAD_TYPE, SSRC).packetize(&opus_packet, 960);
        assert_eq!(rtp_packets(&sink), expected);
    }
}
