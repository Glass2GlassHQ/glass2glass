// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::log::short_type_name;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::rtp::RtpTimestampExtender;
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, Frame,
    FrameTiming, G2gError, OutputSink, PadTemplate, PipelinePacket, RtpPayloadFormat,
};

use crate::rtpdepay::{AccessUnit, RtpDepayloader, RtpEncoding};

fn rtp_caps(format: RtpPayloadFormat) -> Caps {
    Caps::Rtp {
        format: Some(format),
        payload_type: None,
        clock_rate: None,
        fmtp: None,
        media: None,
    }
}

// the output caps a payload format names before its SDP parameters are known
fn template_output_caps(format: RtpPayloadFormat) -> Option<Caps> {
    match format {
        RtpPayloadFormat::Mpeg4Generic | RtpPayloadFormat::Mp4aLatm => {
            Some(crate::rtpdepay::ADTS_AAC_CAPS)
        }
        format => RtpEncoding::from_rtp_caps(format, None, None).map(|e| e.output_caps()),
    }
}

pub fn depayloader_pad_templates(format: RtpPayloadFormat) -> Vec<PadTemplate> {
    let output = template_output_caps(format).expect("every registered format has output caps");
    Vec::from([
        PadTemplate::sink(CapsSet::one(rtp_caps(format))),
        PadTemplate::source(CapsSet::one(output)),
    ])
}

#[derive(Debug)]
pub struct RtpDepayloaderElement {
    format: RtpPayloadFormat,
    encoding: Option<RtpEncoding>,
    depayloader: Option<RtpDepayloader>,
    timestamps: RtpTimestampExtender,
    first_timestamp: Option<u64>,
    announced: Option<Caps>,
    units_pushed: u64,
}

impl RtpDepayloaderElement {
    pub fn new(format: RtpPayloadFormat) -> Self {
        Self {
            format,
            encoding: None,
            depayloader: None,
            timestamps: RtpTimestampExtender::default(),
            first_timestamp: None,
            announced: None,
            units_pushed: 0,
        }
    }

    fn encoding_of(&self, caps: &Caps) -> Result<RtpEncoding, G2gError> {
        let Caps::Rtp {
            clock_rate, fmtp, ..
        } = caps.intersect(&rtp_caps(self.format))?
        else {
            return Err(G2gError::CapsMismatch);
        };
        RtpEncoding::from_rtp_caps(self.format, clock_rate, fmtp.as_deref())
            .ok_or(G2gError::CapsMismatch)
    }

    fn access_unit_frame(&mut self, unit: AccessUnit, arrival_ns: u64) -> Option<Frame> {
        let encoding = self.encoding.as_ref()?;
        let timestamp = self.timestamps.extend(unit.rtp_timestamp);
        let first = *self.first_timestamp.get_or_insert(timestamp);
        let pts_ns = ticks_to_ns(timestamp.saturating_sub(first), encoding.clock_rate_hz());
        let keyframe = encoding.is_keyframe(&unit.data);
        let frame = Frame::from_system_bytes(
            unit.data,
            FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                arrival_ns,
                keyframe,
                ..FrameTiming::default()
            },
            self.units_pushed,
        );
        self.units_pushed += 1;
        Some(frame)
    }

    async fn receive(&mut self, frame: Frame, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let packet = frame
            .domain
            .require_system_slice(short_type_name::<Self>())?;
        let depayloader = self.depayloader.as_mut().ok_or(G2gError::NotConfigured)?;
        let units = depayloader.depacketize(packet);
        if units.is_empty() {
            return Ok(());
        }
        let caps = self
            .encoding
            .as_ref()
            .ok_or(G2gError::NotConfigured)?
            .output_caps();
        if self.announced.as_ref() != Some(&caps) {
            out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
            self.announced = Some(caps);
        }
        for unit in units {
            if let Some(frame) = self.access_unit_frame(unit, frame.timing.arrival_ns) {
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }
        }
        Ok(())
    }
}

impl AsyncElement for RtpDepayloaderElement {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "RTP depayloader",
            "Codec/Depayloader/Network/RTP",
            "Reassembles RTP packets, one per input frame, into the access units they carry",
            crate::AARON_BOXER,
        )
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(self.encoding_of(upstream_caps)?.output_caps())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let output =
            template_output_caps(self.format).expect("every registered format has output caps");
        CapsConstraint::Mapping(Vec::from([(
            CapsSet::one(rtp_caps(self.format)),
            CapsSet::one(output),
        )]))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let encoding = self.encoding_of(absolute_caps)?;
        // a mid-stream caps change keeps the access unit being reassembled
        if self.encoding.as_ref() != Some(&encoding) {
            self.depayloader = Some(RtpDepayloader::new(&encoding));
            self.encoding = Some(encoding);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => self.receive(frame, out).await?,
                // the output caps follow the first access unit
                PipelinePacket::CapsChanged(_) => {}
                PipelinePacket::Flush => {
                    self.timestamps = RtpTimestampExtender::default();
                    self.first_timestamp = None;
                    out.push(PipelinePacket::Flush).await?;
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

    const SSRC: u32 = 7;
    const PAYLOAD_TYPE: u8 = 96;

    async fn depayload(element: &mut RtpDepayloaderElement, packets: Vec<Vec<u8>>) -> CollectSink {
        let mut sink = CollectSink::default();
        for packet in packets {
            element
                .process(
                    PipelinePacket::DataFrame(crate::testutil::frame(packet)),
                    &mut sink,
                )
                .await
                .unwrap();
        }
        sink
    }

    fn units(sink: &CollectSink) -> Vec<(Vec<u8>, u64)> {
        sink.packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => Some((
                    frame.domain.as_system_slice().unwrap().to_vec(),
                    frame.timing.pts_ns,
                )),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn h264_fragments_reassemble_into_the_sent_access_units() {
        let first: Vec<u8> = [&[0, 0, 0, 1, 0x65][..], &[0xAB; 300]].concat();
        let second: Vec<u8> = [&[0, 0, 0, 1, 0x41][..], &[0xCD; 40]].concat();
        let mut packetizer = RtpH264Packetizer::new(PAYLOAD_TYPE, SSRC).with_max_payload(100);
        let mut packets = packetizer.packetize(&first, 1000);
        // one frame later on the 90 kHz clock
        packets.extend(packetizer.packetize(&second, 1000 + 3000));

        let mut element = RtpDepayloaderElement::new(RtpPayloadFormat::H264);
        element.configure_pipeline(&Caps::ANY_RTP).unwrap();
        let sink = depayload(&mut element, packets).await;

        assert_eq!(
            units(&sink),
            [(first, 0), (second, 33_333_333)],
            "access units come back whole, stamped from the RTP clock"
        );
        assert_eq!(
            crate::testutil::first_caps(&sink.packets),
            Some(crate::typefind::elementary_video_caps(
                g2g_core::VideoCodec::H264
            ))
        );
    }

    #[tokio::test]
    async fn opus_packets_come_back_one_per_rtp_packet() {
        let opus = alloc::vec![0xFC, 0x01, 0x02];
        let packets = RtpOpusPacketizer::new(PAYLOAD_TYPE, SSRC).packetize(&opus, 960);
        let mut element = RtpDepayloaderElement::new(RtpPayloadFormat::Opus);
        element.configure_pipeline(&Caps::ANY_RTP).unwrap();
        let sink = depayload(&mut element, packets).await;
        assert_eq!(units(&sink), [(opus, 0)]);
    }

    #[test]
    fn aac_without_its_sdp_parameters_is_refused() {
        let mut element = RtpDepayloaderElement::new(RtpPayloadFormat::Mpeg4Generic);
        assert_eq!(
            element.configure_pipeline(&Caps::ANY_RTP).err(),
            Some(G2gError::CapsMismatch),
            "mpeg4-generic needs its fmtp to parse the AU headers"
        );
    }
}
