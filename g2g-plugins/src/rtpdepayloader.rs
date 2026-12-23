// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::log::short_type_name;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::rtp::{RtpHeader, RtpTimestampExtender};
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, Frame,
    FrameTiming, G2gError, OutputSink, PadTemplate, PipelinePacket, RtpPayloadFormat,
};

use crate::rtpdecodetime::RtpDecodeTimes;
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

enum PacketOrder {
    Next,
    Late,
    Restarted,
}

#[derive(Debug)]
struct RtpStream {
    ssrc: u32,
    last_sequence: u16,
    timestamps: RtpTimestampExtender,
    first_timestamp: u64,
    first_pts_ns: u64,
    newest_pts_ns: u64,
}

impl RtpStream {
    fn starting_at(header: RtpHeader, first_pts_ns: u64) -> Self {
        let mut timestamps = RtpTimestampExtender::default();
        Self {
            ssrc: header.ssrc,
            last_sequence: header.sequence,
            first_timestamp: timestamps.extend(header.timestamp),
            timestamps,
            first_pts_ns,
            newest_pts_ns: first_pts_ns,
        }
    }

    fn pts_ns(&mut self, rtp_timestamp: u32, clock_rate_hz: u32) -> u64 {
        let timestamp = self.timestamps.extend(rtp_timestamp);
        let elapsed_ns = |from: u64, to: u64| ticks_to_ns(to.saturating_sub(from), clock_rate_hz);
        let pts_ns = self
            .first_pts_ns
            .saturating_add(elapsed_ns(self.first_timestamp, timestamp))
            .saturating_sub(elapsed_ns(timestamp, self.first_timestamp));
        self.newest_pts_ns = self.newest_pts_ns.max(pts_ns);
        pts_ns
    }

    fn order_of(&self, header: RtpHeader) -> PacketOrder {
        // gst's max-reorder default: a packet further behind comes from a sender that started over
        const MAX_REORDER: u16 = 100;
        if header.ssrc != self.ssrc {
            return PacketOrder::Restarted;
        }
        match self.last_sequence.wrapping_sub(header.sequence) {
            0..MAX_REORDER => PacketOrder::Late,
            MAX_REORDER..=0x7FFF => PacketOrder::Restarted,
            _ => PacketOrder::Next,
        }
    }
}

#[derive(Debug)]
pub struct RtpDepayloaderElement {
    format: RtpPayloadFormat,
    encoding: Option<RtpEncoding>,
    depayloader: Option<RtpDepayloader>,
    stream: Option<RtpStream>,
    decode_times: RtpDecodeTimes,
    announced: Option<Caps>,
    units_pushed: u64,
}

impl RtpDepayloaderElement {
    pub fn new(format: RtpPayloadFormat) -> Self {
        Self {
            format,
            encoding: None,
            depayloader: None,
            stream: None,
            decode_times: RtpDecodeTimes::default(),
            announced: None,
            units_pushed: 0,
        }
    }

    // `None` for the caps of a payloader that states the parameters only once it has a frame, as `rtpmp4gpay` does
    fn encoding_of(&self, caps: &Caps) -> Result<Option<RtpEncoding>, G2gError> {
        let Caps::Rtp {
            clock_rate, fmtp, ..
        } = caps.intersect(&rtp_caps(self.format))?
        else {
            return Err(G2gError::CapsMismatch);
        };
        let encoding = RtpEncoding::from_rtp_caps(self.format, clock_rate, fmtp.as_deref());
        let names_its_format = matches!(
            caps,
            Caps::Rtp {
                format: Some(_),
                ..
            }
        );
        if encoding.is_none() && !(names_its_format && fmtp.is_none()) {
            return Err(G2gError::CapsMismatch);
        }
        Ok(encoding)
    }

    fn access_unit_frame(&mut self, unit: AccessUnit, arrival_ns: u64) -> Option<Frame> {
        let encoding = self.encoding.as_ref()?;
        let pts_ns = self
            .stream
            .as_mut()?
            .pts_ns(unit.rtp_timestamp, encoding.clock_rate_hz());
        let dts_ns = self.decode_times.decode_time_ns(&unit.data, pts_ns);
        let keyframe = encoding.is_keyframe(&unit.data);
        let frame = Frame::from_system_bytes(
            unit.data,
            FrameTiming {
                pts_ns,
                dts_ns,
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
        let Some(header) = RtpHeader::parse(packet).map(|parsed| parsed.header) else {
            return Ok(());
        };
        let encoding = self.encoding.as_ref().ok_or_else(|| {
            g2g_core::g2g_error!(
                self,
                "the RTP caps have no fmtp, which {} needs ahead of its first packet",
                self.format.encoding_name()
            );
            G2gError::NotConfigured
        })?;
        let order = self
            .stream
            .as_ref()
            .map_or(PacketOrder::Restarted, |stream| stream.order_of(header));
        match (order, self.stream.as_mut()) {
            (PacketOrder::Late, _) => return Ok(()),
            (PacketOrder::Next, Some(stream)) => stream.last_sequence = header.sequence,
            (_, ended) => {
                let ended_pts_ns = ended.map_or(0, |stream| stream.newest_pts_ns);
                // udpsrc leaves the pts at zero, so a second sender carries on from the first
                let first_pts_ns = frame.timing.pts().unwrap_or(0).max(ended_pts_ns);
                self.stream = Some(RtpStream::starting_at(header, first_pts_ns));
                self.depayloader = Some(RtpDepayloader::new(encoding));
            }
        }
        let depayloader = self.depayloader.as_mut().ok_or(G2gError::NotConfigured)?;
        let units = depayloader.depacketize(packet);
        self.push_units(units, frame.timing.arrival_ns, out).await
    }

    async fn push_units(
        &mut self,
        units: Vec<AccessUnit>,
        arrival_ns: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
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
            if let Some(frame) = self.access_unit_frame(unit, arrival_ns) {
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }
        }
        Ok(())
    }
}

impl g2g_core::log::LogSource for RtpDepayloaderElement {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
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
        match self.encoding_of(upstream_caps)? {
            Some(encoding) => Ok(encoding.output_caps()),
            None => template_output_caps(self.format).ok_or(G2gError::CapsMismatch),
        }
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
        let Some(encoding) = self.encoding_of(absolute_caps)? else {
            return Ok(ConfigureOutcome::Accepted);
        };
        // a mid-stream caps change keeps the access unit being reassembled
        if self.encoding.as_ref() != Some(&encoding) {
            self.depayloader = Some(RtpDepayloader::new(&encoding));
            self.decode_times = RtpDecodeTimes::of(encoding.video_codec());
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
                    self.stream = None;
                    let codec = self.encoding.as_ref().and_then(RtpEncoding::video_codec);
                    self.decode_times = RtpDecodeTimes::of(codec);
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Eos => {
                    let last = self.depayloader.as_mut().and_then(RtpDepayloader::finish);
                    self.push_units(last.into_iter().collect(), 0, out).await?;
                }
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
