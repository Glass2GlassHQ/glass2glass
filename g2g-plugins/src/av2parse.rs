// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::caps::framerate_q16_period_ns;
use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, BitstreamAlignment, Caps, CapsConstraint, CapsSet, Colorimetry, ConfigureOutcome,
    Dim, ElementMetadata, FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates,
    PipelinePacket, PixelAspect, Rate, Segment, VideoCodec,
};

use crate::access_unit::{lowers_start, CapsRefinement};
use crate::av2obu::{
    content_colorimetry, obu_at, obus, DisplayOrderClock, PacketDemuxer, SequenceHeader,
    CONTENT_INTERPRETATION, SEQUENCE_HEADER, TEMPORAL_DELIMITER,
};
use crate::video_pts_synth::source_pts;

// far above any real temporal unit
const MOST_PENDING_BYTES: usize = 16 * 1024 * 1024;

fn any_av2() -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::Av2,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    }
}

type TimedTemporalUnit = (Vec<u8>, FrameTiming);

// cuts a byte stream at its temporal delimiters, holding the last unit until the next one or the end
#[derive(Debug, Default)]
struct TemporalUnitFramer {
    pending: Vec<u8>,
    // the start of the first OBU in `pending` not yet whole
    walked: usize,
    // each unit start in `pending` and the timing of the buffer its delimiter came in
    unit_starts: Vec<(usize, FrameTiming)>,
}

impl TemporalUnitFramer {
    fn push(
        &mut self,
        bytes: &[u8],
        timing: FrameTiming,
    ) -> Result<Vec<TimedTemporalUnit>, G2gError> {
        self.pending.extend_from_slice(bytes);
        while let Some(obu) = obu_at(&self.pending, self.walked) {
            if obu.obu_type == TEMPORAL_DELIMITER {
                self.unit_starts.push((obu.start, timing));
            } else if self.unit_starts.is_empty() {
                return Err(G2gError::CapsMismatch);
            }
            self.walked = obu.end;
        }
        if self.pending.len() > MOST_PENDING_BYTES {
            return Err(G2gError::CapsMismatch);
        }
        let last_start = self.unit_starts.last().map_or(0, |&(start, _)| start);
        Ok(self.split_off(last_start))
    }

    fn finish(&mut self) -> Result<Vec<TimedTemporalUnit>, G2gError> {
        if self.walked != self.pending.len() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(self.split_off(self.pending.len()))
    }

    fn split_off(&mut self, complete_through: usize) -> Vec<TimedTemporalUnit> {
        let complete_count = self
            .unit_starts
            .partition_point(|&(start, _)| start < complete_through);
        let starts: Vec<(usize, FrameTiming)> = self.unit_starts.drain(..complete_count).collect();
        let retained = self.pending.split_off(complete_through);
        let complete = core::mem::replace(&mut self.pending, retained);
        for (start, _) in &mut self.unit_starts {
            *start -= complete_through;
        }
        self.walked -= complete_through;
        let ends = starts
            .iter()
            .skip(1)
            .map(|&(start, _)| start)
            .chain([complete.len()]);
        starts
            .iter()
            .zip(ends)
            .map(|(&(start, timing), end)| (complete[start..end].to_vec(), timing))
            .collect()
    }
}

#[derive(Debug, Default)]
pub struct Av2Parse {
    configured: bool,
    caps: CapsRefinement,
    is_reframing: bool,
    framer: TemporalUnitFramer,
    sequence_header: Option<SequenceHeader>,
    stream_colorimetry: Option<Colorimetry>,
    clock: Option<DisplayOrderClock>,
    packets: PacketDemuxer,
    first_unit_stamped: bool,
    emitted: u64,
    last_segment: Option<Segment>,
}

impl Av2Parse {
    pub fn new() -> Self {
        Self::default()
    }

    // splits a byte stream into one temporal unit per frame and stamps the units it leaves unstamped
    pub fn reframing() -> Self {
        Self {
            is_reframing: true,
            ..Self::default()
        }
    }

    async fn refine_caps(&mut self, unit: &[u8], out: &mut dyn OutputSink) -> Result<(), G2gError> {
        for obu in obus(unit).unwrap_or_default() {
            match obu.obu_type {
                SEQUENCE_HEADER => {
                    self.sequence_header =
                        SequenceHeader::parse(obu.payload).or(self.sequence_header);
                }
                CONTENT_INTERPRETATION => {
                    self.stream_colorimetry = content_colorimetry(obu.payload);
                }
                _ => {}
            }
        }
        let Some(sequence_header) = self.sequence_header else {
            return Ok(());
        };
        let caps = Caps::CompressedVideo {
            codec: VideoCodec::Av2,
            width: Dim::Fixed(sequence_header.width),
            height: Dim::Fixed(sequence_header.height),
            framerate: self.caps.framerate(None),
            colorimetry: self
                .caps
                .colorimetry(self.stream_colorimetry.unwrap_or_default()),
            // AV2 codes a pixel aspect only in a colour OBU field this parser skips
            pixel_aspect: self.caps.pixel_aspect(PixelAspect::Any),
            alignment: BitstreamAlignment::Unspecified,
        };
        self.caps.refine(caps, out).await
    }

    fn frame_period_ns(&self) -> Option<u64> {
        match self.caps.framerate(None) {
            Rate::Fixed(q16) => framerate_q16_period_ns(q16),
            _ => None,
        }
    }

    // h264parse opens an unstamped stream at 0 and leaves later units unset without a frame rate
    fn time_unit(&mut self, unit: Vec<u8>, timing: FrameTiming) -> Vec<TimedTemporalUnit> {
        let is_first = !self.first_unit_stamped;
        self.first_unit_stamped = true;
        if source_pts(timing.pts_ns).is_some() {
            return Vec::from([(unit, timing)]);
        }
        let Some(period_ns) = self.frame_period_ns() else {
            let pts_ns = if is_first { 0 } else { FrameTiming::PTS_NONE };
            let unstamped = FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                ..timing
            };
            return Vec::from([(unit, unstamped)]);
        };
        let clock = self
            .clock
            .get_or_insert_with(|| DisplayOrderClock::new(period_ns));
        let Some(pts_ns) = clock.pts_ns(&unit) else {
            let mut units = self.drain_held(timing);
            units.push((
                unit,
                FrameTiming {
                    pts_ns: FrameTiming::PTS_NONE,
                    dts_ns: FrameTiming::PTS_NONE,
                    ..timing
                },
            ));
            return units;
        };
        let units = self.packets.demux(&unit, pts_ns, period_ns);
        stamped(units, timing)
    }

    fn drain_held(&mut self, timing: FrameTiming) -> Vec<TimedTemporalUnit> {
        let held = self.packets.drain();
        stamped(held, timing)
    }

    async fn emit(
        &mut self,
        units: Vec<TimedTemporalUnit>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        for (unit, timing) in units {
            self.refine_caps(&unit, out).await?;
            let frame = Frame::from_system_bytes(unit, timing, self.emitted);
            self.emitted += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }

    async fn emit_last(
        &mut self,
        held: Vec<TimedTemporalUnit>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let mut timed = Vec::new();
        for (unit, timing) in held {
            timed.extend(self.time_unit(unit, timing));
        }
        timed.extend(self.drain_held(FrameTiming::default()));
        self.emit(timed, out).await
    }

    async fn reframe(
        &mut self,
        bytes: &[u8],
        timing: FrameTiming,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let mut timed = Vec::new();
        for (unit, timing) in self.framer.push(bytes, timing)? {
            timed.extend(self.time_unit(unit, timing));
        }
        self.emit(timed, out).await
    }
}

fn stamped(units: Vec<crate::av2obu::TimedUnit>, timing: FrameTiming) -> Vec<TimedTemporalUnit> {
    units
        .into_iter()
        .map(|unit| {
            let timing = FrameTiming {
                pts_ns: unit.pts_ns,
                dts_ns: unit.dts_ns,
                duration_ns: unit.duration_ns,
                ..timing
            };
            (unit.data, timing)
        })
        .collect()
}

impl AsyncElement for Av2Parse {
    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "AV2 parser",
            "Codec/Parser/Video",
            "Frames an AV2 OBU stream and reads its sequence header",
            crate::AARON_BOXER,
        )
    }

    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&any_av2())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(CapsSet::one(any_av2()))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        match absolute_caps {
            Caps::CompressedVideo {
                codec: VideoCodec::Av2,
                ..
            } => {
                self.configured = true;
                Ok(ConfigureOutcome::Accepted)
            }
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let Some(bytes) = frame.domain.as_system_slice() else {
                        out.push(PipelinePacket::DataFrame(frame)).await?;
                        return Ok(());
                    };
                    if self.is_reframing {
                        return self.reframe(bytes, frame.timing, out).await;
                    }
                    self.refine_caps(bytes, out).await?;
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.caps.observe_upstream(&caps);
                    out.push(PipelinePacket::CapsChanged(caps)).await?;
                }
                PipelinePacket::Flush => {
                    self.caps.forget();
                    self.framer = TemporalUnitFramer::default();
                    self.clock = None;
                    self.packets.clear();
                    self.first_unit_stamped = false;
                    self.last_segment = None;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(segment) => {
                    let continued = self
                        .last_segment
                        .is_some_and(|last| lowers_start(&last, &segment));
                    if !continued {
                        // the held units are timed by the segment before this one
                        let held = self.framer.finish().unwrap_or_default();
                        self.emit_last(held, out).await?;
                        self.framer = TemporalUnitFramer::default();
                        self.clock = None;
                        self.first_unit_stamped = false;
                    }
                    self.last_segment = Some(segment);
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                PipelinePacket::Eos => {
                    let held = self.framer.finish()?;
                    self.emit_last(held, out).await?;
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for Av2Parse {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(any_av2())),
            PadTemplate::source(CapsSet::one(any_av2())),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{av2_packets, data_bytes, first_caps, run_packets, AV2_STREAM};

    const FRAME_NS: u64 = 33_333_333;

    fn unit_count() -> usize {
        av2_packets()
            .iter()
            .map(|packet| packet.pictures.len())
            .sum()
    }

    fn reframe(upstream_caps: Option<Caps>, chunk_len: usize) -> Vec<PipelinePacket> {
        let mut parse = Av2Parse::reframing();
        let chunks = AV2_STREAM.chunks(chunk_len).map(|chunk| {
            PipelinePacket::DataFrame(Frame::from_system_bytes(
                chunk.to_vec(),
                FrameTiming::default(),
                0,
            ))
        });
        let packets = upstream_caps
            .map(PipelinePacket::CapsChanged)
            .into_iter()
            .chain(chunks);
        run_packets(&mut parse, &any_av2(), packets).packets
    }

    fn timings(packets: &[PipelinePacket]) -> Vec<FrameTiming> {
        packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => Some(frame.timing),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn splits_a_byte_stream_into_units_and_reads_the_size() {
        let packets = reframe(None, 7);
        assert_eq!(data_bytes(&packets), AV2_STREAM);
        let units: Vec<&[u8]> = packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => frame.domain.as_system_slice(),
                _ => None,
            })
            .collect();
        assert_eq!(units.len(), unit_count());
        assert!(units
            .iter()
            .all(|unit| unit.starts_with(&crate::av2obu::TEMPORAL_DELIMITER_UNIT)));
        assert!(matches!(
            first_caps(&packets),
            Some(Caps::CompressedVideo {
                codec: VideoCodec::Av2,
                width: Dim::Fixed(66),
                height: Dim::Fixed(70),
                ..
            })
        ));
    }

    #[test]
    fn without_a_frame_rate_only_the_first_unit_is_stamped() {
        let timings = timings(&reframe(None, 1000));
        assert_eq!(timings[0].pts_ns, 0);
        assert!(timings[1..]
            .iter()
            .all(|timing| timing.pts_ns == FrameTiming::PTS_NONE));
    }

    #[test]
    fn a_declared_frame_rate_times_the_units_in_display_order() {
        let mut caps = any_av2();
        if let Caps::CompressedVideo { framerate, .. } = &mut caps {
            *framerate = Rate::Fixed(30 << 16);
        }
        let timings = timings(&reframe(Some(caps), 1000));
        let display_order: Vec<u64> = av2_packets()
            .into_iter()
            .flat_map(|packet| packet.pictures)
            .collect();
        let shown: Vec<u64> = timings
            .iter()
            .map(|timing| (timing.pts_ns + FRAME_NS / 2) / FRAME_NS)
            .collect();
        assert_eq!(shown, display_order);
        assert!(timings.is_sorted_by(|timing, next| timing.dts_ns < next.dts_ns));
        assert!(timings.iter().all(|timing| timing.dts_ns <= timing.pts_ns));
    }
}
