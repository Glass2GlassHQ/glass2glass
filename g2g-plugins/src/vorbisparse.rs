// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::log::{short_type_name, Target};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    g2g_warn, AsyncElement, AudioFormat, Caps, CapsConstraint, ChannelLayout, ConfigureOutcome,
    ElementMetadata, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
};

use crate::compressed_audio_passthrough::{pad_templates, passthrough_caps, require_format};
use crate::frame_clock::FrameClock;
use crate::mux::is_audio_config_packet;
use crate::ogg::{VorbisLapping, VorbisTiming};
use crate::riff::read_u32;

const IDENTIFICATION_HEADER: u8 = 1;
const SETUP_HEADER: u8 = 5;

// matroska timestamps stray from the sample count by a few milliseconds, a gap in the stream by more
const TIMESTAMP_GAP_NS: u64 = 20_000_000;

fn stream_caps(identification: &[u8]) -> Option<Caps> {
    const CHANNELS_OFFSET: usize = 11;
    const SAMPLE_RATE_OFFSET: usize = 12;
    let channels = *identification.get(CHANNELS_OFFSET)?;
    let sample_rate = read_u32(identification, SAMPLE_RATE_OFFSET)?;
    (channels > 0 && sample_rate > 0).then_some(Caps::Audio {
        format: AudioFormat::Vorbis,
        channels,
        sample_rate,
        channel_layout: ChannelLayout::UNSPECIFIED,
    })
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::vorbisparse::VorbisParse;
///
/// // gst-launch equivalent: matroskademux stream=vorbis ! vorbisparse ! oggmux
/// let parser = VorbisParse::new();
/// ```
#[derive(Debug, Default)]
pub struct VorbisParse {
    configured: bool,
    identification: Vec<u8>,
    sample_rate: u32,
    // `None` until the setup header is in, or when its block sizes cannot be read
    lapping: Option<VorbisLapping>,
    clock: FrameClock,
    // where the packet before ended, `None` at the start and after a seek
    expected_pts_ns: Option<u64>,
    packets: u64,
    last_caps: Option<Caps>,
}

impl VorbisParse {
    pub fn new() -> Self {
        Self::default()
    }

    async fn read_header(
        &mut self,
        header: &[u8],
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        match header.first() {
            Some(&IDENTIFICATION_HEADER) => {
                let caps = stream_caps(header).ok_or(G2gError::CapsMismatch)?;
                if let Caps::Audio { sample_rate, .. } = caps {
                    self.sample_rate = sample_rate;
                }
                self.identification = header.to_vec();
                self.lapping = None;
                if self.last_caps.as_ref() != Some(&caps) {
                    out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                    self.last_caps = Some(caps);
                }
            }
            Some(&SETUP_HEADER) => {
                self.lapping =
                    VorbisTiming::parse(&self.identification, header).map(VorbisLapping::new);
                if self.lapping.is_none() {
                    g2g_warn!(
                        Target::category(short_type_name::<Self>()),
                        "no block sizes in the Vorbis setup header, packets keep their timestamps"
                    );
                }
            }
            _ => {}
        }
        Ok(())
    }
}

const PARSED_FORMATS: &[AudioFormat] = &[AudioFormat::Vorbis];

impl AsyncElement for VorbisParse {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        require_format(PARSED_FORMATS, upstream_caps)?;
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(passthrough_caps(PARSED_FORMATS))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        require_format(PARSED_FORMATS, absolute_caps)?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Vorbis parser",
            "Codec/Parser/Audio",
            "Times Vorbis packets by their sample counts and refines caps",
            crate::AARON_BOXER,
        )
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
                PipelinePacket::DataFrame(mut frame) => {
                    let bytes = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    if is_audio_config_packet(AudioFormat::Vorbis, bytes) {
                        self.read_header(bytes, out).await?;
                    } else if let Some(samples) = self
                        .lapping
                        .as_mut()
                        .and_then(|lapping| lapping.packet_samples(bytes))
                    {
                        let continues = self.expected_pts_ns.is_some_and(|expected| {
                            frame.timing.pts_ns.abs_diff(expected) <= TIMESTAMP_GAP_NS
                        });
                        if !continues {
                            self.clock
                                .note_chunk(self.packets, self.packets, &frame.timing);
                        }
                        let pts_ns = self
                            .clock
                            .frame_pts(self.packets, samples, self.sample_rate);
                        self.packets += 1;
                        frame.timing.pts_ns = pts_ns;
                        frame.timing.dts_ns = pts_ns;
                        let whole_ns = ticks_to_ns(samples, self.sample_rate);
                        // the first packet decodes to nothing, so the second one's timestamp starts the count
                        self.expected_pts_ns =
                            (samples > 0).then_some(pts_ns.saturating_add(whole_ns));
                        // oggdemux shortens the last packet to where the stream ends
                        if frame.timing.duration_ns == 0 || frame.timing.duration_ns > whole_ns {
                            frame.timing.duration_ns = whole_ns;
                        }
                    }
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                PipelinePacket::Flush => {
                    self.clock.reset();
                    self.expected_pts_ns = None;
                    if let Some(lapping) = &mut self.lapping {
                        lapping.reset();
                    }
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(segment) => {
                    self.clock.note_segment(&segment);
                    self.expected_pts_ns = None;
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                // the caps of the identification header replace the upstream ones
                PipelinePacket::CapsChanged(_) => {}
                // The runner emits the final Eos after process(Eos) returns
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for VorbisParse {
    fn pad_templates() -> Vec<PadTemplate> {
        pad_templates(PARSED_FORMATS)
    }
}
