// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared PCM-file plumbing for AIFF and AU: caps sets, sample emission, and
//! the muxer loop that writes a header then converts each buffer onto the wire.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome, FrameTiming,
    G2gError, OutputSink, PipelinePacket, ANY_CHANNELS, ANY_SAMPLE_RATE,
};

use crate::mux::{audio_layout_changed, refused_input_because, AudioTrackParams};
use crate::pcmendian::{convert_wire_layout, PcmWire, CARRIED};

/// Size fields of a stream whose length is not known when the header is written.
pub(crate) const STREAMING_SIZE: u32 = u32::MAX;
/// Sample rates above this are not audio.
pub(crate) const MAX_SAMPLE_RATE: u32 = 384_000;
/// Widest channel count these containers will accept.
pub(crate) const MAX_CHANNELS: u16 = 16;
/// AIFF and AU both write multi-byte samples big-endian.
const MUX_BIG_ENDIAN: bool = true;

/// What tells one PCM container apart from another. AIFF and AU each define a
/// single `static` of this and hand it to the shared muxer.
#[derive(Debug)]
pub(crate) struct PcmContainer {
    /// The kind of file with its article, for messages.
    pub file: &'static str,
    /// Byte-stream encoding of the file written.
    pub encoding: ByteStreamEncoding,
    /// Whether this container can store a graph format.
    pub supported: fn(AudioFormat) -> bool,
    /// Header bytes for a (format, channels, sample rate, payload size) file.
    pub header: fn(AudioFormat, u16, u32, usize) -> Option<Vec<u8>>,
    /// Hold the samples until EOS so the header can carry final sizes.
    pub finalize_at_eos: bool,
    /// The sample payload is padded up to a multiple of this many bytes.
    pub data_alignment: usize,
}

pub(crate) fn container_caps(encoding: ByteStreamEncoding) -> Caps {
    Caps::ByteStream { encoding }
}

pub(crate) fn audio_caps(format: AudioFormat, channels: u8, sample_rate: u32) -> Caps {
    Caps::Audio {
        format,
        channels,
        sample_rate,
        channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
    }
}

/// Source-pad alternatives a parser advertises before the header is read.
pub(crate) fn parse_output_alternatives() -> CapsSet {
    CapsSet::from_alternatives(
        CARRIED
            .map(|format| audio_caps(format, ANY_CHANNELS, ANY_SAMPLE_RATE))
            .to_vec(),
    )
}

/// Sink-pad alternatives a muxer accepts.
pub(crate) fn mux_input_alternatives() -> Vec<Caps> {
    CARRIED.map(|format| audio_caps(format, 0, 0)).to_vec()
}

/// Parser transform constraint: PCM at a fixable default rate first, then the
/// wildcard, then G.711, matching `wavparse`.
pub(crate) fn parse_constraint(encoding: ByteStreamEncoding) -> CapsConstraint<'static> {
    CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| match input {
        Caps::ByteStream { encoding: e } if *e == encoding => {
            let pcm = |sample_rate| audio_caps(AudioFormat::PcmS16Le, ANY_CHANNELS, sample_rate);
            let mut alternatives = alloc::vec![pcm(48_000), pcm(ANY_SAMPLE_RATE)];
            alternatives.extend(
                CARRIED
                    .iter()
                    .copied()
                    .filter(|f| *f != AudioFormat::PcmS16Le)
                    .map(|format| audio_caps(format, ANY_CHANNELS, ANY_SAMPLE_RATE)),
            );
            CapsSet::from_alternatives(alternatives)
        }
        _ => CapsSet::from_alternatives(Vec::new()),
    }))
}

pub(crate) fn mux_constraint(container: &'static PcmContainer) -> CapsConstraint<'static> {
    CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| match input {
        Caps::Audio { format, .. } if (container.supported)(*format) => {
            CapsSet::one(container_caps(container.encoding))
        }
        _ => CapsSet::from_alternatives(Vec::new()),
    }))
}

#[derive(Debug, Default)]
pub(crate) struct PcmPayload {
    // bytes left of the declared size, `None` when the header declares none
    pub(crate) remaining: Option<usize>,
    // samples of one channel
    samples_sent: u64,
}

impl PcmPayload {
    pub(crate) fn new(declared_len: Option<usize>) -> Self {
        Self {
            remaining: declared_len,
            samples_sent: 0,
        }
    }
}

/// Take whole interleaved sample frames off `buf`, convert them off the wire,
/// and push one data frame. Leaves a trailing partial frame in `buf`.
pub(crate) async fn emit_pcm(
    buf: &mut Vec<u8>,
    payload: &mut PcmPayload,
    wire: &PcmWire,
    sequence: &mut u64,
    out: &mut dyn OutputSink,
) -> Result<(), G2gError> {
    let width = wire
        .format
        .bytes_per_sample()
        .ok_or(G2gError::CapsMismatch)?;
    let frame_bytes = width
        .checked_mul(wire.channels as usize)
        .ok_or(G2gError::CapsMismatch)?;
    if frame_bytes == 0 {
        return Err(G2gError::CapsMismatch);
    }
    // bytes past the declared sample payload are trailing chunks
    let payload_done =
        |remaining: &Option<usize>| remaining.is_some_and(|bytes| bytes < frame_bytes);
    let remaining = &mut payload.remaining;
    if payload_done(remaining) {
        buf.clear();
        return Ok(());
    }
    let available = remaining.map_or(buf.len(), |bytes| bytes.min(buf.len()));
    let whole = available - (available % frame_bytes);
    if whole == 0 {
        return Ok(());
    }
    let mut samples: Vec<u8> = buf.drain(..whole).collect();
    if let Some(bytes) = remaining {
        *bytes -= whole;
    }
    if payload_done(remaining) {
        buf.clear();
    }
    convert_wire_layout(&mut samples, wire.format, wire.big_endian);
    let position_ns = |samples: u64| ticks_to_ns(samples, wire.sample_rate);
    let pts_ns = position_ns(payload.samples_sent);
    payload.samples_sent += (whole / frame_bytes) as u64;
    let timing = FrameTiming {
        pts_ns,
        dts_ns: pts_ns,
        duration_ns: position_ns(payload.samples_sent) - pts_ns,
        ..FrameTiming::default()
    };
    let frame = Frame::from_system_bytes(samples, timing, *sequence);
    *sequence += 1;
    out.push(PipelinePacket::DataFrame(frame)).await?;
    Ok(())
}

pub(crate) type PcmLayout = (AudioFormat, u8, u32);

// `written` is what the only header of `file` states
pub(crate) fn refuse_other_layout(
    muxer: &'static str,
    file: &str,
    written: PcmLayout,
    caps: &Caps,
) -> Result<(), G2gError> {
    let Caps::Audio {
        format,
        channels,
        sample_rate,
        ..
    } = caps
    else {
        return Err(G2gError::CapsMismatch);
    };
    let (written_format, written_channels, written_rate) = written;
    let written_params = AudioTrackParams {
        channels: written_channels,
        sample_rate: written_rate,
    };
    let next_params = AudioTrackParams {
        channels: *channels,
        sample_rate: *sample_rate,
    };
    if *format == written_format && !audio_layout_changed(written_params, next_params) {
        return Ok(());
    }
    let reason = alloc::format!("{file} has one format, channel count and rate");
    Err(refused_input_because(muxer, caps, &reason))
}

/// Muxer state shared by AIFF and AU: header once, then converted samples.
#[derive(Debug, Default)]
pub(crate) struct PcmMux {
    input: Option<PcmLayout>,
    header_written: bool,
    configured: bool,
    emitted: u64,
    pending: Vec<u8>,
}

impl PcmMux {
    pub(crate) fn configure(
        &mut self,
        muxer: &'static str,
        caps: &Caps,
        container: &PcmContainer,
    ) -> Result<ConfigureOutcome, G2gError> {
        if let Some(written) = self.input.filter(|_| self.has_samples()) {
            refuse_other_layout(muxer, container.file, written, caps)?;
            return Ok(ConfigureOutcome::Accepted);
        }
        let Caps::Audio {
            format,
            channels,
            sample_rate,
            ..
        } = caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if !(container.supported)(*format) {
            return Err(G2gError::CapsMismatch);
        }
        self.input = Some((*format, *channels, *sample_rate));
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn has_samples(&self) -> bool {
        self.header_written || !self.pending.is_empty()
    }

    pub(crate) fn intercept(upstream: &Caps, container: &PcmContainer) -> Result<Caps, G2gError> {
        match upstream {
            Caps::Audio { format, .. } if (container.supported)(*format) => Ok(upstream.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn frame(&mut self, bytes: Vec<u8>) -> PipelinePacket {
        self.emitted += 1;
        PipelinePacket::DataFrame(Frame::from_system_bytes(
            bytes,
            Default::default(),
            self.emitted,
        ))
    }

    async fn emit_header(
        &mut self,
        out: &mut dyn OutputSink,
        caps: Caps,
        bytes: Vec<u8>,
    ) -> Result<(), G2gError> {
        out.push(PipelinePacket::CapsChanged(caps)).await?;
        let packet = self.frame(bytes);
        out.push(packet).await?;
        self.header_written = true;
        Ok(())
    }

    pub(crate) fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
        container: &'static PcmContainer,
    ) -> Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>> {
        Box::pin(async move {
            let caps = container_caps(container.encoding);
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let (format, channels, sample_rate) =
                        self.input.ok_or(G2gError::NotConfigured)?;
                    let samples = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    let frame_bytes = format
                        .bytes_per_sample()
                        .and_then(|width| width.checked_mul(channels as usize))
                        .ok_or(G2gError::CapsMismatch)?;
                    if frame_bytes == 0 || samples.len() % frame_bytes != 0 {
                        return Err(G2gError::CapsMismatch);
                    }
                    let mut data = samples.to_vec();
                    convert_wire_layout(&mut data, format, MUX_BIG_ENDIAN);
                    if container.finalize_at_eos {
                        self.pending.extend_from_slice(&data);
                    } else {
                        if !self.header_written {
                            if channels == 0 || sample_rate == 0 {
                                return Err(G2gError::CapsMismatch);
                            }
                            let bytes = (container.header)(format, channels.into(), sample_rate, 0)
                                .ok_or(G2gError::CapsMismatch)?;
                            self.emit_header(out, caps, bytes).await?;
                        }
                        let packet = self.frame(data);
                        out.push(packet).await?;
                    }
                }
                PipelinePacket::CapsChanged(caps) => {
                    if !self.has_samples() {
                        if let Caps::Audio {
                            format,
                            channels,
                            sample_rate,
                            ..
                        } = caps
                        {
                            if (container.supported)(format) {
                                self.input = Some((format, channels, sample_rate));
                            }
                        }
                    }
                }
                PipelinePacket::Eos if self.header_written => {}
                PipelinePacket::Eos if container.finalize_at_eos => {
                    let (format, channels, sample_rate) =
                        self.input.ok_or(G2gError::NotConfigured)?;
                    let alignment = container.data_alignment;
                    if channels == 0 || sample_rate == 0 || alignment == 0 {
                        return Err(G2gError::CapsMismatch);
                    }
                    let payload_size = self.pending.len();
                    let bytes =
                        (container.header)(format, channels.into(), sample_rate, payload_size)
                            .ok_or(G2gError::CapsMismatch)?;
                    self.emit_header(out, caps, bytes).await?;
                    let padding = (alignment - (payload_size % alignment)) % alignment;
                    let padded_size = payload_size
                        .checked_add(padding)
                        .ok_or(G2gError::CapsMismatch)?;
                    self.pending.resize(padded_size, 0);
                    let data = core::mem::take(&mut self.pending);
                    if !data.is_empty() {
                        let packet = self.frame(data);
                        out.push(packet).await?;
                    }
                }
                PipelinePacket::Eos => {
                    if !self.header_written {
                        let (format, channels, sample_rate) =
                            self.input.ok_or(G2gError::NotConfigured)?;
                        if channels == 0 || sample_rate == 0 {
                            return Err(G2gError::CapsMismatch);
                        }
                        let bytes = (container.header)(format, channels.into(), sample_rate, 0)
                            .ok_or(G2gError::CapsMismatch)?;
                        self.emit_header(out, caps, bytes).await?;
                    }
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}
