// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared PCM-file plumbing for WAV, AIFF and AU: caps sets, sample emission, and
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

/// What tells one PCM container apart from another. WAV, AIFF and AU each define
/// a single `static` of this and hand it to the shared muxer.
#[derive(Debug)]
pub(crate) struct PcmContainer {
    /// The kind of file with its article, for messages.
    pub file: &'static str,
    /// Byte-stream encoding of the file written.
    pub encoding: ByteStreamEncoding,
    /// Whether this container can store a graph format.
    pub supported: fn(AudioFormat) -> bool,
    /// Header bytes for a (format, channels, sample rate, payload size, ADPCM
    /// block size) file.
    pub header: fn(AudioFormat, u16, u32, usize, usize) -> Option<Vec<u8>>,
    /// Converts in place and returns the bytes of a sample the next buffer ends.
    pub to_wire: fn(&mut Vec<u8>, AudioFormat) -> Result<Vec<u8>, G2gError>,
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

pub(crate) fn to_big_endian_wire(
    data: &mut Vec<u8>,
    format: AudioFormat,
) -> Result<Vec<u8>, G2gError> {
    let width = format.bytes_per_sample().ok_or(G2gError::CapsMismatch)?;
    let unfinished_sample = data.split_off(data.len() - data.len() % width);
    convert_wire_layout(data, format, true);
    Ok(unfinished_sample)
}

/// Muxer state shared by WAV, AIFF and AU: header once, then converted samples.
#[derive(Debug, Default)]
pub(crate) struct PcmMux {
    input: Option<PcmLayout>,
    header_written: bool,
    configured: bool,
    emitted: u64,
    pending: Vec<u8>,
    unfinished_sample: Vec<u8>,
    pub(crate) block_align: usize,
}

impl PcmMux {
    pub(crate) fn emitted(&self) -> u64 {
        self.emitted
    }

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
        // A coded stream negotiates at the `ANY_CHANNELS` / `ANY_SAMPLE_RATE`
        // sentinels and states its real layout in a runtime `CapsChanged`, which
        // still arrives before the first frame, so the header can wait for it.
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
        container: &PcmContainer,
        payload_size: usize,
    ) -> Result<(), G2gError> {
        let (format, channels, sample_rate) = self.input.ok_or(G2gError::NotConfigured)?;
        // no header can say "unknown", so a layout that never arrived fails here
        if channels == 0 || sample_rate == 0 {
            return Err(G2gError::CapsMismatch);
        }
        let bytes = (container.header)(
            format,
            channels.into(),
            sample_rate,
            payload_size,
            self.block_align,
        )
        .ok_or(G2gError::CapsMismatch)?;
        let caps = container_caps(container.encoding);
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
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            if matches!(packet, PipelinePacket::Eos) && !self.unfinished_sample.is_empty() {
                g2g_core::g2g_warn!(
                    g2g_core::log::Target::category(g2g_core::log::short_type_name::<Self>()),
                    "dropped the last {} bytes of the stream, they are not a whole sample",
                    self.unfinished_sample.len()
                );
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let (format, _, _) = self.input.ok_or(G2gError::NotConfigured)?;
                    let samples = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    let mut data = core::mem::take(&mut self.unfinished_sample);
                    data.extend_from_slice(samples);
                    self.unfinished_sample = (container.to_wire)(&mut data, format)?;
                    if container.finalize_at_eos {
                        self.pending.extend_from_slice(&data);
                    } else {
                        if !self.header_written {
                            self.emit_header(out, container, 0).await?;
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
                PipelinePacket::Flush => {
                    self.unfinished_sample.clear();
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Eos if self.header_written => {}
                PipelinePacket::Eos if container.finalize_at_eos => {
                    let alignment = container.data_alignment;
                    if alignment == 0 {
                        return Err(G2gError::CapsMismatch);
                    }
                    let payload_size = self.pending.len();
                    self.emit_header(out, container, payload_size).await?;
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
                PipelinePacket::Eos => self.emit_header(out, container, 0).await?,
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}
