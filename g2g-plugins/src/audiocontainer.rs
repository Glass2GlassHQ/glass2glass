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
use g2g_core::runtime::{ElementSeekRoute, SeekController};
use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{
    AsyncElement, AudioFormat, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    ANY_CHANNELS, ANY_SAMPLE_RATE,
};

use crate::compressed_audio_passthrough::push_admitted;
use crate::demuxseek::DemuxSeek;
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
fn parse_output_alternatives() -> CapsSet {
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
fn parse_constraint(encoding: ByteStreamEncoding) -> CapsConstraint<'static> {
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

#[derive(Debug, Clone, Copy)]
pub struct PcmData {
    pub(crate) wire: PcmWire,
    // bytes, `None` when the header declares no size
    pub(crate) declared_len: Option<usize>,
}

impl PcmData {
    // the sample frame at or before `target_ns`
    fn offset_at(&self, target_ns: u64) -> Option<u64> {
        let frame_len = self.wire.frame_len()? as u64;
        let offset = ns_to_ticks(target_ns, self.wire.sample_rate).checked_mul(frame_len)?;
        let last_frame_end = self
            .declared_len
            .map_or(u64::MAX, |len| len as u64 / frame_len * frame_len);
        Some(offset.min(last_frame_end))
    }
}

pub trait PcmHeader: core::fmt::Debug + Default + Send {
    const ENCODING: ByteStreamEncoding;

    fn metadata() -> ElementMetadata;

    // Takes the header off the front of `buf` as it arrives, `Some` once the samples come next.
    fn read(&mut self, buf: &mut Vec<u8>) -> Result<Option<PcmData>, G2gError>;
}

#[derive(Debug, Default)]
pub struct PcmParse<H> {
    configured: bool,
    pub(crate) buf: Vec<u8>,
    // the file offset of the end of `buf`
    received: u64,
    header: H,
    data: Option<PcmData>,
    // the file offset of the first sample
    data_start: u64,
    // bytes left of the declared size
    remaining: Option<usize>,
    // samples of one channel
    samples_sent: u64,
    emitted: u64,
    seek: DemuxSeek<Frame>,
    // the file offset the seek in flight lands on
    seek_landing: Option<u64>,
}

impl<H: PcmHeader> PcmParse<H> {
    pub fn new() -> Self {
        Self::default()
    }

    fn restart(&mut self) {
        *self = Self {
            configured: self.configured,
            emitted: self.emitted,
            seek: core::mem::take(&mut self.seek),
            ..Self::default()
        };
    }

    // samples start at pts 0, so a seek lands at the sample frame at or before its target
    fn poll_seek(&mut self) {
        self.seek.note_stream_start(0);
        let (data, data_start) = (self.data, self.data_start);
        let mut landing = None;
        self.seek.poll_request_indexed(|target_ns| {
            landing = data_start.checked_add(data?.offset_at(target_ns)?);
            landing
        });
        if landing.is_some() {
            self.seek_landing = landing;
        }
    }

    fn resume_at(&mut self, file_offset: u64) -> Result<(), G2gError> {
        let data = self.data.ok_or(G2gError::CapsMismatch)?;
        let frame_len = data.wire.frame_len().ok_or(G2gError::CapsMismatch)?;
        let offset = file_offset - self.data_start;
        self.received = file_offset;
        self.remaining = data.declared_len.map(|len| len - offset as usize);
        self.samples_sent = offset / frame_len as u64;
        Ok(())
    }

    async fn drain(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if self.data.is_none() {
            let Some(data) = self.header.read(&mut self.buf)? else {
                return Ok(());
            };
            self.data = Some(data);
            self.data_start = self.received - self.buf.len() as u64;
            self.remaining = data.declared_len;
            let wire = data.wire;
            let caps = audio_caps(wire.format, wire.channels, wire.sample_rate);
            out.push(PipelinePacket::CapsChanged(caps)).await?;
        }
        self.poll_seek();
        if self.seek.dropping_input() {
            self.buf.clear();
            return Ok(());
        }
        let data = self.data.ok_or(G2gError::NotConfigured)?;
        let wire = data.wire;
        let frame_len = wire.frame_len().ok_or(G2gError::CapsMismatch)?;
        // bytes past the declared samples are trailing chunks
        let ended =
            |remaining: Option<usize>| remaining.is_some_and(|remaining| remaining < frame_len);
        if ended(self.remaining) {
            self.buf.clear();
            return Ok(());
        }
        let available = self
            .remaining
            .map_or(self.buf.len(), |remaining| remaining.min(self.buf.len()));
        let whole = available - available % frame_len;
        if whole == 0 {
            return Ok(());
        }
        let mut samples: Vec<u8> = self.buf.drain(..whole).collect();
        if let Some(remaining) = &mut self.remaining {
            *remaining -= whole;
        }
        if ended(self.remaining) {
            self.buf.clear();
        }
        let sent_bytes = self.samples_sent.saturating_mul(frame_len as u64);
        let ahead_of_target = self
            .seek
            .discard_target_ns(0)
            .and_then(|target_ns| data.offset_at(target_ns))
            .map_or(0, |offset| offset.saturating_sub(sent_bytes))
            .min(whole as u64) as usize;
        samples.drain(..ahead_of_target);
        self.samples_sent += (ahead_of_target / frame_len) as u64;
        if samples.is_empty() {
            return Ok(());
        }
        convert_wire_layout(&mut samples, wire.format, wire.big_endian);
        let position_ns = |samples: u64| ticks_to_ns(samples, wire.sample_rate);
        let pts_ns = position_ns(self.samples_sent);
        self.samples_sent += (samples.len() / frame_len) as u64;
        let end_ns = position_ns(self.samples_sent);
        let timing = FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            duration_ns: end_ns - pts_ns,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(samples, timing, self.emitted);
        self.emitted += 1;
        push_admitted(self.seek.admit_samples(pts_ns, end_ns, frame), out).await
    }
}

impl<H: PcmHeader> AsyncElement for PcmParse<H> {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        H::metadata()
    }

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.seek.with(app, upstream);
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&container_caps(H::ENCODING))
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        parse_constraint(H::ENCODING)
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if *absolute_caps != container_caps(H::ENCODING) {
            return Err(G2gError::CapsMismatch);
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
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
            self.seek.hold_at_segment_end().await;
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.buf.extend_from_slice(slice);
                    self.received += slice.len() as u64;
                    self.drain(out).await?;
                }
                PipelinePacket::Eos => {
                    if self
                        .seek
                        .eos_before_flush(self.seek.dropping_input())
                        .await?
                    {
                        return Ok(());
                    }
                    self.drain(out).await?;
                    self.seek.end_and_wait_for_seek(out).await?;
                }
                // a restarted source ends a stream with a gap, and the next one follows
                PipelinePacket::Gap { .. } => self.drain(out).await?,
                PipelinePacket::Flush => {
                    let keeps_state = self.seek.dropping_input() && self.seek.keeps_state();
                    let landing = self.seek_landing.take().filter(|_| keeps_state);
                    let forward = self.seek.on_flush();
                    self.buf.clear();
                    match landing {
                        Some(file_offset) => self.resume_at(file_offset)?,
                        None => self.restart(),
                    }
                    if forward {
                        out.push(PipelinePacket::Flush).await?;
                    }
                }
                PipelinePacket::CapsChanged(_) => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl<H: PcmHeader> PadTemplates for PcmParse<H> {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(container_caps(H::ENCODING))),
            PadTemplate::source(parse_output_alternatives()),
        ])
    }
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
