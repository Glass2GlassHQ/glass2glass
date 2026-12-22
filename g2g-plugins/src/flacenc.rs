// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::ToString;
use alloc::vec::Vec;

use md5::{Digest, Md5};

use g2g_core::log::{short_type_name, Target};
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    g2g_error, pcm_caps_any_rate_and_channels, AsyncElement, AudioFormat, Caps, CapsConstraint,
    CapsSet, ChannelLayout, ConfigureOutcome, ElementMetadata, FrameTiming, G2gError,
    LatencyReport, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec, Tag, TagList,
};

use crate::annexb::BitWriter;
use crate::flacframe::{
    analysis_window, encode_frame, FlacCoding, FlacShape, MAX_COEFFICIENT_PRECISION, MAX_LPC_ORDER,
    MAX_PARTITION_ORDER,
};
use crate::flacparse::STREAMINFO_BLOCK_TYPE;
use crate::flactag::{native_header, FLAC_MARKER, MAX_FLAC_BLOCK_LEN};
use crate::mux::{push_muxed_bytes, push_muxed_overwrite};
use crate::vorbiscomment::{
    vorbis_comment, FLAC_BLOCK_HEADER_LEN, FLAC_COMMENT_BLOCK_TYPE, VENDOR,
};

const DEFAULT_QUALITY: usize = 5;
const MIN_BLOCK_SIZE: u16 = 16;
const MAX_CHANNELS: u8 = 8;
// STREAMINFO has 20 bits for the rate
const MAX_SAMPLE_RATE: u32 = (1 << 20) - 1;

// what each gst `flacenc quality` sets
const QUALITY_CODINGS: [FlacCoding; 10] = [
    quality_coding(1152, false, 0, 2, 2),
    quality_coding(1152, true, 0, 2, 2),
    quality_coding(1152, true, 0, 0, 3),
    quality_coding(4608, false, 6, 3, 3),
    quality_coding(4608, true, 8, 3, 3),
    quality_coding(4608, true, 8, 3, 3),
    quality_coding(4608, true, 8, 0, 4),
    quality_coding(4608, true, 8, 0, 6),
    quality_coding(4608, true, 12, 0, 6),
    quality_coding(4608, true, 32, 0, MAX_PARTITION_ORDER),
];

const fn quality_coding(
    block_size: u16,
    mid_side_stereo: bool,
    max_lpc_order: usize,
    min_partition_order: u32,
    max_partition_order: u32,
) -> FlacCoding {
    FlacCoding {
        block_size,
        mid_side_stereo,
        max_lpc_order,
        coefficient_precision: None,
        min_partition_order,
        max_partition_order,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PcmInput {
    shape: FlacShape,
    channel_layout: ChannelLayout,
}

impl PcmInput {
    fn from_caps(caps: &Caps) -> Option<Self> {
        let Caps::Audio {
            format,
            channels,
            sample_rate,
            channel_layout,
        } = *caps
        else {
            return None;
        };
        let bits_per_sample = bits_per_sample(format)?;
        let layout_matches =
            channel_layout.is_unspecified() || channel_layout.channels() == channels;
        let encodable = layout_matches
            && (1..=MAX_CHANNELS).contains(&channels)
            && (1..=MAX_SAMPLE_RATE).contains(&sample_rate);
        encodable.then_some(Self {
            shape: FlacShape {
                sample_rate,
                channels,
                bits_per_sample,
            },
            channel_layout,
        })
    }

    fn output_caps(&self) -> Caps {
        flac_caps(
            self.shape.channels,
            self.shape.sample_rate,
            self.channel_layout,
        )
    }

    fn sample_bytes(&self) -> usize {
        self.shape.bits_per_sample as usize / 8
    }

    fn frame_bytes(&self) -> usize {
        self.sample_bytes() * usize::from(self.shape.channels)
    }
}

fn flac_caps(channels: u8, sample_rate: u32, channel_layout: ChannelLayout) -> Caps {
    Caps::Audio {
        format: AudioFormat::Flac,
        channels,
        sample_rate,
        channel_layout,
    }
}

fn bits_per_sample(format: AudioFormat) -> Option<u32> {
    match format {
        AudioFormat::PcmS16Le => Some(16),
        AudioFormat::PcmS24Le => Some(24),
        _ => None,
    }
}

// the layout a decoder gives a bare channel count, RFC 9639 table 19
fn flac_default_layout(channels: u8) -> Option<ChannelLayout> {
    use g2g_core::ChannelPosition::{Bl, Br, Fc, Fl, Fr};
    match channels {
        3 => Some(ChannelLayout::of(&[Fl, Fr, Fc])),
        4 => Some(ChannelLayout::of(&[Fl, Fr, Bl, Br])),
        _ => ChannelLayout::default_for(channels),
    }
}

// the samples of each channel, sign-extended from their packed little-endian bytes
fn deinterleave(pcm: &[u8], input: &PcmInput) -> Vec<Vec<i32>> {
    let sample_bytes = input.sample_bytes();
    (0..usize::from(input.shape.channels))
        .map(|channel| {
            pcm.chunks_exact(input.frame_bytes())
                .map(|frame| {
                    let bytes = &frame[channel * sample_bytes..][..sample_bytes];
                    let mut widened = [0u8; 4];
                    widened[4 - sample_bytes..].copy_from_slice(bytes);
                    i32::from_le_bytes(widened) >> (32 - input.shape.bits_per_sample)
                })
                .collect()
        })
        .collect()
}

// one `fLaC` header and the frames behind it
struct FlacStream {
    input: PcmInput,
    coding: FlacCoding,
    window: Vec<f64>,
    // where the header starts in this element's output
    output_offset: u64,
    frame_count: u64,
    sample_count: u64,
    smallest_frame: u32,
    largest_frame: u32,
    pcm_digest: Md5,
}

impl FlacStream {
    fn new(input: PcmInput, coding: FlacCoding, output_offset: u64) -> Self {
        Self {
            input,
            coding,
            window: analysis_window(usize::from(coding.block_size)),
            output_offset,
            frame_count: 0,
            sample_count: 0,
            smallest_frame: u32::MAX,
            largest_frame: 0,
            pcm_digest: Md5::new(),
        }
    }

    fn encode_block(&mut self, pcm: &[u8]) -> Vec<u8> {
        let channels = deinterleave(pcm, &self.input);
        let block_size = channels[0].len();
        if block_size != self.window.len() {
            self.window = analysis_window(block_size);
        }
        let frame = encode_frame(
            &channels,
            self.frame_count,
            &self.window,
            self.input.shape,
            &self.coding,
        );
        self.frame_count += 1;
        self.sample_count += block_size as u64;
        self.smallest_frame = self.smallest_frame.min(frame.len() as u32);
        self.largest_frame = self.largest_frame.max(frame.len() as u32);
        self.pcm_digest.update(pcm);
        frame
    }

    // zero in STREAMINFO stands for an unknown frame size, sample count or digest
    fn opening_streaminfo(&self) -> Vec<u8> {
        self.streaminfo(0..=0, 0, [0; 16])
    }

    fn final_streaminfo(self) -> Vec<u8> {
        const MAX_COUNTED_SAMPLES: u64 = (1 << 36) - 1;
        let sample_count = Some(self.sample_count)
            .filter(|&count| count <= MAX_COUNTED_SAMPLES)
            .unwrap_or(0);
        let digest = self.pcm_digest.clone().finalize().into();
        self.streaminfo(
            self.smallest_frame..=self.largest_frame,
            sample_count,
            digest,
        )
    }

    fn streaminfo(
        &self,
        frame_sizes: core::ops::RangeInclusive<u32>,
        sample_count: u64,
        pcm_digest: [u8; 16],
    ) -> Vec<u8> {
        let shape = self.input.shape;
        let block_size = u32::from(self.coding.block_size);
        let mut writer = BitWriter::default();
        writer.write_bits(block_size, 16);
        writer.write_bits(block_size, 16);
        writer.write_bits(*frame_sizes.start(), 24);
        writer.write_bits(*frame_sizes.end(), 24);
        writer.write_bits(shape.sample_rate, 20);
        writer.write_bits(u32::from(shape.channels) - 1, 3);
        writer.write_bits(shape.bits_per_sample - 1, 5);
        writer.write_bits((sample_count >> 32) as u32, 4);
        writer.write_bits(sample_count as u32, 32);
        let mut body = writer.into_bytes();
        body.extend_from_slice(&pcm_digest);
        body
    }

    fn header(&self, padding: usize) -> Option<Vec<u8>> {
        const PADDING_BLOCK_TYPE: u8 = 1;
        let streaminfo = self.opening_streaminfo();
        let comment = vorbis_comment(&[], VENDOR, &self.channel_mask_tag());
        let padding = alloc::vec![0; padding];
        let mut blocks: Vec<(u8, &[u8])> = Vec::from([
            (STREAMINFO_BLOCK_TYPE, streaminfo.as_slice()),
            (FLAC_COMMENT_BLOCK_TYPE, comment.as_slice()),
        ]);
        if !padding.is_empty() {
            blocks.push((PADDING_BLOCK_TYPE, padding.as_slice()));
        }
        native_header(&blocks)
    }

    // decoders assume the default layout of the channel count without this comment
    fn channel_mask_tag(&self) -> TagList {
        let layout = self.input.channel_layout;
        let mut tags = TagList::new();
        if !layout.is_unspecified() && Some(layout) != flac_default_layout(layout.channels()) {
            tags.push(Tag::Other {
                key: "WAVEFORMATEXTENSIBLE_CHANNEL_MASK".to_string(),
                value: alloc::format!("0x{:04X}", layout.mask()),
            });
        }
        tags
    }
}

/// Encodes S16LE or S24LE PCM losslessly into a native FLAC stream.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::flacenc::FlacEnc;
///
/// let encoder = FlacEnc::new().with_quality(8);
/// ```
pub struct FlacEnc {
    quality: usize,
    coding: FlacCoding,
    streamable_subset: bool,
    padding: usize,
    input: Option<PcmInput>,
    // caps that take effect once the stream before them is finished
    next_input: Option<PcmInput>,
    stream: Option<FlacStream>,
    pending_pcm: Vec<u8>,
    // the presentation time of the first sample in `pending_pcm`'s stream, and the samples coded since
    anchor_pts_ns: Option<u64>,
    samples_since_anchor: u64,
    caps_sent: bool,
    output_bytes: u64,
    emitted: u64,
    // when the newest input samples arrived
    arrival_ns: u64,
}

impl core::fmt::Debug for FlacEnc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FlacEnc")
            .field("quality", &self.quality)
            .field("coding", &self.coding)
            .field("input", &self.input)
            .field("pending_bytes", &self.pending_pcm.len())
            .field("emitted", &self.emitted)
            .finish()
    }
}

impl Default for FlacEnc {
    fn default() -> Self {
        Self::new()
    }
}

impl FlacEnc {
    pub fn new() -> Self {
        Self {
            quality: DEFAULT_QUALITY,
            coding: QUALITY_CODINGS[DEFAULT_QUALITY],
            streamable_subset: true,
            padding: 0,
            input: None,
            next_input: None,
            stream: None,
            pending_pcm: Vec::new(),
            anchor_pts_ns: None,
            samples_since_anchor: 0,
            caps_sent: false,
            output_bytes: 0,
            emitted: 0,
            arrival_ns: 0,
        }
    }

    /// Set the speed and compression tradeoff, 0 (fastest) to 9 (smallest), which
    /// replaces the block size, stereo, predictor and partition settings.
    /// Values above 9 clamp to 9.
    pub fn with_quality(mut self, quality: usize) -> Self {
        self.set_quality(quality.min(QUALITY_CODINGS.len() - 1));
        self
    }

    fn set_quality(&mut self, quality: usize) {
        self.quality = quality;
        self.coding = QUALITY_CODINGS[quality];
    }

    /// Count of packets pushed downstream, stream headers included.
    pub fn emitted(&self) -> u64 {
        self.emitted
    }

    fn check_coding(&self, input: &PcmInput) -> Result<(), G2gError> {
        if self.streamable_subset && !self.coding.is_streamable(input.shape.sample_rate) {
            g2g_error!(
                Target::category(short_type_name::<Self>()),
                "{:?} at {} Hz is outside the streamable subset, which streamable-subset=false allows",
                self.coding,
                input.shape.sample_rate
            );
            return Err(G2gError::CapsMismatch);
        }
        Ok(())
    }

    async fn push_coded(
        &mut self,
        bytes: Vec<u8>,
        pts_ns: u64,
        duration_ns: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if !self.caps_sent {
            let caps = self.input.ok_or(G2gError::NotConfigured)?.output_caps();
            out.push(PipelinePacket::CapsChanged(caps)).await?;
            self.caps_sent = true;
        }
        self.output_bytes += bytes.len() as u64;
        let timing = FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            duration_ns,
            arrival_ns: self.arrival_ns,
            keyframe: true,
            ..FrameTiming::default()
        };
        push_muxed_bytes(out, bytes, timing, &mut self.emitted).await
    }

    fn next_pts_ns(&self, input: &PcmInput) -> u64 {
        self.anchor_pts_ns.unwrap_or(0)
            + ticks_to_ns(self.samples_since_anchor, input.shape.sample_rate)
    }

    // codes the whole blocks of `pending_pcm`, and at the end of a stream the short block left over
    async fn encode_pending(
        &mut self,
        at_end: bool,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let input = self.input.ok_or(G2gError::NotConfigured)?;
        if self.stream.is_none() {
            if self.pending_pcm.len() < input.frame_bytes() {
                return Ok(());
            }
            let stream = FlacStream::new(input, self.coding, self.output_bytes);
            let header = stream.header(self.padding).ok_or(G2gError::CapsMismatch)?;
            self.stream = Some(stream);
            self.push_coded(header, self.next_pts_ns(&input), 0, out)
                .await?;
        }
        while let Some(stream) = self.stream.as_mut() {
            let left = self.pending_pcm.len() / input.frame_bytes();
            let block_size = usize::from(stream.coding.block_size);
            let samples = if at_end {
                left.min(block_size)
            } else {
                block_size
            };
            if samples == 0 || samples > left {
                break;
            }
            let block: Vec<u8> = self
                .pending_pcm
                .drain(..samples * input.frame_bytes())
                .collect();
            let frame = stream.encode_block(&block);
            let pts_ns = self.next_pts_ns(&input);
            self.samples_since_anchor += samples as u64;
            // from one rounded time to the next, so the durations add up to the stream's length
            let duration_ns = self.next_pts_ns(&input) - pts_ns;
            self.push_coded(frame, pts_ns, duration_ns, out).await?;
        }
        Ok(())
    }

    async fn finish_stream(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        self.encode_pending(true, out).await?;
        self.reset_timeline();
        let Some(stream) = self.stream.take() else {
            return Ok(());
        };
        let streaminfo_offset =
            stream.output_offset + (FLAC_MARKER.len() + FLAC_BLOCK_HEADER_LEN) as u64;
        push_muxed_overwrite(
            out,
            streaminfo_offset,
            stream.final_streaminfo(),
            self.emitted,
        )
        .await
    }

    fn reset_timeline(&mut self) {
        self.pending_pcm.clear();
        self.anchor_pts_ns = None;
        self.samples_since_anchor = 0;
    }

    async fn adopt_next_input(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if let Some(next) = self.next_input.take() {
            self.finish_stream(out).await?;
            self.input = Some(next);
            self.caps_sent = false;
        }
        Ok(())
    }
}

static FLAC_ENC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "quality",
        PropKind::Uint,
        "speed versus compression, 0 (fastest) to 9 (smallest). Sets blocksize, mid-side-stereo, max-lpc-order, qlp-coeff-precision and the partition orders, so set those after it",
    )
    .with_default("5")
    .with_range("0", "9"),
    PropertySpec::new(
        "streamable-subset",
        PropKind::Bool,
        "refuse settings outside the FLAC streamable subset, such as quality 9 at 48 kHz",
    )
    .with_default("true"),
    PropertySpec::new(
        "mid-side-stereo",
        PropKind::Bool,
        "code a stereo block as mid or side channels when that is smaller",
    )
    .with_default("true"),
    PropertySpec::new("blocksize", PropKind::Uint, "samples per channel in a frame")
        .with_default("4608")
        .with_range("16", "65535"),
    PropertySpec::new(
        "max-lpc-order",
        PropKind::Uint,
        "highest linear predictor order, 0 for the fixed predictors only",
    )
    .with_default("8")
    .with_range("0", "32"),
    PropertySpec::new(
        "qlp-coeff-precision",
        PropKind::Uint,
        "bits of each linear predictor coefficient, 5 to 15, or 0 to choose from the block size",
    )
    .with_default("0")
    .with_range("0", "15"),
    PropertySpec::new(
        "min-residual-partition-order",
        PropKind::Uint,
        "fewest residual partitions per block, as a power of two",
    )
    .with_default("3")
    .with_range("0", "15"),
    PropertySpec::new(
        "max-residual-partition-order",
        PropKind::Uint,
        "most residual partitions per block, as a power of two",
    )
    .with_default("3")
    .with_range("0", "15"),
    PropertySpec::new(
        "padding",
        PropKind::Uint,
        "bytes of a PADDING block behind the stream header, 0 for none",
    )
    .with_default("0")
    .with_range("0", "16777215"),
];

fn bounded(value: &PropValue, range: core::ops::RangeInclusive<u64>) -> Result<u64, PropError> {
    let value = value.as_uint().ok_or(PropError::Type)?;
    range
        .contains(&value)
        .then_some(value)
        .ok_or(PropError::Value)
}

impl AsyncElement for FlacEnc {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match upstream_caps {
            Caps::Audio { format, .. } if bits_per_sample(*format).is_some() => {
                Ok(upstream_caps.clone())
            }
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::Audio {
                format,
                channels,
                sample_rate,
                channel_layout,
            } if bits_per_sample(*format).is_some() => {
                CapsSet::one(flac_caps(*channels, *sample_rate, *channel_layout))
            }
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let input = PcmInput::from_caps(absolute_caps).ok_or(G2gError::CapsMismatch)?;
        self.check_coding(&input)?;
        if self.input.is_none() {
            self.input = Some(input);
        }
        self.next_input = (self.input != Some(input)).then_some(input);
        Ok(ConfigureOutcome::Accepted)
    }

    fn latency(&self) -> LatencyReport {
        let block_ns = self.input.map_or(0, |input| {
            ticks_to_ns(u64::from(self.coding.block_size), input.shape.sample_rate)
        });
        LatencyReport {
            live: false,
            min_ns: block_ns,
            max_ns: Some(block_ns),
        }
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "FLAC audio encoder",
            "Codec/Encoder/Audio",
            "Encodes S16LE / S24LE PCM losslessly to FLAC",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        FLAC_ENC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let partition_orders = 0..=u64::from(MAX_PARTITION_ORDER);
        match name {
            "quality" => {
                let highest = QUALITY_CODINGS.len() as u64 - 1;
                self.set_quality(bounded(&value, 0..=highest)? as usize);
            }
            "streamable-subset" => {
                self.streamable_subset = value.as_bool().ok_or(PropError::Type)?;
            }
            "mid-side-stereo" => {
                self.coding.mid_side_stereo = value.as_bool().ok_or(PropError::Type)?;
            }
            "blocksize" => {
                let sizes = u64::from(MIN_BLOCK_SIZE)..=u64::from(u16::MAX);
                self.coding.block_size = bounded(&value, sizes)? as u16;
            }
            "max-lpc-order" => {
                self.coding.max_lpc_order = bounded(&value, 0..=MAX_LPC_ORDER as u64)? as usize;
            }
            "qlp-coeff-precision" => {
                const MIN_COEFFICIENT_PRECISION: u32 = 5;
                let precision = bounded(&value, 0..=u64::from(MAX_COEFFICIENT_PRECISION))? as u32;
                self.coding.coefficient_precision = match precision {
                    0 => None,
                    1..MIN_COEFFICIENT_PRECISION => return Err(PropError::Value),
                    _ => Some(precision),
                };
            }
            "min-residual-partition-order" => {
                self.coding.min_partition_order = bounded(&value, partition_orders)? as u32;
            }
            "max-residual-partition-order" => {
                self.coding.max_partition_order = bounded(&value, partition_orders)? as u32;
            }
            "padding" => {
                self.padding = bounded(&value, 0..=MAX_FLAC_BLOCK_LEN as u64)? as usize;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let coding = &self.coding;
        Some(match name {
            "quality" => PropValue::Uint(self.quality as u64),
            "streamable-subset" => PropValue::Bool(self.streamable_subset),
            "mid-side-stereo" => PropValue::Bool(coding.mid_side_stereo),
            "blocksize" => PropValue::Uint(u64::from(coding.block_size)),
            "max-lpc-order" => PropValue::Uint(coding.max_lpc_order as u64),
            "qlp-coeff-precision" => {
                PropValue::Uint(u64::from(coding.coefficient_precision.unwrap_or(0)))
            }
            "min-residual-partition-order" => {
                PropValue::Uint(u64::from(coding.min_partition_order))
            }
            "max-residual-partition-order" => {
                PropValue::Uint(u64::from(coding.max_partition_order))
            }
            "padding" => PropValue::Uint(self.padding as u64),
            _ => return None,
        })
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            self.adopt_next_input(out).await?;
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let pcm = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    self.arrival_ns = frame.timing.arrival_ns;
                    self.anchor_pts_ns.get_or_insert(frame.timing.pts_ns);
                    self.pending_pcm.extend_from_slice(pcm);
                    self.encode_pending(false, out).await?;
                }
                PipelinePacket::Eos => self.finish_stream(out).await?,
                PipelinePacket::Flush => {
                    self.reset_timeline();
                    out.push(PipelinePacket::Flush).await?;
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

impl PadTemplates for FlacEnc {
    fn pad_templates() -> Vec<PadTemplate> {
        let input = pcm_caps_any_rate_and_channels(|format| bits_per_sample(format).is_some());
        let output = crate::typefind::elementary_audio_caps(AudioFormat::Flac);
        Vec::from([
            PadTemplate::sink(input),
            PadTemplate::source(CapsSet::one(output)),
        ])
    }
}
