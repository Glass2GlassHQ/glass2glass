// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Vorbis audio decoder element (VorbisDec, `vorbis` feature):
//! `Audio{Vorbis}` in, interleaved `Audio{PcmS16Le}` out, via symphonia's
//! pure-Rust decoder (no system library, unlike the libopus-backed
//! [`crate::opusdec::OpusDec`]).
//!
//! Vorbis packets are container-framed (one packet per Ogg packet / Matroska
//! block) and the decoder needs two of the stream's three header packets: the
//! identification header (`\x01vorbis`, channels + rate) and the setup header
//! (`\x05vorbis`, the codebooks). [`crate::oggdemux::OggDemux`] forwards all
//! three in-band ahead of the audio; the prefixes are unambiguous (an audio
//! packet's first byte always has bit 0 clear), so the decoder stashes ident +
//! setup, ignores the comment header, and builds once setup arrives. Output PCM
//! carries the demuxer's packet timing when present (durations from the
//! setup-header mode tables, end-granule clamped, so the decoded PCM is trimmed
//! to match), else it is stamped from the decoded sample count.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::log::{short_type_name, Target};
use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{
    g2g_warn, pcm_caps_any_rate_and_channels, AsyncElement, AudioFormat, Caps, CapsConstraint,
    CapsSet, ChannelLayout, ConfigureOutcome, ElementMetadata, FrameTiming, G2gError, OutputSink,
    PadTemplate, PadTemplates, PipelinePacket, ANY_CHANNELS,
};

use crate::pcmoutput::{pcm_decoder_output, DecodedPcm, PcmOutput};
use crate::symphoniadec::decode_to_s16;
use crate::vorbischannels::vorbis_layout;

use symphonia_codec_vorbis::VorbisDecoder;
use symphonia_core::codecs::audio::well_known::CODEC_ID_VORBIS;
use symphonia_core::codecs::audio::{AudioCodecParameters, AudioDecoder, AudioDecoderOptions};

/// Decodes a Vorbis elementary stream into raw interleaved S16LE PCM.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::vorbisdec::VorbisDec;
///
/// let decoder = VorbisDec::new();
/// ```
pub struct VorbisDec {
    /// The identification header (`\x01vorbis`), held until setup arrives.
    ident: Option<Vec<u8>>,
    dec: Option<VorbisDecoder>,
    channels: u8,
    sample_rate: u32,
    /// Decoded samples (per channel) so far, the PTS accumulator.
    samples: u64,
    configured: bool,
    output: PcmOutput,
}

impl core::fmt::Debug for VorbisDec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // symphonia's VorbisDecoder is not Debug; report the configuration.
        f.debug_struct("VorbisDec")
            .field("channels", &self.channels)
            .field("sample_rate", &self.sample_rate)
            .field("sequence", &self.output.frames_pushed())
            .field("configured", &self.configured)
            .finish()
    }
}

impl Default for VorbisDec {
    fn default() -> Self {
        Self::new()
    }
}

impl VorbisDec {
    pub fn new() -> Self {
        Self {
            ident: None,
            dec: None,
            channels: 0,
            sample_rate: 0,
            samples: 0,
            configured: false,
            output: PcmOutput::default(),
        }
    }

    /// Build the symphonia decoder from the stashed identification header plus
    /// the just-arrived setup header (its non-laced extradata form is the two
    /// concatenated). Channels / rate come from the identification header.
    fn build_decoder(&mut self, setup: &[u8]) -> Result<(), G2gError> {
        let ident = self.ident.as_ref().ok_or(G2gError::NotConfigured)?;
        // Identification header: magic(7), version(4), channels at offset 11,
        // sample rate (LE u32) at offset 12 (validated by the parse below).
        if ident.len() < 16 {
            return Err(G2gError::CapsMismatch);
        }
        self.channels = ident[11];
        self.sample_rate = u32::from_le_bytes([ident[12], ident[13], ident[14], ident[15]]);
        let mut extra = Vec::with_capacity(ident.len() + setup.len());
        extra.extend_from_slice(ident);
        extra.extend_from_slice(setup);
        let mut params = AudioCodecParameters::new();
        params
            .for_codec(CODEC_ID_VORBIS)
            .with_extra_data(extra.into_boxed_slice());
        self.dec = Some(
            VorbisDecoder::try_new(&params, &AudioDecoderOptions::default())
                .map_err(|_| G2gError::CapsMismatch)?,
        );
        Ok(())
    }

    /// Decode one Vorbis packet to interleaved PCM (empty for the
    /// stream-priming first packet, whose window has no predecessor), `None` for a
    /// damaged one.
    fn decode(&mut self, packet: &[u8]) -> Result<Option<DecodedPcm>, G2gError> {
        let dec = self.dec.as_mut().ok_or(G2gError::NotConfigured)?;
        let decoded = match decode_to_s16(dec, packet) {
            Ok(decoded) => decoded,
            // the ffmpeg CLI logs a packet its decoder rejects and decodes on
            Err(error) => {
                g2g_warn!(
                    Target::category(short_type_name::<Self>()),
                    "skipped a {}-byte packet symphonia rejects: {error}",
                    packet.len()
                );
                return Ok(None);
            }
        };
        // symphonia already permutes the Vorbis order into this layout's interleave order
        let channel_layout = vorbis_layout(decoded.channels)
            .map_or(g2g_core::ChannelLayout::UNSPECIFIED, |(layout, _)| layout);
        Ok(Some(DecodedPcm {
            channel_layout,
            ..decoded
        }))
    }
}

impl AsyncElement for VorbisDec {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match upstream_caps {
            Caps::Audio {
                format: AudioFormat::Vorbis,
                ..
            } => Ok(upstream_caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    /// Native `DerivedOutput`: Vorbis in -> interleaved `PcmS16Le` out. Channel
    /// count and rate are only known once the identification header is parsed,
    /// so the output advertises the wildcards with a concrete-rate first
    /// alternative (the fixate fallback; see the same shape in
    /// [`crate::ffmpegaudiodec`]) and the real values arrive via `CapsChanged`.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::Audio {
                format: AudioFormat::Vorbis,
                ..
            } => pcm_decoder_output(
                AudioFormat::PcmS16Le,
                ANY_CHANNELS,
                ChannelLayout::UNSPECIFIED,
            ),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        match absolute_caps {
            Caps::Audio {
                format: AudioFormat::Vorbis,
                ..
            } => {
                self.configured = true;
                Ok(ConfigureOutcome::Accepted)
            }
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Vorbis audio decoder",
            "Codec/Decoder/Audio",
            "Decodes Vorbis to interleaved PcmS16Le (pure Rust, symphonia)",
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
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    // In-band header packets (audio packets have bit 0 of the
                    // first byte clear, so the prefixes cannot alias): stash
                    // ident, skip the comment, build on setup. Codec config,
                    // no PCM out.
                    if slice.starts_with(b"\x01vorbis") {
                        self.ident = Some(slice.to_vec());
                        return Ok(());
                    }
                    if slice.starts_with(b"\x03vorbis") {
                        return Ok(());
                    }
                    if slice.starts_with(b"\x05vorbis") {
                        let setup = slice.to_vec();
                        self.build_decoder(&setup)?;
                        return Ok(());
                    }
                    let Some(mut decoded) = self.decode(slice)? else {
                        return Ok(());
                    };
                    // The first audio packet primes the overlap window and
                    // decodes to nothing; consume it without an empty frame.
                    if decoded.pcm.is_empty() {
                        return Ok(());
                    }
                    let bytes_per_sample_frame = decoded.bytes_per_sample_frame();
                    let decoded_samples = decoded.pcm.len() / bytes_per_sample_frame;
                    let ns = |s: u64| ticks_to_ns(s, self.sample_rate.max(1));
                    // Demux-provided timing (M778): the packet's timeline
                    // duration arrives end-granule clamped, so trim the decoded
                    // PCM to it (the final block's encoder padding drops here).
                    // Input with a pts but no duration (a Matroska block) is
                    // stamped with the packet's pts, as ffmpeg and gst do, and
                    // untimed input self-stamps from the decoded sample count.
                    let (pts_ns, duration_ns, keep) = if frame.timing.duration_ns > 0 {
                        let k =
                            ns_to_ticks(frame.timing.duration_ns, self.sample_rate.max(1)) as usize;
                        (
                            frame.timing.pts_ns,
                            frame.timing.duration_ns,
                            k.min(decoded_samples),
                        )
                    } else if let Some(pts) = frame.timing.pts() {
                        (pts, ns(decoded_samples as u64), decoded_samples)
                    } else {
                        let pts = ns(self.samples);
                        let dur = ns(self.samples + decoded_samples as u64).saturating_sub(pts);
                        (pts, dur, decoded_samples)
                    };
                    self.samples += keep as u64;
                    decoded.pcm.truncate(keep * bytes_per_sample_frame);
                    let timing = FrameTiming {
                        pts_ns,
                        dts_ns: pts_ns,
                        duration_ns,
                        // a Matroska block's DiscardPadding, which the output clips off
                        end_discard_ns: frame.timing.end_discard_ns,
                        ..FrameTiming::default()
                    };
                    self.output.push(timing, decoded, out).await?;
                }
                PipelinePacket::Flush => {
                    // A seek/flush restarts the DSP window and sample clock; the
                    // re-read stream re-sends its headers.
                    if let Some(dec) = self.dec.as_mut() {
                        dec.reset();
                    }
                    self.samples = 0;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::CapsChanged(c) => match &c {
                    // The demuxer's input refine: the decoder reads its real
                    // parameters from the in-band headers, nothing to do.
                    Caps::Audio {
                        format: AudioFormat::Vorbis,
                        ..
                    } => {}
                    // The runner's pre-fixed forward output caps: forward on.
                    Caps::Audio {
                        format: AudioFormat::PcmS16Le,
                        ..
                    } => self.output.forward_caps(c, out).await?,
                    _ => return Err(G2gError::CapsMismatch),
                },
                PipelinePacket::Segment(segment) => {
                    self.output.forward_segment(segment, out).await?;
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for VorbisDec {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(crate::typefind::elementary_audio_caps(
                AudioFormat::Vorbis,
            ))),
            PadTemplate::source(pcm_caps_any_rate_and_channels(|format| {
                format == AudioFormat::PcmS16Le
            })),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oggdemux::OggDemux;
    use crate::testutil::{data_bytes, first_caps, run};
    use g2g_core::{ByteStreamEncoding, ChannelLayout, PropValue, ANY_CHANNELS, ANY_SAMPLE_RATE};

    // libvorbis 5.1: a tone on each channel in turn, a tenth of a second each, in layout order
    const SURROUND_FIXTURE: &[u8] = include_bytes!("../tests/fixtures/vorbis_5_1_48k.ogg");
    const SURROUND_SAMPLE_RATE: u32 = 48_000;
    const TONE_SLOT_SAMPLES: usize = SURROUND_SAMPLE_RATE as usize / 10;

    fn vorbis_packets(ogg: &[u8]) -> Vec<Vec<u8>> {
        let mut demux = OggDemux::new();
        demux
            .set_property("stream", PropValue::Str("vorbis".into()))
            .unwrap();
        let demuxed = run(
            &mut demux,
            &Caps::ByteStream {
                encoding: ByteStreamEncoding::Ogg,
            },
            &[ogg],
        );
        demuxed
            .packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => {
                    Some(frame.domain.require_system_slice("test").unwrap().to_vec())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn surround_plays_each_channel_on_its_labelled_speaker() {
        let packets = vorbis_packets(SURROUND_FIXTURE);
        let buffers: Vec<&[u8]> = packets.iter().map(Vec::as_slice).collect();
        let decoded = run(
            &mut VorbisDec::new(),
            &Caps::Audio {
                format: AudioFormat::Vorbis,
                channels: ANY_CHANNELS,
                sample_rate: ANY_SAMPLE_RATE,
                channel_layout: ChannelLayout::UNSPECIFIED,
            },
            &buffers,
        );
        let layout = ChannelLayout::SURROUND_5_1;
        assert_eq!(
            first_caps(&decoded.packets),
            Some(Caps::Audio {
                format: AudioFormat::PcmS16Le,
                channels: layout.channels(),
                sample_rate: SURROUND_SAMPLE_RATE,
                channel_layout: layout,
            })
        );
        let channels = usize::from(layout.channels());
        let samples: Vec<i16> = data_bytes(&decoded.packets)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&bytes| i16::from_le_bytes(bytes))
            .collect();
        for slot in 0..channels {
            // the middle half of the slot, clear of the transform overlap with its neighbours
            let slot_start = slot * TONE_SLOT_SAMPLES;
            let middle = slot_start + TONE_SLOT_SAMPLES / 4..slot_start + TONE_SLOT_SAMPLES * 3 / 4;
            let energy = |channel: usize| -> f64 {
                middle
                    .clone()
                    .map(|frame| f64::from(samples[frame * channels + channel]))
                    .map(|sample| sample * sample)
                    .sum()
            };
            let loudest = (0..channels).max_by(|&a, &b| energy(a).total_cmp(&energy(b)));
            assert_eq!(
                loudest,
                Some(slot),
                "the tone of slot {slot} plays on channel {slot}"
            );
        }
    }
}
