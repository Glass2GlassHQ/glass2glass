// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Audio gain (`volume`). Scales every PCM sample by a linear `volume` factor
//! (or silences it when `mute` is set), preserving format, channel count, and
//! sample rate. The audio analog of `videobalance`. CPU-only `no_std`.
//!
//! `volume` is a linear multiplier (1.0 = unchanged). Integer results are
//! rounded and clamped to the format's range, float results are not clamped.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::audioconvert::{silence_byte, RAW_AUDIO_FORMATS};
use crate::audiofx::round_half_away;
use crate::pcm_passthrough;

use g2g_core::frame::Frame;
use g2g_core::memory::SystemSlice;
use g2g_core::{
    pcm_caps_any_rate_and_channels, AsyncElement, AudioFormat, Caps, CapsConstraint, CapsSet,
    ConfigureOutcome, ElementMetadata, G2gError, MemoryDomain, OutputSink, PadTemplate,
    PadTemplates, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
};

/// # Example
///
/// ```no_run
/// use g2g_plugins::volume::Volume;
///
/// let vol = Volume::new().with_volume(0.5).with_mute(false);
/// ```
#[derive(Debug)]
pub struct Volume {
    volume: f64,
    mute: bool,
    input: Option<Caps>,
    configured: bool,
    last_caps: Option<Caps>,
    emitted: u64,
}

const UNITY_GAIN: f64 = 1.0;

impl Default for Volume {
    fn default() -> Self {
        Self::new()
    }
}

impl Volume {
    /// Unity gain, unmuted; use the builders or properties to adjust.
    pub fn new() -> Self {
        Self {
            volume: UNITY_GAIN,
            mute: false,
            input: None,
            configured: false,
            last_caps: None,
            emitted: 0,
        }
    }

    pub fn with_volume(mut self, volume: f64) -> Self {
        self.volume = volume;
        self
    }

    pub fn with_mute(mut self, mute: bool) -> Self {
        self.mute = mute;
        self
    }

    fn accept_input(&self, caps: &Caps) -> Result<Caps, G2gError> {
        match caps {
            Caps::Audio {
                format, channels, ..
            } if *channels > 0 && RAW_AUDIO_FORMATS.contains(format) => Ok(caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }
}

fn raw_audio_caps() -> CapsSet {
    pcm_caps_any_rate_and_channels(|format| RAW_AUDIO_FORMATS.contains(&format))
}

impl AsyncElement for Volume {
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
        self.accept_input(upstream_caps)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(raw_audio_caps())
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.input = Some(self.accept_input(absolute_caps)?);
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
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let caps = match &self.input {
                        Some(c) => c.clone(),
                        None => return Err(G2gError::NotConfigured),
                    };
                    let src = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    let unity = self.volume == UNITY_GAIN && !self.mute;
                    let domain = if unity {
                        frame.domain
                    } else {
                        let mut dst = vec![0u8; src.len()].into_boxed_slice();
                        let Caps::Audio { format, .. } = &caps else {
                            return Err(G2gError::CapsMismatch);
                        };
                        apply_gain(src, &mut dst, *format, self.volume, self.mute);
                        MemoryDomain::System(SystemSlice::from_boxed(dst))
                    };

                    if self.last_caps.as_ref() != Some(&caps) {
                        out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                        self.last_caps = Some(caps);
                    }
                    let out_frame = Frame {
                        domain,
                        timing: frame.timing,
                        sequence: self.emitted,
                        meta: Default::default(),
                    };
                    self.emitted += 1;
                    out.push(PipelinePacket::DataFrame(out_frame)).await?;
                }
                PipelinePacket::CapsChanged(c) => {
                    self.input = Some(self.accept_input(&c)?);
                }
                PipelinePacket::Flush => {
                    self.last_caps = None;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(seg) => {
                    out.push(PipelinePacket::Segment(seg)).await?;
                }
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        VOLUME_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Volume",
            "Filter/Effect/Audio",
            "Adjusts audio volume / gain",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "volume" => self.volume = value.as_double().ok_or(PropError::Type)?,
            "mute" => self.mute = value.as_bool().ok_or(PropError::Type)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "volume" => Some(PropValue::Double(self.volume)),
            "mute" => Some(PropValue::Bool(self.mute)),
            _ => None,
        }
    }
}

/// `Volume`'s settable properties.
static VOLUME_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "volume",
        PropKind::Double,
        "linear gain, 0..N (1 = unchanged)",
    ),
    PropertySpec::new("mute", PropKind::Bool, "zero the output when true"),
];

impl PadTemplates for Volume {
    fn pad_templates() -> Vec<PadTemplate> {
        pcm_passthrough::pad_templates(raw_audio_caps())
    }
}

fn scale_samples<const BYTES: usize>(
    src: &[u8],
    dst: &mut [u8],
    scaled: impl Fn([u8; BYTES]) -> [u8; BYTES],
) {
    let samples = src.as_chunks::<BYTES>().0.iter();
    for (sample, out) in samples.zip(dst.as_chunks_mut::<BYTES>().0) {
        *out = scaled(*sample);
    }
}

fn apply_gain(src: &[u8], dst: &mut [u8], format: AudioFormat, volume: f64, mute: bool) {
    const U8_MIDPOINT: f64 = 128.0;
    const S24_MAX: f64 = 8_388_607.0;
    if mute {
        dst.fill(silence_byte(format));
        return;
    }
    let integer =
        |sample: f64, min: f64, max: f64| round_half_away(sample * volume).clamp(min, max);
    match format {
        AudioFormat::PcmU8 => scale_samples(src, dst, |[sample]| {
            let centred = f64::from(sample) - U8_MIDPOINT;
            [(integer(centred, -U8_MIDPOINT, U8_MIDPOINT - 1.0) + U8_MIDPOINT) as u8]
        }),
        AudioFormat::PcmS16Le => scale_samples(src, dst, |bytes| {
            let sample = f64::from(i16::from_le_bytes(bytes));
            (integer(sample, i16::MIN.into(), i16::MAX.into()) as i16).to_le_bytes()
        }),
        AudioFormat::PcmS24Le => scale_samples(src, dst, |[low, middle, high]| {
            let sample = f64::from(i32::from_le_bytes([0, low, middle, high]) >> 8);
            let [low, middle, high, _] =
                (integer(sample, -S24_MAX - 1.0, S24_MAX) as i32).to_le_bytes();
            [low, middle, high]
        }),
        AudioFormat::PcmS32Le => scale_samples(src, dst, |bytes| {
            let sample = f64::from(i32::from_le_bytes(bytes));
            (integer(sample, i32::MIN.into(), i32::MAX.into()) as i32).to_le_bytes()
        }),
        AudioFormat::PcmF32Le => scale_samples(src, dst, |bytes| {
            ((f64::from(f32::from_le_bytes(bytes)) * volume) as f32).to_le_bytes()
        }),
        other => unreachable!("accept_input refuses {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack(samples: &[i16]) -> Vec<u8> {
        let mut v = vec![0u8; samples.len() * 2];
        for (i, s) in samples.iter().enumerate() {
            v[i * 2..i * 2 + 2].copy_from_slice(&s.to_le_bytes());
        }
        v
    }

    fn unpack(bytes: &[u8]) -> Vec<i16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    #[test]
    fn gain_scales_and_clamps() {
        let src = pack(&[1000, -1000, 20000]);
        let mut dst = vec![0u8; src.len()];
        apply_gain(&src, &mut dst, AudioFormat::PcmS16Le, 2.0, false);
        // 20000*2 = 40000 saturates at i16::MAX.
        assert_eq!(unpack(&dst), [2000, -2000, i16::MAX]);
    }

    #[test]
    fn unity_is_identity_and_mute_silences() {
        let src = pack(&[1234, -5678, 32000]);
        let mut dst = vec![0u8; src.len()];
        apply_gain(&src, &mut dst, AudioFormat::PcmS16Le, 1.0, false);
        assert_eq!(dst, src, "volume 1.0 reproduces the input");
        apply_gain(&src, &mut dst, AudioFormat::PcmS16Le, 1.0, true);
        assert_eq!(unpack(&dst), [0, 0, 0], "mute zeroes every sample");
    }

    #[test]
    fn every_pcm_format_is_scaled_in_its_own_encoding() {
        let gained = |format, sample: &[u8]| {
            let mut dst = vec![0u8; sample.len()];
            apply_gain(sample, &mut dst, format, 2.0, false);
            dst
        };
        assert_eq!(
            gained(AudioFormat::PcmU8, &[138, 118, 255]),
            [148, 108, 255]
        );
        assert_eq!(
            gained(AudioFormat::PcmS24Le, &[0x01, 0x02, 0x03, 0xff, 0xff, 0x7f]),
            [0x02, 0x04, 0x06, 0xff, 0xff, 0x7f]
        );
        assert_eq!(
            gained(AudioFormat::PcmS32Le, &(-1_000_001i32).to_le_bytes()),
            (-2_000_002i32).to_le_bytes()
        );
        assert_eq!(
            gained(AudioFormat::PcmF32Le, &0.75f32.to_le_bytes()),
            1.5f32.to_le_bytes()
        );
    }

    #[test]
    fn mute_writes_the_silence_of_the_format() {
        let mut dst = [0u8; 2];
        apply_gain(&[200, 10], &mut dst, AudioFormat::PcmU8, 1.0, true);
        assert_eq!(dst, [128, 128]);
    }

    #[test]
    fn configure_takes_every_pcm_format_and_rejects_compressed_audio() {
        let caps = |format| Caps::Audio {
            format,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        for format in RAW_AUDIO_FORMATS {
            assert!(Volume::new().configure_pipeline(&caps(format)).is_ok());
        }
        assert_eq!(
            Volume::new()
                .configure_pipeline(&caps(AudioFormat::Opus))
                .unwrap_err(),
            G2gError::CapsMismatch
        );
    }
}
