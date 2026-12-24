// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Stereo channel mixer (`audiochannelmix`). Each output channel is a weighted
//! sum of the two input channels, so the four gains swap, fold to mono, or
//! cancel a side. Preserves format, channel count, and sample rate. Stereo
//! only, as in the reference's caps. CPU-only `no_std`.
//!
//! Matches GStreamer's `audiochannelmix`: `left = left-to-left * l +
//! right-to-left * r` and `right = left-to-right * l + right-to-right * r`. The
//! reference is S16-only and clamps to the integer range; every g2g audiofx
//! filter works in f32, so the saturation lands at +-1 instead.

use alloc::vec::Vec;

use g2g_core::{
    AsyncElement, ElementMetadata, PadTemplate, PadTemplates, PropError, PropKind, PropValue,
    PropertySpec,
};

use crate::audiofx::{self, FilterStream, SampleFilter};

/// There is nothing to cross-mix outside a stereo pair.
const CHANNEL_MIX_CHANNELS: u8 = 2;

/// The reference's defaults: the identity mix, each channel to itself.
const DEFAULT_STRAIGHT_GAIN: f64 = 1.0;
const DEFAULT_CROSS_GAIN: f64 = 0.0;
const DEFAULT_STRAIGHT_GAIN_TEXT: &str = "1";
const DEFAULT_CROSS_GAIN_TEXT: &str = "0";

/// # Example
///
/// ```no_run
/// use g2g_plugins::audiochannelmix::AudioChannelMix;
///
/// // swap the two channels.
/// let swap = AudioChannelMix::new()
///     .with_left_to_left(0.0)
///     .with_left_to_right(1.0)
///     .with_right_to_left(1.0)
///     .with_right_to_right(0.0);
/// ```
#[derive(Debug)]
pub struct AudioChannelMix {
    left_to_left: f64,
    left_to_right: f64,
    right_to_left: f64,
    right_to_right: f64,
    stream: FilterStream,
}

impl Default for AudioChannelMix {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioChannelMix {
    pub fn new() -> Self {
        Self {
            left_to_left: DEFAULT_STRAIGHT_GAIN,
            left_to_right: DEFAULT_CROSS_GAIN,
            right_to_left: DEFAULT_CROSS_GAIN,
            right_to_right: DEFAULT_STRAIGHT_GAIN,
            stream: FilterStream::default(),
        }
    }

    pub fn with_left_to_left(mut self, gain: f64) -> Self {
        self.left_to_left = gain;
        self
    }

    pub fn with_left_to_right(mut self, gain: f64) -> Self {
        self.left_to_right = gain;
        self
    }

    pub fn with_right_to_left(mut self, gain: f64) -> Self {
        self.right_to_left = gain;
        self
    }

    pub fn with_right_to_right(mut self, gain: f64) -> Self {
        self.right_to_right = gain;
        self
    }
}

impl SampleFilter for AudioChannelMix {
    const CHANNELS: Option<u8> = Some(CHANNEL_MIX_CHANNELS);

    fn stream(&mut self) -> &mut FilterStream {
        &mut self.stream
    }

    fn apply(&mut self, samples: &mut [f32]) {
        for pair in samples
            .as_chunks_mut::<{ CHANNEL_MIX_CHANNELS as usize }>()
            .0
        {
            let left = pair[0] as f64;
            let right = pair[1] as f64;
            pair[0] = audiofx::clamp_sample(self.left_to_left * left + self.right_to_left * right);
            pair[1] =
                audiofx::clamp_sample(self.left_to_right * left + self.right_to_right * right);
        }
    }
}

impl AsyncElement for AudioChannelMix {
    audiofx::sample_filter_hooks!();

    fn properties(&self) -> &'static [PropertySpec] {
        AUDIOCHANNELMIX_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Simple stereo audio mixer",
            "Filter/Effect/Audio",
            "Mixes left/right channels of stereo audio",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let gain = value.as_double().ok_or(PropError::Type)?;
        if !gain.is_finite() {
            return Err(PropError::Value);
        }
        match name {
            "left-to-left" => self.left_to_left = gain,
            "left-to-right" => self.left_to_right = gain,
            "right-to-left" => self.right_to_left = gain,
            "right-to-right" => self.right_to_right = gain,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let gain = match name {
            "left-to-left" => self.left_to_left,
            "left-to-right" => self.left_to_right,
            "right-to-left" => self.right_to_left,
            "right-to-right" => self.right_to_right,
            _ => return None,
        };
        Some(PropValue::Double(gain))
    }
}

static AUDIOCHANNELMIX_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "left-to-left",
        PropKind::Double,
        "left channel to left channel gain",
    )
    .with_default(DEFAULT_STRAIGHT_GAIN_TEXT),
    PropertySpec::new(
        "left-to-right",
        PropKind::Double,
        "left channel to right channel gain",
    )
    .with_default(DEFAULT_CROSS_GAIN_TEXT),
    PropertySpec::new(
        "right-to-left",
        PropKind::Double,
        "right channel to left channel gain",
    )
    .with_default(DEFAULT_CROSS_GAIN_TEXT),
    PropertySpec::new(
        "right-to-right",
        PropKind::Double,
        "right channel to right channel gain",
    )
    .with_default(DEFAULT_STRAIGHT_GAIN_TEXT),
];

impl PadTemplates for AudioChannelMix {
    fn pad_templates() -> Vec<PadTemplate> {
        audiofx::pad_templates(Self::CHANNELS)
    }
}

#[cfg(test)]
mod tests {
    use g2g_core::{AudioFormat, Caps, G2gError};

    use super::*;

    fn stereo() -> Caps {
        Caps::Audio {
            format: AudioFormat::PcmF32Le,
            channels: CHANNEL_MIX_CHANNELS,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    #[test]
    fn the_default_mix_is_the_identity() {
        let mut element = AudioChannelMix::new();
        element.configure_pipeline(&stereo()).unwrap();
        let mut samples = [0.25f32, -0.5];
        element.apply(&mut samples);
        assert_eq!(samples, [0.25, -0.5]);
    }

    #[test]
    fn a_cross_mix_swaps_the_channels() {
        let mut element = AudioChannelMix::new()
            .with_left_to_left(0.0)
            .with_left_to_right(1.0)
            .with_right_to_left(1.0)
            .with_right_to_right(0.0);
        element.configure_pipeline(&stereo()).unwrap();
        let mut samples = [0.25f32, -0.5];
        element.apply(&mut samples);
        assert_eq!(samples, [-0.5, 0.25]);
    }

    #[test]
    fn a_mix_past_full_scale_saturates() {
        let mut element = AudioChannelMix::new().with_right_to_left(1.0);
        element.configure_pipeline(&stereo()).unwrap();
        let mut samples = [0.75f32, 0.75];
        element.apply(&mut samples);
        assert_eq!(samples[0], 1.0);
    }

    #[test]
    fn mono_is_rejected() {
        let mut element = AudioChannelMix::new();
        let mono = Caps::Audio {
            format: AudioFormat::PcmF32Le,
            channels: 1,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        assert_eq!(
            element.configure_pipeline(&mono).unwrap_err(),
            G2gError::CapsMismatch
        );
    }
}
