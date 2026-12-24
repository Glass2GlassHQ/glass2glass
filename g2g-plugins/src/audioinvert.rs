// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Phase inversion (`audioinvert`). Blends the signal with its own negation:
//! `degree` 0 leaves it alone, 0.5 cancels it to silence, 1 flips its phase.
//! Preserves format, channel count, and sample rate. CPU-only `no_std`.
//!
//! Matches GStreamer's `audioinvert`, whose float path is `out = in * (1 -
//! degree) - in * degree`. Every g2g audiofx filter works in f32, so the S16LE
//! stream takes the same transfer function rather than the reference's integer
//! path, which folds the sample around -1 instead of 0.

use alloc::vec::Vec;

use g2g_core::{
    AsyncElement, ElementMetadata, PadTemplate, PadTemplates, PropError, PropKind, PropValue,
    PropertySpec,
};

use crate::audiofx::{self, FilterStream, SampleFilter};

/// `degree` 0 is a pass-through, matching the reference's default.
const DEFAULT_DEGREE: f64 = 0.0;
const DEGREE_MIN: f64 = 0.0;
const DEGREE_MAX: f64 = 1.0;

/// The reference's float transfer function: a linear blend between the signal
/// and its negation.
pub(crate) fn invert_sample(sample: f32, degree: f64) -> f32 {
    (sample as f64 * (1.0 - degree) - sample as f64 * degree) as f32
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::audioinvert::AudioInvert;
///
/// let invert = AudioInvert::new().with_degree(1.0);
/// ```
#[derive(Debug)]
pub struct AudioInvert {
    degree: f64,
    stream: FilterStream,
}

impl Default for AudioInvert {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioInvert {
    pub fn new() -> Self {
        Self {
            degree: DEFAULT_DEGREE,
            stream: FilterStream::default(),
        }
    }

    pub fn with_degree(mut self, degree: f64) -> Self {
        self.degree = degree.clamp(DEGREE_MIN, DEGREE_MAX);
        self
    }
}

impl SampleFilter for AudioInvert {
    fn stream(&mut self) -> &mut FilterStream {
        &mut self.stream
    }

    fn apply(&mut self, samples: &mut [f32]) {
        for sample in samples.iter_mut() {
            *sample = invert_sample(*sample, self.degree);
        }
    }
}

impl AsyncElement for AudioInvert {
    audiofx::sample_filter_hooks!();

    fn properties(&self) -> &'static [PropertySpec] {
        AUDIOINVERT_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Audio inversion",
            "Filter/Effect/Audio",
            "Swaps upper and lower half of audio samples",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "degree" => self.degree = audiofx::double_in_range(value, DEGREE_MIN, DEGREE_MAX)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "degree" => Some(PropValue::Double(self.degree)),
            _ => None,
        }
    }
}

static AUDIOINVERT_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "degree",
    PropKind::Double,
    "degree of inversion: 0 leaves the signal, 0.5 silences it, 1 flips its phase",
)
.with_range("0", "1")
.with_default("0")];

impl PadTemplates for AudioInvert {
    fn pad_templates() -> Vec<PadTemplate> {
        audiofx::pad_templates(Self::CHANNELS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degree_zero_is_a_pass_through() {
        assert_eq!(invert_sample(0.25, 0.0), 0.25);
    }

    #[test]
    fn degree_one_negates() {
        assert_eq!(invert_sample(0.25, 1.0), -0.25);
    }

    #[test]
    fn half_degree_cancels() {
        assert_eq!(invert_sample(0.25, 0.5), 0.0);
    }

    #[test]
    fn degree_is_range_checked() {
        let mut e = AudioInvert::new();
        assert_eq!(
            e.set_property("degree", PropValue::Double(1.5))
                .unwrap_err(),
            PropError::Value
        );
    }
}
