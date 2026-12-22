// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::log::short_type_name;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, AudioFormat, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec,
};

use crate::audiofx::{passthrough_caps, PcmScratch};
use crate::mathf;
use crate::pcm_passthrough;

// an integer format has no samples past full scale to compress
const LIMITED_FORMATS: [AudioFormat; 1] = [AudioFormat::PcmF32Le];

const THRESHOLD: f64 = 0.5;
const FULL_SCALE: f64 = 1.0;

// samples above -6 dB follow a tanh curve that levels off at full scale
fn limit(sample: f32) -> f32 {
    let magnitude = f64::from(sample).abs();
    if magnitude <= THRESHOLD {
        return sample;
    }
    let range = FULL_SCALE - THRESHOLD;
    let limited = THRESHOLD + range * mathf::tanh((magnitude - THRESHOLD) / range);
    (limited as f32).copysign(sample)
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::rglimiter::RgLimiter;
///
/// // gst-launch equivalent: rgvolume pre-amp=6 headroom=10 ! rglimiter
/// let limiter = RgLimiter::new();
/// ```
#[derive(Debug)]
pub struct RgLimiter {
    enabled: bool,
    configured: bool,
    scratch: PcmScratch,
}

impl Default for RgLimiter {
    fn default() -> Self {
        Self::new()
    }
}

impl RgLimiter {
    pub fn new() -> Self {
        Self {
            enabled: true,
            configured: false,
            scratch: PcmScratch::default(),
        }
    }

    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

fn require_float(caps: &Caps) -> Result<(), G2gError> {
    match caps {
        Caps::Audio {
            format, channels, ..
        } if LIMITED_FORMATS.contains(format) && *channels > 0 => Ok(()),
        _ => Err(G2gError::CapsMismatch),
    }
}

impl AsyncElement for RgLimiter {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        require_float(upstream_caps)?;
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(passthrough_caps(&LIMITED_FORMATS, None))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        require_float(absolute_caps)?;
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
                PipelinePacket::DataFrame(mut frame) => {
                    if self.enabled {
                        frame = self.scratch.transform_frame(
                            frame,
                            AudioFormat::PcmF32Le,
                            short_type_name::<Self>(),
                            |samples| {
                                for sample in samples {
                                    *sample = limit(*sample);
                                }
                            },
                        )?;
                    }
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                PipelinePacket::CapsChanged(caps) => {
                    require_float(&caps)?;
                    out.push(PipelinePacket::CapsChanged(caps)).await?;
                }
                // The runner emits the final Eos after process(Eos) returns
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        RGLIMITER_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "ReplayGain limiter",
            "Filter/Effect/Audio",
            "Compresses samples above -6 dB so none exceeds full scale",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "enabled" => self.enabled = value.as_bool().ok_or(PropError::Type)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "enabled" => Some(PropValue::Bool(self.enabled)),
            _ => None,
        }
    }
}

static RGLIMITER_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "enabled",
    PropKind::Bool,
    "false passes the samples through unchanged",
)
.with_default("true")];

impl PadTemplates for RgLimiter {
    fn pad_templates() -> Vec<PadTemplate> {
        pcm_passthrough::pad_templates(passthrough_caps(&LIMITED_FORMATS, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_matches_gst() {
        // GStreamer 1.28 rglimiter's output for each input sample
        let gst: [(f32, f32); 10] = [
            (0.25, 0.25),
            (0.5, 0.5),
            (0.51, 0.5099987),
            (0.75, 0.7310586),
            (1.0, 0.8807971),
            (1.5, 0.9820138),
            (4.0, 0.9999992),
            (-0.5, -0.5),
            (-0.6, -0.5986877),
            (-3.0, -0.9999546),
        ];
        for (input, expected) in gst {
            assert!((limit(input) - expected).abs() < 1e-6, "{input}");
        }
        assert_eq!(limit(1.0e9), 1.0);
    }
}
