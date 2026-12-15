// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Synthetic audio source, the audio analog of `VideoTestSrc`. Emits
//! interleaved signed 16-bit PCM (`AudioFormat::PcmS16Le`) buffers of a
//! deterministic test waveform at a fixed sample rate. CPU-only, `no_std`.
//!
//! Waveforms: `sine`, `square`, `saw`, `triangle`, `white-noise`, `silence`. The
//! sine uses Bhaskara I's approximation (pure f32 arithmetic, no libm), accurate
//! to ~0.2% of full scale; the rest are exact ramps / a deterministic hash, so
//! every waveform keeps the element in the crate baseline (no libm).

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::clock::ClockSync;
use g2g_core::frame::Frame;
use g2g_core::query::LatencyReport;
use g2g_core::runtime::SourceLoop;
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    pcm_caps_any_rate_and_channels, AudioFormat, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    PropError, PropKind, PropValue, PropertySpec,
};

use crate::livesource::LivePacer;

/// Samples per emitted buffer: 10 ms at the configured rate.
const BUFFER_MS: u64 = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wave {
    /// `tone_hz` sine at half full scale.
    Sine,
    /// `tone_hz` square at half full scale.
    Square,
    /// `tone_hz` rising sawtooth ramp (-half to +half full scale per period).
    Saw,
    /// `tone_hz` triangle, phased like the sine (0 at the start, peak at 1/4).
    Triangle,
    /// Deterministic per-sample pseudo-random noise at half full scale,
    /// independent of `tone_hz`.
    WhiteNoise,
    Silence,
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::audiotestsrc::{AudioTestSrc, Wave};
///
/// // 48 kHz stereo 440 Hz square wave, 100 buffers then EOS.
/// let src = AudioTestSrc::new(48_000, 2, 440, 100).with_wave(Wave::Square);
/// ```
#[derive(Debug)]
pub struct AudioTestSrc {
    sample_rate: u32,
    channels: u8,
    tone_hz: u32,
    wave: Wave,
    target_buffers: u64,
    samples_per_buffer: Option<u64>,
    configured: bool,
    is_live: bool,
    clock_sync: Option<ClockSync>,
}

impl AudioTestSrc {
    pub fn new(sample_rate: u32, channels: u8, tone_hz: u32, target_buffers: u64) -> Self {
        assert!(
            sample_rate > 0 && channels > 0,
            "rate and channels must be non-zero"
        );
        Self {
            sample_rate,
            channels,
            tone_hz,
            wave: Wave::Sine,
            target_buffers,
            samples_per_buffer: None,
            configured: false,
            is_live: false,
            clock_sync: None,
        }
    }

    fn samples_per_buffer(&self) -> u64 {
        self.samples_per_buffer
            .unwrap_or((self.sample_rate as u64 * BUFFER_MS / 1000).max(1))
    }

    pub fn with_wave(mut self, wave: Wave) -> Self {
        self.wave = wave;
        self
    }

    fn caps(&self) -> Caps {
        Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: self.channels,
            sample_rate: self.sample_rate,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    /// Sample value at absolute sample index `n`, half full scale.
    fn sample(&self, n: u64) -> i16 {
        const HALF: f32 = (i16::MAX / 2) as f32;
        // Noise is tone-independent: a deterministic hash of the sample index.
        if self.wave == Wave::WhiteNoise {
            return (noise_unit(n) * HALF) as i16;
        }
        let tone_hz = self.tone_hz.max(1);
        // a tone above the sample rate has no whole sample per cycle
        if tone_hz > self.sample_rate {
            return 0;
        }
        let phase = crate::mathf::tone_phase_turns(n, f64::from(tone_hz), self.sample_rate);
        match self.wave {
            Wave::Silence => 0,
            Wave::Square => {
                if phase < 0.5 {
                    i16::MAX / 2
                } else {
                    -(i16::MAX / 2)
                }
            }
            Wave::Sine => (crate::mathf::sin_turns(phase) * HALF) as i16,
            Wave::Saw => ((2.0 * phase - 1.0) * HALF) as i16,
            Wave::Triangle => (tri_turns(phase) * HALF) as i16,
            // Handled above before the period calculation.
            Wave::WhiteNoise => unreachable!(),
        }
    }
}

/// Triangle for t in [0, 1): 0 -> +1 -> -1 -> 0, sharing the sine's phase
/// (zero at the start, peak a quarter in). Exact, no libm.
fn tri_turns(t: f32) -> f32 {
    if t < 0.25 {
        4.0 * t
    } else if t < 0.75 {
        2.0 - 4.0 * t
    } else {
        4.0 * t - 4.0
    }
}

/// Deterministic pseudo-random value in [-1, 1) from a sample index, via a
/// SplitMix64-style integer hash. Stable per index so output is reproducible.
fn noise_unit(n: u64) -> f32 {
    let mut h = n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 29;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 32;
    ((h & 0xFFFF) as f32 / 32_768.0) - 1.0
}

impl SourceLoop for AudioTestSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn latency(&self) -> LatencyReport {
        if !self.is_live {
            return LatencyReport::ZERO;
        }
        LatencyReport::live(
            ticks_to_ns(self.samples_per_buffer(), self.sample_rate),
            None,
        )
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(self.caps()))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(self.caps()))))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let samples_per_buffer = self.samples_per_buffer();
            let buffer_duration_ns = ticks_to_ns(samples_per_buffer, self.sample_rate);
            let mut pacer = if self.is_live {
                let sync = self.clock_sync.clone().ok_or(G2gError::NotConfigured)?;
                Some(LivePacer::new(sync))
            } else {
                None
            };

            for seq in 0..self.target_buffers {
                let base = seq * samples_per_buffer;
                let mut bytes =
                    Vec::with_capacity(samples_per_buffer as usize * self.channels as usize * 2);
                for s in 0..samples_per_buffer {
                    let v = self.sample(base + s);
                    for _ in 0..self.channels {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }

                let stream_time_ns = seq * buffer_duration_ns;
                let pts = match &mut pacer {
                    Some(pacer) => pacer.wait_for(stream_time_ns).await?,
                    None => stream_time_ns,
                };
                #[cfg(feature = "std")]
                let arrival_ns = g2g_core::metrics::monotonic_ns();
                #[cfg(not(feature = "std"))]
                let arrival_ns: u64 = 0;
                let frame = Frame::from_system_bytes(
                    bytes,
                    FrameTiming {
                        pts_ns: pts,
                        dts_ns: pts,
                        duration_ns: buffer_duration_ns,
                        capture_ns: pts,
                        arrival_ns,
                        keyframe: false, // audio: every buffer is independent
                        ..FrameTiming::default()
                    },
                    seq,
                );
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }

            out.push(PipelinePacket::Eos).await?;
            Ok(self.target_buffers)
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        AUDIOTESTSRC_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Audio test source",
            "Source/Audio",
            "Generates a synthetic audio test tone",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "samplerate" => self.sample_rate = value.as_uint().ok_or(PropError::Type)? as u32,
            "channels" => self.channels = value.as_uint().ok_or(PropError::Type)? as u8,
            "freq" => self.tone_hz = value.as_uint().ok_or(PropError::Type)? as u32,
            "num-buffers" => crate::numbuffers::set_num_buffers(&mut self.target_buffers, &value)?,
            "is-live" => self.is_live = value.as_bool().ok_or(PropError::Type)?,
            "samplesperbuffer" => {
                let samples = value.as_int().ok_or(PropError::Type)?;
                if samples < 1 {
                    return Err(PropError::Value);
                }
                self.samples_per_buffer = Some(samples as u64);
            }
            "wave" => {
                let s = value.as_str().ok_or(PropError::Type)?;
                self.wave = wave_from_str(s).ok_or(PropError::Value)?;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "samplerate" => Some(PropValue::Uint(self.sample_rate as u64)),
            "channels" => Some(PropValue::Uint(self.channels as u64)),
            "freq" => Some(PropValue::Uint(self.tone_hz as u64)),
            "num-buffers" => Some(crate::numbuffers::get_num_buffers(self.target_buffers)),
            "is-live" => Some(PropValue::Bool(self.is_live)),
            "samplesperbuffer" => Some(PropValue::Int(self.samples_per_buffer() as i64)),
            "wave" => Some(PropValue::Str(wave_to_str(self.wave).into())),
            _ => None,
        }
    }
}

/// `AudioTestSrc`'s settable properties.
static AUDIOTESTSRC_PROPS: &[PropertySpec] = &[
    crate::livesource::IS_LIVE_PROPERTY,
    PropertySpec::new("samplerate", PropKind::Uint, "samples per second"),
    PropertySpec::new("channels", PropKind::Uint, "channel count"),
    PropertySpec::new("freq", PropKind::Uint, "test tone frequency in Hz"),
    crate::numbuffers::num_buffers_property("buffers to emit then EOS (-1 = forever)"),
    PropertySpec::new(
        "samplesperbuffer",
        PropKind::Int,
        "Number of samples in each outgoing buffer, 10 ms at the sample rate when unset",
    )
    .with_range("1", "2147483647"),
    PropertySpec::new(
        "wave",
        PropKind::Str,
        "waveform: sine | square | saw | triangle | white-noise | silence",
    ),
];

/// Parse a `wave` property string to a [`Wave`].
fn wave_from_str(s: &str) -> Option<Wave> {
    match s {
        "sine" => Some(Wave::Sine),
        "square" => Some(Wave::Square),
        "saw" => Some(Wave::Saw),
        "triangle" => Some(Wave::Triangle),
        "white-noise" => Some(Wave::WhiteNoise),
        "silence" => Some(Wave::Silence),
        _ => None,
    }
}

/// The `wave` property string for a [`Wave`].
fn wave_to_str(w: Wave) -> &'static str {
    match w {
        Wave::Sine => "sine",
        Wave::Square => "square",
        Wave::Saw => "saw",
        Wave::Triangle => "triangle",
        Wave::WhiteNoise => "white-noise",
        Wave::Silence => "silence",
    }
}

impl PadTemplates for AudioTestSrc {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::source(pcm_caps_any_rate_and_channels(
            |format| format == AudioFormat::PcmS16Le,
        ))])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEASURED_SECONDS: u64 = 10;

    // cycles started within MEASURED_SECONDS, counted by rising zero crossings
    fn measured_cycles(sample_rate: u32, tone_hz: u32) -> u64 {
        let src = AudioTestSrc::new(sample_rate, 1, tone_hz, 1);
        let samples = u64::from(sample_rate) * MEASURED_SECONDS;
        let rising = (1..samples)
            .filter(|&n| src.sample(n - 1) < 0 && src.sample(n) >= 0)
            .count() as u64;
        // the cycle starting at sample 0 has no earlier sample to cross from
        rising + 1
    }

    #[test]
    fn tones_play_at_their_exact_frequency() {
        assert_eq!(measured_cycles(48_000, 440), 440 * MEASURED_SECONDS);
        assert_eq!(measured_cycles(44_100, 1_000), 1_000 * MEASURED_SECONDS);
    }

    #[test]
    fn sine_starts_at_zero_and_peaks_mid_half_period() {
        let src = AudioTestSrc::new(48_000, 1, 1_000, 1);
        assert_eq!(src.sample(0), 0);
        // 1 kHz at 48 kHz: period 48, peak near sample 12
        let peak = src.sample(12);
        assert!(
            (peak as i32 - (i16::MAX / 2) as i32).abs() < 400,
            "peak {peak} should be near half scale"
        );
    }

    #[test]
    fn square_and_silence_waves() {
        let sq = AudioTestSrc::new(48_000, 1, 1_000, 1).with_wave(Wave::Square);
        assert_eq!(sq.sample(0), i16::MAX / 2);
        assert_eq!(sq.sample(24), -(i16::MAX / 2)); // second half of period 48
        let silence = AudioTestSrc::new(48_000, 1, 1_000, 1).with_wave(Wave::Silence);
        assert_eq!(silence.sample(7), 0);
    }

    #[test]
    fn saw_ramps_from_trough_to_peak() {
        // period 48: phase 0 -> -half, phase 0.5 (sample 24) -> 0, rising overall.
        let src = AudioTestSrc::new(48_000, 1, 1_000, 1).with_wave(Wave::Saw);
        assert_eq!(src.sample(0), -(i16::MAX / 2));
        assert_eq!(src.sample(24), 0);
        assert!(
            src.sample(36) > src.sample(12),
            "sawtooth rises across the period"
        );
    }

    #[test]
    fn triangle_is_zero_then_peaks_a_quarter_in() {
        let src = AudioTestSrc::new(48_000, 1, 1_000, 1).with_wave(Wave::Triangle);
        assert_eq!(src.sample(0), 0);
        assert_eq!(src.sample(12), i16::MAX / 2); // phase 0.25 -> +peak
        assert_eq!(src.sample(36), -(i16::MAX / 2)); // phase 0.75 -> -peak
    }

    #[test]
    fn white_noise_is_deterministic_bounded_and_varies() {
        let src = AudioTestSrc::new(48_000, 1, 1_000, 1).with_wave(Wave::WhiteNoise);
        let half = i16::MAX / 2;
        // Deterministic: the same index hashes identically.
        assert_eq!(src.sample(42), src.sample(42));
        let first = src.sample(0);
        let mut varied = false;
        for n in 0..100u64 {
            let v = src.sample(n);
            assert!(v.abs() <= half, "noise sample {v} within +/- half scale");
            varied |= v != first;
        }
        assert!(varied, "noise must vary across samples");
    }

    #[test]
    fn caps_are_pcm_s16le_at_configured_rate() {
        let src = AudioTestSrc::new(44_100, 2, 440, 1);
        assert_eq!(
            src.caps(),
            Caps::Audio {
                format: AudioFormat::PcmS16Le,
                channels: 2,
                sample_rate: 44_100,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            }
        );
    }
}
