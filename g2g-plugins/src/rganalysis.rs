// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    g2g_warn, AsyncElement, AudioFormat, BusHandle, BusMessage, Caps, CapsConstraint, CapsSet,
    ChannelLayout, ConfigureOutcome, ElementMetadata, G2gError, OutputSink, PadTemplate,
    PadTemplates, PipelinePacket, PropError, PropKind, PropValue, PropertySpec, Tag, TagList,
};

use crate::audiofx::{self, PcmScratch, AUDIOFX_FORMATS};
use crate::audioiirfilter::ChannelHistory;
use crate::ebur128::power_decibels;
use crate::loudnessfilter::{LoudnessFilter, FITTED_TAPS, HIGH_PASS_TAPS, LOUDNESS_FILTERS};
use crate::mathf;
use crate::pcm_passthrough;
use crate::replaygain::{
    ALBUM_GAIN, ALBUM_PEAK, DECIBEL_SUFFIX, DEFAULT_REFERENCE_LEVEL_DB, REFERENCE_LEVEL,
    TRACK_GAIN, TRACK_PEAK,
};

const MAX_CHANNELS: u8 = 2;
const WINDOWS_PER_SECOND: u32 = 20;
const LOUDNESS_PERCENTILE: u64 = 95;
// the ReplayGain proposal adds this to a window's power, so silence has a level
const SILENCE_POWER: f64 = 1e-10;
const LEVELS_PER_DECIBEL: f64 = 100.0;

// the proposal's ref_pink.wav measured with the 44.1 kHz filter, a level it defines as 83 dB
const PINK_NOISE_LOUDNESS_DB: f64 = -31.481;
const PINK_NOISE_LEVEL_DB: f64 = 83.0;

const MAX_REFERENCE_LEVEL_DB: f64 = 150.0;
const MAX_TRACKS: i64 = i32::MAX as i64;

#[derive(Debug, Default)]
struct LoudnessMeasurement {
    // how many windows had each loudness, in hundredths of a dB
    windows_by_level: BTreeMap<i64, u64>,
    peak: f32,
    has_non_finite_sample: bool,
}

impl LoudnessMeasurement {
    fn add_window(&mut self, power: f64) {
        let level = mathf::round_to_i64(power_decibels(power + SILENCE_POWER) * LEVELS_PER_DECIBEL);
        *self.windows_by_level.entry(level).or_default() += 1;
    }

    fn add_track(&mut self, track: &Self) {
        for (level, windows) in &track.windows_by_level {
            *self.windows_by_level.entry(*level).or_default() += windows;
        }
        self.peak = self.peak.max(track.peak);
        self.has_non_finite_sample |= track.has_non_finite_sample;
    }

    fn loudness_db(&self) -> Option<f64> {
        if self.has_non_finite_sample {
            return None;
        }
        let windows: u64 = self.windows_by_level.values().sum();
        let rank = ((windows * LOUDNESS_PERCENTILE + 50) / 100).max(1);
        let mut windows_up_to_level = 0;
        self.windows_by_level
            .iter()
            .find(|(_, windows)| {
                windows_up_to_level += **windows;
                windows_up_to_level >= rank
            })
            .map(|(level, _)| *level as f64 / LEVELS_PER_DECIBEL)
    }

    fn tags(&self, gain_key: &str, peak_key: &str, reference_level_db: f64) -> Vec<Tag> {
        let Some(loudness_db) = self.loudness_db() else {
            return Vec::new();
        };
        let gain_db =
            PINK_NOISE_LOUDNESS_DB - loudness_db + reference_level_db - PINK_NOISE_LEVEL_DB;
        vec![
            Tag::from_key_value(gain_key, &format!("{gain_db:.2} {DECIBEL_SUFFIX}")),
            Tag::from_key_value(peak_key, &format!("{:.6}", self.peak)),
        ]
    }
}

#[derive(Debug)]
struct ChannelFilter {
    fitted: ChannelHistory,
    high_pass: ChannelHistory,
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::rganalysis::RgAnalysis;
///
/// // gst-launch equivalent: rganalysis num-tracks=2
/// let analysis = RgAnalysis::new().with_num_tracks(2);
/// ```
#[derive(Debug)]
pub struct RgAnalysis {
    num_tracks: u32,
    reference_level_db: f64,
    bus: Option<BusHandle>,
    format: AudioFormat,
    filter: Option<&'static LoudnessFilter>,
    channels: Vec<ChannelFilter>,
    scratch: PcmScratch,
    window_power: f64,
    window_frames: u32,
    track: LoudnessMeasurement,
    album: LoudnessMeasurement,
    log_name: LogName,
}

impl Default for RgAnalysis {
    fn default() -> Self {
        Self::new()
    }
}

impl RgAnalysis {
    pub fn new() -> Self {
        Self {
            num_tracks: 0,
            reference_level_db: DEFAULT_REFERENCE_LEVEL_DB,
            bus: None,
            format: AudioFormat::PcmS16Le,
            filter: None,
            channels: Vec::new(),
            scratch: PcmScratch::default(),
            window_power: 0.0,
            window_frames: 0,
            track: LoudnessMeasurement::default(),
            album: LoudnessMeasurement::default(),
            log_name: LogName::default(),
        }
    }

    pub fn with_num_tracks(mut self, num_tracks: u32) -> Self {
        self.num_tracks = num_tracks;
        self
    }

    pub fn with_reference_level(mut self, reference_level_db: f64) -> Self {
        self.reference_level_db = reference_level_db.clamp(0.0, MAX_REFERENCE_LEVEL_DB);
        self
    }

    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    fn accept_input(
        caps: &Caps,
    ) -> Result<(AudioFormat, usize, &'static LoudnessFilter), G2gError> {
        let (format, channels, sample_rate) = audiofx::accept_audio(caps, None)?;
        let filter = LOUDNESS_FILTERS
            .iter()
            .find(|filter| filter.sample_rate == sample_rate)
            .filter(|_| channels <= usize::from(MAX_CHANNELS))
            .ok_or(G2gError::CapsMismatch)?;
        Ok((format, channels, filter))
    }

    fn configure(&mut self, caps: &Caps) -> Result<(), G2gError> {
        let (format, channels, filter) = Self::accept_input(caps)?;
        let is_same_filter = self
            .filter
            .is_some_and(|current| current.sample_rate == filter.sample_rate);
        self.format = format;
        self.filter = Some(filter);
        if !is_same_filter || self.channels.len() != channels {
            self.restart_filters(channels);
        }
        Ok(())
    }

    fn restart_filters(&mut self, channels: usize) {
        self.channels.clear();
        self.channels.resize_with(channels, || ChannelFilter {
            fitted: ChannelHistory::new(FITTED_TAPS, FITTED_TAPS),
            high_pass: ChannelHistory::new(HIGH_PASS_TAPS, HIGH_PASS_TAPS),
        });
        self.window_power = 0.0;
        self.window_frames = 0;
    }

    fn restart_track(&mut self) {
        self.restart_filters(self.channels.len());
        self.track = LoudnessMeasurement::default();
    }

    fn measure(&mut self, bytes: &[u8]) -> Result<(), G2gError> {
        let filter = self.filter.ok_or(G2gError::NotConfigured)?;
        let frames_per_window = (filter.sample_rate + WINDOWS_PER_SECOND / 2) / WINDOWS_PER_SECOND;
        let samples_per_window = f64::from(frames_per_window) * self.channels.len() as f64;
        let samples = self.scratch.decode(bytes, self.format);
        for frame in samples.chunks_exact(self.channels.len()) {
            for (&sample, channel) in frame.iter().zip(&mut self.channels) {
                self.track.peak = self.track.peak.max(sample.abs());
                self.track.has_non_finite_sample |= !sample.is_finite();
                let fitted = channel.fitted.step(
                    &filter.fitted_numerator,
                    &filter.fitted_denominator,
                    f64::from(sample),
                );
                let weighted = channel.high_pass.step(
                    &filter.high_pass_numerator,
                    &filter.high_pass_denominator,
                    fitted,
                );
                self.window_power += weighted * weighted;
            }
            self.window_frames += 1;
            if self.window_frames == frames_per_window {
                self.track
                    .add_window(self.window_power / samples_per_window);
                self.window_power = 0.0;
                self.window_frames = 0;
            }
        }
        Ok(())
    }

    fn finish_track(&mut self) {
        if self.track.has_non_finite_sample {
            g2g_warn!(
                self,
                "the track has NaN or infinite samples, no gain is posted"
            );
        }
        let reference_level_db = self.reference_level_db;
        let mut tags = self.track.tags(TRACK_GAIN, TRACK_PEAK, reference_level_db);
        if self.num_tracks > 0 {
            self.album.add_track(&self.track);
            self.num_tracks -= 1;
            if self.num_tracks == 0 {
                tags.extend(self.album.tags(ALBUM_GAIN, ALBUM_PEAK, reference_level_db));
                self.album = LoudnessMeasurement::default();
            }
        }
        self.restart_track();
        if tags.is_empty() {
            return;
        }
        tags.push(Tag::from_key_value(
            REFERENCE_LEVEL,
            &format!("{reference_level_db:.2} {DECIBEL_SUFFIX}"),
        ));
        if let Some(bus) = &self.bus {
            bus.try_post(BusMessage::Tag {
                tags: tags.into_iter().collect::<TagList>(),
                program: None,
            });
        }
    }
}

fn measurable_caps() -> CapsSet {
    let mut alternatives = Vec::new();
    for format in AUDIOFX_FORMATS {
        for channels in 1..=MAX_CHANNELS {
            alternatives.extend(LOUDNESS_FILTERS.iter().map(|filter| Caps::Audio {
                format,
                channels,
                sample_rate: filter.sample_rate,
                channel_layout: ChannelLayout::UNSPECIFIED,
            }));
        }
    }
    CapsSet::from_alternatives(alternatives)
}

impl AsyncElement for RgAnalysis {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Self::accept_input(upstream_caps)?;
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(measurable_caps())
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configure(absolute_caps)?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    self.measure(
                        frame
                            .domain
                            .require_system_slice(short_type_name::<Self>())?,
                    )?;
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.configure(&caps)?;
                    out.push(PipelinePacket::CapsChanged(caps)).await?;
                }
                PipelinePacket::Flush => {
                    self.restart_track();
                    out.push(PipelinePacket::Flush).await?;
                }
                // The runner emits the final Eos after process(Eos) returns
                PipelinePacket::Eos => self.finish_track(),
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn properties(&self) -> &'static [PropertySpec] {
        RGANALYSIS_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "ReplayGain analysis",
            "Filter/Analyzer/Audio",
            "Measures ReplayGain track and album gain and peak and posts them as tags",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "num-tracks" => {
                self.num_tracks = audiofx::int_in_range(value, 0, MAX_TRACKS)? as u32;
                if self.num_tracks == 0 {
                    self.album = LoudnessMeasurement::default();
                }
            }
            "reference-level" => {
                self.reference_level_db =
                    audiofx::double_in_range(value, 0.0, MAX_REFERENCE_LEVEL_DB)?;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "num-tracks" => Some(PropValue::Int(self.num_tracks.into())),
            "reference-level" => Some(PropValue::Double(self.reference_level_db)),
            _ => None,
        }
    }
}

impl LogSource for RgAnalysis {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

static RGANALYSIS_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "num-tracks",
        PropKind::Int,
        "album tracks still to come, one less after each end of stream, the last one posts the album gain and peak",
    )
    .with_default("0")
    .with_range("0", "2147483647"),
    PropertySpec::new(
        "reference-level",
        PropKind::Double,
        "dB loudness the gains bring a track to",
    )
    .with_default("89")
    .with_range("0", "150"),
];

impl PadTemplates for RgAnalysis {
    fn pad_templates() -> Vec<PadTemplate> {
        pcm_passthrough::pad_templates(measurable_caps())
    }
}
