// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    Interlace, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec, RawVideoFormat,
};

use crate::pixel::{frame_byte_size, row_bytes, RawVideoGeometry};
use crate::videofx::{any_geometry, pad_templates_for};

const FORMATS: [RawVideoFormat; 6] = [
    RawVideoFormat::I420,
    RawVideoFormat::I422,
    RawVideoFormat::I444,
    RawVideoFormat::Nv12,
    RawVideoFormat::Yuyv,
    RawVideoFormat::Uyvy,
];

const ROWS_IN_FIVE_TAP: usize = 5;
// sum of the magnitudes of one side of [1, -3, 4, -3, 1]
const FIVE_TAP_GAIN: u64 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameMetric {
    FiveTap,
    WindowedComb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CombMethod {
    ThirtyTwoDetect,
    IsCombed,
    FiveTap,
}

const FRAME_METRICS: [(&str, FrameMetric); 2] = [
    ("5-tap", FrameMetric::FiveTap),
    ("windowed-comb", FrameMetric::WindowedComb),
];
const COMB_METHODS: [(&str, CombMethod); 3] = [
    ("32-detect", CombMethod::ThirtyTwoDetect),
    ("isCombed", CombMethod::IsCombed),
    ("5-tap", CombMethod::FiveTap),
];

fn named<T: Copy>(table: &[(&str, T)], value: &PropValue) -> Result<T, PropError> {
    let name = value.as_str().ok_or(PropError::Type)?;
    table
        .iter()
        .find(|(entry, _)| *entry == name)
        .map(|(_, choice)| *choice)
        .ok_or(PropError::Value)
}

fn name_of<T: PartialEq>(table: &[(&'static str, T)], choice: T) -> Option<PropValue> {
    table
        .iter()
        .find(|(_, entry)| *entry == choice)
        .map(|(name, _)| PropValue::Str((*name).into()))
}

struct Luma<'a> {
    pixels: &'a [u8],
    first_sample: usize,
    sample_step: usize,
    row_bytes: usize,
    width: usize,
    height: usize,
}

impl<'a> Luma<'a> {
    fn new(geometry: RawVideoGeometry, pixels: &'a [u8]) -> Self {
        let (first_sample, sample_step) = match geometry.format {
            RawVideoFormat::Yuyv => (0, 2),
            RawVideoFormat::Uyvy => (1, 2),
            _ => (0, 1),
        };
        let width = geometry.width as usize;
        Self {
            pixels,
            first_sample,
            sample_step,
            row_bytes: row_bytes(geometry.format, width),
            width,
            height: geometry.height as usize,
        }
    }

    fn at(&self, x: usize, y: usize) -> i32 {
        let index = y * self.row_bytes + self.first_sample + x * self.sample_step;
        i32::from(self.pixels[index])
    }
}

fn five_tap(two_above: i32, above: i32, sample: i32, below: i32, two_below: i32) -> u32 {
    (two_above - 3 * above + 4 * sample - 3 * below + two_below).unsigned_abs()
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::fieldanalysis::{FieldAnalysis, FrameMetric};
///
/// let analysis = FieldAnalysis::new().with_frame_metric(FrameMetric::FiveTap);
/// ```
#[derive(Debug)]
pub struct FieldAnalysis {
    frame_metric: FrameMetric,
    noise_floor: u32,
    frame_threshold: f64,
    comb_method: CombMethod,
    spatial_threshold: i32,
    block_width: usize,
    block_height: usize,
    block_threshold: u64,
    ignored_lines: usize,
    geometry: Option<RawVideoGeometry>,
    input_caps: Option<Caps>,
    last_caps: Option<Caps>,
    found_combing: bool,
}

impl Default for FieldAnalysis {
    fn default() -> Self {
        Self::new()
    }
}

fn scanned_caps(input: &Caps, combed: bool) -> Caps {
    let mut output = input.clone();
    if let Caps::RawVideo { interlace, .. } = &mut output {
        *interlace = match (combed, *interlace) {
            (false, _) => Interlace::Progressive,
            (true, Interlace::InterleavedBottomFieldFirst) => {
                Interlace::InterleavedBottomFieldFirst
            }
            (true, _) => Interlace::Interleaved,
        };
    }
    output
}

impl FieldAnalysis {
    pub fn new() -> Self {
        Self {
            frame_metric: FrameMetric::WindowedComb,
            noise_floor: 16,
            frame_threshold: 0.002,
            comb_method: CombMethod::FiveTap,
            spatial_threshold: 9,
            block_width: 16,
            block_height: 16,
            block_threshold: 80,
            ignored_lines: 2,
            geometry: None,
            input_caps: None,
            last_caps: None,
            found_combing: false,
        }
    }

    pub fn with_frame_metric(mut self, frame_metric: FrameMetric) -> Self {
        self.frame_metric = frame_metric;
        self
    }

    fn is_combed(&self, luma: &Luma) -> bool {
        if luma.height < ROWS_IN_FIVE_TAP {
            return false;
        }
        match self.frame_metric {
            FrameMetric::FiveTap => self.mean_five_tap(luma) > self.frame_threshold,
            FrameMetric::WindowedComb => self.has_combed_block(luma),
        }
    }

    fn mean_five_tap(&self, luma: &Luma) -> f64 {
        let noise_floor = u64::from(self.noise_floor) * FIVE_TAP_GAIN;
        let mut sum = 0u64;
        for y in (0..luma.height / 2).map(|row| row * 2) {
            let below = match y + 2 < luma.height {
                true => (y + 1, y + 2),
                false => (y - 1, y - 2),
            };
            let above = match y {
                0 => below,
                _ => (y - 1, y - 2),
            };
            sum += (0..luma.width)
                .map(|x| {
                    u64::from(five_tap(
                        luma.at(x, above.1),
                        luma.at(x, above.0),
                        luma.at(x, y),
                        luma.at(x, below.0),
                        luma.at(x, below.1),
                    ))
                })
                .filter(|&response| response > noise_floor)
                .sum::<u64>();
        }
        sum as f64 / (FIVE_TAP_GAIN as f64 / 2.0 * luma.width as f64 * luma.height as f64)
    }

    fn sample_is_combed(&self, luma: &Luma, x: usize, y: usize) -> bool {
        const SAME_FIELD_CHANGE: i32 = 10;
        const OTHER_FIELD_CHANGE: i32 = 15;

        let threshold = self.spatial_threshold;
        let sample = luma.at(x, y);
        let (above, below) = (luma.at(x, y - 1), luma.at(x, y + 1));
        let (from_above, from_below) = (sample - above, sample - below);
        let stands_out = (from_above > threshold && from_below > threshold)
            || (from_above < -threshold && from_below < -threshold);
        let two_above = luma.at(x, y - 2);
        stands_out
            && match self.comb_method {
                CombMethod::ThirtyTwoDetect => {
                    (sample - two_above).abs() < SAME_FIELD_CHANGE
                        && from_above.abs() > OTHER_FIELD_CHANGE
                }
                CombMethod::IsCombed => true,
                CombMethod::FiveTap => {
                    let response = five_tap(two_above, above, sample, below, luma.at(x, y + 2));
                    i64::from(response) > FIVE_TAP_GAIN as i64 * i64::from(threshold)
                }
            }
    }

    fn has_combed_block(&self, luma: &Luma) -> bool {
        let blocks = luma.width / self.block_width;
        let width = blocks * self.block_width;
        let last_row = luma.height.saturating_sub(self.ignored_lines);
        let rows: Vec<usize> = (self.ignored_lines..last_row).collect();
        let mut combed = vec![false; width];
        for block_rows in rows.chunks_exact(self.block_height) {
            let mut scores = vec![0u64; blocks];
            for &y in block_rows {
                for (x, combed) in combed.iter_mut().enumerate() {
                    *combed = self.sample_is_combed(luma, x, y);
                }
                for x in 0..width {
                    let neighbourhood = x.saturating_sub(1)..(x + 2).min(width);
                    if combed[neighbourhood].iter().all(|&combed| combed) {
                        scores[x / self.block_width] += 1;
                    }
                }
            }
            if scores.iter().any(|&score| score > self.block_threshold) {
                return true;
            }
        }
        false
    }
}

impl AsyncElement for FieldAnalysis {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Video field analysis",
            "Filter/Analyzer/Video",
            "Finds out from the pixels whether a video is progressive or interlaced",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        FORMATS
            .into_iter()
            .find_map(|format| upstream_caps.intersect(&any_geometry(format)).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::RawVideo { format, .. } if FORMATS.contains(format) => {
                CapsSet::one(scanned_caps(input, false))
            }
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let geometry = RawVideoGeometry::of(absolute_caps)
            .filter(|geometry| FORMATS.contains(&geometry.format))
            .ok_or(G2gError::CapsMismatch)?;
        if self.input_caps.as_ref() != Some(absolute_caps) {
            self.found_combing = false;
        }
        self.geometry = Some(geometry);
        self.input_caps = Some(absolute_caps.clone());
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
                    let (Some(geometry), Some(input_caps)) = (self.geometry, &self.input_caps)
                    else {
                        return Err(G2gError::NotConfigured);
                    };
                    let pixels = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    if pixels.len()
                        < frame_byte_size(geometry.format, geometry.width, geometry.height)
                    {
                        return Err(G2gError::CapsMismatch);
                    }
                    let combed = self.found_combing || self.is_combed(&Luma::new(geometry, pixels));
                    let caps = scanned_caps(input_caps, combed);
                    self.found_combing = combed;
                    if self.last_caps.as_ref() != Some(&caps) {
                        out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                        self.last_caps = Some(caps);
                    }
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                PipelinePacket::CapsChanged(caps) => {
                    out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                    self.last_caps = Some(caps);
                }
                PipelinePacket::Flush => {
                    self.found_combing = false;
                    self.last_caps = None;
                    out.push(PipelinePacket::Flush).await?;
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
        FIELD_ANALYSIS_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let at_least = |least: u64| {
            let number = value.as_uint().ok_or(PropError::Type)?;
            usize::try_from(number)
                .ok()
                .filter(|_| number >= least)
                .ok_or(PropError::Value)
        };
        match name {
            "frame-metric" => self.frame_metric = named(&FRAME_METRICS, &value)?,
            "comb-method" => self.comb_method = named(&COMB_METHODS, &value)?,
            "noise-floor" => {
                self.noise_floor = u32::try_from(at_least(0)?).map_err(|_| PropError::Value)?;
            }
            "frame-threshold" => {
                let threshold = value.as_double().ok_or(PropError::Type)?;
                if threshold.is_nan() || threshold < 0.0 {
                    return Err(PropError::Value);
                }
                self.frame_threshold = threshold;
            }
            "spatial-threshold" => {
                self.spatial_threshold =
                    i32::try_from(at_least(0)?).map_err(|_| PropError::Value)?;
            }
            "block-width" => self.block_width = at_least(1)?,
            "block-height" => self.block_height = at_least(1)?,
            "block-threshold" => self.block_threshold = at_least(0)? as u64,
            "ignored-lines" => self.ignored_lines = at_least(2)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "frame-metric" => name_of(&FRAME_METRICS, self.frame_metric),
            "comb-method" => name_of(&COMB_METHODS, self.comb_method),
            "noise-floor" => Some(PropValue::Uint(self.noise_floor.into())),
            "frame-threshold" => Some(PropValue::Double(self.frame_threshold)),
            "spatial-threshold" => Some(PropValue::Uint(self.spatial_threshold as u64)),
            "block-width" => Some(PropValue::Uint(self.block_width as u64)),
            "block-height" => Some(PropValue::Uint(self.block_height as u64)),
            "block-threshold" => Some(PropValue::Uint(self.block_threshold)),
            "ignored-lines" => Some(PropValue::Uint(self.ignored_lines as u64)),
            _ => None,
        }
    }
}

static FIELD_ANALYSIS_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "frame-metric",
        PropKind::Str,
        "how the two fields of a frame are compared: a vertical filter over the whole picture, or combed samples counted per block",
    )
    .with_enum_values("5-tap | windowed-comb")
    .with_default("windowed-comb"),
    PropertySpec::new(
        "noise-floor",
        PropKind::Uint,
        "5-tap frame metric: samples that differ by less are left out",
    )
    .with_default("16"),
    PropertySpec::new(
        "frame-threshold",
        PropKind::Double,
        "5-tap frame metric: mean difference above which a frame is interlaced",
    )
    .with_default("0.002"),
    PropertySpec::new(
        "comb-method",
        PropKind::Str,
        "windowed-comb frame metric: what makes one sample combed",
    )
    .with_enum_values("32-detect | isCombed | 5-tap")
    .with_default("5-tap"),
    PropertySpec::new(
        "spatial-threshold",
        PropKind::Uint,
        "windowed-comb frame metric: least difference of a combed sample from the rows above and below",
    )
    .with_default("9"),
    PropertySpec::new(
        "block-width",
        PropKind::Uint,
        "windowed-comb frame metric: samples per block, across",
    )
    .with_default("16"),
    PropertySpec::new(
        "block-height",
        PropKind::Uint,
        "windowed-comb frame metric: rows per block",
    )
    .with_default("16"),
    PropertySpec::new(
        "block-threshold",
        PropKind::Uint,
        "windowed-comb frame metric: a frame is interlaced when one block has more combed samples than this",
    )
    .with_default("80"),
    PropertySpec::new(
        "ignored-lines",
        PropKind::Uint,
        "windowed-comb frame metric: rows left out at the top and at the bottom, at least 2",
    )
    .with_default("2"),
];

impl PadTemplates for FieldAnalysis {
    fn pad_templates() -> Vec<PadTemplate> {
        pad_templates_for(&FORMATS)
    }
}
