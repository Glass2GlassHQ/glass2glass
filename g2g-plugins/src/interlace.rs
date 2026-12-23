// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::meta::FrameMetaSet;
use g2g_core::time::NANOS_PER_SECOND;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, G2gError,
    Interlace, MemoryDomain, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, Rate, RawVideoFormat, Segment,
};

use crate::access_unit::lowers_start;
use crate::deinterlace::FORMATS;
use crate::messagemeta::{append_messages, next_output_meta};
use crate::pixel::{frame_byte_size, tight_plane};
use crate::videofx::{any_geometry, pad_templates_for};

const FIELDS_PER_FRAME: u64 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldPattern {
    pub name: &'static str,
    pub fields_per_frame: &'static [u8],
}

pub const FIELD_PATTERNS: [FieldPattern; 11] = [
    FieldPattern::new("1:1", &[1]),
    FieldPattern::new("2:2", &[2]),
    FieldPattern::new("2:3", &[2, 3]),
    FieldPattern::new("2:3:3:2", &[2, 3, 3, 2]),
    FieldPattern::new("2-11:3", &[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3]),
    FieldPattern::new("3:4-3", &[3, 4, 4, 4]),
    FieldPattern::new("3-7:4", &[3, 3, 3, 3, 3, 3, 3, 4]),
    FieldPattern::new("3:3:4", &[3, 3, 4]),
    FieldPattern::new("3:3", &[3]),
    FieldPattern::new("3:2-4", &[3, 2, 2, 2, 2]),
    FieldPattern::new("1:2-4", &[1, 2, 2, 2, 2]),
];

const DEFAULT_FIELD_PATTERN: FieldPattern = FIELD_PATTERNS[2];
const MAX_PATTERN_OFFSET: u64 = 12;

impl FieldPattern {
    const fn new(name: &'static str, fields_per_frame: &'static [u8]) -> Self {
        Self {
            name,
            fields_per_frame,
        }
    }

    pub fn named(name: &str) -> Option<Self> {
        FIELD_PATTERNS
            .into_iter()
            .find(|pattern| pattern.name == name)
    }

    fn input_frames(self) -> u64 {
        self.fields_per_frame.len() as u64
    }

    fn output_fields(self) -> u64 {
        self.fields_per_frame.iter().copied().map(u64::from).sum()
    }

    fn output_rate(self, input: &Rate) -> Rate {
        let scale = |q16: u32| {
            let scaled =
                u64::from(q16) * self.output_fields() / (FIELDS_PER_FRAME * self.input_frames());
            u32::try_from(scaled).unwrap_or(u32::MAX)
        };
        match input {
            Rate::Fixed(q16) => Rate::Fixed(scale(*q16)),
            Rate::Range { min_q16, max_q16 } => Rate::Range {
                min_q16: scale(*min_q16),
                max_q16: scale(*max_q16),
            },
            Rate::Any => Rate::Any,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct InputGeometry {
    format: RawVideoFormat,
    width: u32,
    height: u32,
}

#[derive(Debug)]
struct UnpairedField {
    domain: MemoryDomain,
    timing: FrameTiming,
    meta: FrameMetaSet,
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::interlace::{FieldPattern, Interlacer};
///
/// let telecine = Interlacer::new()
///     .with_field_pattern(FieldPattern::named("2:3:3:2").unwrap())
///     .with_top_field_first(true);
/// ```
#[derive(Debug)]
pub struct Interlacer {
    pattern: FieldPattern,
    pattern_offset: usize,
    top_field_first: bool,
    input: Option<InputGeometry>,
    input_rate_q16: Option<u32>,
    output_caps: Option<Caps>,
    last_caps: Option<Caps>,
    emitted: u64,
    pattern_position: usize,
    cadence_start_ns: Option<u64>,
    fields_since_start: u64,
    unpaired_field: Option<UnpairedField>,
    last_segment: Option<Segment>,
}

impl Default for Interlacer {
    fn default() -> Self {
        Self::new()
    }
}

impl Interlacer {
    pub fn new() -> Self {
        Self {
            pattern: DEFAULT_FIELD_PATTERN,
            pattern_offset: 0,
            top_field_first: false,
            input: None,
            input_rate_q16: None,
            output_caps: None,
            last_caps: None,
            emitted: 0,
            pattern_position: 0,
            cadence_start_ns: None,
            fields_since_start: 0,
            unpaired_field: None,
            last_segment: None,
        }
    }

    pub fn with_field_pattern(mut self, pattern: FieldPattern) -> Self {
        self.pattern = pattern;
        self
    }

    pub fn with_pattern_offset(mut self, offset: usize) -> Self {
        self.pattern_offset = offset;
        self
    }

    pub fn with_top_field_first(mut self, top_field_first: bool) -> Self {
        self.top_field_first = top_field_first;
        self
    }

    fn restart_cadence(&mut self) {
        self.pattern_position = 0;
        self.cadence_start_ns = None;
        self.fields_since_start = 0;
        self.unpaired_field = None;
    }

    fn field_time_ns(&self, frame_duration_ns: u64, fields: u64) -> u64 {
        let (period, divisor) = match self.input_rate_q16 {
            Some(q16) => (NANOS_PER_SECOND << 16, q16),
            None => (frame_duration_ns, 1),
        };
        let scaled =
            u128::from(fields) * u128::from(period) * u128::from(self.pattern.input_frames())
                / (u128::from(divisor) * u128::from(self.pattern.output_fields()));
        u64::try_from(scaled).unwrap_or(u64::MAX)
    }

    fn weave_second_field(
        &self,
        first: &mut MemoryDomain,
        second: &MemoryDomain,
        geometry: InputGeometry,
    ) -> Result<(), G2gError> {
        let second = second.require_system_slice(g2g_core::log::short_type_name::<Self>())?;
        let MemoryDomain::System(first) = first else {
            return Err(G2gError::UnsupportedDomain);
        };
        let first = first.as_mut_slice();
        let first_row = usize::from(self.top_field_first);
        let (width, height) = (geometry.width as usize, geometry.height as usize);
        let planes = (0..).map_while(|plane| tight_plane(geometry.format, plane, width, height));
        for (offset, row_bytes, rows) in planes {
            for row in (first_row..rows).step_by(2) {
                let start = offset + row * row_bytes;
                let bytes = start..start + row_bytes;
                first[bytes.clone()].copy_from_slice(&second[bytes]);
            }
        }
        Ok(())
    }

    async fn emit(
        &mut self,
        output: UnpairedField,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if self.last_caps != self.output_caps {
            if let Some(caps) = self.output_caps.clone() {
                out.push(PipelinePacket::CapsChanged(caps)).await?;
            }
            self.last_caps = self.output_caps.clone();
        }
        let frame = Frame {
            domain: output.domain,
            timing: output.timing,
            sequence: self.emitted,
            meta: output.meta,
        };
        self.emitted += 1;
        out.push(PipelinePacket::DataFrame(frame)).await?;
        Ok(())
    }

    async fn interlace_frame(
        &mut self,
        mut frame: Frame,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let geometry = self.input.ok_or(G2gError::NotConfigured)?;
        let bytes = frame
            .domain
            .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
        if bytes.len() < frame_byte_size(geometry.format, geometry.width, geometry.height) {
            return Err(G2gError::CapsMismatch);
        }
        frame.domain.make_shareable();

        let counts = self.pattern.fields_per_frame;
        let phase = (self.pattern_position + self.pattern_offset) % counts.len();
        self.pattern_position += 1;
        if phase == 0 || self.cadence_start_ns.is_none() {
            self.cadence_start_ns = Some(frame.timing.pts_ns);
            self.fields_since_start = 0;
        }
        let start_ns = self.cadence_start_ns.unwrap_or(frame.timing.pts_ns);
        let frame_duration_ns = frame.timing.duration_ns;
        let duration_ns = self.field_time_ns(frame_duration_ns, FIELDS_PER_FRAME);

        let mut meta = frame.meta;
        for _ in 0..counts[phase] {
            let pts_ns = start_ns
                .saturating_add(self.field_time_ns(frame_duration_ns, self.fields_since_start));
            self.fields_since_start += 1;
            let meta = next_output_meta(&mut meta);
            match self.unpaired_field.take() {
                None => {
                    let timing = FrameTiming {
                        pts_ns,
                        dts_ns: pts_ns,
                        duration_ns,
                        ..frame.timing
                    };
                    self.unpaired_field = Some(UnpairedField {
                        domain: frame.domain.share(),
                        timing,
                        meta,
                    });
                }
                Some(mut first) => {
                    self.weave_second_field(&mut first.domain, &frame.domain, geometry)?;
                    append_messages(&mut first.meta, &meta);
                    self.emit(first, out).await?;
                }
            }
        }
        Ok(())
    }
}

fn interlaced_caps(input: &Caps, pattern: FieldPattern, top_field_first: bool) -> Option<Caps> {
    let mut output = input.clone();
    let Caps::RawVideo {
        format,
        interlace,
        framerate,
        ..
    } = &mut output
    else {
        return None;
    };
    if !FORMATS.contains(format) || interlace.is_interleaved() {
        return None;
    }
    *interlace = match top_field_first {
        true => Interlace::Interleaved,
        false => Interlace::InterleavedBottomFieldFirst,
    };
    *framerate = pattern.output_rate(framerate);
    Some(output)
}

impl AsyncElement for Interlacer {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Interlace filter",
            "Filter/Video",
            "Creates an interlaced video from progressive frames",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        FORMATS
            .into_iter()
            .find_map(|format| {
                let mut accepted = any_geometry(format);
                if let Caps::RawVideo { interlace, .. } = &mut accepted {
                    *interlace = Interlace::Progressive;
                }
                upstream_caps.intersect(&accepted).ok()
            })
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let (pattern, top_field_first) = (self.pattern, self.top_field_first);
        CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| {
            CapsSet::from_alternatives(
                interlaced_caps(input, pattern, top_field_first)
                    .into_iter()
                    .collect(),
            )
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let output = interlaced_caps(absolute_caps, self.pattern, self.top_field_first)
            .ok_or(G2gError::CapsMismatch)?;
        let Caps::RawVideo {
            format,
            width: Dim::Fixed(width @ 1..),
            height: Dim::Fixed(height @ 1..),
            framerate,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if self.output_caps.as_ref() != Some(&output) {
            self.restart_cadence();
        }
        self.input = Some(InputGeometry {
            format: *format,
            width: *width,
            height: *height,
        });
        self.input_rate_q16 = match framerate {
            Rate::Fixed(q16 @ 1..) => Some(*q16),
            _ => None,
        };
        self.output_caps = Some(output);
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => self.interlace_frame(frame, out).await?,
                PipelinePacket::CapsChanged(caps) => {
                    out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                    self.last_caps = Some(caps);
                }
                PipelinePacket::Flush => {
                    self.restart_cadence();
                    self.last_caps = None;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(segment) => {
                    let same_timeline = self
                        .last_segment
                        .is_some_and(|last| lowers_start(&last, &segment));
                    if !same_timeline {
                        self.restart_cadence();
                    }
                    self.last_segment = Some(segment);
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                PipelinePacket::Eos => self.restart_cadence(),
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        INTERLACE_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "field-pattern" => {
                let pattern = value.as_str().ok_or(PropError::Type)?;
                self.pattern = FieldPattern::named(pattern).ok_or(PropError::Value)?;
            }
            "pattern-offset" => {
                let offset = value.as_uint().ok_or(PropError::Type)?;
                if offset > MAX_PATTERN_OFFSET {
                    return Err(PropError::Value);
                }
                self.pattern_offset = offset as usize;
            }
            "top-field-first" => {
                self.top_field_first = value.as_bool().ok_or(PropError::Type)?;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "field-pattern" => Some(PropValue::Str(self.pattern.name.into())),
            "pattern-offset" => Some(PropValue::Uint(self.pattern_offset as u64)),
            "top-field-first" => Some(PropValue::Bool(self.top_field_first)),
            _ => None,
        }
    }
}

static INTERLACE_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "field-pattern",
        PropKind::Str,
        "how many fields each input frame becomes, in turn",
    )
    .with_enum_values(
        "1:1 | 2:2 | 2:3 | 2:3:3:2 | 2-11:3 | 3:4-3 | 3-7:4 | 3:3:4 | 3:3 | 3:2-4 | 1:2-4",
    )
    .with_default("2:3"),
    PropertySpec::new(
        "pattern-offset",
        PropKind::Uint,
        "entry of the field pattern the first frame takes, counted from 0",
    )
    .with_range("0", "12")
    .with_default("0"),
    PropertySpec::new(
        "top-field-first",
        PropKind::Bool,
        "whether the top field is the earlier one",
    )
    .with_default("false"),
];

impl PadTemplates for Interlacer {
    fn pad_templates() -> Vec<PadTemplate> {
        pad_templates_for(&FORMATS)
    }
}
