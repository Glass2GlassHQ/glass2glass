// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;

use g2g_core::caps::framerate_q16_from_fraction;
use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::time::NANOS_PER_SECOND;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    Interlace, MemoryDomain, OutputSink, PadTemplate, PadTemplates, PipelinePacket, Rate, Segment,
};

use crate::access_unit::lowers_start;
use crate::combdetect::{scored_rows, CombRuns, COMB_FORMATS};
use crate::interlace::weave_field;
use crate::pixel::{frame_byte_size, tight_plane, RawVideoGeometry};
use crate::videofx::{any_geometry, pad_templates_for};

const FILM_RATE_Q16: u32 = 24 << 16;
const FIELDS_IN_WINDOW: usize = 4;
const ANCHOR: usize = 1;
// combed pixels at which two fields count as different film frames
const COMBED_PIXELS: usize = 100;
const LATE_FIELD_NS: u64 = 50_000_000;

#[derive(Debug)]
struct HeldField {
    domain: MemoryDomain,
    input_frame: u64,
    top: bool,
    timing: FrameTiming,
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::ivtc::InverseTelecine;
///
/// let film = InverseTelecine::new();
/// ```
#[derive(Debug)]
pub struct InverseTelecine {
    geometry: Option<RawVideoGeometry>,
    top_field_first: bool,
    field_duration_ns: u64,
    output_rate_q16: u32,
    output_caps: Option<Caps>,
    last_caps: Option<Caps>,
    fields: VecDeque<HeldField>,
    input_frames: u64,
    next_input_ns: Option<u64>,
    output_start_ns: u64,
    outputs_since_start: u64,
    emitted: u64,
    last_segment: Option<Segment>,
}

impl Default for InverseTelecine {
    fn default() -> Self {
        Self::new()
    }
}

fn film_rate_q16(input: &Rate) -> u32 {
    const NTSC_VIDEO_Q16: core::ops::Range<u32> = (59 << 15)..(30 << 16);
    match input {
        Rate::Fixed(q16) if NTSC_VIDEO_Q16.contains(q16) => {
            framerate_q16_from_fraction(24_000, 1001).expect("24000/1001 fits Q16")
        }
        _ => FILM_RATE_Q16,
    }
}

fn film_caps(input: &Caps) -> Option<Caps> {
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
    if !COMB_FORMATS.contains(format) {
        return None;
    }
    *interlace = Interlace::Progressive;
    *framerate = Rate::Fixed(film_rate_q16(framerate));
    Some(output)
}

// `COMBED_PIXELS` when the two fields come from different pictures
fn combed_pixels(top: &[u8], bottom: &[u8], geometry: RawVideoGeometry) -> usize {
    let width = geometry.width as usize;
    let row = |y: usize| {
        let field = match y % 2 {
            0 => top,
            _ => bottom,
        };
        &field[y * width..][..width]
    };
    let mut runs = CombRuns::new(width);
    let mut combed = 0;
    for y in scored_rows(geometry.height as usize) {
        combed += runs.combed_columns(row(y - 1), row(y), row(y + 1)).count();
        if combed >= COMBED_PIXELS {
            return COMBED_PIXELS;
        }
    }
    combed
}

fn rebuild_missing_field(pixels: &mut [u8], geometry: RawVideoGeometry, missing_row: usize) {
    let (width, height) = (geometry.width as usize, geometry.height as usize);
    let planes = (0..).map_while(|plane| tight_plane(geometry.format, plane, width, height));
    for (offset, row_bytes, rows) in planes {
        let plane = &mut pixels[offset..offset + row_bytes * rows];
        for y in (missing_row..rows).step_by(2) {
            let above = y.checked_sub(1).unwrap_or(y + 1);
            let below = Some(y + 1).filter(|&below| below < rows).unwrap_or(above);
            if above >= rows {
                continue;
            }
            for x in 0..row_bytes {
                let sum = u16::from(plane[above * row_bytes + x])
                    + u16::from(plane[below * row_bytes + x]);
                plane[y * row_bytes + x] = sum.div_ceil(2) as u8;
            }
        }
    }
}

impl InverseTelecine {
    pub fn new() -> Self {
        Self {
            geometry: None,
            top_field_first: true,
            field_duration_ns: 0,
            output_rate_q16: FILM_RATE_Q16,
            output_caps: None,
            last_caps: None,
            fields: VecDeque::new(),
            input_frames: 0,
            next_input_ns: None,
            output_start_ns: 0,
            outputs_since_start: 0,
            emitted: 0,
            last_segment: None,
        }
    }

    fn output_time_ns(&self) -> u64 {
        let elapsed = u128::from(self.outputs_since_start) * u128::from(NANOS_PER_SECOND << 16)
            / u128::from(self.output_rate_q16);
        self.output_start_ns
            .saturating_add(u64::try_from(elapsed).unwrap_or(u64::MAX))
    }

    fn drop_fields(&mut self) {
        self.fields.clear();
        self.next_input_ns = None;
    }

    fn combed_against_anchor(&self, index: usize, geometry: RawVideoGeometry) -> Option<usize> {
        let (field, anchor) = (self.fields.get(index)?, &self.fields[ANCHOR]);
        let (top, bottom) = match anchor.top {
            true => (anchor, field),
            false => (field, anchor),
        };
        let combed = combed_pixels(
            top.domain.as_system_slice()?,
            bottom.domain.as_system_slice()?,
            geometry,
        );
        Some(combed).filter(|&combed| combed < COMBED_PIXELS)
    }

    async fn emit_film_frame(
        &mut self,
        geometry: RawVideoGeometry,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        const PREVIOUS: usize = ANCHOR - 1;
        const NEXT: usize = ANCHOR + 1;
        let pts_ns = self.output_time_ns();
        let anchor = &self.fields[ANCHOR];
        let anchor_is_late = anchor.timing.pts_ns < pts_ns;
        let previous = self.combed_against_anchor(PREVIOUS, geometry);
        let next = self.combed_against_anchor(NEXT, geometry);
        let partner = match (previous, next) {
            (Some(previous), Some(next)) if anchor_is_late && next < previous => Some(NEXT),
            (Some(_), _) => Some(PREVIOUS),
            (None, Some(_)) => Some(NEXT),
            (None, None) => None,
        };

        let other_field_row = usize::from(anchor.top);
        let mut domain = anchor.domain.share();
        match partner.map(|index| &self.fields[index]) {
            Some(partner) if partner.input_frame == anchor.input_frame => {}
            Some(partner) => weave_field(&mut domain, &partner.domain, geometry, other_field_row)?,
            None => {
                let MemoryDomain::System(slice) = &mut domain else {
                    return Err(G2gError::UnsupportedDomain);
                };
                rebuild_missing_field(slice.as_mut_slice(), geometry, other_field_row);
            }
        }
        let mut timing = anchor.timing;
        let used_fields = match partner {
            Some(NEXT) if anchor_is_late => NEXT + 1,
            _ => ANCHOR + 1,
        };
        self.fields.drain(..used_fields);
        self.outputs_since_start += 1;
        timing.pts_ns = pts_ns;
        timing.dts_ns = pts_ns;
        timing.duration_ns = self.output_time_ns() - pts_ns;

        if self.last_caps != self.output_caps {
            if let Some(caps) = self.output_caps.clone() {
                out.push(PipelinePacket::CapsChanged(caps)).await?;
            }
            self.last_caps = self.output_caps.clone();
        }
        let frame = Frame {
            domain,
            timing,
            sequence: self.emitted,
            meta: Default::default(),
        };
        self.emitted += 1;
        out.push(PipelinePacket::DataFrame(frame)).await?;
        Ok(())
    }

    async fn finish(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if let Some(geometry) = self.geometry {
            while self
                .fields
                .get(ANCHOR)
                .is_some_and(|anchor| anchor.timing.pts_ns >= self.output_time_ns())
            {
                self.emit_film_frame(geometry, out).await?;
            }
        }
        self.drop_fields();
        Ok(())
    }

    async fn take_frame(
        &mut self,
        mut frame: Frame,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let geometry = self.geometry.ok_or(G2gError::NotConfigured)?;
        let bytes = frame
            .domain
            .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
        if bytes.len() < frame_byte_size(geometry.format, geometry.width, geometry.height) {
            return Err(G2gError::CapsMismatch);
        }
        frame.domain.make_shareable();

        let pts_ns = frame.timing.pts_ns;
        let frame_duration_ns = 2 * self.field_duration_ns;
        if self
            .next_input_ns
            .is_some_and(|expected| expected.abs_diff(pts_ns) > frame_duration_ns)
        {
            self.finish(out).await?;
        }
        if self.next_input_ns.is_none() {
            self.output_start_ns = pts_ns;
            self.outputs_since_start = 0;
        }
        self.next_input_ns = Some(pts_ns.saturating_add(frame_duration_ns));

        let second_field = FrameTiming {
            pts_ns: pts_ns.saturating_add(self.field_duration_ns),
            ..frame.timing
        };
        for (top, timing) in [
            (self.top_field_first, frame.timing),
            (!self.top_field_first, second_field),
        ] {
            self.fields.push_back(HeldField {
                domain: frame.domain.share(),
                input_frame: self.input_frames,
                top,
                timing,
            });
        }
        self.input_frames += 1;

        let output_time_ns = self.output_time_ns();
        while self
            .fields
            .front()
            .is_some_and(|field| field.timing.pts_ns.saturating_add(LATE_FIELD_NS) < output_time_ns)
        {
            self.fields.pop_front();
        }
        while self.fields.len() >= FIELDS_IN_WINDOW {
            self.emit_film_frame(geometry, out).await?;
        }
        Ok(())
    }
}

impl AsyncElement for InverseTelecine {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Inverse telecine",
            "Video/Filter",
            "Rebuilds the film frames of a telecined video from its fields",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        COMB_FORMATS
            .into_iter()
            .find_map(|format| upstream_caps.intersect(&any_geometry(format)).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| {
            CapsSet::from_alternatives(film_caps(input).into_iter().collect())
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let output = film_caps(absolute_caps).ok_or(G2gError::CapsMismatch)?;
        let geometry = RawVideoGeometry::of(absolute_caps).ok_or(G2gError::CapsMismatch)?;
        let Caps::RawVideo {
            framerate,
            interlace,
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if self.geometry != Some(geometry) {
            self.drop_fields();
        }
        self.geometry = Some(geometry);
        self.top_field_first = *interlace != Interlace::InterleavedBottomFieldFirst;
        self.field_duration_ns = g2g_core::caps::frame_period_ns_or_assumed(framerate) / 2;
        self.output_rate_q16 = film_rate_q16(framerate);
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
                PipelinePacket::DataFrame(frame) => self.take_frame(frame, out).await?,
                PipelinePacket::CapsChanged(caps) => {
                    out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                    self.last_caps = Some(caps);
                }
                PipelinePacket::Flush => {
                    self.drop_fields();
                    self.last_caps = None;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(segment) => {
                    let same_timeline = self
                        .last_segment
                        .is_some_and(|last| lowers_start(&last, &segment));
                    if !same_timeline {
                        self.finish(out).await?;
                    }
                    self.last_segment = Some(segment);
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                PipelinePacket::Eos => self.finish(out).await?,
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

impl PadTemplates for InverseTelecine {
    fn pad_templates() -> Vec<PadTemplate> {
        pad_templates_for(&COMB_FORMATS)
    }
}
