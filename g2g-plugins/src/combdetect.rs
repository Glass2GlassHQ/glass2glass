// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::ops::Range;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    Interlace, OutputSink, PadTemplate, PadTemplates, PipelinePacket, RawVideoFormat,
};

use crate::videofx::{self, FilterState, PixelFilter, RawStream};

pub(crate) const COMB_FORMATS: [RawVideoFormat; 4] = [
    RawVideoFormat::I420,
    RawVideoFormat::I422,
    RawVideoFormat::I444,
    RawVideoFormat::Nv12,
];

// the first and last rows of a picture often have artifacts of their own
const UNSCORED_EDGE_ROWS: usize = 2;

pub(crate) fn scored_rows(height: usize) -> Range<usize> {
    UNSCORED_EDGE_ROWS..height.saturating_sub(UNSCORED_EDGE_ROWS)
}

#[derive(Debug)]
pub(crate) struct CombRuns {
    run_lengths: Vec<u32>,
}

impl CombRuns {
    pub(crate) fn new(width: usize) -> Self {
        Self {
            run_lengths: vec![0; width],
        }
    }

    // the columns of `row` inside a combed area, given its neighbours, rows fed from the top down
    pub(crate) fn combed_columns<'a>(
        &'a mut self,
        above: &'a [u8],
        row: &'a [u8],
        below: &'a [u8],
    ) -> impl Iterator<Item = usize> + 'a {
        const NOISE: u8 = 5;
        const LONGEST_RUN: u32 = 1000;
        const COMBED_RUN: u32 = 100;

        let neighbours = above.iter().zip(below);
        let mut left_run = 0;
        self.run_lengths
            .iter_mut()
            .zip(row.iter().zip(neighbours))
            .enumerate()
            .filter_map(move |(column, (run, (&sample, (&above, &below))))| {
                let stands_out = sample < above.min(below).saturating_sub(NOISE)
                    || sample > above.max(below).saturating_add(NOISE);
                *run = match stands_out {
                    true => (*run + left_run + 1).min(LONGEST_RUN),
                    false => 0,
                };
                left_run = *run;
                (left_run > COMBED_RUN).then_some(column)
            })
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::combdetect::CombDetect;
///
/// let detect = CombDetect::new();
/// ```
#[derive(Debug, Default)]
pub struct CombDetect {
    state: FilterState,
    frames_marked: usize,
}

impl CombDetect {
    pub fn new() -> Self {
        Self::default()
    }
}

fn progressive_caps(input: &Caps) -> Caps {
    let mut output = input.clone();
    if let Caps::RawVideo { interlace, .. } = &mut output {
        *interlace = Interlace::Progressive;
    }
    output
}

impl PixelFilter for CombDetect {
    const FORMATS: &'static [RawVideoFormat] = &COMB_FORMATS;

    fn state(&self) -> &FilterState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut FilterState {
        &mut self.state
    }

    fn output_caps(&self, input: &RawStream) -> Result<Caps, G2gError> {
        Ok(progressive_caps(&input.caps()))
    }

    fn apply(&mut self, _format: RawVideoFormat, w: u32, h: u32, pixels: &mut [u8]) {
        const DARK_STRIPE: u8 = 16;
        const BRIGHT_STRIPE: u8 = 235;
        const STRIPE_WIDTH: usize = 4;

        let (width, height) = (w as usize, h as usize);
        self.frames_marked += 1;
        let luma = &mut pixels[..width * height];
        let mut runs = CombRuns::new(width);
        let mut above = vec![0; width];
        let mut original = vec![0; width];
        for y in scored_rows(height) {
            if y == UNSCORED_EDGE_ROWS {
                above.copy_from_slice(&luma[(y - 1) * width..y * width]);
            }
            let (rows, below) = luma[y * width..].split_at_mut(width);
            original.copy_from_slice(rows);
            for x in runs.combed_columns(&above, &original, below) {
                let stripe = (x + y + self.frames_marked) / STRIPE_WIDTH;
                rows[x] = match stripe % 2 {
                    0 => DARK_STRIPE,
                    _ => BRIGHT_STRIPE,
                };
            }
            core::mem::swap(&mut above, &mut original);
        }
        let scored = scored_rows(height);
        for (_, row) in luma
            .chunks_exact_mut(width)
            .enumerate()
            .filter(|(y, _)| !scored.contains(y))
        {
            row.iter_mut().for_each(|sample| *sample /= 2);
        }
    }
}

impl AsyncElement for CombDetect {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Comb detect",
            "Video/Filter",
            "Paints moving stripes over the combed areas of a video",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        videofx::intercept_caps::<Self>(upstream_caps)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::RawVideo { format, .. } if COMB_FORMATS.contains(format) => {
                CapsSet::one(progressive_caps(input))
            }
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        videofx::configure(self, absolute_caps)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        videofx::drive(self, packet, out)
    }
}

impl PadTemplates for CombDetect {
    fn pad_templates() -> Vec<PadTemplate> {
        videofx::pad_templates::<Self>()
    }
}
