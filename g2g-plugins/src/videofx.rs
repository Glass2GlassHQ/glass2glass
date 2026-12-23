// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared plumbing for the CPU video-effect transforms: negotiation,
//! the `DataFrame` loop, and the caps emit that every one of them repeats.
//!
//! An element implements [`PixelFilter`] (its accepted formats, its per-frame
//! pixel work, and where its [`FilterState`] lives) and forwards the four
//! `AsyncElement` hooks to the free functions here. Geometry-changing filters
//! override [`PixelFilter::output_dims`].

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::memory::SystemSlice;
use g2g_core::{
    Caps, CapsConstraint, CapsSet, Colorimetry, ConfigureOutcome, Dim, FrameTiming, G2gError,
    Interlace, MemoryDomain, OutputSink, PadTemplate, PipelinePacket, PixelAspect, PushOutcome,
    Rate, RawVideoFormat, Reconfigure,
};

use crate::pixel::frame_byte_size;

/// Every field of fixed raw video caps. An element that changes the picture
/// changes its fields here, and the rest reach the output caps as they came in.
#[derive(Clone, Debug)]
pub(crate) struct RawStream {
    pub(crate) format: RawVideoFormat,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) framerate: Rate,
    pub(crate) interlace: Interlace,
    pub(crate) colorimetry: Colorimetry,
    pub(crate) pixel_aspect: PixelAspect,
}

impl RawStream {
    /// `caps` as a stream in one of `formats` at fixed non-zero dims.
    pub(crate) fn accept(caps: &Caps, formats: &[RawVideoFormat]) -> Result<Self, G2gError> {
        let Caps::RawVideo {
            format,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate,
            interlace,
            colorimetry,
            pixel_aspect,
        } = caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if !formats.contains(format) || *width == 0 || *height == 0 {
            return Err(G2gError::CapsMismatch);
        }
        Ok(Self {
            format: *format,
            width: *width,
            height: *height,
            framerate: framerate.clone(),
            interlace: *interlace,
            colorimetry: *colorimetry,
            pixel_aspect: *pixel_aspect,
        })
    }

    pub(crate) fn caps(&self) -> Caps {
        Caps::RawVideo {
            format: self.format,
            width: Dim::Fixed(self.width),
            height: Dim::Fixed(self.height),
            framerate: self.framerate.clone(),
            interlace: self.interlace,
            colorimetry: self.colorimetry,
            pixel_aspect: self.pixel_aspect,
        }
    }
}

/// `caps` at another size, for a constraint whose input dims need not be fixed.
pub(crate) fn resized_caps(caps: &Caps, new_width: Dim, new_height: Dim) -> Caps {
    let mut resized = caps.clone();
    if let Caps::RawVideo { width, height, .. } = &mut resized {
        (*width, *height) = (new_width, new_height);
    }
    resized
}

/// The output side of a transform: the caps announced last and the number of
/// frames sent.
#[derive(Debug, Default)]
pub(crate) struct FrameOutput {
    last_caps: Option<Caps>,
    emitted: u64,
}

impl FrameOutput {
    pub(crate) fn emitted(&self) -> u64 {
        self.emitted
    }

    /// Send one frame, with `caps` ahead of it when they are new.
    pub(crate) async fn send_frame(
        &mut self,
        caps: Caps,
        domain: MemoryDomain,
        timing: FrameTiming,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if self.last_caps.as_ref() != Some(&caps) {
            push_control(out, || PipelinePacket::CapsChanged(caps.clone())).await?;
            self.last_caps = Some(caps);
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

    /// Forward a packet that is not a data frame.
    pub(crate) async fn forward(
        &mut self,
        packet: PipelinePacket,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        match packet {
            // `caps` is the runner arm's forward *output* caps (it already called
            // configure_pipeline for our input). Forward it and record it to
            // suppress the data path's duplicate emit; do NOT read it back as
            // our input, which would clobber the input with our own output.
            PipelinePacket::CapsChanged(caps) => {
                push_control(out, || PipelinePacket::CapsChanged(caps.clone())).await?;
                self.last_caps = Some(caps);
            }
            PipelinePacket::Flush => {
                self.last_caps = None;
                push_control(out, || PipelinePacket::Flush).await?;
            }
            PipelinePacket::Segment(segment) => {
                push_control(out, || PipelinePacket::Segment(segment)).await?;
            }
            PipelinePacket::Eos => {}
            other => {
                out.push(other).await?;
            }
        }
        Ok(())
    }
}

/// The negotiated stream and the caps bookkeeping a transform needs between
/// frames. Every [`PixelFilter`] owns one.
#[derive(Debug, Default)]
pub(crate) struct FilterState {
    input: Option<RawStream>,
    output: FrameOutput,
}

impl FilterState {
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

/// A per-frame CPU pixel transform over system memory.
pub(crate) trait PixelFilter {
    /// The raw formats this filter reads and writes, in preference order.
    const FORMATS: &'static [RawVideoFormat];

    fn state(&self) -> &FilterState;
    fn state_mut(&mut self) -> &mut FilterState;

    /// Output geometry for a `w x h` input. The default preserves it; a
    /// cropping filter overrides, together with [`apply_resized`](Self::apply_resized).
    fn output_dims(&self, _format: RawVideoFormat, w: u32, h: u32) -> (u32, u32) {
        (w, h)
    }

    /// The caps of the output for `input`, an error when the settings leave no
    /// picture of it.
    fn output_caps(&self, input: &RawStream) -> Result<Caps, G2gError> {
        let (width, height) = self.output_dims(input.format, input.width, input.height);
        Ok(RawStream {
            width,
            height,
            ..input.clone()
        }
        .caps())
    }

    /// Transform one whole frame in place. `pixels` is exactly
    /// [`frame_byte_size`]`(format, w, h)` bytes, the frame's own buffer.
    fn apply(&mut self, format: RawVideoFormat, w: u32, h: u32, pixels: &mut [u8]);

    /// A geometry- or format-changing filter's whole output frame at
    /// [`output_caps`](Self::output_caps), or `None` to run [`apply`](Self::apply)
    /// in place instead.
    fn apply_resized(
        &mut self,
        _format: RawVideoFormat,
        _w: u32,
        _h: u32,
        _src: &[u8],
    ) -> Option<Box<[u8]>> {
        None
    }

    /// Drop any inter-frame state on a flush. The default keeps none.
    fn reset(&mut self) {}

    fn apply_dmabuf(
        &mut self,
        _format: RawVideoFormat,
        _w: u32,
        _h: u32,
        _dmabuf: &g2g_core::memory::OwnedDmaBuf,
    ) -> Result<(), G2gError> {
        Err(G2gError::UnsupportedDomain)
    }
}

/// Narrow upstream's offer to the first of the filter's formats it can hold,
/// keeping upstream's geometry and framerate.
pub(crate) fn intercept_caps<F: PixelFilter>(upstream_caps: &Caps) -> Result<Caps, G2gError> {
    intercept_formats(upstream_caps, F::FORMATS)
}

pub(crate) fn intercept_formats(
    upstream_caps: &Caps,
    formats: &[RawVideoFormat],
) -> Result<Caps, G2gError> {
    formats
        .iter()
        .find_map(|&format| upstream_caps.intersect(&any_geometry(format)).ok())
        .ok_or(G2gError::CapsMismatch)
}

/// Record the negotiated input caps.
pub(crate) fn configure<F: PixelFilter>(
    filter: &mut F,
    absolute_caps: &Caps,
) -> Result<ConfigureOutcome, G2gError> {
    let input = RawStream::accept(absolute_caps, F::FORMATS)?;
    filter.state_mut().input = Some(input);
    Ok(ConfigureOutcome::Accepted)
}

/// The `DerivedOutput` constraint of a filter that preserves format, geometry,
/// and framerate.
pub(crate) fn same_caps_constraint<F: PixelFilter>() -> CapsConstraint<'static> {
    same_caps_constraint_for(F::FORMATS)
}

pub(crate) fn same_caps_constraint_for(
    formats: &'static [RawVideoFormat],
) -> CapsConstraint<'static> {
    CapsConstraint::DerivedOutput(Box::new(move |input: &Caps| match input {
        Caps::RawVideo { format, .. } if formats.contains(format) => CapsSet::one(input.clone()),
        _ => CapsSet::from_alternatives(Vec::new()),
    }))
}

/// Sink and source templates covering the filter's formats at any geometry.
pub(crate) fn pad_templates<F: PixelFilter>() -> Vec<PadTemplate> {
    pad_templates_for(F::FORMATS)
}

/// Sink and source templates for a passthrough analyser that keeps `formats`.
pub(crate) fn pad_templates_for(formats: &[RawVideoFormat]) -> Vec<PadTemplate> {
    let set = CapsSet::from_alternatives(formats.iter().copied().map(any_geometry).collect());
    Vec::from([PadTemplate::sink(set.clone()), PadTemplate::source(set)])
}

pub(crate) fn any_geometry(format: RawVideoFormat) -> Caps {
    Caps::RawVideo {
        format,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        interlace: Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

/// Whether the pre-send check held the packet just pushed back rather than
/// enqueuing it, to hand this element a downstream `AbsorbOrientation`. The
/// packet has to be pushed again.
fn held_back(outcome: PushOutcome) -> bool {
    matches!(
        outcome,
        PushOutcome::Reconfigure(Reconfigure::AbsorbOrientation(_))
    )
}

/// Push a control packet, repeating it when the arm held it back. The packet is
/// rebuilt rather than cloned: `PipelinePacket` is not `Clone`.
pub(crate) async fn push_control(
    out: &mut dyn OutputSink,
    mut packet: impl FnMut() -> PipelinePacket,
) -> Result<(), G2gError> {
    if held_back(out.push(packet()).await?) {
        out.push(packet()).await?;
    }
    Ok(())
}

fn apply_system<F: PixelFilter>(
    filter: &mut F,
    frame: &mut Frame,
    format: RawVideoFormat,
    in_w: u32,
    in_h: u32,
) -> Result<(), G2gError> {
    let in_bytes = frame_byte_size(format, in_w, in_h);
    let src = frame
        .domain
        .require_system_slice(g2g_core::log::short_type_name::<F>())?;
    if src.len() < in_bytes {
        return Err(G2gError::CapsMismatch);
    }
    if let Some(resized) = filter.apply_resized(format, in_w, in_h, &src[..in_bytes]) {
        frame.domain = MemoryDomain::System(SystemSlice::from_boxed(resized));
        return Ok(());
    }
    let MemoryDomain::System(slice) = &mut frame.domain else {
        return Err(G2gError::UnsupportedDomain);
    };
    filter.apply(format, in_w, in_h, &mut slice.as_mut_slice()[..in_bytes]);
    Ok(())
}

/// Run one packet through `filter`: transform a data frame, emit the output
/// caps when they change, forward everything else.
pub(crate) fn drive<'a, F: PixelFilter>(
    filter: &'a mut F,
    packet: PipelinePacket,
    out: &'a mut dyn OutputSink,
) -> Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>> {
    Box::pin(async move {
        let Some(input) = filter.state().input.clone() else {
            return Err(G2gError::NotConfigured);
        };
        match packet {
            PipelinePacket::DataFrame(mut frame) => {
                let (format, in_w, in_h) = (input.format, input.width, input.height);
                let new_caps = filter.output_caps(&input)?;
                if let MemoryDomain::DmaBuf(dmabuf) = &frame.domain {
                    filter.apply_dmabuf(format, in_w, in_h, dmabuf)?;
                } else {
                    apply_system(filter, &mut frame, format, in_w, in_h)?;
                }
                let output = &mut filter.state_mut().output;
                output
                    .send_frame(new_caps, frame.domain, frame.timing, out)
                    .await
            }
            other => {
                if matches!(other, PipelinePacket::Flush) {
                    filter.reset();
                }
                filter.state_mut().output.forward(other, out).await
            }
        }
    })
}

/// `filter` applied to a copy of `src`.
#[cfg(test)]
pub(crate) fn applied<F: PixelFilter>(
    filter: &mut F,
    format: RawVideoFormat,
    w: u32,
    h: u32,
    src: &[u8],
) -> Vec<u8> {
    let mut pixels = src.to_vec();
    filter.apply(format, w, h, &mut pixels);
    pixels
}

#[cfg(test)]
mod tests {
    use g2g_core::AsyncElement;

    use super::*;
    use crate::alpha::Alpha;
    use crate::gamma::Gamma;
    use crate::testutil::{first_caps, CollectSink};
    use crate::videobalance::VideoBalance;

    const WIDTH: u32 = 4;
    const HEIGHT: u32 = 2;

    fn forwards_caps_changed<E: AsyncElement>(mut element: E) {
        let caps = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(WIDTH),
            height: Dim::Fixed(HEIGHT),
            framerate: Rate::Any,
            interlace: Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        element.configure_pipeline(&caps).unwrap();
        let mut sink = CollectSink::default();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        runtime
            .block_on(element.process(PipelinePacket::CapsChanged(caps.clone()), &mut sink))
            .unwrap();
        assert_eq!(first_caps(&sink.packets), Some(caps));
    }

    #[test]
    fn colour_filters_forward_caps_changed() {
        forwards_caps_changed(Gamma::new());
        forwards_caps_changed(VideoBalance::new());
        forwards_caps_changed(Alpha::new());
    }
}
