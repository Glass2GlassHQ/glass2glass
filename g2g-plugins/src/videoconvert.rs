// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Software raw-video format converter. Converts between the packed
//! raw formats (`Rgba8`, `Bgra8`) and the 4:2:0 planar/semi-planar formats
//! (`Nv12`, `I420`) at the same geometry, so chains compose across format
//! boundaries: `VideoTestSrc (RGBA) -> VideoConvert -> MfEncode (NV12)`, or
//! `decoder (NV12) -> VideoConvert -> OrtInference (RGBA)`.
//!
//! Color math is integer fixed-point, with the matrix and range taken from the
//! caps colorimetry of whichever side carries YUV (BT.601 limited range when the
//! stream says nothing, full range for `Gray8`). Same-family conversions skip it: RGBA<->BGRA is a
//! channel swizzle and NV12<->I420 a chroma-plane repack, both lossless.
//! Subsampled chroma rounds up at an odd width or height: the last chroma
//! sample covers only the edge pixels that exist. CPU-only and `no_std`: this
//! element lives in the crate baseline.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "metadata")]
use crate::pixel::pack_planes;
use crate::pixel::{
    carries_yuv, chroma_420_offsets, chroma_420_size, frame_byte_size, planar_planes, row_bytes,
    sample_colorimetry, tight_plane,
};
use crate::videofx::{self, FrameOutput, RawStream};
use crate::yuvmatrix::YuvRgbMatrix;
use g2g_core::caps_parse::parse_raw_format;
use g2g_core::memory::{DomainSet, MemoryDomainKind, SystemSlice};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, CapsTransform, ColorRange, Colorimetry,
    ConfigureOutcome, Dim, ElementMetadata, FieldTransform, G2gError, MatrixCoefficients,
    MemoryDomain, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec, Rate, RawVideoFormat, RawVideoShape,
};

/// Formats this element can both consume and produce. The convert `target`
/// is always one of these.
pub(crate) const FORMATS: [RawVideoFormat; 26] = [
    RawVideoFormat::Rgba8,
    RawVideoFormat::Bgra8,
    RawVideoFormat::Rgb8,
    RawVideoFormat::Nv12,
    RawVideoFormat::I420,
    RawVideoFormat::I420p10,
    RawVideoFormat::I420p12,
    RawVideoFormat::I422,
    RawVideoFormat::I422p10,
    RawVideoFormat::I422p12,
    RawVideoFormat::I444,
    RawVideoFormat::I444p10,
    RawVideoFormat::I444p12,
    RawVideoFormat::Yuyv,
    RawVideoFormat::P010,
    RawVideoFormat::A420,
    RawVideoFormat::Uyvy,
    RawVideoFormat::A444p12,
    RawVideoFormat::V210,
    RawVideoFormat::R210,
    RawVideoFormat::Gbr10Le,
    RawVideoFormat::Gray8,
    RawVideoFormat::Bgr8,
    RawVideoFormat::Bgrx8,
    RawVideoFormat::Argb8,
    RawVideoFormat::Ayuv,
];

pub(crate) const PACKED_ALPHA_FORMATS: [RawVideoFormat; 4] = [
    RawVideoFormat::Ayuv,
    RawVideoFormat::Argb8,
    RawVideoFormat::Bgra8,
    RawVideoFormat::Rgba8,
];

/// # Example
///
/// ```no_run
/// use g2g_core::RawVideoFormat;
/// use g2g_plugins::videoconvert::VideoConvert;
///
/// let convert = VideoConvert::new(RawVideoFormat::I420);
/// let caps_driven = VideoConvert::auto();
/// ```
#[derive(Debug)]
pub struct VideoConvert {
    formats: &'static [RawVideoFormat],
    /// Target output format from the `format` property. `None` means "auto":
    /// take the output format from the negotiated caps (a downstream
    /// capsfilter), the gst caps-driven idiom.
    target: Option<RawVideoFormat>,
    /// The configured input stream, updated by a mid-stream `CapsChanged`.
    input: Option<RawStream>,
    /// Output format resolved from the negotiated output caps, set by
    /// `configure_output`. Used in auto mode; `None` until then so `process`
    /// falls back to the property and runners that don't deliver output caps
    /// keep the property-driven behavior.
    resolved: Option<RawVideoFormat>,
    /// Colorimetry of the negotiated output caps: what an RGB input is encoded
    /// with, since the input caps then name no YUV matrix.
    output_colorimetry: Colorimetry,
    output: FrameOutput,
    /// Working planes of the general conversion, reused across frames.
    hub: HubScratch,
}

impl VideoConvert {
    /// Convert to a fixed `target` format (property-driven).
    pub fn new(target: RawVideoFormat) -> Self {
        Self {
            target: Some(target),
            ..Self::auto()
        }
    }

    /// Caps-driven: take the output format from the negotiated caps (a
    /// downstream capsfilter). With no downstream constraint it defaults to
    /// passthrough (no conversion).
    pub fn auto() -> Self {
        Self {
            formats: &FORMATS,
            target: None,
            input: None,
            resolved: None,
            output_colorimetry: Colorimetry::UNKNOWN,
            output: FrameOutput::default(),
            hub: HubScratch::default(),
        }
    }

    pub fn alphacolor() -> Self {
        Self {
            formats: &PACKED_ALPHA_FORMATS,
            ..Self::auto()
        }
    }

    /// The configured target format, or `None` in auto mode.
    pub fn target(&self) -> Option<RawVideoFormat> {
        self.target
    }

    /// The effective output format: the property when set, else the
    /// caps-resolved format (auto).
    fn out_format(&self) -> Option<RawVideoFormat> {
        self.target.or(self.resolved)
    }

    /// Whichever side of this conversion carries YUV, with its caps colorimetry:
    /// the input when it does, else the negotiated output (an RGB input being
    /// encoded). `None` for an all-RGB pair, which has no matrix to apply.
    fn yuv_side(&self, out_format: RawVideoFormat) -> Option<(RawVideoFormat, Colorimetry)> {
        match &self.input {
            Some(input) if carries_yuv(input.format) => Some((input.format, input.colorimetry)),
            _ => carries_yuv(out_format).then_some((out_format, self.output_colorimetry)),
        }
    }

    /// The matrix and range the samples of the YUV side have.
    fn conversion_colorimetry(&self, out_format: RawVideoFormat) -> Colorimetry {
        self.yuv_side(out_format)
            .map_or(Colorimetry::UNKNOWN, |(format, colorimetry)| {
                sample_colorimetry(format, colorimetry)
            })
    }

    /// What the emitted frames carry: transfer and primaries ride through
    /// untouched (nothing here tone-maps or gamut-maps), the matrix and range
    /// describe the samples written. A YUV target keeps the matrix + range of the
    /// YUV side, an RGB target has neither. An untagged stream stays untagged:
    /// the BT.601 fallback is this element's assumption, not a fact about the
    /// stream. A conversion between `GRAY8` and another YUV format keeps the luma
    /// samples, so it states the range that the other format does not default to.
    fn emitted_colorimetry(&self, out_format: RawVideoFormat) -> Colorimetry {
        let (transfer, primaries) = self.input.as_ref().map_or(
            (
                Colorimetry::UNKNOWN.transfer,
                Colorimetry::UNKNOWN.primaries,
            ),
            |input| (input.colorimetry.transfer, input.colorimetry.primaries),
        );
        let (matrix, range) = match self.yuv_side(out_format) {
            Some((format, declared)) if carries_yuv(out_format) => {
                let samples = sample_colorimetry(format, declared);
                let range = if samples == sample_colorimetry(out_format, declared) {
                    declared.range
                } else if samples.range == ColorRange::Full {
                    ColorRange::Full
                } else {
                    ColorRange::Limited
                };
                (declared.matrix, range)
            }
            _ => (MatrixCoefficients::Unknown, ColorRange::Unknown),
        };
        Colorimetry {
            range,
            matrix,
            transfer,
            primaries,
        }
    }

    /// Validate a raw-video caps as a convertible input and return the stream it
    /// describes.
    fn accept_input(&self, caps: &Caps) -> Result<RawStream, G2gError> {
        let input = RawStream::accept(caps, self.formats)?;
        match self.target {
            Some(target) if !self.formats.contains(&target) => Err(G2gError::CapsMismatch),
            _ => Ok(input),
        }
    }
}

impl AsyncElement for VideoConvert {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// The conversion reads and writes host memory, so it takes system frames
    /// only. The allocation cascade turns that into a download demand on a GPU
    /// producer, which is what lets a decoder feed this at all.
    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System).with(MemoryDomainKind::SystemView)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        // any supported raw format at any geometry; per-format alternatives
        // intersected in declaration order.
        videofx::intercept_formats(upstream_caps, self.formats)
    }

    // M759: a format-only convert preserves geometry, so normalized meta rides
    // through unchanged (Copy keeps everything).
    #[cfg(feature = "metadata")]
    fn meta_transform(&self) -> Option<g2g_core::meta::Transform> {
        Some(g2g_core::meta::Transform::Copy)
    }

    /// This element reads its input's rows wherever a `PlaneLayout` says
    /// they are, so an upstream producer with padded rows (a GPU readback) can
    /// hand them over as they are instead of repacking every frame. Requested
    /// from every consumer: the padded buffer is only safe where nothing else
    /// reading the producer's frames would take them for tightly packed.
    #[cfg(feature = "metadata")]
    fn meta_requests(&self) -> g2g_core::meta::MetaRequests {
        g2g_core::meta::MetaRequests::new()
            .request_from_every_consumer::<g2g_core::meta::PlaneLayout>()
    }

    /// Native `DerivedFields`: any supported raw input maps to the target
    /// format at the same dims/framerate, so geometry + framerate are the
    /// coupled fields and a downstream geometry pin couples back through this
    /// format-only converter (the scale-then-convert case).
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let shapes =
            match self.target {
                // Property-driven: the fixed target format.
                Some(t) => vec![RawVideoShape::PASSTHROUGH.with_format(FieldTransform::Fixed(t))],
                // Caps-driven (auto): any producible format at this geometry,
                // preferring passthrough (the input format, no conversion). The
                // retarget to the input's own format collapses into it.
                None => {
                    let mut shapes = vec![RawVideoShape::PASSTHROUGH];
                    shapes.extend(self.formats.iter().map(|f| {
                        RawVideoShape::PASSTHROUGH.with_format(FieldTransform::Fixed(*f))
                    }));
                    shapes
                }
            };
        CapsConstraint::DerivedFields(CapsTransform::RawVideo {
            accept: self.formats.to_vec(),
            produce: self.formats.to_vec(),
            shapes,
        })
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.input = Some(self.accept_input(absolute_caps)?);
        Ok(ConfigureOutcome::Accepted)
    }

    /// Take the output format from the negotiated output caps when the
    /// `format` property is unset (caps-driven). Validates the format is
    /// producible.
    fn configure_output(&mut self, output_caps: &Caps) -> Result<(), G2gError> {
        let Caps::RawVideo {
            format,
            colorimetry,
            ..
        } = output_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if !self.formats.contains(format) {
            return Err(G2gError::CapsMismatch);
        }
        self.resolved = Some(*format);
        self.output_colorimetry = *colorimetry;
        Ok(())
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let input = self.input.clone().ok_or(G2gError::NotConfigured)?;
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let (format, w, h) = (input.format, input.width, input.height);
                    let bytes = frame
                        .domain
                        .require_system_bytes(g2g_core::log::short_type_name::<Self>())?;
                    let src: &[u8] = &bytes;
                    // A materialized `SystemView` is dense, so a `PlaneLayout`
                    // describing the view's backing no longer applies.
                    #[cfg(feature = "metadata")]
                    let dense = matches!(frame.domain, MemoryDomain::SystemView(_));
                    // Effective output format: property, or caps-resolved (auto).
                    // Auto without a delivered output caps (a runner that doesn't
                    // call configure_output) is unfixed.
                    let out_fmt = self.out_format().ok_or(G2gError::NotConfigured)?;
                    let matrix = YuvRgbMatrix::new(self.conversion_colorimetry(out_fmt));
                    let (wu, hu) = (w as usize, h as usize);
                    let tight = row_bytes(format, wu);
                    // M977: a producer that was asked for a `PlaneLayout` hands
                    // its rows over where they lie rather than repacking them.
                    // Read them there when this convert can; pack them out first
                    // when it cannot (a multi-plane layout), which is correct and
                    // costs what the producer skipped.
                    #[cfg(feature = "metadata")]
                    let layout = match dense {
                        true => None,
                        false => frame.meta.get::<g2g_core::meta::PlaneLayout>().copied(),
                    };
                    #[cfg(feature = "metadata")]
                    let packed: Option<Box<[u8]>> = match layout {
                        Some(l) if !reads_in_place(format, wu, &l) => Some(
                            pack_planes(src, format, wu, hu, &l).ok_or(G2gError::CapsMismatch)?,
                        ),
                        _ => None,
                    };
                    #[cfg(feature = "metadata")]
                    let src: &[u8] = packed.as_deref().unwrap_or(src);
                    #[cfg(feature = "metadata")]
                    let src_stride = match (packed.is_none(), layout) {
                        (true, Some(l)) => l.plane(0).map_or(tight, |p| p.stride),
                        _ => tight,
                    };
                    #[cfg(not(feature = "metadata"))]
                    let src_stride = tight;
                    // What the convert reads: the packed frame, or the end of the
                    // last padded row.
                    let needed = match src_stride == tight {
                        true => frame_byte_size(format, w, h),
                        false => hu.saturating_sub(1) * src_stride + tight,
                    };
                    if src.len() < needed {
                        return Err(G2gError::CapsMismatch);
                    }
                    // `src` is a repack of the frame's rows, not the frame's own
                    // bytes, so the input cannot be forwarded as-is.
                    #[cfg(feature = "metadata")]
                    let repacked = packed.is_some();
                    #[cfg(not(feature = "metadata"))]
                    let repacked = false;
                    // Same format at a tight pitch: `convert_strided` would copy
                    // the frame through unchanged (that arm applies no matrix), so
                    // hand the incoming payload downstream instead.
                    let forward_input = format == out_fmt
                        && src_stride == tight
                        && src.len() == needed
                        && !repacked
                        && matches!(frame.domain, MemoryDomain::System(_));
                    let out_domain = if forward_input {
                        frame.domain
                    } else {
                        // M760: offload the pixel convert onto tokio's blocking pool
                        // so the cooperative runner keeps servicing sibling arms
                        // while it runs. Own the input bytes (Frame is not Send: it
                        // can hold a GPU domain) so the closure is Send; the extra
                        // copy is cheap next to the per-pixel color math.
                        #[cfg(feature = "offload")]
                        let converted = {
                            let owned: Vec<u8> = src[..needed].to_vec();
                            let mut hub = core::mem::take(&mut self.hub);
                            let (converted, hub) = g2g_core::offload::run_blocking(move || {
                                let converted = convert_strided(
                                    &owned,
                                    format,
                                    out_fmt,
                                    (wu, hu),
                                    src_stride,
                                    &matrix,
                                    &mut hub,
                                );
                                (converted, hub)
                            })
                            .await;
                            self.hub = hub;
                            converted
                        };
                        #[cfg(not(feature = "offload"))]
                        let converted = convert_strided(
                            src,
                            format,
                            out_fmt,
                            (wu, hu),
                            src_stride,
                            &matrix,
                            &mut self.hub,
                        );
                        MemoryDomain::System(SystemSlice::from_boxed(converted))
                    };

                    let caps = RawStream {
                        format: out_fmt,
                        colorimetry: self.emitted_colorimetry(out_fmt),
                        ..input
                    }
                    .caps();
                    self.output
                        .send_frame(caps, out_domain, frame.timing, out)
                        .await
                }
                other => self.output.forward(other, out).await,
            }
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        VIDEOCONVERT_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Video colorspace converter",
            "Filter/Converter/Video",
            "Converts between raw video pixel formats (RGBA, BGRA, NV12, I420)",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "format" => {
                self.target = Some(
                    parse_raw_format(value.as_str().ok_or(PropError::Type)?)
                        .ok_or(PropError::Value)?,
                );
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            // The effective output format: the property, or the caps-resolved
            // one once negotiated. `None` for an unconfigured auto instance.
            "format" => self
                .out_format()
                .map(|f| PropValue::Str(f.gst_name().into())),
            _ => None,
        }
    }
}

/// `VideoConvert`'s settable properties: the output pixel format.
static VIDEOCONVERT_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "format",
    PropKind::Str,
    "output pixel format, by its gst name (NV12, I420, RGBA, YUY2, P010_10LE, ...)",
)];

impl PadTemplates for VideoConvert {
    /// Static superset: any supported raw format in, any out (an instance
    /// narrows the source pad to its configured target).
    fn pad_templates() -> Vec<PadTemplate> {
        let any_geometry = |format| Caps::RawVideo {
            format,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let set = CapsSet::from_alternatives(FORMATS.map(any_geometry).to_vec());
        Vec::from([PadTemplate::sink(set.clone()), PadTemplate::source(set)])
    }
}

#[cfg(any(
    feature = "wgpu-sink",
    feature = "gl-render",
    feature = "software-render",
    all(target_os = "macos", feature = "metal-sink"),
    all(target_os = "windows", feature = "d3d11-sink"),
    all(target_os = "linux", feature = "kms-sink"),
))]
pub(crate) mod display {
    use super::{convert, frame_byte_size, FORMATS};
    use alloc::boxed::Box;
    use g2g_core::{Caps, Colorimetry, Dim, G2gError, RawVideoFormat};

    #[cfg(any(
        feature = "wgpu-sink",
        feature = "gl-render",
        all(target_os = "macos", feature = "metal-sink"),
        all(target_os = "windows", feature = "d3d11-sink"),
        all(target_os = "linux", feature = "kms-sink"),
    ))]
    pub(crate) fn display_sink_caps(native: &[RawVideoFormat]) -> g2g_core::CapsSet {
        let converted = FORMATS
            .iter()
            .copied()
            .filter(|format| !native.contains(format));
        g2g_core::CapsSet::from_alternatives(
            native
                .iter()
                .copied()
                .chain(converted)
                .map(crate::videofx::any_geometry)
                .collect(),
        )
    }

    fn presented_format(
        format: RawVideoFormat,
        native: &[RawVideoFormat],
    ) -> Option<RawVideoFormat> {
        use RawVideoFormat::*;
        if native.contains(&format) {
            return Some(format);
        }
        if !FORMATS.contains(&format) {
            return None;
        }
        let rgb_input = matches!(
            format,
            Rgba8 | Bgra8 | Rgb8 | Bgr8 | Bgrx8 | Argb8 | R210 | Gbr10Le
        );
        if rgb_input && native.contains(&Rgba8) {
            return Some(Rgba8);
        }
        if format.bit_depth() > Nv12.bit_depth() && native.contains(&P010) {
            return Some(P010);
        }
        native.first().copied()
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub(crate) struct DisplayInput {
        pub(crate) presented: RawVideoFormat,
        pub(crate) width: u32,
        pub(crate) height: u32,
        pub(crate) colorimetry: Colorimetry,
        pub(crate) pixel_aspect: g2g_core::PixelAspect,
        pub(crate) negotiated: RawVideoFormat,
    }

    impl DisplayInput {
        pub(crate) fn from_caps(caps: &Caps, native: &[RawVideoFormat]) -> Result<Self, G2gError> {
            let Caps::RawVideo {
                format,
                width: Dim::Fixed(width),
                height: Dim::Fixed(height),
                colorimetry,
                pixel_aspect,
                ..
            } = caps
            else {
                return Err(G2gError::CapsMismatch);
            };
            Ok(Self {
                presented: presented_format(*format, native).ok_or(G2gError::CapsMismatch)?,
                width: *width,
                height: *height,
                colorimetry: crate::pixel::sample_colorimetry(*format, *colorimetry),
                pixel_aspect: *pixel_aspect,
                negotiated: *format,
            })
        }

        #[cfg(any(feature = "gl-render", feature = "wgpu-sink"))]
        pub(crate) fn presented_as(self, presented: RawVideoFormat) -> Self {
            Self { presented, ..self }
        }

        // `None` when the frame is already in the presented format
        pub(crate) fn needs_conversion(&self) -> bool {
            self.negotiated != self.presented
        }

        pub(crate) fn convert_frame(&self, bytes: &[u8]) -> Result<Option<Box<[u8]>>, G2gError> {
            if !self.needs_conversion() {
                return Ok(None);
            }
            if bytes.len() < frame_byte_size(self.negotiated, self.width, self.height) {
                return Err(G2gError::CapsMismatch);
            }
            Ok(Some(convert(
                bytes,
                self.negotiated,
                self.presented,
                self.width as usize,
                self.height as usize,
                self.colorimetry,
            )))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use g2g_core::{Interlace, PixelAspect, Rate};

        fn fixed(format: RawVideoFormat, width: u32, height: u32) -> Caps {
            Caps::RawVideo {
                format,
                width: Dim::Fixed(width),
                height: Dim::Fixed(height),
                framerate: Rate::Any,
                interlace: Interlace::Any,
                colorimetry: Colorimetry::UNKNOWN,
                pixel_aspect: PixelAspect::Any,
            }
        }

        const NV12_ONLY: &[RawVideoFormat] = &[RawVideoFormat::Nv12];

        #[test]
        fn an_i420_frame_reaches_an_nv12_sink_with_its_chroma_interleaved() {
            let luma = [10, 11, 12, 13, 14, 15, 16, 17];
            let (u, v) = ([100, 101], [200, 201]);
            let i420: alloc::vec::Vec<u8> = luma.iter().chain(&u).chain(&v).copied().collect();
            let input =
                DisplayInput::from_caps(&fixed(RawVideoFormat::I420, 4, 2), NV12_ONLY).unwrap();
            let nv12 = input.convert_frame(&i420).unwrap().expect("I420 converts");
            assert_eq!(input.presented, RawVideoFormat::Nv12);
            assert_eq!(&nv12[..8], &luma);
            assert_eq!(&nv12[8..], &[100, 200, 101, 201]);
        }

        #[test]
        fn a_native_frame_is_presented_as_it_arrives() {
            let input =
                DisplayInput::from_caps(&fixed(RawVideoFormat::Nv12, 4, 2), NV12_ONLY).unwrap();
            assert_eq!(input.convert_frame(&[0; 12]).unwrap(), None);
        }

        #[test]
        fn rgb_input_lands_on_rgba_only_when_the_sink_takes_it() {
            let bgr = fixed(RawVideoFormat::Bgr8, 4, 2);
            let presented = |native| DisplayInput::from_caps(&bgr, native).unwrap().presented;
            assert_eq!(presented(NV12_AND_RGBA), RawVideoFormat::Rgba8);
            assert_eq!(presented(NV12_ONLY), RawVideoFormat::Nv12);
        }

        const NV12_AND_RGBA: &[RawVideoFormat] = &[RawVideoFormat::Nv12, RawVideoFormat::Rgba8];
        const NV12_RGBA_AND_P010: &[RawVideoFormat] = &[
            RawVideoFormat::Nv12,
            RawVideoFormat::Rgba8,
            RawVideoFormat::P010,
        ];

        #[test]
        fn deep_yuv_keeps_its_depth_only_where_the_sink_takes_p010() {
            let presented = |format, native| {
                DisplayInput::from_caps(&fixed(format, 4, 2), native)
                    .unwrap()
                    .presented
            };
            for deep in [RawVideoFormat::I422p10, RawVideoFormat::I444p12] {
                assert_eq!(presented(deep, NV12_RGBA_AND_P010), RawVideoFormat::P010);
                assert_eq!(presented(deep, NV12_AND_RGBA), RawVideoFormat::Nv12);
            }
            assert_eq!(
                presented(RawVideoFormat::I420, NV12_RGBA_AND_P010),
                RawVideoFormat::Nv12
            );
        }

        #[test]
        fn formats_videoconvert_cannot_read_and_short_frames_are_refused() {
            assert_eq!(
                DisplayInput::from_caps(&fixed(RawVideoFormat::Rgbp8, 4, 2), NV12_ONLY),
                Err(G2gError::CapsMismatch)
            );
            let input =
                DisplayInput::from_caps(&fixed(RawVideoFormat::I420, 4, 2), NV12_ONLY).unwrap();
            assert_eq!(input.convert_frame(&[0; 11]), Err(G2gError::CapsMismatch));
        }
    }
}

/// Dispatch one frame conversion. `src` is validated to hold at least the
/// input frame, `FORMATS` includes both formats, and `w` and `h` are not zero.
/// `colorimetry` is the YUV side's, from its caps: it picks the matrix and range
/// the color step uses, and an `UNKNOWN` one converts BT.601 limited, or full for
/// `Gray8`. Public so
/// the `convert` benchmark can exercise this hot path directly.
pub fn convert(
    src: &[u8],
    from: RawVideoFormat,
    to: RawVideoFormat,
    w: usize,
    h: usize,
    colorimetry: Colorimetry,
) -> Box<[u8]> {
    let yuv_side = if carries_yuv(from) { from } else { to };
    convert_strided(
        src,
        from,
        to,
        (w, h),
        row_bytes(from, w),
        &YuvRgbMatrix::new(sample_colorimetry(yuv_side, colorimetry)),
        &mut HubScratch::default(),
    )
}

/// [`convert`] reading the input's rows `src_stride` bytes apart instead of
/// tightly packed. Only a packed RGBA / BGRA input can carry a pitch of
/// its own: every other format arrives packed, so `src_stride` is then its tight
/// row size and this is exactly [`convert`].
fn convert_strided(
    src: &[u8],
    from: RawVideoFormat,
    to: RawVideoFormat,
    (w, h): (usize, usize),
    src_stride: usize,
    matrix: &YuvRgbMatrix,
    hub: &mut HubScratch,
) -> Box<[u8]> {
    use RawVideoFormat::*;
    match (from, to) {
        (a, b) if a == b && src_stride == row_bytes(a, w) => {
            src[..frame_byte_size(a, w as u32, h as u32)].into()
        }
        // The pairs that read their input where it lies, whatever its pitch.
        (Rgba8, Bgra8) | (Bgra8, Rgba8) => swizzle_rb(src, w, h, src_stride),
        // The other packed RGB layouts ride the RGBA paths: unpacked to RGBA on
        // the way in, packed from it on the way out.
        (_, Rgba8) if packed_rgb_layout(from).is_some() => {
            unpack_to_rgba(src, from, w, h, src_stride)
        }
        _ if packed_rgb_layout(from).is_some() => convert_strided(
            &unpack_to_rgba(src, from, w, h, src_stride),
            Rgba8,
            to,
            (w, h),
            w * 4,
            matrix,
            hub,
        ),
        (Rgba8, _) if packed_rgb_layout(to).is_some() => pack_from_rgba(src, to, w, h, src_stride),
        (Nv12 | I420, _) if packed_rgb_layout(to).is_some() => yuv420_to_rgb(
            src,
            (w, h),
            from == Nv12,
            packed_rgb_layout(to).expect("a packed RGB format"),
            matrix,
        ),
        _ if packed_rgb_layout(to).is_some() => pack_from_rgba(
            &convert_strided(src, from, Rgba8, (w, h), src_stride, matrix, hub),
            to,
            w,
            h,
            w * 4,
        ),
        (Rgba8, Nv12) => rgb_to_yuv420(src, w, h, 0, 2, true, src_stride, matrix),
        (Rgba8, I420) => rgb_to_yuv420(src, w, h, 0, 2, false, src_stride, matrix),
        (Bgra8, Nv12) => rgb_to_yuv420(src, w, h, 2, 0, true, src_stride, matrix),
        (Bgra8, I420) => rgb_to_yuv420(src, w, h, 2, 0, false, src_stride, matrix),
        // Every remaining path reads a tightly-packed input, so padded rows are
        // packed out first: correct, at the cost the producer skipped. Must sit
        // above them, or a padded buffer reaches one of them as if it were tight.
        _ if src_stride != row_bytes(from, w) => {
            let tight = row_bytes(from, w);
            convert_strided(
                &pack_rows(src, h, src_stride, tight),
                from,
                to,
                (w, h),
                tight,
                matrix,
                hub,
            )
        }
        (Uyvy, _) => convert_strided(
            &swap_byte_pairs(&src[..frame_byte_size(Uyvy, w as u32, h as u32)]),
            Yuyv,
            to,
            (w, h),
            row_bytes(Yuyv, w),
            matrix,
            hub,
        ),
        (_, Uyvy) => swap_byte_pairs(&convert_strided(
            src,
            from,
            Yuyv,
            (w, h),
            src_stride,
            matrix,
            hub,
        )),
        (V210, _) => convert_strided(
            &v210_to_i422p10(src, w, h),
            I422p10,
            to,
            (w, h),
            row_bytes(I422p10, w),
            matrix,
            hub,
        ),
        (_, V210) => i422p10_to_v210(
            &convert_strided(src, from, I422p10, (w, h), src_stride, matrix, hub),
            w,
            h,
        ),
        (R210, Gbr10Le) => r210_to_gbr10(src, w, h),
        (Gbr10Le, R210) => gbr10_to_r210(src, w, h),
        (R210, _) => convert_strided(
            &r210_to_gbr10(src, w, h),
            Gbr10Le,
            to,
            (w, h),
            row_bytes(Gbr10Le, w),
            matrix,
            hub,
        ),
        (_, R210) => gbr10_to_r210(
            &convert_strided(src, from, Gbr10Le, (w, h), src_stride, matrix, hub),
            w,
            h,
        ),
        // GBR_10LE reaches every other format through RGBA, the precision the colour step works at
        (Gbr10Le, Rgba8 | Bgra8) => gbr10_to_rgba(src, to, w, h, &mut hub.depths.luma),
        (Rgba8 | Bgra8, Gbr10Le) => rgba_to_gbr10(src, from, w, h, &mut hub.depths.luma),
        (Gbr10Le, _) => convert_strided(
            &gbr10_to_rgba(src, Rgba8, w, h, &mut hub.depths.luma),
            Rgba8,
            to,
            (w, h),
            row_bytes(Rgba8, w),
            matrix,
            hub,
        ),
        (_, Gbr10Le) => rgba_to_gbr10(
            &convert_strided(src, from, Rgba8, (w, h), src_stride, matrix, hub),
            Rgba8,
            w,
            h,
            &mut hub.depths.luma,
        ),
        (Nv12, I420) => nv12_to_i420(src, w, h),
        (I420, Nv12) => i420_to_nv12(src, w, h),
        (Nv12, Rgba8) => yuv420_to_rgb(src, (w, h), true, RGBA_LAYOUT, matrix),
        (I420, Rgba8) => yuv420_to_rgb(src, (w, h), false, RGBA_LAYOUT, matrix),
        (Nv12, Bgra8) => yuv420_to_rgb(src, (w, h), true, BGRA_LAYOUT, matrix),
        (I420, Bgra8) => yuv420_to_rgb(src, (w, h), false, BGRA_LAYOUT, matrix),
        // YUYV (packed 4:2:2) unpacks directly to these targets.
        (Yuyv, I420) => yuyv_to_yuv420(src, w, h, false),
        (Yuyv, Nv12) => yuyv_to_yuv420(src, w, h, true),
        (Yuyv, Rgba8) => yuyv_to_rgb(src, w, h, 0, 2, matrix),
        (Yuyv, Bgra8) => yuyv_to_rgb(src, w, h, 2, 0, matrix),
        (P010, Nv12) | (Nv12, P010) => {
            rescale_semi_planar(src, from, to, w, h, matrix, &mut hub.depths)
        }
        // A420 is an I420 frame with the alpha plane appended.
        (A420, I420) => src[..frame_byte_size(I420, w as u32, h as u32)].into(),
        (f, Nv12 | I420) if f.is_planar_yuv() => {
            planar_to_yuv420(src, f, to, w, h, matrix, &mut hub.depths)
        }
        // Any conversion involving a high-bit-depth / 4:2:2 / 4:4:4 format (the
        // pairs above are the fast 8-bit paths) goes through the general hub:
        // unpack to 4:4:4 YUV at a working depth, then repack to the target.
        _ => convert_via_hub(src, from, to, w, h, matrix, hub),
    }
}

/// Whether a declared [`PlaneLayout`] can be read where it lies: one plane, of a
/// format that has one plane, starting at the front of the buffer. Anything else
/// (a padded planar frame) is packed out by [`pack_planes`] first.
#[cfg(feature = "metadata")]
fn reads_in_place(format: RawVideoFormat, w: usize, layout: &g2g_core::meta::PlaneLayout) -> bool {
    layout.count() == 1
        && format.plane_count() == 1
        && layout
            .plane(0)
            .is_some_and(|p| p.offset == 0 && p.stride >= row_bytes(format, w))
}

/// Copy `rows` rows of `row_bytes` sitting `src_stride` apart into one tightly
/// packed buffer.
fn pack_rows(src: &[u8], rows: usize, src_stride: usize, row_bytes: usize) -> Box<[u8]> {
    let mut dst = Vec::with_capacity(rows * row_bytes);
    for y in 0..rows {
        let start = y * src_stride;
        dst.extend_from_slice(&src[start..start + row_bytes]);
    }
    dst.into_boxed_slice()
}

/// General conversion for any format pair, used for everything the fast 8-bit
/// paths above do not special-case (i.e. anything touching a high-bit-depth or
/// 4:2:2 / 4:4:4 format). The frame is unpacked to a canonical full-resolution
/// (4:4:4) planar YUV intermediate at a single working depth, then repacked to the
/// target: this turns the N x N matrix into N unpackers + N packers. Chroma is
/// upsampled by replication and downsampled by box-averaging; bit depth is scaled
/// as [`DepthScale`] says; the YUV <-> RGB color step runs at 8-bit, the
/// precision an `Rgba8` endpoint carries anyway.
fn convert_via_hub(
    src: &[u8],
    from: RawVideoFormat,
    to: RawVideoFormat,
    w: usize,
    h: usize,
    matrix: &YuvRgbMatrix,
    hub: &mut HubScratch,
) -> Box<[u8]> {
    let wd = to_hub(src, from, w, h, matrix, hub);
    from_hub(hub, wd, to, w, h, matrix)
}

/// The 4:4:4 Y, U, V planes and the 8-bit alpha [`to_hub`] fills and
/// [`from_hub`] reads, and the depth tables the repack scales through.
#[derive(Debug, Default)]
struct HubScratch {
    y: Vec<i32>,
    u: Vec<i32>,
    v: Vec<i32>,
    alpha: Vec<u8>,
    depths: DepthTables,
}

/// How a sample moves between two bit depths. Limited range luma and every chroma
/// sample shift, which keeps black, white and neutral chroma on their codes. RGB
/// and full range luma stretch, which keeps the highest code the highest.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum DepthScale {
    #[default]
    Shift,
    Stretch,
}

impl DepthScale {
    fn of_luma(matrix: &YuvRgbMatrix) -> Self {
        match matrix.full_range {
            true => Self::Stretch,
            false => Self::Shift,
        }
    }

    /// One sample from `from_d`-bit to `to_d`-bit, rounded to nearest.
    fn apply(self, value: i32, from_d: u8, to_d: u8) -> i32 {
        let (from_max, to_max) = ((1i64 << from_d) - 1, (1i64 << to_d) - 1);
        let value = i64::from(value);
        let scaled = match self {
            Self::Stretch => (value * to_max + from_max / 2) / from_max,
            Self::Shift => ((value << to_d) + (1i64 << from_d) / 2) >> from_d,
        };
        scaled.clamp(0, to_max) as i32
    }
}

#[derive(Debug, Default)]
struct DepthTables {
    luma: DepthTable,
    chroma: DepthTable,
}

impl DepthTables {
    fn set(&mut self, from_d: u8, to_d: u8, matrix: &YuvRgbMatrix) {
        self.luma.set(from_d, to_d, DepthScale::of_luma(matrix));
        self.chroma.set(from_d, to_d, DepthScale::Shift);
    }
}

/// [`DepthScale::apply`] between one pair of bit depths, as a lookup table.
#[derive(Debug, Default)]
struct DepthTable {
    from: u8,
    to: u8,
    scale: DepthScale,
    values: Vec<i32>,
}

impl DepthTable {
    /// Make this the `from_d` to `to_d` table, rebuilt only when the arguments change.
    fn set(&mut self, from_d: u8, to_d: u8, scale: DepthScale) {
        if (self.from, self.to, self.scale) == (from_d, to_d, scale) && !self.values.is_empty() {
            return;
        }
        (self.from, self.to, self.scale) = (from_d, to_d, scale);
        self.values = (0..1i32 << from_d)
            .map(|value| scale.apply(value, from_d, to_d))
            .collect();
    }

    /// `value` rescaled. A sample above the source depth's range (stray high
    /// bits in a 16-bit word) takes the top value.
    fn get(&self, value: i32) -> i32 {
        self.values[(value as usize).min(self.values.len() - 1)]
    }
}

/// P010 to NV12 or back: one plane layout, each sample rescaled between the
/// two depths.
fn rescale_semi_planar(
    src: &[u8],
    from: RawVideoFormat,
    to: RawVideoFormat,
    w: usize,
    h: usize,
    matrix: &YuvRgbMatrix,
    depths: &mut DepthTables,
) -> Box<[u8]> {
    let (cw, ch) = chroma_420_size(w, h);
    let luma_samples = w * h;
    let samples = luma_samples + 2 * cw * ch;
    let (reader, writer) = (SemiPlanar::of(from), SemiPlanar::of(to));
    depths.set(from.bit_depth(), to.bit_depth(), matrix);
    let mut dst = vec![0u8; samples * writer.bytes_per_sample];
    let planes = [
        (0..luma_samples, &depths.luma),
        (luma_samples..samples, &depths.chroma),
    ];
    for (plane, depth) in planes {
        for index in plane {
            writer.write(&mut dst, index, depth.get(reader.read(src, index)));
        }
    }
    dst.into_boxed_slice()
}

fn planar_to_yuv420(
    src: &[u8],
    from: RawVideoFormat,
    to: RawVideoFormat,
    w: usize,
    h: usize,
    matrix: &YuvRgbMatrix,
    depths: &mut DepthTables,
) -> Box<[u8]> {
    // the hub's arithmetic, reading chroma where it lies instead of through three full-size planes
    depths.set(from.bit_depth(), 8, matrix);
    let two_bytes = from.bytes_per_sample() == 2;
    let read = |offset: usize, index: usize| -> i32 {
        match two_bytes {
            true => i32::from(u16::from_le_bytes([
                src[offset + index * 2],
                src[offset + index * 2 + 1],
            ])),
            false => i32::from(src[offset + index]),
        }
    };
    let (source_horizontal_shift, source_vertical_shift) =
        from.chroma_shift().expect("planar format");
    let [(luma_offset, _, _), (u_offset, source_chroma_width, _), (v_offset, _, _)] =
        planar_planes(from, w, h);
    let (cw, ch) = chroma_420_size(w, h);
    let n = w * h;
    let mut dst = vec![0u8; frame_byte_size(to, w as u32, h as u32)];
    let luma = &mut dst[..n];
    match two_bytes {
        true => {
            let (samples, _) = src[luma_offset..luma_offset + 2 * n].as_chunks::<2>();
            for (out, sample) in luma.iter_mut().zip(samples) {
                *out = depths.luma.get(i32::from(u16::from_le_bytes(*sample))) as u8;
            }
        }
        false => {
            for (out, &sample) in luma.iter_mut().zip(&src[luma_offset..luma_offset + n]) {
                *out = depths.luma.get(i32::from(sample)) as u8;
            }
        }
    }
    let interleaved = to == RawVideoFormat::Nv12;
    for cy in 0..ch {
        let rows = 2 * cy..(2 * cy + 2).min(h);
        for cx in 0..cw {
            let columns = 2 * cx..(2 * cx + 2).min(w);
            let (mut sum_u, mut sum_v) = (0i32, 0i32);
            for row in rows.clone() {
                let source_row = (row >> source_vertical_shift) * source_chroma_width;
                for column in columns.clone() {
                    let source_index = source_row + (column >> source_horizontal_shift);
                    sum_u += read(u_offset, source_index);
                    sum_v += read(v_offset, source_index);
                }
            }
            let count = (rows.len() * columns.len()) as i32;
            let average_u = depths.chroma.get((sum_u + count / 2) / count) as u8;
            let average_v = depths.chroma.get((sum_v + count / 2) / count) as u8;
            let (u_at, v_at) = chroma_420_offsets(n, cw * ch, cy * cw + cx, interleaved);
            (dst[u_at], dst[v_at]) = (average_u, average_v);
        }
    }
    dst.into_boxed_slice()
}

const NEUTRAL_CHROMA_8: i32 = 128;

/// Unpack any format to full-resolution (4:4:4) planar Y, U, V plus the working
/// bit depth: RGB is color-converted to 8-bit YUV; YUYV / NV12 / the planar family
/// are read at their own depth with chroma replicated up to full resolution.
fn to_hub(
    src: &[u8],
    from: RawVideoFormat,
    w: usize,
    h: usize,
    matrix: &YuvRgbMatrix,
    hub: &mut HubScratch,
) -> u8 {
    let n = w * h;
    // every sample below is written, so a stale plane needs no clearing
    hub.y.resize(n, 0);
    hub.u.resize(n, 0);
    hub.v.resize(n, 0);
    fill_hub_alpha(src, from, w, h, &mut hub.alpha);
    let (y, u, v) = (&mut hub.y, &mut hub.u, &mut hub.v);
    match from {
        RawVideoFormat::Rgba8 | RawVideoFormat::Bgra8 => {
            let (r_off, b_off) = crate::pixel::rgba_rb_offsets(from);
            for i in 0..n {
                let p = i * 4;
                let (yy, uu, vv) = matrix.rgb_to_yuv(
                    src[p + r_off] as i32,
                    src[p + 1] as i32,
                    src[p + b_off] as i32,
                );
                (y[i], u[i], v[i]) = (yy, uu, vv);
            }
            8
        }
        RawVideoFormat::Yuyv => {
            // Packed Y0 U Y1 V: each macropixel is two luma, one shared chroma pair,
            // replicated to both columns for 4:4:4.
            let stride = row_bytes(from, w);
            for row in 0..h {
                for col in 0..w {
                    let (luma, cu, cv) = yuyv_sample(src, stride, row, col);
                    let i = row * w + col;
                    (y[i], u[i], v[i]) = (luma as i32, cu as i32, cv as i32);
                }
            }
            8
        }
        RawVideoFormat::Ayuv => {
            let (pixels, _) = src[..n * 4].as_chunks::<4>();
            for (i, &[_, luma, cu, cv]) in pixels.iter().enumerate() {
                (y[i], u[i], v[i]) = (i32::from(luma), i32::from(cu), i32::from(cv));
            }
            8
        }
        // luma alone, with neutral chroma
        RawVideoFormat::Gray8 => {
            for (luma, &sample) in y.iter_mut().zip(&src[..n]) {
                *luma = i32::from(sample);
            }
            u.fill(NEUTRAL_CHROMA_8);
            v.fill(NEUTRAL_CHROMA_8);
            8
        }
        RawVideoFormat::Nv12 | RawVideoFormat::P010 => {
            let (cw, _) = chroma_420_size(w, h);
            let semi_planar = SemiPlanar::of(from);
            for row in 0..h {
                for col in 0..w {
                    let ci = (row / 2) * cw + col / 2;
                    let i = row * w + col;
                    y[i] = semi_planar.read(src, i);
                    u[i] = semi_planar.read(src, n + 2 * ci);
                    v[i] = semi_planar.read(src, n + 2 * ci + 1);
                }
            }
            from.bit_depth()
        }
        // The fully-planar family: read each plane at the format's depth, replicate
        // chroma up to 4:4:4 per the subsampling.
        f => {
            let d = f.bit_depth();
            let bps = f.bytes_per_sample();
            let (hs, vs) = f.chroma_shift().expect("planar format");
            let planes = planar_planes(f, w, h);
            let rd = |off: usize, idx: usize| -> i32 {
                if bps == 2 {
                    u16::from_le_bytes([src[off + idx * 2], src[off + idx * 2 + 1]]) as i32
                } else {
                    src[off + idx] as i32
                }
            };
            let (_, ucw, _) = planes[1];
            for row in 0..h {
                for col in 0..w {
                    let i = row * w + col;
                    y[i] = rd(planes[0].0, i);
                    let ci = (row >> vs) * ucw + (col >> hs);
                    u[i] = rd(planes[1].0, ci);
                    v[i] = rd(planes[2].0, ci);
                }
            }
            d
        }
    }
}

// opaque for a format that carries no alpha
fn fill_hub_alpha(src: &[u8], from: RawVideoFormat, w: usize, h: usize, alpha: &mut Vec<u8>) {
    let n = w * h;
    alpha.clear();
    let alpha_byte = match from {
        RawVideoFormat::Rgba8 | RawVideoFormat::Bgra8 => Some(3),
        RawVideoFormat::Ayuv => Some(0),
        _ => None,
    };
    if let Some(alpha_byte) = alpha_byte {
        let (pixels, _) = src[..n * 4].as_chunks::<4>();
        alpha.extend(pixels.iter().map(|pixel| pixel[alpha_byte]));
        return;
    }
    let Some(plane) = from.alpha_plane() else {
        alpha.resize(n, u8::MAX);
        return;
    };
    let (offset, _, _) = tight_plane(from, plane, w, h).expect("frame size fits");
    if from.bytes_per_sample() == 1 {
        alpha.extend_from_slice(&src[offset..offset + n]);
        return;
    }
    let shift = from.bit_depth() - 8;
    let (samples, _) = src[offset..offset + n * 2].as_chunks::<2>();
    alpha.extend(
        samples
            .iter()
            .map(|sample| (u16::from_le_bytes(*sample) >> shift).min(u16::from(u8::MAX)) as u8),
    );
}

// the top bits repeat into the low ones, so opaque stays the deeper format's maximum
fn widen_alpha(alpha: u8, depth: u8) -> u16 {
    let shift = depth - 8;
    (u16::from(alpha) << shift) | (u16::from(alpha) >> (8 - shift))
}

/// Repack full-resolution (4:4:4) planar Y, U, V at working depth `wd` into `to`:
/// RGB is color-converted from 8-bit YUV; the YUV targets downsample chroma by
/// box-averaging and scale the depth.
fn from_hub(
    hub: &mut HubScratch,
    wd: u8,
    to: RawVideoFormat,
    w: usize,
    h: usize,
    matrix: &YuvRgbMatrix,
) -> Box<[u8]> {
    let n = w * h;
    let target_depth = match to {
        RawVideoFormat::Rgba8 | RawVideoFormat::Bgra8 | RawVideoFormat::Yuyv => 8,
        f => f.bit_depth(),
    };
    hub.depths.set(wd, target_depth, matrix);
    let (y, u, v, alpha) = (&hub.y, &hub.u, &hub.v, &hub.alpha);
    let (luma_depth, chroma_depth) = (&hub.depths.luma, &hub.depths.chroma);
    match to {
        RawVideoFormat::Rgba8 | RawVideoFormat::Bgra8 => {
            let (r_off, b_off) = crate::pixel::rgba_rb_offsets(to);
            let mut dst = vec![0u8; n * 4];
            for i in 0..n {
                let (yy, uu, vv) = (
                    luma_depth.get(y[i]),
                    chroma_depth.get(u[i]),
                    chroma_depth.get(v[i]),
                );
                let (r, g, b) = matrix.yuv_to_rgb(yy, uu, vv);
                let p = i * 4;
                dst[p + r_off] = r as u8;
                dst[p + 1] = g as u8;
                dst[p + b_off] = b as u8;
                dst[p + 3] = alpha[i];
            }
            dst.into_boxed_slice()
        }
        RawVideoFormat::Ayuv => (0..n)
            .flat_map(|i| {
                [
                    alpha[i],
                    luma_depth.get(y[i]) as u8,
                    chroma_depth.get(u[i]) as u8,
                    chroma_depth.get(v[i]) as u8,
                ]
            })
            .collect(),
        RawVideoFormat::Gray8 => y.iter().map(|&luma| luma_depth.get(luma) as u8).collect(),
        RawVideoFormat::Nv12 | RawVideoFormat::P010 => {
            let (cw, ch) = chroma_420_size(w, h);
            let semi_planar = SemiPlanar::of(to);
            let mut dst = vec![0u8; (n + 2 * cw * ch) * semi_planar.bytes_per_sample];
            for (i, &luma) in y.iter().enumerate() {
                semi_planar.write(&mut dst, i, luma_depth.get(luma));
            }
            for cy in 0..ch {
                for cx in 0..cw {
                    let (su, sv) = avg_chroma(u, v, w, h, cx, cy, 1, 1);
                    let ci = cy * cw + cx;
                    semi_planar.write(&mut dst, n + 2 * ci, chroma_depth.get(su));
                    semi_planar.write(&mut dst, n + 2 * ci + 1, chroma_depth.get(sv));
                }
            }
            dst.into_boxed_slice()
        }
        RawVideoFormat::Yuyv => {
            let stride = row_bytes(to, w);
            let mut dst = vec![0u8; stride * h];
            for row in 0..h {
                for cx in 0..stride / YUYV_GROUP_BYTES {
                    let (su, sv) = avg_chroma(u, v, w, h, cx, row, 1, 0);
                    let left = row * w + 2 * cx;
                    // an odd width's last group repeats the edge luma
                    let right = (left + 1).min(row * w + w - 1);
                    let group = row * stride + cx * YUYV_GROUP_BYTES;
                    dst[group] = luma_depth.get(y[left]) as u8;
                    dst[group + 1] = chroma_depth.get(su) as u8;
                    dst[group + 2] = luma_depth.get(y[right]) as u8;
                    dst[group + 3] = chroma_depth.get(sv) as u8;
                }
            }
            dst.into_boxed_slice()
        }
        // The fully-planar family: downsample chroma to the target subsampling
        // (averaging each block), scale to the target depth, write LE u16 if > 8.
        f => {
            let bps = f.bytes_per_sample();
            let (hs, vs) = f.chroma_shift().expect("planar format");
            let planes = planar_planes(f, w, h);
            let mut dst = vec![0u8; frame_byte_size(f, w as u32, h as u32)];
            let mut wr = |off: usize, idx: usize, val: i32| {
                if bps == 2 {
                    let b = (val as u16).to_le_bytes();
                    dst[off + idx * 2] = b[0];
                    dst[off + idx * 2 + 1] = b[1];
                } else {
                    dst[off + idx] = val as u8;
                }
            };
            for (i, &val) in y.iter().enumerate() {
                wr(planes[0].0, i, luma_depth.get(val));
            }
            let (_, cw, chh) = planes[1];
            for cy in 0..chh {
                for cx in 0..cw {
                    let (su, sv) = avg_chroma(u, v, w, h, cx, cy, hs, vs);
                    let ci = cy * cw + cx;
                    wr(planes[1].0, ci, chroma_depth.get(su));
                    wr(planes[2].0, ci, chroma_depth.get(sv));
                }
            }
            if let Some(plane) = f.alpha_plane() {
                let (offset, _, _) = tight_plane(f, plane, w, h).expect("frame size fits");
                if bps == 1 {
                    dst[offset..offset + n].copy_from_slice(alpha);
                } else {
                    let (samples, _) = dst[offset..offset + n * 2].as_chunks_mut::<2>();
                    for (sample, &value) in samples.iter_mut().zip(alpha) {
                        *sample = widen_alpha(value, f.bit_depth()).to_le_bytes();
                    }
                }
            }
            dst.into_boxed_slice()
        }
    }
}

// NV12 or P010: P010 keeps each 10-bit sample in the top bits of a 16-bit word
#[derive(Clone, Copy)]
struct SemiPlanar {
    bytes_per_sample: usize,
    padding_bits: u32,
}

impl SemiPlanar {
    fn of(format: RawVideoFormat) -> Self {
        let bytes_per_sample = format.bytes_per_sample();
        Self {
            bytes_per_sample,
            padding_bits: (bytes_per_sample * 8) as u32 - u32::from(format.bit_depth()),
        }
    }

    fn read(self, src: &[u8], index: usize) -> i32 {
        if self.bytes_per_sample == 1 {
            return src[index] as i32;
        }
        let at = index * 2;
        (u16::from_le_bytes([src[at], src[at + 1]]) >> self.padding_bits) as i32
    }

    fn write(self, dst: &mut [u8], index: usize, value: i32) {
        if self.bytes_per_sample == 1 {
            dst[index] = value as u8;
            return;
        }
        let at = index * 2;
        dst[at..at + 2].copy_from_slice(&((value as u16) << self.padding_bits).to_le_bytes());
    }
}

/// Average the `2^hs x 2^vs` block of full-resolution `w x h` chroma at chroma
/// cell `(cx, cy)` (the box filter for chroma downsampling). A block hanging off
/// an odd right or bottom edge averages only the pixels inside the picture. For
/// 4:4:4 (`hs = vs = 0`) this is the single co-located sample.
#[allow(clippy::too_many_arguments)]
fn avg_chroma(
    u: &[i32],
    v: &[i32],
    w: usize,
    h: usize,
    cx: usize,
    cy: usize,
    hs: u32,
    vs: u32,
) -> (i32, i32) {
    let (bw, bh) = (1usize << hs, 1usize << vs);
    let rows = cy * bh..((cy + 1) * bh).min(h);
    let columns = cx * bw..((cx + 1) * bw).min(w);
    let (mut su, mut sv) = (0i32, 0i32);
    for row in rows.clone() {
        for column in columns.clone() {
            let i = row * w + column;
            su += u[i];
            sv += v[i];
        }
    }
    let count = (rows.len() * columns.len()) as i32;
    ((su + count / 2) / count, (sv + count / 2) / count)
}

/// Bytes in one YUYV Y0 U Y1 V group.
const YUYV_GROUP_BYTES: usize = 4;

/// `(luma, U, V)` of pixel `(row, col)` in a YUYV frame whose rows are `stride`
/// bytes apart: the group's left or right luma and the chroma pair the group
/// shares.
fn yuyv_sample(src: &[u8], stride: usize, row: usize, col: usize) -> (u8, u8, u8) {
    let group = row * stride + (col / 2) * YUYV_GROUP_BYTES;
    (src[group + 2 * (col % 2)], src[group + 1], src[group + 3])
}

/// Packed YUYV (4:2:2) -> 4:2:0 YUV through the heap-free converter the MCU
/// pipeline runs. `interleaved` selects NV12 (true) vs I420 (false) chroma
/// layout. `src` is validated to hold the frame.
fn yuyv_to_yuv420(src: &[u8], w: usize, h: usize, interleaved: bool) -> Box<[u8]> {
    let format = match interleaved {
        true => RawVideoFormat::Nv12,
        false => RawVideoFormat::I420,
    };
    let mut dst = vec![0u8; frame_byte_size(format, w as u32, h as u32)].into_boxed_slice();
    g2g_mcu::videoconvert::yuyv_to_yuv420(src, w, h, interleaved, &mut dst)
        .expect("a validated YUYV frame converts");
    dst
}

/// Packed YUYV (4:2:2) -> packed 4-byte RGB(A) through `matrix`. Each
/// macropixel's two Y samples share its U/V; alpha is opaque. `r_off`/`b_off`
/// pick the channel order (RGBA: 0/2, BGRA: 2/0).
fn yuyv_to_rgb(
    src: &[u8],
    w: usize,
    h: usize,
    r_off: usize,
    b_off: usize,
    matrix: &YuvRgbMatrix,
) -> Box<[u8]> {
    let stride = row_bytes(RawVideoFormat::Yuyv, w);
    let mut dst = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let (luma, u, v) = yuyv_sample(src, stride, y, x);
            let (r, g, b) = matrix.yuv_to_rgb(luma as i32, u as i32, v as i32);
            let p = (y * w + x) * 4;
            dst[p + r_off] = r as u8;
            dst[p + 1] = g as u8;
            dst[p + b_off] = b as u8;
            dst[p + 3] = 255;
        }
    }
    dst.into_boxed_slice()
}

// UYVY <-> YUYV
fn swap_byte_pairs(src: &[u8]) -> Box<[u8]> {
    let mut dst = Vec::from(src);
    for pair in dst.as_chunks_mut::<2>().0 {
        pair.swap(0, 1);
    }
    dst.into_boxed_slice()
}

const TEN_BIT_SAMPLE_BITS: usize = 10;
const TEN_BIT_SAMPLE_MAX: u16 = (1 << TEN_BIT_SAMPLE_BITS) - 1;

// a v210 row is the sample stream U0 Y0 V0 Y1 U1 Y2 V1 Y3 ..., three to each 32-bit word
const V210_SAMPLES_PER_WORD: usize = 3;
const V210_WORD_BYTES: usize = 4;

// where sample `column` of I422 plane `plane` (Y, U or V) sits in a v210 row
fn v210_position(plane: usize, column: usize) -> usize {
    match plane {
        0 => 2 * column + 1,
        1 => 4 * column,
        _ => 4 * column + 2,
    }
}

fn v210_word_at(position: usize) -> (usize, usize) {
    (
        position / V210_SAMPLES_PER_WORD * V210_WORD_BYTES,
        position % V210_SAMPLES_PER_WORD * TEN_BIT_SAMPLE_BITS,
    )
}

fn read_v210_sample(row: &[u8], position: usize) -> u16 {
    let (at, shift) = v210_word_at(position);
    let word = u32::from_le_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]]);
    (word >> shift) as u16 & TEN_BIT_SAMPLE_MAX
}

// `row` starts zeroed, so samples OR into their word
fn write_v210_sample(row: &mut [u8], position: usize, value: u16) {
    let (at, shift) = v210_word_at(position);
    let mut word = u32::from_le_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]]);
    word |= u32::from(value.min(TEN_BIT_SAMPLE_MAX)) << shift;
    row[at..at + V210_WORD_BYTES].copy_from_slice(&word.to_le_bytes());
}

fn v210_to_i422p10(src: &[u8], w: usize, h: usize) -> Box<[u8]> {
    let format = RawVideoFormat::I422p10;
    let planes = planar_planes(format, w, h);
    let mut dst = vec![0u8; frame_byte_size(format, w as u32, h as u32)];
    let rows = src.chunks_exact(row_bytes(RawVideoFormat::V210, w)).take(h);
    for (y, row) in rows.enumerate() {
        for (plane, &(offset, samples, _)) in planes.iter().enumerate() {
            for column in 0..samples {
                let at = offset + (y * samples + column) * 2;
                let value = read_v210_sample(row, v210_position(plane, column));
                dst[at..at + 2].copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    dst.into_boxed_slice()
}

// the samples past an odd width's last pixel and the row padding stay zero, as GStreamer writes them
fn i422p10_to_v210(src: &[u8], w: usize, h: usize) -> Box<[u8]> {
    let stride = row_bytes(RawVideoFormat::V210, w);
    let planes = planar_planes(RawVideoFormat::I422p10, w, h);
    let mut dst = vec![0u8; stride * h];
    for (y, row) in dst.chunks_exact_mut(stride).enumerate() {
        for (plane, &(offset, samples, _)) in planes.iter().enumerate() {
            for column in 0..samples {
                let at = offset + (y * samples + column) * 2;
                let value = u16::from_le_bytes([src[at], src[at + 1]]);
                write_v210_sample(row, v210_position(plane, column), value);
            }
        }
    }
    dst.into_boxed_slice()
}

// the planes of a GBR_10LE frame holding red, green and blue, which it stores G, B, R
const GBR_RGB_PLANES: [usize; 3] = [2, 0, 1];
// where red, green and blue sit in an r210 word
const R210_RGB_SHIFTS: [usize; 3] = [20, 10, 0];

fn gbr10_rgb_offsets(w: usize, h: usize) -> [usize; 3] {
    GBR_RGB_PLANES.map(|plane| {
        let (offset, _, _) =
            tight_plane(RawVideoFormat::Gbr10Le, plane, w, h).expect("frame size fits");
        offset
    })
}

fn read_gbr10_sample(src: &[u8], plane_offset: usize, pixel: usize) -> u16 {
    let at = plane_offset + pixel * 2;
    u16::from_le_bytes([src[at], src[at + 1]])
}

fn write_gbr10_sample(dst: &mut [u8], plane_offset: usize, pixel: usize, value: u16) {
    let at = plane_offset + pixel * 2;
    dst[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn r210_to_gbr10(src: &[u8], w: usize, h: usize) -> Box<[u8]> {
    let offsets = gbr10_rgb_offsets(w, h);
    let mut dst = vec![0u8; frame_byte_size(RawVideoFormat::Gbr10Le, w as u32, h as u32)];
    for (pixel, bytes) in src[..w * h * 4].as_chunks::<4>().0.iter().enumerate() {
        let word = u32::from_be_bytes(*bytes);
        for (offset, shift) in offsets.into_iter().zip(R210_RGB_SHIFTS) {
            let value = (word >> shift) as u16 & TEN_BIT_SAMPLE_MAX;
            write_gbr10_sample(&mut dst, offset, pixel, value);
        }
    }
    dst.into_boxed_slice()
}

fn gbr10_to_r210(src: &[u8], w: usize, h: usize) -> Box<[u8]> {
    let offsets = gbr10_rgb_offsets(w, h);
    let mut dst = Vec::with_capacity(w * h * 4);
    for pixel in 0..w * h {
        let word = offsets
            .into_iter()
            .zip(R210_RGB_SHIFTS)
            .fold(0u32, |word, (offset, shift)| {
                let value = read_gbr10_sample(src, offset, pixel).min(TEN_BIT_SAMPLE_MAX);
                word | u32::from(value) << shift
            });
        dst.extend_from_slice(&word.to_be_bytes());
    }
    dst.into_boxed_slice()
}

// byte offsets of red, green and blue in a packed RGBA or BGRA pixel
fn rgba_channel_offsets(format: RawVideoFormat) -> [usize; 3] {
    let (r_off, b_off) = crate::pixel::rgba_rb_offsets(format);
    [r_off, 1, b_off]
}

fn gbr10_to_rgba(
    src: &[u8],
    to: RawVideoFormat,
    w: usize,
    h: usize,
    depth: &mut DepthTable,
) -> Box<[u8]> {
    depth.set(TEN_BIT_SAMPLE_BITS as u8, 8, DepthScale::Stretch);
    let offsets = gbr10_rgb_offsets(w, h);
    let channels = rgba_channel_offsets(to);
    let mut dst = vec![u8::MAX; w * h * 4];
    for (pixel, rgba) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        for (offset, channel) in offsets.into_iter().zip(channels) {
            let value = read_gbr10_sample(src, offset, pixel);
            rgba[channel] = depth.get(i32::from(value)) as u8;
        }
    }
    dst.into_boxed_slice()
}

fn rgba_to_gbr10(
    src: &[u8],
    from: RawVideoFormat,
    w: usize,
    h: usize,
    depth: &mut DepthTable,
) -> Box<[u8]> {
    depth.set(8, TEN_BIT_SAMPLE_BITS as u8, DepthScale::Stretch);
    let offsets = gbr10_rgb_offsets(w, h);
    let channels = rgba_channel_offsets(from);
    let mut dst = vec![0u8; frame_byte_size(RawVideoFormat::Gbr10Le, w as u32, h as u32)];
    for (pixel, rgba) in src[..w * h * 4].as_chunks::<4>().0.iter().enumerate() {
        for (offset, channel) in offsets.into_iter().zip(channels) {
            let value = depth.get(i32::from(rgba[channel])) as u16;
            write_gbr10_sample(&mut dst, offset, pixel, value);
        }
    }
    dst.into_boxed_slice()
}

/// RGBA<->BGRA: swap the R and B channels. `src_stride` is the input's row
/// pitch, `w * 4` unless a `PlaneLayout` declared padded rows.
fn swizzle_rb(src: &[u8], w: usize, h: usize, src_stride: usize) -> Box<[u8]> {
    let mut dst = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        let row = y * src_stride;
        dst.extend_from_slice(&src[row..row + w * 4]);
    }
    for px in dst.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
    dst.into_boxed_slice()
}

// byte offsets of red, green, blue and, where it carries one, alpha in one pixel of a packed RGB format
#[derive(Clone, Copy)]
struct PackedRgbLayout {
    pixel_bytes: usize,
    red: usize,
    green: usize,
    blue: usize,
    alpha: Option<usize>,
}

const RGBA_LAYOUT: PackedRgbLayout = PackedRgbLayout {
    pixel_bytes: 4,
    red: 0,
    green: 1,
    blue: 2,
    alpha: Some(3),
};
const BGRA_LAYOUT: PackedRgbLayout = PackedRgbLayout {
    pixel_bytes: 4,
    red: 2,
    green: 1,
    blue: 0,
    alpha: Some(3),
};

// the packed RGB formats other than RGBA and BGRA, none for those two and every other format
fn packed_rgb_layout(format: RawVideoFormat) -> Option<PackedRgbLayout> {
    let layout = |pixel_bytes, red, green, blue, alpha| PackedRgbLayout {
        pixel_bytes,
        red,
        green,
        blue,
        alpha,
    };
    match format {
        RawVideoFormat::Rgb8 => Some(layout(3, 0, 1, 2, None)),
        RawVideoFormat::Bgr8 => Some(layout(3, 2, 1, 0, None)),
        RawVideoFormat::Bgrx8 => Some(layout(4, 2, 1, 0, None)),
        RawVideoFormat::Argb8 => Some(layout(4, 1, 2, 3, Some(0))),
        _ => None,
    }
}

// a format with no alpha unpacks opaque
fn unpack_to_rgba(
    src: &[u8],
    from: RawVideoFormat,
    w: usize,
    h: usize,
    src_stride: usize,
) -> Box<[u8]> {
    let layout = packed_rgb_layout(from).expect("a packed RGB format");
    let mut dst = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        let row = &src[y * src_stride..y * src_stride + w * layout.pixel_bytes];
        for pixel in row.chunks_exact(layout.pixel_bytes) {
            let alpha = layout.alpha.map_or(u8::MAX, |at| pixel[at]);
            dst.extend_from_slice(&[
                pixel[layout.red],
                pixel[layout.green],
                pixel[layout.blue],
                alpha,
            ]);
        }
    }
    dst.into_boxed_slice()
}

// the byte a BGRx pixel does not use is written opaque
fn pack_from_rgba(
    src: &[u8],
    to: RawVideoFormat,
    w: usize,
    h: usize,
    src_stride: usize,
) -> Box<[u8]> {
    let layout = packed_rgb_layout(to).expect("a packed RGB format");
    let mut dst = vec![u8::MAX; w * h * layout.pixel_bytes];
    let pixels = dst.chunks_exact_mut(layout.pixel_bytes);
    let rgba = (0..h).flat_map(|y| {
        src[y * src_stride..y * src_stride + w * 4]
            .as_chunks::<4>()
            .0
    });
    for (pixel, [red, green, blue, alpha]) in pixels.zip(rgba) {
        pixel[layout.red] = *red;
        pixel[layout.green] = *green;
        pixel[layout.blue] = *blue;
        if let Some(at) = layout.alpha {
            pixel[at] = *alpha;
        }
    }
    dst.into_boxed_slice()
}

/// NV12 -> I420: split the interleaved UV plane into separate U and V.
fn nv12_to_i420(src: &[u8], w: usize, h: usize) -> Box<[u8]> {
    let luma = w * h;
    let (cw, ch) = chroma_420_size(w, h);
    let chroma = cw * ch;
    let mut dst = vec![0u8; luma + 2 * chroma];
    dst[..luma].copy_from_slice(&src[..luma]);
    crate::pixel::deinterleave_chroma(&src[luma..][..2 * chroma], &mut dst[luma..], false);
    dst.into_boxed_slice()
}

/// I420 -> NV12: interleave the U and V planes.
fn i420_to_nv12(src: &[u8], w: usize, h: usize) -> Box<[u8]> {
    let luma = w * h;
    let (cw, ch) = chroma_420_size(w, h);
    let chroma = cw * ch;
    let mut dst = vec![0u8; luma + 2 * chroma];
    dst[..luma].copy_from_slice(&src[..luma]);
    for i in 0..chroma {
        dst[luma + 2 * i] = src[luma + i];
        dst[luma + 2 * i + 1] = src[luma + chroma + i];
    }
    dst.into_boxed_slice()
}

/// Packed 4-byte RGB(A) -> 4:2:0 YUV through `matrix`. `r_off`/`b_off` select
/// the source channel order (RGBA: 0/2, BGRA: 2/0); `interleaved` picks NV12
/// (true) vs I420 (false) chroma layout. Chroma is the average of each 2x2
/// block, of the part of it inside the picture at an odd right or bottom edge.
#[allow(clippy::too_many_arguments)]
fn rgb_to_yuv420(
    src: &[u8],
    w: usize,
    h: usize,
    r_off: usize,
    b_off: usize,
    interleaved: bool,
    src_stride: usize,
    matrix: &YuvRgbMatrix,
) -> Box<[u8]> {
    let luma = w * h;
    let (cw, ch) = chroma_420_size(w, h);
    let mut dst = vec![0u8; luma + 2 * cw * ch];
    for y in 0..h {
        for x in 0..w {
            let p = y * src_stride + x * 4;
            let (r, g, b) = (
                src[p + r_off] as i32,
                src[p + 1] as i32,
                src[p + b_off] as i32,
            );
            dst[y * w + x] = matrix.rgb_to_luma(r, g, b) as u8;
        }
    }
    for cy in 0..ch {
        let rows = cy * 2..(cy * 2 + 2).min(h);
        for cx in 0..cw {
            let columns = cx * 2..(cx * 2 + 2).min(w);
            // average the block's RGB before the chroma transform.
            let (mut r, mut g, mut b) = (0i32, 0i32, 0i32);
            for row in rows.clone() {
                for column in columns.clone() {
                    let p = row * src_stride + column * 4;
                    r += src[p + r_off] as i32;
                    g += src[p + 1] as i32;
                    b += src[p + b_off] as i32;
                }
            }
            let count = (rows.len() * columns.len()) as i32;
            let (_, u, v) = matrix.rgb_to_yuv(r / count, g / count, b / count);
            let (u_at, v_at) = chroma_420_offsets(luma, cw * ch, cy * cw + cx, interleaved);
            dst[u_at] = u as u8;
            dst[v_at] = v as u8;
        }
    }
    dst.into_boxed_slice()
}

// one row of pixels, each chroma pair shared by two neighbouring luma samples
fn write_rgb_row(
    dst_row: &mut [u8],
    luma_row: &[u8],
    chroma: impl Iterator<Item = (u8, u8)>,
    layout: PackedRgbLayout,
    matrix: &YuvRgbMatrix,
) {
    let pixels = dst_row.chunks_exact_mut(layout.pixel_bytes).zip(luma_row);
    for ((pixel, &luma), (u, v)) in pixels.zip(chroma.flat_map(|uv| [uv, uv])) {
        let (r, g, b) = matrix.yuv_to_rgb(i32::from(luma), i32::from(u), i32::from(v));
        pixel[layout.red] = r as u8;
        pixel[layout.green] = g as u8;
        pixel[layout.blue] = b as u8;
    }
}

/// 4:2:0 YUV -> packed RGB in `layout` through `matrix`. Alpha and any unused
/// byte are set opaque. `interleaved` selects NV12 vs I420 chroma layout.
fn yuv420_to_rgb(
    src: &[u8],
    (w, h): (usize, usize),
    interleaved: bool,
    layout: PackedRgbLayout,
    matrix: &YuvRgbMatrix,
) -> Box<[u8]> {
    let mut dst = vec![u8::MAX; w * h * layout.pixel_bytes];
    let (cw, ch) = chroma_420_size(w, h);
    let (luma_plane, chroma_planes) = src.split_at(w * h);
    let (u_plane, v_plane) = chroma_planes.split_at(cw * ch);
    let rows = dst
        .chunks_exact_mut(w * layout.pixel_bytes)
        .zip(luma_plane.chunks_exact(w));
    for (y, (dst_row, luma_row)) in rows.enumerate() {
        let chroma_row = y / 2 * cw;
        if interleaved {
            let pairs = chroma_planes[2 * chroma_row..][..2 * cw].as_chunks::<2>().0;
            let chroma = pairs.iter().map(|&[u, v]| (u, v));
            write_rgb_row(dst_row, luma_row, chroma, layout, matrix);
        } else {
            let u_row = &u_plane[chroma_row..][..cw];
            let v_row = &v_plane[chroma_row..][..cw];
            let chroma = u_row.iter().copied().zip(v_row.iter().copied());
            write_rgb_row(dst_row, luma_row, chroma, layout, matrix);
        }
    }
    dst.into_boxed_slice()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::tests::GEOMETRIES;
    use g2g_core::PassthroughFields;

    fn rgba_caps(w: u32, h: u32) -> Caps {
        raw_caps(RawVideoFormat::Rgba8, w, h)
    }

    fn raw_caps(format: RawVideoFormat, w: u32, h: u32) -> Caps {
        Caps::RawVideo {
            format,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    #[test]
    fn format_property_round_trips_every_convertible_format() {
        for format in FORMATS {
            let mut convert = VideoConvert::auto();
            convert
                .set_property("format", PropValue::Str(format.gst_name().into()))
                .unwrap_or_else(|_| panic!("{format:?} rejected"));
            assert_eq!(
                convert.get_property("format"),
                Some(PropValue::Str(format.gst_name().into()))
            );
        }
        let mut convert = VideoConvert::auto();
        assert!(convert
            .set_property("format", PropValue::Str("yuyv".into()))
            .is_ok());
        assert_eq!(convert.target(), Some(RawVideoFormat::Yuyv));
    }

    #[test]
    fn derived_output_maps_any_supported_raw_to_target() {
        let conv = VideoConvert::new(RawVideoFormat::Nv12);
        let CapsConstraint::DerivedFields(t) = conv.caps_constraint_as_transform() else {
            panic!("expected DerivedFields");
        };
        assert_eq!(
            t.passthrough(),
            PassthroughFields::NONE
                .with_width()
                .with_height()
                .with_framerate()
        );
        let f = |c: &Caps| t.derive(c);
        let out = f(&rgba_caps(64, 48));
        assert_eq!(
            out.alternatives(),
            &[Caps::RawVideo {
                format: RawVideoFormat::Nv12,
                width: Dim::Fixed(64),
                height: Dim::Fixed(48),
                framerate: Rate::Any,
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }]
        );
        // compressed input is not convertible
        let h264 = Caps::CompressedVideo {
            codec: g2g_core::VideoCodec::H264,
            width: Dim::Fixed(64),
            height: Dim::Fixed(48),
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        assert!(f(&h264).is_empty());
    }

    // BT.601 integer rounding only
    const ROUND_TRIP_TOLERANCE: i32 = 4;

    #[test]
    fn planar_yuv_to_nv12_and_i420_matches_the_hub() {
        let planar = g2g_core::caps::ALL_RAW_VIDEO_FORMATS
            .iter()
            .copied()
            .filter(|format| format.is_planar_yuv());
        for from in planar {
            for to in [RawVideoFormat::Nv12, RawVideoFormat::I420] {
                for (w, h) in GEOMETRIES {
                    if from == to {
                        continue;
                    }
                    let src: Vec<u8> = (0..frame_byte_size(from, w, h))
                        .map(|index| (index * 37 + 11) as u8)
                        .collect();
                    let (w, h) = (w as usize, h as usize);
                    let matrix = YuvRgbMatrix::new(Colorimetry::UNKNOWN);
                    let hub =
                        convert_via_hub(&src, from, to, w, h, &matrix, &mut HubScratch::default());
                    let direct = convert(&src, from, to, w, h, Colorimetry::UNKNOWN);
                    assert_eq!(direct, hub, "{from:?} -> {to:?} {w}x{h}");
                }
            }
        }
    }

    #[test]
    fn yuv420_converts_to_each_packed_rgb_format_as_through_rgba() {
        let packed = g2g_core::caps::ALL_RAW_VIDEO_FORMATS
            .iter()
            .copied()
            .filter(|&format| packed_rgb_layout(format).is_some());
        for to in packed {
            for from in [RawVideoFormat::Nv12, RawVideoFormat::I420] {
                for (w, h) in GEOMETRIES {
                    let src: Vec<u8> = (0..frame_byte_size(from, w, h))
                        .map(|index| (index * 37 + 11) as u8)
                        .collect();
                    let (w, h) = (w as usize, h as usize);
                    let matrix = YuvRgbMatrix::new(Colorimetry::UNKNOWN);
                    let interleaved = from == RawVideoFormat::Nv12;
                    let rgba = yuv420_to_rgb(&src, (w, h), interleaved, RGBA_LAYOUT, &matrix);
                    let through_rgba = pack_from_rgba(&rgba, to, w, h, w * 4);
                    let direct = convert(&src, from, to, w, h, Colorimetry::UNKNOWN);
                    assert_eq!(direct, through_rgba, "{from:?} -> {to:?} {w}x{h}");
                }
            }
        }
    }

    #[test]
    fn subsampled_targets_accept_odd_dims() {
        for target in [RawVideoFormat::Nv12, RawVideoFormat::I420] {
            for (w, h) in GEOMETRIES {
                let mut conv = VideoConvert::new(target);
                assert!(
                    conv.configure_pipeline(&rgba_caps(w, h)).is_ok(),
                    "{target:?} {w}x{h}"
                );
                let mut auto = VideoConvert::auto();
                auto.configure_pipeline(&rgba_caps(w, h)).unwrap();
                assert!(
                    auto.configure_output(&raw_caps(target, w, h)).is_ok(),
                    "{target:?} {w}x{h}"
                );
            }
        }
    }

    #[test]
    fn an_odd_edge_chroma_sample_averages_only_the_edge_pixels() {
        const EDGE: [u8; 4] = [255, 0, 0, 255];
        const INSIDE: [u8; 4] = [128, 128, 128, 255];
        let (w, h) = (3, 3);
        let src: Vec<u8> = (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| {
                    if x == w - 1 || y == h - 1 {
                        EDGE
                    } else {
                        INSIDE
                    }
                })
            })
            .collect();
        let matrix = YuvRgbMatrix::new(Colorimetry::UNKNOWN);
        let (_, edge_u, edge_v) = matrix.rgb_to_yuv(EDGE[0] as i32, EDGE[1] as i32, EDGE[2] as i32);
        let nv12 = rgb_to_yuv420(&src, w, h, 0, 2, true, w * 4, &matrix);
        let (cw, ch) = chroma_420_size(w, h);
        assert_eq!(nv12.len(), w * h + 2 * cw * ch);
        // every chroma cell but the top-left one covers only edge pixels
        for (cx, cy) in [(1, 0), (0, 1), (1, 1)] {
            let (u_at, v_at) = chroma_420_offsets(w * h, cw * ch, cy * cw + cx, true);
            assert_eq!(
                (nv12[u_at] as i32, nv12[v_at] as i32),
                (edge_u, edge_v),
                "chroma cell ({cx}, {cy})"
            );
        }
    }

    #[test]
    fn odd_size_frames_round_trip_through_every_subsampled_format() {
        // one colour per 2x2 block, so subsampling loses nothing
        const RED_STEP: usize = 13;
        const GREEN_STEP: usize = 90;
        const BLUE: u8 = 200;
        let block_colour = |x: usize, y: usize| {
            [
                (x / 2 * RED_STEP) as u8,
                (y / 2 * GREEN_STEP) as u8,
                BLUE,
                u8::MAX,
            ]
        };
        for (w, h) in GEOMETRIES {
            let (w, h) = (w as usize, h as usize);
            let rgba: Vec<u8> = (0..h)
                .flat_map(|y| (0..w).flat_map(move |x| block_colour(x, y)))
                .collect();
            for format in [
                RawVideoFormat::Nv12,
                RawVideoFormat::I420,
                RawVideoFormat::Yuyv,
                RawVideoFormat::I420p10,
                RawVideoFormat::I422,
            ] {
                let yuv = convert(
                    &rgba,
                    RawVideoFormat::Rgba8,
                    format,
                    w,
                    h,
                    Colorimetry::UNKNOWN,
                );
                assert_eq!(
                    yuv.len(),
                    frame_byte_size(format, w as u32, h as u32),
                    "{format:?} {w}x{h}"
                );
                let back = convert(
                    &yuv,
                    format,
                    RawVideoFormat::Rgba8,
                    w,
                    h,
                    Colorimetry::UNKNOWN,
                );
                for (index, (got, want)) in back.iter().zip(&rgba).enumerate() {
                    assert!(
                        (*got as i32 - *want as i32).abs() <= ROUND_TRIP_TOLERANCE,
                        "{format:?} {w}x{h} byte {index}: {got} vs {want}"
                    );
                }
            }
            let nv12 = convert(
                &rgba,
                RawVideoFormat::Rgba8,
                RawVideoFormat::Nv12,
                w,
                h,
                Colorimetry::UNKNOWN,
            );
            let i420 = convert(
                &nv12,
                RawVideoFormat::Nv12,
                RawVideoFormat::I420,
                w,
                h,
                Colorimetry::UNKNOWN,
            );
            let back = convert(
                &i420,
                RawVideoFormat::I420,
                RawVideoFormat::Nv12,
                w,
                h,
                Colorimetry::UNKNOWN,
            );
            assert_eq!(back, nv12, "NV12 -> I420 -> NV12 {w}x{h}");
        }
    }

    #[test]
    fn swizzle_swaps_r_and_b() {
        let src = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let out = swizzle_rb(&src, 2, 1, 8);
        assert_eq!(&out[..], &[3, 2, 1, 4, 7, 6, 5, 8]);
    }

    #[test]
    fn packed_rgb_layouts_place_each_channel_and_convert_back() {
        const RED: u8 = 10;
        const GREEN: u8 = 20;
        const BLUE: u8 = 30;
        const ALPHA: u8 = 40;
        const OPAQUE: u8 = u8::MAX;
        let rgba = [RED, GREEN, BLUE, ALPHA];
        for (format, pixel, alpha_back) in [
            (RawVideoFormat::Bgr8, alloc::vec![BLUE, GREEN, RED], OPAQUE),
            (
                RawVideoFormat::Bgrx8,
                alloc::vec![BLUE, GREEN, RED, OPAQUE],
                OPAQUE,
            ),
            (
                RawVideoFormat::Argb8,
                alloc::vec![ALPHA, RED, GREEN, BLUE],
                ALPHA,
            ),
        ] {
            let packed = convert(
                &rgba,
                RawVideoFormat::Rgba8,
                format,
                1,
                1,
                Colorimetry::UNKNOWN,
            );
            assert_eq!(&packed[..], &pixel[..], "{format:?}");
            let back = convert(
                &packed,
                format,
                RawVideoFormat::Rgba8,
                1,
                1,
                Colorimetry::UNKNOWN,
            );
            assert_eq!(&back[..], &[RED, GREEN, BLUE, alpha_back], "{format:?}");
            let swapped = convert(
                &packed,
                format,
                RawVideoFormat::Bgra8,
                1,
                1,
                Colorimetry::UNKNOWN,
            );
            assert_eq!(&swapped[..], &[BLUE, GREEN, RED, alpha_back], "{format:?}");
        }
    }

    #[test]
    fn gray_converts_through_i420_unchanged_with_neutral_chroma() {
        for (w, h) in GEOMETRIES {
            let (w, h) = (w as usize, h as usize);
            let gray: Vec<u8> = (0..w * h).map(|index| (index * 7) as u8).collect();
            let i420 = convert(
                &gray,
                RawVideoFormat::Gray8,
                RawVideoFormat::I420,
                w,
                h,
                Colorimetry::UNKNOWN,
            );
            assert_eq!(&i420[..w * h], &gray[..], "luma {w}x{h}");
            assert!(
                i420[w * h..]
                    .iter()
                    .all(|&chroma| i32::from(chroma) == NEUTRAL_CHROMA_8),
                "chroma {w}x{h}"
            );
            let back = convert(
                &i420,
                RawVideoFormat::I420,
                RawVideoFormat::Gray8,
                w,
                h,
                Colorimetry::UNKNOWN,
            );
            assert_eq!(&back[..], &gray[..], "{w}x{h}");
        }
    }

    #[test]
    fn nv12_i420_repack_round_trips_losslessly() {
        // 2x2: 4 luma bytes + 1 U + 1 V
        let nv12 = [10u8, 20, 30, 40, 100, 200];
        let i420 = nv12_to_i420(&nv12, 2, 2);
        assert_eq!(&i420[..], &[10, 20, 30, 40, 100, 200]);
        let back = i420_to_nv12(&i420, 2, 2);
        assert_eq!(&back[..], &nv12[..]);
        // a chroma layout where U != V proves the deinterleave
        let nv12b = [0u8, 0, 0, 0, 7, 9];
        let i420b = nv12_to_i420(&nv12b, 2, 2);
        assert_eq!(&i420b[4..], &[7, 9], "U plane then V plane");
    }

    #[test]
    fn p010_i420p10_repack_round_trips_losslessly() {
        let words = |samples: &[u16]| -> Vec<u8> {
            samples
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect()
        };
        // 2x2: 10-bit luma 1, 2, 1022, 1023, then the interleaved U 5, V 900 pair
        let p010 = words(&[1 << 6, 2 << 6, 1022 << 6, 1023 << 6, 5 << 6, 900 << 6]);
        let i420p10 = convert(
            &p010,
            RawVideoFormat::P010,
            RawVideoFormat::I420p10,
            2,
            2,
            Colorimetry::UNKNOWN,
        );
        assert_eq!(&i420p10[..], &words(&[1, 2, 1022, 1023, 5, 900])[..]);
        let back = convert(
            &i420p10,
            RawVideoFormat::I420p10,
            RawVideoFormat::P010,
            2,
            2,
            Colorimetry::UNKNOWN,
        );
        assert_eq!(&back[..], &p010[..]);
    }

    #[test]
    fn p010_nv12_rescale_shifts_every_sample() {
        let words = |samples: &[u16]| -> Vec<u8> {
            samples
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect()
        };
        // 2x2: 10-bit luma 0, 2, 512, 1023, then the interleaved U 4, V 1020 pair
        let ten_bit = [0u16, 2, 512, 1023, 4, 1020];
        let p010 = words(&ten_bit.map(|sample| sample << 6));
        let nv12 = convert(
            &p010,
            RawVideoFormat::P010,
            RawVideoFormat::Nv12,
            2,
            2,
            Colorimetry::UNKNOWN,
        );
        let expected = [0u8, 1, 128, 255, 1, 255];
        assert_eq!(&nv12[..], &expected[..]);
        let back = convert(
            &nv12,
            RawVideoFormat::Nv12,
            RawVideoFormat::P010,
            2,
            2,
            Colorimetry::UNKNOWN,
        );
        let widened = [0u16, 4, 512, 1020, 4, 1020].map(|sample| sample << 6);
        assert_eq!(&back[..], &words(&widened)[..]);
    }

    #[test]
    fn stray_high_bits_in_a_ten_bit_word_clamp_instead_of_panicking() {
        // 2x2 I420p10 with every sample word fully set
        let words = [u8::MAX; 2 * 6];
        let i420 = convert(
            &words,
            RawVideoFormat::I420p10,
            RawVideoFormat::I420,
            2,
            2,
            Colorimetry::UNKNOWN,
        );
        assert!(i420.iter().all(|&sample| sample == u8::MAX));
    }

    #[test]
    fn bt601_primaries_round_trip_within_tolerance() {
        let matrix = YuvRgbMatrix::new(Colorimetry::UNKNOWN);
        // uniform 2x2 blocks survive 4:2:0 subsampling, so RGBA -> NV12 ->
        // RGBA must come back close (BT.601 integer rounding only).
        for &(r, g, b) in &[
            (255u8, 255u8, 255u8),
            (0, 0, 0),
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (128, 64, 32),
        ] {
            let src: Vec<u8> = (0..4).flat_map(|_| [r, g, b, 255]).collect();
            let nv12 = rgb_to_yuv420(&src, 2, 2, 0, 2, true, 8, &matrix);
            let rgba = yuv420_to_rgb(&nv12, (2, 2), true, RGBA_LAYOUT, &matrix);
            for px in rgba.as_chunks::<4>().0 {
                assert!(
                    (px[0] as i32 - r as i32).abs() <= ROUND_TRIP_TOLERANCE
                        && (px[1] as i32 - g as i32).abs() <= ROUND_TRIP_TOLERANCE
                        && (px[2] as i32 - b as i32).abs() <= ROUND_TRIP_TOLERANCE,
                    "({r},{g},{b}) round-tripped to ({},{},{})",
                    px[0],
                    px[1],
                    px[2]
                );
                assert_eq!(px[3], 255, "alpha is opaque");
            }
        }
    }

    #[test]
    fn grey_maps_to_neutral_chroma() {
        // pure grey has no chroma: U = V = 128 exactly in BT.601.
        let src: Vec<u8> = (0..4).flat_map(|_| [128u8, 128, 128, 255]).collect();
        let nv12 = rgb_to_yuv420(
            &src,
            2,
            2,
            0,
            2,
            true,
            8,
            &YuvRgbMatrix::new(Colorimetry::UNKNOWN),
        );
        assert_eq!(&nv12[4..], &[128, 128], "neutral chroma for grey");
    }

    #[test]
    fn yuyv_unpacks_luma_and_averages_chroma_to_i420() {
        // 2x2 YUYV: one macropixel per row, [Y0, U, Y1, V].
        // row 0: Y=10,20 U=100 V=200 ; row 1: Y=30,40 U=110 V=210
        let yuyv = [10u8, 100, 20, 200, 30, 110, 40, 210];
        let i420 = yuyv_to_yuv420(&yuyv, 2, 2, false);
        // luma is a straight deinterleave; chroma is the vertical average
        // (4:2:2 -> 4:2:0), U plane then V plane.
        assert_eq!(&i420[..4], &[10, 20, 30, 40], "luma deinterleave");
        assert_eq!(i420[4], 105, "U = avg(100,110)");
        assert_eq!(i420[5], 205, "V = avg(200,210)");
        assert_eq!(i420.len(), 2 * 2 * 3 / 2);
    }

    #[test]
    // The expected lengths below are written as width * height * channels; keep
    // the unit factors (e.g. the height of 1) for legibility.
    #[allow(clippy::identity_op)]
    fn yuyv_to_rgb_is_grey_for_neutral_chroma() {
        // Y0 == Y1, U = V = 128: both unpacked pixels are the same neutral grey
        // and alpha is opaque.
        let yuyv = [128u8, 128, 128, 128];
        let rgba = yuyv_to_rgb(&yuyv, 2, 1, 0, 2, &YuvRgbMatrix::new(Colorimetry::UNKNOWN));
        assert_eq!(rgba.len(), 2 * 1 * 4);
        let (p0, p1) = (&rgba[0..4], &rgba[4..8]);
        assert_eq!(p0, p1, "equal luma -> identical pixels");
        assert_eq!(p0[0], p0[1], "grey: R == G");
        assert_eq!(p0[1], p0[2], "grey: G == B");
        assert_eq!(p0[3], 255, "alpha opaque");
    }

    #[test]
    fn twelve_bit_alpha_narrows_into_rgba_and_widens_back() {
        const ALPHA_PLANE: usize = 3;
        const RGBA_ALPHA_BYTE: usize = 3;
        let (w, h) = (2usize, 2usize);
        let format = RawVideoFormat::A444p12;
        let alpha_12_bit = [0x0FFFu16, 0x0800, 0x0010, 0];
        let mut frame = alloc::vec![0u8; frame_byte_size(format, w as u32, h as u32)];
        let (offset, _, _) = tight_plane(format, ALPHA_PLANE, w, h).expect("alpha plane");
        for (i, alpha) in alpha_12_bit.iter().enumerate() {
            frame[offset + 2 * i..offset + 2 * i + 2].copy_from_slice(&alpha.to_le_bytes());
        }
        let rgba = convert(
            &frame,
            format,
            RawVideoFormat::Rgba8,
            w,
            h,
            Colorimetry::UNKNOWN,
        );
        let narrowed: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[RGBA_ALPHA_BYTE])
            .collect();
        assert_eq!(narrowed, [255, 128, 1, 0]);
        let back = convert(
            &rgba,
            RawVideoFormat::Rgba8,
            format,
            w,
            h,
            Colorimetry::UNKNOWN,
        );
        let widened: Vec<u16> = back[offset..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|sample| u16::from_le_bytes(*sample))
            .collect();
        assert_eq!(widened, [0x0FFF, 0x0808, 0x0010, 0]);
    }

    // one row of 4:4:4 samples, the same codes in each plane
    fn rescaled(
        codes: &[u16],
        (from, to): (RawVideoFormat, RawVideoFormat),
        range: ColorRange,
    ) -> [Vec<u16>; 3] {
        let wide = |format: RawVideoFormat| format.bytes_per_sample() == 2;
        let plane: Vec<u8> = codes
            .iter()
            .flat_map(|code| code.to_le_bytes()[..from.bytes_per_sample()].to_vec())
            .collect();
        let colorimetry = Colorimetry {
            range,
            ..Colorimetry::UNKNOWN
        };
        let converted = convert(&plane.repeat(3), from, to, codes.len(), 1, colorimetry);
        let samples: Vec<u16> = match wide(to) {
            true => converted
                .as_chunks::<2>()
                .0
                .iter()
                .map(|sample| u16::from_le_bytes(*sample))
                .collect(),
            false => converted.iter().map(|&sample| u16::from(sample)).collect(),
        };
        [0, 1, 2].map(|plane| samples[plane * codes.len()..][..codes.len()].to_vec())
    }

    // the outputs are what ffmpeg 8 writes with `-sws_dither none`
    #[test]
    fn depth_changes_give_the_codes_ffmpeg_gives() {
        const EIGHT: RawVideoFormat = RawVideoFormat::I444;
        const TEN: RawVideoFormat = RawVideoFormat::I444p10;
        const TWELVE: RawVideoFormat = RawVideoFormat::I444p12;
        type Case<'a> = (
            (RawVideoFormat, RawVideoFormat),
            &'a [u16],
            &'a [u16],
            &'a [u16],
        );
        // the formats, the input, then the output as shifted samples and as full range luma
        let cases: [Case; 6] = [
            (
                (EIGHT, TEN),
                &[16, 100, 128, 200, 235, 255],
                &[64, 400, 512, 800, 940, 1020],
                &[64, 401, 514, 803, 943, 1023],
            ),
            (
                (EIGHT, TWELVE),
                &[16, 100, 128, 200, 235, 255],
                &[256, 1600, 2048, 3200, 3760, 4080],
                &[257, 1606, 2056, 3212, 3774, 4095],
            ),
            (
                (TEN, EIGHT),
                &[65, 513, 514, 940, 942, 1023],
                &[16, 128, 129, 235, 236, 255],
                &[16, 128, 129, 235, 236, 255],
            ),
            (
                (TWELVE, EIGHT),
                &[257, 2049, 2056, 3761, 3768, 4095],
                &[16, 128, 129, 235, 236, 255],
                &[16, 128, 129, 235, 236, 255],
            ),
            (
                (TEN, TWELVE),
                &[65, 401, 513, 801, 941, 1023],
                &[260, 1604, 2052, 3204, 3764, 4092],
                &[260, 1605, 2054, 3207, 3767, 4095],
            ),
            (
                (TWELVE, TEN),
                &[257, 1601, 2050, 3201, 3761, 4095],
                &[64, 400, 513, 800, 940, 1023],
                &[64, 400, 513, 800, 940, 1023],
            ),
        ];
        for (formats, input, shifted, full_luma) in cases {
            for range in [ColorRange::Unknown, ColorRange::Limited] {
                assert_eq!(rescaled(input, formats, range), [shifted; 3], "{formats:?}");
            }
            let [luma, u, v] = rescaled(input, formats, ColorRange::Full);
            assert_eq!([u, v], [shifted; 2], "{formats:?} full range chroma");
            // ffmpeg repeats the high bits instead of multiplying, one code off at most
            for (code, expected) in luma.iter().zip(full_luma) {
                assert!(code.abs_diff(*expected) <= 1, "{formats:?} {luma:?}");
            }
        }
    }

    #[test]
    fn hub_scales_depth_8_to_10() {
        // 2x2 I420 (8-bit): luma all 255, chroma 128. Converting to I420p10 shifts
        // each untagged sample up by two bits (luma 255 -> 1020) as little-endian u16.
        let src = vec![255u8, 255, 255, 255, 128, 128];
        let out = convert(
            &src,
            RawVideoFormat::I420,
            RawVideoFormat::I420p10,
            2,
            2,
            Colorimetry::UNKNOWN,
        );
        assert_eq!(out.len(), (4 + 1 + 1) * 2);
        let rd = |o: usize| u16::from_le_bytes([out[o], out[o + 1]]);
        assert_eq!(rd(0), 1020, "luma 255 -> 10-bit 1020");
    }

    #[test]
    fn hub_high_bit_depth_yuv_to_rgba_is_grey() {
        // 2x2 I444p10 with neutral chroma (U = V = 512, the 10-bit center) and a
        // mid luma converts to an opaque grey RGBA (R == G == B).
        let plane = |val: u16| (0..4).flat_map(move |_| val.to_le_bytes());
        let src: Vec<u8> = plane(512).chain(plane(512)).chain(plane(512)).collect();
        let out = convert(
            &src,
            RawVideoFormat::I444p10,
            RawVideoFormat::Rgba8,
            2,
            2,
            Colorimetry::UNKNOWN,
        );
        assert_eq!(out.len(), 2 * 2 * 4);
        for px in out.as_chunks::<4>().0 {
            assert_eq!(px[0], px[1], "grey: R == G");
            assert_eq!(px[1], px[2], "grey: G == B");
            assert_eq!(px[3], 255, "alpha opaque");
            assert!((120..=140).contains(&px[0]), "neutral grey near mid");
        }
    }

    #[test]
    fn hub_chroma_resample_round_trips_a_flat_field() {
        // 4x4 I444 (8-bit) flat field: down to 4:2:0 (averaging equal samples) and
        // back up to 4:4:4 (replicating) recovers the original flat Y / U / V.
        let n = 16;
        let mut src = vec![100u8; n];
        src.extend(vec![120u8; n]);
        src.extend(vec![140u8; n]);
        let i420 = convert(
            &src,
            RawVideoFormat::I444,
            RawVideoFormat::I420,
            4,
            4,
            Colorimetry::UNKNOWN,
        );
        let back = convert(
            &i420,
            RawVideoFormat::I420,
            RawVideoFormat::I444,
            4,
            4,
            Colorimetry::UNKNOWN,
        );
        assert_eq!(back.len(), 3 * n);
        assert_eq!(
            (back[0], back[n], back[2 * n]),
            (100, 120, 140),
            "flat Y / U / V preserved"
        );
    }
}
