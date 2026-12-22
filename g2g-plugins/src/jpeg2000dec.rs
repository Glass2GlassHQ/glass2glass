// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, ClockTime, LogName, LogSource};
use g2g_core::{
    g2g_log, g2g_warn, AsyncElement, Caps, CapsConstraint, CapsSet, ColorRange, Colorimetry,
    ConfigureOutcome, Dim, ElementMetadata, G2gError, Interlace, MatrixCoefficients, OutputSink,
    PadTemplate, PadTemplates, PipelinePacket, PixelAspect, PropError, PropKind, PropValue,
    PropertySpec, Rate, RawVideoFormat, Segment, VideoCodec,
};
use primejpeg::api::View;
use primejpeg::rayon::prelude::*;
use primejpeg::{Document, Threads};

use crate::colorspace::{linear_to_srgb, xyz_to_bt709};
use crate::jpeg2000::{codestream_of, ComponentLayout, ImageSize, Jp2Header};
pub use crate::lowres::Lowres;
use crate::pixel::{frame_byte_size, tight_plane};
use crate::stillimage::{packed_byte_size, MAX_IMAGE_BYTES};

static JPEG_2000_DEC_PROPERTIES: &[PropertySpec] = &[
    PropertySpec::new(
        "lowres",
        PropKind::Str,
        "decode at a fraction of the picture size, as far as the stream's wavelet levels go",
    )
    .with_enum_values("full | 1/2-size | 1/4-size")
    .with_default("full"),
    PropertySpec::new(
        "max-threads",
        PropKind::Uint,
        "worker threads the decoder may spawn (0 = one per core)",
    )
    .with_default("0")
    .with_range("0", "256"),
];

const OUTPUT_FORMATS: [RawVideoFormat; 14] = [
    RawVideoFormat::I420,
    RawVideoFormat::I422,
    RawVideoFormat::I444,
    RawVideoFormat::I420p10,
    RawVideoFormat::I420p12,
    RawVideoFormat::I422p10,
    RawVideoFormat::I422p12,
    RawVideoFormat::I444p10,
    RawVideoFormat::I444p12,
    RawVideoFormat::A420,
    RawVideoFormat::A444p12,
    RawVideoFormat::Rgba8,
    RawVideoFormat::Rgb8,
    RawVideoFormat::Gbr10Le,
];

// primejpeg decodes into 32-bit samples, four components of the largest 8-bit picture
const DECODE_MEMORY_LIMIT: u64 = 4 * MAX_IMAGE_BYTES as u64;
const MAX_DECODE_THREADS: u32 = 256;
// the lookup tables have an entry per sample value
const MAX_PRECISION: u8 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColorModel {
    Grey,
    Rgb,
    Yuv,
    Xyz,
}

fn color_model(size: &ImageSize, matrix: MatrixCoefficients) -> ColorModel {
    if size.components.len() == 1 {
        return ColorModel::Grey;
    }
    if size.is_cinema() {
        return ColorModel::Xyz;
    }
    // ffmpeg too takes an untagged picture with full-size components for RGB
    let untagged = matches!(
        matrix,
        MatrixCoefficients::Unknown | MatrixCoefficients::Identity
    );
    match size.chroma_shift() {
        Some((0, 0)) if untagged => ColorModel::Rgb,
        _ => ColorModel::Yuv,
    }
}

fn output_format(size: &ImageSize, model: ColorModel) -> Option<RawVideoFormat> {
    use RawVideoFormat::*;
    let precision = size.components.iter().map(|c| c.precision).max()?;
    if precision > MAX_PRECISION {
        return None;
    }
    let by_depth = |formats: [RawVideoFormat; 3]| match precision {
        ..=8 => formats[0],
        9..=10 => formats[1],
        _ => formats[2],
    };
    Some(match (model, size.components.len(), size.chroma_shift()) {
        (ColorModel::Grey, ..) => by_depth([I420, I420p10, I420p12]),
        (ColorModel::Xyz, 3, Some((0, 0))) => Gbr10Le,
        (ColorModel::Rgb, 3, Some((0, 0))) => by_depth([Rgb8, Gbr10Le, Gbr10Le]),
        (ColorModel::Rgb, 4, Some((0, 0))) => Rgba8,
        (ColorModel::Yuv, 3, Some((1, 1))) => by_depth([I420, I420p10, I420p12]),
        (ColorModel::Yuv, 3, Some((1, 0))) => by_depth([I422, I422p10, I422p12]),
        (ColorModel::Yuv, 3, Some((0, 0))) => by_depth([I444, I444p10, I444p12]),
        (ColorModel::Yuv, 4, Some((1, 1))) => A420,
        (ColorModel::Yuv, 4, Some((0, 0))) => A444p12,
        _ => return None,
    })
}

// maps every decoded sample value of one component to its output value
#[derive(Debug, PartialEq)]
struct SampleTable {
    layout: ComponentLayout,
    values: Vec<u16>,
}

impl SampleTable {
    fn new(layout: ComponentLayout, model: ColorModel, output_depth: u8) -> Self {
        let input_max = (1u32 << layout.precision) - 1;
        let output_max = (1u32 << output_depth) - 1;
        let full_range = |code: u32| (code * output_max + input_max / 2) / input_max;
        let shifted = |code: u32| match layout.precision.checked_sub(output_depth) {
            None => code << (output_depth - layout.precision),
            Some(0) => code,
            Some(excess) => ((code + (1 << (excess - 1))) >> excess).min(output_max),
        };
        let values = (0..=input_max)
            .map(|code| match model {
                ColorModel::Yuv => shifted(code),
                ColorModel::Grey | ColorModel::Rgb | ColorModel::Xyz => full_range(code),
            } as u16)
            .collect();
        Self { layout, values }
    }

    fn index(&self, sample: i32) -> usize {
        let offset = match self.layout.signed {
            true => 1 << (self.layout.precision - 1),
            false => 0,
        };
        sample
            .saturating_add(offset)
            .clamp(0, self.values.len() as i32 - 1) as usize
    }

    fn value(&self, sample: i32) -> u16 {
        self.values[self.index(sample)]
    }
}

fn write_plane(
    plane: &mut [u8],
    row_bytes: usize,
    samples: &[i32],
    table: &SampleTable,
    wide: bool,
) {
    let row_samples = if wide { row_bytes / 2 } else { row_bytes };
    plane
        .par_chunks_mut(row_bytes)
        .zip(samples.par_chunks(row_samples))
        .for_each(|(row, samples)| {
            if wide {
                for (out, sample) in row.as_chunks_mut::<2>().0.iter_mut().zip(samples) {
                    *out = table.value(*sample).to_le_bytes();
                }
            } else {
                for (out, sample) in row.iter_mut().zip(samples) {
                    *out = table.value(*sample) as u8;
                }
            }
        });
}

fn write_packed(frame: &mut [u8], width: usize, planes: &[&mut [i32]], tables: &[SampleTable]) {
    let components = planes.len();
    frame
        .par_chunks_mut(width * components)
        .enumerate()
        .for_each(|(row, out)| {
            for (component, (plane, table)) in planes.iter().zip(tables).enumerate() {
                let samples = &plane[row * width..][..width];
                for (pixel, sample) in out.chunks_exact_mut(components).zip(samples) {
                    pixel[component] = table.value(*sample) as u8;
                }
            }
        });
}

// SMPTE ST 428-1 X'Y'Z' to the BT.709 primaries and the sRGB transfer
#[derive(Debug)]
struct CinemaTransform {
    linear: Vec<f32>,
    matrix: [[f32; 3]; 3],
    encoded: Vec<u16>,
}

impl CinemaTransform {
    fn new(precision: u8) -> Option<Self> {
        const GAMMA: f64 = 2.6;
        // the code range peaks at 52.37 cd/m2, above the 48 cd/m2 reference white
        const PEAK_OVER_WHITE: f64 = 52.37 / 48.0;
        const LINEAR_STEPS: u32 = u16::MAX as u32;
        let input_max = f64::from((1u32 << precision) - 1);
        let output_max = f64::from((1u32 << RawVideoFormat::Gbr10Le.bit_depth()) - 1);
        Some(Self {
            linear: (0..1u32 << precision)
                .map(|code| ((f64::from(code) / input_max).powf(GAMMA) * PEAK_OVER_WHITE) as f32)
                .collect(),
            matrix: xyz_to_bt709()?,
            encoded: (0..=LINEAR_STEPS)
                .map(|step| {
                    let linear = f64::from(step) / f64::from(LINEAR_STEPS);
                    (linear_to_srgb(linear) * output_max).round() as u16
                })
                .collect(),
        })
    }

    fn rgb(&self, xyz: [usize; 3]) -> [u16; 3] {
        let [x, y, z] = xyz.map(|code| self.linear[code]);
        let top = (self.encoded.len() - 1) as f32;
        self.matrix.map(|row| {
            let linear = row[0] * x + row[1] * y + row[2] * z;
            self.encoded[(linear.clamp(0.0, 1.0) * top + 0.5) as usize]
        })
    }

    fn write_gbr(
        &self,
        frame: &mut [u8],
        width: usize,
        planes: &[&mut [i32]],
        tables: &[SampleTable],
    ) {
        let row_bytes = 2 * width;
        let plane_bytes = frame.len() / 3;
        let (green, rest) = frame.split_at_mut(plane_bytes);
        let (blue, red) = rest.split_at_mut(plane_bytes);
        green
            .par_chunks_mut(row_bytes)
            .zip(blue.par_chunks_mut(row_bytes))
            .zip(red.par_chunks_mut(row_bytes))
            .enumerate()
            .for_each(|(row, ((green, blue), red))| {
                let code = |component: usize, column: usize| {
                    let sample = planes[component][row * width + column];
                    tables[component].index(sample)
                };
                for column in 0..width {
                    let [r, g, b] = self.rgb([0, 1, 2].map(|component| code(component, column)));
                    let at = 2 * column..2 * column + 2;
                    green[at.clone()].copy_from_slice(&g.to_le_bytes());
                    blue[at.clone()].copy_from_slice(&b.to_le_bytes());
                    red[at].copy_from_slice(&r.to_le_bytes());
                }
            });
    }
}

#[derive(Debug)]
struct Layout {
    size: ImageSize,
    matrix: MatrixCoefficients,
    model: ColorModel,
    format: RawVideoFormat,
    tables: Vec<SampleTable>,
    cinema: Option<CinemaTransform>,
}

impl Layout {
    fn new(size: ImageSize, matrix: MatrixCoefficients) -> Option<Self> {
        let model = color_model(&size, matrix);
        let format = output_format(&size, model)?;
        let first = size.components.first()?;
        let cinema = match model {
            ColorModel::Xyz
                if size
                    .components
                    .iter()
                    .any(|c| c.precision != first.precision) =>
            {
                return None
            }
            ColorModel::Xyz => Some(CinemaTransform::new(first.precision)?),
            _ => None,
        };
        Some(Self {
            tables: size
                .components
                .iter()
                .map(|component| SampleTable::new(*component, model, format.bit_depth()))
                .collect(),
            size,
            matrix,
            model,
            format,
            cinema,
        })
    }

    fn write(&self, frame: &mut [u8], (width, height): (usize, usize), planes: &[&mut [i32]]) {
        if let Some(cinema) = &self.cinema {
            return cinema.write_gbr(frame, width, planes, &self.tables);
        }
        if matches!(self.format, RawVideoFormat::Rgb8 | RawVideoFormat::Rgba8) {
            return write_packed(frame, width, planes, &self.tables);
        }
        let wide = self.format.bytes_per_sample() == 2;
        for plane in 0..self.format.plane_count() {
            let (offset, row_bytes, rows) =
                tight_plane(self.format, plane, width, height).expect("frame size fits");
            let out = &mut frame[offset..offset + row_bytes * rows];
            let component = match self.format {
                // Gbr10Le's planes are G, B, R
                RawVideoFormat::Gbr10Le => (plane + 1) % 3,
                _ => plane,
            };
            if let Some(samples) = planes.get(component) {
                write_plane(out, row_bytes, samples, &self.tables[component], wide);
            } else if wide {
                let neutral = 1u16 << (self.format.bit_depth() - 1);
                out.as_chunks_mut::<2>().0.fill(neutral.to_le_bytes());
            } else {
                out.fill(1 << (self.format.bit_depth() - 1));
            }
        }
    }
}

#[derive(Debug)]
struct DecodedPicture {
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    format: RawVideoFormat,
    colorimetry: Colorimetry,
}

/// Decodes JPEG 2000 and HTJ2K into raw video with the pure-Rust `primejpeg` crate.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::jpeg2000dec::Jpeg2000Dec;
///
/// let element = Jpeg2000Dec::new();
/// ```
#[derive(Debug)]
pub struct Jpeg2000Dec {
    lowres: Lowres,
    max_threads: u32,
    framerate: Rate,
    input_colorimetry: Colorimetry,
    pixel_aspect: PixelAspect,
    layout: Option<Layout>,
    samples: Vec<i32>,
    declared_caps: Option<Caps>,
    sequence: u64,
    configured: bool,
    segment: Segment,
    log_name: LogName,
}

impl Default for Jpeg2000Dec {
    fn default() -> Self {
        Self::new()
    }
}

impl Jpeg2000Dec {
    pub fn new() -> Self {
        Self {
            lowres: Lowres::Full,
            max_threads: 0,
            framerate: Rate::Any,
            input_colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
            layout: None,
            samples: Vec::new(),
            declared_caps: None,
            sequence: 0,
            configured: false,
            segment: Segment::new(),
            log_name: LogName::default(),
        }
    }

    pub fn with_lowres(mut self, lowres: Lowres) -> Self {
        self.lowres = lowres;
        self
    }

    pub fn with_max_threads(mut self, max_threads: u32) -> Self {
        self.max_threads = max_threads;
        self
    }

    fn output_alternatives(
        width: Dim,
        height: Dim,
        framerate: Rate,
        pixel_aspect: PixelAspect,
    ) -> CapsSet {
        CapsSet::from_alternatives(
            OUTPUT_FORMATS
                .iter()
                .map(|format| Caps::RawVideo {
                    format: *format,
                    width: width.clone(),
                    height: height.clone(),
                    framerate: framerate.clone(),
                    interlace: Interlace::Any,
                    colorimetry: Colorimetry::UNKNOWN,
                    pixel_aspect,
                })
                .collect(),
        )
    }

    fn adopt_input_caps(&mut self, caps: &Caps) -> Result<(), G2gError> {
        let Caps::CompressedVideo {
            codec: VideoCodec::Jpeg2000,
            framerate,
            colorimetry,
            pixel_aspect,
            ..
        } = caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        self.framerate = framerate.clone();
        self.input_colorimetry = *colorimetry;
        self.pixel_aspect = *pixel_aspect;
        Ok(())
    }

    fn layout_for(&mut self, size: ImageSize, matrix: MatrixCoefficients) -> Result<(), G2gError> {
        let current = self.layout.as_ref();
        if current.is_some_and(|layout| layout.size == size && layout.matrix == matrix) {
            return Ok(());
        }
        self.layout = Layout::new(size.clone(), matrix);
        if self.layout.is_none() {
            g2g_warn!(self, "no raw video format holds a picture of {size:?}");
            return Err(G2gError::CapsMismatch);
        }
        Ok(())
    }

    fn decode(&mut self, image: &[u8]) -> Result<DecodedPicture, G2gError> {
        let header = Jp2Header::of(image);
        let codestream = codestream_of(image).ok_or(G2gError::CapsMismatch)?;
        let size = ImageSize::of_codestream(codestream).ok_or(G2gError::CapsMismatch)?;
        packed_byte_size(size.width, size.height, size.components.len())?;
        if header.palette || size.has_part_2_extensions() {
            g2g_warn!(self, "palettes and Part 2 extensions are not decoded");
            return Err(G2gError::CapsMismatch);
        }
        let colorimetry = match header.colorimetry {
            Colorimetry::UNKNOWN => self.input_colorimetry,
            tagged => tagged,
        };
        self.layout_for(size, colorimetry.matrix)?;
        let mut samples = core::mem::take(&mut self.samples);
        let layout = self.layout.as_ref().ok_or(G2gError::CapsMismatch)?;

        let failed = |error: primejpeg::Error| {
            g2g_warn!(self, "the picture does not decode: {error}");
            G2gError::CapsMismatch
        };
        let document = Document::parse(codestream).map_err(failed)?;
        let coded_levels = document.codestream.main.cod.as_ref();
        let coded_levels = coded_levels.map_or(0, |coding| coding.coding.levels);
        let view = View {
            reduce: u32::from(self.lowres.level().min(coded_levels)),
            ..View::default()
        };
        let component_sizes = (0..layout.size.components.len())
            .map(|component| document.view_size(&view, Some(component)))
            .collect::<Result<Vec<_>, _>>()
            .map_err(failed)?;
        let (width, height) = component_sizes[0];
        let format = layout.format;
        let frame_bytes = Some(frame_byte_size(format, width, height))
            .filter(|bytes| *bytes <= MAX_IMAGE_BYTES)
            .ok_or(G2gError::CapsMismatch)?;
        // an odd image offset can leave a chroma plane a sample short of the raw format's
        let planes_fit = component_sizes
            .iter()
            .enumerate()
            .all(|(component, size)| *size == component_size(format, component, (width, height)));
        if width == 0 || height == 0 || !planes_fit {
            return Err(G2gError::CapsMismatch);
        }

        let sample_counts = component_sizes
            .iter()
            .map(|(width, height)| *width as usize * *height as usize);
        samples.resize(sample_counts.clone().sum(), 0);
        let mut unassigned = samples.as_mut_slice();
        let mut planes = Vec::with_capacity(component_sizes.len());
        for count in sample_counts {
            let (plane, rest) = unassigned.split_at_mut(count);
            planes.push(plane);
            unassigned = rest;
        }
        let mut pixels = vec![0u8; frame_bytes];
        // Threads::Shared runs the closure outside primejpeg's pool, so `write` starts a second one
        let threads = match self.max_threads {
            0 => std::thread::available_parallelism().map_or(1, usize::from),
            count => count as usize,
        };
        let damage = primejpeg::with_threads(Threads::Count(threads), || {
            let damage = document.decode_view_planes(codestream, &view, &mut planes)?;
            layout.write(&mut pixels, (width as usize, height as usize), &planes);
            Ok(damage)
        });
        let damage = damage.map_err(failed)?;
        if let Some(first) = damage.first() {
            let count = damage.len();
            g2g_warn!(self, "decoded around {count} damaged parts, first: {first}");
        }
        let colorimetry = match layout.model {
            ColorModel::Xyz => Colorimetry::SRGB,
            ColorModel::Grey if colorimetry.range == ColorRange::Unknown => Colorimetry {
                range: ColorRange::Full,
                ..colorimetry
            },
            _ => colorimetry,
        };
        self.samples = samples;
        Ok(DecodedPicture {
            pixels,
            width,
            height,
            format,
            colorimetry,
        })
    }

    fn output_caps(&self, picture: &DecodedPicture) -> Caps {
        Caps::RawVideo {
            format: picture.format,
            width: Dim::Fixed(picture.width),
            height: Dim::Fixed(picture.height),
            framerate: self.framerate.clone(),
            interlace: Interlace::Any,
            colorimetry: picture.colorimetry,
            pixel_aspect: self.pixel_aspect,
        }
    }
}

fn component_size(
    format: RawVideoFormat,
    component: usize,
    (width, height): (u32, u32),
) -> (u32, u32) {
    match format.chroma_shift() {
        Some((horizontal, vertical)) if component == 1 || component == 2 => (
            width.div_ceil(1 << horizontal),
            height.div_ceil(1 << vertical),
        ),
        _ => (width, height),
    }
}

impl AsyncElement for Jpeg2000Dec {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&Caps::any_compressed_video(VideoCodec::Jpeg2000))
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::CompressedVideo {
                codec: VideoCodec::Jpeg2000,
                width,
                height,
                framerate,
                pixel_aspect,
                ..
            } => Self::output_alternatives(
                width.clone(),
                height.clone(),
                framerate.clone(),
                *pixel_aspect,
            ),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.adopt_input_caps(absolute_caps)?;
        primejpeg::set_memory_limit(DECODE_MEMORY_LIMIT);
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "JPEG 2000 decoder",
            "Codec/Decoder/Video",
            "Decodes JPEG 2000 and HTJ2K via the pure-Rust primejpeg crate",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        JPEG_2000_DEC_PROPERTIES
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "lowres" => {
                let nick = value.as_str().ok_or(PropError::Type)?;
                self.lowres = Lowres::from_nick(nick).ok_or(PropError::Value)?;
            }
            "max-threads" => {
                self.max_threads = value
                    .as_uint()
                    .ok_or(PropError::Type)?
                    .try_into()
                    .ok()
                    .filter(|count| *count <= MAX_DECODE_THREADS)
                    .ok_or(PropError::Value)?;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "lowres" => Some(PropValue::Str(self.lowres.nick().into())),
            "max-threads" => Some(PropValue::Uint(u64::from(self.max_threads))),
            _ => None,
        }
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
                PipelinePacket::DataFrame(frame) => {
                    if !self.segment.presents(frame.timing.pts_ns) {
                        g2g_log!(
                            self,
                            "dropping frame pts {} outside the segment",
                            ClockTime(frame.timing.pts_ns)
                        );
                        return Ok(());
                    }
                    let image = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    let picture = self.decode(image)?;
                    let caps = self.output_caps(&picture);
                    if self.declared_caps.as_ref() != Some(&caps) {
                        out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                        self.declared_caps = Some(caps);
                    }
                    let mut decoded =
                        Frame::from_system_bytes(picture.pixels, frame.timing, self.sequence);
                    decoded.meta = frame.meta;
                    self.sequence += 1;
                    out.push(PipelinePacket::DataFrame(decoded)).await?;
                }
                // the runner also delivers the output caps it solved, which the first picture replaces
                PipelinePacket::CapsChanged(caps) => {
                    if matches!(caps, Caps::CompressedVideo { .. }) {
                        self.adopt_input_caps(&caps)?;
                    }
                }
                // the runner forwards Eos once process returns
                PipelinePacket::Eos => {}
                PipelinePacket::Segment(segment) => {
                    self.segment = segment;
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }
}

impl LogSource for Jpeg2000Dec {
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

impl PadTemplates for Jpeg2000Dec {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(Caps::any_compressed_video(
                VideoCodec::Jpeg2000,
            ))),
            PadTemplate::source(Self::output_alternatives(
                Dim::Any,
                Dim::Any,
                Rate::Any,
                PixelAspect::Any,
            )),
        ])
    }
}
