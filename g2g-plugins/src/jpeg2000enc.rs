// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::{
    g2g_warn, AsyncElement, BitstreamAlignment, Caps, CapsConstraint, CapsSet, Colorimetry,
    ConfigureOutcome, Dim, ElementMetadata, FrameTiming, G2gError, MatrixCoefficients, OutputSink,
    PadTemplate, PadTemplates, PipelinePacket, PixelAspect, PropError, PropKind, PropValue,
    PropertySpec, Rate, RawVideoFormat, VideoCodec,
};
use primejpeg::api::{order_name, parse_order};
use primejpeg::codestream::Progression;
use primejpeg::decode::{Component, Image};
use primejpeg::encode::{Layer, Options};

use crate::pixel::{frame_byte_size, tight_plane};
use crate::stillimage::packed_byte_size;

const INPUT_FORMATS: [RawVideoFormat; 13] = [
    RawVideoFormat::I420,
    RawVideoFormat::I422,
    RawVideoFormat::I444,
    RawVideoFormat::I420p10,
    RawVideoFormat::I420p12,
    RawVideoFormat::I422p10,
    RawVideoFormat::I422p12,
    RawVideoFormat::I444p10,
    RawVideoFormat::I444p12,
    RawVideoFormat::Rgb8,
    RawVideoFormat::Rgba8,
    RawVideoFormat::Gbr10Le,
    RawVideoFormat::Gray8,
];

const MAX_LAYERS: u32 = 10;
const MAX_RESOLUTIONS: u8 = 10;
const DEFAULT_RESOLUTIONS: u8 = 6;
const MAX_ENCODE_THREADS: u32 = 256;

static JPEG_2000_ENC_PROPERTIES: &[PropertySpec] = &[
    PropertySpec::new(
        "bitrate",
        PropKind::Uint,
        "target bits per second, every picture taking an equal share (0 = lossless)",
    )
    .with_default("0"),
    PropertySpec::new("num-layers", PropKind::Uint, "number of quality layers")
        .with_default("1")
        .with_range("1", "10"),
    PropertySpec::new("num-resolutions", PropKind::Uint, "number of resolutions")
        .with_default("6")
        .with_range("1", "10"),
    PropertySpec::new("progression-order", PropKind::Str, "progression order")
        .with_enum_values("lrcp | rlcp | rpcl | pcrl | cprl")
        .with_default("lrcp"),
    PropertySpec::new(
        "tile-width",
        PropKind::Uint,
        "tile width (0 = the picture's)",
    )
    .with_default("0"),
    PropertySpec::new(
        "tile-height",
        PropKind::Uint,
        "tile height (0 = the picture's)",
    )
    .with_default("0"),
    PropertySpec::new(
        "num-threads",
        PropKind::Uint,
        "worker threads the encoder may spawn (0 = one per core)",
    )
    .with_default("0")
    .with_range("0", "256"),
];

fn is_rgb(format: RawVideoFormat) -> bool {
    matches!(
        format,
        RawVideoFormat::Rgb8 | RawVideoFormat::Rgba8 | RawVideoFormat::Gbr10Le
    )
}

// a bare codestream states no colour, so the caps have to tell RGB from full-size YUV
fn coded_colorimetry(format: RawVideoFormat, input: Colorimetry) -> Colorimetry {
    let matrix = match input.matrix {
        _ if is_rgb(format) => MatrixCoefficients::Identity,
        MatrixCoefficients::Unknown | MatrixCoefficients::Identity if format.is_planar_yuv() => {
            input.yuv_conversion().matrix
        }
        matrix => matrix,
    };
    Colorimetry { matrix, ..input }
}

fn components(format: RawVideoFormat, (width, height): (u32, u32), frame: &[u8]) -> Vec<Component> {
    let component = |width: usize, height: usize, data: Vec<i32>| Component {
        width: width as u32,
        height: height as u32,
        precision: format.bit_depth(),
        signed: false,
        data,
    };
    let (width, height) = (width as usize, height as usize);
    if let RawVideoFormat::Rgb8 | RawVideoFormat::Rgba8 = format {
        let channels = if format == RawVideoFormat::Rgb8 { 3 } else { 4 };
        return (0..channels)
            .map(|channel| {
                let samples = frame.iter().skip(channel).step_by(channels);
                component(width, height, samples.map(|s| i32::from(*s)).collect())
            })
            .collect();
    }
    let sample_bytes = format.bytes_per_sample();
    let mut planes: Vec<Component> = (0..format.plane_count())
        .map(|plane| {
            let (offset, row_bytes, rows) =
                tight_plane(format, plane, width, height).expect("frame size fits");
            let bytes = &frame[offset..offset + row_bytes * rows];
            let samples = match sample_bytes {
                2 => bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|word| i32::from(u16::from_le_bytes(*word)))
                    .collect(),
                _ => bytes.iter().map(|sample| i32::from(*sample)).collect(),
            };
            component(row_bytes / sample_bytes, rows, samples)
        })
        .collect();
    if format == RawVideoFormat::Gbr10Le {
        planes.rotate_right(1);
    }
    planes
}

#[derive(Debug, Clone, PartialEq)]
struct Input {
    format: RawVideoFormat,
    width: u32,
    height: u32,
    framerate: Rate,
    colorimetry: Colorimetry,
    pixel_aspect: PixelAspect,
}

/// Encodes raw video to JPEG 2000 codestreams with the pure-Rust `primejpeg` crate.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::jpeg2000enc::Jpeg2000Enc;
///
/// let lossless = Jpeg2000Enc::new();
/// let cinema_rate = Jpeg2000Enc::new().with_bitrate(250_000_000);
/// ```
#[derive(Debug)]
pub struct Jpeg2000Enc {
    bitrate: u64,
    layers: u32,
    resolutions: u8,
    progression: Progression,
    tile_width: u32,
    tile_height: u32,
    threads: u32,
    input: Option<Input>,
    declared_caps: Option<Caps>,
    sequence: u64,
    log_name: LogName,
}

impl Default for Jpeg2000Enc {
    fn default() -> Self {
        Self::new()
    }
}

impl Jpeg2000Enc {
    pub fn new() -> Self {
        Self {
            bitrate: 0,
            layers: 1,
            resolutions: DEFAULT_RESOLUTIONS,
            progression: Progression::Lrcp,
            tile_width: 0,
            tile_height: 0,
            threads: 0,
            input: None,
            declared_caps: None,
            sequence: 0,
            log_name: LogName::default(),
        }
    }

    pub fn with_bitrate(mut self, bits_per_second: u64) -> Self {
        self.bitrate = bits_per_second;
        self
    }

    fn input_alternatives() -> CapsSet {
        CapsSet::from_alternatives(
            INPUT_FORMATS
                .iter()
                .map(|format| crate::videofx::any_geometry(*format))
                .collect(),
        )
    }

    fn picture_bytes(&self, framerate: &Rate) -> Option<u64> {
        let Rate::Fixed(rate_q16) = framerate else {
            return None;
        };
        let bits_q16 = u128::from(self.bitrate) << 16;
        let bytes = bits_q16.checked_div(8 * u128::from(*rate_q16))?;
        u64::try_from(bytes).ok().filter(|bytes| *bytes > 0)
    }

    fn quality_layers(&self, input: &Input) -> Result<Vec<Layer>, G2gError> {
        let share = |layer: u32| 0.5f64.powi((self.layers - 1 - layer) as i32);
        if self.bitrate == 0 {
            let partial = (0..self.layers - 1).map(|layer| Layer::Fraction(share(layer)));
            return Ok(partial.chain([Layer::All]).collect());
        }
        let Some(bytes) = self.picture_bytes(&input.framerate) else {
            let framerate = &input.framerate;
            g2g_warn!(
                self,
                "no picture size for {} b/s at {framerate:?}",
                self.bitrate
            );
            return Err(G2gError::CapsMismatch);
        };
        Ok((0..self.layers)
            .map(|layer| Layer::Bytes((bytes as f64 * share(layer)) as u64))
            .collect())
    }

    fn options(&self, input: &Input) -> Result<Options, G2gError> {
        let tile_side = |tile: u32, picture: u32| if tile == 0 { picture } else { tile };
        let tiled = self.tile_width != 0 || self.tile_height != 0;
        let chroma = input.format.chroma_shift().unwrap_or((0, 0));
        Ok(Options {
            reversible: self.bitrate == 0,
            layers: self.quality_layers(input)?,
            levels: self.resolutions - 1,
            tile_size: tiled.then(|| {
                (
                    tile_side(self.tile_width, input.width),
                    tile_side(self.tile_height, input.height),
                )
            }),
            subsampling: Vec::from([
                (1, 1),
                (1 << chroma.0, 1 << chroma.1),
                (1 << chroma.0, 1 << chroma.1),
            ]),
            progression: self.progression,
            mct: Some(is_rgb(input.format)),
            threads: (self.threads > 0).then_some(self.threads as usize),
            ..Options::default()
        })
    }

    fn encode(&self, input: &Input, frame: &[u8]) -> Result<Vec<u8>, G2gError> {
        let frame_bytes = frame_byte_size(input.format, input.width, input.height);
        let frame = frame.get(..frame_bytes).ok_or(G2gError::CapsMismatch)?;
        let image = Image {
            components: components(input.format, (input.width, input.height), frame),
        };
        let mut options = self.options(input)?;
        options.subsampling.truncate(image.components.len());
        primejpeg::encode::encode(&image, &options).map_err(|error| {
            g2g_warn!(self, "the picture does not encode: {error}");
            G2gError::CapsMismatch
        })
    }
}

fn coded_caps(
    format: RawVideoFormat,
    (width, height): (Dim, Dim),
    framerate: Rate,
    colorimetry: Colorimetry,
    pixel_aspect: PixelAspect,
) -> Caps {
    Caps::CompressedVideo {
        codec: VideoCodec::Jpeg2000,
        width,
        height,
        framerate,
        colorimetry: coded_colorimetry(format, colorimetry),
        pixel_aspect,
        alignment: BitstreamAlignment::Unspecified,
    }
}

fn bounded_uint(value: PropValue, minimum: u32, maximum: u32) -> Result<u32, PropError> {
    let value = value.as_uint().ok_or(PropError::Type)?;
    u32::try_from(value)
        .ok()
        .filter(|value| (minimum..=maximum).contains(value))
        .ok_or(PropError::Value)
}

impl AsyncElement for Jpeg2000Enc {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    #[cfg(feature = "metadata")]
    fn meta_transform(&self) -> Option<g2g_core::meta::Transform> {
        Some(g2g_core::meta::Transform::Encode)
    }

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Self::input_alternatives()
            .alternatives()
            .iter()
            .find_map(|accepted| upstream_caps.intersect(accepted).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| match input {
            Caps::RawVideo {
                format,
                width,
                height,
                framerate,
                interlace: _,
                colorimetry,
                pixel_aspect,
            } if INPUT_FORMATS.contains(format) => CapsSet::one(coded_caps(
                *format,
                (width.clone(), height.clone()),
                framerate.clone(),
                *colorimetry,
                *pixel_aspect,
            )),
            _ => CapsSet::from_alternatives(Vec::new()),
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::RawVideo {
            format,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate,
            interlace: _,
            colorimetry,
            pixel_aspect,
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if !INPUT_FORMATS.contains(format) {
            return Err(G2gError::CapsMismatch);
        }
        const LARGEST_PIXEL_BYTES: usize = 6;
        packed_byte_size(*width, *height, LARGEST_PIXEL_BYTES)?;
        let input = Input {
            format: *format,
            width: *width,
            height: *height,
            framerate: framerate.clone(),
            colorimetry: *colorimetry,
            pixel_aspect: *pixel_aspect,
        };
        self.quality_layers(&input)?;
        self.input = Some(input);
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "JPEG 2000 encoder",
            "Codec/Encoder/Video",
            "Encodes raw video to JPEG 2000 via the pure-Rust primejpeg crate",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        JPEG_2000_ENC_PROPERTIES
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "bitrate" => self.bitrate = value.as_uint().ok_or(PropError::Type)?,
            "num-layers" => self.layers = bounded_uint(value, 1, MAX_LAYERS)?,
            "num-resolutions" => {
                self.resolutions = bounded_uint(value, 1, u32::from(MAX_RESOLUTIONS))? as u8;
            }
            "progression-order" => {
                let nick = value.as_str().ok_or(PropError::Type)?;
                self.progression = parse_order(nick).map_err(|_| PropError::Value)?;
            }
            "tile-width" => self.tile_width = bounded_uint(value, 0, u32::MAX)?,
            "tile-height" => self.tile_height = bounded_uint(value, 0, u32::MAX)?,
            "num-threads" => self.threads = bounded_uint(value, 0, MAX_ENCODE_THREADS)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "bitrate" => PropValue::Uint(self.bitrate),
            "num-layers" => PropValue::Uint(u64::from(self.layers)),
            "num-resolutions" => PropValue::Uint(u64::from(self.resolutions)),
            "progression-order" => {
                PropValue::Str(order_name(self.progression).to_ascii_lowercase())
            }
            "tile-width" => PropValue::Uint(u64::from(self.tile_width)),
            "tile-height" => PropValue::Uint(u64::from(self.tile_height)),
            "num-threads" => PropValue::Uint(u64::from(self.threads)),
            _ => return None,
        })
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let input = self.input.as_ref().ok_or(G2gError::NotConfigured)?;
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let raw = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    let codestream = self.encode(input, raw)?;
                    let caps = coded_caps(
                        input.format,
                        (Dim::Fixed(input.width), Dim::Fixed(input.height)),
                        input.framerate.clone(),
                        input.colorimetry,
                        input.pixel_aspect,
                    );
                    if self.declared_caps.as_ref() != Some(&caps) {
                        out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
                        self.declared_caps = Some(caps);
                    }
                    let timing = FrameTiming {
                        keyframe: true,
                        ..frame.timing
                    };
                    let encoded = Frame::from_system_bytes(codestream, timing, self.sequence);
                    self.sequence += 1;
                    out.push(PipelinePacket::DataFrame(encoded)).await?;
                }
                PipelinePacket::CapsChanged(_) | PipelinePacket::Eos => {}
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

impl LogSource for Jpeg2000Enc {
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

impl PadTemplates for Jpeg2000Enc {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(Self::input_alternatives()),
            PadTemplate::source(CapsSet::one(Caps::any_compressed_video(
                VideoCodec::Jpeg2000,
            ))),
        ])
    }
}
