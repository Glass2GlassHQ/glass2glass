// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use crate::tensor_bytes::{attach_tensors, f32_le_bytes, RGB_CHANNELS, U8_FULL_SCALE};

use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AnalyticsMeta, AnalyticsNode, AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    Dim, G2gError, MemoryDomain, NamedTensor, OutputSink, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec, RawVideoFormat, TensorDType, TensorLayout, TensorMemory, TensorShape,
};

#[cfg(feature = "hip")]
mod hip_crop;
#[cfg(feature = "wgpu")]
mod wgpu_crop;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PixelRegion {
    centre_x: f32,
    centre_y: f32,
    width: f32,
    height: f32,
    angle_radians: f32,
}

impl PixelRegion {
    pub(crate) fn whole_picture(width: f32, height: f32) -> Self {
        PixelRegion {
            centre_x: width / 2.0,
            centre_y: height / 2.0,
            width,
            height,
            angle_radians: 0.0,
        }
    }

    // the region of an upright or turned box in picture pixels, with the box's label
    pub(crate) fn of_box(
        node: &AnalyticsNode,
        picture_width: f32,
        picture_height: f32,
    ) -> Option<(Self, u32)> {
        match node {
            AnalyticsNode::Detection(detection) => Some((
                PixelRegion {
                    centre_x: (detection.bbox.x + detection.bbox.w / 2.0) * picture_width,
                    centre_y: (detection.bbox.y + detection.bbox.h / 2.0) * picture_height,
                    width: detection.bbox.w * picture_width,
                    height: detection.bbox.h * picture_height,
                    angle_radians: 0.0,
                },
                detection.label,
            )),
            AnalyticsNode::OrientedDetection(detection) => Some((
                PixelRegion {
                    centre_x: detection.cx * picture_width,
                    centre_y: detection.cy * picture_height,
                    width: detection.w * picture_width,
                    height: detection.h * picture_height,
                    angle_radians: detection.angle_radians,
                },
                detection.label,
            )),
            _ => None,
        }
    }

    pub(crate) fn angle_sin_cos(&self) -> (f32, f32) {
        self.angle_radians.sin_cos()
    }

    // the picture pixel at (u, v) of a crop sampled along the region's axes, u and v
    // running 0..1 across the crop's width and height
    pub(crate) fn picture_point(&self, (sin, cos): (f32, f32), u: f32, v: f32) -> (f32, f32) {
        let local_x = (u - 0.5) * self.width;
        let local_y = (v - 0.5) * self.height;
        (
            self.centre_x + local_x * cos - local_y * sin,
            self.centre_y + local_x * sin + local_y * cos,
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct CropRow {
    region: PixelRegion,
    content_width: usize,
}

#[derive(Debug, Clone, Copy)]
struct Picture {
    bytes_per_pixel: usize,
    width: usize,
    height: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ChannelNormalization {
    mean: [f32; RGB_CHANNELS],
    standard_deviation: [f32; RGB_CHANNELS],
}

#[derive(Debug)]
pub struct VideoTensorPreproc {
    tensor_width: Option<u32>,
    tensor_height: Option<u32>,
    label: Option<u32>,
    keep_aspect: bool,
    normalization: ChannelNormalization,
    tensor_name: String,
    picture: Option<Picture>,
    #[cfg(feature = "wgpu")]
    wgpu_crop: Option<wgpu_crop::WgpuCrop>,
    #[cfg(feature = "hip")]
    hip_crop: Option<hip_crop::HipCrop>,
}

impl Default for VideoTensorPreproc {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoTensorPreproc {
    pub fn new() -> Self {
        VideoTensorPreproc {
            tensor_width: None,
            tensor_height: None,
            label: None,
            keep_aspect: false,
            normalization: ChannelNormalization {
                mean: [0.0; RGB_CHANNELS],
                standard_deviation: [1.0; RGB_CHANNELS],
            },
            tensor_name: String::new(),
            picture: None,
            #[cfg(feature = "wgpu")]
            wgpu_crop: None,
            #[cfg(feature = "hip")]
            hip_crop: None,
        }
    }

    pub fn with_tensor_size(mut self, width: u32, height: u32) -> Self {
        self.tensor_width = Some(width);
        self.tensor_height = Some(height);
        self
    }

    pub fn with_label(mut self, label: u32) -> Self {
        self.label = Some(label);
        self
    }

    pub fn with_keep_aspect(mut self) -> Self {
        self.keep_aspect = true;
        self
    }

    pub fn with_tensor_name(mut self, name: &str) -> Self {
        self.tensor_name = String::from(name);
        self
    }

    fn accepts(caps: &Caps) -> bool {
        matches!(
            caps,
            Caps::RawVideo {
                format: RawVideoFormat::Rgba8 | RawVideoFormat::Rgb8,
                ..
            }
        )
    }

    fn tensor_size(&self) -> Result<(usize, usize), G2gError> {
        match (self.tensor_width, self.tensor_height) {
            (Some(width), Some(height)) => Ok((width as usize, height as usize)),
            _ => Err(G2gError::NotConfigured),
        }
    }

    // keep-aspect scales a crop to the tensor height and pads the rest of the row
    fn crop_rows(&self, regions: &[PixelRegion]) -> Result<Vec<CropRow>, G2gError> {
        let (tensor_width, tensor_height) = self.tensor_size()?;
        let content_width = |region: &PixelRegion| {
            if !self.keep_aspect {
                return tensor_width;
            }
            let aspect_width = tensor_height as f32 * region.width / region.height;
            (aspect_width.round() as usize).clamp(1, tensor_width)
        };
        Ok(regions
            .iter()
            .map(|region| CropRow {
                region: *region,
                content_width: content_width(region),
            })
            .collect())
    }

    fn tensor_shape(&self, rows: usize) -> Result<TensorShape, G2gError> {
        let (tensor_width, tensor_height) = self.tensor_size()?;
        let rows = u32::try_from(rows).map_err(|_| G2gError::CapsMismatch)?;
        TensorShape::from_slice(&[
            rows,
            RGB_CHANNELS as u32,
            tensor_height as u32,
            tensor_width as u32,
        ])
        .ok_or(G2gError::CapsMismatch)
    }

    fn system_values(
        &self,
        pixels: &[u8],
        picture: Picture,
        rows: &[CropRow],
    ) -> Result<Vec<u8>, G2gError> {
        if pixels.len() < picture.width * picture.height * picture.bytes_per_pixel {
            return Err(G2gError::CapsMismatch);
        }
        let (tensor_width, tensor_height) = self.tensor_size()?;
        let plane = tensor_width * tensor_height;
        let mut values = vec![0f32; rows.len() * RGB_CHANNELS * plane];
        for (row, tensor_row) in rows
            .iter()
            .zip(values.chunks_exact_mut(RGB_CHANNELS * plane))
        {
            sample_region(
                pixels,
                picture,
                row,
                (tensor_width, tensor_height),
                &self.normalization,
                tensor_row,
            );
        }
        Ok(f32_le_bytes(values.into_iter()))
    }

    #[cfg(feature = "wgpu")]
    fn crop_on_wgpu(
        &mut self,
        texture: &g2g_core::OwnedWgpuTexture,
        picture: Picture,
        rows: &[CropRow],
    ) -> Result<g2g_core::OwnedWgpuBuffer, G2gError> {
        let category = g2g_core::log::short_type_name::<Self>();
        let Some(owner) = texture
            .keep_alive()
            .as_any()
            .downcast_ref::<g2g_plugins::gpu::WgpuTextureKeepAlive>()
        else {
            g2g_core::g2g_error!(
                g2g_core::log::Target::category(category),
                "crops RGBA wgpu textures, so put wgpucolorconvert in front of a decoder's NV12 texture"
            );
            return Err(G2gError::UnsupportedDomain);
        };
        let source = owner.texture();
        let fits = source.format() == ::wgpu::TextureFormat::Rgba8Unorm
            && source.width() as usize == picture.width
            && source.height() as usize == picture.height;
        if !fits {
            g2g_core::g2g_error!(
                g2g_core::log::Target::category(category),
                "the texture is {:?} at {}x{}, not Rgba8Unorm at the caps' {}x{}",
                source.format(),
                source.width(),
                source.height(),
                picture.width,
                picture.height
            );
            return Err(G2gError::CapsMismatch);
        }
        let tensor_size = self.tensor_size()?;
        self.wgpu_crop
            .get_or_insert_with(|| wgpu_crop::WgpuCrop::new(owner.device(), owner.queue()))
            .crop(source, rows, tensor_size, &self.normalization)
    }

    fn crop(
        &mut self,
        domain: &MemoryDomain,
        picture: Picture,
        rows: &[CropRow],
    ) -> Result<TensorMemory, G2gError> {
        match domain {
            #[cfg(feature = "wgpu")]
            MemoryDomain::WgpuTexture(texture) => self
                .crop_on_wgpu(texture, picture, rows)
                .map(TensorMemory::WgpuBuffer),
            #[cfg(feature = "hip")]
            MemoryDomain::Hip(buffer) => {
                let tensor_size = self.tensor_size()?;
                hip_crop::HipCrop::on_device_of(&mut self.hip_crop, buffer)?
                    .crop(buffer, picture, rows, tensor_size, &self.normalization)
                    .map(TensorMemory::Hip)
            }
            _ => {
                let pixels =
                    domain.require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                self.system_values(pixels, picture, rows)
                    .map(TensorMemory::System)
            }
        }
    }
}

fn label_regions(
    analytics: &AnalyticsMeta,
    label: u32,
    picture: Picture,
) -> (Vec<PixelRegion>, Vec<usize>) {
    let (picture_width, picture_height) = (picture.width as f32, picture.height as f32);
    let mut regions = Vec::new();
    let mut row_nodes = Vec::new();
    for (index, node) in analytics.nodes.iter().enumerate() {
        let Some((region, region_label)) = PixelRegion::of_box(node, picture_width, picture_height)
        else {
            continue;
        };
        if region_label != label {
            continue;
        }
        // detectors emit boxes thinner than a pixel, and those have no picture to cut
        let croppable = region.width >= 1.0
            && region.height >= 1.0
            && region.centre_x.is_finite()
            && region.centre_y.is_finite()
            && region.angle_radians.is_finite();
        if croppable {
            regions.push(region);
            row_nodes.push(index);
        }
    }
    (regions, row_nodes)
}

fn sample_region(
    pixels: &[u8],
    picture: Picture,
    CropRow {
        region,
        content_width,
    }: &CropRow,
    (tensor_width, tensor_height): (usize, usize),
    normalization: &ChannelNormalization,
    row: &mut [f32],
) {
    let (content_width, plane) = (*content_width, tensor_width * tensor_height);
    let turn = region.angle_sin_cos();
    for y in 0..tensor_height {
        let v = (y as f32 + 0.5) / tensor_height as f32;
        for x in 0..content_width {
            let u = (x as f32 + 0.5) / content_width as f32;
            let (source_x, source_y) = region.picture_point(turn, u, v);
            let rgb = sample_bilinear(pixels, picture, source_x, source_y);
            for channel in 0..RGB_CHANNELS {
                let value = rgb[channel] / U8_FULL_SCALE;
                row[channel * plane + y * tensor_width + x] = (value - normalization.mean[channel])
                    / normalization.standard_deviation[channel];
            }
        }
    }
}

fn sample_bilinear(pixels: &[u8], picture: Picture, x: f32, y: f32) -> [f32; RGB_CHANNELS] {
    let max_x = (picture.width - 1) as f32;
    let max_y = (picture.height - 1) as f32;
    // pixel centres sit at half-integer positions
    let x = (x - 0.5).clamp(0.0, max_x);
    let y = (y - 0.5).clamp(0.0, max_y);
    let (left, top) = (x.floor() as usize, y.floor() as usize);
    let right = (left + 1).min(picture.width - 1);
    let bottom = (top + 1).min(picture.height - 1);
    let (fraction_x, fraction_y) = (x - left as f32, y - top as f32);
    let at = |column: usize, line: usize, channel: usize| {
        f32::from(pixels[(line * picture.width + column) * picture.bytes_per_pixel + channel])
    };
    let mut rgb = [0f32; RGB_CHANNELS];
    for (channel, value) in rgb.iter_mut().enumerate() {
        let upper =
            at(left, top, channel) * (1.0 - fraction_x) + at(right, top, channel) * fraction_x;
        let lower = at(left, bottom, channel) * (1.0 - fraction_x)
            + at(right, bottom, channel) * fraction_x;
        *value = upper * (1.0 - fraction_y) + lower * fraction_y;
    }
    rgb
}

fn parse_channel_values(text: &str) -> Result<[f32; RGB_CHANNELS], PropError> {
    let values = text
        .split(',')
        .map(|part| part.trim().parse::<f32>().map_err(|_| PropError::Value))
        .collect::<Result<Vec<f32>, PropError>>()?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(PropError::Value);
    }
    match values.as_slice() {
        [one] => Ok([*one; RGB_CHANNELS]),
        [red, green, blue] => Ok([*red, *green, *blue]),
        _ => Err(PropError::Value),
    }
}

fn format_channel_values(values: [f32; RGB_CHANNELS]) -> String {
    values
        .iter()
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

impl AsyncElement for VideoTensorPreproc {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if Self::accepts(upstream_caps) {
            Ok(upstream_caps.clone())
        } else {
            Err(G2gError::CapsMismatch)
        }
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| {
            if Self::accepts(input) {
                CapsSet::one(input.clone())
            } else {
                CapsSet::from_alternatives(Vec::new())
            }
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.tensor_size()?;
        let Caps::RawVideo {
            format,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        let bytes_per_pixel = match format {
            RawVideoFormat::Rgba8 => 4,
            RawVideoFormat::Rgb8 => 3,
            _ => return Err(G2gError::CapsMismatch),
        };
        if *width == 0 || *height == 0 {
            return Err(G2gError::CapsMismatch);
        }
        self.picture = Some(Picture {
            bytes_per_pixel,
            width: *width as usize,
            height: *height as usize,
        });
        Ok(ConfigureOutcome::Accepted)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        PREPROC_PROPS
    }

    fn input_domains(&self) -> DomainSet {
        let domains = DomainSet::only(MemoryDomainKind::System);
        #[cfg(feature = "wgpu")]
        let domains = domains.with(MemoryDomainKind::WgpuTexture);
        #[cfg(feature = "hip")]
        let domains = domains.with(MemoryDomainKind::Hip);
        domains
    }

    fn output_domain_follows_input(&self) -> bool {
        true
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "width" | "height" => {
                let size = value.as_uint().ok_or(PropError::Type)?;
                let size = u32::try_from(size).map_err(|_| PropError::Value)?;
                if size == 0 {
                    return Err(PropError::Value);
                }
                if name == "width" {
                    self.tensor_width = Some(size);
                } else {
                    self.tensor_height = Some(size);
                }
            }
            "label" => {
                let label = value.as_uint().ok_or(PropError::Type)?;
                self.label = Some(u32::try_from(label).map_err(|_| PropError::Value)?);
            }
            "keep-aspect" => self.keep_aspect = value.as_bool().ok_or(PropError::Type)?,
            "mean" => {
                self.normalization.mean =
                    parse_channel_values(value.as_str().ok_or(PropError::Type)?)?;
            }
            "std" => {
                let deviation = parse_channel_values(value.as_str().ok_or(PropError::Type)?)?;
                if deviation.contains(&0.0) {
                    return Err(PropError::Value);
                }
                self.normalization.standard_deviation = deviation;
            }
            "tensor-name" => {
                self.tensor_name = String::from(value.as_str().ok_or(PropError::Type)?);
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "width" => self.tensor_width.map(|size| PropValue::Uint(size.into())),
            "height" => self.tensor_height.map(|size| PropValue::Uint(size.into())),
            "label" => self.label.map(|label| PropValue::Uint(label.into())),
            "keep-aspect" => Some(PropValue::Bool(self.keep_aspect)),
            "mean" => Some(PropValue::Str(format_channel_values(
                self.normalization.mean,
            ))),
            "std" => Some(PropValue::Str(format_channel_values(
                self.normalization.standard_deviation,
            ))),
            "tensor-name" => Some(PropValue::Str(self.tensor_name.clone())),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(mut frame) => {
                    let picture = self.picture.ok_or(G2gError::NotConfigured)?;
                    let (regions, row_nodes) = match (self.label, frame.meta.get::<AnalyticsMeta>())
                    {
                        (None, _) => (
                            vec![PixelRegion::whole_picture(
                                picture.width as f32,
                                picture.height as f32,
                            )],
                            Vec::new(),
                        ),
                        (Some(label), Some(analytics)) => label_regions(analytics, label, picture),
                        (Some(_), None) => (Vec::new(), Vec::new()),
                    };
                    if regions.is_empty() {
                        out.push(PipelinePacket::DataFrame(frame)).await?;
                        return Ok(());
                    }
                    let rows = self.crop_rows(&regions)?;
                    let tensor = NamedTensor {
                        name: self.tensor_name.clone(),
                        dtype: TensorDType::F32,
                        shape: self.tensor_shape(rows.len())?,
                        layout: TensorLayout::Nchw,
                        data: self.crop(&frame.domain, picture, &rows)?,
                        row_nodes,
                    };
                    attach_tensors(&mut frame.meta, [tensor]);
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                // g2g's transform arm sends this element its own solved output caps.
                PipelinePacket::CapsChanged(caps) => {
                    out.push(PipelinePacket::CapsChanged(caps)).await?;
                }
                // The runner's transform arm forwards EOS.
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

static PREPROC_PROPS: &[PropertySpec] = &[
    PropertySpec::new("width", PropKind::Uint, "tensor width in pixels, required"),
    PropertySpec::new(
        "height",
        PropKind::Uint,
        "tensor height in pixels, required",
    ),
    PropertySpec::new(
        "label",
        PropKind::Uint,
        "class of the detections to crop, one tensor row each; unset means the whole frame",
    ),
    PropertySpec::new(
        "keep-aspect",
        PropKind::Bool,
        "scale each crop to the tensor height at its own aspect ratio and pad the right with zeros",
    ),
    PropertySpec::new(
        "mean",
        PropKind::Str,
        "per-channel mean subtracted from value/255, one value or three comma-separated",
    ),
    PropertySpec::new(
        "std",
        PropKind::Str,
        "per-channel standard deviation the centred value is divided by, one value or three",
    ),
    PropertySpec::new(
        "tensor-name",
        PropKind::Str,
        "name the tensor is attached under",
    ),
];

#[cfg(feature = "launch")]
impl g2g_core::PadTemplates for VideoTensorPreproc {
    fn pad_templates() -> Vec<g2g_core::PadTemplate> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::frame::Frame;
    use g2g_core::memory::{MemoryDomain, SystemSlice};
    use g2g_core::{
        BBox, Colorimetry, FrameTiming, Interlace, ObjectDetection, OrientedDetection, PixelAspect,
        PushOutcome, Rate,
    };

    #[derive(Default)]
    struct FrameSink {
        frames: Vec<Frame>,
    }

    impl OutputSink for FrameSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
                self.frames.push(frame);
            }
            core::task::Poll::Ready(Ok(PushOutcome::Accepted))
        }
    }

    fn rgba_caps(width: u32, height: u32) -> Caps {
        Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate: Rate::Any,
            interlace: Interlace::Progressive,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        }
    }

    fn rgba_frame(width: usize, height: usize, pixel: impl Fn(usize, usize) -> [u8; 4]) -> Frame {
        let mut bytes = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                bytes.extend_from_slice(&pixel(x, y));
            }
        }
        Frame {
            domain: MemoryDomain::System(SystemSlice::from_boxed(bytes.into_boxed_slice())),
            timing: FrameTiming::default(),
            sequence: 0,
            meta: Default::default(),
        }
    }

    fn detection(label: u32, bbox: BBox) -> AnalyticsNode {
        AnalyticsNode::Detection(ObjectDetection {
            bbox,
            label,
            confidence: 0.9,
        })
    }

    async fn run(preproc: &mut VideoTensorPreproc, caps: Caps, frame: Frame) -> Frame {
        preproc.configure_pipeline(&caps).unwrap();
        let mut sink = FrameSink::default();
        preproc
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .unwrap();
        sink.frames.pop().expect("frame forwarded")
    }

    fn tensor_values(frame: &Frame, name: &str) -> (Vec<u32>, Vec<f32>, Vec<usize>) {
        let tensor = frame
            .meta
            .get::<g2g_core::TensorMeta>()
            .and_then(|tensors| tensors.get(name))
            .expect("tensor attached");
        let TensorMemory::System(bytes) = &tensor.data else {
            panic!("the CPU path leaves the tensor in system memory");
        };
        let values = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        (
            tensor.shape.dims().to_vec(),
            values,
            tensor.row_nodes.clone(),
        )
    }

    #[tokio::test]
    async fn crops_each_detection_of_the_label_into_its_own_row() {
        // left half red, right half blue
        let mut frame = rgba_frame(8, 4, |x, _| {
            if x < 4 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 255]
            }
        });
        let mut analytics = AnalyticsMeta::new();
        let right_half = BBox {
            x: 0.5,
            y: 0.0,
            w: 0.5,
            h: 1.0,
        };
        let left_half = BBox {
            x: 0.0,
            y: 0.0,
            w: 0.5,
            h: 1.0,
        };
        analytics.push(detection(1, right_half));
        analytics.push(detection(0, right_half));
        analytics.push(detection(0, left_half));
        frame.meta.attach(analytics);

        let mut preproc = VideoTensorPreproc::new()
            .with_tensor_size(2, 2)
            .with_label(0)
            .with_tensor_name("crops");
        let out = run(&mut preproc, rgba_caps(8, 4), frame).await;

        let (dims, values, row_nodes) = tensor_values(&out, "crops");
        assert_eq!(dims, vec![2, 3, 2, 2]);
        assert_eq!(
            row_nodes,
            vec![1, 2],
            "label 1 is skipped, rows follow node order"
        );
        let plane = 4;
        let row = 3 * plane;
        assert!(
            values[..plane].iter().all(|v| *v == 0.0),
            "row 0 red plane is empty"
        );
        assert!(
            values[2 * plane..row].iter().all(|v| *v == 1.0),
            "row 0 is blue"
        );
        assert!(
            values[row..row + plane].iter().all(|v| *v == 1.0),
            "row 1 is red"
        );
    }

    #[tokio::test]
    async fn a_quarter_turned_box_reads_along_the_picture_columns() {
        // red rises with the row, so a box turned by 90 degrees sees it rise along x
        let mut frame = rgba_frame(4, 4, |_, y| [(y * 60) as u8, 0, 0, 255]);
        let mut analytics = AnalyticsMeta::new();
        analytics.push(AnalyticsNode::OrientedDetection(OrientedDetection {
            cx: 0.5,
            cy: 0.5,
            w: 1.0,
            h: 0.25,
            angle_radians: core::f32::consts::FRAC_PI_2,
            label: 0,
            confidence: 0.9,
        }));
        frame.meta.attach(analytics);

        let mut preproc = VideoTensorPreproc::new()
            .with_tensor_size(4, 1)
            .with_label(0);
        let out = run(&mut preproc, rgba_caps(4, 4), frame).await;

        let (_, values, _) = tensor_values(&out, "");
        let red: Vec<f32> = values[..4].iter().map(|v| (v * 255.0).round()).collect();
        assert_eq!(red, vec![0.0, 60.0, 120.0, 180.0]);
    }

    #[tokio::test]
    async fn keep_aspect_pads_the_right_of_a_narrow_crop_with_zeros() {
        let mut frame = rgba_frame(8, 4, |_, _| [255, 255, 255, 255]);
        let mut analytics = AnalyticsMeta::new();
        // 4 x 2 pixels, half as tall as it is wide
        analytics.push(detection(
            0,
            BBox {
                x: 0.0,
                y: 0.0,
                w: 0.5,
                h: 0.5,
            },
        ));
        frame.meta.attach(analytics);

        let mut preproc = VideoTensorPreproc::new()
            .with_tensor_size(8, 2)
            .with_label(0)
            .with_keep_aspect();
        let out = run(&mut preproc, rgba_caps(8, 4), frame).await;

        let (_, values, _) = tensor_values(&out, "");
        let first_line = &values[..8];
        assert_eq!(first_line, &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[tokio::test]
    async fn mean_and_std_normalize_every_channel() {
        let frame = rgba_frame(2, 2, |_, _| [255, 0, 255, 255]);
        let mut preproc = VideoTensorPreproc::new().with_tensor_size(2, 2);
        preproc
            .set_property("mean", PropValue::Str("0.5".into()))
            .unwrap();
        preproc
            .set_property("std", PropValue::Str("0.5,0.5,0.25".into()))
            .unwrap();
        let out = run(&mut preproc, rgba_caps(2, 2), frame).await;

        let (dims, values, row_nodes) = tensor_values(&out, "");
        assert_eq!(dims, vec![1, 3, 2, 2], "no label means one whole-frame row");
        assert!(row_nodes.is_empty());
        assert_eq!(&values[..4], &[1.0; 4]);
        assert_eq!(&values[4..8], &[-1.0; 4]);
        assert_eq!(&values[8..], &[2.0; 4]);
    }

    #[tokio::test]
    async fn a_frame_without_the_label_passes_through_without_a_tensor() {
        let mut frame = rgba_frame(2, 2, |_, _| [0, 0, 0, 255]);
        let mut analytics = AnalyticsMeta::new();
        analytics.push(detection(
            3,
            BBox {
                x: 0.0,
                y: 0.0,
                w: 1.0,
                h: 1.0,
            },
        ));
        frame.meta.attach(analytics);
        let mut preproc = VideoTensorPreproc::new()
            .with_tensor_size(2, 2)
            .with_label(0);
        let out = run(&mut preproc, rgba_caps(2, 2), frame).await;
        assert!(out.meta.get::<g2g_core::TensorMeta>().is_none());
    }

    #[test]
    fn a_zero_standard_deviation_is_refused() {
        let mut preproc = VideoTensorPreproc::new();
        assert_eq!(
            preproc.set_property("std", PropValue::Str("1,0,1".into())),
            Err(PropError::Value)
        );
    }

    #[test]
    fn configure_fails_without_a_tensor_size() {
        let mut preproc = VideoTensorPreproc::new();
        assert!(matches!(
            preproc.configure_pipeline(&rgba_caps(4, 4)),
            Err(G2gError::NotConfigured)
        ));
    }
}
