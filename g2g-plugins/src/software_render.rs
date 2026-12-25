// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;

use g2g_core::{Caps, Colorimetry, G2gError, MemoryDomain, RawVideoFormat};

use crate::colorspace::LightTransform;
use crate::display_aspect::{letterbox, ViewportRectangle};
use crate::hdr_to_sdr::HdrSource;
use crate::videoconvert::display::DisplayInput;
use crate::videoscale::{scale, ScaleMethod};
use crate::{FilledRectangle, OverlayImage};

const BYTES_PER_PIXEL: usize = 4;
const OPAQUE_BLACK: [u8; 4] = [0, 0, 0, 255];

#[derive(Debug)]
pub struct SoftwareTarget<'a> {
    pixels: &'a mut [u8],
    width: u32,
    height: u32,
}

impl<'a> SoftwareTarget<'a> {
    pub fn new(pixels: &'a mut [u8], width: u32, height: u32) -> Self {
        // rows are tightly packed RGBA, top row first
        assert_eq!(
            pixels.len(),
            width as usize * height as usize * BYTES_PER_PIXEL,
            "a {width}x{height} software target needs {} bytes",
            width as usize * height as usize * BYTES_PER_PIXEL
        );
        Self {
            pixels,
            width,
            height,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    fn pixel(&mut self, x: usize, y: usize) -> &mut [u8] {
        let start = (y * self.width as usize + x) * BYTES_PER_PIXEL;
        &mut self.pixels[start..start + BYTES_PER_PIXEL]
    }
}

#[derive(Debug, Default)]
pub struct SoftwareVideoRenderer {
    input: Option<DisplayInput>,
    stream_peak_nits: Option<f32>,
    tone_map: Option<SourceToneMap>,
    scale_method: ScaleMethod,
}

#[derive(Debug)]
struct SourceToneMap {
    source: HdrSource,
    light: Box<LightTransform>,
}

impl SoftwareVideoRenderer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn configure(&mut self, absolute_caps: &Caps) -> Result<(), G2gError> {
        self.input = Some(DisplayInput::from_caps(
            absolute_caps,
            &[RawVideoFormat::Rgba8],
        )?);
        Ok(())
    }

    // the peak PQ video is graded to, `None` when the stream does not carry it
    pub fn set_stream_peak_nits(&mut self, stream_peak_nits: Option<f32>) {
        self.stream_peak_nits = stream_peak_nits;
    }

    pub fn set_scale_method(&mut self, scale_method: ScaleMethod) {
        self.scale_method = scale_method;
    }

    fn adopt_hdr_source(&mut self, colorimetry: Colorimetry) -> Result<(), G2gError> {
        let source = HdrSource::of(colorimetry, self.stream_peak_nits);
        if self.tone_map.as_ref().map(|built| built.source) == source {
            return Ok(());
        }
        self.tone_map = match source {
            Some(source) => Some(SourceToneMap {
                source,
                light: source.light_transform()?,
            }),
            None => None,
        };
        Ok(())
    }

    pub fn draw(
        &mut self,
        frame: &MemoryDomain,
        target: &mut SoftwareTarget<'_>,
    ) -> Result<ViewportRectangle, G2gError> {
        let input = self.input.ok_or(G2gError::NotConfigured)?;
        let bytes = frame.as_system_slice().ok_or(G2gError::UnsupportedDomain)?;
        self.adopt_hdr_source(input.colorimetry)?;
        let mut converted = input.convert_frame(bytes)?;
        if let Some(SourceToneMap { light, .. }) = &self.tone_map {
            let rgba = converted.get_or_insert_with(|| bytes.into());
            for [red, green, blue, _] in rgba.as_chunks_mut::<BYTES_PER_PIXEL>().0 {
                let (r, g, b) = light.apply((*red).into(), (*green).into(), (*blue).into());
                (*red, *green, *blue) = (r as u8, g as u8, b as u8);
            }
        }
        let rgba = converted.as_deref().unwrap_or(bytes);
        let viewport = letterbox(
            input.width,
            input.height,
            input.pixel_aspect,
            target.width,
            target.height,
        );
        Self::clear(target);
        let scaled = scale(
            rgba,
            RawVideoFormat::Rgba8,
            self.scale_method,
            input.width as usize,
            input.height as usize,
            viewport.width as usize,
            viewport.height as usize,
        );
        let row_bytes = viewport.width as usize * BYTES_PER_PIXEL;
        for (row, source) in scaled.chunks_exact(row_bytes).enumerate() {
            let start = ((viewport.y as usize + row) * target.width as usize + viewport.x as usize)
                * BYTES_PER_PIXEL;
            target.pixels[start..start + row_bytes].copy_from_slice(source);
        }
        Ok(viewport)
    }

    pub fn clear(target: &mut SoftwareTarget<'_>) {
        for pixel in target.pixels.as_chunks_mut::<BYTES_PER_PIXEL>().0 {
            *pixel = OPAQUE_BLACK;
        }
    }

    pub fn draw_rectangles(rectangles: &[FilledRectangle], target: &mut SoftwareTarget<'_>) {
        for rectangle in rectangles {
            let columns = covered_pixels(rectangle.x, rectangle.width, target.width);
            let rows = covered_pixels(rectangle.y, rectangle.height, target.height);
            let [red, green, blue, alpha] = rectangle.rgba;
            for y in rows {
                for x in columns.clone() {
                    let pixel = target.pixel(x, y);
                    for (channel, colour) in pixel.iter_mut().zip([red, green, blue]) {
                        *channel = straight_over(colour, *channel, alpha);
                    }
                    pixel[3] = premultiplied_over(alpha, pixel[3], alpha);
                }
            }
        }
    }

    pub fn draw_image(image: &OverlayImage, target: &mut SoftwareTarget<'_>) {
        let placement = image.placement;
        let stretched;
        let rgba = if (image.width, image.height) == (placement.width, placement.height) {
            &image.rgba[..]
        } else {
            stretched = scale(
                &image.rgba,
                RawVideoFormat::Rgba8,
                ScaleMethod::Bilinear,
                image.width as usize,
                image.height as usize,
                placement.width as usize,
                placement.height as usize,
            );
            &stretched[..]
        };
        let right = (placement.x + placement.width).min(target.width);
        let bottom = (placement.y + placement.height).min(target.height);
        for y in placement.y..bottom {
            for x in placement.x..right {
                let source_start = (((y - placement.y) * placement.width + (x - placement.x))
                    as usize)
                    * BYTES_PER_PIXEL;
                let source = &rgba[source_start..source_start + BYTES_PER_PIXEL];
                let alpha = source[3];
                let pixel = target.pixel(x as usize, y as usize);
                for (channel, &colour) in pixel.iter_mut().zip(source) {
                    *channel = premultiplied_over(colour, *channel, alpha);
                }
            }
        }
    }
}

fn covered_pixels(start: f32, length: f32, extent: u32) -> core::ops::Range<usize> {
    // GL fills the pixels whose centres lie inside the rectangle
    let first = (start - 0.5).ceil().clamp(0.0, extent as f32) as usize;
    let end = (start + length - 0.5).ceil().clamp(0.0, extent as f32) as usize;
    first..end.max(first)
}

fn straight_over(source: u8, destination: u8, alpha: u8) -> u8 {
    // GL's SRC_ALPHA, ONE_MINUS_SRC_ALPHA blend
    let alpha = u32::from(alpha);
    ((u32::from(source) * alpha + u32::from(destination) * (255 - alpha) + 127) / 255) as u8
}

fn premultiplied_over(source: u8, destination: u8, alpha: u8) -> u8 {
    // GL's ONE, ONE_MINUS_SRC_ALPHA blend
    let kept = (u32::from(destination) * (255 - u32::from(alpha)) + 127) / 255;
    (u32::from(source) + kept).min(255) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::sync::Arc;
    use alloc::vec;
    use g2g_core::memory::SystemSlice;
    use g2g_core::{AspectRatio, Colorimetry, Dim, Interlace, PixelAspect, Rate};

    fn caps(format: RawVideoFormat, width: u32, height: u32) -> Caps {
        Caps::RawVideo {
            format,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate: Rate::Any,
            interlace: Interlace::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Exact(AspectRatio::new(1, 1).expect("nonzero")),
        }
    }

    fn pixel_at(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let start = ((y * width + x) as usize) * BYTES_PER_PIXEL;
        pixels[start..start + BYTES_PER_PIXEL].try_into().unwrap()
    }

    #[test]
    fn a_white_i420_frame_lands_letterboxed_between_black_bars() {
        let (width, height) = (4, 2);
        let mut frame = vec![235; width * height];
        frame.extend(vec![128; width * height / 2]);
        let mut renderer = SoftwareVideoRenderer::new();
        renderer
            .configure(&caps(RawVideoFormat::I420, width as u32, height as u32))
            .unwrap();
        let mut pixels = vec![7; 8 * 2 * BYTES_PER_PIXEL];
        let mut target = SoftwareTarget::new(&mut pixels, 8, 2);

        let picture = renderer
            .draw(
                &MemoryDomain::System(SystemSlice::from_boxed(frame.into_boxed_slice())),
                &mut target,
            )
            .unwrap();

        assert_eq!(
            picture,
            ViewportRectangle {
                x: 2,
                y: 0,
                width: 4,
                height: 2
            }
        );
        for y in 0..2 {
            assert_eq!(pixel_at(&pixels, 8, 0, y), OPAQUE_BLACK);
            assert_eq!(pixel_at(&pixels, 8, 7, y), OPAQUE_BLACK);
            assert_eq!(pixel_at(&pixels, 8, 3, y), [255, 255, 255, 255]);
        }
    }

    #[test]
    fn a_frame_before_configure_is_refused() {
        let mut pixels = vec![0; BYTES_PER_PIXEL];
        let mut target = SoftwareTarget::new(&mut pixels, 1, 1);
        let frame = MemoryDomain::System(SystemSlice::from_boxed(vec![0; 4].into_boxed_slice()));
        assert_eq!(
            SoftwareVideoRenderer::new().draw(&frame, &mut target),
            Err(G2gError::NotConfigured)
        );
    }

    #[test]
    fn a_half_transparent_rectangle_blends_over_the_pixels_whose_centres_it_covers() {
        let mut pixels = OPAQUE_BLACK.repeat(4);
        let mut target = SoftwareTarget::new(&mut pixels, 4, 1);
        let rectangle = FilledRectangle {
            x: 0.6,
            y: 0.0,
            width: 2.0,
            height: 1.0,
            rgba: [255, 0, 0, 128],
        };

        SoftwareVideoRenderer::draw_rectangles(&[rectangle], &mut target);

        assert_eq!(pixel_at(&pixels, 4, 0, 0), OPAQUE_BLACK);
        assert_eq!(pixel_at(&pixels, 4, 1, 0), [128, 0, 0, 255]);
        assert_eq!(pixel_at(&pixels, 4, 2, 0), [128, 0, 0, 255]);
        assert_eq!(pixel_at(&pixels, 4, 3, 0), OPAQUE_BLACK);
    }

    #[test]
    fn a_premultiplied_image_blends_over_its_placement_only() {
        let mut pixels = [200, 200, 200, 255].repeat(3);
        let mut target = SoftwareTarget::new(&mut pixels, 3, 1);
        let image = OverlayImage {
            placement: ViewportRectangle {
                x: 1,
                y: 0,
                width: 1,
                height: 1,
            },
            width: 1,
            height: 1,
            rgba: Arc::from([50u8, 0, 0, 128]),
            generation: 1,
        };

        SoftwareVideoRenderer::draw_image(&image, &mut target);

        assert_eq!(pixel_at(&pixels, 3, 0, 0), [200, 200, 200, 255]);
        assert_eq!(pixel_at(&pixels, 3, 1, 0), [50 + 100, 100, 100, 255]);
        assert_eq!(pixel_at(&pixels, 3, 2, 0), [200, 200, 200, 255]);
    }

    // the matrix and the light transform each round to 8 bits, and one PQ code is up to four BT.709 codes
    const STANDARD_TOLERANCE: i32 = 6;

    #[test]
    fn hdr_patches_are_tone_mapped_to_sdr() {
        use crate::hdr_patches::{
            assert_patches, colorspace_codes, patches_caps, patches_frame, standard_codes,
            HDR_CASES, PATCHES_HEIGHT, PATCHES_WIDTH,
        };
        let mut renderer = SoftwareVideoRenderer::new();
        for (colorimetry, peak) in HDR_CASES {
            for format in [
                RawVideoFormat::P010,
                RawVideoFormat::Nv12,
                RawVideoFormat::Rgba8,
            ] {
                renderer
                    .configure(&patches_caps(format, colorimetry))
                    .unwrap();
                renderer.set_stream_peak_nits(peak);
                let mut pixels =
                    vec![0; (PATCHES_WIDTH * PATCHES_HEIGHT) as usize * BYTES_PER_PIXEL];
                let mut target = SoftwareTarget::new(&mut pixels, PATCHES_WIDTH, PATCHES_HEIGHT);
                renderer.draw(&patches_frame(format), &mut target).unwrap();
                assert_patches(
                    &pixels,
                    &standard_codes(format, colorimetry, peak),
                    STANDARD_TOLERANCE,
                    format_args!("software {format:?} {peak:?} against the standards"),
                );
                if format != RawVideoFormat::P010 {
                    assert_patches(
                        &pixels,
                        &colorspace_codes(colorimetry, peak),
                        0,
                        format_args!("software {format:?} {peak:?} against colorspace"),
                    );
                }
            }
        }
    }

    #[test]
    fn sdr_video_is_drawn_without_a_light_transform() {
        let mut renderer = SoftwareVideoRenderer::new();
        let codes = [16u8, 90, 180, 235];
        let mut frame = codes.repeat(2);
        frame.extend([100, 160, 100, 160]);
        for colorimetry in [Colorimetry::BT709, Colorimetry::BT2020] {
            let mut sdr_caps = caps(RawVideoFormat::Nv12, 4, 2);
            if let Caps::RawVideo { colorimetry: c, .. } = &mut sdr_caps {
                *c = colorimetry;
            }
            renderer.configure(&sdr_caps).unwrap();
            renderer.set_stream_peak_nits(Some(4000.0));
            let mut pixels = vec![0; 4 * 2 * BYTES_PER_PIXEL];
            let domain =
                MemoryDomain::System(SystemSlice::from_boxed(frame.clone().into_boxed_slice()));
            renderer
                .draw(&domain, &mut SoftwareTarget::new(&mut pixels, 4, 2))
                .unwrap();
            let matrix = crate::yuvmatrix::YuvRgbMatrix::new(colorimetry);
            for (x, code) in codes.into_iter().enumerate() {
                let (r, g, b) = matrix.yuv_to_rgb(code.into(), 100, 160);
                assert_eq!(
                    pixel_at(&pixels, 4, x as u32, 0),
                    [r as u8, g as u8, b as u8, 255]
                );
            }
        }
    }

    // two roundings to 8 bits, the conversion's and the scaler's
    const SCALED_TOLERANCE: f64 = 1.5;

    fn draw_scaled(
        frame: &crate::lanczos_cases::DetailedFrame,
        target_size: (u32, u32),
        scale_method: ScaleMethod,
    ) -> alloc::vec::Vec<u8> {
        let mut renderer = SoftwareVideoRenderer::new();
        renderer.configure(&frame.caps).unwrap();
        renderer.set_stream_peak_nits(frame.stream_peak_nits);
        renderer.set_scale_method(scale_method);
        let (width, height) = target_size;
        let mut pixels = vec![7; (width * height) as usize * BYTES_PER_PIXEL];
        let mut target = SoftwareTarget::new(&mut pixels, width, height);
        renderer.draw(&frame.domain(), &mut target).unwrap();
        pixels
    }

    #[test]
    fn lanczos_scales_the_shown_picture_as_its_formula() {
        use crate::lanczos_cases::{assert_scaled, DrawnVideo};
        assert_scaled(
            "software",
            |video| match video {
                DrawnVideo::PqRgba => STANDARD_TOLERANCE.into(),
                _ => SCALED_TOLERANCE,
            },
            |frame, case| draw_scaled(frame, case.target, ScaleMethod::Lanczos),
        );
    }

    #[test]
    fn a_picture_at_its_size_is_the_same_with_either_method() {
        use crate::lanczos_cases::{DetailedFrame, DrawnVideo};
        let size = (24, 16);
        for video in [DrawnVideo::Rgba, DrawnVideo::Nv12, DrawnVideo::PqRgba] {
            let frame = DetailedFrame::new(video, size);
            assert_eq!(
                draw_scaled(&frame, size, ScaleMethod::Lanczos),
                draw_scaled(&frame, size, ScaleMethod::Bilinear)
            );
        }
    }
}
