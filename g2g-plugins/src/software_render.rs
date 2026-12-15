// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::{Caps, G2gError, MemoryDomain, RawVideoFormat};

use crate::display_aspect::{letterbox, ViewportRectangle};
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

    pub fn draw(
        &mut self,
        frame: &MemoryDomain,
        target: &mut SoftwareTarget<'_>,
    ) -> Result<ViewportRectangle, G2gError> {
        let input = self.input.ok_or(G2gError::NotConfigured)?;
        let bytes = frame.as_system_slice().ok_or(G2gError::UnsupportedDomain)?;
        let converted = input.convert_frame(bytes)?;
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
            ScaleMethod::Bilinear,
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
}
