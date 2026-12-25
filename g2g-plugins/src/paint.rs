// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared software-blend primitive for the CPU overlays and compositor.
//! Integer source-over, no float intrinsics, `no_std` baseline.

#[cfg(feature = "metadata")]
use alloc::vec::Vec;

#[cfg(feature = "metadata")]
use g2g_core::{meta::PlaneLayout, G2gError};
use g2g_core::{PropError, PropValue};

#[cfg(feature = "analytics")]
use crate::bitmapfont::{glyph, GLYPH_ADVANCE, GLYPH_HEIGHT};
#[cfg(feature = "metadata")]
use crate::{pixel::chroma_420_size, yuvmatrix::YuvRgbMatrix};

pub(crate) fn rgba_from_argb(argb: u32) -> [u8; 4] {
    argb.rotate_left(8).to_be_bytes()
}

pub(crate) fn argb_from_rgba(rgba: [u8; 4]) -> u32 {
    u32::from_be_bytes(rgba).rotate_right(8)
}

/// A packed `0xAARRGGBB` colour property as the `[R, G, B, A]` the blend takes.
pub(crate) fn color_property(value: &PropValue) -> Result<[u8; 4], PropError> {
    let argb = value.as_uint().ok_or(PropError::Type)?;
    u32::try_from(argb)
        .map(rgba_from_argb)
        .map_err(|_| PropError::Value)
}

/// The inverse of [`color_property`], for `get_property`.
pub(crate) fn color_value(rgba: [u8; 4]) -> PropValue {
    PropValue::Uint(argb_from_rgba(rgba).into())
}

/// Source-over blend of one RGBA `src` pixel onto `canvas` at byte offset `d`,
/// modulating the source alpha by `galpha` (0..=255). Both sides and the result
/// are straight alpha, so a canvas that starts transparent keeps the colours
/// drawn on it. Integer math, no bounds check: callers clip `d` into the canvas.
#[inline]
pub(crate) fn blend_px(canvas: &mut [u8], d: usize, src: [u8; 4], galpha: u8) {
    let alpha = (src[3] as u32 * galpha as u32 + 127) / 255;
    if alpha == 0 {
        return;
    }
    let canvas_alpha = canvas[d + 3] as u32;
    if canvas_alpha == 255 {
        for c in 0..3 {
            canvas[d + c] = blend_u8(canvas[d + c], src[c], alpha as u8);
        }
        return;
    }
    let keep = canvas_alpha * (255 - alpha) / 255;
    let out_alpha = alpha + keep;
    for c in 0..3 {
        let sum = src[c] as u32 * alpha + canvas[d + c] as u32 * keep;
        canvas[d + c] = ((sum + out_alpha / 2) / out_alpha) as u8;
    }
    canvas[d + 3] = out_alpha as u8;
}

/// Blend one source sample over a destination sample with scalar alpha (0..=255).
#[inline]
pub(crate) fn blend_u8(dst: u8, src: u8, alpha: u8) -> u8 {
    let a = alpha as u32;
    ((src as u32 * a + dst as u32 * (255 - a) + 127) / 255) as u8
}

// gst's compositor `source` operator: the colour is copied and the alpha scaled by `galpha`
#[inline]
pub(crate) fn source_px(canvas: &mut [u8], d: usize, src: [u8; 4], galpha: u8) {
    canvas[d..d + 3].copy_from_slice(&src[..3]);
    canvas[d + 3] = ((src[3] as u32 * galpha as u32 + 127) / 255) as u8;
}

pub(crate) fn premultiply(layer: &mut [u8]) {
    for pixel in layer.as_chunks_mut::<4>().0 {
        let alpha = pixel[3] as u32;
        if alpha == 0 || alpha == 255 {
            continue;
        }
        for channel in &mut pixel[..3] {
            *channel = ((*channel as u32 * alpha + 127) / 255) as u8;
        }
    }
}

// `layer` has straight alpha, `canvas` is premultiplied
pub(crate) fn stack_layer(canvas: &mut [u8], layer: &mut [u8]) {
    premultiply(layer);
    let pixels = canvas.as_chunks_mut::<4>().0.iter_mut();
    for (dst, src) in pixels.zip(layer.as_chunks::<4>().0) {
        stack_premultiplied(dst, *src);
    }
}

pub(crate) fn stack_premultiplied(dst: &mut [u8], src: [u8; 4]) {
    let inverse = 255 - u16::from(src[3]);
    for (dst, src) in dst.iter_mut().zip(src) {
        let value = u16::from(src) + (u16::from(*dst) * inverse + 127) / 255;
        *dst = value.min(255) as u8;
    }
}

/// Blend a premultiplied source onto a straight-alpha destination.
#[cfg(feature = "metadata")]
pub(crate) fn over_premultiplied(dst: &mut [u8; 4], src: [u8; 4]) {
    let alpha = u32::from(src[3]);
    if alpha == 0 {
        return;
    }
    let keep = u32::from(dst[3]) * (255 - alpha);
    let out_alpha = alpha * 255 + keep;
    for c in 0..3 {
        let color = u32::from(src[c]) * 255 * 255 + u32::from(dst[c]) * keep;
        dst[c] = ((color + out_alpha / 2) / out_alpha).min(255) as u8;
    }
    dst[3] = ((out_alpha + 127) / 255) as u8;
}

/// An RGBA8 pixel buffer plus the geometry needed to clip against it, for the
/// shape and glyph painting the CPU overlays share.
pub(crate) struct Canvas<'a> {
    pub pixels: &'a mut [u8],
    pub width: i32,
    pub height: i32,
}

impl Canvas<'_> {
    /// Source-over blend a filled rectangle, clipped to the canvas.
    pub(crate) fn fill_rect(&mut self, x: i32, y: i32, rw: i32, rh: i32, color: [u8; 4]) {
        self.fill_rect_alpha(x, y, rw, rh, color, u8::MAX);
    }

    /// [`fill_rect`](Self::fill_rect) with the colour's alpha scaled by
    /// `galpha` (0..=255).
    pub(crate) fn fill_rect_alpha(
        &mut self,
        x: i32,
        y: i32,
        rw: i32,
        rh: i32,
        color: [u8; 4],
        galpha: u8,
    ) {
        let columns = x.max(0)..x.saturating_add(rw).min(self.width);
        for py in y.max(0)..y.saturating_add(rh).min(self.height) {
            for px in columns.clone() {
                blend_px(
                    self.pixels,
                    ((py * self.width + px) * 4) as usize,
                    color,
                    galpha,
                );
            }
        }
    }

    /// Blit one 8x8 [`bitmapfont`](crate::bitmapfont) glyph at `(gx, gy)`, each
    /// set bit a `scale` x `scale` block of `color`.
    pub(crate) fn blit_glyph(
        &mut self,
        gx: i32,
        gy: i32,
        scale: i32,
        rows: [u8; 8],
        color: [u8; 4],
    ) {
        for (ry, bits) in rows.iter().enumerate() {
            if *bits == 0 {
                continue;
            }
            for col in 0..8i32 {
                if bits & (0x80 >> col) != 0 {
                    self.fill_rect(
                        gx + col * scale,
                        gy + ry as i32 * scale,
                        scale,
                        scale,
                        color,
                    );
                }
            }
        }
    }
}

#[cfg(feature = "analytics")]
impl Canvas<'_> {
    // output pixels per pixel of the bitmap font
    pub(crate) fn text_scale(&self) -> i32 {
        (self.height / 240).max(1)
    }

    pub(crate) fn draw_text(&mut self, x: i32, y: i32, scale: i32, text: &str, color: [u8; 4]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let mut glyph_x = x;
        for character in text.chars() {
            self.blit_glyph(glyph_x, y, scale, glyph(character), color);
            glyph_x += GLYPH_ADVANCE as i32 * scale;
        }
    }

    /// Blend a square `2 * half + 1` pixels wide centred on a canvas point,
    /// clipped to the canvas.
    pub(crate) fn dot(&mut self, x: i32, y: i32, half: i32, color: [u8; 4], alpha: u8) {
        let side = 2 * half + 1;
        self.fill_rect_alpha(
            x.saturating_sub(half),
            y.saturating_sub(half),
            side,
            side,
            color,
            alpha,
        );
    }

    /// Blend a straight run of `half`-radius squares between two canvas points
    /// (the pixels of Bresenham, integer only for the `no_std` baseline).
    pub(crate) fn segment(
        &mut self,
        from: (i32, i32),
        to: (i32, i32),
        half: i32,
        color: [u8; 4],
        alpha: u8,
    ) {
        let is_wide = to.0.abs_diff(from.0) >= to.1.abs_diff(from.1);
        let across = |(x, y): (i32, i32)| if is_wide { (x, y) } else { (y, x) };
        let ((start, side_start), (end, side_end)) = (across(from), across(to));
        let (extent, _) = across((self.width, self.height));
        let steps = i64::from(end.abs_diff(start));
        let side_steps = u64::from(side_end.abs_diff(side_start));
        let on_canvas = [-half, extent - 1 + half].map(|edge| i64::from(edge) - i64::from(start));
        let [first, last] = match end >= start {
            true => on_canvas,
            false => [-on_canvas[1], -on_canvas[0]],
        };
        for step in first.max(0)..=last.min(steps) {
            // u32 lengths keep the product and its rounding term inside a u64
            let side_step = (step as u64 * side_steps + steps as u64 / 2) / (steps as u64).max(1);
            let along = i64::from(start) + step * i64::from(end.cmp(&start) as i8);
            let side = i64::from(side_start)
                + side_step as i64 * i64::from(side_end.cmp(&side_start) as i8);
            let (x, y) = across((along as i32, side as i32));
            self.dot(x, y, half, color, alpha);
        }
    }

    pub(crate) fn outline_polygon(
        &mut self,
        corners: [(f32, f32); 4],
        thickness: i32,
        color: [u8; 4],
    ) {
        let pixel = |(x, y): (f32, f32)| ((x + 0.5) as i32, (y + 0.5) as i32);
        for (index, corner) in corners.iter().enumerate() {
            let next = corners[(index + 1) % corners.len()];
            self.segment(pixel(*corner), pixel(next), thickness / 2, color, 255);
        }
    }

    pub(crate) fn fill_polygon(&mut self, corners: [(f32, f32); 4], color: [u8; 4]) {
        for y in 0..self.height {
            let middle = y as f32 + 0.5;
            let mut crossed: Option<(f32, f32)> = None;
            for (index, &(from_x, from_y)) in corners.iter().enumerate() {
                let (to_x, to_y) = corners[(index + 1) % corners.len()];
                if (from_y <= middle) == (to_y <= middle) {
                    continue;
                }
                let x = from_x + (middle - from_y) * (to_x - from_x) / (to_y - from_y);
                let (left, right) = crossed.unwrap_or((x, x));
                crossed = Some((left.min(x), right.max(x)));
            }
            if let Some((left, right)) = crossed {
                let last = ((right + 0.5) as i32).saturating_sub(1);
                self.fill_between(((left + 0.5) as i32, y), (last, y), color, None);
            }
        }
    }

    // `rect` is left, top, right and bottom, all inside it
    pub(crate) fn outline_rect(
        &mut self,
        rect: (i32, i32, i32, i32),
        thickness: i32,
        color: [u8; 4],
        dash: Option<i32>,
    ) {
        let (x0, y0, x1, y1) = rect;
        for inset in 0..thickness {
            for y in [y0.saturating_add(inset), y1.saturating_sub(inset)] {
                self.fill_between((x0, y), (x1, y), color, dash);
            }
            for x in [x0.saturating_add(inset), x1.saturating_sub(inset)] {
                self.fill_between((x, y0), (x, y1), color, dash);
            }
        }
    }

    // `from` and `to` are both painted
    pub(crate) fn fill_between(
        &mut self,
        from: (i32, i32),
        to: (i32, i32),
        color: [u8; 4],
        dash: Option<i32>,
    ) {
        for y in from.1.max(0)..=to.1.min(self.height - 1) {
            for x in from.0.max(0)..=to.0.min(self.width - 1) {
                let along = if from.1 == to.1 { x } else { y };
                if dash.is_none_or(|dash| (along / dash) % 2 == 0) {
                    blend_px(self.pixels, ((y * self.width + x) * 4) as usize, color, 255);
                }
            }
        }
    }
}

#[cfg(feature = "analytics")]
pub(crate) fn text_size(text: &str, scale: i32) -> (i32, i32) {
    (
        text.chars().count() as i32 * GLYPH_ADVANCE as i32 * scale,
        GLYPH_HEIGHT as i32 * scale,
    )
}

/// Which matrix a limited-range Y'CrCb palette is converted through. The bitmap
/// subtitle formats carry no colorimetry, so the decoder picks one: DVB is
/// always BT.601, PGS switches on the video height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum YcbcrMatrix {
    Bt601,
    Bt709,
}

/// Limited-range Y'CrCb to RGB, in the fixed-point form a reference subtitle
/// decoder uses, so the rendered colours are bit-identical to one. The
/// coefficients are `round(k * 2^10)` of the full-range gains, i.e. the studio
/// 219 / 224 excursions scaled back out to 0..255.
#[inline]
pub(crate) fn ycbcr_to_rgb(y: u8, cr: u8, cb: u8, matrix: YcbcrMatrix) -> (u8, u8, u8) {
    const SCALE: i32 = 10;
    const HALF: i32 = 1 << (SCALE - 1);
    const Y_GAIN: i32 = 1192; // 255/219

    // (cr->r, cb->g, cr->g, cb->b)
    let (cr_r, cb_g, cr_g, cb_b) = match matrix {
        // 1.40200, 0.34414, 0.71414, 1.77200
        YcbcrMatrix::Bt601 => (1634, 401, 832, 2066),
        // 1.5747, 0.1873, 0.4682, 1.8556
        YcbcrMatrix::Bt709 => (1836, 218, 546, 2163),
    };
    let cb = cb as i32 - 128;
    let cr = cr as i32 - 128;
    let yy = (y as i32 - 16) * Y_GAIN;
    let clip = |v: i32| v.clamp(0, 255) as u8;
    (
        clip((yy + cr_r * cr + HALF) >> SCALE),
        clip((yy - cb_g * cb - cr_g * cr + HALF) >> SCALE),
        clip((yy + cb_b * cb + HALF) >> SCALE),
    )
}

// rgba pixels keep alpha in their fourth byte
#[cfg(feature = "metadata")]
const ALPHA_OF_TWO_PIXELS: u64 = u64::from_ne_bytes([0, 0, 0, 0xFF, 0, 0, 0, 0xFF]);

#[cfg(feature = "metadata")]
fn transparent_pair(pixels: &[u8; 8]) -> bool {
    u64::from_ne_bytes(*pixels) & ALPHA_OF_TWO_PIXELS == 0
}

#[cfg(feature = "metadata")]
fn unpremultiplied(sum: u32, alpha: u32) -> i32 {
    (sum * 255 / alpha) as i32
}

#[cfg(feature = "metadata")]
fn blend_luma(luma: &mut u8, pixel: &[u8; 4], matrix: &YuvRgbMatrix) {
    let alpha = pixel[3];
    if alpha == 0 {
        return;
    }
    let [r, g, b] = [0, 1, 2].map(|c| unpremultiplied(pixel[c] as u32, alpha as u32));
    *luma = blend_u8(*luma, matrix.rgb_to_luma(r, g, b) as u8, alpha);
}

#[cfg(feature = "metadata")]
pub(crate) fn blend_layer_into_nv12(
    layer: &[u8],
    frame: &mut [u8],
    layout: &PlaneLayout,
    (width, height): (usize, usize),
    matrix: &YuvRgbMatrix,
) -> Result<(), G2gError> {
    let layer_rows: Vec<&[u8]> = layer.chunks_exact(width * 4).take(height).collect();
    for (y, layer_row) in layer_rows.iter().enumerate() {
        let range = layout
            .row_range(0, y, width)
            .ok_or(G2gError::CapsMismatch)?;
        let luma_row = frame.get_mut(range).ok_or(G2gError::CapsMismatch)?;
        let (luma_pairs, luma_last) = luma_row.as_chunks_mut::<2>();
        let (layer_pairs, layer_last) = layer_row.as_chunks::<8>();
        for (luma_pair, layer_pair) in luma_pairs.iter_mut().zip(layer_pairs) {
            if transparent_pair(layer_pair) {
                continue;
            }
            for (luma, pixel) in luma_pair.iter_mut().zip(layer_pair.as_chunks::<4>().0) {
                blend_luma(luma, pixel, matrix);
            }
        }
        for (luma, pixel) in luma_last.iter_mut().zip(layer_last.as_chunks::<4>().0) {
            blend_luma(luma, pixel, matrix);
        }
    }
    let (chroma_w, chroma_h) = chroma_420_size(width, height);
    for chroma_y in 0..chroma_h {
        let range = layout
            .row_range(1, chroma_y, 2 * chroma_w)
            .ok_or(G2gError::CapsMismatch)?;
        let chroma_row = frame.get_mut(range).ok_or(G2gError::CapsMismatch)?;
        let rows = &layer_rows[2 * chroma_y..(2 * chroma_y + 2).min(height)];
        for chroma_x in 0..chroma_w {
            let columns = 2 * chroma_x..(2 * chroma_x + 2).min(width);
            let drawn = rows
                .iter()
                .any(|row| match row.as_chunks::<8>().0.get(chroma_x) {
                    Some(pair) => !transparent_pair(pair),
                    None => columns.clone().any(|x| row[x * 4 + 3] != 0),
                });
            if !drawn {
                continue;
            }
            let mut sums = [0u32; 4];
            for row in rows {
                for x in columns.clone() {
                    for (sum, value) in sums.iter_mut().zip(&row[x * 4..][..4]) {
                        *sum += *value as u32;
                    }
                }
            }
            let samples = (rows.len() * columns.len()) as u32;
            let alpha = (sums[3] / samples) as u8;
            let [r, g, b] = [0, 1, 2].map(|c| unpremultiplied(sums[c], sums[3]));
            let (_, u, v) = matrix.rgb_to_yuv(r, g, b);
            let uv = &mut chroma_row[2 * chroma_x..][..2];
            uv[0] = blend_u8(uv[0], u as u8, alpha);
            uv[1] = blend_u8(uv[1], v as u8, alpha);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "analytics")]
    use alloc::vec::Vec;

    #[test]
    fn a_color_property_is_argb_of_32_bits() {
        let half_red = [255, 0, 1, 128];
        assert_eq!(color_value(half_red), PropValue::Uint(0x80FF_0001));
        assert_eq!(color_property(&color_value(half_red)), Ok(half_red));
        assert_eq!(
            color_property(&PropValue::Uint(1 << 32)),
            Err(PropError::Value)
        );
    }

    #[test]
    fn a_rect_hanging_off_the_corner_paints_only_inside() {
        const SIDE: i32 = 3;
        const INK: [u8; 4] = [9, 9, 9, 255];
        let mut pixels = [0u8; (SIDE * SIDE * 4) as usize];
        let mut canvas = Canvas {
            pixels: &mut pixels,
            width: SIDE,
            height: SIDE,
        };
        canvas.fill_rect(-1, -1, 2, 2, INK);
        assert_eq!(pixels[..4], INK);
        assert!(pixels[4..].iter().all(|&byte| byte == 0));
    }

    #[cfg(feature = "analytics")]
    fn drawn_segment(from: (i32, i32), to: (i32, i32), half: i32, side: i32) -> Vec<u8> {
        let mut pixels = alloc::vec![0; (side * side * 4) as usize];
        let mut canvas = Canvas {
            pixels: &mut pixels,
            width: side,
            height: side,
        };
        canvas.segment(from, to, half, [255; 4], 90);
        pixels
    }

    #[cfg(feature = "analytics")]
    #[test]
    fn a_segment_clipped_to_a_small_canvas_has_the_pixels_of_the_whole_one() {
        const WHOLE: i32 = 60;
        const SMALL: i32 = 9;
        const ORIGIN: i32 = 25;
        const ROW_BYTES: usize = (SMALL * 4) as usize;
        let ends = [3, 11, 24, 27, 30, 34, 41, 56];
        let points = ends.map(|x| ends.map(|y| (x, y)));
        let points = points.as_flattened();
        let pairs = points
            .iter()
            .flat_map(|from| points.iter().map(move |to| (*from, *to)));
        for ((from_x, from_y), (to_x, to_y)) in pairs {
            for half in [0, 2] {
                let whole = drawn_segment((from_x, from_y), (to_x, to_y), half, WHOLE);
                let cropped: Vec<u8> = (ORIGIN..ORIGIN + SMALL)
                    .flat_map(|y| &whole[((y * WHOLE + ORIGIN) * 4) as usize..][..ROW_BYTES])
                    .copied()
                    .collect();
                let small = drawn_segment(
                    (from_x - ORIGIN, from_y - ORIGIN),
                    (to_x - ORIGIN, to_y - ORIGIN),
                    half,
                    SMALL,
                );
                assert_eq!(small, cropped, "({from_x}, {from_y}) to ({to_x}, {to_y})");
            }
        }
    }

    #[cfg(feature = "analytics")]
    #[test]
    fn a_segment_between_the_ends_of_the_coordinate_range_is_drawn() {
        const SIDE: i32 = 8;
        let pixels = drawn_segment((i32::MIN, i32::MIN), (i32::MAX, i32::MAX), 0, SIDE);
        for (index, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (index as i32 % SIDE, index as i32 / SIDE);
            assert_eq!(pixel[3] != 0, x == y, "({x}, {y})");
        }
    }

    #[test]
    fn opaque_source_overwrites() {
        let mut buf = [10u8, 20, 30, 255];
        blend_px(&mut buf, 0, [200, 100, 50, 255], 255);
        assert_eq!(buf, [200, 100, 50, 255]);
    }

    #[test]
    fn zero_alpha_leaves_canvas_untouched() {
        let mut buf = [10u8, 20, 30, 255];
        blend_px(&mut buf, 0, [200, 100, 50, 0], 255);
        assert_eq!(buf, [10, 20, 30, 255]);
    }

    #[test]
    fn a_colour_drawn_on_a_transparent_canvas_stays() {
        let mut drawn = [0; 4];
        blend_px(&mut drawn, 0, [200, 100, 40, 128], 255);
        assert_eq!(drawn, [200, 100, 40, 128]);
        // half of the half transparent canvas shows through
        blend_px(&mut drawn, 0, [0, 0, 0, 255], 128);
        assert_eq!(drawn, [66, 33, 13, 191]);
    }

    #[test]
    fn galpha_modulates_source_alpha() {
        // galpha 0 must paint nothing even for an opaque source.
        let mut buf = [10u8, 20, 30, 255];
        blend_px(&mut buf, 0, [200, 100, 50, 255], 0);
        assert_eq!(buf, [10, 20, 30, 255]);

        // galpha 128 on an opaque source is the same as a ~50%-alpha source.
        let mut a = [0u8, 0, 0, 0];
        let mut b = [0u8, 0, 0, 0];
        blend_px(&mut a, 0, [255, 255, 255, 255], 128);
        blend_px(&mut b, 0, [255, 255, 255, 128], 255);
        assert_eq!(a, b);
    }
}
