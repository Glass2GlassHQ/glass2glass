// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::LazyLock;

use alloc::boxed::Box;

use g2g_core::log::{LogLevel, Target};
use g2g_core::G2gError;
use resvg::tiny_skia::{Pixmap, Transform};
use resvg::usvg::{
    FontdbResolver, Group, ImageHrefResolver, ImageKind, Node, Options, Paint, Path, Pattern,
    Resolvers, Tree,
};

use crate::capsmismatch::caps_mismatch;
use crate::stillframe::MAX_ENCODED_BYTES;
use crate::stillimage::{rgba_byte_size, MAX_IMAGE_BYTES};

const MAX_ELEMENT_DEPTH: usize = 256;
// usvg's limit, which it checks after roxmltree has read the whole document
const MAX_ELEMENTS: usize = 1_000_000;
const MAX_REFERENCES_IN_A_REFERENCE: usize = 256;
// usvg and resvg call themselves for each nested element, which overflows the 2 MiB of a tokio worker
const STACK_BYTES: usize = 64 * 1024 * 1024;
const MAX_RENDER_BYTES: f64 = 1024.0 * 1024.0 * 1024.0;
const BYTES_PER_PIXEL: f64 = 4.0;
// resvg limits a filter to a region five times as wide and as high as the picture
const FILTER_REGION_PER_PICTURE: f64 = 25.0;
const MOST_SKEW: f64 = 0.01;

static SYSTEM_FONTS: LazyLock<FontdbResolver> = LazyLock::new(FontdbResolver::system);

fn unreadable(reason: impl core::fmt::Display) -> G2gError {
    caps_mismatch(&Target::category("svg"), LogLevel::Warn, reason)
}

fn on_a_deep_stack<T: Send>(
    work: impl FnOnce() -> Result<T, G2gError> + Send,
) -> Result<T, G2gError> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK_BYTES)
            .spawn_scoped(scope, work)
            .map_err(unreadable)?
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

fn length_until(markup: &str, ends: &[u8]) -> Option<usize> {
    let mut quote = None;
    for (index, byte) in markup.bytes().enumerate() {
        match quote {
            Some(open) if byte == open => quote = None,
            Some(_) => {}
            None if ends.contains(&byte) => return Some(index + 1),
            None if matches!(byte, b'"' | b'\'') => quote = Some(byte),
            None => {}
        }
    }
    None
}

fn length_through(markup: &str, end: &str) -> Option<usize> {
    markup.find(end).map(|start| start + end.len())
}

fn check_markup(text: &str) -> Result<(), G2gError> {
    // roxmltree calls itself for each nested element and writes out every entity reference, without a limit
    let mut depth = 0usize;
    let mut elements = 0usize;
    let mut entity_bytes = 0usize;
    let mut entity_elements = 0usize;
    let mut has_nested_references = false;
    let mut rest = text;
    while let Some(start) = rest.find('<') {
        rest = &rest[start..];
        let length = if rest.starts_with("<!--") {
            length_through(rest, "-->")
        } else if rest.starts_with("<![CDATA[") {
            length_through(rest, "]]>")
        } else if rest.starts_with("<?") {
            length_through(rest, "?>")
        } else if rest.starts_with("<!DOCTYPE") {
            length_until(rest, b"[>")
        } else if rest.starts_with("<!ENTITY") {
            let length = length_until(rest, b">");
            let declaration = &rest[1..length.unwrap_or(rest.len())];
            entity_bytes += declaration.len();
            entity_elements += declaration.matches('<').count();
            has_nested_references |= declaration.contains('&');
            length
        } else if rest.starts_with("<!") {
            length_through(rest, ">")
        } else if rest.starts_with("</") {
            depth = depth.saturating_sub(1);
            length_through(rest, ">")
        } else {
            let length = length_until(rest, b">");
            elements += 1;
            if !rest[..length.unwrap_or(rest.len())].ends_with("/>") {
                depth += 1;
            }
            length
        };
        if depth.max(entity_elements) > MAX_ELEMENT_DEPTH {
            return Err(unreadable("its elements are nested too deep"));
        }
        // roxmltree stops at markup without an end too
        let Some(length) = length else { break };
        rest = &rest[length..];
    }
    let mut copies = text.matches('&').count();
    if has_nested_references {
        copies = copies.saturating_mul(MAX_REFERENCES_IN_A_REFERENCE);
    }
    if entity_bytes.saturating_mul(copies) > MAX_ENCODED_BYTES
        || elements.saturating_add(entity_elements.saturating_mul(copies)) > MAX_ELEMENTS
    {
        return Err(unreadable("it is too long with its entities written out"));
    }
    Ok(())
}

fn embedded_image_resolver() -> ImageHrefResolver<'static> {
    // usvg decodes a data URL again for each `use` of its image
    let decoded_bytes = AtomicUsize::new(0);
    ImageHrefResolver {
        resolve_data: Box::new(move |mime, data, _, _| {
            let before = decoded_bytes.fetch_add(data.len(), Ordering::Relaxed);
            if before.saturating_add(data.len()) > MAX_IMAGE_BYTES {
                return None;
            }
            match mime {
                "image/jpg" | "image/jpeg" => Some(ImageKind::JPEG(data)),
                "image/png" => Some(ImageKind::PNG(data)),
                "image/gif" => Some(ImageKind::GIF(data)),
                "image/webp" => Some(ImageKind::WEBP(data)),
                _ => None,
            }
        }),
        // usvg reads the local file an image points at unless this returns nothing
        resolve_string: Box::new(|_, _, _| None),
    }
}

pub(crate) fn parse(svg: &[u8]) -> Result<Tree, G2gError> {
    if svg.len() > MAX_ENCODED_BYTES {
        return Err(unreadable("the document is too long"));
    }
    let text = core::str::from_utf8(svg).map_err(unreadable)?;
    check_markup(text)?;
    let options = Options {
        max_depth: MAX_ELEMENT_DEPTH as u32,
        ..Options::default()
    };
    let resolvers = Resolvers {
        image_href: embedded_image_resolver(),
        font: &*SYSTEM_FONTS,
    };
    on_a_deep_stack(|| Tree::from_str(text, &options, &resolvers).map_err(unreadable))
}

pub(crate) fn render_premultiplied(
    tree: &Tree,
    transform: Transform,
    (width, height): (u32, u32),
) -> Result<Pixmap, G2gError> {
    rgba_byte_size(width, height)?;
    let picture_area = f64::from(width) * f64::from(height);
    on_a_deep_stack(|| {
        let layers = peak_layer_pixels_in(tree.root(), transform, picture_area, picture_area);
        let bytes = (picture_area + layers) * BYTES_PER_PIXEL;
        if bytes.is_nan() || bytes > MAX_RENDER_BYTES {
            return Err(unreadable("its layers need too much memory"));
        }
        let mut pixmap = Pixmap::new(width, height).ok_or(G2gError::CapsMismatch)?;
        resvg::render(tree, transform, &mut pixmap.as_mut());
        Ok(pixmap)
    })
}

fn peak_layer_pixels_in(
    group: &Group,
    transform: Transform,
    target_area: f64,
    picture_area: f64,
) -> f64 {
    group
        .children()
        .iter()
        .map(|node| peak_layer_pixels_of(node, transform, target_area, picture_area))
        .fold(0.0, f64::max)
}

fn peak_layer_pixels_of(node: &Node, outer: Transform, target_area: f64, picture_area: f64) -> f64 {
    match node {
        Node::Group(group) => {
            let transform = outer.pre_concat(group.transform());
            let steps = group.filters().iter().map(|filter| filter.nodes().len());
            let (layer_area, layers) = match steps.max() {
                // the group, the input of the filter, and the result of each step
                Some(steps) => (
                    filter_area(group, transform, picture_area),
                    steps as f64 + 2.0,
                ),
                // the group, and its clip path or its mask
                None if group.should_isolate() => (target_area, 2.0),
                None => (target_area, 0.0),
            };
            let mut below = peak_layer_pixels_in(group, transform, layer_area, picture_area);
            node.subroots(|root| {
                below = below.max(peak_layer_pixels_in(
                    root,
                    transform,
                    layer_area,
                    picture_area,
                ));
            });
            layer_area * layers + below
        }
        Node::Path(path) => patterns(path)
            .map(|pattern| {
                let (x_scale, y_scale) = scales(outer.pre_concat(pattern.transform()));
                let rect = pattern.rect();
                let area = f64::from(rect.width()) * x_scale * f64::from(rect.height()) * y_scale;
                let scaled = Transform::from_scale(x_scale as f32, y_scale as f32);
                area + peak_layer_pixels_in(pattern.root(), scaled, area, picture_area)
            })
            .fold(0.0, f64::max),
        // the decoder's output and the premultiplied copy
        Node::Image(image) => {
            2.0 * f64::from(image.size().width()) * f64::from(image.size().height())
        }
        Node::Text(text) => {
            peak_layer_pixels_in(text.flattened(), outer, target_area, picture_area)
        }
    }
}

fn filter_area(group: &Group, transform: Transform, picture_area: f64) -> f64 {
    let Some(region) = group.layer_bounding_box() else {
        return 0.0;
    };
    let (x_scale, y_scale) = scales(transform);
    let area = f64::from(region.width()) * x_scale * f64::from(region.height()) * y_scale;
    let skew = transform.sx * transform.kx + transform.ky * transform.sy;
    let is_skewed = f64::from(skew.abs()) > MOST_SKEW * x_scale * y_scale;
    if is_skewed {
        // resvg's limit grows with the skew
        return area;
    }
    area.min(FILTER_REGION_PER_PICTURE * picture_area)
}

fn scales(transform: Transform) -> (f64, f64) {
    (
        f64::from(transform.sx.hypot(transform.ky)),
        f64::from(transform.kx.hypot(transform.sy)),
    )
}

fn patterns(path: &Path) -> impl Iterator<Item = &Pattern> {
    let fill = path.fill().map(|fill| fill.paint());
    let stroke = path.stroke().map(|stroke| stroke.paint());
    fill.into_iter()
        .chain(stroke)
        .filter_map(|paint| match paint {
            Paint::Pattern(pattern) => Some(&**pattern),
            _ => None,
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::sync::Arc;
    use alloc::vec;

    #[test]
    fn embedded_pictures_have_a_limit_together() {
        let resolver = embedded_image_resolver();
        let options = Options::default();
        let resolvers = Resolvers {
            image_href: ImageHrefResolver::default(),
            font: &*SYSTEM_FONTS,
        };
        let picture = Arc::new(vec![0; MAX_IMAGE_BYTES / 2]);
        let is_drawn = |_| {
            (resolver.resolve_data)("image/png", picture.clone(), &options, &resolvers).is_some()
        };
        assert_eq!([0, 1, 2].map(is_drawn), [true, true, false]);
    }
}
