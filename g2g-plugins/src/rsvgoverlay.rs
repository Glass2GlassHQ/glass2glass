// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec;

use g2g_core::{
    ElementMetadata, Frame, OverlayCompositionMeta, OverlayPlacement, OverlayRectangle, PropError,
    PropKind, PropValue, PropertySpec,
};
use resvg::tiny_skia::Transform;
use resvg::usvg::Tree;

use crate::drawnoverlay::{DrawnOverlay, DrawnPicture, OverlayDrawing};
use crate::stillframe::MAX_ENCODED_BYTES;

/// # Example
///
/// ```no_run
/// use g2g_core::{AsyncElement, PropValue};
/// use g2g_plugins::rsvgoverlay::RsvgOverlay;
///
/// let mut overlay = RsvgOverlay::new();
/// overlay.set_property("location", PropValue::Str("logo.svg".into()))?;
/// # Ok::<(), g2g_core::PropError>(())
/// ```
pub type RsvgOverlay = DrawnOverlay<SvgDrawing>;

// pixels unless that is 0, then a share of the picture's width or height
#[derive(Debug, Default, Clone, Copy)]
struct Measure {
    pixels: i64,
    relative: f64,
}

impl Measure {
    fn over(self, picture_side: u32) -> f64 {
        match self.pixels {
            0 => self.relative * f64::from(picture_side),
            pixels => pixels as f64,
        }
    }
}

#[derive(Debug, Default)]
pub struct SvgDrawing {
    data: String,
    location: String,
    svg: Option<Tree>,
    x: Measure,
    y: Measure,
    width: Measure,
    height: Measure,
    drawn: Option<(DrawnPicture, Option<OverlayCompositionMeta>)>,
}

impl SvgDrawing {
    fn composition(&self, picture: &DrawnPicture) -> Option<OverlayCompositionMeta> {
        let svg = self.svg.as_ref()?;
        let (own_width, own_height) = (
            f64::from(svg.size().width()),
            f64::from(svg.size().height()),
        );
        let or_own = |side: f64, own: f64| if side == 0.0 { own } else { side };
        let width = or_own(self.width.over(picture.width), own_width);
        let height = or_own(self.height.over(picture.height), own_height);
        let whole = OverlayPlacement {
            x: self.x.over(picture.width) as i32,
            y: self.y.over(picture.height) as i32,
            width: width.ceil() as u32,
            height: height.ceil() as u32,
        };
        let shown = whole.clipped_to(picture.width, picture.height)?;
        let transform = Transform::from_row(
            (width / own_width) as f32,
            0.0,
            0.0,
            (height / own_height) as f32,
            (f64::from(whole.x) - f64::from(shown.left)) as f32,
            (f64::from(whole.y) - f64::from(shown.top)) as f32,
        );
        let size = (shown.width, shown.height);
        let pixels = crate::svgimage::render_premultiplied(svg, transform, size).ok()?;
        let placement = OverlayPlacement {
            x: shown.left as i32,
            y: shown.top as i32,
            width: shown.width,
            height: shown.height,
        };
        let rectangle =
            OverlayRectangle::new(placement, shown.width, shown.height, pixels.take().into())?;
        Some(OverlayCompositionMeta::new(vec![rectangle]))
    }

    fn load(&mut self, svg: &[u8]) -> Result<(), PropError> {
        self.svg = match svg.is_empty() {
            true => None,
            false => Some(crate::svgimage::parse(svg).map_err(|_| PropError::Value)?),
        };
        Ok(())
    }

    fn fits_frame(&self) -> bool {
        self.width.relative == 1.0 && self.height.relative == 1.0
    }

    fn fit_to_frame(&mut self, fit: bool) {
        let side = Measure {
            pixels: 0,
            relative: f64::from(u8::from(fit)),
        };
        if fit {
            self.x = Measure::default();
            self.y = Measure::default();
            self.width = side;
            self.height = side;
        } else {
            self.width.relative = side.relative;
            self.height.relative = side.relative;
        }
    }
}

fn read_svg(path: &str) -> Result<alloc::vec::Vec<u8>, PropError> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|_| PropError::Value)?;
    let mut svg = alloc::vec::Vec::new();
    file.take(MAX_ENCODED_BYTES as u64 + 1)
        .read_to_end(&mut svg)
        .map_err(|_| PropError::Value)?;
    Ok(svg)
}

fn offset(value: &PropValue) -> Result<i64, PropError> {
    let pixels = value.as_int().ok_or(PropError::Type)?;
    i32::try_from(pixels)
        .map(i64::from)
        .map_err(|_| PropError::Value)
}

fn length(value: &PropValue) -> Result<i64, PropError> {
    match offset(value)? {
        ..0 => Err(PropError::Value),
        pixels => Ok(pixels),
    }
}

fn share(value: &PropValue) -> Result<f64, PropError> {
    let share = value.as_double().ok_or(PropError::Type)?;
    share.is_finite().then_some(share).ok_or(PropError::Value)
}

fn length_share(value: &PropValue) -> Result<f64, PropError> {
    let share = share(value)?;
    (share >= 0.0).then_some(share).ok_or(PropError::Value)
}

impl OverlayDrawing for SvgDrawing {
    const LOG_CATEGORY: &'static str = "RsvgOverlay";
    const METADATA: ElementMetadata = ElementMetadata::new(
        "SVG overlay",
        "Filter/Editor/Video",
        "Draws an SVG document over the video",
        crate::AARON_BOXER,
    );
    const PROPERTIES: &'static [PropertySpec] = &[
        PropertySpec::new("data", PropKind::Str, "text of the SVG document"),
        PropertySpec::new("location", PropKind::Str, "path of the SVG file"),
        PropertySpec::new(
            "fit-to-frame",
            PropKind::Bool,
            "stretch the SVG over the whole picture, which resets the position and size properties",
        )
        .with_default("false"),
        PropertySpec::new("x", PropKind::Int, "left edge in pixels").with_default("0"),
        PropertySpec::new("y", PropKind::Int, "top edge in pixels").with_default("0"),
        PropertySpec::new(
            "x-relative",
            PropKind::Double,
            "left edge as a share of the picture's width, while x is 0",
        )
        .with_default("0"),
        PropertySpec::new(
            "y-relative",
            PropKind::Double,
            "top edge as a share of the picture's height, while y is 0",
        )
        .with_default("0"),
        PropertySpec::new(
            "width",
            PropKind::Int,
            "width in pixels, 0 for the one of the SVG",
        )
        .with_range("0", "2147483647")
        .with_default("0"),
        PropertySpec::new(
            "height",
            PropKind::Int,
            "height in pixels, 0 for the one of the SVG",
        )
        .with_range("0", "2147483647")
        .with_default("0"),
        PropertySpec::new(
            "width-relative",
            PropKind::Double,
            "width as a share of the picture's width, while width is 0",
        )
        .with_default("0"),
        PropertySpec::new(
            "height-relative",
            PropKind::Double,
            "height as a share of the picture's height, while height is 0",
        )
        .with_default("0"),
    ];

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "data" => {
                let data = value.as_str().ok_or(PropError::Type)?;
                self.load(data.as_bytes())?;
                self.data = data.into();
                self.location.clear();
            }
            "location" => {
                let location = value.as_str().ok_or(PropError::Type)?;
                self.load(&read_svg(location)?)?;
                self.location = location.into();
                self.data.clear();
            }
            "fit-to-frame" => self.fit_to_frame(value.as_bool().ok_or(PropError::Type)?),
            "x" => self.x.pixels = offset(&value)?,
            "y" => self.y.pixels = offset(&value)?,
            "x-relative" => self.x.relative = share(&value)?,
            "y-relative" => self.y.relative = share(&value)?,
            "width" => self.width.pixels = length(&value)?,
            "height" => self.height.pixels = length(&value)?,
            "width-relative" => self.width.relative = length_share(&value)?,
            "height-relative" => self.height.relative = length_share(&value)?,
            _ => return Err(PropError::Unknown),
        }
        self.drawn = None;
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "data" => Some(PropValue::Str(self.data.clone())),
            "location" => Some(PropValue::Str(self.location.clone())),
            "fit-to-frame" => Some(PropValue::Bool(self.fits_frame())),
            "x" => Some(PropValue::Int(self.x.pixels)),
            "y" => Some(PropValue::Int(self.y.pixels)),
            "x-relative" => Some(PropValue::Double(self.x.relative)),
            "y-relative" => Some(PropValue::Double(self.y.relative)),
            "width" => Some(PropValue::Int(self.width.pixels)),
            "height" => Some(PropValue::Int(self.height.pixels)),
            "width-relative" => Some(PropValue::Double(self.width.relative)),
            "height-relative" => Some(PropValue::Double(self.height.relative)),
            _ => None,
        }
    }

    fn draw(&mut self, _frame: &Frame, picture: &DrawnPicture) -> Option<OverlayCompositionMeta> {
        if let Some((drawn_for, composition)) = &self.drawn {
            if drawn_for == picture {
                return composition.clone();
            }
        }
        let composition = self.composition(picture);
        self.drawn = Some((picture.clone(), composition.clone()));
        composition
    }
}
