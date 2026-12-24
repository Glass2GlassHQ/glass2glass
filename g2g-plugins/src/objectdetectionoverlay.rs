// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::vec;

use g2g_core::{
    AnalyticsMeta, ElementMetadata, Frame, OverlayCompositionMeta, OverlayPlacement,
    OverlayRectangle, PropError, PropKind, PropValue, PropertySpec,
};

use crate::analyticsoverlay::{
    caption_bar_origin, palette_color, pixel_rect, score_text, AnalyticsShapes, PaintedDetection,
};
use crate::drawnoverlay::{DrawnOverlay, DrawnPicture, OverlayDrawing};
use crate::paint::{color_property, color_value, premultiply, text_size, Canvas};

const OUTLINE_THICKNESS: i32 = 2;
const WHITE: [u8; 4] = [u8::MAX; 4];
const DEFAULT_EXPIRE_NS: u64 = 1_000_000_000;

/// # Example
///
/// ```no_run
/// use g2g_core::{AsyncElement, PropValue};
/// use g2g_plugins::objectdetectionoverlay::ObjectDetectionOverlay;
///
/// let mut overlay = ObjectDetectionOverlay::new();
/// overlay.set_property("filled-box", PropValue::Bool(true))?;
/// # Ok::<(), g2g_core::PropError>(())
/// ```
pub type ObjectDetectionOverlay = DrawnOverlay<DetectionDrawing>;

#[derive(Debug)]
struct Drawn {
    analytics: AnalyticsMeta,
    picture: DrawnPicture,
    pts_ns: u64,
    composition: OverlayCompositionMeta,
}

#[derive(Debug)]
pub struct DetectionDrawing {
    outline_color: [u8; 4],
    labels_color: [u8; 4],
    draw_labels: bool,
    draw_tracking_labels: bool,
    tracking_outline_colors: bool,
    filled_box: bool,
    expire_ns: u64,
    drawn: Option<Drawn>,
}

impl Default for DetectionDrawing {
    fn default() -> Self {
        Self {
            outline_color: WHITE,
            labels_color: WHITE,
            draw_labels: true,
            draw_tracking_labels: true,
            tracking_outline_colors: true,
            filled_box: false,
            expire_ns: DEFAULT_EXPIRE_NS,
            drawn: None,
        }
    }
}

impl DetectionDrawing {
    fn composition(
        &self,
        analytics: &AnalyticsMeta,
        picture: &DrawnPicture,
    ) -> Option<OverlayCompositionMeta> {
        let shapes = AnalyticsShapes::collect(analytics);
        if shapes.detections.is_empty() {
            return Some(OverlayCompositionMeta::default());
        }
        let (width, height) = (picture.width, picture.height);
        let mut layer = vec![0; width as usize * height as usize * 4];
        let mut canvas = Canvas {
            pixels: &mut layer,
            width: width as i32,
            height: height as i32,
        };
        for painted in &shapes.detections {
            self.draw_box(&mut canvas, painted, picture);
            self.draw_captions(&mut canvas, painted, &shapes, picture);
        }
        premultiply(&mut layer);
        let whole_picture = OverlayPlacement {
            x: 0,
            y: 0,
            width,
            height,
        };
        let rectangle = OverlayRectangle::new(whole_picture, width, height, layer.into())?;
        Some(OverlayCompositionMeta::new(vec![rectangle]))
    }

    fn draw_box(&self, canvas: &mut Canvas, painted: &PaintedDetection, picture: &DrawnPicture) {
        let color = match painted.track_id {
            Some(id) if self.tracking_outline_colors => palette_color(id as u32),
            _ => self.outline_color,
        };
        let corners = painted.turned_corners(picture.width, picture.height);
        let rect = pixel_rect(painted.detection.bbox, canvas.width, canvas.height);
        match (corners, rect) {
            (Some(corners), _) if self.filled_box => canvas.fill_polygon(corners, color),
            (Some(corners), _) => canvas.outline_polygon(corners, OUTLINE_THICKNESS, color),
            (None, Some((left, top, right, bottom))) if self.filled_box => {
                canvas.fill_between((left, top), (right, bottom), color, None);
            }
            (None, Some(rect)) => canvas.outline_rect(rect, OUTLINE_THICKNESS, color, None),
            (None, None) => {}
        }
    }

    fn draw_captions(
        &self,
        canvas: &mut Canvas,
        painted: &PaintedDetection,
        shapes: &AnalyticsShapes,
        picture: &DrawnPicture,
    ) {
        let around = painted.caption_box(picture.width, picture.height);
        let Some((left, top, _, bottom)) = pixel_rect(around, canvas.width, canvas.height) else {
            return;
        };
        let color = self.labels_color;
        let scale = canvas.text_scale();
        if self.draw_labels {
            let score = score_text(painted.detection.confidence);
            let text = match shapes.class_name(painted.detection.label) {
                Some(name) => format!("{name} (c={score})"),
                None => format!("{} (c={score})", painted.detection.label),
            };
            let (x, y) = caption_bar_origin((left, top), text_size(&text, scale), canvas.width);
            canvas.draw_text(x, y, scale, &text, color);
        }
        if let Some(id) = painted.track_id.filter(|_| self.draw_tracking_labels) {
            let text = format!("Track: {id}");
            let (_, text_height) = text_size(&text, scale);
            let x = left.saturating_add(OUTLINE_THICKNESS);
            let y = bottom.saturating_sub(OUTLINE_THICKNESS + text_height);
            canvas.draw_text(x, y, scale, &text, color);
        }
    }
}

impl OverlayDrawing for DetectionDrawing {
    const LOG_CATEGORY: &'static str = "ObjectDetectionOverlay";
    const METADATA: ElementMetadata = ElementMetadata::new(
        "Object detection overlay",
        "Analyzer/Visualization/Video",
        "Draws the detected objects of a frame as boxes with a label",
        crate::AARON_BOXER,
    );
    const PROPERTIES: &'static [PropertySpec] = &[
        PropertySpec::new(
            "object-detection-outline-color",
            PropKind::Uint,
            "ARGB color of the boxes",
        )
        .with_range("0", "4294967295")
        .with_default("4294967295"),
        PropertySpec::new(
            "draw-labels",
            PropKind::Bool,
            "write the class and confidence of each object above its box",
        )
        .with_default("true"),
        PropertySpec::new(
            "labels-color",
            PropKind::Uint,
            "ARGB color of the labels",
        )
        .with_range("0", "4294967295")
        .with_default("4294967295"),
        PropertySpec::new(
            "expire-overlay",
            PropKind::Uint,
            "nanoseconds the boxes stay on the frames after theirs that carry no detection result, the maximum for always",
        )
        .with_default("1000000000"),
        PropertySpec::new("filled-box", PropKind::Bool, "fill the boxes").with_default("false"),
        PropertySpec::new(
            "draw-tracking-labels",
            PropKind::Bool,
            "write the tracking id of each tracked object in its box",
        )
        .with_default("true"),
        PropertySpec::new(
            "tracking-outline-colors",
            PropKind::Bool,
            "draw each tracked object in a color of its tracking id",
        )
        .with_default("true"),
    ];

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "object-detection-outline-color" => self.outline_color = color_property(&value)?,
            "labels-color" => self.labels_color = color_property(&value)?,
            "expire-overlay" => self.expire_ns = value.as_uint().ok_or(PropError::Type)?,
            _ => {
                let switch = match name {
                    "draw-labels" => &mut self.draw_labels,
                    "filled-box" => &mut self.filled_box,
                    "draw-tracking-labels" => &mut self.draw_tracking_labels,
                    "tracking-outline-colors" => &mut self.tracking_outline_colors,
                    _ => return Err(PropError::Unknown),
                };
                *switch = value.as_bool().ok_or(PropError::Type)?;
            }
        }
        self.drawn = None;
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "object-detection-outline-color" => Some(color_value(self.outline_color)),
            "labels-color" => Some(color_value(self.labels_color)),
            "expire-overlay" => Some(PropValue::Uint(self.expire_ns)),
            "draw-labels" => Some(PropValue::Bool(self.draw_labels)),
            "filled-box" => Some(PropValue::Bool(self.filled_box)),
            "draw-tracking-labels" => Some(PropValue::Bool(self.draw_tracking_labels)),
            "tracking-outline-colors" => Some(PropValue::Bool(self.tracking_outline_colors)),
            _ => None,
        }
    }

    fn flush(&mut self) {
        self.drawn = None;
    }

    fn draw(&mut self, frame: &Frame, picture: &DrawnPicture) -> Option<OverlayCompositionMeta> {
        let pts_ns = frame.timing.pts_ns;
        let Some(analytics) = frame.meta.get::<AnalyticsMeta>() else {
            let drawn = self.drawn.as_ref()?;
            // a frame earlier than the boxes comes after a seek
            let age_ns = pts_ns.checked_sub(drawn.pts_ns)?;
            let is_shown = self.expire_ns == u64::MAX || age_ns < self.expire_ns;
            return (is_shown && drawn.picture == *picture).then(|| drawn.composition.clone());
        };
        if let Some(drawn) = &mut self.drawn {
            if drawn.analytics == *analytics && drawn.picture == *picture {
                drawn.pts_ns = pts_ns;
                return Some(drawn.composition.clone());
            }
        }
        let composition = self.composition(analytics, picture)?;
        self.drawn = Some(Drawn {
            analytics: analytics.clone(),
            picture: picture.clone(),
            pts_ns,
            composition: composition.clone(),
        });
        Some(composition)
    }
}
