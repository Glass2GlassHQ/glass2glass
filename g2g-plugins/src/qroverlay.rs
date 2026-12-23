// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::caps::framerate_q16_to_fraction;
use g2g_core::log::{LogName, LogSource};
use g2g_core::{
    ElementMetadata, Frame, OverlayCompositionMeta, OverlayPlacement, OverlayRectangle, PropError,
    PropKind, PropValue, PropertySpec, Rate,
};
use qrcode::{Color, EcLevel, QrCode};

use crate::drawnoverlay::{DrawnOverlay, DrawnPicture, OverlayDrawing};

const LIGHT: [u8; 4] = [0xFF; 4];
const DARK: [u8; 4] = [0, 0, 0, 0xFF];
const QUIET_ZONE_MODULES: usize = 1;

const ERROR_CORRECTION_LEVELS: [EcLevel; 4] = [EcLevel::L, EcLevel::M, EcLevel::Q, EcLevel::H];

const PLACEMENT_PROPS: [PropertySpec; 5] = [
    PropertySpec::new("x", PropKind::Double, "x position in percent of the width")
        .with_range("0", "100")
        .with_default("50"),
    PropertySpec::new("y", PropKind::Double, "y position in percent of the height")
        .with_range("0", "100")
        .with_default("50"),
    PropertySpec::new(
        "size",
        PropKind::Double,
        "side of the QR code in percent of the smaller of width and height",
    )
    .with_range("0", "100")
    .with_default("33"),
    PropertySpec::new(
        "qrcode-error-correction",
        PropKind::Uint,
        "share of the code that can be unreadable: 0 for 7 percent, 1 for 15, 2 for 25, 3 for 30",
    )
    .with_range("0", "3")
    .with_default("1"),
    PropertySpec::new(
        "case-sensitive",
        PropKind::Bool,
        "keep lower case letters, which are encoded as capitals otherwise",
    )
    .with_default("false"),
];

const fn with_placement<const OWN: usize, const ALL: usize>(
    own: [PropertySpec; OWN],
) -> [PropertySpec; ALL] {
    assert!(ALL == OWN + PLACEMENT_PROPS.len());
    let mut all = [PLACEMENT_PROPS[0]; ALL];
    let mut index = 0;
    while index < ALL {
        all[index] = if index < OWN {
            own[index]
        } else {
            PLACEMENT_PROPS[index - OWN]
        };
        index += 1;
    }
    all
}

pub trait QrContent: core::fmt::Debug + Default + Send + 'static {
    const LOG_CATEGORY: &'static str;
    const METADATA: ElementMetadata;
    const PROPERTIES: &'static [PropertySpec];

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError>;
    fn get_property(&self, name: &str) -> Option<PropValue>;
    fn next_text(&mut self, frame: &Frame, framerate: &Rate, element: &str) -> Option<String>;
}

#[derive(Debug)]
struct Drawn {
    text: String,
    picture: DrawnPicture,
    composition: Option<OverlayCompositionMeta>,
}

#[derive(Debug)]
pub struct QrDrawing<C> {
    content: C,
    x_percent: f64,
    y_percent: f64,
    size_percent: f64,
    error_correction: usize,
    case_sensitive: bool,
    drawn: Option<Drawn>,
    log_name: LogName,
}

/// # Example
///
/// ```no_run
/// use g2g_core::{AsyncElement, PropValue};
/// use g2g_plugins::qroverlay::QrOverlay;
///
/// let mut overlay = QrOverlay::new();
/// overlay.set_property("data", PropValue::Str("https://example.com".into()))?;
/// # Ok::<(), g2g_core::PropError>(())
/// ```
pub type QrOverlay = DrawnOverlay<QrDrawing<FixedText>>;

/// # Example
///
/// ```no_run
/// use g2g_plugins::qroverlay::DebugQrOverlay;
///
/// let overlay = DebugQrOverlay::new();
/// ```
pub type DebugQrOverlay = DrawnOverlay<QrDrawing<FrameDescription>>;

impl<C: QrContent> Default for QrDrawing<C> {
    fn default() -> Self {
        Self {
            content: C::default(),
            x_percent: 50.0,
            y_percent: 50.0,
            size_percent: 33.0,
            error_correction: 1,
            case_sensitive: false,
            drawn: None,
            log_name: LogName::new(),
        }
    }
}

impl<C: QrContent> LogSource for QrDrawing<C> {
    fn log_category(&self) -> &'static str {
        C::LOG_CATEGORY
    }

    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
}

impl<C: QrContent> QrDrawing<C> {
    fn code(&self, text: &str, picture: &DrawnPicture) -> Option<OverlayCompositionMeta> {
        if text.is_empty() {
            return None;
        }
        let level = ERROR_CORRECTION_LEVELS[self.error_correction];
        let encoded = if self.case_sensitive {
            QrCode::with_error_correction_level(text, level)
        } else {
            QrCode::with_error_correction_level(text.to_ascii_uppercase(), level)
        };
        let code = match encoded {
            Ok(code) => code,
            Err(error) => {
                g2g_core::g2g_warn!(self, "no QR code for {} bytes: {error}", text.len());
                return None;
            }
        };
        let smaller_side = picture.width.min(picture.height);
        let side = (f64::from(smaller_side) * self.size_percent / 100.0) as u32;
        let modules = code.width() + 2 * QUIET_ZONE_MODULES;
        let module_pixels = side as usize / modules;
        if module_pixels == 0 {
            g2g_core::g2g_warn!(
                self,
                "a QR code of {modules} modules needs over {side} pixels"
            );
            return None;
        }
        // gst rounds x down to 2 pixels and y to 4, for subsampled chroma
        let offset = |free: u32, percent: f64, step: i32| {
            (f64::from(free) * percent / 100.0) as i32 / step * step
        };
        let placement = OverlayPlacement {
            x: offset(picture.width - side, self.x_percent, 2),
            y: offset(picture.height - side, self.y_percent, 4),
            width: side,
            height: side,
        };
        let bitmap_side = (modules * module_pixels) as u32;
        let rectangle = OverlayRectangle::new(
            placement,
            bitmap_side,
            bitmap_side,
            bitmap(&code, module_pixels).into(),
        )?;
        Some(OverlayCompositionMeta::new(vec![rectangle]))
    }
}

fn bitmap(code: &QrCode, module_pixels: usize) -> Vec<u8> {
    let code_side = code.width();
    let side = (code_side + 2 * QUIET_ZONE_MODULES) * module_pixels;
    let colors = code.to_colors();
    let mut pixels = Vec::with_capacity(side * side * 4);
    let module_of = |pixel: usize| {
        (pixel / module_pixels)
            .checked_sub(QUIET_ZONE_MODULES)
            .filter(|module| *module < code_side)
    };
    for y in 0..side {
        for x in 0..side {
            let dark = module_of(x)
                .zip(module_of(y))
                .is_some_and(|(column, row)| colors[row * code_side + column] == Color::Dark);
            pixels.extend_from_slice(if dark { &DARK } else { &LIGHT });
        }
    }
    pixels
}

fn percent(value: &PropValue) -> Result<f64, PropError> {
    let percent = value.as_double().ok_or(PropError::Type)?;
    if !(0.0..=100.0).contains(&percent) {
        return Err(PropError::Value);
    }
    Ok(percent)
}

impl<C: QrContent> OverlayDrawing for QrDrawing<C> {
    const LOG_CATEGORY: &'static str = C::LOG_CATEGORY;
    const METADATA: ElementMetadata = C::METADATA;
    const PROPERTIES: &'static [PropertySpec] = C::PROPERTIES;

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "x" => self.x_percent = percent(&value)?,
            "y" => self.y_percent = percent(&value)?,
            "size" => self.size_percent = percent(&value)?,
            "qrcode-error-correction" => {
                let level = value.as_uint().ok_or(PropError::Type)? as usize;
                if level >= ERROR_CORRECTION_LEVELS.len() {
                    return Err(PropError::Value);
                }
                self.error_correction = level;
            }
            "case-sensitive" => {
                self.case_sensitive = value.as_bool().ok_or(PropError::Type)?;
            }
            _ => return self.content.set_property(name, value),
        }
        self.drawn = None;
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "x" => Some(PropValue::Double(self.x_percent)),
            "y" => Some(PropValue::Double(self.y_percent)),
            "size" => Some(PropValue::Double(self.size_percent)),
            "qrcode-error-correction" => Some(PropValue::Uint(self.error_correction as u64)),
            "case-sensitive" => Some(PropValue::Bool(self.case_sensitive)),
            _ => self.content.get_property(name),
        }
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn draw(&mut self, frame: &Frame, picture: &DrawnPicture) -> Option<OverlayCompositionMeta> {
        let element = self.log_name.instance().unwrap_or(C::LOG_CATEGORY);
        let text = self.content.next_text(frame, &picture.framerate, element)?;
        if let Some(drawn) = &self.drawn {
            if drawn.text == text && drawn.picture == *picture {
                return drawn.composition.clone();
            }
        }
        let composition = self.code(&text, picture);
        self.drawn = Some(Drawn {
            text,
            picture: picture.clone(),
            composition: composition.clone(),
        });
        composition
    }
}

#[derive(Debug, Default)]
pub struct FixedText {
    data: String,
}

impl QrContent for FixedText {
    const LOG_CATEGORY: &'static str = "QrOverlay";
    const METADATA: ElementMetadata = ElementMetadata::new(
        "QR code overlay",
        "Video/Overlay",
        "Draws a text as a QR code on the video",
        crate::AARON_BOXER,
    );
    const PROPERTIES: &'static [PropertySpec] = &with_placement::<1, 6>([PropertySpec::new(
        "data",
        PropKind::Str,
        "text of the QR code, which can change while the pipeline runs",
    )]);

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name != "data" {
            return Err(PropError::Unknown);
        }
        self.data = value.as_str().ok_or(PropError::Type)?.to_string();
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        (name == "data").then(|| PropValue::Str(self.data.clone()))
    }

    fn next_text(&mut self, _frame: &Frame, _framerate: &Rate, _element: &str) -> Option<String> {
        (!self.data.is_empty()).then(|| self.data.clone())
    }
}

#[derive(Debug)]
pub struct FrameDescription {
    frames: u64,
    extra_data_name: String,
    extra_data_array: String,
    extra_data_interval_buffers: u64,
    extra_data_span_buffers: u64,
}

impl Default for FrameDescription {
    fn default() -> Self {
        Self {
            frames: 0,
            extra_data_name: String::new(),
            extra_data_array: String::new(),
            extra_data_interval_buffers: 60,
            extra_data_span_buffers: 1,
        }
    }
}

impl FrameDescription {
    fn extra_data(&self) -> Option<&str> {
        if self.extra_data_name.is_empty() || self.extra_data_array.is_empty() {
            return None;
        }
        let interval = self.frames / self.extra_data_interval_buffers;
        let within = self.frames % self.extra_data_interval_buffers;
        if within >= self.extra_data_span_buffers {
            return None;
        }
        let count = self.extra_data_array.split(',').count() as u64;
        self.extra_data_array
            .split(',')
            .nth((interval % count) as usize)
    }
}

fn json_string(text: &str) -> String {
    serde_json::Value::from(text).to_string()
}

impl QrContent for FrameDescription {
    const LOG_CATEGORY: &'static str = "DebugQrOverlay";
    const METADATA: ElementMetadata = ElementMetadata::new(
        "Debug QR code overlay",
        "Video/Overlay/Debug",
        "Draws each frame's timestamp, number and frame rate as a QR code of JSON on the video",
        crate::AARON_BOXER,
    );
    const PROPERTIES: &'static [PropertySpec] = &with_placement::<4, 9>([
        PropertySpec::new(
            "extra-data-name",
            PropKind::Str,
            "JSON key the values of extra-data-array are written under",
        ),
        PropertySpec::new(
            "extra-data-array",
            PropKind::Str,
            "comma separated values, one per interval in turn, such as 240,480,720",
        ),
        PropertySpec::new(
            "extra-data-interval-buffers",
            PropKind::Uint,
            "frames from one extra value to the next",
        )
        .with_range("1", "18446744073709551615")
        .with_default("60"),
        PropertySpec::new(
            "extra-data-span-buffers",
            PropKind::Uint,
            "frames at the start of an interval that carry the extra value",
        )
        .with_range("0", "18446744073709551615")
        .with_default("1"),
    ]);

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "extra-data-name" => {
                self.extra_data_name = value.as_str().ok_or(PropError::Type)?.to_string();
            }
            "extra-data-array" => {
                self.extra_data_array = value.as_str().ok_or(PropError::Type)?.to_string();
            }
            "extra-data-interval-buffers" => {
                self.extra_data_interval_buffers = value
                    .as_uint()
                    .ok_or(PropError::Type)
                    .and_then(|interval| match interval {
                        0 => Err(PropError::Value),
                        interval => Ok(interval),
                    })?;
            }
            "extra-data-span-buffers" => {
                self.extra_data_span_buffers = value.as_uint().ok_or(PropError::Type)?;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "extra-data-name" => Some(PropValue::Str(self.extra_data_name.clone())),
            "extra-data-array" => Some(PropValue::Str(self.extra_data_array.clone())),
            "extra-data-interval-buffers" => {
                Some(PropValue::Uint(self.extra_data_interval_buffers))
            }
            "extra-data-span-buffers" => Some(PropValue::Uint(self.extra_data_span_buffers)),
            _ => None,
        }
    }

    fn next_text(&mut self, frame: &Frame, framerate: &Rate, element: &str) -> Option<String> {
        let (numerator, denominator) = match framerate {
            Rate::Fixed(q16) => framerate_q16_to_fraction(*q16),
            _ => (0, 1),
        };
        let mut text = format!(
            r#"{{"TIMESTAMP":{},"BUFFERCOUNT":{},"FRAMERATE":"{numerator}/{denominator}","NAME":{}"#,
            frame.timing.pts_ns,
            self.frames + 1,
            json_string(element),
        );
        if let Some(extra) = self.extra_data() {
            text.push_str(&format!(
                ",{}:{}",
                json_string(&self.extra_data_name),
                json_string(extra)
            ));
        }
        text.push('}');
        self.frames += 1;
        Some(text)
    }
}
