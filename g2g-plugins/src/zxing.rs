// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use g2g_core::bus::{BusHandle, BusMessage, PostedFrame};
use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogName};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, ElementMetadata, G2gError,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, RawVideoFormat,
};
use rxing::common::HybridBinarizer;
use rxing::{
    BarcodeFormat, BinaryBitmap, DecodeHints, Luma8Source, LuminanceSource, MultiFormatReader,
    RXingResult, Reader,
};

use crate::pixel::frame_byte_size;
use crate::videofx::{any_geometry, pad_templates_for};

const FORMATS: [RawVideoFormat; 11] = [
    RawVideoFormat::Nv12,
    RawVideoFormat::I420,
    RawVideoFormat::I422,
    RawVideoFormat::I444,
    RawVideoFormat::A420,
    RawVideoFormat::Gray8,
    RawVideoFormat::Rgba8,
    RawVideoFormat::Bgra8,
    RawVideoFormat::Argb8,
    RawVideoFormat::Rgb8,
    RawVideoFormat::Bgr8,
];

fn opens_with_luma_plane(format: RawVideoFormat) -> bool {
    matches!(
        format,
        RawVideoFormat::Nv12
            | RawVideoFormat::I420
            | RawVideoFormat::I422
            | RawVideoFormat::I444
            | RawVideoFormat::A420
            | RawVideoFormat::Gray8
    )
}

const ALL_FORMATS: &str = "all";

// gst's `format` value, and the name gst posts for a barcode of that format
const SYMBOLOGIES: [(&str, BarcodeFormat, &str); 16] = [
    ("aztec", BarcodeFormat::AZTEC, "Aztec"),
    ("codabar", BarcodeFormat::CODABAR, "Codabar"),
    ("code_39", BarcodeFormat::CODE_39, "Code39"),
    ("code_93", BarcodeFormat::CODE_93, "Code93"),
    ("code_128", BarcodeFormat::CODE_128, "Code128"),
    ("data_matrix", BarcodeFormat::DATA_MATRIX, "DataMatrix"),
    ("ean_8", BarcodeFormat::EAN_8, "EAN-8"),
    ("ean_13", BarcodeFormat::EAN_13, "EAN-13"),
    ("itf", BarcodeFormat::ITF, "ITF"),
    ("maxicode", BarcodeFormat::MAXICODE, "MaxiCode"),
    ("pdf_417", BarcodeFormat::PDF_417, "PDF417"),
    ("qr_code", BarcodeFormat::QR_CODE, "QRCode"),
    ("rss_14", BarcodeFormat::RSS_14, "DataBar"),
    (
        "rss_expanded",
        BarcodeFormat::RSS_EXPANDED,
        "DataBarExpanded",
    ),
    ("upc_a", BarcodeFormat::UPC_A, "UPC-A"),
    ("upc_e", BarcodeFormat::UPC_E, "UPC-E"),
];

fn symbology_name(format: &BarcodeFormat) -> String {
    let named = SYMBOLOGIES.iter().find(|(_, listed, _)| listed == format);
    match (named, format) {
        (Some((_, _, name)), _) => name.to_string(),
        (None, BarcodeFormat::MICRO_QR_CODE) => "MicroQRCode".into(),
        (None, BarcodeFormat::RECTANGULAR_MICRO_QR_CODE) => "rMQRCode".into(),
        (None, other) => other.to_string(),
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::zxing::Zxing;
///
/// let zxing = Zxing::new();
/// ```
#[derive(Debug)]
pub struct Zxing {
    message: bool,
    attach_frame: bool,
    try_rotate: bool,
    try_faster: bool,
    only: Option<BarcodeFormat>,
    input: Option<Input>,
    bus: Option<BusHandle>,
    log_name: LogName,
}

#[derive(Debug, Clone)]
struct Input {
    caps: Caps,
    format: RawVideoFormat,
    width: u32,
    height: u32,
}

impl Default for Zxing {
    fn default() -> Self {
        Self::new()
    }
}

impl Zxing {
    pub fn new() -> Self {
        Self {
            message: true,
            attach_frame: false,
            try_rotate: false,
            try_faster: false,
            only: None,
            input: None,
            bus: None,
            log_name: LogName::new(),
        }
    }

    fn post_barcode(&self, frame: &Frame) -> Result<(), G2gError> {
        let Some(bus) = self.bus.as_ref().filter(|_| self.message) else {
            return Ok(());
        };
        let input = self.input.as_ref().ok_or(G2gError::NotConfigured)?;
        let picture = frame
            .domain
            .require_system_slice(short_type_name::<Self>())?
            .get(..frame_byte_size(input.format, input.width, input.height))
            .ok_or(G2gError::CapsMismatch)?;
        let Some(barcode) = self.barcode_in(&input.luma(picture), input)? else {
            return Ok(());
        };
        bus.try_post(BusMessage::Barcode {
            element: self
                .log_name
                .instance()
                .unwrap_or(short_type_name::<Self>())
                .into(),
            pts_ns: frame.timing.pts_ns,
            symbology: symbology_name(barcode.getBarcodeFormat()),
            symbol: barcode.getText().into(),
            frame: self.attach_frame.then(|| PostedFrame {
                caps: input.caps.clone(),
                bytes: picture.into(),
            }),
        });
        Ok(())
    }

    fn barcode_in(&self, luma: &[u8], input: &Input) -> Result<Option<RXingResult>, G2gError> {
        let source = Luma8Source::new_with_slice(luma, input.width, input.height)
            .map_err(|_| G2gError::CapsMismatch)?;
        let turned = self
            .try_rotate
            .then(|| source.rotate_counter_clockwise())
            .transpose()
            .map_err(|_| G2gError::CapsMismatch)?;
        let hints = DecodeHints {
            PossibleFormats: self.only.map(|format| [format].into()),
            TryHarder: Some(!self.try_faster),
            // zxing-cpp, which gst uses, also reads light QR codes on a dark background
            AlsoInverted: Some(true),
            ..DecodeHints::default()
        };
        // rxing's error says only that no barcode was read
        let read = |source| {
            MultiFormatReader::default()
                .decode_with_hints(
                    &mut BinaryBitmap::new(HybridBinarizer::new(Upright(source))),
                    &hints,
                )
                .ok()
        };
        Ok(read(source).or_else(|| turned.and_then(read)))
    }
}

impl Input {
    fn luma<'a>(&self, picture: &'a [u8]) -> Cow<'a, [u8]> {
        let (width, height) = (self.width as usize, self.height as usize);
        if opens_with_luma_plane(self.format) {
            return Cow::Borrowed(&picture[..width * height]);
        }
        let luma = crate::videoconvert::convert(
            picture,
            self.format,
            RawVideoFormat::Gray8,
            width,
            height,
            g2g_core::Colorimetry::UNKNOWN,
        );
        Cow::Owned(luma.into_vec())
    }
}

// rxing also reads a picture turned by 90 degrees when it can rotate it, which `try-rotate` decides
struct Upright<'a>(Luma8Source<'a>);

impl LuminanceSource for Upright<'_> {
    const SUPPORTS_ROTATION: bool = false;
    const SUPPORTS_CROP: bool = true;

    fn get_row(&self, y: usize) -> Option<Cow<'_, [u8]>> {
        self.0.get_row(y)
    }

    fn get_column(&self, x: usize) -> Cow<'_, [u8]> {
        self.0.get_column(x)
    }

    fn get_matrix(&self) -> Cow<'_, [u8]> {
        self.0.get_matrix()
    }

    fn get_width(&self) -> usize {
        self.0.get_width()
    }

    fn get_height(&self) -> usize {
        self.0.get_height()
    }

    fn invert(&mut self) {
        self.0.invert();
    }

    fn crop(
        &self,
        left: usize,
        top: usize,
        width: usize,
        height: usize,
    ) -> rxing::common::Result<Self> {
        self.0.crop(left, top, width, height).map(Self)
    }

    fn get_luma8_point(&self, column: usize, row: usize) -> u8 {
        self.0.get_luma8_point(column, row)
    }
}

impl AsyncElement for Zxing {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Barcode detector",
            "Filter/Analyzer/Video",
            "Reads the barcodes in a video and posts them on the bus",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        FORMATS
            .into_iter()
            .find_map(|format| upstream_caps.intersect(&any_geometry(format)).ok())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(CapsSet::from_alternatives(
            FORMATS.map(any_geometry).to_vec(),
        ))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::RawVideo {
            format,
            width: Dim::Fixed(width @ 1..),
            height: Dim::Fixed(height @ 1..),
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if !FORMATS.contains(format) {
            return Err(G2gError::CapsMismatch);
        }
        self.input = Some(Input {
            caps: absolute_caps.clone(),
            format: *format,
            width: *width,
            height: *height,
        });
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match &packet {
                PipelinePacket::DataFrame(frame) => self.post_barcode(frame)?,
                PipelinePacket::CapsChanged(caps) => {
                    self.configure_pipeline(caps)?;
                }
                PipelinePacket::Eos => return Ok(()),
                _ => {}
            }
            out.push(packet).await?;
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        ZXING_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name == "format" {
            let nick = value.as_str().ok_or(PropError::Type)?;
            self.only = match nick {
                ALL_FORMATS => None,
                _ => Some(
                    SYMBOLOGIES
                        .iter()
                        .find(|(listed, ..)| *listed == nick)
                        .map(|(_, format, _)| *format)
                        .ok_or(PropError::Value)?,
                ),
            };
            return Ok(());
        }
        let switch = match name {
            "message" => &mut self.message,
            "attach-frame" => &mut self.attach_frame,
            "try-rotate" => &mut self.try_rotate,
            "try-faster" => &mut self.try_faster,
            _ => return Err(PropError::Unknown),
        };
        *switch = value.as_bool().ok_or(PropError::Type)?;
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "message" => Some(PropValue::Bool(self.message)),
            "attach-frame" => Some(PropValue::Bool(self.attach_frame)),
            "try-rotate" => Some(PropValue::Bool(self.try_rotate)),
            "try-faster" => Some(PropValue::Bool(self.try_faster)),
            "format" => {
                let nick = SYMBOLOGIES
                    .iter()
                    .find(|(_, format, _)| Some(*format) == self.only)
                    .map_or(ALL_FORMATS, |(nick, ..)| nick);
                Some(PropValue::Str(nick.into()))
            }
            _ => None,
        }
    }
}

static ZXING_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "message",
        PropKind::Bool,
        "post a message for the barcode read in a frame",
    )
    .with_default("true"),
    PropertySpec::new(
        "attach-frame",
        PropKind::Bool,
        "attach a copy of the frame to its message",
    )
    .with_default("false"),
    PropertySpec::new(
        "try-rotate",
        PropKind::Bool,
        "also read barcodes turned by 90 degrees, which takes longer",
    )
    .with_default("false"),
    PropertySpec::new(
        "try-faster",
        PropKind::Bool,
        "read fewer rows of a frame, which misses more barcodes",
    )
    .with_default("false"),
    PropertySpec::new("format", PropKind::Str, "the one kind of barcode to read")
        .with_enum_values(
            "all | aztec | codabar | code_39 | code_93 | code_128 | data_matrix | ean_8 | ean_13 | itf | maxicode | pdf_417 | qr_code | rss_14 | rss_expanded | upc_a | upc_e",
        )
        .with_default("all"),
];

impl PadTemplates for Zxing {
    fn pad_templates() -> Vec<PadTemplate> {
        pad_templates_for(&FORMATS)
    }
}
