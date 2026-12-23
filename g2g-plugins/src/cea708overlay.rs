// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use g2g_core::frame::Frame;
use g2g_core::meta::CaptionMeta;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, G2gError, MemoryDomain,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec,
};

use crate::cea::{CaptionDecoder, CcSource, CcTriple, Cea608Channel, ShownRow};
use crate::cea708style::{Pen, WindowFill};
use crate::paint::Canvas;
use crate::subparse::{span_style, Cue, CueFontSize, CueSettings, TextStroke};
use crate::textoverlay::{TextOverlay, TEXTOVERLAY_PROPS};

const AUTOMATIC: i64 = -1;
const DISABLED: i64 = 0;
const LAST_SERVICE: i64 = 63;
const CHANNELS: [Cea608Channel; 4] = [
    Cea608Channel::Cc1,
    Cea608Channel::Cc2,
    Cea608Channel::Cc3,
    Cea608Channel::Cc4,
];
// a caption screen has 15 rows, and a line of text is a quarter taller than its font size
const CAPTION_ROWS: u32 = 15;
const ROW_HEIGHT_PER_FONT_SIZE: f64 = 1.25;
const CAPTION_BACKGROUND: [u8; 4] = [0, 0, 0, 0xFF];
const NO_BACKGROUND: [u8; 4] = [0; 4];
const DEFAULT_SAFE_TITLE: f64 = 0.8;
const OUTLINE_PER_FONT_SIZE: f64 = 1.0 / 16.0;

const OWN_PROPS: [PropertySpec; 5] = [
    PropertySpec::new(
        "service",
        PropKind::Int,
        "CEA-708 service to draw: -1 for the first one that shows text, 0 for none",
    )
    .with_range("-1", "63")
    .with_default("1"),
    PropertySpec::new(
        "cea608-channel",
        PropKind::Int,
        "CEA-608 channel to draw while the CEA-708 service has no captions: -1 for the first one that shows text, 0 for none",
    )
    .with_range("-1", "4")
    .with_default("-1"),
    PropertySpec::new(
        "timeout",
        PropKind::Uint,
        "nanoseconds without caption data after which the captions on screen are erased",
    )
    .with_default("18446744073709551615"),
    PropertySpec::new(
        "safe-title-width",
        PropKind::Double,
        "fraction of the video width the captions are placed in",
    )
    .with_range("0", "1")
    .with_default("0.8"),
    PropertySpec::new(
        "safe-title-height",
        PropKind::Double,
        "fraction of the video height the captions are placed in",
    )
    .with_range("0", "1")
    .with_default("0.8"),
];

// the overlay's own, then every `textoverlay` one but `location`
static CEA708OVERLAY_PROPS: [PropertySpec; OWN_PROPS.len() + TEXTOVERLAY_PROPS.len() - 1] = {
    assert!(matches!(TEXTOVERLAY_PROPS[0].name.as_bytes(), b"location"));
    let mut props = [OWN_PROPS[0]; OWN_PROPS.len() + TEXTOVERLAY_PROPS.len() - 1];
    let mut index = 0;
    while index < props.len() {
        props[index] = if index < OWN_PROPS.len() {
            OWN_PROPS[index]
        } else {
            TEXTOVERLAY_PROPS[index - OWN_PROPS.len() + 1]
        };
        index += 1;
    }
    props
};

// The captions of one selection, narrowed to the first source that shows text.
#[derive(Debug)]
struct CaptionSelection {
    candidates: Vec<CaptionDecoder>,
}

impl CaptionSelection {
    fn new(sources: impl IntoIterator<Item = CcSource>) -> Self {
        Self {
            candidates: sources.into_iter().map(CaptionDecoder::new).collect(),
        }
    }

    fn push(&mut self, triples: &[CcTriple], pts_ns: u64) {
        for decoder in &mut self.candidates {
            decoder.push_triples(triples, pts_ns);
            decoder.take_cues();
        }
        if self.candidates.len() > 1 {
            let showing = self
                .candidates
                .iter()
                .position(|decoder| !decoder.on_screen().is_empty());
            if let Some(index) = showing {
                self.candidates = Vec::from([self.candidates.swap_remove(index)]);
            }
        }
    }

    fn on_screen(&self) -> Vec<ShownRow> {
        self.candidates
            .iter()
            .flat_map(CaptionDecoder::on_screen)
            .collect()
    }

    fn window_fills(&self) -> Vec<WindowFill> {
        self.candidates
            .iter()
            .flat_map(CaptionDecoder::window_fills)
            .collect()
    }
}

#[derive(Debug)]
pub struct Cea708Overlay {
    overlay: TextOverlay,
    service: i64,
    cea608_channel: i64,
    timeout_ns: u64,
    safe_title_width: f64,
    safe_title_height: f64,
    frame_width: u32,
    frame_height: u32,
    cea708: CaptionSelection,
    cea608: CaptionSelection,
    cea708_seen: bool,
    last_captions_ns: Option<u64>,
    shown: Vec<ShownRow>,
    window_fills: Vec<WindowFill>,
}

impl Default for Cea708Overlay {
    fn default() -> Self {
        Self::new()
    }
}

impl Cea708Overlay {
    pub fn new() -> Self {
        let mut overlay = Self {
            overlay: TextOverlay::new(),
            service: 1,
            cea608_channel: AUTOMATIC,
            timeout_ns: u64::MAX,
            safe_title_width: DEFAULT_SAFE_TITLE,
            safe_title_height: DEFAULT_SAFE_TITLE,
            frame_width: 0,
            frame_height: 0,
            cea708: CaptionSelection::new([]),
            cea608: CaptionSelection::new([]),
            cea708_seen: false,
            last_captions_ns: None,
            shown: Vec::new(),
            window_fills: Vec::new(),
        };
        overlay.restart_decoders();
        overlay
    }

    fn restart_decoders(&mut self) {
        let services = match self.service {
            DISABLED => None,
            AUTOMATIC => Some(1..=LAST_SERVICE),
            service => Some(service..=service),
        };
        let services = services.into_iter().flatten();
        self.cea708 = CaptionSelection::new(services.map(|n| CcSource::Cea708(n as u8)));
        let channels = match self.cea608_channel {
            DISABLED => &[][..],
            AUTOMATIC => &CHANNELS[..],
            channel => core::slice::from_ref(&CHANNELS[channel as usize - 1]),
        };
        self.cea608 = CaptionSelection::new(channels.iter().copied().map(CcSource::Cea608));
        self.cea708_seen = false;
        self.last_captions_ns = None;
        self.shown.clear();
        self.window_fills.clear();
        self.overlay.clear_cues();
    }

    fn decode(&mut self, captions: Option<&CaptionMeta>, pts_ns: u64) {
        let is_padding = |triple: &CcTriple| match triple.cc_type {
            0 | 1 => (triple.b0 | triple.b1) & 0x7F == 0,
            _ => triple.b0 == 0 && triple.b1 == 0,
        };
        let triples: Vec<CcTriple> = captions
            .into_iter()
            .flat_map(CaptionMeta::iter)
            .map(|triple| CcTriple::from(*triple))
            .collect();
        if triples.iter().all(is_padding) {
            let idle = self
                .last_captions_ns
                .is_some_and(|last| pts_ns.saturating_sub(last) >= self.timeout_ns);
            if idle {
                self.restart_decoders();
                return;
            }
        } else {
            self.last_captions_ns = Some(pts_ns);
        }
        self.cea708.push(&triples, pts_ns);
        self.cea608.push(&triples, pts_ns);
        let mut on_screen = self.cea708.on_screen();
        self.cea708_seen |= !on_screen.is_empty();
        if !self.cea708_seen {
            on_screen = self.cea608.on_screen();
        }
        self.window_fills = self.cea708.window_fills();
        if on_screen != self.shown {
            self.overlay.clear_cues();
            for row in &on_screen {
                self.overlay.push_cue(self.cue_for(row));
            }
            self.shown = on_screen;
        }
    }

    fn cue_for(&self, row: &ShownRow) -> Cue {
        let row_height =
            f64::from(self.frame_height) * self.safe_title_height / f64::from(CAPTION_ROWS);
        let font_size = row_height / ROW_HEIGHT_PER_FONT_SIZE;
        let pen_settings = |pen: &Pen| CueSettings {
            color: Some(pen.foreground),
            background: Some(pen.background),
            italic: Some(pen.italic),
            underline: Some(pen.underline),
            stroke: pen.outline().map(|color| TextStroke {
                width_px: ((font_size * OUTLINE_PER_FONT_SIZE) as u32).max(1),
                color,
            }),
            ..CueSettings::default()
        };
        let spans = row.pens.iter();
        let spans: Vec<_> = spans
            .map(|(range, pen)| span_style(&pen_settings(pen), range.start, range.end))
            .collect();
        Cue {
            start_ns: 0,
            end_ns: u64::MAX,
            text: row.text.clone(),
            settings: CueSettings {
                line: Some(whole_percent_in_frame(
                    row.line_percent,
                    self.safe_title_height,
                )),
                position: Some(whole_percent_in_frame(
                    row.position_percent,
                    self.safe_title_width,
                )),
                align: row.align,
                color: row.color,
                background: Some(if spans.is_empty() {
                    CAPTION_BACKGROUND
                } else {
                    NO_BACKGROUND
                }),
                font_size: self
                    .overlay
                    .derives_font_size()
                    .then_some(CueFontSize::Pixels(font_size as u32)),
                spans,
                ..CueSettings::default()
            },
        }
    }

    fn draw_window_fills(&self, frame: &mut Frame) -> Result<(), G2gError> {
        if self.window_fills.is_empty() {
            return Ok(());
        }
        let MemoryDomain::System(slice) = &mut frame.domain else {
            return Err(G2gError::UnsupportedDomain);
        };
        let pixels = slice.as_mut_slice();
        if pixels.len() < self.frame_width as usize * self.frame_height as usize * 4 {
            return Err(G2gError::CapsMismatch);
        }
        let mut canvas = Canvas {
            pixels,
            width: self.frame_width as i32,
            height: self.frame_height as i32,
        };
        for fill in &self.window_fills {
            let edges = |start: f32, size: f32, safe_fraction: f64, frame_size: u32| {
                let pixel = |percent: f64| (percent * f64::from(frame_size) / 100.0) as i32;
                let first = whole_percent_in_frame(start, safe_fraction);
                let last = in_frame(start + size, safe_fraction);
                (pixel(f64::from(first)), pixel(last))
            };
            let (left, right) = edges(
                fill.position_percent,
                fill.width_percent,
                self.safe_title_width,
                self.frame_width,
            );
            let (top, bottom) = edges(
                fill.line_percent,
                fill.height_percent,
                self.safe_title_height,
                self.frame_height,
            );
            canvas.fill_rect(left, top, right - left, bottom - top, fill.rgba);
        }
        Ok(())
    }
}

// a percentage of the safe caption area as one of the frame
fn in_frame(percent: f32, safe_fraction: f64) -> f64 {
    50.0 + (f64::from(percent) - 50.0) * safe_fraction
}

// where `CueSettings` places a cue
fn whole_percent_in_frame(percent: f32, safe_fraction: f64) -> u8 {
    (in_frame(percent, safe_fraction) + 0.5) as u8
}

fn fraction(value: &PropValue) -> Result<f64, PropError> {
    let fraction = value.as_double().ok_or(PropError::Type)?;
    if !(0.0..=1.0).contains(&fraction) {
        return Err(PropError::Value);
    }
    Ok(fraction)
}

fn integer_in(value: &PropValue, last: i64) -> Result<i64, PropError> {
    let integer = value.as_int().ok_or(PropError::Type)?;
    if !(AUTOMATIC..=last).contains(&integer) {
        return Err(PropError::Value);
    }
    Ok(integer)
}

impl AsyncElement for Cea708Overlay {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        self.overlay.intercept_caps(upstream_caps)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        self.overlay.caps_constraint_as_transform()
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        (self.frame_width, self.frame_height) =
            TextOverlay::dims(absolute_caps).ok_or(G2gError::CapsMismatch)?;
        self.overlay.configure_pipeline(absolute_caps)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Closed-caption overlay",
            "Video/Overlay/Subtitle",
            "Draws the CEA-708 or CEA-608 captions a video frame carries as CaptionMeta",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        &CEA708OVERLAY_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "service" => {
                self.service = integer_in(&value, LAST_SERVICE)?;
                self.restart_decoders();
            }
            "cea608-channel" => {
                self.cea608_channel = integer_in(&value, CHANNELS.len() as i64)?;
                self.restart_decoders();
            }
            "timeout" => self.timeout_ns = value.as_uint().ok_or(PropError::Type)?,
            "safe-title-width" => self.safe_title_width = fraction(&value)?,
            "safe-title-height" => self.safe_title_height = fraction(&value)?,
            "location" => return Err(PropError::Unknown),
            _ => return self.overlay.set_property(name, value),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "service" => Some(PropValue::Int(self.service)),
            "cea608-channel" => Some(PropValue::Int(self.cea608_channel)),
            "timeout" => Some(PropValue::Uint(self.timeout_ns)),
            "safe-title-width" => Some(PropValue::Double(self.safe_title_width)),
            "safe-title-height" => Some(PropValue::Double(self.safe_title_height)),
            "location" => None,
            _ => self.overlay.get_property(name),
        }
    }

    fn process<'a>(
        &'a mut self,
        mut packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match &mut packet {
                PipelinePacket::DataFrame(frame) => {
                    self.decode(frame.meta.get::<CaptionMeta>(), frame.timing.pts_ns);
                    self.draw_window_fills(frame)?;
                }
                PipelinePacket::Flush => self.restart_decoders(),
                PipelinePacket::CapsChanged(caps) => {
                    if let Some(size) = TextOverlay::dims(caps) {
                        (self.frame_width, self.frame_height) = size;
                    }
                }
                _ => {}
            }
            self.overlay.process(packet, out).await
        })
    }
}

impl PadTemplates for Cea708Overlay {
    fn pad_templates() -> Vec<PadTemplate> {
        TextOverlay::pad_templates()
    }
}
