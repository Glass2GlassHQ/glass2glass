// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use zeno::{Command, Join, Mask, Point, Scratch, Stroke, Style, Transform};

use crate::ass::{
    parse_ass, AssBorder, AssCue, AssEvent, AssPose, AssRun, AssTextStyle, AssWrap, OPAQUE,
};
use crate::paint::{blend_px, stack_layer};
use crate::textshape::{unhinted, FaceMetrics, GlyphKey, StyledSpan, TextShaper};

const MAX_EM_PX: f32 = 2048.0;
// zeno's fixed point overflows a few times past this extent
const MAX_GLYPH_EXTENT_PX: f32 = 4096.0;
// the pixels one event can rasterize, in canvases
const EVENT_CANVASES: usize = 16;
const MAX_BORDER_PX: f32 = 1024.0;
const MAX_SHOWING_EVENTS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssTarget {
    pub width: u32,
    pub height: u32,
    // borders of a script without ScaledBorderAndShadow are in pixels of the video
    pub video_height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Area {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
}

impl Area {
    fn overlaps(&self, other: &Area) -> bool {
        self.left < other.right
            && other.left < self.right
            && self.top < other.bottom
            && other.top < self.bottom
    }

    fn of(points: impl Iterator<Item = (f32, f32)>) -> Option<Area> {
        points.fold(None, |area: Option<Area>, (x, y)| {
            let area = area.unwrap_or(Area {
                left: x,
                top: y,
                right: x,
                bottom: y,
            });
            Some(Area {
                left: area.left.min(x),
                top: area.top.min(y),
                right: area.right.max(x),
                bottom: area.bottom.max(y),
            })
        })
    }

    fn grown(self, by: f32) -> Area {
        Area {
            left: self.left - by,
            top: self.top - by,
            right: self.right + by,
            bottom: self.bottom + by,
        }
    }

    fn on_whole_pixels(self) -> Area {
        Area {
            left: self.left.round(),
            top: self.top.round(),
            right: self.right.round(),
            bottom: self.bottom.round(),
        }
    }

    fn joined(self, other: Area) -> Area {
        Area {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }

    fn pixels_inside(self, clip: PixelArea) -> Option<PixelArea> {
        let left = (self.left.floor() as i32).max(clip.left);
        let top = (self.top.floor() as i32).max(clip.top);
        let right = (self.right.ceil() as i32).min(clip.left + clip.width as i32);
        let bottom = (self.bottom.ceil() as i32).min(clip.top + clip.height as i32);
        (left < right && top < bottom).then(|| PixelArea {
            left,
            top,
            width: (right - left) as usize,
            height: (bottom - top) as usize,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PixelArea {
    left: i32,
    top: i32,
    width: usize,
    height: usize,
}

impl PixelArea {
    fn len(self) -> usize {
        self.width * self.height
    }
}

#[derive(Debug)]
enum Pixels {
    Coverage { mask: Vec<u8>, colour: [u8; 4] },
    Rgba(Vec<u8>),
}

#[derive(Debug)]
struct Image {
    area: PixelArea,
    pixels: Pixels,
}

impl Image {
    fn draw(&self, canvas: &mut [u8], width: i32, height: i32, opacity: u8) {
        for row in 0..self.area.height {
            let y = self.area.top + row as i32;
            if !(0..height).contains(&y) {
                continue;
            }
            for column in 0..self.area.width {
                let x = self.area.left + column as i32;
                if !(0..width).contains(&x) {
                    continue;
                }
                let at = row * self.area.width + column;
                let (colour, coverage) = match &self.pixels {
                    Pixels::Coverage { mask, colour } => (*colour, mask[at]),
                    Pixels::Rgba(rgba) => (rgba.as_chunks::<4>().0[at], OPAQUE),
                };
                if coverage != 0 {
                    let pixel = (y * width + x) as usize * 4;
                    blend_px(canvas, pixel, colour, scaled(coverage, opacity));
                }
            }
        }
    }
}

fn scaled(value: u8, by: u8) -> u8 {
    ((u32::from(value) * u32::from(by) + 127) / 255) as u8
}

#[derive(Debug)]
struct DrawnEvent {
    event: Arc<AssEvent>,
    position: Option<(f32, f32)>,
    // where a line without a position keeps the lines of its layer away
    occupied: Option<Area>,
    images: Vec<Image>,
}

#[derive(Debug, Clone)]
struct Face {
    family: String,
    weight: u16,
    is_italic: bool,
    metrics: FaceMetrics,
    is_slanted_here: bool,
    is_emboldened_here: bool,
}

#[derive(Debug)]
struct RunShape<'a> {
    range: Range<usize>,
    style: &'a AssTextStyle,
    face: Face,
    em_px: f32,
    ascent: f32,
    descent: f32,
    spacing: f32,
}

#[derive(Debug)]
struct PlacedGlyph {
    key: GlyphKey,
    x: f32,
    baseline_offset: f32,
}

#[derive(Debug)]
struct Segment {
    run: usize,
    left: f32,
    right: f32,
    glyphs: Vec<PlacedGlyph>,
}

#[derive(Debug, Default)]
struct Line {
    width: f32,
    ascent: f32,
    descent: f32,
    segments: Vec<Segment>,
}

#[derive(Debug, Clone, Copy)]
struct Rotation {
    origin: (f32, f32),
    sine: f32,
    cosine: f32,
}

impl Rotation {
    // counterclockwise on a canvas whose y grows downwards
    fn new(degrees: f32, origin: (f32, f32)) -> Self {
        let (sine, cosine) = degrees.to_radians().sin_cos();
        Self {
            origin,
            sine,
            cosine,
        }
    }

    fn turn(&self, (x, y): (f32, f32)) -> (f32, f32) {
        let (across, down) = (x - self.origin.0, y - self.origin.1);
        (
            self.origin.0 + across * self.cosine + down * self.sine,
            self.origin.1 - across * self.sine + down * self.cosine,
        )
    }

    // a glyph outline has its origin on the baseline and y growing upwards
    fn glyph_transform(&self, run: &RunShape<'_>, pen: (f32, f32)) -> Transform {
        // what libass slants a face without italics by
        const SLANT: f32 = 0.34;
        let (across, up) = (run.style.scale_x, run.style.scale_y);
        let slant = if run.face.is_slanted_here { SLANT } else { 0.0 };
        let (x, y) = self.turn(pen);
        Transform::new(
            across * self.cosine,
            -across * self.sine,
            across * slant * self.cosine - up * self.sine,
            -across * slant * self.sine - up * self.cosine,
            x,
            y,
        )
    }

    fn rectangle(&self, area: Area) -> Vec<Command> {
        let corner = |x, y| {
            let (x, y) = self.turn((x, y));
            Point::new(x, y)
        };
        vec![
            Command::MoveTo(corner(area.left, area.top)),
            Command::LineTo(corner(area.right, area.top)),
            Command::LineTo(corner(area.right, area.bottom)),
            Command::LineTo(corner(area.left, area.bottom)),
            Command::Close,
        ]
    }
}

fn area_of(commands: &[Command]) -> Option<Area> {
    Area::of(
        commands
            .iter()
            .flat_map(|command| match *command {
                Command::MoveTo(to) | Command::LineTo(to) => [Some(to), None, None],
                Command::QuadTo(control, to) => [Some(control), Some(to), None],
                Command::CurveTo(first, second, to) => [Some(first), Some(second), Some(to)],
                Command::Close => [None; 3],
            })
            .flatten()
            .map(|point| (point.x, point.y)),
    )
}

#[derive(Debug)]
struct Shape {
    commands: Vec<Command>,
    area: Area,
}

impl Shape {
    fn new(commands: Vec<Command>) -> Option<Self> {
        let area = area_of(&commands)?;
        let extent = (area.right - area.left).max(area.bottom - area.top);
        // the comparison is false for a NaN
        (extent <= MAX_GLYPH_EXTENT_PX).then_some(Self { commands, area })
    }

    fn contours(&self) -> impl Iterator<Item = &[Command]> {
        self.commands
            .chunk_by(|_, next| !matches!(next, Command::MoveTo(_)))
    }
}

struct Rasterizer {
    scratch: Scratch,
    pixels_left: usize,
}

impl Rasterizer {
    fn spend(&mut self, area: PixelArea) -> Option<()> {
        self.pixels_left = self.pixels_left.checked_sub(area.len())?;
        Some(())
    }

    fn add(&mut self, mask: &mut [u8], area: PixelArea, shape: &Shape, stroke: Option<f32>) {
        let outside = stroke.unwrap_or(0.0) / 2.0;
        let Some(part) = shape.area.grown(outside + 1.0).pixels_inside(area) else {
            return;
        };
        match stroke {
            None => self.merge(mask, area, part, &shape.commands, Style::default()),
            Some(width) => {
                let mut stroke = Stroke::new(width);
                stroke.join(Join::Round);
                // the strokes of two contours wound in opposite directions cancel out in one path
                for contour in shape.contours() {
                    self.merge(mask, area, part, contour, Style::Stroke(stroke));
                }
            }
        }
    }

    fn merge(
        &mut self,
        mask: &mut [u8],
        area: PixelArea,
        part: PixelArea,
        commands: &[Command],
        style: Style<'_>,
    ) {
        if self.spend(part).is_none() {
            return;
        }
        let mut coverage = vec![0; part.len()];
        Mask::with_scratch(commands, &mut self.scratch)
            .style(style)
            .size(part.width as u32, part.height as u32)
            .offset((-part.left as f32, -part.top as f32))
            .render_into(&mut coverage, None);
        let first_column = (part.left - area.left) as usize;
        let first_row = (part.top - area.top) as usize;
        let rows = mask.chunks_exact_mut(area.width).skip(first_row);
        for (row, source) in rows.zip(coverage.chunks_exact(part.width)) {
            for (pixel, added) in row[first_column..].iter_mut().zip(source) {
                *pixel = (*pixel).max(*added);
            }
        }
    }
}

#[derive(Debug, Default)]
struct EventImages {
    shadows: Vec<Image>,
    outlines: Vec<Image>,
    fills: Vec<Image>,
}

// prefix sums of the advances, by byte of the paragraph
fn widths_before(advances: &[(usize, f32)], text_len: usize) -> Vec<f32> {
    let mut widths = vec![0.0; text_len + 1];
    for &(start, advance) in advances {
        widths[start + 1] += advance;
    }
    for at in 1..widths.len() {
        widths[at] += widths[at - 1];
    }
    widths
}

fn words_of(paragraph: &str) -> Vec<Range<usize>> {
    let mut words: Vec<Range<usize>> = Vec::new();
    for (at, character) in paragraph.char_indices().filter(|(_, c)| *c != ' ') {
        let end = at + character.len_utf8();
        match words.last_mut() {
            Some(word) if word.end == at => word.end = end,
            _ => words.push(at..end),
        }
    }
    words
}

fn break_lines(paragraph: &str, widths: &[f32], widest: f32, wrap: AssWrap) -> Vec<Range<usize>> {
    let words = words_of(paragraph);
    let bytes = |line: &Range<usize>| words[line.start].start..words[line.end - 1].end;
    let width = |line: &Range<usize>| {
        let bytes = bytes(line);
        widths[bytes.end] - widths[bytes.start]
    };
    let mut lines: Vec<Range<usize>> = Vec::new();
    for word in 0..words.len() {
        match lines.last_mut() {
            Some(line) if wrap == AssWrap::Never || width(&(line.start..word + 1)) <= widest => {
                line.end = word + 1;
            }
            _ => lines.push(word..word + 1),
        }
    }
    if wrap == AssWrap::Balanced {
        // words move down a line while that makes two neighbouring lines more alike
        for _ in 0..words.len() {
            let mut has_moved = false;
            for upper in 1..lines.len() {
                let (above, below) = (lines[upper - 1].clone(), lines[upper].clone());
                if above.len() < 2 {
                    continue;
                }
                let shorter = above.start..above.end - 1;
                let longer = above.end - 1..below.end;
                let difference = (width(&above) - width(&below)).abs();
                if (width(&shorter) - width(&longer)).abs() < difference {
                    lines[upper - 1] = shorter;
                    lines[upper] = longer;
                    has_moved = true;
                }
            }
            if !has_moved {
                break;
            }
        }
    }
    lines.iter().map(bytes).collect()
}

#[derive(Debug, Default)]
pub struct AssTrack {
    cues: Vec<AssCue>,
    shaper: Option<TextShaper>,
    faces: BTreeMap<(Arc<str>, u16, bool), Option<Face>>,
    target: Option<AssTarget>,
    drawn: Vec<DrawnEvent>,
}

impl AssTrack {
    pub fn parse(script: &str) -> Self {
        Self {
            cues: parse_ass(script),
            ..Self::default()
        }
    }

    pub(crate) fn cues_mut(&mut self) -> &mut Vec<AssCue> {
        &mut self.cues
    }

    pub fn cue_count(&self) -> usize {
        self.cues.len()
    }

    // what the picture at `t_ns` depends on
    pub fn poses_at(&self, t_ns: u64) -> Vec<(usize, AssPose)> {
        let cues = self.cues.iter().enumerate();
        cues.filter(|(_, cue)| cue.covers(t_ns))
            .map(|(index, cue)| (index, cue.pose_at(t_ns)))
            .collect()
    }

    // rgba is a premultiplied canvas, top row first
    pub fn render_onto(&mut self, rgba: &mut [u8], target: AssTarget, t_ns: u64) {
        let mut layer = vec![0; rgba.len()];
        self.draw(&mut layer, target, t_ns);
        stack_layer(rgba, &mut layer);
    }

    // canvas has straight alpha
    pub(crate) fn draw(&mut self, canvas: &mut [u8], target: AssTarget, t_ns: u64) {
        if self.target != Some(target) {
            self.drawn.clear();
            self.target = Some(target);
        }
        let mut showing: Vec<(Arc<AssEvent>, AssPose)> = self
            .cues
            .iter()
            .filter(|cue| cue.covers(t_ns))
            .map(|cue| (cue.event.clone(), cue.pose_at(t_ns)))
            .collect();
        if showing.is_empty() {
            self.drawn.clear();
            return;
        }
        showing.sort_by_key(|(event, _)| (event.layer, event.read_order));
        showing.truncate(MAX_SHOWING_EVENTS);
        self.drawn.retain(|drawn| {
            showing.iter().any(|(event, pose)| {
                Arc::ptr_eq(event, &drawn.event) && pose.position == drawn.position
            })
        });
        let mut shaper = self.shaper.take().unwrap_or_else(|| TextShaper::new(&[]));
        for (event, pose) in &showing {
            let is_drawn = |drawn: &DrawnEvent| Arc::ptr_eq(event, &drawn.event);
            let at = match self.drawn.iter().position(is_drawn) {
                Some(at) => at,
                None => {
                    let drawn = self.draw_event(&mut shaper, event, pose.position, target);
                    self.drawn.push(drawn);
                    self.drawn.len() - 1
                }
            };
            for image in &self.drawn[at].images {
                let (width, height) = (target.width as i32, target.height as i32);
                image.draw(canvas, width, height, pose.opacity);
            }
        }
        self.shaper = Some(shaper);
    }

    fn face(&mut self, shaper: &TextShaper, style: &AssTextStyle) -> Option<Face> {
        // libass emboldens a face this much lighter than the style
        const WEIGHT_GAP: u16 = 150;
        let key = (style.font.clone(), style.weight, style.italic);
        let find = || {
            let found = shaper.find_face(&style.font, style.weight, style.italic)?;
            let is_light = found.weight.saturating_add(WEIGHT_GAP) < style.weight;
            Some(Face {
                is_slanted_here: style.italic && !found.is_italic,
                is_emboldened_here: is_light && !found.metrics.is_variable,
                weight: if found.metrics.is_variable {
                    style.weight
                } else {
                    found.weight
                },
                is_italic: found.is_italic,
                family: found.family,
                metrics: found.metrics,
            })
        };
        self.faces.entry(key).or_insert_with(find).clone()
    }

    fn shape_runs<'e>(
        &mut self,
        shaper: &TextShaper,
        event: &'e AssEvent,
        scale: f32,
    ) -> Option<Vec<RunShape<'e>>> {
        let mut start = 0;
        let mut shapes = Vec::with_capacity(event.runs.len());
        for AssRun { end, style } in &event.runs {
            let face = self.face(shaper, style)?;
            // a font size is the height of a line in the font, not of its em square
            let line_height = face.metrics.ascent + face.metrics.descent;
            let em_px = (style.size * scale / line_height).clamp(1.0, MAX_EM_PX);
            shapes.push(RunShape {
                range: start..*end,
                style,
                em_px,
                ascent: em_px * face.metrics.ascent * style.scale_y,
                descent: em_px * face.metrics.descent * style.scale_y,
                spacing: style.spacing * scale * style.scale_x,
                face,
            });
            start = *end;
        }
        Some(shapes)
    }

    fn draw_event(
        &mut self,
        shaper: &mut TextShaper,
        event: &Arc<AssEvent>,
        position: Option<(f32, f32)>,
        target: AssTarget,
    ) -> DrawnEvent {
        let mut drawn = DrawnEvent {
            event: event.clone(),
            position,
            occupied: None,
            images: Vec::new(),
        };
        let scale_x = target.width as f32 / event.canvas.0;
        let scale_y = target.height as f32 / event.canvas.1;
        let Some(runs) = self.shape_runs(shaper, event, scale_y) else {
            return drawn;
        };
        let margin_left = event.margins.left as f32 * scale_x;
        let margin_right = event.margins.right as f32 * scale_x;
        let text_width = target.width as f32 - margin_left - margin_right;
        let lines = lay_out(shaper, event, &runs, text_width);
        let width = lines
            .iter()
            .fold(0.0, |width: f32, line| width.max(line.width));
        let height: f32 = lines.iter().map(|line| line.ascent + line.descent).sum();

        const PER_ROW: u8 = 3;
        let column = event.alignment.saturating_sub(1) % PER_ROW;
        let row = event.alignment.saturating_sub(1) / PER_ROW;
        let from_left = f32::from(column) / 2.0;
        let from_top = 1.0 - f32::from(row) / 2.0;
        let margin_vertical = event.margins.vertical as f32 * scale_y;
        let mut anchor = match position {
            Some((x, y)) => (x * scale_x, y * scale_y),
            None => (
                margin_left + from_left * text_width,
                match row {
                    0 => target.height as f32 - margin_vertical,
                    1 => target.height as f32 / 2.0,
                    _ => margin_vertical,
                },
            ),
        };
        let left = anchor.0 - from_left * width;
        let mut top = anchor.1 - from_top * height;
        let border_scale = if event.scales_borders {
            scale_y
        } else {
            target.height as f32 / target.video_height.max(1) as f32
        };
        if position.is_none() && height > 0.0 {
            let widest_border = runs
                .iter()
                .fold(0.0, |widest: f32, run| widest.max(run.style.outline_width));
            let bordered = Area {
                left,
                top,
                right: left + width,
                bottom: top + height,
            }
            .grown((widest_border * border_scale).min(MAX_BORDER_PX));
            let free = self.free_area(event.layer, bordered, row == 2);
            anchor.1 += free.top - bordered.top;
            top += free.top - bordered.top;
            drawn.occupied = Some(free);
        }

        let canvas_pixels = target.width as usize * target.height as usize;
        let mut rasterizer = Rasterizer {
            scratch: Scratch::new(),
            pixels_left: canvas_pixels.saturating_mul(EVENT_CANVASES),
        };
        let mut images = EventImages::default();
        for line in &lines {
            let baseline = top + line.ascent;
            let line_left = left + from_left * (width - line.width);
            for segment in &line.segments {
                let run = &runs[segment.run];
                let rotation = Rotation::new(run.style.angle, anchor);
                let shapes = segment_shapes(
                    shaper,
                    segment,
                    run,
                    &rotation,
                    (line_left, baseline),
                    &mut images.fills,
                );
                let border = (run.style.outline_width * border_scale).min(MAX_BORDER_PX);
                let backing = (run.style.border == AssBorder::Box)
                    .then(|| {
                        let area = Area {
                            left: line_left + segment.left,
                            top: baseline - run.ascent,
                            right: line_left + segment.right,
                            bottom: baseline + run.descent,
                        };
                        Shape::new(rotation.rectangle(area.grown(border).on_whole_pixels()))
                    })
                    .flatten();
                draw_segment(
                    &mut rasterizer,
                    &mut images,
                    &SegmentPicture {
                        shapes: &shapes,
                        backing: backing.as_ref(),
                        style: run.style,
                        border,
                        embolden: run.face.is_emboldened_here.then(|| {
                            // the width FT_Outline_Embolden adds for libass
                            const EM_PER_ADDED_WIDTH: f32 = 64.0;
                            run.em_px / EM_PER_ADDED_WIDTH
                        }),
                        shadow_offset: (run.style.shadow_offset * border_scale + 0.5)
                            .min(target.width.max(target.height) as f32)
                            as i32,
                    },
                    target,
                );
            }
            top += line.ascent + line.descent;
        }
        drawn.images = images.shadows;
        drawn.images.append(&mut images.outlines);
        drawn.images.append(&mut images.fills);
        drawn
    }

    // the nearest place away from the edge that no line of the layer covers
    fn free_area(&self, layer: i32, mut area: Area, is_at_top: bool) -> Area {
        let mut others: Vec<Area> = self
            .drawn
            .iter()
            .filter(|drawn| drawn.event.layer == layer)
            .filter_map(|drawn| drawn.occupied)
            .collect();
        others.sort_by(|a, b| match is_at_top {
            true => a.top.total_cmp(&b.top),
            false => b.bottom.total_cmp(&a.bottom),
        });
        let height = area.bottom - area.top;
        for other in others {
            if area.overlaps(&other) {
                area.top = if is_at_top {
                    other.bottom
                } else {
                    other.top - height
                };
                area.bottom = area.top + height;
            }
        }
        area
    }
}

fn styled_spans<'r>(
    runs: &'r [RunShape<'_>],
    line: &Range<usize>,
    has_kerning: bool,
) -> (Vec<StyledSpan<'r>>, Vec<usize>) {
    runs.iter()
        .enumerate()
        .filter(|(_, run)| run.range.start < line.end && line.start < run.range.end)
        .map(|(index, run)| {
            let span = StyledSpan {
                start: run.range.start.max(line.start) - line.start,
                end: run.range.end.min(line.end) - line.start,
                font_size: Some(run.em_px),
                weight: Some(run.face.weight),
                italic: Some(run.face.is_italic),
                stretch: None,
                is_unkerned: !has_kerning,
                family: Some(&run.face.family),
            };
            (span, index)
        })
        .unzip()
}

fn shape_line(
    shaper: &mut TextShaper,
    event: &AssEvent,
    runs: &[RunShape<'_>],
    range: &Range<usize>,
) -> (Line, Vec<(usize, f32)>) {
    let (spans, span_runs) = styled_spans(runs, range, event.has_kerning);
    let mut line = Line::default();
    for &run in &span_runs {
        line.ascent = line.ascent.max(runs[run].ascent);
        line.descent = line.descent.max(runs[run].descent);
    }
    let em_px = span_runs.first().map_or(1.0, |&run| runs[run].em_px);
    let block = shaper.layout(&event.text[range.clone()], em_px, em_px, None, &spans);
    let mut advances = Vec::new();
    let Some(shaped) = block.lines.first() else {
        return (line, advances);
    };
    let mut glyphs: Vec<_> = shaped
        .glyphs
        .iter()
        .map(|glyph| (glyph.x as f32 + glyph.key.x_bin.as_float(), glyph))
        .collect();
    glyphs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut shaped_pen = 0.0;
    for (shaped_x, glyph) in glyphs {
        let span = spans.partition_point(|span| span.end <= glyph.start);
        let Some(&index) = span_runs.get(span) else {
            continue;
        };
        let run = &runs[index];
        let spacing = if glyph.advance > 0.0 {
            run.spacing
        } else {
            0.0
        };
        let advance = (glyph.advance * run.style.scale_x + spacing).max(0.0);
        let placed = PlacedGlyph {
            key: glyph.key,
            x: line.width + (shaped_x - shaped_pen) * run.style.scale_x,
            baseline_offset: (glyph.y as f32 - shaped.baseline.trunc()) * run.style.scale_y,
        };
        shaped_pen += glyph.advance;
        line.width += advance;
        advances.push((glyph.start, advance));
        match line.segments.last_mut() {
            Some(segment) if segment.run == index => {
                segment.right = line.width;
                segment.glyphs.push(placed);
            }
            _ => line.segments.push(Segment {
                run: index,
                left: line.width - advance,
                right: line.width,
                glyphs: vec![placed],
            }),
        }
    }
    (line, advances)
}

fn lay_out(
    shaper: &mut TextShaper,
    event: &AssEvent,
    runs: &[RunShape<'_>],
    widest: f32,
) -> Vec<Line> {
    let mut lines = Vec::new();
    let mut start = 0;
    for paragraph in event.text.split('\n') {
        let end = start + paragraph.len();
        let trimmed = paragraph.trim_matches(' ');
        if trimmed.is_empty() {
            // libass gives an empty line half of its height
            let run = runs
                .iter()
                .find(|run| run.range.end > start)
                .or(runs.last());
            if let Some(run) = run {
                lines.push(Line {
                    ascent: run.ascent / 2.0,
                    descent: run.descent / 2.0,
                    ..Line::default()
                });
            }
            start = end + 1;
            continue;
        }
        let text_start = start + (paragraph.len() - paragraph.trim_start_matches(' ').len());
        let range = text_start..text_start + trimmed.len();
        let (line, advances) = shape_line(shaper, event, runs, &range);
        if line.width <= widest || widest <= 0.0 || event.wrap == AssWrap::Never {
            lines.push(line);
        } else {
            let widths = widths_before(&advances, trimmed.len());
            for part in break_lines(trimmed, &widths, widest, event.wrap) {
                let part = range.start + part.start..range.start + part.end;
                lines.push(shape_line(shaper, event, runs, &part).0);
            }
        }
        start = end + 1;
    }
    lines
}

fn segment_shapes(
    shaper: &mut TextShaper,
    segment: &Segment,
    run: &RunShape<'_>,
    rotation: &Rotation,
    (line_left, baseline): (f32, f32),
    pictures: &mut Vec<Image>,
) -> Vec<Shape> {
    let mut shapes = Vec::new();
    for glyph in &segment.glyphs {
        let pen = (line_left + glyph.x, baseline + glyph.baseline_offset);
        let transform = rotation.glyph_transform(run, pen);
        let key = unhinted(glyph.key);
        match shaper.outline(key) {
            Some(outline) if !outline.is_empty() => {
                let commands = outline.iter().map(|command| command.transform(&transform));
                shapes.extend(Shape::new(commands.collect()));
            }
            _ => pictures.extend(colour_glyph(shaper, key, rotation.turn(pen))),
        }
    }
    let metrics = &run.face.metrics;
    let bars = [
        (run.style.underline, metrics.underline),
        (run.style.strikeout, metrics.strikeout),
    ];
    for (_, bar) in bars.into_iter().filter(|(is_drawn, _)| *is_drawn) {
        let em = run.em_px * run.style.scale_y;
        let centre = baseline - bar.centre * em;
        let half = bar.thickness * em / 2.0;
        shapes.extend(Shape::new(rotation.rectangle(Area {
            left: line_left + segment.left,
            top: centre - half,
            right: line_left + segment.right,
            bottom: centre + half,
        })));
    }
    shapes
}

fn colour_glyph(shaper: &mut TextShaper, key: GlyphKey, pen: (f32, f32)) -> Option<Image> {
    let image = shaper.image(key).filter(|image| image.color)?;
    Some(Image {
        area: PixelArea {
            left: (pen.0.round() as i32).checked_add(image.left)?,
            top: (pen.1.round() as i32).checked_sub(image.top)?,
            width: image.width,
            height: image.height,
        },
        pixels: Pixels::Rgba(image.data.to_vec()),
    })
}

struct SegmentPicture<'a> {
    shapes: &'a [Shape],
    backing: Option<&'a Shape>,
    style: &'a AssTextStyle,
    border: f32,
    embolden: Option<f32>,
    shadow_offset: i32,
}

fn draw_segment(
    rasterizer: &mut Rasterizer,
    images: &mut EventImages,
    picture: &SegmentPicture<'_>,
    target: AssTarget,
) {
    let style = picture.style;
    let has_outline = picture.border > 0.0 && style.border == AssBorder::Outline;
    let embolden = picture.embolden.unwrap_or(0.0);
    let outside = if has_outline { picture.border } else { 0.0 } + embolden;
    let shapes = picture.shapes.iter().chain(picture.backing);
    let covered = shapes.map(|shape| shape.area).reduce(Area::joined);
    // a shadow can reach into the canvas from text that is outside of it
    let canvas = PixelArea {
        left: -picture.shadow_offset,
        top: -picture.shadow_offset,
        width: target.width as usize + picture.shadow_offset as usize,
        height: target.height as usize + picture.shadow_offset as usize,
    };
    let area = covered.and_then(|area| area.grown(outside + 1.0).pixels_inside(canvas));
    let Some(area) = area.filter(|area| rasterizer.spend(*area).is_some()) else {
        return;
    };

    let mut fill = vec![0; area.len()];
    for shape in picture.shapes {
        rasterizer.add(&mut fill, area, shape, None);
        if picture.embolden.is_some() {
            rasterizer.add(&mut fill, area, shape, Some(embolden));
        }
    }
    let border = if let Some(backing) = picture.backing {
        let mut mask = vec![0; area.len()];
        rasterizer.add(&mut mask, area, backing, None);
        Some(mask)
    } else if has_outline {
        let mut mask = fill.clone();
        for shape in picture.shapes {
            let width = 2.0 * picture.border + embolden;
            rasterizer.add(&mut mask, area, shape, Some(width));
        }
        Some(mask)
    } else {
        None
    };

    let is_visible = border.is_some() || style.fill[3] != 0;
    if picture.shadow_offset > 0 && is_visible {
        images.shadows.push(Image {
            area: PixelArea {
                left: area.left + picture.shadow_offset,
                top: area.top + picture.shadow_offset,
                ..area
            },
            pixels: Pixels::Coverage {
                mask: border.as_ref().unwrap_or(&fill).clone(),
                colour: style.shadow,
            },
        });
    }
    if let Some(mut mask) = border {
        if has_outline {
            // libass cuts the text out of its outline, which shows under a translucent fill
            for (border, fill) in mask.iter_mut().zip(&fill) {
                *border = if *border > *fill {
                    *border - *fill / 2
                } else {
                    0
                };
            }
        }
        images.outlines.push(Image {
            area,
            pixels: Pixels::Coverage {
                mask,
                colour: style.outline,
            },
        });
    }
    images.fills.push(Image {
        area,
        pixels: Pixels::Coverage {
            mask: fill,
            colour: style.fill,
        },
    });
}
