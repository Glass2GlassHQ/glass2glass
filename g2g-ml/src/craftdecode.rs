// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use crate::tensor_bytes::finite_f32_from_le_bytes;
use crate::videotensorpreproc::PixelRegion;

use g2g_core::{
    AnalyticsMeta, AnalyticsNode, AsyncElement, BBox, Caps, CapsConstraint, CapsSet,
    ConfigureOutcome, Dim, G2gError, NamedTensor, ObjectDetection, OrientedDetection, OutputSink,
    PipelinePacket, PropError, PropKind, PropValue, PropertySpec, RelationKind, TensorDType,
    TensorMeta,
};

// EasyOCR's getDetBoxes defaults
const DEFAULT_TEXT_THRESHOLD: f32 = 0.7;
const DEFAULT_LINK_THRESHOLD: f32 = 0.4;
const DEFAULT_LOW_TEXT: f32 = 0.4;
// CRAFT drops components of fewer score-map pixels than this as noise
const MIN_COMPONENT_PIXELS: usize = 10;
// CRAFT boxes within this ratio of square have no meaningful angle and are drawn upright
const SQUARE_RATIO_TOLERANCE: f32 = 0.1;
// region score and affinity score, interleaved per pixel
const SCORE_CHANNELS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Point {
    x: f32,
    y: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct RotatedRectangle {
    centre: Point,
    width: f32,
    height: f32,
    angle_radians: f32,
}

#[derive(Debug, Clone, Copy)]
struct ScoreMap<'s> {
    scores: &'s [[f32; SCORE_CHANNELS]],
    width: usize,
    height: usize,
}

#[derive(Debug)]
pub struct CraftDecoder {
    text_threshold: f32,
    link_threshold: f32,
    low_text: f32,
    tensor_name: String,
    label: u32,
    frame_size: Option<(f32, f32)>,
}

impl Default for CraftDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl CraftDecoder {
    pub fn new() -> Self {
        CraftDecoder {
            text_threshold: DEFAULT_TEXT_THRESHOLD,
            link_threshold: DEFAULT_LINK_THRESHOLD,
            low_text: DEFAULT_LOW_TEXT,
            tensor_name: String::new(),
            label: 0,
            frame_size: None,
        }
    }

    pub fn with_tensor_name(mut self, name: &str) -> Self {
        self.tensor_name = String::from(name);
        self
    }

    pub fn with_label(mut self, label: u32) -> Self {
        self.label = label;
        self
    }

    fn rectangles(&self, map: ScoreMap) -> Vec<(RotatedRectangle, f32)> {
        let size = map.width * map.height;
        let text: Vec<bool> = map.scores.iter().map(|s| s[0] > self.low_text).collect();
        let link: Vec<bool> = map
            .scores
            .iter()
            .map(|s| s[1] > self.link_threshold)
            .collect();
        let mut visited = vec![false; size];
        let mut rectangles = Vec::new();
        let mut stack = Vec::new();
        for seed in 0..size {
            if visited[seed] || !(text[seed] || link[seed]) {
                continue;
            }
            visited[seed] = true;
            stack.push(seed);
            let mut component = Vec::new();
            while let Some(index) = stack.pop() {
                component.push(index);
                let (x, y) = (index % map.width, index / map.width);
                let neighbours = [
                    (x > 0).then(|| index - 1),
                    (x + 1 < map.width).then(|| index + 1),
                    (y > 0).then(|| index - map.width),
                    (y + 1 < map.height).then(|| index + map.width),
                ];
                for next in neighbours.into_iter().flatten() {
                    if !visited[next] && (text[next] || link[next]) {
                        visited[next] = true;
                        stack.push(next);
                    }
                }
            }
            if component.len() < MIN_COMPONENT_PIXELS {
                continue;
            }
            let peak = component
                .iter()
                .map(|index| map.scores[*index][0])
                .fold(f32::MIN, f32::max);
            if peak < self.text_threshold {
                continue;
            }
            if let Some(rectangle) = component_rectangle(&component, &text, &link, map) {
                rectangles.push((rectangle, peak.min(1.0)));
            }
        }
        rectangles
    }

    // a rectangle in score-map pixels, carried onto the frame through the region the map
    // was sampled from
    fn place(
        &self,
        rectangle: RotatedRectangle,
        confidence: f32,
        map: ScoreMap,
        region: &PixelRegion,
        (frame_width, frame_height): (f32, f32),
    ) -> AnalyticsNode {
        let turn = region.angle_sin_cos();
        let (map_width, map_height) = (map.width as f32, map.height as f32);
        let on_frame = |x: f32, y: f32| region.picture_point(turn, x / map_width, y / map_height);
        let (sin, cos) = rectangle.angle_radians.sin_cos();
        let centre = rectangle.centre;
        let (centre_x, centre_y) = on_frame(centre.x, centre.y);
        let along = on_frame(
            centre.x + cos * rectangle.width,
            centre.y + sin * rectangle.width,
        );
        let across = on_frame(
            centre.x - sin * rectangle.height,
            centre.y + cos * rectangle.height,
        );
        let along = (along.0 - centre_x, along.1 - centre_y);
        let across = (across.0 - centre_x, across.1 - centre_y);
        let width = along.0.hypot(along.1);
        // a crop stretched unevenly turns the rectangle into a parallelogram, whose
        // height across its width keeps its area
        let height = (along.0 * across.1 - along.1 * across.0).abs() / width;
        let angle_radians = along.1.atan2(along.0);
        if angle_radians == 0.0 {
            return AnalyticsNode::Detection(ObjectDetection {
                bbox: BBox {
                    x: (centre_x - width / 2.0) / frame_width,
                    y: (centre_y - height / 2.0) / frame_height,
                    w: width / frame_width,
                    h: height / frame_height,
                },
                label: self.label,
                confidence,
            });
        }
        AnalyticsNode::OrientedDetection(OrientedDetection {
            cx: centre_x / frame_width,
            cy: centre_y / frame_height,
            w: width / frame_width,
            h: height / frame_height,
            angle_radians,
            label: self.label,
            confidence,
        })
    }

    fn decode(&self, tensor: &NamedTensor, analytics: &mut AnalyticsMeta) -> Result<(), G2gError> {
        let frame_size = self.frame_size.ok_or(G2gError::NotConfigured)?;
        let [rows, height, width, channels] = tensor.shape.dims() else {
            return Err(G2gError::CapsMismatch);
        };
        let (rows, width, height) = (*rows as usize, *width as usize, *height as usize);
        let row_count_matches = if tensor.row_nodes.is_empty() {
            rows == 1
        } else {
            tensor.row_nodes.len() == rows
        };
        let wrong_input = tensor.dtype != TensorDType::F32
            || *channels as usize != SCORE_CHANNELS
            || !row_count_matches
            || width == 0
            || height == 0;
        if wrong_input {
            return Err(G2gError::CapsMismatch);
        }
        let values = finite_f32_from_le_bytes(
            tensor
                .data
                .system_bytes(g2g_core::log::short_type_name::<Self>())?,
        )?;
        let scores = values.as_chunks::<SCORE_CHANNELS>().0;
        if scores.len() != rows * width * height {
            return Err(G2gError::CapsMismatch);
        }
        let whole_frame = PixelRegion::whole_picture(frame_size.0, frame_size.1);
        for (row, row_scores) in scores.chunks_exact(width * height).enumerate() {
            let source = tensor.row_nodes.get(row).copied();
            let region = match source {
                None => whole_frame,
                Some(node) => {
                    analytics
                        .nodes
                        .get(node)
                        .and_then(|node| PixelRegion::of_box(node, frame_size.0, frame_size.1))
                        .ok_or(G2gError::CapsMismatch)?
                        .0
                }
            };
            let map = ScoreMap {
                scores: row_scores,
                width,
                height,
            };
            for (rectangle, confidence) in self.rectangles(map) {
                let node = self.place(rectangle, confidence, map, &region, frame_size);
                let text_box = analytics.push(node);
                if let Some(source) = source {
                    analytics.relate(source, text_box, RelationKind::Contains);
                }
            }
        }
        Ok(())
    }
}

fn component_rectangle(
    component: &[usize],
    text: &[bool],
    link: &[bool],
    map: ScoreMap,
) -> Option<RotatedRectangle> {
    // pixels that are only link, between two characters, do not count toward the box
    let pixels: Vec<Point> = component
        .iter()
        .filter(|index| text[**index] || !link[**index])
        .map(|index| Point {
            x: (index % map.width) as f32,
            y: (index / map.width) as f32,
        })
        .collect();
    let (left, right, top, bottom) = bounds(&pixels)?;
    let (box_width, box_height) = (right - left + 1.0, bottom - top + 1.0);
    // EasyOCR grows each component by a margin that scales with its fill of its bounding box
    let iterations = ((pixels.len() as f32 * box_width.min(box_height) / (box_width * box_height))
        .sqrt()
        * 2.0) as i32;
    let radius = ((1 + iterations) / 2) as f32;
    let (max_x, max_y) = ((map.width - 1) as f32, (map.height - 1) as f32);
    let grown: Vec<Point> = convex_hull(pixels)
        .iter()
        .flat_map(|vertex| {
            [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(dx, dy)| Point {
                x: (vertex.x + dx * radius).clamp(0.0, max_x),
                y: (vertex.y + dy * radius).clamp(0.0, max_y),
            })
        })
        .collect();
    let hull = convex_hull(grown);
    let rectangle = minimum_area_rectangle(&hull)?;
    let ratio =
        rectangle.width.max(rectangle.height) / (rectangle.width.min(rectangle.height) + 1e-5);
    if (1.0 - ratio).abs() > SQUARE_RATIO_TOLERANCE {
        return Some(rectangle);
    }
    let (left, right, top, bottom) = bounds(&hull)?;
    Some(RotatedRectangle {
        centre: Point {
            x: (left + right) / 2.0,
            y: (top + bottom) / 2.0,
        },
        width: right - left,
        height: bottom - top,
        angle_radians: 0.0,
    })
}

fn bounds(points: &[Point]) -> Option<(f32, f32, f32, f32)> {
    let first = points.first()?;
    Some(points.iter().fold(
        (first.x, first.x, first.y, first.y),
        |(left, right, top, bottom), point| {
            (
                left.min(point.x),
                right.max(point.x),
                top.min(point.y),
                bottom.max(point.y),
            )
        },
    ))
}

fn cross(origin: Point, a: Point, b: Point) -> f32 {
    (a.x - origin.x) * (b.y - origin.y) - (a.y - origin.y) * (b.x - origin.x)
}

// Andrew's monotone chain
fn convex_hull(mut points: Vec<Point>) -> Vec<Point> {
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    points.dedup();
    if points.len() < 3 {
        return points;
    }
    let half_hull = |ordered: &mut dyn Iterator<Item = &Point>| {
        let mut chain: Vec<Point> = Vec::new();
        for point in ordered {
            while chain.len() >= 2
                && cross(chain[chain.len() - 2], chain[chain.len() - 1], *point) <= 0.0
            {
                chain.pop();
            }
            chain.push(*point);
        }
        chain.pop();
        chain
    };
    let mut hull = half_hull(&mut points.iter());
    hull.extend(half_hull(&mut points.iter().rev()));
    hull
}

fn minimum_area_rectangle(hull: &[Point]) -> Option<RotatedRectangle> {
    if hull.len() < 2 {
        return None;
    }
    let mut best: Option<(f32, RotatedRectangle)> = None;
    for (index, start) in hull.iter().enumerate() {
        let end = hull[(index + 1) % hull.len()];
        let length = ((end.x - start.x).powi(2) + (end.y - start.y).powi(2)).sqrt();
        if length == 0.0 {
            continue;
        }
        let along = Point {
            x: (end.x - start.x) / length,
            y: (end.y - start.y) / length,
        };
        let across = Point {
            x: -along.y,
            y: along.x,
        };
        let project = |axis: Point| {
            hull.iter()
                .map(|point| point.x * axis.x + point.y * axis.y)
                .fold((f32::MAX, f32::MIN), |(low, high), value| {
                    (low.min(value), high.max(value))
                })
        };
        let (along_low, along_high) = project(along);
        let (across_low, across_high) = project(across);
        let (width, height) = (along_high - along_low, across_high - across_low);
        let area = width * height;
        if best.is_some_and(|(best_area, _)| best_area <= area) {
            continue;
        }
        let (middle_along, middle_across) = (
            (along_low + along_high) / 2.0,
            (across_low + across_high) / 2.0,
        );
        let centre = Point {
            x: along.x * middle_along + across.x * middle_across,
            y: along.y * middle_along + across.y * middle_across,
        };
        best = Some((
            area,
            upright(RotatedRectangle {
                centre,
                width,
                height,
                angle_radians: along.y.atan2(along.x),
            }),
        ));
    }
    best.map(|(_, rectangle)| rectangle)
}

// turn the rectangle by quarter turns until its width axis is within 45 degrees of horizontal
fn upright(mut rectangle: RotatedRectangle) -> RotatedRectangle {
    use core::f32::consts::{FRAC_PI_2, FRAC_PI_4};
    let mut angle = rectangle.angle_radians;
    while angle > FRAC_PI_4 {
        angle -= FRAC_PI_2;
        core::mem::swap(&mut rectangle.width, &mut rectangle.height);
    }
    while angle <= -FRAC_PI_4 {
        angle += FRAC_PI_2;
        core::mem::swap(&mut rectangle.width, &mut rectangle.height);
    }
    // an axis-aligned edge comes back from the quarter turns a rounding error off zero
    rectangle.angle_radians = if angle.abs() < f32::EPSILON {
        0.0
    } else {
        angle
    };
    rectangle
}

impl AsyncElement for CraftDecoder {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::DerivedOutput(Box::new(|input: &Caps| CapsSet::one(input.clone())))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::RawVideo {
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            ..
        } = absolute_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        self.frame_size = Some((*width as f32, *height as f32));
        Ok(ConfigureOutcome::Accepted)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        CRAFT_PROPS
    }

    fn output_domain_follows_input(&self) -> bool {
        true
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let threshold = |value: PropValue| {
            let threshold = value.as_double().ok_or(PropError::Type)?;
            if !(0.0..=1.0).contains(&threshold) {
                return Err(PropError::Value);
            }
            Ok(threshold as f32)
        };
        match name {
            "text-threshold" => self.text_threshold = threshold(value)?,
            "link-threshold" => self.link_threshold = threshold(value)?,
            "low-text" => self.low_text = threshold(value)?,
            "tensor-name" => {
                self.tensor_name = String::from(value.as_str().ok_or(PropError::Type)?);
            }
            "label" => {
                let label = value.as_uint().ok_or(PropError::Type)?;
                self.label = u32::try_from(label).map_err(|_| PropError::Value)?;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "text-threshold" => Some(PropValue::Double(self.text_threshold.into())),
            "link-threshold" => Some(PropValue::Double(self.link_threshold.into())),
            "low-text" => Some(PropValue::Double(self.low_text.into())),
            "tensor-name" => Some(PropValue::Str(self.tensor_name.clone())),
            "label" => Some(PropValue::Uint(self.label.into())),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(mut frame) => {
                    let tensor = frame.meta.get::<TensorMeta>().and_then(|tensors| {
                        if self.tensor_name.is_empty() {
                            tensors.only()
                        } else {
                            tensors.get(&self.tensor_name)
                        }
                    });
                    let Some(tensor) = tensor.cloned() else {
                        out.push(PipelinePacket::DataFrame(frame)).await?;
                        return Ok(());
                    };
                    match frame.meta.get_mut::<AnalyticsMeta>() {
                        Some(analytics) => self.decode(&tensor, analytics)?,
                        None => {
                            let mut analytics = AnalyticsMeta::new();
                            self.decode(&tensor, &mut analytics)?;
                            frame.meta.attach(analytics);
                        }
                    }
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                // g2g's transform arm sends this element its own solved output caps.
                PipelinePacket::CapsChanged(caps) => {
                    out.push(PipelinePacket::CapsChanged(caps)).await?;
                }
                // The runner's transform arm forwards EOS.
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

static CRAFT_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "text-threshold",
        PropKind::Double,
        "peak region score a text area needs to be kept, 0..1",
    ),
    PropertySpec::new(
        "link-threshold",
        PropKind::Double,
        "affinity score above which neighbouring characters join one box, 0..1",
    ),
    PropertySpec::new(
        "low-text",
        PropKind::Double,
        "region score above which a pixel belongs to a text area, 0..1",
    ),
    PropertySpec::new(
        "tensor-name",
        PropKind::Str,
        "name of the attached [rows, H, W, 2] CRAFT score tensor; empty takes the only one",
    ),
    PropertySpec::new(
        "label",
        PropKind::Uint,
        "class id of the text boxes, apart from the detector's classes when reading crops",
    )
    .with_default("0"),
];

#[cfg(feature = "launch")]
impl g2g_core::PadTemplates for CraftDecoder {
    fn pad_templates() -> Vec<g2g_core::PadTemplate> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_bytes::f32_le_bytes;
    use g2g_core::{TensorLayout, TensorMemory, TensorShape};

    const MAP_WIDTH: usize = 64;
    const MAP_HEIGHT: usize = 32;

    fn score_tensor(
        region: impl Fn(usize, usize) -> f32,
        link: impl Fn(usize, usize) -> f32,
    ) -> NamedTensor {
        let mut values = Vec::with_capacity(MAP_WIDTH * MAP_HEIGHT * SCORE_CHANNELS);
        for y in 0..MAP_HEIGHT {
            for x in 0..MAP_WIDTH {
                values.push(region(x, y));
                values.push(link(x, y));
            }
        }
        NamedTensor {
            name: String::from("craft"),
            dtype: TensorDType::F32,
            shape: TensorShape::from_slice(&[1, MAP_HEIGHT as u32, MAP_WIDTH as u32, 2]).unwrap(),
            layout: TensorLayout::Nchw,
            data: TensorMemory::System(f32_le_bytes(values.into_iter())),
            row_nodes: Vec::new(),
        }
    }

    // the frame has the map's aspect, so whole-frame boxes come out as before the frame size mattered
    fn decoded(
        mut decoder: CraftDecoder,
        tensor: &NamedTensor,
    ) -> Result<Vec<AnalyticsNode>, G2gError> {
        decoder.frame_size = Some((MAP_WIDTH as f32 * 4.0, MAP_HEIGHT as f32 * 4.0));
        let mut analytics = AnalyticsMeta::new();
        decoder.decode(tensor, &mut analytics)?;
        Ok(analytics.nodes)
    }

    fn word_tensor() -> NamedTensor {
        score_tensor(
            |x, y| {
                if inside(x, y, 16, 12, 48, 20) {
                    0.9
                } else {
                    0.0
                }
            },
            |_, _| 0.0,
        )
    }

    fn per_region(tensor: NamedTensor, row_nodes: Vec<usize>) -> NamedTensor {
        let rows = row_nodes.len();
        let TensorMemory::System(bytes) = &tensor.data else {
            panic!("test tensors are in system memory");
        };
        NamedTensor {
            shape: TensorShape::from_slice(&[rows as u32, MAP_HEIGHT as u32, MAP_WIDTH as u32, 2])
                .unwrap(),
            data: TensorMemory::System(bytes.repeat(rows)),
            row_nodes,
            ..tensor
        }
    }

    fn inside(x: usize, y: usize, left: usize, top: usize, right: usize, bottom: usize) -> bool {
        (left..right).contains(&x) && (top..bottom).contains(&y)
    }

    fn boxes(nodes: &[AnalyticsNode]) -> Vec<BBox> {
        nodes
            .iter()
            .map(|node| match node {
                AnalyticsNode::Detection(detection) => detection.bbox,
                other => panic!("expected an upright box, got {other:?}"),
            })
            .collect()
    }

    #[test]
    fn two_separate_words_give_two_upright_boxes() {
        let tensor = score_tensor(
            |x, y| {
                let word = inside(x, y, 4, 10, 24, 16) || inside(x, y, 36, 10, 60, 16);
                if word {
                    0.9
                } else {
                    0.0
                }
            },
            |_, _| 0.0,
        );
        let nodes = decoded(CraftDecoder::new(), &tensor).unwrap();
        let found = boxes(&nodes);
        assert_eq!(found.len(), 2);
        for (bbox, (left, right)) in found.iter().zip([(4.0, 24.0), (36.0, 60.0)]) {
            let centre_x = (bbox.x + bbox.w / 2.0) * MAP_WIDTH as f32;
            let centre_y = (bbox.y + bbox.h / 2.0) * MAP_HEIGHT as f32;
            assert!(
                (centre_x - (left + right - 1.0) / 2.0).abs() < 1.0,
                "{centre_x}"
            );
            assert!((centre_y - 12.5).abs() < 1.0, "{centre_y}");
            assert!(
                bbox.w * MAP_WIDTH as f32 >= right - left - 1.0,
                "box covers the word"
            );
        }
    }

    #[test]
    fn affinity_between_characters_joins_them_into_one_box() {
        let tensor = score_tensor(
            |x, y| {
                let character = inside(x, y, 4, 10, 14, 16) || inside(x, y, 18, 10, 28, 16);
                if character {
                    0.9
                } else {
                    0.0
                }
            },
            |x, y| {
                if inside(x, y, 14, 11, 18, 15) {
                    0.9
                } else {
                    0.0
                }
            },
        );
        let found = boxes(&decoded(CraftDecoder::new(), &tensor).unwrap());
        assert_eq!(found.len(), 1);
        assert!(
            found[0].w * MAP_WIDTH as f32 >= 23.0,
            "the box spans both characters"
        );
    }

    #[test]
    fn specks_and_faint_areas_are_dropped() {
        let tensor = score_tensor(
            |x, y| {
                if inside(x, y, 4, 4, 7, 7) {
                    0.9
                } else if inside(x, y, 30, 10, 50, 16) {
                    0.5
                } else {
                    0.0
                }
            },
            |_, _| 0.0,
        );
        assert!(decoded(CraftDecoder::new(), &tensor).unwrap().is_empty());
    }

    #[test]
    fn a_slanted_line_gives_an_oriented_box_along_it() {
        let slope = 0.5f32;
        let tensor = score_tensor(
            |x, y| {
                let on_line = (8..56).contains(&x)
                    && ((y as f32) - (4.0 + slope * (x as f32 - 8.0))).abs() < 1.5;
                if on_line {
                    0.9
                } else {
                    0.0
                }
            },
            |_, _| 0.0,
        );
        let nodes = decoded(CraftDecoder::new(), &tensor).unwrap();
        let [AnalyticsNode::OrientedDetection(detection)] = nodes.as_slice() else {
            panic!("expected one oriented box, got {nodes:?}");
        };
        assert!(
            (detection.angle_radians - slope.atan()).abs() < 0.05,
            "{}",
            detection.angle_radians
        );
        assert!(detection.w * MAP_WIDTH as f32 > 4.0 * detection.h * MAP_HEIGHT as f32);
    }

    #[test]
    fn a_word_in_a_crop_lands_inside_its_source_box() {
        let in_crop = boxes(&decoded(CraftDecoder::new(), &word_tensor()).unwrap())[0];
        let sign = BBox {
            x: 0.5,
            y: 0.25,
            w: 0.25,
            h: 0.5,
        };
        let mut decoder = CraftDecoder::new().with_label(1);
        decoder.frame_size = Some((200.0, 100.0));
        let mut analytics = AnalyticsMeta::new();
        let source = analytics.add_detection(ObjectDetection {
            bbox: sign,
            label: 0,
            confidence: 0.9,
        });
        decoder
            .decode(&per_region(word_tensor(), vec![source]), &mut analytics)
            .unwrap();

        let AnalyticsNode::Detection(placed) = analytics.nodes[1] else {
            panic!("expected an upright box, got {:?}", analytics.nodes[1]);
        };
        assert_eq!(placed.label, 1);
        let expected = BBox {
            x: sign.x + in_crop.x * sign.w,
            y: sign.y + in_crop.y * sign.h,
            w: in_crop.w * sign.w,
            h: in_crop.h * sign.h,
        };
        for (got, want) in [
            (placed.bbox.x, expected.x),
            (placed.bbox.y, expected.y),
            (placed.bbox.w, expected.w),
            (placed.bbox.h, expected.h),
        ] {
            assert!((got - want).abs() < 1e-5, "{placed:?} against {expected:?}");
        }
        assert_eq!(analytics.relations.len(), 1);
        assert_eq!(analytics.relations[0].from, source);
        assert_eq!(analytics.relations[0].to, 1);
        assert_eq!(analytics.relations[0].kind, RelationKind::Contains);
    }

    #[test]
    fn a_word_in_a_quarter_turned_crop_turns_with_it() {
        let in_crop = boxes(&decoded(CraftDecoder::new(), &word_tensor()).unwrap())[0];
        let (frame_width, frame_height) = (200.0f32, 100.0f32);
        let sign = OrientedDetection {
            cx: 0.5,
            cy: 0.5,
            w: 0.2,
            h: 0.3,
            angle_radians: core::f32::consts::FRAC_PI_2,
            label: 0,
            confidence: 0.9,
        };
        let mut decoder = CraftDecoder::new();
        decoder.frame_size = Some((frame_width, frame_height));
        let mut analytics = AnalyticsMeta::new();
        let source = analytics.push(AnalyticsNode::OrientedDetection(sign));
        decoder
            .decode(&per_region(word_tensor(), vec![source]), &mut analytics)
            .unwrap();

        let AnalyticsNode::OrientedDetection(placed) = analytics.nodes[1] else {
            panic!("expected a turned box, got {:?}", analytics.nodes[1]);
        };
        // a quarter turn carries the crop's x axis down the frame and its y axis to the left
        let along = (in_crop.x + in_crop.w / 2.0 - 0.5) * sign.w * frame_width;
        let across = (in_crop.y + in_crop.h / 2.0 - 0.5) * sign.h * frame_height;
        let expected_cx = (sign.cx * frame_width - across) / frame_width;
        let expected_cy = (sign.cy * frame_height + along) / frame_height;
        assert!((placed.angle_radians - sign.angle_radians).abs() < 1e-5);
        assert!((placed.cx - expected_cx).abs() < 1e-5, "{placed:?}");
        assert!((placed.cy - expected_cy).abs() < 1e-5, "{placed:?}");
        let width_pixels = in_crop.w * sign.w * frame_width;
        let height_pixels = in_crop.h * sign.h * frame_height;
        assert!(
            (placed.w * frame_width - width_pixels).abs() < 1e-3,
            "{placed:?}"
        );
        assert!(
            (placed.h * frame_height - height_pixels).abs() < 1e-3,
            "{placed:?}"
        );
    }

    #[test]
    fn a_row_whose_node_is_not_a_box_fails() {
        let mut decoder = CraftDecoder::new();
        decoder.frame_size = Some((200.0, 100.0));
        let mut analytics = AnalyticsMeta::new();
        let text = analytics.push(AnalyticsNode::RecognizedText(g2g_core::RecognizedText {
            text: String::from("EXIT"),
            confidence: 0.9,
        }));
        assert!(matches!(
            decoder.decode(&per_region(word_tensor(), vec![text]), &mut analytics),
            Err(G2gError::CapsMismatch)
        ));
    }

    #[test]
    fn a_tensor_with_three_score_channels_fails() {
        let mut tensor = score_tensor(|_, _| 0.0, |_, _| 0.0);
        tensor.shape =
            TensorShape::from_slice(&[1, MAP_HEIGHT as u32, MAP_WIDTH as u32 * 2 / 3, 3]).unwrap();
        assert!(matches!(
            decoded(CraftDecoder::new(), &tensor),
            Err(G2gError::CapsMismatch)
        ));
    }
}
