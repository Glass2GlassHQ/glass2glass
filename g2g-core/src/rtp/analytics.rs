// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use super::{encode_confidence, TWO_BYTE_MAX_DATA_LEN};

const COORDINATE_STEPS: f32 = u16::MAX as f32;

/// A detection rectangle with quantized, normalized edges and confidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DetectionBox {
    edges: [u16; 4],
    confidence: u8,
}

impl DetectionBox {
    pub const WIRE_LEN: usize = 9;

    /// Create a box from its left, top, right and bottom edges in [0, 1].
    pub fn new(edges: [f32; 4], confidence: f32) -> Option<Self> {
        if !edges.iter().all(|edge| (0.0..=1.0).contains(edge)) {
            return None;
        }
        let detection = Self {
            edges: edges.map(|edge| (edge * COORDINATE_STEPS + 0.5) as u16),
            confidence: encode_confidence(confidence),
        };
        detection.has_area().then_some(detection)
    }

    /// Return the left, top, right and bottom edges in [0, 1].
    pub fn edges(&self) -> [f32; 4] {
        self.edges.map(|edge| f32::from(edge) / COORDINATE_STEPS)
    }

    pub fn confidence(&self) -> f32 {
        f32::from(self.confidence) / super::CONFIDENCE_STEPS
    }

    fn has_area(&self) -> bool {
        let [left, top, right, bottom] = self.edges;
        left < right && top < bottom
    }

    fn parse(record: &[u8; Self::WIRE_LEN]) -> Option<Self> {
        let &[l0, l1, t0, t1, r0, r1, b0, b1, confidence] = record;
        let detection = Self {
            edges: [[l0, l1], [t0, t1], [r0, r1], [b0, b1]].map(u16::from_be_bytes),
            confidence,
        };
        detection.has_area().then_some(detection)
    }

    fn write(&self, record: &mut [u8; Self::WIRE_LEN]) {
        let (coordinates, confidence) = record.split_at_mut(Self::WIRE_LEN - 1);
        for (bytes, edge) in coordinates.chunks_exact_mut(2).zip(self.edges) {
            bytes.copy_from_slice(&edge.to_be_bytes());
        }
        confidence[0] = self.confidence;
    }
}

/// The g2g RTP extension for a list of detections. Each record contains a
/// class-name length byte, a UTF-8 name, four big-endian u16 edges (0 to 65535)
/// and a confidence byte (0 to 255).
#[derive(Clone, Copy, Debug)]
pub struct DetectionExtension<'a> {
    records: &'a [u8],
}

impl<'a> DetectionExtension<'a> {
    pub fn parse(data: &'a [u8]) -> Option<Self> {
        if data.is_empty() || data.len() > TWO_BYTE_MAX_DATA_LEN {
            return None;
        }
        let mut remaining = data;
        while !remaining.is_empty() {
            (_, remaining) = Self::split_record(remaining)?;
        }
        Some(Self { records: data })
    }

    fn split_record(data: &'a [u8]) -> Option<((&'a str, DetectionBox), &'a [u8])> {
        let (&name_len, data) = data.split_first()?;
        if name_len == 0 {
            return None;
        }
        let (name, data) = data.split_at_checked(usize::from(name_len))?;
        let (box_bytes, remaining) = data.split_first_chunk()?;
        let detection = DetectionBox::parse(box_bytes)?;
        Some(((core::str::from_utf8(name).ok()?, detection), remaining))
    }

    pub fn detections(&self) -> impl Iterator<Item = (&'a str, DetectionBox)> + 'a {
        let mut remaining = self.records;
        core::iter::from_fn(move || {
            let (detection, rest) = Self::split_record(remaining)?;
            remaining = rest;
            Some(detection)
        })
    }

    pub fn write(detections: &[(&str, DetectionBox)], out: &mut [u8]) -> Option<usize> {
        if detections.is_empty() {
            return None;
        }
        let capacity = out.len().min(TWO_BYTE_MAX_DATA_LEN);
        let mut remaining = &mut out[..capacity];
        for (name, detection) in detections {
            let name_len = u8::try_from(name.len()).ok()?;
            if name_len == 0 {
                return None;
            }
            let (header, rest) = remaining.split_at_mut_checked(1 + usize::from(name_len))?;
            let (box_bytes, rest) = rest.split_first_chunk_mut()?;
            header[0] = name_len;
            header[1..].copy_from_slice(name.as_bytes());
            detection.write(box_bytes);
            remaining = rest;
        }
        Some(capacity - remaining.len())
    }
}

#[cfg(feature = "metadata")]
use super::{ClassificationExtension, RtpHeader};
#[cfg(feature = "metadata")]
use crate::meta::{AnalyticsMeta, AnalyticsNode, BBox, Classification, ObjectDetection};
#[cfg(feature = "metadata")]
use core::num::NonZeroU8;

/// Configured RFC 8285 IDs for g2g analytics. Call [Self::extract] on the RTP
/// packet associated with an output frame, regardless of its transport.
#[cfg(feature = "metadata")]
#[derive(Clone, Copy, Debug, Default)]
pub struct RtpAnalyticsExtensions {
    pub classification: Option<NonZeroU8>,
    pub detection: Option<NonZeroU8>,
}

#[cfg(feature = "metadata")]
impl RtpAnalyticsExtensions {
    pub fn extract(&self, packet: &[u8]) -> Option<AnalyticsMeta> {
        let data = |id: NonZeroU8| RtpHeader::find_extension(packet, id.get());
        let classification = self
            .classification
            .and_then(data)
            .and_then(ClassificationExtension::parse);
        let detections = self
            .detection
            .and_then(data)
            .and_then(DetectionExtension::parse);
        let mut meta = AnalyticsMeta::new();
        let mut names = alloc::vec::Vec::new();
        if let Some(classification) = classification {
            names.push(classification.name);
            meta.push(AnalyticsNode::Classification(Classification {
                label: 0,
                confidence: classification.confidence,
            }));
        }
        if let Some(detections) = detections {
            for (name, detection) in detections.detections() {
                let label = names
                    .iter()
                    .position(|&known| known == name)
                    .unwrap_or_else(|| {
                        let label = names.len();
                        names.push(name);
                        label
                    });
                let [left, top, right, bottom] = detection.edges();
                meta.add_detection(ObjectDetection {
                    bbox: BBox {
                        x: left,
                        y: top,
                        w: right - left,
                        h: bottom - top,
                    },
                    label: label as u32,
                    confidence: detection.confidence(),
                });
            }
        }
        if meta.nodes.is_empty() {
            return None;
        }
        meta.set_class_names(names);
        Some(meta)
    }
}
