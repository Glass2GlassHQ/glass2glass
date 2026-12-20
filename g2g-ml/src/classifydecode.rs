// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;
use std::sync::Arc;

use crate::postprocess::softmax;
use crate::tensor_bytes::finite_f32_from_le_bytes;

use g2g_core::log::path_io_err;
use g2g_core::{
    AnalyticsMeta, AnalyticsNode, AsyncElement, Caps, CapsConstraint, CapsSet, Classification,
    ConfigureOutcome, G2gError, NamedTensor, OutputSink, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec, RelationKind, TensorDType, TensorMeta,
};

// the default of gst's classifiertensordecoder
const DEFAULT_CONFIDENCE_THRESHOLD: f32 = 0.7;

type ClassNames = Arc<[Box<str>]>;

#[derive(Debug)]
pub struct ClassifierDecoder {
    labels_file: String,
    labels: Vec<Box<str>>,
    confidence_threshold: f32,
    apply_softmax: bool,
    tensor_name: String,
    // the last incoming table and the table with this element's labels appended to it
    extended_table: Option<(ClassNames, ClassNames)>,
}

impl Default for ClassifierDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ClassifierDecoder {
    pub fn new() -> Self {
        ClassifierDecoder {
            labels_file: String::new(),
            labels: Vec::new(),
            confidence_threshold: DEFAULT_CONFIDENCE_THRESHOLD,
            apply_softmax: false,
            tensor_name: String::new(),
            extended_table: None,
        }
    }

    pub fn with_labels(mut self, labels: &[&str]) -> Self {
        self.labels = labels.iter().map(|label| Box::from(*label)).collect();
        self
    }

    pub fn with_softmax(mut self) -> Self {
        self.apply_softmax = true;
        self
    }

    pub fn with_tensor_name(mut self, name: &str) -> Self {
        self.tensor_name = String::from(name);
        self
    }

    // where this element's label ids start in the frame's class-name table
    fn append_labels(&mut self, analytics: &mut AnalyticsMeta) -> Result<u32, G2gError> {
        let Some(incoming) = analytics.class_names.clone() else {
            // unnamed labels already on the frame would read this element's names
            if analytics.nodes.iter().any(carries_label) {
                return Err(G2gError::CapsMismatch);
            }
            analytics.class_names = Some(self.labels.iter().cloned().collect());
            return Ok(0);
        };
        let offset = u32::try_from(incoming.len()).map_err(|_| G2gError::CapsMismatch)?;
        let extended = match &self.extended_table {
            Some((seen, extended)) if Arc::ptr_eq(seen, &incoming) => extended.clone(),
            _ => {
                let extended: ClassNames = incoming.iter().chain(&self.labels).cloned().collect();
                self.extended_table = Some((incoming, extended.clone()));
                extended
            }
        };
        analytics.class_names = Some(extended);
        Ok(offset)
    }

    fn decode(
        &mut self,
        tensor: &NamedTensor,
        analytics: &mut AnalyticsMeta,
    ) -> Result<(), G2gError> {
        let [rows, classes] = tensor.shape.dims() else {
            return Err(G2gError::CapsMismatch);
        };
        let (rows, classes) = (*rows as usize, *classes as usize);
        let whole_frame = tensor.row_nodes.is_empty();
        let rows_match = if whole_frame {
            rows == 1
        } else {
            tensor.row_nodes.len() == rows
        };
        let wrong_input = tensor.dtype != TensorDType::F32
            || classes == 0
            || classes != self.labels.len()
            || !rows_match
            || tensor
                .row_nodes
                .iter()
                .any(|node| *node >= analytics.nodes.len());
        if wrong_input {
            return Err(G2gError::CapsMismatch);
        }
        let scores = finite_f32_from_le_bytes(
            tensor
                .data
                .system_bytes(g2g_core::log::short_type_name::<Self>())?,
        )?;
        if scores.len() != rows * classes {
            return Err(G2gError::CapsMismatch);
        }
        let offset = self.append_labels(analytics)?;
        for (row, row_scores) in scores.chunks_exact(classes).enumerate() {
            let probabilities = if self.apply_softmax {
                softmax(row_scores)
            } else {
                row_scores.to_vec()
            };
            let (class, confidence) = probabilities
                .into_iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .expect("rows hold at least one class");
            if confidence < self.confidence_threshold {
                continue;
            }
            let classification = analytics.push(AnalyticsNode::Classification(Classification {
                label: offset + class as u32,
                confidence,
            }));
            if let Some(source) = tensor.row_nodes.get(row) {
                analytics.relate(*source, classification, RelationKind::Classifies);
            }
        }
        Ok(())
    }
}

fn carries_label(node: &AnalyticsNode) -> bool {
    matches!(
        node,
        AnalyticsNode::Detection(_)
            | AnalyticsNode::Classification(_)
            | AnalyticsNode::Segmentation(_)
            | AnalyticsNode::Roi(_)
            | AnalyticsNode::Pose(_)
            | AnalyticsNode::OrientedDetection(_)
    )
}

impl AsyncElement for ClassifierDecoder {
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

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if self.labels.is_empty() {
            return Err(G2gError::NotConfigured);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        CLASSIFIER_PROPS
    }

    fn output_domain_follows_input(&self) -> bool {
        true
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "labels-file" => {
                let path = value.as_str().ok_or(PropError::Type)?;
                let text = std::fs::read_to_string(path)
                    .map_err(|error| path_io_err("ClassifierDecoder", "read", path, error))
                    .map_err(|_| PropError::Value)?;
                self.labels = text.lines().map(Box::from).collect();
                self.labels_file = String::from(path);
                self.extended_table = None;
            }
            "class-confidence-threshold" => {
                let threshold = value.as_double().ok_or(PropError::Type)?;
                if !(0.0..=1.0).contains(&threshold) {
                    return Err(PropError::Value);
                }
                self.confidence_threshold = threshold as f32;
            }
            "apply-softmax" => self.apply_softmax = value.as_bool().ok_or(PropError::Type)?,
            "tensor-name" => {
                self.tensor_name = String::from(value.as_str().ok_or(PropError::Type)?);
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "labels-file" => Some(PropValue::Str(self.labels_file.clone())),
            "class-confidence-threshold" => {
                Some(PropValue::Double(self.confidence_threshold.into()))
            }
            "apply-softmax" => Some(PropValue::Bool(self.apply_softmax)),
            "tensor-name" => Some(PropValue::Str(self.tensor_name.clone())),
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

static CLASSIFIER_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "labels-file",
        PropKind::Str,
        "text file with one class name per line, in the model's class order, required",
    ),
    PropertySpec::new(
        "class-confidence-threshold",
        PropKind::Double,
        "minimum top-class score to emit a classification, 0..1",
    ),
    PropertySpec::new(
        "apply-softmax",
        PropKind::Bool,
        "the model outputs logits, so softmax each row before reading scores",
    ),
    PropertySpec::new(
        "tensor-name",
        PropKind::Str,
        "name of the attached [rows, classes] tensor; empty takes the only one",
    ),
];

#[cfg(feature = "launch")]
impl g2g_core::PadTemplates for ClassifierDecoder {
    fn pad_templates() -> Vec<g2g_core::PadTemplate> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_bytes::f32_le_bytes;
    use g2g_core::{BBox, ObjectDetection, TensorLayout, TensorMemory, TensorShape};

    fn score_tensor(rows: u32, classes: u32, values: &[f32], row_nodes: Vec<usize>) -> NamedTensor {
        NamedTensor {
            name: String::from("colour"),
            dtype: TensorDType::F32,
            shape: TensorShape::from_slice(&[rows, classes]).unwrap(),
            layout: TensorLayout::Nchw,
            data: TensorMemory::System(f32_le_bytes(values.iter().copied())),
            row_nodes,
        }
    }

    fn cars(names: Option<&[&str]>) -> AnalyticsMeta {
        let mut analytics = AnalyticsMeta::new();
        if let Some(names) = names {
            analytics.set_class_names(names.iter().copied());
        }
        for x in [0.0, 0.5] {
            analytics.add_detection(ObjectDetection {
                bbox: BBox {
                    x,
                    y: 0.0,
                    w: 0.5,
                    h: 0.5,
                },
                label: 0,
                confidence: 0.9,
            });
        }
        analytics
    }

    fn classified(analytics: &AnalyticsMeta) -> Vec<(usize, Option<&str>)> {
        analytics
            .relations
            .iter()
            .filter(|relation| relation.kind == RelationKind::Classifies)
            .map(|relation| match &analytics.nodes[relation.to] {
                AnalyticsNode::Classification(c) => (relation.from, analytics.class_name(c.label)),
                other => panic!("relation points at {other:?}"),
            })
            .collect()
    }

    #[test]
    fn each_box_gets_its_top_class_named_after_the_detector_classes() {
        let mut decoder = ClassifierDecoder::new().with_labels(&["red", "blue"]);
        let mut analytics = cars(Some(&["car"]));
        let tensor = score_tensor(2, 2, &[0.1, 0.9, 0.8, 0.2], vec![1, 0]);

        decoder.decode(&tensor, &mut analytics).unwrap();

        assert_eq!(
            classified(&analytics),
            vec![(1, Some("blue")), (0, Some("red"))]
        );
        assert_eq!(
            analytics.class_name(0),
            Some("car"),
            "the detector's names stay put"
        );
    }

    #[test]
    fn a_top_score_under_the_threshold_adds_nothing() {
        let mut decoder = ClassifierDecoder::new().with_labels(&["red", "blue"]);
        let mut analytics = cars(Some(&["car"]));
        let tensor = score_tensor(1, 2, &[0.4, 0.6], vec![0]);
        decoder.decode(&tensor, &mut analytics).unwrap();
        assert!(classified(&analytics).is_empty());
    }

    #[test]
    fn softmax_turns_logits_into_scores() {
        let mut decoder = ClassifierDecoder::new()
            .with_labels(&["red", "blue"])
            .with_softmax();
        let mut analytics = cars(Some(&["car"]));
        let tensor = score_tensor(1, 2, &[0.0, 4.0], vec![0]);
        decoder.decode(&tensor, &mut analytics).unwrap();
        let AnalyticsNode::Classification(classification) = analytics.nodes.last().unwrap() else {
            panic!("classification appended");
        };
        assert!((classification.confidence - 0.982).abs() < 1e-3);
    }

    #[test]
    fn unnamed_boxes_refuse_a_classifier_table() {
        let mut decoder = ClassifierDecoder::new().with_labels(&["red", "blue"]);
        let mut analytics = cars(None);
        let tensor = score_tensor(1, 2, &[0.1, 0.9], vec![0]);
        assert!(matches!(
            decoder.decode(&tensor, &mut analytics),
            Err(G2gError::CapsMismatch)
        ));
    }

    #[test]
    fn a_whole_frame_row_labels_the_frame() {
        let mut decoder = ClassifierDecoder::new().with_labels(&["day", "night"]);
        let mut analytics = AnalyticsMeta::new();
        let tensor = score_tensor(1, 2, &[0.05, 0.95], Vec::new());
        decoder.decode(&tensor, &mut analytics).unwrap();
        let [AnalyticsNode::Classification(classification)] = analytics.nodes.as_slice() else {
            panic!("one classification, got {:?}", analytics.nodes);
        };
        assert_eq!(analytics.class_name(classification.label), Some("night"));
        assert!(analytics.relations.is_empty());
    }

    #[test]
    fn a_class_count_that_misses_the_labels_fails() {
        let mut decoder = ClassifierDecoder::new().with_labels(&["red", "blue"]);
        let tensor = score_tensor(1, 3, &[0.1, 0.1, 0.8], Vec::new());
        assert!(matches!(
            decoder.decode(&tensor, &mut AnalyticsMeta::new()),
            Err(G2gError::CapsMismatch)
        ));
    }
}
