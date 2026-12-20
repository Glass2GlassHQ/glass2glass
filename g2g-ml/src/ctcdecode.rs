// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use crate::tensor_bytes::finite_f32_from_le_bytes;

use g2g_core::log::path_io_err;
use g2g_core::{
    AnalyticsMeta, AnalyticsNode, AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    G2gError, NamedTensor, OutputSink, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, RecognizedText, RelationKind, TensorDType, TensorMeta,
};

#[derive(Debug, Default)]
pub struct CtcTextDecoder {
    dictionary_file: String,
    dictionary: Vec<String>,
    blank_index: usize,
    implicit_space: bool,
    tensor_name: String,
}

#[derive(Debug, Clone, Copy)]
struct ScoreGrid {
    rows: usize,
    steps: usize,
    classes: usize,
}

impl CtcTextDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_dictionary(mut self, tokens: Vec<String>) -> Self {
        self.dictionary = tokens;
        self
    }

    pub fn with_blank_index(mut self, index: usize) -> Self {
        self.blank_index = index;
        self
    }

    pub fn with_tensor_name(mut self, name: &str) -> Self {
        self.tensor_name = String::from(name);
        self
    }

    fn tokens(&self) -> impl Iterator<Item = &str> {
        let space = self.implicit_space.then_some(" ");
        self.dictionary.iter().map(String::as_str).chain(space)
    }

    fn class_count(&self) -> usize {
        self.dictionary.len() + usize::from(self.implicit_space) + 1
    }

    fn grid(&self, tensor: &NamedTensor) -> Result<ScoreGrid, G2gError> {
        let [rows, steps, classes] = tensor.shape.dims() else {
            return Err(G2gError::CapsMismatch);
        };
        if tensor.dtype != TensorDType::F32 || *classes as usize != self.class_count() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(ScoreGrid {
            rows: *rows as usize,
            steps: *steps as usize,
            classes: *classes as usize,
        })
    }

    fn decode_row(&self, scores: &[f32], classes: usize) -> RecognizedText {
        let tokens: Vec<&str> = self.tokens().collect();
        let mut text = String::new();
        let mut previous = None;
        let mut probability_sum = 0.0;
        let mut emitted = 0usize;
        for step in scores.chunks_exact(classes) {
            let (class, probability) = step
                .iter()
                .copied()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .expect("chunks_exact yields full steps of at least two classes");
            let repeated = previous == Some(class);
            previous = Some(class);
            if repeated || class == self.blank_index {
                continue;
            }
            // class indices count the blank, the dictionary does not
            let token = if class < self.blank_index {
                class
            } else {
                class - 1
            };
            text.push_str(tokens[token]);
            probability_sum += probability;
            emitted += 1;
        }
        let confidence = if emitted == 0 {
            0.0
        } else {
            probability_sum / emitted as f32
        };
        RecognizedText { text, confidence }
    }

    fn decode(&self, tensor: &NamedTensor, analytics: &mut AnalyticsMeta) -> Result<(), G2gError> {
        let grid = self.grid(tensor)?;
        if !tensor.row_nodes.is_empty() && tensor.row_nodes.len() != grid.rows {
            return Err(G2gError::CapsMismatch);
        }
        if tensor
            .row_nodes
            .iter()
            .any(|node| *node >= analytics.nodes.len())
        {
            return Err(G2gError::CapsMismatch);
        }
        let scores = finite_f32_from_le_bytes(&tensor.data)?;
        let row_length = grid.steps * grid.classes;
        if row_length == 0 || scores.len() != grid.rows * row_length {
            return Err(G2gError::CapsMismatch);
        }
        for (row, row_scores) in scores.chunks_exact(row_length).enumerate() {
            let text = self.decode_row(row_scores, grid.classes);
            let text_node = analytics.push(AnalyticsNode::RecognizedText(text));
            if let Some(source) = tensor.row_nodes.get(row) {
                analytics.relate(*source, text_node, RelationKind::Contains);
            }
        }
        Ok(())
    }
}

impl AsyncElement for CtcTextDecoder {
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
        if self.dictionary.is_empty() || self.blank_index >= self.class_count() {
            return Err(G2gError::NotConfigured);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        CTC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "dictionary-file" => {
                let path = value.as_str().ok_or(PropError::Type)?;
                let text = std::fs::read_to_string(path)
                    .map_err(|error| path_io_err("CtcTextDecoder", "read", path, error))
                    .map_err(|_| PropError::Value)?;
                self.dictionary = text.lines().map(String::from).collect();
                self.dictionary_file = String::from(path);
            }
            "blank-index" => {
                let index = value.as_uint().ok_or(PropError::Type)?;
                self.blank_index = usize::try_from(index).map_err(|_| PropError::Value)?;
            }
            "implicit-space" => self.implicit_space = value.as_bool().ok_or(PropError::Type)?,
            "tensor-name" => {
                self.tensor_name = String::from(value.as_str().ok_or(PropError::Type)?);
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "dictionary-file" => Some(PropValue::Str(self.dictionary_file.clone())),
            "blank-index" => Some(PropValue::Uint(self.blank_index as u64)),
            "implicit-space" => Some(PropValue::Bool(self.implicit_space)),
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

static CTC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "dictionary-file",
        PropKind::Str,
        "text file with one token per line, in the model's class order without the blank",
    ),
    PropertySpec::new(
        "blank-index",
        PropKind::Uint,
        "class index of the CTC blank, 0 by default",
    ),
    PropertySpec::new(
        "implicit-space",
        PropKind::Bool,
        "the model has a space class after the dictionary tokens",
    ),
    PropertySpec::new(
        "tensor-name",
        PropKind::Str,
        "name of the attached [rows, steps, classes] probability tensor; empty takes the only one",
    ),
];

#[cfg(feature = "launch")]
impl g2g_core::PadTemplates for CtcTextDecoder {
    fn pad_templates() -> Vec<g2g_core::PadTemplate> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_bytes::f32_le_bytes;
    use g2g_core::{BBox, ObjectDetection, TensorLayout, TensorShape};

    // one-hot probability rows, the chosen class at 0.9
    fn scores(classes: usize, picks: &[usize]) -> Vec<f32> {
        picks
            .iter()
            .flat_map(|pick| {
                (0..classes).map(move |class| {
                    if class == *pick {
                        0.9
                    } else {
                        0.1 / classes as f32
                    }
                })
            })
            .collect()
    }

    fn abc_decoder() -> CtcTextDecoder {
        CtcTextDecoder::new().with_dictionary(vec!["a".into(), "b".into(), "c".into()])
    }

    fn probability_tensor(
        rows: u32,
        steps: u32,
        classes: u32,
        values: Vec<f32>,
        row_nodes: Vec<usize>,
    ) -> NamedTensor {
        NamedTensor {
            name: String::from("ctc"),
            dtype: TensorDType::F32,
            shape: TensorShape::from_slice(&[rows, steps, classes]).unwrap(),
            layout: TensorLayout::Nchw,
            data: f32_le_bytes(values.into_iter()),
            row_nodes,
        }
    }

    #[test]
    fn repeats_collapse_and_blanks_split_them() {
        let decoder = abc_decoder();
        let row = decoder.decode_row(&scores(4, &[1, 1, 0, 1, 2, 0, 0, 3]), 4);
        assert_eq!(row.text, "aabc");
        assert!((row.confidence - 0.9).abs() < 1e-6);
    }

    #[test]
    fn a_blank_at_the_last_index_shifts_nothing() {
        let decoder = abc_decoder().with_blank_index(3);
        let row = decoder.decode_row(&scores(4, &[0, 3, 1, 2, 2]), 4);
        assert_eq!(row.text, "abc");
    }

    #[test]
    fn implicit_space_adds_a_space_class_after_the_dictionary() {
        let mut decoder = abc_decoder();
        decoder
            .set_property("implicit-space", PropValue::Bool(true))
            .unwrap();
        let row = decoder.decode_row(&scores(5, &[1, 4, 2]), 5);
        assert_eq!(row.text, "a b");
    }

    #[test]
    fn each_row_text_is_contained_by_its_detection() {
        let decoder = abc_decoder();
        let mut analytics = AnalyticsMeta::new();
        for _ in 0..2 {
            analytics.add_detection(ObjectDetection {
                bbox: BBox {
                    x: 0.0,
                    y: 0.0,
                    w: 0.5,
                    h: 0.5,
                },
                label: 0,
                confidence: 0.9,
            });
        }
        let mut values = scores(4, &[1, 0]);
        values.extend(scores(4, &[3, 0]));
        let tensor = probability_tensor(2, 2, 4, values, vec![1, 0]);

        decoder.decode(&tensor, &mut analytics).unwrap();

        let contained: Vec<(usize, &str)> = analytics
            .relations
            .iter()
            .filter(|relation| relation.kind == RelationKind::Contains)
            .map(|relation| match &analytics.nodes[relation.to] {
                AnalyticsNode::RecognizedText(text) => (relation.from, text.text.as_str()),
                other => panic!("relation points at {other:?}"),
            })
            .collect();
        assert_eq!(contained, vec![(1, "a"), (0, "c")]);
    }

    #[test]
    fn a_class_count_that_misses_the_dictionary_fails() {
        let decoder = abc_decoder();
        let tensor = probability_tensor(1, 2, 5, scores(5, &[1, 0]), Vec::new());
        assert!(matches!(
            decoder.decode(&tensor, &mut AnalyticsMeta::new()),
            Err(G2gError::CapsMismatch)
        ));
    }

    #[test]
    fn a_row_node_past_the_analytics_fails() {
        let decoder = abc_decoder();
        let tensor = probability_tensor(1, 2, 4, scores(4, &[1, 0]), vec![5]);
        assert!(matches!(
            decoder.decode(&tensor, &mut AnalyticsMeta::new()),
            Err(G2gError::CapsMismatch)
        ));
    }
}
