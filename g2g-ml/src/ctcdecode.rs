// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;
use std::collections::BTreeMap;

use crate::tensor_bytes::finite_f32_from_le_bytes;

use g2g_core::log::path_io_err;
use g2g_core::{
    AnalyticsMeta, AnalyticsNode, AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    G2gError, NamedTensor, OutputSink, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, RecognizedText, RelationKind, TensorDType, TensorMeta,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtcDecodingMethod {
    BeamSearch,
    Greedy,
}

impl CtcDecodingMethod {
    fn from_nick(nick: &str) -> Option<Self> {
        match nick {
            "beam-search" => Some(Self::BeamSearch),
            "greedy" => Some(Self::Greedy),
            _ => None,
        }
    }

    fn nick(self) -> &'static str {
        match self {
            Self::BeamSearch => "beam-search",
            Self::Greedy => "greedy",
        }
    }
}

#[derive(Debug)]
pub struct CtcTextDecoder {
    dictionary_file: String,
    dictionary: Vec<String>,
    blank_index: usize,
    implicit_space: bool,
    tensor_name: String,
    decoding_method: CtcDecodingMethod,
    beam_width: usize,
    top_k: usize,
}

impl Default for CtcTextDecoder {
    fn default() -> Self {
        Self {
            dictionary_file: String::new(),
            dictionary: Vec::new(),
            blank_index: 0,
            implicit_space: false,
            tensor_name: String::new(),
            decoding_method: CtcDecodingMethod::BeamSearch,
            beam_width: 10,
            top_k: 0,
        }
    }
}

// log-space probabilities of a prefix whose last step was a blank, and of one whose
// last step was its final token
#[derive(Debug, Clone, Copy)]
struct PrefixScore {
    ending_in_blank: f64,
    ending_in_token: f64,
}

impl PrefixScore {
    const IMPOSSIBLE: Self = Self {
        ending_in_blank: f64::NEG_INFINITY,
        ending_in_token: f64::NEG_INFINITY,
    };

    fn total(self) -> f64 {
        log_add(self.ending_in_blank, self.ending_in_token)
    }
}

fn log_add(a: f64, b: f64) -> f64 {
    let (high, low) = if a >= b { (a, b) } else { (b, a) };
    if low == f64::NEG_INFINITY {
        return high;
    }
    high + (low - high).exp().ln_1p()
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

    pub fn with_decoding_method(mut self, method: CtcDecodingMethod) -> Self {
        self.decoding_method = method;
        self
    }

    pub fn with_beam_width(mut self, width: usize) -> Self {
        self.beam_width = width;
        self
    }

    pub fn with_top_k(mut self, count: usize) -> Self {
        self.top_k = count;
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

    // class indices count the blank, the dictionary does not
    fn token_index(&self, class: usize) -> usize {
        if class < self.blank_index {
            class
        } else {
            class - 1
        }
    }

    fn greedy_row(&self, scores: &[f32], classes: usize) -> RecognizedText {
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
            text.push_str(tokens[self.token_index(class)]);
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

    fn candidate_classes(&self, step: &[f32]) -> Vec<usize> {
        let mut classes: Vec<usize> = (0..step.len())
            .filter(|class| *class != self.blank_index && step[*class] > 0.0)
            .collect();
        if self.top_k > 0 && classes.len() > self.top_k {
            classes.sort_by(|a, b| step[*b].total_cmp(&step[*a]));
            classes.truncate(self.top_k);
        }
        classes
    }

    fn beam_search_row(&self, scores: &[f32], classes: usize) -> RecognizedText {
        let mut beam: Vec<(Vec<usize>, PrefixScore)> = vec![(
            Vec::new(),
            PrefixScore {
                ending_in_blank: 0.0,
                ending_in_token: f64::NEG_INFINITY,
            },
        )];
        let mut steps = 0usize;
        for step in scores.chunks_exact(classes) {
            steps += 1;
            let blank = f64::from(step[self.blank_index]).ln();
            let candidates = self.candidate_classes(step);
            let mut next: BTreeMap<Vec<usize>, PrefixScore> = BTreeMap::new();
            for (prefix, score) in &beam {
                let total = score.total();
                let stay = next
                    .entry(prefix.clone())
                    .or_insert(PrefixScore::IMPOSSIBLE);
                stay.ending_in_blank = log_add(stay.ending_in_blank, total + blank);
                for class in &candidates {
                    let probability = f64::from(step[*class]).ln();
                    let mut extended = prefix.clone();
                    extended.push(*class);
                    // a repeated token only extends the prefix across a blank, otherwise the
                    // two steps collapse into the prefix's last token
                    let extends_from = if prefix.last() == Some(class) {
                        let same = next
                            .entry(prefix.clone())
                            .or_insert(PrefixScore::IMPOSSIBLE);
                        same.ending_in_token =
                            log_add(same.ending_in_token, score.ending_in_token + probability);
                        score.ending_in_blank
                    } else {
                        total
                    };
                    let grown = next.entry(extended).or_insert(PrefixScore::IMPOSSIBLE);
                    grown.ending_in_token =
                        log_add(grown.ending_in_token, extends_from + probability);
                }
            }
            beam = next.into_iter().collect();
            beam.sort_by(|(_, a), (_, b)| b.total().total_cmp(&a.total()));
            beam.truncate(self.beam_width);
        }
        let (best, score) = beam.swap_remove(0);
        let tokens: Vec<&str> = self.tokens().collect();
        let text: String = best
            .iter()
            .map(|class| tokens[self.token_index(*class)])
            .collect();
        let confidence = if best.is_empty() {
            0.0
        } else {
            (score.total() / steps as f64).exp() as f32
        };
        RecognizedText { text, confidence }
    }

    fn decode_row(&self, scores: &[f32], classes: usize) -> RecognizedText {
        match self.decoding_method {
            CtcDecodingMethod::Greedy => self.greedy_row(scores, classes),
            CtcDecodingMethod::BeamSearch => self.beam_search_row(scores, classes),
        }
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
        let scores = finite_f32_from_le_bytes(
            tensor
                .data
                .system_bytes(g2g_core::log::short_type_name::<Self>())?,
        )?;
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
        if self.dictionary.is_empty()
            || self.blank_index >= self.class_count()
            || self.beam_width == 0
        {
            return Err(G2gError::NotConfigured);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        CTC_PROPS
    }

    fn output_domain_follows_input(&self) -> bool {
        true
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
            "decoding-method" => {
                let nick = value.as_str().ok_or(PropError::Type)?;
                self.decoding_method =
                    CtcDecodingMethod::from_nick(nick).ok_or(PropError::Value)?;
            }
            "beam-width" => {
                let width = value.as_uint().ok_or(PropError::Type)?;
                if width == 0 {
                    return Err(PropError::Value);
                }
                self.beam_width = usize::try_from(width).map_err(|_| PropError::Value)?;
            }
            "top-k" => {
                let count = value.as_uint().ok_or(PropError::Type)?;
                self.top_k = usize::try_from(count).map_err(|_| PropError::Value)?;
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
            "decoding-method" => Some(PropValue::Str(self.decoding_method.nick().into())),
            "beam-width" => Some(PropValue::Uint(self.beam_width as u64)),
            "top-k" => Some(PropValue::Uint(self.top_k as u64)),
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
    PropertySpec::new(
        "decoding-method",
        PropKind::Str,
        "beam-search keeps the likeliest prefixes, greedy takes the likeliest class per step",
    )
    .with_default("beam-search")
    .with_enum_values("beam-search | greedy"),
    PropertySpec::new(
        "beam-width",
        PropKind::Uint,
        "number of prefixes beam search keeps after each step",
    )
    .with_default("10")
    .with_range("1", "18446744073709551615"),
    PropertySpec::new(
        "top-k",
        PropKind::Uint,
        "number of likeliest classes beam search extends each prefix with per step, 0 for all",
    )
    .with_default("0"),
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
    use g2g_core::{BBox, ObjectDetection, TensorLayout, TensorMemory, TensorShape};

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
            data: TensorMemory::System(f32_le_bytes(values.into_iter())),
            row_nodes,
        }
    }

    #[test]
    fn repeats_collapse_and_blanks_split_them() {
        let decoder = abc_decoder();
        let row = decoder.greedy_row(&scores(4, &[1, 1, 0, 1, 2, 0, 0, 3]), 4);
        assert_eq!(row.text, "aabc");
        assert!((row.confidence - 0.9).abs() < 1e-6);
    }

    #[test]
    fn a_blank_at_the_last_index_shifts_nothing() {
        let decoder = abc_decoder().with_blank_index(3);
        let row = decoder.greedy_row(&scores(4, &[0, 3, 1, 2, 2]), 4);
        assert_eq!(row.text, "abc");
    }

    #[test]
    fn implicit_space_adds_a_space_class_after_the_dictionary() {
        let mut decoder = abc_decoder();
        decoder
            .set_property("implicit-space", PropValue::Bool(true))
            .unwrap();
        let row = decoder.greedy_row(&scores(5, &[1, 4, 2]), 5);
        assert_eq!(row.text, "a b");
    }

    #[test]
    fn beam_search_sums_the_paths_greedy_splits() {
        // per step: blank 0.6, "a" 0.4. Greedy reads two blanks, but "a" has three
        // paths (a-, -a, aa) summing to 0.64 against 0.36 for the empty text
        let decoder = CtcTextDecoder::new().with_dictionary(vec!["a".into()]);
        let steps = [0.6, 0.4, 0.6, 0.4];
        assert_eq!(decoder.greedy_row(&steps, 2).text, "");
        let row = decoder.beam_search_row(&steps, 2);
        assert_eq!(row.text, "a");
        assert!((row.confidence - 0.8).abs() < 1e-6);
    }

    #[test]
    fn beam_search_keeps_a_repeat_only_across_a_blank() {
        let decoder = abc_decoder();
        let row = decoder.beam_search_row(&scores(4, &[1, 1, 0, 1, 2, 2, 0, 3]), 4);
        assert_eq!(row.text, "aabc");
    }

    #[test]
    fn top_k_keeps_the_likeliest_classes_and_never_the_blank() {
        let step = [0.4, 0.1, 0.3, 0.2];
        assert_eq!(abc_decoder().candidate_classes(&step), vec![1, 2, 3]);
        assert_eq!(
            abc_decoder().with_top_k(2).candidate_classes(&step),
            vec![2, 3]
        );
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
