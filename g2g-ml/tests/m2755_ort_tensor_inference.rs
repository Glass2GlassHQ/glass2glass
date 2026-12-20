// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

// cargo test -p g2g-ml --features ort,analytics --test m2755_ort_tensor_inference

#![cfg(all(feature = "ort", feature = "analytics"))]

use g2g_core::frame::Frame;
use g2g_core::memory::{MemoryDomain, SystemSlice};
use g2g_core::{
    AsyncElement, Caps, FrameTiming, G2gError, NamedTensor, OutputSink, PipelinePacket,
    PushOutcome, TensorDType, TensorLayout, TensorMemory, TensorMeta, TensorShape,
};
use g2g_ml::orttensorinfer::OrtTensorInference;
use g2g_ml::tensor_bytes::f32_le_bytes;

mod onnx {
    include!("util/onnx_fixture.rs");
}

#[derive(Default)]
struct FrameSink {
    frames: Vec<Frame>,
}

impl OutputSink for FrameSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        if let Some(PipelinePacket::DataFrame(frame)) = packet_slot.take() {
            self.frames.push(frame);
        }
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

fn model_file(name: &str, model: Vec<u8>) -> String {
    let path = std::env::temp_dir().join(format!("g2g_m2755_{name}.onnx"));
    std::fs::write(&path, model).expect("write fixture model");
    path.to_str().unwrap().to_owned()
}

fn any_caps() -> Caps {
    Caps::Tensor {
        dtype: TensorDType::F32,
        shape: TensorShape::new([1]),
        layout: TensorLayout::Nchw,
    }
}

fn frame_with(tensor: Option<NamedTensor>) -> Frame {
    let mut frame = Frame {
        domain: MemoryDomain::System(SystemSlice::from_boxed(Box::new([0u8; 4]))),
        timing: FrameTiming::default(),
        sequence: 0,
        meta: Default::default(),
    };
    if let Some(tensor) = tensor {
        let mut tensors = TensorMeta::new();
        tensors.push(tensor);
        frame.meta.attach(tensors);
    }
    frame
}

fn crops(dims: [u32; 4], row_nodes: Vec<usize>) -> (NamedTensor, Vec<f32>) {
    let count = dims.iter().product::<u32>() as usize;
    let values: Vec<f32> = (0..count).map(|index| index as f32 / 8.0).collect();
    let tensor = NamedTensor {
        name: String::from("crops"),
        dtype: TensorDType::F32,
        shape: TensorShape::from_slice(&dims).unwrap(),
        layout: TensorLayout::Nchw,
        data: TensorMemory::System(f32_le_bytes(values.iter().copied())),
        row_nodes,
    };
    (tensor, values)
}

async fn run(element: &mut OrtTensorInference, frame: Frame) -> Frame {
    element.configure_pipeline(&any_caps()).unwrap();
    let mut sink = FrameSink::default();
    element
        .process(PipelinePacket::DataFrame(frame), &mut sink)
        .await
        .unwrap();
    sink.frames.pop().expect("frame forwarded")
}

fn output(frame: &Frame, name: &str) -> (Vec<u32>, Vec<f32>, Vec<usize>) {
    let tensor = frame
        .meta
        .get::<TensorMeta>()
        .and_then(|tensors| tensors.get(name))
        .expect("output attached");
    let TensorMemory::System(bytes) = &tensor.data else {
        panic!("onnx runtime outputs are in system memory");
    };
    let values = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect();
    (
        tensor.shape.dims().to_vec(),
        values,
        tensor.row_nodes.clone(),
    )
}

#[tokio::test]
async fn a_dynamic_model_runs_the_crops_at_their_own_shape() {
    let path = model_file(
        "dynamic",
        onnx::symbolic_identity_model(&[None, Some(3), Some(2), None]),
    );
    let mut element = OrtTensorInference::new()
        .with_input_tensor("crops")
        .with_tensor_name("out");
    element.load_model(&path).unwrap();
    let (tensor, values) = crops([2, 3, 2, 5], vec![4, 7]);

    let frame = run(&mut element, frame_with(Some(tensor))).await;

    let (dims, got, row_nodes) = output(&frame, "out");
    assert_eq!(dims, vec![2, 3, 2, 5]);
    assert_eq!(got, values);
    assert_eq!(
        row_nodes,
        vec![4, 7],
        "each output row keeps its detection node"
    );
}

#[tokio::test]
async fn a_one_row_model_runs_once_per_row_and_stacks_the_outputs() {
    let path = model_file("one_row", onnx::identity_model(&[1, 3, 2, 2]));
    let mut element = OrtTensorInference::new()
        .with_input_tensor("crops")
        .with_tensor_name("out");
    element.load_model(&path).unwrap();
    let (tensor, values) = crops([3, 3, 2, 2], vec![0, 1, 2]);

    let frame = run(&mut element, frame_with(Some(tensor))).await;

    let (dims, got, row_nodes) = output(&frame, "out");
    assert_eq!(dims, vec![3, 3, 2, 2]);
    assert_eq!(got, values);
    assert_eq!(row_nodes, vec![0, 1, 2]);
}

#[tokio::test]
async fn a_frame_without_the_input_tensor_passes_through() {
    let path = model_file(
        "pass",
        onnx::symbolic_identity_model(&[None, Some(3), Some(2), None]),
    );
    let mut element = OrtTensorInference::new()
        .with_input_tensor("crops")
        .with_tensor_name("out");
    element.load_model(&path).unwrap();

    let frame = run(&mut element, frame_with(None)).await;

    assert!(frame.meta.get::<TensorMeta>().is_none());
}

#[test]
fn configure_fails_without_a_model() {
    let mut element = OrtTensorInference::new();
    assert!(matches!(
        element.configure_pipeline(&any_caps()),
        Err(G2gError::NotConfigured)
    ));
}
