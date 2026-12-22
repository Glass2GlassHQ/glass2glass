// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(windows, feature = "ort-winml-wgpu"))]

#[path = "../../g2g-plugins/tests/common/annexb.rs"]
mod annexb;
#[path = "../../g2g-plugins/tests/decode_ref/mod.rs"]
mod decode_ref;
#[path = "../../g2g-plugins/tests/common/hardware_decode.rs"]
mod hardware_decode;
mod onnx {
    include!("util/onnx_fixture.rs");
}

use g2g_core::memory::MemoryDomainKind;
use g2g_core::runtime::block_on;
use g2g_core::{
    AsyncElement, Caps, Colorimetry, Dim, Interlace, MemoryDomain, PipelinePacket, PixelAspect,
    PropValue, Rate, RawVideoFormat, TensorDType, TensorLayout, TensorShape,
};
use g2g_ml::ortinfer::OrtInference;
use g2g_ml::wgpupreprocess::{WgpuBufferOwner, WgpuPreprocess};
use g2g_plugins::d3d12videodec::{open_d3d12_decode_device, D3D12Backend, D3D12VideoError};
use g2g_plugins::hardwaredec::H264;
use hardware_decode::{decode, Collect, BOTTOM_PADDED};

const NVIDIA_VENDOR_ID: u32 = 0x10de;

fn inference(width: u32, height: u32) -> OrtInference {
    let model = std::env::temp_dir().join("g2g_m2734_identity.onnx");
    std::fs::write(
        &model,
        onnx::identity_model(&[1, 3, u64::from(height), u64::from(width)]),
    )
    .expect("write model");
    let mut element = OrtInference::new();
    element
        .set_property("execution-provider", PropValue::Str("nvtensorrtrtx".into()))
        .expect("nvtensorrtrtx is built in");
    element
        .set_property("model", PropValue::Str(model.to_str().unwrap().into()))
        .expect("TensorRT-RTX loads on this host");
    element
        .set_property("tensor-input", PropValue::Bool(true))
        .expect("tensor input");
    element
        .configure_pipeline(&Caps::Tensor {
            dtype: TensorDType::F32,
            shape: TensorShape::new([1, 3, height, width]),
            layout: TensorLayout::Nchw,
        })
        .expect("configure ortinfer");
    element
}

fn data_frame(collect: Collect) -> g2g_core::frame::Frame {
    collect
        .into_frames()
        .into_iter()
        .next()
        .expect("a data frame")
}

#[test]
fn decoded_textures_reach_tensorrt_rtx_without_leaving_the_gpu() {
    match block_on(open_d3d12_decode_device()) {
        Ok(device) if device.gpu_context().adapter.get_info().vendor == NVIDIA_VENDOR_ID => {}
        Ok(_) | Err(D3D12VideoError::NoD3D12Adapter) => {
            eprintln!("skipping: no NVIDIA D3D12 adapter");
            return;
        }
        Err(error) => panic!("open D3D12 decode device: {error:?}"),
    }
    let (width, height) = BOTTOM_PADDED.picture;
    let (_decoder, decoded, result) =
        decode::<D3D12Backend<H264>>(&BOTTOM_PADDED, MemoryDomainKind::WgpuTexture);
    result.expect("decode");
    let pictures = decoded.into_frames();
    assert!(!pictures.is_empty());

    let mut preprocess = WgpuPreprocess::new().with_gpu_output();
    preprocess
        .configure_pipeline(&Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate: Rate::Fixed(30 << 16),
            interlace: Interlace::Any,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::Any,
        })
        .expect("configure wgpupreprocess");
    let mut infer = inference(width, height);
    for picture in pictures {
        assert!(matches!(picture.domain, MemoryDomain::WgpuTexture(_)));
        let mut tensors = Collect::default();
        block_on(preprocess.process(PipelinePacket::DataFrame(picture), &mut tensors))
            .expect("preprocess");
        let tensor = data_frame(tensors);
        let MemoryDomain::WgpuBuffer(buffer) = &tensor.domain else {
            panic!("wgpupreprocess gpu-output must emit a wgpu buffer");
        };
        let expected = buffer
            .keep_alive()
            .as_any()
            .downcast_ref::<WgpuBufferOwner>()
            .expect("a wgpupreprocess buffer")
            .read_back()
            .expect("read the tensor back");

        let mut outputs = Collect::default();
        block_on(infer.process(PipelinePacket::DataFrame(tensor), &mut outputs)).expect("infer");
        let output = data_frame(outputs);
        let output = output.domain.as_system_slice().expect("system output");

        assert!(expected.iter().any(|&byte| byte != 0));
        assert_eq!(output, &expected[..]);
    }
}
