// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Launch-line registration for the ML elements.
//!
//! The stock element registry is assembled in `g2g-plugins`, which does not
//! depend on `g2g-ml`, so an app that wants the ML elements by name calls
//! [`register`] on the registry it built:
//!
//! ```ignore
//! let mut reg = g2g_plugins::registry::default_registry();
//! g2g_ml::register(&mut reg);
//! let graph = parse_launch(&reg, "... ! ortinfer model=yolov8n.onnx ! detectionpostprocess")?;
//! ```
//!
//! Behind the `launch` feature: the `Registry` and the pad templates live behind
//! g2g-core's `runtime`, which the default `g2g-ml` build does not pull.

#[cfg(any(
    feature = "ort",
    feature = "executorch",
    all(target_os = "linux", feature = "openvx"),
    feature = "wgpu",
    feature = "analytics",
    feature = "whisper",
    feature = "llama"
))]
use g2g_core::runtime::LaunchFactory;
use g2g_core::runtime::Registry;

/// Register the text-constructible ML elements under their launch names:
/// `ortinfer` (`ort`), `executorchinfer` (`executorch`), `ovxinference` (`openvx`), `wgpupreprocess`
/// (`wgpu`), `detectionpostprocess`, `videotensorpreproc`, `classifiertensordecoder`, `crafttensordec` and `ctctexttensordec` (`analytics`), `orttensorinfer` (`ort` and `analytics`), `whispertranscribe`
/// (`whisper`), `llamachat` (`llama`). Each is present only when the
/// feature that builds the element is on, so this is a no-op in a build with none
/// of them. `WgpuInference` is excluded: it is constructed from weight tensors and
/// shapes, which a text line cannot express.
///
/// Returns the registry so the call can chain onto a builder expression.
pub fn register(reg: &mut Registry) -> &mut Registry {
    #[cfg(feature = "ort")]
    reg.register_launch(
        LaunchFactory::of::<crate::ortinfer::OrtInference>(
            "ortinfer",
            // Model-less: the `model` property loads the session (M820).
            || Box::new(crate::ortinfer::OrtInference::new()),
        )
        .with_experimental(),
    );
    #[cfg(feature = "executorch")]
    reg.register_launch(
        LaunchFactory::of::<crate::executorchinfer::ExecutorchInference>(
            "executorchinfer",
            // Model-less: the `model` property loads the program.
            || Box::new(crate::executorchinfer::ExecutorchInference::new()),
        )
        .with_experimental(),
    );
    #[cfg(all(target_os = "linux", feature = "openvx"))]
    reg.register_launch(
        LaunchFactory::of::<crate::ovxinfer::OvxInference>(
            "ovxinference",
            // Model-less: the `model` property loads the network binary graph.
            || Box::new(crate::ovxinfer::OvxInference::new()),
        )
        .with_experimental(),
    );
    #[cfg(feature = "whisper")]
    reg.register_launch(
        LaunchFactory::of::<crate::whispertranscribe::WhisperTranscribe>(
            "whispertranscribe",
            // Model-less: the `model` property loads the whisper model.
            || Box::new(crate::whispertranscribe::WhisperTranscribe::new()),
        )
        .with_experimental(),
    );
    #[cfg(feature = "llama")]
    reg.register_launch(
        LaunchFactory::of::<crate::llamachat::LlamaChat>(
            "llamachat",
            // Model-less: the `model` property loads the GGUF.
            || Box::new(crate::llamachat::LlamaChat::new()),
        )
        .with_experimental(),
    );
    #[cfg(feature = "wgpu")]
    reg.register_launch(
        LaunchFactory::of::<crate::wgpupreprocess::WgpuPreprocess>("wgpupreprocess", || {
            Box::new(crate::wgpupreprocess::WgpuPreprocess::new())
        })
        .with_experimental(),
    );
    #[cfg(feature = "analytics")]
    reg.register_launch(LaunchFactory::of::<crate::detect::DetectionPostprocess>(
        "detectionpostprocess",
        // The YOLO defaults the in-tree detector graphs use; `conf-threshold` /
        // `iou-threshold` override them.
        || Box::new(crate::detect::DetectionPostprocess::new(0.25, 0.45)),
    ));
    #[cfg(feature = "analytics")]
    reg.register_launch(
        LaunchFactory::of::<crate::videotensorpreproc::VideoTensorPreproc>(
            "videotensorpreproc",
            || Box::new(crate::videotensorpreproc::VideoTensorPreproc::new()),
        )
        .with_experimental(),
    );
    #[cfg(feature = "analytics")]
    reg.register_launch(
        LaunchFactory::of::<crate::classifydecode::ClassifierDecoder>(
            "classifiertensordecoder",
            || Box::new(crate::classifydecode::ClassifierDecoder::new()),
        )
        .with_experimental(),
    );
    #[cfg(feature = "analytics")]
    reg.register_launch(
        LaunchFactory::of::<crate::craftdecode::CraftDecoder>("crafttensordec", || {
            Box::new(crate::craftdecode::CraftDecoder::new())
        })
        .with_experimental(),
    );
    #[cfg(feature = "analytics")]
    reg.register_launch(
        LaunchFactory::of::<crate::ctcdecode::CtcTextDecoder>("ctctexttensordec", || {
            Box::new(crate::ctcdecode::CtcTextDecoder::new())
        })
        .with_experimental(),
    );
    #[cfg(all(feature = "ort", feature = "analytics"))]
    reg.register_launch(
        LaunchFactory::of::<crate::orttensorinfer::OrtTensorInference>(
            "orttensorinfer",
            // Model-less: the `model` property loads the session.
            || Box::new(crate::orttensorinfer::OrtTensorInference::new()),
        )
        .with_experimental(),
    );
    #[cfg(all(feature = "ort", feature = "analytics"))]
    reg.register_launch(
        LaunchFactory::of::<crate::ortsegment::OrtSegmentation>(
            "ortsegment",
            // Model-less: the `model` property loads the session.
            || Box::new(crate::ortsegment::OrtSegmentation::new()),
        )
        .with_experimental(),
    );
    reg
}
