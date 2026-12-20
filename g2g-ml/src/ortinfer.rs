// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! ONNX Runtime inference element (`ort` backend, design/ml.md).
//!
//! `OrtInference` is the shared [`Inference`] element on [`OrtBackend`]: the
//! element body is backend-agnostic, and this module loads and runs an ONNX
//! session under it.
//!
//! `OrtInference` is an `AsyncElement` transform that negotiates
//! `Caps::RawVideo` on its input pad and `Caps::Tensor` on its output pad,
//! exactly like any other element in the graph. Each RGBA frame is converted
//! to a normalized f32 NCHW tensor (RGB, `value / 255`), run through the
//! session, and the model's first output is emitted as a `DataFrame` whose
//! bytes are the output tensor's f32 little-endian values, under
//! `Caps::Tensor { F32, shape, Nchw }`.
//!
//! `with_tensor_input()` switches the input pad to `Caps::Tensor` (an
//! already-normalized f32 NCHW `[1, 3, H, W]`, e.g. from `WgpuPreprocess` /
//! `WebGPUPreprocess`), fed straight to the session with no CPU normalize.
//!
//! The model can also be loaded after construction, through the `model` property
//! (a file path) or [`load_model`](Inference::load_model), which is what lets
//! a launch line say `ortinfer model=yolov8n.onnx tensor-input=true`. Until a
//! model is loaded, negotiation and `process` fail with `NotConfigured`.
//!
//! v1 model contract (checked at construction, fails loud):
//! - exactly one input and one output, both f32 tensors
//! - input is rank-4 `[N, 3, H, W]` with `N` 1 (or dynamic, treated as 1)
//!   and static `H`/`W`: the element then accepts RGBA exactly at `W x H`
//! - output dims static (a dynamic leading batch dim is treated as 1)
//!
//! Execution providers: `from_memory` uses ONNX Runtime's default (CPU) EP;
//! `from_memory_with_directml` and `from_memory_with_cuda` register
//! a GPU EP ahead of the CPU fallback (best-effort, so the pipeline keeps
//! flowing without the device). For Android edge, `from_memory_with_nnapi`
//! (NPU / GPU / DSP via NNAPI), `from_memory_with_xnnpack` (ARM-optimized CPU),
//! and `from_memory_for_android` (NNAPI then XNNPACK then CPU, the
//! delegate-with-fallback shape) are the same constructor pattern. All EP
//! choices are constructor variants; the element shape never changes. TensorRT,
//! OpenVINO, ROCm and MIGraphX have the same constructors behind their features.
//! A launch line names the provider instead (`execution-provider=cuda`, or
//! `dml` for DirectML as gst's `onnxinference` names it), and
//! that path fails the load loud when the provider cannot be enabled.

use crate::inference::{
    Inference, InferenceBackend, LoadedModel, ModelGeometry, ModelOutput, MODEL_PROP, ONLY_ON_PROP,
    TENSOR_INPUT_PROP,
};
#[cfg(feature = "analytics")]
use crate::inference::{ATTACH_TENSOR_PROP, TENSOR_NAME_PROP};
use crate::model_dims::{input_geometry, static_output_dims};
use crate::tensor_bytes::f32_le_bytes;

use ::ort::session::builder::SessionBuilder;
use ::ort::session::{Session, SessionInputs, SessionOutputs};
use ::ort::value::{Tensor, TensorElementType, ValueType};

use g2g_core::memory::{GpuDevice, GpuVendor};
use g2g_core::{
    G2gError, HardwareError, PropError, PropKind, PropValue, PropertySpec, TensorDType,
    TensorLayout,
};

/// A loaded session plus the geometry read off it, the state every graph method
/// needs. Separate from the element so the element exists before a model does:
/// a launch line builds `ortinfer` bare and the `model` property loads this.
#[derive(Debug)]
pub struct OrtModel {
    session: Session,
    input_name: String,
    output_names: Vec<String>,
    geometry: ModelGeometry,
    #[cfg(any(
        all(
            target_os = "linux",
            any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
        ),
        all(any(target_os = "linux", windows), feature = "ort-hip")
    ))]
    gpu_inputs: GpuTensorInputs,
    #[cfg(all(windows, feature = "ort-winml-wgpu"))]
    d3d12_imports: d3d12_input::D3d12TensorImports,
    #[cfg(all(windows, feature = "ort-winml-wgpu"))]
    provider: ExecutionProvider,
    #[cfg(any(
        all(target_os = "linux", feature = "ort-cuda-wgpu"),
        all(any(target_os = "linux", windows), feature = "ort-hip"),
        all(windows, feature = "ort-winml-wgpu")
    ))]
    device_ordinal: i32,
}

/// Which execution provider a text-constructed element runs the session on.
/// The `from_memory_with_*` constructors are the equivalent for code, and differ
/// in intent: those register best-effort and fall back to the CPU, where naming
/// one here is a request that fails loud if it cannot be honoured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionProvider {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "tensorrt")]
    TensorRt,
    #[cfg(feature = "openvino")]
    OpenVino,
    #[cfg(feature = "rocm")]
    Rocm,
    #[cfg(feature = "migraphx")]
    MiGraphX,
    #[cfg(feature = "directml")]
    DirectMl,
    #[cfg(all(windows, feature = "winml"))]
    WindowsMl(crate::winml::WindowsMlProvider),
}

#[cfg(any(
    feature = "cuda",
    feature = "tensorrt",
    feature = "openvino",
    feature = "rocm",
    feature = "migraphx",
    feature = "directml"
))]
fn register_built_in(
    mut builder: SessionBuilder,
    provider: impl ::ort::ep::ExecutionProvider,
    name: &str,
) -> Result<SessionBuilder, G2gError> {
    provider.register(&mut builder).map_err(|error| {
        // the caller only sees "invalid value", so name the cause here,
        // usually a missing runtime library or an ONNX Runtime built without it
        g2g_core::g2g_error!(
            g2g_core::log::Target::category("OrtInference"),
            "{name} execution provider could not be enabled, check its runtime \
             libraries and the ONNX Runtime build: {error}"
        );
        G2gError::Hardware(HardwareError::Other)
    })?;
    Ok(builder)
}

impl ExecutionProvider {
    fn parse(name: &str) -> Option<Self> {
        #[cfg(all(windows, feature = "winml"))]
        if let Some(provider) = crate::winml::WINDOWS_ML_PROVIDERS
            .iter()
            .find(|provider| provider.launch_name == name)
        {
            return Some(Self::WindowsMl(*provider));
        }
        match name {
            "cpu" => Some(Self::Cpu),
            #[cfg(feature = "cuda")]
            "cuda" => Some(Self::Cuda),
            #[cfg(feature = "tensorrt")]
            "tensorrt" => Some(Self::TensorRt),
            #[cfg(feature = "openvino")]
            "openvino" => Some(Self::OpenVino),
            #[cfg(feature = "rocm")]
            "rocm" => Some(Self::Rocm),
            #[cfg(feature = "migraphx")]
            "migraphx" => Some(Self::MiGraphX),
            #[cfg(feature = "directml")]
            "dml" => Some(Self::DirectMl),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            #[cfg(feature = "cuda")]
            Self::Cuda => "cuda",
            #[cfg(feature = "tensorrt")]
            Self::TensorRt => "tensorrt",
            #[cfg(feature = "openvino")]
            Self::OpenVino => "openvino",
            #[cfg(feature = "rocm")]
            Self::Rocm => "rocm",
            #[cfg(feature = "migraphx")]
            Self::MiGraphX => "migraphx",
            #[cfg(feature = "directml")]
            Self::DirectMl => "dml",
            #[cfg(all(windows, feature = "winml"))]
            Self::WindowsMl(provider) => provider.launch_name,
        }
    }

    /// Register the provider on `builder` directly: `with_execution_providers`
    /// swallows a failure and leaves the session on the CPU, an order of
    /// magnitude slower, where a named provider has to fail loud.
    #[cfg(any(
        feature = "cuda",
        feature = "tensorrt",
        feature = "openvino",
        feature = "rocm",
        feature = "migraphx",
        feature = "directml",
        feature = "winml"
    ))]
    fn register(
        self,
        builder: SessionBuilder,
        device_ordinal: i32,
    ) -> Result<SessionBuilder, G2gError> {
        match self {
            Self::Cpu => Ok(builder),
            #[cfg(all(windows, feature = "winml"))]
            Self::WindowsMl(provider) => {
                register_windows_ml_provider(builder, provider, device_ordinal)
            }
            #[cfg(feature = "cuda")]
            Self::Cuda => register_built_in(
                builder,
                ::ort::ep::CUDA::default().with_device_id(device_ordinal),
                self.name(),
            ),
            #[cfg(feature = "tensorrt")]
            Self::TensorRt => register_built_in(
                builder,
                ::ort::ep::TensorRT::default().with_device_id(device_ordinal),
                self.name(),
            ),
            #[cfg(feature = "openvino")]
            Self::OpenVino => {
                register_built_in(builder, ::ort::ep::OpenVINO::default(), self.name())
            }
            #[cfg(feature = "rocm")]
            Self::Rocm => register_built_in(
                builder,
                ::ort::ep::ROCm::default().with_device_id(device_ordinal),
                self.name(),
            ),
            #[cfg(feature = "migraphx")]
            Self::MiGraphX => register_built_in(
                builder,
                ::ort::ep::MIGraphX::default().with_device_id(device_ordinal),
                self.name(),
            ),
            #[cfg(feature = "directml")]
            Self::DirectMl => register_built_in(
                builder,
                ::ort::ep::DirectML::default().with_device_id(device_ordinal),
                self.name(),
            ),
        }
    }

    #[cfg(not(any(
        feature = "cuda",
        feature = "tensorrt",
        feature = "openvino",
        feature = "rocm",
        feature = "migraphx",
        feature = "directml",
        feature = "winml"
    )))]
    fn register(
        self,
        builder: SessionBuilder,
        _device_ordinal: i32,
    ) -> Result<SessionBuilder, G2gError> {
        Ok(builder)
    }

    fn vendor(self) -> Option<GpuVendor> {
        match self {
            Self::Cpu => None,
            #[cfg(feature = "cuda")]
            Self::Cuda => Some(GpuVendor::Nvidia),
            #[cfg(feature = "tensorrt")]
            Self::TensorRt => Some(GpuVendor::Nvidia),
            #[cfg(feature = "openvino")]
            Self::OpenVino => None,
            #[cfg(feature = "rocm")]
            Self::Rocm => Some(GpuVendor::Amd),
            #[cfg(feature = "migraphx")]
            Self::MiGraphX => Some(GpuVendor::Amd),
            // DirectML runs on any vendor's D3D12 adapter
            #[cfg(feature = "directml")]
            Self::DirectMl => None,
            #[cfg(all(windows, feature = "winml"))]
            Self::WindowsMl(provider) => provider.vendor,
        }
    }
}

#[derive(Debug)]
pub struct OrtBackend {
    /// Execution provider registered when the model loads.
    provider: ExecutionProvider,
    device_id: Option<i32>,
}

impl Default for OrtBackend {
    fn default() -> Self {
        Self {
            provider: ExecutionProvider::Cpu,
            device_id: None,
        }
    }
}

// onnx runtime's gpu providers run on device 0 unless their options name another
const DEFAULT_DEVICE_ORDINAL: i32 = 0;

impl OrtBackend {
    pub(crate) fn device_ordinal(&self) -> i32 {
        self.device_id.unwrap_or(DEFAULT_DEVICE_ORDINAL)
    }

    pub(crate) fn session(&self, path: &str) -> Result<Session, G2gError> {
        let mut builder = self
            .provider
            .register(session_builder()?, self.device_ordinal())?;
        builder.commit_from_file(path).map_err(ort_err)
    }
}

/// # Example
///
/// ```no_run
/// use g2g_ml::ortinfer::OrtInference;
///
/// // gst-launch style: ortinfer model=yolov8n.onnx
/// let element = OrtInference::from_file("yolov8n.onnx").unwrap();
/// let tensor_fed = OrtInference::from_file("yolov8n.onnx")
///     .unwrap()
///     .with_tensor_input();
/// ```
pub type OrtInference = Inference<OrtBackend>;

impl InferenceBackend for OrtBackend {
    type Model = OrtModel;

    const PROPERTIES: &'static [PropertySpec] = ORT_INFER_PROPS;

    fn load(&self, path: &str) -> Result<OrtModel, G2gError> {
        let model = OrtModel::load(self.session(path)?)?;
        #[cfg(any(
            all(target_os = "linux", feature = "ort-cuda-wgpu"),
            all(any(target_os = "linux", windows), feature = "ort-hip"),
            all(windows, feature = "ort-winml-wgpu")
        ))]
        let model = OrtModel {
            device_ordinal: self.device_ordinal(),
            ..model
        };
        #[cfg(all(windows, feature = "ort-winml-wgpu"))]
        let model = OrtModel {
            provider: self.provider,
            ..model
        };
        Ok(model)
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "execution-provider" => {
                let name = value.as_str().ok_or(PropError::Type)?;
                self.provider = ExecutionProvider::parse(name).ok_or(PropError::Value)?;
                Ok(())
            }
            "device-id" => {
                self.device_id = match value.as_int().ok_or(PropError::Type)? {
                    -1 => None,
                    ordinal => Some(
                        i32::try_from(ordinal)
                            .ok()
                            .filter(|ordinal| *ordinal >= 0)
                            .ok_or(PropError::Value)?,
                    ),
                };
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "execution-provider" => Some(PropValue::Str(String::from(self.provider.name()))),
            "device-id" => Some(PropValue::Int(self.device_id.map_or(-1, i64::from))),
            _ => None,
        }
    }

    fn gpu_device(&self) -> Option<GpuDevice> {
        let vendor = self.provider.vendor()?;
        Some(GpuDevice {
            vendor,
            ordinal: self.device_ordinal(),
        })
    }
}

impl Inference<OrtBackend> {
    /// Build a session from in-memory ONNX model bytes and validate the v1
    /// model contract (see module docs).
    pub fn from_memory(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let mut builder = session_builder()?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    /// As [`from_memory`], with the DirectML execution provider (D3D12 GPU,
    /// Windows) registered ahead of the CPU fallback. Registration is
    /// best-effort per ort's dispatch default: on a host without a usable
    /// DirectML device the session silently runs on the CPU, so the
    /// pipeline keeps flowing either way.
    #[cfg(feature = "directml")]
    pub fn from_memory_with_directml(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let builder = session_builder()?;
        let mut builder = builder
            .with_execution_providers([::ort::ep::DirectML::default().build()])
            .map_err(ort_err)?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    /// As [`from_memory`], with the CUDA execution provider (NVIDIA GPU)
    /// registered ahead of the CPU fallback. Like the DirectML path,
    /// registration is best-effort: on a host without a usable CUDA device or
    /// runtime the session silently runs on the CPU, so the pipeline keeps
    /// flowing either way. The element shape is unchanged; the EP choice is a
    /// constructor variant.
    #[cfg(feature = "cuda")]
    pub fn from_memory_with_cuda(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let builder = session_builder()?;
        let mut builder = builder
            .with_execution_providers([::ort::ep::CUDA::default().build()])
            .map_err(ort_err)?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    /// As [`from_memory`], with the TensorRT execution provider (NVIDIA GPU
    /// through TensorRT's graph compiler) registered ahead of the CPU fallback.
    /// Best-effort like the CUDA path: without the TensorRT runtime libraries
    /// the session silently runs on the CPU.
    #[cfg(feature = "tensorrt")]
    pub fn from_memory_with_tensorrt(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let builder = session_builder()?;
        let mut builder = builder
            .with_execution_providers([::ort::ep::TensorRT::default().build()])
            .map_err(ort_err)?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    /// As [`from_memory`], with the OpenVINO execution provider (Intel CPU, iGPU
    /// or NPU) registered ahead of the CPU fallback. Best-effort like the CUDA
    /// path: the stock ONNX Runtime download lacks OpenVINO, so without an
    /// OpenVINO-enabled build the session silently runs on the CPU.
    #[cfg(feature = "openvino")]
    pub fn from_memory_with_openvino(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let builder = session_builder()?;
        let mut builder = builder
            .with_execution_providers([::ort::ep::OpenVINO::default().build()])
            .map_err(ort_err)?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    /// As [`from_memory`], with the ROCm execution provider (AMD GPU) registered
    /// ahead of the CPU fallback. Best-effort like the CUDA path: `ort` has no
    /// prebuilt ROCm binaries and falls back to the stock download, so without a
    /// ROCm-enabled build the session silently runs on the CPU.
    #[cfg(feature = "rocm")]
    pub fn from_memory_with_rocm(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let builder = session_builder()?;
        let mut builder = builder
            .with_execution_providers([::ort::ep::ROCm::default().build()])
            .map_err(ort_err)?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    /// As [`from_memory`], with the MIGraphX execution provider (AMD's graph
    /// compiler on ROCm) registered ahead of the CPU fallback. Best-effort like
    /// the CUDA path: the stock ONNX Runtime download lacks MIGraphX, so without
    /// a MIGraphX-enabled build the session silently runs on the CPU.
    #[cfg(feature = "migraphx")]
    pub fn from_memory_with_migraphx(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let builder = session_builder()?;
        let mut builder = builder
            .with_execution_providers([::ort::ep::MIGraphX::default().build()])
            .map_err(ort_err)?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    /// As [`from_memory`], with the NNAPI execution provider (Android's system
    /// NeuralNetworks API: NPU / GPU / DSP) registered ahead of the CPU fallback.
    /// Best-effort like the CUDA / DirectML paths: with no usable NNAPI
    /// accelerator the session runs on the CPU, so the pipeline keeps flowing.
    /// Android only, the `nnapi` feature links the Android ORT's NNAPI symbol.
    #[cfg(feature = "nnapi")]
    pub fn from_memory_with_nnapi(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let builder = session_builder()?;
        let mut builder = builder
            .with_execution_providers([::ort::ep::NNAPI::default().build()])
            .map_err(ort_err)?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    /// As [`from_memory`], with the XNNPACK execution provider (ARM-optimized
    /// CPU) registered ahead of ONNX Runtime's default CPU EP. The CPU-side
    /// companion to [`from_memory_with_nnapi`] on Android. Android only, the
    /// `xnnpack` feature links the Android ORT's XNNPACK symbol.
    #[cfg(feature = "xnnpack")]
    pub fn from_memory_with_xnnpack(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let builder = session_builder()?;
        let mut builder = builder
            .with_execution_providers([::ort::ep::XNNPACK::default().build()])
            .map_err(ort_err)?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    /// As [`from_memory`], with the QNN execution provider (Qualcomm AI Engine
    /// Direct: the Hexagon NPU / Adreno GPU on Snapdragon) ahead of the CPU
    /// fallback. Best-effort like the CUDA / NNAPI paths: with no usable QNN
    /// backend the session runs on the CPU, so the pipeline keeps flowing. The
    /// `qnn` feature links the QNN symbol the Qualcomm ONNX Runtime build carries
    /// (a host ORT lacks it, like `nnapi`), so treat it as a Snapdragon-target
    /// feature, never enabled in a host build / CI. QNN is Qualcomm's own NPU
    /// stack, the alternative to reaching the Hexagon through NNAPI.
    #[cfg(feature = "qnn")]
    pub fn from_memory_with_qnn(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let builder = session_builder()?;
        let mut builder = builder
            .with_execution_providers([::ort::ep::QNN::default().build()])
            .map_err(ort_err)?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    /// As [`from_memory`], with the CoreML execution provider (the Apple Neural
    /// Engine / GPU on macOS / iOS) ahead of the CPU fallback. Best-effort like the
    /// CUDA / NNAPI paths: with no usable CoreML device the session runs on the
    /// CPU. The `coreml` feature links the CoreML symbol the Apple ONNX Runtime
    /// build carries (a non-Apple ORT lacks it, like `nnapi`), so treat it as an
    /// Apple-target feature, never enabled in a host (non-Apple) build / CI. The
    /// macOS / iOS sibling of NNAPI / QNN.
    #[cfg(feature = "coreml")]
    pub fn from_memory_with_coreml(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let builder = session_builder()?;
        let mut builder = builder
            .with_execution_providers([::ort::ep::CoreML::default().build()])
            .map_err(ort_err)?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    /// As [`from_memory`], the turnkey Android edge path: NNAPI (accelerator)
    /// preferred, then XNNPACK (ARM CPU), then ONNX Runtime's default CPU EP. ORT
    /// assigns each node to the first listed provider that supports it, so a model
    /// the accelerator cannot fully run still executes (its unsupported nodes drop
    /// to XNNPACK / CPU), the MediaPipe delegate-with-fallback shape in one call.
    #[cfg(all(feature = "nnapi", feature = "xnnpack"))]
    pub fn from_memory_for_android(model_bytes: &[u8]) -> Result<Self, G2gError> {
        let builder = session_builder()?;
        let mut builder = builder
            .with_execution_providers([
                ::ort::ep::NNAPI::default().build(),
                ::ort::ep::XNNPACK::default().build(),
            ])
            .map_err(ort_err)?;
        let session = builder.commit_from_memory(model_bytes).map_err(ort_err)?;
        Self::from_session(session)
    }

    fn from_session(session: Session) -> Result<Self, G2gError> {
        let mut element = Self::new();
        element.model = Some(OrtModel::load(session)?);
        Ok(element)
    }
}

pub(crate) fn extract_outputs(
    output_names: &[String],
    outputs: &SessionOutputs<'_>,
) -> Result<Vec<ModelOutput>, G2gError> {
    output_names
        .iter()
        .map(|name| {
            let value = outputs
                .get(name.as_str())
                .ok_or(G2gError::Hardware(HardwareError::Other))?;
            let (shape, data) = value.try_extract_tensor::<f32>().map_err(ort_err)?;
            Ok(ModelOutput {
                data: f32_le_bytes(data.iter().copied()).into_boxed_slice(),
                dims: shape.iter().map(|d| (*d).max(0) as u32).collect(),
                dtype: g2g_core::TensorDType::F32,
            })
        })
        .collect()
}

impl OrtModel {
    fn load(session: Session) -> Result<Self, G2gError> {
        let [input] = session.inputs() else {
            return Err(G2gError::CapsMismatch);
        };
        let outputs = session.outputs();
        // The input may be f32 (RGBA / f32-tensor path) or quantized u8 / i8 (a
        // quantized model fed an integer tensor). Every output is f32 (a
        // quantized model dequantizes before its outputs).
        let (input_name, (in_dims, input_dtype)) =
            (input.name().to_owned(), input_tensor_dims(input.dtype())?);
        let output_names: Vec<String> = outputs
            .iter()
            .map(|output| output.name().to_owned())
            .collect();
        let output_dims = outputs
            .iter()
            .map(|output| f32_tensor_dims(output.dtype()))
            .collect::<Result<Vec<_>, _>>()?;
        let out_dims = output_dims.first().ok_or(G2gError::CapsMismatch)?;

        let (width, height) = input_geometry(&in_dims)?;
        let output_shape = static_output_dims(out_dims)?;

        Ok(Self {
            session,
            input_name,
            geometry: ModelGeometry {
                width,
                height,
                input_dtype,
                input_layout: TensorLayout::Nchw,
                output_shape,
                output_tensor_count: output_names.len(),
            },
            output_names,
            #[cfg(any(
                all(
                    target_os = "linux",
                    any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
                ),
                all(any(target_os = "linux", windows), feature = "ort-hip")
            ))]
            gpu_inputs: Default::default(),
            #[cfg(all(windows, feature = "ort-winml-wgpu"))]
            d3d12_imports: Default::default(),
            #[cfg(all(windows, feature = "ort-winml-wgpu"))]
            provider: ExecutionProvider::Cpu,
            #[cfg(any(
                all(target_os = "linux", feature = "ort-cuda-wgpu"),
                all(any(target_os = "linux", windows), feature = "ort-hip"),
                all(windows, feature = "ort-winml-wgpu")
            ))]
            device_ordinal: DEFAULT_DEVICE_ORDINAL,
        })
    }

    fn run<'i, 'v: 'i>(
        &mut self,
        input: impl Into<SessionInputs<'i, 'v>>,
    ) -> Result<Vec<ModelOutput>, G2gError> {
        let outputs = self.session.run(input).map_err(ort_err)?;
        extract_outputs(&self.output_names, &outputs)
    }
}

impl LoadedModel for OrtModel {
    fn geometry(&self) -> &ModelGeometry {
        &self.geometry
    }

    /// Run the session on a `[1, 3, H, W]` f32 plane, returning the first
    /// output tensor's little-endian bytes plus its actual dims.
    fn run_f32(&mut self, chw: Vec<f32>) -> Result<Vec<ModelOutput>, G2gError> {
        let (w, h) = (self.geometry.width as i64, self.geometry.height as i64);
        let tensor = Tensor::from_array((vec![1i64, 3, h, w], chw)).map_err(ort_err)?;
        let name = self.input_name.clone();
        self.run(::ort::inputs![name => tensor])
    }

    /// Feed an already-quantized u8 / i8 NCHW `[1, 3, H, W]` tensor straight to the
    /// session (the quantized-model tensor-input path): one byte per element,
    /// no normalize. The bytes are the integer tensor values (i8 reinterpreted from
    /// the byte). Returns the (f32) output, like [`run_f32`](Self::run_f32).
    fn run_int(&mut self, bytes: &[u8]) -> Result<Vec<ModelOutput>, G2gError> {
        let (iw, ih) = (self.geometry.width as i64, self.geometry.height as i64);
        let shape = vec![1i64, 3, ih, iw];
        let name = self.input_name.clone();
        match self.geometry.input_dtype {
            TensorDType::U8 => {
                let t = Tensor::from_array((shape, bytes.to_vec())).map_err(ort_err)?;
                self.run(::ort::inputs![name => t])
            }
            TensorDType::I8 => {
                let data: Vec<i8> = bytes.iter().map(|&b| b as i8).collect();
                let t = Tensor::from_array((shape, data)).map_err(ort_err)?;
                self.run(::ort::inputs![name => t])
            }
            _ => Err(G2gError::CapsMismatch),
        }
    }

    #[cfg(all(
        target_os = "linux",
        any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
    ))]
    fn run_wgpu_f32(
        &mut self,
        tensor: &g2g_core::memory::OwnedWgpuBuffer,
    ) -> Result<Vec<ModelOutput>, G2gError> {
        let len = self.f32_input_len();
        let memory = wgpu_input::stage(
            &mut self.gpu_inputs.wgpu_imports,
            tensor,
            len,
            self.device_ordinal,
        )?;
        self.run_device_f32(memory)
    }

    #[cfg(all(windows, feature = "ort-winml-wgpu"))]
    fn run_wgpu_f32(
        &mut self,
        tensor: &g2g_core::memory::OwnedWgpuBuffer,
    ) -> Result<Vec<ModelOutput>, G2gError> {
        let ExecutionProvider::WindowsMl(provider) = self.provider else {
            g2g_core::g2g_error!(
                g2g_core::log::Target::category("OrtInference"),
                "execution-provider={} cannot read a wgpu tensor, nvtensorrtrtx can",
                self.provider.name()
            );
            return Err(G2gError::UnsupportedDomain);
        };
        let device = windows_ml_device(provider, self.device_ordinal)?;
        let shape = [
            1,
            3,
            i64::from(self.geometry.height),
            i64::from(self.geometry.width),
        ];
        let (input, run_options) = d3d12_input::stage(
            &mut self.d3d12_imports,
            tensor,
            shape,
            &device,
            provider.launch_name,
        )?;
        let name = self.input_name.clone();
        let outputs = self
            .session
            .run_with_options(::ort::inputs![name => input], run_options)
            .map_err(ort_err)?;
        extract_outputs(&self.output_names, &outputs)
    }

    #[cfg(all(any(target_os = "linux", windows), feature = "ort-hip"))]
    fn run_hip_f32(
        &mut self,
        tensor: &g2g_core::memory::OwnedHipBuffer,
    ) -> Result<Vec<ModelOutput>, G2gError> {
        let (width, height) = (self.geometry.width, self.geometry.height);
        let tight =
            g2g_core::meta::PlaneLayout::tight(g2g_core::RawVideoFormat::RgbpF32, width, height)
                .ok_or(G2gError::CapsMismatch)?;
        if tensor.plane_layout().is_some_and(|layout| *layout != tight) {
            return Err(G2gError::CapsMismatch);
        }
        let len = self.f32_input_len();
        let memory = self
            .gpu_inputs
            .hip_memory(tensor, len, self.device_ordinal)?;
        self.run_device_f32(memory)
    }
}

// a tensor's device pointer and the runtime that allocated it
#[cfg(any(
    all(
        target_os = "linux",
        any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
    ),
    all(any(target_os = "linux", windows), feature = "ort-hip")
))]
pub(crate) type DeviceMemory = (u64, ::ort::memory::AllocationDevice<'static>);

#[cfg(any(
    all(
        target_os = "linux",
        any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
    ),
    all(any(target_os = "linux", windows), feature = "ort-hip")
))]
#[derive(Debug, Default)]
pub(crate) struct GpuTensorInputs {
    #[cfg(all(
        target_os = "linux",
        any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
    ))]
    pub(crate) wgpu_imports: wgpu_input::WgpuTensorImports,
    #[cfg(all(any(target_os = "linux", windows), feature = "ort-hip"))]
    hip_device: Option<std::sync::Arc<g2g_plugins::hip::HipDevice>>,
}

#[cfg(all(any(target_os = "linux", windows), feature = "ort-hip"))]
impl GpuTensorInputs {
    pub(crate) fn hip_memory(
        &mut self,
        tensor: &g2g_core::memory::OwnedHipBuffer,
        size: u64,
        device_ordinal: i32,
    ) -> Result<DeviceMemory, G2gError> {
        use g2g_plugins::hip::HipDevice;
        if (tensor.len as u64) < size {
            return Err(G2gError::CapsMismatch);
        }
        if tensor.device_ordinal != device_ordinal {
            g2g_core::g2g_error!(
                g2g_core::log::Target::category("OrtInference"),
                "the tensor is on HIP device {}, but onnx runtime runs on device {}",
                tensor.device_ordinal,
                device_ordinal
            );
            return Err(G2gError::UnsupportedDomain);
        }
        let device = match &self.hip_device {
            Some(device) => std::sync::Arc::clone(device),
            None => {
                let device = HipDevice::open(tensor.vendor, tensor.device_ordinal)?;
                self.hip_device = Some(std::sync::Arc::clone(&device));
                device
            }
        };
        // onnx runtime reads its inputs on its own stream, which does not wait on the producer's event
        device.wait_until_ready(tensor)?;
        let memory_device = match tensor.vendor {
            GpuVendor::Amd => ::ort::memory::AllocationDevice::HIP,
            GpuVendor::Nvidia => ::ort::memory::AllocationDevice::CUDA,
        };
        Ok((tensor.device_pointer, memory_device))
    }
}

#[cfg(any(
    all(
        target_os = "linux",
        any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
    ),
    all(any(target_os = "linux", windows), feature = "ort-hip")
))]
pub(crate) fn device_f32_input(
    (device_pointer, memory_device): DeviceMemory,
    device_ordinal: i32,
    shape: &[i64],
) -> Result<::ort::value::TensorRefMut<'static, f32>, G2gError> {
    let memory = ::ort::memory::MemoryInfo::new(
        memory_device,
        device_ordinal,
        ::ort::memory::AllocatorType::Device,
        ::ort::memory::MemoryType::Default,
    )
    .map_err(ort_err)?;
    // SAFETY: the caller hands over a pointer to every f32 of `shape` on the provider's
    // device, which stays allocated while the returned tensor is used.
    unsafe {
        ::ort::value::TensorRefMut::<f32>::from_raw(
            memory,
            device_pointer as *mut core::ffi::c_void,
            ::ort::value::Shape::new(shape.iter().copied()),
        )
    }
    .map_err(ort_err)
}

#[cfg(any(
    all(target_os = "linux", feature = "ort-cuda-wgpu"),
    all(any(target_os = "linux", windows), feature = "ort-hip")
))]
impl OrtModel {
    fn f32_input_len(&self) -> u64 {
        let ModelGeometry { width, height, .. } = self.geometry;
        3 * u64::from(width) * u64::from(height) * core::mem::size_of::<f32>() as u64
    }

    fn run_device_f32(&mut self, memory: DeviceMemory) -> Result<Vec<ModelOutput>, G2gError> {
        let (w, h) = (self.geometry.width as i64, self.geometry.height as i64);
        let input = device_f32_input(memory, self.device_ordinal, &[1, 3, h, w])?;
        let name = self.input_name.clone();
        self.run(::ort::inputs![name => input])
    }
}

pub(crate) const PROVIDER_PROP: PropertySpec = PropertySpec::new(
    "execution-provider",
    PropKind::Str,
    "execution provider to run the session on: cpu, or one the build includes \
     (cuda, tensorrt, openvino, rocm, migraphx, dml, and with winml the Windows ML \
     catalog's nvtensorrtrtx, openvino, amdgpu, qnn, vitisai, webgpu, and the \
     experimental winmlcg the Windows ML package ships)",
);

pub(crate) const DEVICE_ID_PROP: PropertySpec = PropertySpec::new(
    "device-id",
    PropKind::Int,
    "GPU the provider runs on: the CUDA, HIP or DXGI adapter number for cuda, tensorrt, \
     rocm, migraphx and dml, the nth device a Windows ML provider lists, -1 for \
     the provider's device 0",
)
.with_default("-1")
.with_range("-1", "2147483647");

#[cfg(feature = "analytics")]
static ORT_INFER_PROPS: &[PropertySpec] = &[
    MODEL_PROP,
    TENSOR_INPUT_PROP,
    PROVIDER_PROP,
    DEVICE_ID_PROP,
    ATTACH_TENSOR_PROP,
    TENSOR_NAME_PROP,
    ONLY_ON_PROP,
];
#[cfg(not(feature = "analytics"))]
static ORT_INFER_PROPS: &[PropertySpec] = &[
    MODEL_PROP,
    TENSOR_INPUT_PROP,
    PROVIDER_PROP,
    DEVICE_ID_PROP,
    ONLY_ON_PROP,
];

/// Dims of an f32 tensor outlet; rejects every other value type.
pub(crate) fn f32_tensor_dims(dtype: &ValueType) -> Result<Vec<i64>, G2gError> {
    match dtype {
        ValueType::Tensor {
            ty: TensorElementType::Float32,
            shape,
            ..
        } => Ok(shape.to_vec()),
        _ => Err(G2gError::CapsMismatch),
    }
}

/// Dims and dtype of an input tensor: f32 (RGBA / f32-tensor path) or a quantized
/// u8 / i8 (a quantized model's integer input). Other value types reject.
pub(crate) fn input_tensor_dims(dtype: &ValueType) -> Result<(Vec<i64>, TensorDType), G2gError> {
    match dtype {
        ValueType::Tensor { ty, shape, .. } => {
            let dt = match ty {
                TensorElementType::Float32 => TensorDType::F32,
                TensorElementType::Uint8 => TensorDType::U8,
                TensorElementType::Int8 => TensorDType::I8,
                _ => return Err(G2gError::CapsMismatch),
            };
            Ok((shape.to_vec(), dt))
        }
        _ => Err(G2gError::CapsMismatch),
    }
}

// generic over the error's payload: builder-consuming ort calls return
// `Error<SessionBuilder>` instead of the plain `Error<()>`.
pub(crate) fn ort_err<T>(error: ::ort::Error<T>) -> G2gError {
    g2g_core::g2g_error!(
        g2g_core::log::Target::category("OrtInference"),
        "ONNX Runtime call failed: {error}"
    );
    G2gError::Hardware(HardwareError::Other)
}

// ort allows one environment per process and refuses a second even after the first drops
static ORT_ENVIRONMENT: std::sync::LazyLock<Result<::ort::environment::Environment, String>> =
    std::sync::LazyLock::new(|| {
        #[cfg(not(feature = "winml"))]
        let builder = ::ort::init();
        #[cfg(all(windows, feature = "winml"))]
        let builder = crate::winml::runtime_dir()
            .map_err(|error| format!("{error:?}"))
            .and_then(|dir| {
                ::ort::init_from(dir.join(crate::winml::ONNX_RUNTIME_LIBRARY))
                    .map_err(|error| error.to_string())
            })?;
        builder
            .with_name("g2g")
            .build()
            .map_err(|error| error.to_string())
    });

fn ort_environment() -> Result<&'static ::ort::environment::Environment, G2gError> {
    ORT_ENVIRONMENT.as_ref().map_err(|error| {
        g2g_core::g2g_error!(
            g2g_core::log::Target::category("OrtInference"),
            "ONNX Runtime environment could not be created: {error}"
        );
        G2gError::Hardware(HardwareError::Other)
    })
}

pub fn session_builder() -> Result<SessionBuilder, G2gError> {
    Session::builder(ort_environment()?).map_err(ort_err)
}

// ort refuses to register one provider library twice in an environment
#[cfg(all(windows, feature = "winml"))]
static REGISTERED_WINDOWS_ML_PROVIDERS: std::sync::Mutex<Vec<&'static str>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(all(windows, feature = "winml"))]
fn windows_ml_provider_error(
    provider: crate::winml::WindowsMlProvider,
    message: String,
) -> G2gError {
    g2g_core::g2g_error!(
        g2g_core::log::Target::category("OrtInference"),
        "{} execution provider could not be enabled: {message}",
        provider.launch_name
    );
    G2gError::Hardware(HardwareError::Other)
}

#[cfg(all(windows, feature = "winml"))]
fn register_windows_ml_provider(
    builder: SessionBuilder,
    provider: crate::winml::WindowsMlProvider,
    device_ordinal: i32,
) -> Result<SessionBuilder, G2gError> {
    let environment = ort_environment()?;
    {
        let mut registered = REGISTERED_WINDOWS_ML_PROVIDERS
            .lock()
            .expect("no thread panics while registering");
        if !registered.contains(&provider.ep_name) {
            let library = crate::winml::provider_library(provider)?;
            environment
                .register_ep_library(provider.ep_name, &library)
                .map_err(|error| windows_ml_provider_error(provider, error.to_string()))?;
            registered.push(provider.ep_name);
        }
    }
    builder
        .with_devices([windows_ml_device(provider, device_ordinal)?], None)
        .map_err(|error| windows_ml_provider_error(provider, error.to_string()))
}

#[cfg(all(windows, feature = "winml"))]
fn windows_ml_device(
    provider: crate::winml::WindowsMlProvider,
    device_ordinal: i32,
) -> Result<::ort::device::Device<'static>, G2gError> {
    let ordinal = usize::try_from(device_ordinal).expect("device-id is never below -1");
    ort_environment()?
        .devices()
        .filter(|device| device.ep().is_ok_and(|ep| ep == provider.ep_name))
        .nth(ordinal)
        .ok_or_else(|| {
            windows_ml_provider_error(provider, format!("it has no device {ordinal} on this host"))
        })
}

#[cfg(all(
    target_os = "linux",
    any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
))]
pub(crate) mod wgpu_input {
    use ::ort::memory::AllocationDevice;
    use g2g_core::log::Target;
    use g2g_core::memory::OwnedWgpuBuffer;
    use g2g_core::{g2g_error, G2gError, HardwareError};
    #[cfg(feature = "ort-cuda-wgpu")]
    use g2g_plugins::cudawgpu::{cuda_pci_bus_id, CudaExternalBuffer};
    #[cfg(feature = "ort-hip-wgpu")]
    use g2g_plugins::hip::{hip_pci_bus_id, HipExternalBuffer};
    use g2g_plugins::wgpudmabuf::{create_opaque_fd_export, producer_buffer, raw_device};

    use std::os::fd::OwnedFd;
    use std::sync::{Arc, Weak};

    use crate::wgpupreprocess::WgpuBufferOwner;

    #[cfg(feature = "ort-cuda-wgpu")]
    const NVIDIA_VENDOR_ID: u32 = 0x10de;
    #[cfg(feature = "ort-hip-wgpu")]
    const AMD_VENDOR_ID: u32 = 0x1002;

    #[derive(Debug)]
    enum ImportedBuffer {
        #[cfg(feature = "ort-cuda-wgpu")]
        Cuda(CudaExternalBuffer),
        #[cfg(feature = "ort-hip-wgpu")]
        Hip(HipExternalBuffer),
    }

    impl ImportedBuffer {
        fn device_memory(&self) -> (u64, AllocationDevice<'static>) {
            match self {
                #[cfg(feature = "ort-cuda-wgpu")]
                Self::Cuda(buffer) => (buffer.device_pointer(), AllocationDevice::CUDA),
                #[cfg(feature = "ort-hip-wgpu")]
                Self::Hip(buffer) => (buffer.device_pointer(), AllocationDevice::HIP),
            }
        }
    }

    #[derive(Debug)]
    struct CopyTarget {
        device: wgpu::Device,
        exported: wgpu::Buffer,
        size: u64,
        imported: ImportedBuffer,
    }

    #[derive(Debug, Default)]
    pub(crate) struct WgpuTensorImports {
        copy_target: Option<CopyTarget>,
        pooled: Vec<(Weak<OwnedFd>, ImportedBuffer)>,
    }

    fn same_gpu(
        wgpu_bus: &str,
        runtime: &str,
        runtime_bus: &str,
        device_ordinal: i32,
    ) -> Result<(), G2gError> {
        if wgpu_bus.eq_ignore_ascii_case(runtime_bus) {
            return Ok(());
        }
        g2g_error!(
            Target::category("OrtInference"),
            "the tensor is on the GPU at PCI {wgpu_bus}, but {runtime} device \
             {device_ordinal} is at {runtime_bus}"
        );
        Err(G2gError::UnsupportedDomain)
    }

    unsafe fn import_fd(
        device: &wgpu::Device,
        fd: OwnedFd,
        size: u64,
        device_ordinal: i32,
    ) -> Result<ImportedBuffer, G2gError> {
        let adapter = device.adapter_info();
        match adapter.vendor {
            #[cfg(feature = "ort-cuda-wgpu")]
            NVIDIA_VENDOR_ID => {
                same_gpu(
                    &adapter.device_pci_bus_id,
                    "CUDA",
                    &cuda_pci_bus_id(device_ordinal)?,
                    device_ordinal,
                )?;
                // SAFETY: the caller guarantees `fd` exports at least `size` bytes.
                let buffer = unsafe { CudaExternalBuffer::import(fd, size, device_ordinal)? };
                Ok(ImportedBuffer::Cuda(buffer))
            }
            #[cfg(feature = "ort-hip-wgpu")]
            AMD_VENDOR_ID => {
                same_gpu(
                    &adapter.device_pci_bus_id,
                    "HIP",
                    &hip_pci_bus_id(device_ordinal)?,
                    device_ordinal,
                )?;
                // SAFETY: the caller guarantees `fd` exports at least `size` bytes.
                let buffer = unsafe { HipExternalBuffer::import(fd, size, device_ordinal)? };
                Ok(ImportedBuffer::Hip(buffer))
            }
            vendor => {
                g2g_error!(
                    Target::category("OrtInference"),
                    "this build cannot hand a tensor on {} (PCI vendor {vendor:#06x}) to \
                     onnx runtime",
                    adapter.name
                );
                Err(G2gError::UnsupportedDomain)
            }
        }
    }

    impl CopyTarget {
        fn open(device: &wgpu::Device, size: u64, device_ordinal: i32) -> Result<Self, G2gError> {
            let (exported, fd) = create_opaque_fd_export(device, size)?;
            // SAFETY: `fd` exports the dedicated allocation behind `exported`, `size` bytes.
            let imported = unsafe { import_fd(device, fd, size, device_ordinal)? };
            Ok(Self {
                device: device.clone(),
                exported,
                size,
                imported,
            })
        }

        fn serves(&self, device: &wgpu::Device, size: u64) -> bool {
            self.size == size && raw_device(&self.device) == raw_device(device)
        }
    }

    impl WgpuTensorImports {
        fn import_pooled(
            &mut self,
            owner: &WgpuBufferOwner,
            fd: &Arc<OwnedFd>,
            size: u64,
            device_ordinal: i32,
        ) -> Result<(u64, AllocationDevice<'static>), G2gError> {
            self.pooled.retain(|(slot, _)| slot.strong_count() > 0);
            if let Some((_, imported)) = self
                .pooled
                .iter()
                .find(|(slot, _)| core::ptr::eq(slot.as_ptr(), Arc::as_ptr(fd)))
            {
                return Ok(imported.device_memory());
            }
            let dup = fd
                .try_clone()
                .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
            // SAFETY: wgpupreprocess exports each pooled buffer as one dedicated
            // allocation of `owner.buffer().size()` bytes, and `stage` checked `size` fits.
            let imported = unsafe { import_fd(owner.device(), dup, size, device_ordinal)? };
            let memory = imported.device_memory();
            self.pooled.push((Arc::downgrade(fd), imported));
            Ok(memory)
        }
    }

    // returns the device pointer of `size` bytes of `tensor` in memory the GPU runtime maps
    pub(crate) fn stage(
        imports: &mut WgpuTensorImports,
        tensor: &OwnedWgpuBuffer,
        size: u64,
        device_ordinal: i32,
    ) -> Result<super::DeviceMemory, G2gError> {
        if (tensor.len as u64) < size {
            return Err(G2gError::CapsMismatch);
        }
        let any = tensor.keep_alive().as_any();
        let owner = any.downcast_ref::<WgpuBufferOwner>();
        let pooled = owner.and_then(|owner| owner.export_fd().map(|fd| (owner, fd)));
        if let Some((owner, fd)) = pooled {
            owner
                .device()
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
            return imports.import_pooled(owner, fd, size, device_ordinal);
        }
        let (buffer, device, queue) = match owner {
            Some(owner) => (owner.buffer(), owner.device(), owner.queue()),
            None => producer_buffer(tensor).ok_or(G2gError::UnsupportedDomain)?,
        };
        let current = match imports.copy_target.take() {
            Some(current) if current.serves(device, size) => current,
            _ => CopyTarget::open(device, size, device_ordinal)?,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &current.exported, 0, size);
        queue.submit([encoder.finish()]);
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        let memory = current.imported.device_memory();
        imports.copy_target = Some(current);
        Ok(memory)
    }
}

#[cfg(all(windows, feature = "ort-winml-wgpu"))]
mod d3d12_input {
    use core::ffi::{c_void, CStr};
    use core::ptr::{self, NonNull};
    use std::os::windows::io::{AsRawHandle, OwnedHandle};
    use std::sync::{Arc, Weak};

    use ::ort::device::Device;
    use ::ort::session::RunOptions;
    use ::ort::sys::{OrtEpDevice, OrtStatus, OrtSyncStream, OrtValue};
    use ::ort::AsPointer;
    use g2g_core::log::Target;
    use g2g_core::memory::OwnedWgpuBuffer;
    use g2g_core::{g2g_error, G2gError, HardwareError};
    use g2g_plugins::wgpud3d12::SharedFence;

    use crate::wgpupreprocess::WgpuBufferOwner;

    // onnx runtime's OrtExternalMemoryHandleType, OrtExternalSemaphoreType and
    // ONNXTensorElementDataType values
    const D3D12_RESOURCE_HANDLE: i32 = 0;
    const D3D12_FENCE: i32 = 0;
    const FLOAT_ELEMENT: i32 = 1;

    type CreateImporter =
        unsafe extern "system" fn(*const OrtEpDevice, *mut *mut c_void) -> *mut OrtStatus;
    type Release = unsafe extern "system" fn(*mut c_void);
    type CanImportMemory =
        unsafe extern "system" fn(*const c_void, i32, *mut bool) -> *mut OrtStatus;
    type ImportMemory = unsafe extern "system" fn(
        *mut c_void,
        *const MemoryDescriptor,
        *mut *mut c_void,
    ) -> *mut OrtStatus;
    type CreateTensor = unsafe extern "system" fn(
        *mut c_void,
        *const c_void,
        *const TensorDescriptor,
        *mut *mut OrtValue,
    ) -> *mut OrtStatus;

    type ImportSemaphore = unsafe extern "system" fn(
        *mut c_void,
        *const SemaphoreDescriptor,
        *mut *mut c_void,
    ) -> *mut OrtStatus;
    type WaitSemaphore = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *mut OrtSyncStream,
        u64,
    ) -> *mut OrtStatus;

    #[repr(C)]
    struct InteropApi {
        // onnx runtime's OrtInteropApi starts with these members, in this order, since 1.24
        create_importer: CreateImporter,
        release_importer: Release,
        can_import_memory: CanImportMemory,
        import_memory: ImportMemory,
        release_memory: Release,
        create_tensor: CreateTensor,
        can_import_semaphore: CanImportMemory,
        import_semaphore: ImportSemaphore,
        release_semaphore: Release,
        wait_semaphore: WaitSemaphore,
    }

    #[repr(C)]
    struct MemoryDescriptor {
        version: u32,
        handle_type: i32,
        native_handle: *mut c_void,
        size_bytes: usize,
        offset_bytes: usize,
    }

    #[repr(C)]
    struct SemaphoreDescriptor {
        version: u32,
        semaphore_type: i32,
        native_handle: *mut c_void,
    }

    #[repr(C)]
    struct TensorDescriptor {
        version: u32,
        element_type: i32,
        shape: *const i64,
        rank: usize,
        offset_bytes: usize,
    }

    fn interop_api() -> &'static InteropApi {
        // SAFETY: GetInteropApi returns a table that lives as long as the onnx runtime library,
        // and every runtime ort accepts (1.24 and later) has these members
        unsafe { &*(::ort::api().GetInteropApi)().cast::<InteropApi>() }
    }

    fn check(call: &str, status: *mut OrtStatus) -> Result<(), G2gError> {
        if status.is_null() {
            return Ok(());
        }
        let api = ::ort::api();
        // SAFETY: `status` is a live error status, released once after its message is copied
        let message = unsafe {
            let message = CStr::from_ptr((api.GetErrorMessage)(status))
                .to_string_lossy()
                .into_owned();
            (api.ReleaseStatus)(status);
            message
        };
        g2g_error!(Target::category("OrtInference"), "{call} failed: {message}");
        Err(G2gError::Hardware(HardwareError::Other))
    }

    #[derive(Debug)]
    struct ResourceImporter(NonNull<c_void>);

    // SAFETY: the importer is only reached through `&mut D3d12TensorImports`, one call at a time
    unsafe impl Send for ResourceImporter {}
    // SAFETY: as above, no two threads ever call through it at once
    unsafe impl Sync for ResourceImporter {}

    impl Drop for ResourceImporter {
        fn drop(&mut self) {
            // SAFETY: the importer came from CreateExternalResourceImporterForDevice and every
            // memory handle imported through it holds this Arc, so none outlives it
            unsafe { (interop_api().release_importer)(self.0.as_ptr()) };
        }
    }

    #[derive(Debug)]
    struct ImportedMemory {
        handle: NonNull<c_void>,
        _importer: Arc<ResourceImporter>,
    }

    // SAFETY: as for ResourceImporter
    unsafe impl Send for ImportedMemory {}

    impl Drop for ImportedMemory {
        fn drop(&mut self) {
            // SAFETY: the handle came from ImportMemory, and the tensors made from it are
            // dropped at the end of each run
            unsafe { (interop_api().release_memory)(self.handle.as_ptr()) };
        }
    }

    #[derive(Debug)]
    struct ImportedSemaphore {
        handle: NonNull<c_void>,
        importer: Arc<ResourceImporter>,
    }

    // SAFETY: as for ResourceImporter
    unsafe impl Send for ImportedSemaphore {}

    impl Drop for ImportedSemaphore {
        fn drop(&mut self) {
            // SAFETY: the handle came from ImportSemaphore and no stream waits on it after a run
            unsafe { (interop_api().release_semaphore)(self.handle.as_ptr()) };
        }
    }

    #[derive(Debug)]
    struct SyncStream(NonNull<OrtSyncStream>);

    // SAFETY: as for ResourceImporter
    unsafe impl Send for SyncStream {}

    impl Drop for SyncStream {
        fn drop(&mut self) {
            // SAFETY: the stream came from CreateSyncStreamForEpDevice and the run options that
            // point at it are dropped first
            unsafe { (::ort::api().ReleaseSyncStream)(self.0.as_ptr()) };
        }
    }

    struct FenceWait {
        // the run options point at the stream, so they drop before it
        run_options: RunOptions,
        semaphore: ImportedSemaphore,
        stream: SyncStream,
        fence: SharedFence,
        last_value: u64,
    }

    // SAFETY: as for ResourceImporter
    unsafe impl Send for FenceWait {}

    impl core::fmt::Debug for FenceWait {
        fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            formatter
                .debug_struct("FenceWait")
                .field("last_value", &self.last_value)
                .finish_non_exhaustive()
        }
    }

    impl FenceWait {
        fn new(
            importer: Arc<ResourceImporter>,
            device: &Device<'static>,
            wgpu_device: &wgpu::Device,
            provider: &str,
        ) -> Result<Self, G2gError> {
            let api = interop_api();
            let mut supported = false;
            // SAFETY: the importer is live and `supported` a valid out pointer
            check("CanImportSemaphore", unsafe {
                (api.can_import_semaphore)(importer.0.as_ptr(), D3D12_FENCE, &mut supported)
            })?;
            if !supported {
                g2g_error!(
                    Target::category("OrtInference"),
                    "{provider} cannot import a D3D12 fence"
                );
                return Err(G2gError::UnsupportedDomain);
            }
            let fence = SharedFence::new(wgpu_device)?;
            let descriptor = SemaphoreDescriptor {
                version: ::ort::sys::ORT_API_VERSION,
                semaphore_type: D3D12_FENCE,
                native_handle: fence.handle().as_raw_handle(),
            };
            let mut raw = ptr::null_mut();
            // SAFETY: the descriptor holds the fence's live shared NT handle
            check("ImportSemaphore", unsafe {
                (api.import_semaphore)(importer.0.as_ptr(), &descriptor, &mut raw)
            })?;
            let semaphore = ImportedSemaphore {
                handle: NonNull::new(raw).ok_or(G2gError::Hardware(HardwareError::Other))?,
                importer,
            };
            let mut raw = ptr::null_mut();
            // SAFETY: `device` is a live device of the environment and `raw` a valid out pointer
            check("CreateSyncStreamForEpDevice", unsafe {
                (::ort::api().CreateSyncStreamForEpDevice)(device.ptr(), ptr::null(), &mut raw).0
            })?;
            let stream =
                SyncStream(NonNull::new(raw).ok_or(G2gError::Hardware(HardwareError::Other))?);
            let run_options =
                RunOptions::new().map_err(|_| G2gError::Hardware(HardwareError::Other))?;
            // SAFETY: both are live, and `run_options` drops before `stream`
            unsafe {
                (::ort::api().RunOptionsSetSyncStream)(
                    run_options.ptr().cast_mut(),
                    stream.0.as_ptr(),
                )
            };
            Ok(Self {
                run_options,
                semaphore,
                stream,
                fence,
                last_value: 0,
            })
        }

        fn wait_for_submitted(
            &mut self,
            wgpu_device: &wgpu::Device,
        ) -> Result<&RunOptions, G2gError> {
            // runs on the returned options start after the work wgpu has submitted so far
            self.last_value += 1;
            self.fence.signal(wgpu_device, self.last_value)?;
            // SAFETY: the semaphore and stream are live imports for this importer
            check("WaitSemaphore", unsafe {
                (interop_api().wait_semaphore)(
                    self.semaphore.importer.0.as_ptr(),
                    self.semaphore.handle.as_ptr(),
                    self.stream.0.as_ptr(),
                    self.last_value,
                )
            })?;
            Ok(&self.run_options)
        }
    }

    #[derive(Debug, Default)]
    pub(super) struct D3d12TensorImports {
        importer: Option<Arc<ResourceImporter>>,
        pooled: Vec<(Weak<OwnedHandle>, ImportedMemory)>,
        fence_wait: Option<FenceWait>,
    }

    fn adapter_luid(device: &Device<'_>) -> Result<u64, G2gError> {
        let api = ::ort::api();
        // SAFETY: the hardware device belongs to the live environment, and GetKeyValue
        // returns null or a string owned by its metadata
        let value = unsafe {
            let metadata = (api.HardwareDevice_Metadata)(device.hardware_device().ptr());
            let value = (api.GetKeyValue)(metadata, c"LUID".as_ptr());
            (!value.is_null()).then(|| CStr::from_ptr(value))
        };
        value
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| {
                g2g_error!(
                    Target::category("OrtInference"),
                    "onnx runtime reports no adapter LUID for the provider's device"
                );
                G2gError::UnsupportedDomain
            })
    }

    impl D3d12TensorImports {
        fn importer(
            &mut self,
            device: &Device<'static>,
            wgpu_device: &wgpu::Device,
            provider: &str,
        ) -> Result<Arc<ResourceImporter>, G2gError> {
            if let Some(importer) = &self.importer {
                return Ok(Arc::clone(importer));
            }
            let tensor_luid = g2g_plugins::wgpud3d12::adapter_luid(wgpu_device)?;
            let provider_luid = adapter_luid(device)?;
            if tensor_luid != provider_luid {
                g2g_error!(
                    Target::category("OrtInference"),
                    "the tensor is on the adapter with LUID {tensor_luid}, but {provider} runs \
                     on LUID {provider_luid}"
                );
                return Err(G2gError::UnsupportedDomain);
            }
            let api = interop_api();
            let mut raw = ptr::null_mut();
            // SAFETY: `device` is a live device of the environment and `raw` a valid out pointer
            check("CreateExternalResourceImporterForDevice", unsafe {
                (api.create_importer)(device.ptr(), &mut raw)
            })?;
            let importer = NonNull::new(raw).map(ResourceImporter).ok_or_else(|| {
                g2g_error!(
                    Target::category("OrtInference"),
                    "{provider} cannot import GPU memory, so it cannot read a wgpu tensor"
                );
                G2gError::UnsupportedDomain
            })?;
            let mut supported = false;
            // SAFETY: the importer is live and `supported` a valid out pointer
            check("CanImportMemory", unsafe {
                (api.can_import_memory)(importer.0.as_ptr(), D3D12_RESOURCE_HANDLE, &mut supported)
            })?;
            if !supported {
                g2g_error!(
                    Target::category("OrtInference"),
                    "{provider} cannot import a D3D12 resource"
                );
                return Err(G2gError::UnsupportedDomain);
            }
            let importer = Arc::new(importer);
            self.importer = Some(Arc::clone(&importer));
            Ok(importer)
        }

        fn import_pooled(
            &mut self,
            owner: &WgpuBufferOwner,
            handle: &Arc<OwnedHandle>,
            device: &Device<'static>,
            provider: &str,
        ) -> Result<NonNull<c_void>, G2gError> {
            self.pooled.retain(|(slot, _)| slot.strong_count() > 0);
            if let Some((_, imported)) = self
                .pooled
                .iter()
                .find(|(slot, _)| ptr::eq(slot.as_ptr(), Arc::as_ptr(handle)))
            {
                return Ok(imported.handle);
            }
            let importer = self.importer(device, owner.device(), provider)?;
            let descriptor = MemoryDescriptor {
                version: ::ort::sys::ORT_API_VERSION,
                handle_type: D3D12_RESOURCE_HANDLE,
                native_handle: handle.as_raw_handle(),
                size_bytes: owner.buffer().size() as usize,
                offset_bytes: 0,
            };
            let mut raw = ptr::null_mut();
            // SAFETY: `handle` is the shared NT handle of the whole buffer, `size_bytes` long
            check("ImportMemory", unsafe {
                (interop_api().import_memory)(importer.0.as_ptr(), &descriptor, &mut raw)
            })?;
            let imported = ImportedMemory {
                handle: NonNull::new(raw).ok_or(G2gError::Hardware(HardwareError::Other))?,
                _importer: importer,
            };
            let memory = imported.handle;
            self.pooled.push((Arc::downgrade(handle), imported));
            Ok(memory)
        }
    }

    pub(super) fn stage<'imports>(
        imports: &'imports mut D3d12TensorImports,
        tensor: &OwnedWgpuBuffer,
        shape: [i64; 4],
        device: &Device<'static>,
        provider: &str,
    ) -> Result<(::ort::value::Tensor<f32>, &'imports RunOptions), G2gError> {
        let size = shape.iter().product::<i64>() as usize * core::mem::size_of::<f32>();
        if tensor.len < size {
            return Err(G2gError::CapsMismatch);
        }
        let any = tensor.keep_alive().as_any();
        let shared = any
            .downcast_ref::<WgpuBufferOwner>()
            .and_then(|owner| owner.shared_handle().map(|handle| (owner, handle)));
        let Some((owner, handle)) = shared else {
            g2g_error!(
                Target::category("OrtInference"),
                "{provider} reads only wgpupreprocess's shared D3D12 tensors"
            );
            return Err(G2gError::UnsupportedDomain);
        };
        let memory = imports.import_pooled(owner, handle, device, provider)?;
        let importer = Arc::clone(
            imports
                .importer
                .as_ref()
                .expect("an import creates the importer"),
        );
        let descriptor = TensorDescriptor {
            version: ::ort::sys::ORT_API_VERSION,
            element_type: FLOAT_ELEMENT,
            shape: shape.as_ptr(),
            rank: shape.len(),
            offset_bytes: 0,
        };
        let mut value = ptr::null_mut();
        // SAFETY: `memory` is a live import of a buffer that holds `size` bytes of f32
        check("CreateTensorFromMemory", unsafe {
            (interop_api().create_tensor)(
                importer.0.as_ptr(),
                memory.as_ptr(),
                &descriptor,
                &mut value,
            )
        })?;
        let value = NonNull::new(value).ok_or(G2gError::Hardware(HardwareError::Other))?;
        // SAFETY: `value` is a new tensor this call owns. ort's from_ptr panics on a tensor
        // without an allocator, and only keeps the default one alive alongside it
        let tensor = unsafe {
            ::ort::value::Tensor::<f32>::from_ptr(value, Some(&::ort::memory::Allocator::default()))
        };
        let fence_wait = match &mut imports.fence_wait {
            Some(fence_wait) => fence_wait,
            empty => empty.insert(FenceWait::new(importer, device, owner.device(), provider)?),
        };
        Ok((tensor, fence_wait.wait_for_submitted(owner.device())?))
    }
}
