// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use ::ort::session::Session;
use ::ort::value::Tensor;

use crate::inference::{
    named_outputs, InferenceBackend, ModelOutput, MODEL_PROP, TENSOR_NAME_PROP,
};
use crate::ortinfer::{
    extract_outputs, f32_tensor_dims, input_tensor_dims, ort_err, OrtBackend, DEVICE_ID_PROP,
    PROVIDER_PROP,
};
use crate::tensor_bytes::{attach_tensors, finite_f32_from_le_bytes};

use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, G2gError, NamedTensor,
    OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec, TensorDType,
    TensorMemory, TensorMeta,
};

#[derive(Debug)]
struct TensorSession {
    session: Session,
    input_name: String,
    output_names: Vec<String>,
    takes_one_row: bool,
    #[cfg(any(
        all(
            target_os = "linux",
            any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
        ),
        all(any(target_os = "linux", windows), feature = "ort-hip")
    ))]
    device_ordinal: i32,
    #[cfg(any(
        all(
            target_os = "linux",
            any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
        ),
        all(any(target_os = "linux", windows), feature = "ort-hip")
    ))]
    gpu_inputs: crate::ortinfer::GpuTensorInputs,
}

enum InputValues {
    System(Vec<f32>),
    #[cfg(any(
        all(
            target_os = "linux",
            any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
        ),
        all(any(target_os = "linux", windows), feature = "ort-hip")
    ))]
    Device(crate::ortinfer::DeviceMemory),
}

impl TensorSession {
    fn load(session: Session) -> Result<Self, G2gError> {
        let [input] = session.inputs() else {
            return Err(G2gError::CapsMismatch);
        };
        let (input_dims, input_dtype) = input_tensor_dims(input.dtype())?;
        if input_dtype != TensorDType::F32 || input_dims.is_empty() {
            return Err(G2gError::CapsMismatch);
        }
        for output in session.outputs() {
            f32_tensor_dims(output.dtype())?;
        }
        Ok(TensorSession {
            input_name: input.name().to_owned(),
            output_names: session
                .outputs()
                .iter()
                .map(|output| output.name().to_owned())
                .collect(),
            takes_one_row: input_dims[0] == 1,
            session,
            #[cfg(any(
                all(
                    target_os = "linux",
                    any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
                ),
                all(any(target_os = "linux", windows), feature = "ort-hip")
            ))]
            device_ordinal: 0,
            #[cfg(any(
                all(
                    target_os = "linux",
                    any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
                ),
                all(any(target_os = "linux", windows), feature = "ort-hip")
            ))]
            gpu_inputs: Default::default(),
        })
    }

    fn run_shaped(
        &mut self,
        dims: Vec<i64>,
        values: Vec<f32>,
    ) -> Result<Vec<ModelOutput>, G2gError> {
        let tensor = Tensor::from_array((dims, values)).map_err(ort_err)?;
        let name = self.input_name.clone();
        let outputs = self
            .session
            .run(::ort::inputs![name => tensor])
            .map_err(ort_err)?;
        extract_outputs(&self.output_names, &outputs)
    }

    #[cfg(any(
        all(
            target_os = "linux",
            any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
        ),
        all(any(target_os = "linux", windows), feature = "ort-hip")
    ))]
    fn run_device(
        &mut self,
        memory: crate::ortinfer::DeviceMemory,
        dims: &[i64],
    ) -> Result<Vec<ModelOutput>, G2gError> {
        let tensor = crate::ortinfer::device_f32_input(memory, self.device_ordinal, dims)?;
        let name = self.input_name.clone();
        let outputs = self
            .session
            .run(::ort::inputs![name => tensor])
            .map_err(ort_err)?;
        extract_outputs(&self.output_names, &outputs)
    }

    fn input_values(
        &mut self,
        memory: &TensorMemory,
        element_count: usize,
    ) -> Result<InputValues, G2gError> {
        #[cfg(any(
            all(
                target_os = "linux",
                any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
            ),
            all(any(target_os = "linux", windows), feature = "ort-hip")
        ))]
        let size = (element_count * crate::tensor_bytes::F32_BYTES) as u64;
        match memory {
            TensorMemory::System(bytes) => {
                let values = finite_f32_from_le_bytes(bytes)?;
                if values.len() != element_count {
                    return Err(G2gError::CapsMismatch);
                }
                Ok(InputValues::System(values))
            }
            #[cfg(all(
                target_os = "linux",
                any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
            ))]
            TensorMemory::WgpuBuffer(buffer) => crate::ortinfer::wgpu_input::stage(
                &mut self.gpu_inputs.wgpu_imports,
                buffer,
                size,
                self.device_ordinal,
            )
            .map(InputValues::Device),
            #[cfg(not(all(
                target_os = "linux",
                any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
            )))]
            TensorMemory::WgpuBuffer(_) => Err(unsupported_memory("a wgpu buffer")),
            #[cfg(all(any(target_os = "linux", windows), feature = "ort-hip"))]
            TensorMemory::Hip(buffer) => self
                .gpu_inputs
                .hip_memory(buffer, size, self.device_ordinal)
                .map(InputValues::Device),
            #[cfg(not(all(any(target_os = "linux", windows), feature = "ort-hip")))]
            TensorMemory::Hip(_) => Err(unsupported_memory("HIP memory")),
        }
    }

    fn run(&mut self, input: &NamedTensor) -> Result<Vec<ModelOutput>, G2gError> {
        if input.dtype != TensorDType::F32 {
            return Err(G2gError::CapsMismatch);
        }
        let dims: Vec<i64> = input
            .shape
            .dims()
            .iter()
            .map(|dim| i64::from(*dim))
            .collect();
        let element_count = input
            .shape
            .dims()
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(*dim as usize))
            .ok_or(G2gError::CapsMismatch)?;
        let values = self.input_values(&input.data, element_count)?;
        let rows = dims[0] as usize;
        let mut run_dims = dims.clone();
        let runs = if self.takes_one_row && rows > 1 {
            run_dims[0] = 1;
            rows
        } else {
            1
        };
        let run_length = element_count / runs;
        let mut stacked: Option<Vec<ModelOutput>> = None;
        for run in 0..runs {
            let outputs = match &values {
                InputValues::System(values) => self.run_shaped(
                    run_dims.clone(),
                    values[run * run_length..(run + 1) * run_length].to_vec(),
                )?,
                #[cfg(any(
                    all(
                        target_os = "linux",
                        any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
                    ),
                    all(any(target_os = "linux", windows), feature = "ort-hip")
                ))]
                InputValues::Device((pointer, device)) => {
                    let offset = (run * run_length * crate::tensor_bytes::F32_BYTES) as u64;
                    self.run_device((pointer + offset, device.clone()), &run_dims)?
                }
            };
            stacked = Some(match stacked {
                None => outputs,
                Some(stacked) => stack_rows(stacked, outputs)?,
            });
        }
        stacked.ok_or(G2gError::CapsMismatch)
    }
}

#[cfg(not(all(
    target_os = "linux",
    any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu"),
    feature = "ort-hip"
)))]
fn unsupported_memory(memory: &str) -> G2gError {
    g2g_core::g2g_error!(
        g2g_core::log::Target::category("OrtTensorInference"),
        "this build cannot hand a tensor in {memory} to onnx runtime"
    );
    G2gError::UnsupportedDomain
}

fn stack_rows(
    stacked: Vec<ModelOutput>,
    row: Vec<ModelOutput>,
) -> Result<Vec<ModelOutput>, G2gError> {
    stacked
        .into_iter()
        .zip(row)
        .map(|(mut stacked, row)| {
            let same_row_shape = stacked.dims.get(1..) == row.dims.get(1..)
                && stacked.dtype == row.dtype
                && row.dims.first() == Some(&1);
            if !same_row_shape {
                return Err(G2gError::CapsMismatch);
            }
            stacked.dims[0] += 1;
            let mut data = stacked.data.into_vec();
            data.extend_from_slice(&row.data);
            stacked.data = data.into_boxed_slice();
            Ok(stacked)
        })
        .collect()
}

#[derive(Debug, Default)]
pub struct OrtTensorInference {
    backend: OrtBackend,
    model: Option<TensorSession>,
    model_path: Option<String>,
    input_tensor: String,
    tensor_name: String,
}

impl OrtTensorInference {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load_model(&mut self, path: &str) -> Result<(), G2gError> {
        let model = TensorSession::load(self.backend.session(path)?)?;
        #[cfg(any(
            all(
                target_os = "linux",
                any(feature = "ort-cuda-wgpu", feature = "ort-hip-wgpu")
            ),
            all(any(target_os = "linux", windows), feature = "ort-hip")
        ))]
        let model = TensorSession {
            device_ordinal: self.backend.device_ordinal(),
            ..model
        };
        self.model = Some(model);
        self.model_path = Some(path.to_owned());
        Ok(())
    }

    pub fn with_input_tensor(mut self, name: &str) -> Self {
        self.input_tensor = String::from(name);
        self
    }

    pub fn with_tensor_name(mut self, name: &str) -> Self {
        self.tensor_name = String::from(name);
        self
    }

    fn input<'f>(&self, tensors: &'f TensorMeta) -> Option<&'f NamedTensor> {
        if self.input_tensor.is_empty() {
            tensors.only()
        } else {
            tensors.get(&self.input_tensor)
        }
    }
}

impl AsyncElement for OrtTensorInference {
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
        self.model.as_ref().ok_or(G2gError::NotConfigured)?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        ORT_TENSOR_PROPS
    }

    fn output_domain_follows_input(&self) -> bool {
        true
    }

    fn gpu_device(&self) -> Option<g2g_core::memory::GpuDevice> {
        self.backend.gpu_device()
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "model" => {
                let path = value.as_str().ok_or(PropError::Type)?;
                self.load_model(path).map_err(|_| PropError::Value)
            }
            "input-tensor" => {
                self.input_tensor = String::from(value.as_str().ok_or(PropError::Type)?);
                Ok(())
            }
            "tensor-name" => {
                self.tensor_name = String::from(value.as_str().ok_or(PropError::Type)?);
                Ok(())
            }
            _ => {
                self.backend.set_property(name, value)?;
                // the provider is fixed when the session is built
                if let Some(path) = self.model_path.clone() {
                    self.load_model(&path).map_err(|_| PropError::Value)?;
                }
                Ok(())
            }
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "model" => Some(PropValue::Str(self.model_path.clone().unwrap_or_default())),
            "input-tensor" => Some(PropValue::Str(self.input_tensor.clone())),
            "tensor-name" => Some(PropValue::Str(self.tensor_name.clone())),
            _ => self.backend.get_property(name),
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
                    let input = frame
                        .meta
                        .get::<TensorMeta>()
                        .and_then(|tensors| self.input(tensors))
                        .cloned();
                    let Some(input) = input else {
                        out.push(PipelinePacket::DataFrame(frame)).await?;
                        return Ok(());
                    };
                    let model = self.model.take().ok_or(G2gError::NotConfigured)?;
                    let run = move |mut model: TensorSession| {
                        let result = model.run(&input);
                        (model, input, result)
                    };
                    #[cfg(feature = "offload")]
                    let (model, input, result) =
                        g2g_core::offload::run_blocking(move || run(model)).await;
                    #[cfg(not(feature = "offload"))]
                    let (model, input, result) = run(model);
                    self.model = Some(model);
                    let produced = named_outputs(result?, &self.tensor_name, &input.row_nodes)?;
                    attach_tensors(&mut frame.meta, produced);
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

static ORT_TENSOR_PROPS: &[PropertySpec] = &[
    MODEL_PROP,
    PropertySpec::new(
        "input-tensor",
        PropKind::Str,
        "name of the attached tensor the model runs on; empty takes the only one",
    ),
    TENSOR_NAME_PROP,
    PROVIDER_PROP,
    DEVICE_ID_PROP,
];

#[cfg(feature = "launch")]
impl g2g_core::PadTemplates for OrtTensorInference {
    fn pad_templates() -> Vec<g2g_core::PadTemplate> {
        Vec::new()
    }
}
