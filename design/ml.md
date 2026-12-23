# Machine learning

GPU tensor preprocessing, the inference backends, multi-stream batching, and the
per-frame metadata that carries detections through the graph to an overlay. Part
of the design in [README.md](README.md).

To prevent GPU-to-CPU synchronization stalls, tensor execution happens directly
inside the VRAM domain. ML elements are `AsyncElement` implementations like any
other: they negotiate `Caps::RawVideo` on the input pad and `Caps::Tensor` on the
output pad.

## Inline tensor preprocessing

The ML element sits in the same memory domain context as the hardware decoder.
When a `MemoryDomain::DmaBuf` frame arrives at the ML element, the memory handle
is bound directly as a texture inside a `wgpu` compute pipeline, an inline
compute shader converts colour spaces and performs normalization scales directly
in graphics memory, and the resulting tensor handle is emitted as a
`Frame { domain: VulkanTexture(..), caps: Caps::Tensor { .. }, .. }` submitted
straight to the inference backend.

`WgpuPreprocess` (`g2g-ml/src/wgpupreprocess.rs`, `wgpu` feature) is the
compute-shader half. An NV12 frame is converted and normalized in a wgpu compute
shader to a `Caps::Tensor { F32, [1,3,H,W], Nchw }`, the same contract
`OrtInference` builds on the CPU. The default system-memory variant uploads NV12
to a storage buffer and reads the f32 tensor back to `MemoryDomain::System`.

`with_gpu_output` instead leaves the tensor in a `wgpu::Buffer` and emits
`MemoryDomain::WgpuBuffer`. The compute pass writes straight into a pooled buffer,
reused once no frame holds it, with no map or read-back in the element. On a
Vulkan device that can export its memory (`dmabuf-wgpu`), each pooled buffer is
an `OPAQUE_FD` export. A downstream GPU consumer
reads it on-device and a CPU consumer pays the deferred read-back via the buffer
owner. This removes the output-side GPU-to-CPU copy. `WgpuInference` is the
consumer that binds the resulting buffer on-device, so `preprocess -> infer`
keeps the tensor on the GPU.

Surface-import input closes the other end. When the NV12 frame arrives already
GPU-resident as a `MemoryDomain::WgpuTexture`, a `WgpuNv12Texture` keep-alive
wrapping an R8Uint texture of `gpu::packed_nv12_extent` (the luma rows, then the
interleaved CbCr rows, every row as wide as the `2 * ceil(width/2)` byte chroma
row), the element adopts that texture's device and samples it with `textureLoad`
straight into the compute pass, with no CPU upload, bit-identical to the
storage-buffer path.

### DMA-BUF import

DMA-BUF import (`dmabuf-wgpu` feature, Linux) is the same idea for a
`MemoryDomain::DmaBuf` frame from a capture or decode path. The element opens a
device carrying `VK_KHR_external_memory_fd` and
`VK_EXT_external_memory_dma_buf` on the first such frame and binds the imported
buffer as the compute pass's input, sharing the importer
(`g2g_plugins::dmabufwgpu::DmaBufImporter`, which also honours a producer's
timeline semaphore) with the `dmabuftowgpu` element rather than repeating the
handshake.

The frame's row stride and plane offset reach the shader in the dims uniform, so
a padded capture buffer is read in place with no repack, and the tensor is
bit-identical to the same pixels uploaded from system memory, validated on an RTX
3060 including a padded stride. NV12 and packed YUYV both have a compute shader,
sharing every line but the fetch of one pixel's Y, Cb and Cr, YUYV because that
is what a UVC webcam captures, so a camera reaches the tensor with no
`videoconvert` in front.

Which GPU the import opens on is a real choice, not a default. A discrete GPU
binds only GPU-visible dma-bufs, while a CPU-backed one, udmabuf or a USB
webcam's capture buffer, binds on an integrated GPU, whose memory is the same
system RAM. `ImportAdapter`, the `import-adapter` property on both
`wgpupreprocess` and `dmabuftowgpu`, picks between them, `high-performance` by
default because that is what a GPU-exported dma-buf needs, and `integrated`
searches the enumerated Vulkan adapters by device type. Either way an fd the
driver cannot bind reports `UnsupportedDomain` and the caller falls back to the
upload path.

The live camera case is validated on this host
(`m993_camera_dmabuf_preprocess`): `v4l2src io-mode=dmabuf` at 640x480 YUYV into
`WgpuPreprocess` on the AMD integrated GPU gives the same tensor as that same
captured frame taken through the copy path, and the same frame on the RTX 3060
refuses the fd, which is the choice being real. With both ends GPU-resident,
`capture or decode -> WgpuPreprocess -> WgpuInference` runs with the pixels never
touching the CPU.

### CUDA and wgpu interop

`CudaToWgpu` (`g2g-plugins/src/cudawgpu.rs`) joins the NVDEC decode side to this
surface-import path. There is no portable call to share a CUDA pointer with wgpu,
so the bridge allocates an exportable Vulkan image
(`VK_KHR_external_memory_fd`, wrapped as a `wgpu::Texture` via wgpu-hal), CUDA
imports the same memory by FD with `cuImportExternalMemory` and copies the NVDEC
NV12 planes into it device to device, and the wgpu device travels on the frame's
keep-alive so `WgpuPreprocess` adopts it, the device-identity pattern. The whole
`NVDEC -> CudaToWgpu -> WgpuPreprocess -> WgpuInference` chain is validated on an
RTX 3060, matching a CPU reference with no PCIe download. An odd-size frame
crosses the bridge in that packed layout.

The `WgpuPreprocess` texture import takes an odd NV12 size: a packed R8Uint
texture is `packed_nv12_extent`, a two-plane texture may be rounded up to even
past the picture, and both shaders read only the negotiated picture, so the
tensor equals the storage-buffer path's. A dma-buf carries one row stride for
every row, chroma included (the `RawVideoFormat::row_stride` convention), so an
odd-width NV12 dma-buf is read when that stride holds the chroma row, one byte
wider than the luma row, and refused when it does not.

The compute pipelines and buffers are sized to the configured geometry and
format. A `configure_pipeline` that changes either drops them, and each path
rebuilds on its next frame.

Shared images are recycled from a reuse pool. The Vulkan image, its CUDA import
and the `wgpu::Texture` are allocated once and returned to a free list when the
downstream frame is released, through a drop guard on the emitted keep-alive, so
per frame only the two device-to-device plane copies and a sync run. A recycled
entry is drained with `Device::poll` before reuse, since a wgpu submission may
still sample it. The pool cut the bridge step about 2.6x at 1080p, p50 0.38 ms
pooled against 0.98 ms per-frame-allocated.

`WgpuToCuda` closes the encode side. A renderer writes a packed-RGBA
`wgpu::Texture` on FD-exportable Vulkan memory (`export_rgba_image` and
`wrap_rgba_as_texture`, the `R8G8B8A8` mirror), CUDA imports it as a 4-channel
array, and `to_cuda_frame` copies it device to device into a linear
`CUdeviceptr` emitted as a `MemoryDomain::Cuda` `Rgba8` frame that `NvEnc`
registers as `ABGR`. So a GPU render reaches the H.264 encoder with no
device-to-host read-back, validated on an RTX 3060 by the `wgpu_to_cuda` test.
`ingest_texture` signals a Vulkan timeline semaphore on its copy, which CUDA
imports with `cuImportExternalSemaphore` and waits on in the stream that runs
`to_cuda_frame`'s copy. The CPU then waits once per frame, on that stream,
instead of on `Device::poll` and again on CUDA. The import works only when wgpu
and CUDA run on the same GPU.

This is the zero-copy egress for server-side rendering and cloud gaming, and the
`bevy-g2g` crate's `RemoteRenderPlugins` is the packaged Bevy proof: Bevy renders
on the interop device, g2g copies the target through `WgpuToCuda`, and `NvEnc`
emits H.264 without a full-frame download. g2g publishes over WebRTC via WHIP
or to a MoQ Transport relay, or writes an Annex B file. When the interop path
is unavailable, the plugin reads frames back and encodes them with libx264.

The crate completes the remote-rendering loop with a WebSocket input backchannel,
where viewer keyboard and mouse are injected as ordinary Bevy input messages,
since a WebRTC data channel cannot reach the publisher through a WHIP or WHEP
server with the viewer being a separate peer connection, and a windowed mode,
where the scene camera renders to the stream texture and the window shows it
through a fullscreen UI mirror, so desktop view and stream are the same pixels.
The bridge retains its own CUDA primary context, on the GPU the interop device
selects, and owns the exportable render-target texture.

## Inference backends

g2g avoids bundling heavy, unsafe proprietary C++ engines. The `g2g-ml` crate
provides wrapper elements targeting three execution paradigms.

`OrtInference`, `ExecutorchInference` and `OvxInference` are one element,
`Inference<B>` (`g2g-ml/src/inference.rs`), over three model runtimes. `Inference`
does the caps negotiation, the video or tensor input decode, the base properties
and the output framing. The `InferenceBackend` type loads a model file and handles
the runtime's own properties, and the `LoadedModel` it returns reports the model
geometry and runs one input. The geometry includes the input layout, `[1, 3, H, W]`
or `[1, H, W, 3]`, and the input type. An f32 model takes RGBA video normalized to
0..1 or an f32 tensor. A u8 model takes RGB or RGBA video as its pixel values, in
its own layout with no normalization, which is how quantized vision models from
TFLite and ST's tools expect them, or a u8 tensor. RGB video into an NHWC model is
passed through uncopied.

A model can have several outputs, and `run` returns all of them in model order.
With `attach-tensor=true` each one is attached as its own tensor, named
`<tensor-name>.N` for output `N`, or just `N` when `tensor-name` is empty. A
model with one output keeps the plain `tensor-name`. The tensor-frame mode emits
a single tensor, so a model with several outputs fails configure without
`attach-tensor`.

`OrtInference` takes `only-on=`, which names a blob header, or `detections` for
any detection, that a frame has to carry to be inferred on. A frame without it is
forwarded with no session run, so a second stage can ride the first one's results
instead of paying for every frame. It needs `attach-tensor=true`: a forwarded
frame has to match the negotiated output caps, and only the attach-tensor shape
keeps the picture on the wire. `BurnInference` and `WgpuInference` emit the tensor
as the frame in every mode, so neither takes the property.

### Burn

`g2g-ml::burn`, for embedded, wasm and RTOS, leverages the pure-Rust Burn
framework with a `wgpu` backend, compiling ONNX workflows into type-safe,
compile-time Rust graphics shaders. `BurnInference` (`g2g-ml/src/burninfer.rs`,
`burn` feature) is the wgpu-backend inference element over the `RawVideo` to
`Tensor` contract, driving an `input * W + b` linear layer on any Vulkan, Metal,
DX12 or WebGPU adapter.

An ONNX topology runs through the same element, but the import is build-time.
`burn-onnx`, what `burn-import` 0.21 forwards to, generates a burn `Module` plus
an embedded burnpack weight blob from the `.onnx` at compile time, so there is no
runtime graph loader to hand the file to.

The seam is the `BurnModule` trait: one forward pass from the `[1, 3, H, W]` NCHW
f32 tensor the element normalizes to `[1, N]` logits. The importing crate
implements it over its generated `Model` and passes it to
`BurnInference::module`, which then drives it frame by frame exactly like the
built-in linear layer. A forward pass whose output is not the declared
`num_outputs` fails the frame, so the emitted `Caps::Tensor` cannot lie.

Because the codegen crate drags burn's whole dependency tree into any lockfile
that resolves it, the worked case is a workspace-excluded standalone crate,
`examples/g2g-onnx-import`: a
`Conv2d -> BatchNorm -> ReLU -> global average pool -> linear` graph whose logits
match the ONNX Runtime reference for the same frame on the RTX 3060.

Attention imports through the same seam. The standard-domain ONNX `Attention` op,
opset 23, one node for a whole multi-head block, is lowered by `burn-onnx` onto
`burn::tensor::module::attention`, so the GPU runs burn's own attention kernel
rather than a hand-unrolled matmul and softmax chain, validated on the 3060 by a
second fixture in that crate: pixels as a token sequence into multi-head
self-attention, mean pool, then linear. Because that node is opaque in the graph,
the fixture generator folds the attention formula in numpy and asserts ONNX
Runtime agrees before emitting the reference logits, so the reference is not ORT
agreeing with itself. This is the topology half of the Burn story, the
counterpart of the runtime `safetensors` weight import below.

### ONNX Runtime

`g2g-ml::ort`, for the high-performance server, wraps ONNX Runtime bindings to
pass underlying memory domains to hardware-specific execution paths (CUDA,
TensorRT, DirectML, Apple CoreML) natively. Each execution provider is a
constructor variant on `OrtInference` that registers the EP ahead of the CPU
fallback. Registration is best-effort, so the session keeps running on CPU when
the device is absent. On the desktop that is `from_memory_with_cuda` and
`from_memory_with_directml`, plus `from_memory_with_tensorrt`,
`from_memory_with_openvino`, `from_memory_with_rocm` and
`from_memory_with_migraphx` behind their features.

A launch line names the provider instead: `ortinfer execution-provider=cuda`
(also `tensorrt`, `openvino`, `rocm`, `migraphx`, and `dml` for DirectML as gst's
`onnxinference` names it, each present when its feature is). `device-id` picks
the DirectML adapter by its DXGI enumeration order. Unlike the constructors, a named provider that cannot be enabled fails the
model load loud, so a line that asks for the GPU never runs on the CPU
unnoticed. `tensorrt` rides on the CUDA ONNX Runtime download and needs the
TensorRT runtime libraries at load; `openvino`, `rocm` and `migraphx` build
against the stock download (`ort` has no prebuilt binaries for them) but
register only on an ONNX Runtime built with that provider, linked through
`ORT_LIB_LOCATION`.

With `winml` (Windows 11 24H2), ONNX Runtime and DirectML load from the Windows ML
runtime DLLs beside the executable (`onnxruntime.dll`, `DirectML.dll` and
`Microsoft.Windows.AI.MachineLearning.dll`, from the
`Microsoft.Windows.AI.MachineLearning` NuGet package) instead of ort's download.
`execution-provider=` then also takes the vendor providers in Windows ML's
catalog: `nvtensorrtrtx`, `openvino`, `amdgpu`, `qnn`, `vitisai` and `webgpu`.
The catalog lists only the providers that match the host's hardware, and
downloads a provider's package on its first use, so the first load needs the
network. The provider's library is registered with the process's ONNX Runtime
environment once, and the session runs on that provider's `device-id`th device.
MIGraphX is left out because the catalog deprecates it for AMD GPUs. `winml`
and `openvino` both name a provider `openvino`, so they cannot be enabled together.
`execution-provider=winmlcg` is Windows ML's experimental compute graph provider
(`WinMLCGExecutionProvider`). It comes with the package from 2.9.42-experimental as
`WinMLCGEp.dll` beside the executable, not from the catalog, and creates its D3D12
device from the Agility SDK runtime, so `D3D12\D3D12Core.dll` from
`Microsoft.Direct3D.D3D12` 1.620.1 must also sit beside the executable. It has no
GPU memory importer, so it reads system-memory tensors only.

With `ort-winml-wgpu` (Windows), `ortinfer tensor-input=true` on `nvtensorrtrtx`
takes the `MemoryDomain::WgpuBuffer` tensor `wgpupreprocess gpu-output=true`
emits. `wgpupreprocess` opens its device on DX12 and allocates each pool buffer as
a shared D3D12 resource. ONNX Runtime's interop API (`OrtInteropApi`, which the
`ort` crate does not wrap) imports each buffer once through its NT handle, so the
session reads the tensor where the compute pass wrote it. The wgpu device and the
provider's device must have the same adapter LUID. Before each run a shared
D3D12 fence is signalled on wgpu's queue and imported into the provider, whose
stream waits on it, so the run starts after the compute pass with no CPU wait.
`d3d12videodec`'s textures reach `wgpupreprocess` on the decoder's device, so
decode, preprocessing and inference stay on the GPU. A model whose input size
differs from the video takes `wgpucolorconvert` before `wgpupreprocess`:
`wgpucolorconvert` renders the frame at the width and height of its output caps,
and `wgpupreprocess` reads its RGBA texture.
TensorRT-RTX is the provider known to implement the import, and a provider
without it fails the run.

With `ort-cuda-wgpu` (Linux), `ortinfer tensor-input=true` also takes the
`MemoryDomain::WgpuBuffer` tensor `wgpupreprocess gpu-output=true` emits. Each of
`wgpupreprocess`'s exported pool buffers is imported into CUDA once with
`cuImportExternalMemory`, keyed by the buffer, and mapped as a device pointer, so
the session reads the tensor where the compute pass wrote it as an ONNX Runtime
`Cuda` tensor, with no copy. A wgpu buffer from another producer cannot be
exported, so it is copied on the GPU into an `OPAQUE_FD` export first. The
compute pass (or that copy) is waited for on the CPU (`device.poll`) before the run.
The wgpu device must be on CUDA device 0, checked by PCI bus id, so
`wgpupreprocess` opens its device on the high-performance adapter. On the RTX 3060,
`ball11n.onnx` at 1280x1280 runs at 63 fps this way and 32 fps through system
memory.

`ort-hip-wgpu` does the same on an AMD GPU: the adapter's PCI vendor picks the
import, so a tensor on an AMD device goes to `hipImportExternalMemory`
(`g2g-plugins::hip`, `libamdhip64` loaded at run time) and reaches the MIGraphX
provider as an ONNX Runtime `Hip` tensor. With the `hip` feature, `wgpupreprocess`
takes `vendor` and `device-id`, a HIP or CUDA ordinal, and opens the wgpu adapter
at that device's PCI bus id, so `vendor=amd` uploads system-memory frames to the
AMD GPU of a host whose high-performance adapter is NVIDIA. It reports that
device to the domain splice and the placement planner. ONNX Runtime dropped its ROCm provider
in 1.23, so MIGraphX is the only AMD provider and needs an ONNX Runtime built
with it, such as Fedora 45's `onnxruntime-migraphx` (1.26 on ROCm 7.2). That
build turns an unset model cache directory into the path `""`, which fails every
model load, so `ORT_MIGRAPHX_MODEL_CACHE_PATH` must be set. It also keeps the
compiled program for later runs, and the first run compiles the model for about
75 s. MIGraphX 6.4 rejects opset-18 `Resize`, so YOLO models are exported at
opset 17. On the Radeon 680M (gfx1035, Fedora's ROCm 6.4), `ball11n.onnx` at
1280x1280 runs at 30.5 fps from the GPU tensor and 27.9 fps through system
memory: the integrated GPU shares system RAM, so the copy saved is cheap.

`ortinfer` also takes `RGBP_F32LE` video at the model's input size, which is
already the `[1, 3, H, W]` f32 tensor, so `hipconvertscale` feeds it with no
preprocess element, as in GStreamer. With `ort-hip`, a `MemoryDomain::Hip` frame
reaches the session in place, as an ONNX Runtime `Hip` tensor on AMD (MIGraphX)
or a `Cuda` tensor on NVIDIA (the CUDA provider). The frame must be tightly
packed on HIP device 0. The run waits on the CPU for the frame's ready event,
because the provider's stream does not wait on it. The CUDA provider in the `ort`
download links CUDA 13 and loads `libcudnn.so.9`, which a CUDA toolkit install
does not include.

On the Android edge there is `from_memory_with_nnapi`, the system NeuralNetworks
API over NPU, GPU or DSP, `from_memory_with_xnnpack`, ARM-optimized CPU, and
`from_memory_for_android`, which registers NNAPI then XNNPACK then the default
CPU EP in one call so ORT assigns each node to the first provider that supports
it, the MediaPipe delegate-with-fallback shape. The `nnapi` and `xnnpack`
features link symbols only the Android ONNX Runtime build carries, so they are
Android-target features that a host build or CI never enables. The EP stack is
validated on a device: `tools/android-nnapi-smoke.sh` runs
`g2g-ml/tests/android_nnapi_probe.rs` from `/data/local/tmp`, with a
binder-threadpool shim for the vendor NNAPI HAL, output byte-exact with the CPU
reference.

Edge TPU offload is proven. An int8 QDQ Conv-then-ReLU fixture run through
`from_memory_for_android` is placed on `NnapiExecutionProvider`, read from ORT's
profiling JSON, and on a Pixel 10a (Tensor G4) the DarwiNN HAL log confirms the
Edge TPU compiled and executed it, the `/dev/edgetpu core0` firmware load. The
float-typed input-boundary `QuantizeLinear` is the one op the TPU declines,
correctly delegated to CPU (`tools/android-nnapi-conv-smoke.sh`, which also greps
the `darwinn` logcat to disambiguate the TPU from other NNAPI accelerators).

A uint8-input variant of the model, with the boundary `QuantizeLinear` removed
and the graph input retyped to uint8, runs entirely on the TPU, every node on
`NnapiExecutionProvider` with nothing on the CPU, and the DarwiNN log confirms
`Ops supported = ..., not supported = 0` and
`compilation finished successfully on google-edgetpu`.

The f32 to uint8 quantization that feeds such a model is `TensorConvert`
(`g2g-plugins`), the tensor-domain sibling of `VideoConvert`. It quantizes an f32
tensor to int8 or uint8 (`q = round(x / scale) + zero_point`, clamped) or
dequantizes the inverse, with shape and layout passing through. So
`preprocess -> TensorConvert(quantize) -> inference` keeps the boundary quantize
out of the model, leaving the whole inference graph accelerator-eligible.
`TensorConvert` also transposes NCHW to NHWC and back and narrows and widens
between f32 and F16 in the same pass, so a model that wants `NHWC uint8`, as
NNAPI and TFLite do, is fed straight from an `NCHW f32` source. `OrtInference`
itself accepts the integer input: `from_session` reads the model's input element
type and `with_tensor_input` on a u8 or i8 model feeds the quantized tensor
straight to the session, while RGBA mode stays f32-only.

The whole chain is validated live on the device.
`Camera2Src -> TensorConvert(quantize) -> OrtInference(uint8)` runs a real camera
frame onto the Edge TPU (`tools/android-camera-tpu-smoke.sh`), and on a Pixel 10a
the logcat shows `accelerator name: EDGETPU` and
`compilation finished successfully on google-edgetpu`. This is the g2g answer to
an edge framework that moves inference between CPU and accelerator, demonstrated
end to end on real hardware.

The same constructor shape extends to the other vendor accelerators:
`from_memory_with_qnn` for the Qualcomm AI Engine Direct, the Hexagon NPU and
Adreno GPU on Snapdragon and the alternative to reaching the Hexagon through
NNAPI, and `from_memory_with_coreml` for the Apple Neural Engine and GPU on macOS
and iOS, each behind a target-only feature like `nnapi` that a host build never
links. Both compile for their target. This is the heterogeneous-device story: a
desktop NVIDIA box, a Windows D3D12 GPU, an Android phone NPU, and the Qualcomm
and Apple NPUs all run the same element with the EP picked per platform, the
architectural answer to MediaPipe's runtime CPU and GPU delegate switch.

`tools/ortinfer-bench.sh` times `ortinfer` on the CUDA execution provider
against the same YOLO11m ONNX model hosted through `pyelement` from
gst-python-ml, both over `data/people.mp4` on the one box, and prints each
run's frame count, fps, wall ms per frame and peak RSS. `RUNNER=cooperative`
times the default runner instead of the threaded one. The hosted element does
its Python work on its own OS thread, so decode and the CPU `videoconvert !
videoscale` stage overlap with inference on either runner. `ortinfer` gets the
same overlap from the `offload` feature: the model and the frame move onto
tokio's blocking pool for the input conversion and the session run, so the
cooperative runner keeps the other elements moving meanwhile. On an RTX 2080 Ti
on 2026-10-20, three runs each, the native element ran at 34 fps on the
cooperative runner before the offload and 61 after it, against 53 to 59 on the
threaded runner either way and 51 for the hosted element everywhere. The
runner's per-element p50 and p99 read 16.78 or 33.55 ms on every run, one
histogram bucket apart, so the fps column is the number to read.

### ExecuTorch

`ExecutorchInference` (`g2g-ml/src/executorchinfer.rs`, `executorch` feature,
launch name `executorchinfer`) runs a `.pte` program through ExecuTorch,
PyTorch's on-device runtime, with the portable CPU operator kernels. A model gets
there through `torch.export` then `to_edge_transform_and_lower().to_executorch()`.
It is the shared `Inference<B>` element, so it has the caps, the tensor-input
mode and the properties of `ortinfer` except `execution-provider`. The model
contract is one `forward` method with one `[1, 3, H, W]` f32, u8 or i8 input and
one f32 output with static dims, checked when the program loads.

The `executorch` crate links the ExecuTorch 1.5.1 C++ static libraries but does
not build them. `tools/executorch-build.sh <prefix>` clones and builds them into
`<prefix>/cmake-out`, and the build finds them through
`EXECUTORCH_RS_EXECUTORCH_LIB_DIR`. The crate leaves the operator kernels out, so
`g2g-ml`'s build script links `portable_kernels` and `portable_ops_lib` from the
same directory as whole archives.

The test fixture `g2g-ml/tests/fixtures/affine_2x_plus_1.pte` is an exported
`x * 2 + 1` model, checked in next to its generator `export_affine.py`.

### VeriSilicon NPU (OpenVX)

`OvxInference` (`g2g-ml/src/ovxinfer.rs`, `openvx` feature, launch name
`ovxinference`, Linux) runs a network binary graph (`.nb`), a model compiled for
a VeriSilicon Vivante NPU such as the STM32MP2's or the i.MX 8M Plus's. ST's model
optimizer and VeriSilicon's Acuity toolkit produce them. `g2g-plugins/src/openvx.rs`
imports the graph as one OpenVX node through `vxImportKernelFromURL`, binds a host
tensor to each parameter and runs it with `vxProcessGraph`. `libOpenVX.so.1` is
loaded at run time, so the build needs no NPU SDK. The model contract is one RGB
input, NHWC or NCHW, u8, i8 or f32. Every output is dequantized to f32 (affine u8
and i8, dynamic fixed point i8 and i16, f16).

On an STM32MP257 this is the only path that reaches the NPU with ST's models. ST's
onnxruntime 1.19.2 has a `VSINPUExecutionProvider`, but it ran ST's per-channel
SSD MobileNet at 255 ms against 253 ms on the CPU, falling back on per-channel
`DequantizeLinear` and dynamic shapes, and failed to compile ST's per-tensor
MobileNet v2. ST's runtime runs the `.nb` form of that MobileNet v2 in 11.8 ms
against 178 ms on the A35 cores, and TFLite with ST's VX delegate in 27.6 ms after
a 24 s first-run compile. `tools/stm32mp2-npu-smoke.sh` runs the MobileNet v2
graph through `ovxinference` on the board and checks its scores against ST's
`stai_mpu` runtime on the same picture: they match bit for bit. `tools/stm32mp2-npu-bench.sh`
times it: `ovxinference` takes 11.9 ms per frame (p50), 11.6 ms of it the input
copy and graph run, against 12.0 ms for `stai_mpu` with the same input and output
copies.

The smoke script also runs ST's SSD MobileNet v2 (256x256, three outputs) through
`ovxinference attach-tensor=true` and `detectionpostprocess head=ssd`, and
checks the detections against ST's `ssd_mobilenet_pp.py` on the same picture:
the labels and scores match exactly and the boxes are within one f16 step. Its
NPU graph runs in 27 ms. On an idle board the element takes 28.4 ms per frame and
`detectionpostprocess` 2.8 ms. A half-precision output stays half precision: the
attached tensor is `F16`, and `detectionpostprocess` reads it in place, picking
each anchor's class by comparing the halves' bits and converting only the
winning score. A tensor sent as the frame is still converted to f32, the dtype
the element's output caps declare.

On the STM32MP257 the camera interface (DCMIPP) scales the ISP output on its aux
pipe, so the model input costs no CPU. One `v4l2src` reads the 640x480 NV12 main
pipe for display, a second reads 256x256 RGB (`RGB3`) from the aux pipe, and
`analyticsjoin` puts the detections back on the main frames. Each source's PTS
counts from the arrival of its first buffer, so frames of the same exposure
agree to within the scheduling delay between the two sources, inside the join's
half-frame window. The aux pipe is set with `media-ctl`: enable the link from
`dcmipp_main_isp` pad 1 to `dcmipp_aux_postproc` pad 0, give that pad the ISP's
`RGB888_1X24` size, compose it to the model size, and set pad 1 to
`RGB888_1X24` at the model size, which `tools/stm32mp2-imx335-aux-setup.sh` does
after `tools/stm32mp2-imx335-setup.sh`. `tools/stm32mp2-imx335-detect.sh` runs the
whole graph with ST's COCO SSD MobileNet and captions each box with its class. With the aux pipe, 300 of 300 camera frames
reach `waylandsink`, against 245 with a `tee` and `videoscale` on the CPU.
With `io-mode=dmabuf` on the main pipe the frame stays in the camera's buffer
to the display: `analyticsoverlay` draws into it through a CPU mapping and
`waylandsink` imports it. Over 600 frames none is late-dropped, against 118 when
the sink converts system-memory NV12 to XRGB on the CPU and misses the 30 fps
frame period.

With `waylandsink render-overlays=true` the camera buffer is not written at all.
`analyticsoverlay` attaches its drawing as an `OverlayCompositionMeta`, and the
sink shows it on a subsurface above the picture in two ARGB8888 dumb buffers
from `overlay-device` (`/dev/dri/card0`), rewritten only when the detections
change. With `show-trail` a result held by `hold-last` adds no trail point, so a
held result leaves the bitmap unchanged too. Tracked boxes that `hold-last` moves
between two results change the bitmap on every frame. Weston puts that subsurface on an
LTDC overlay plane. It still composites the NV12 video on the GPU, because ST's
GBM fails to import the camera buffer (`GBM_BO_IMPORT_FAILED` in `weston-debug
drm-backend`). At 640x480 with YOLOv8n at 640x384 detecting at 8 fps,
`analyticsoverlay` goes from 8 ms to under 0.1 ms per frame and system CPU from
about 40% to 33%. Late drops are unchanged. Above 10 fps detection the display
drops frames: with inference running, Weston's frame callback takes up to one
inference (67 ms) instead of 13 ms, and every dropped frame is 61 to 67 ms late.
Weston's renderer reports the core as `GCNANOULTRA31_VIP2`, which suggests the
GPU and NPU share it. Weston 13 on the board offers linux-dmabuf version 3,
which has no feedback to name its DRM device, hence the `overlay-device`
property.

With Weston stopped, `kmssink render-overlays=true` puts the camera dma-buf on
NV12 overlay plane 42 with no copy, centred at its size, the composition in
ARGB8888 on plane 49 above it, and a black XRGB8888 buffer on primary plane 34,
setting zpos 0, 1 and 2 since the LTDC's zpos is settable and Weston leaves
planes 42 and 49 both at 2. Tracking at 15 fps detection presents all 300
camera frames with no late drops, against 155 under Weston, at 31.6% system
CPU against 46.4%. Nothing renders on the GPU per frame, so inference no longer
delays the display. With tracked boxes moved on every frame (`hold-last`) the
same run takes 34.8%. On a card with no ARGB8888 plane above the picture,
`kmssink` copies the frame into a dumb buffer and blends the composition there.
Forced onto that path, the camera run presents 300 of 300 frames at 46.5% CPU.
`kmssink` scales the picture to the display mode at its display aspect when a
test-only commit accepts it, else shows it at its size. The LTDC refuses to
scale NV12 ("Scaling is not supported with yuv pixel format"). The LTDC has no writeback connector, so the plane
composite cannot be read back, and a recording blends the same
graph into an H.264 file instead.

Given an H.264 MP4 instead of a frame count, the script decodes it on the Hantro
and splits it with a `tee`, with `videoscale` making the model input on the CPU,
so both branches read system memory. A 640x360 clip presents 307 of 341 frames.
A 1080p clip presents 14, since the decoder's copy out of uncached memory, the
scale and the sink's XRGB conversion take longer than the 40 ms frame period.

`MODEL=person` swaps the SSD for ST's person-only YOLOv8n at 320x320, whose
`[1, 5, 2100]` output goes through `head=detect` with boxes normalised to 0..1.
On a pedestrian clip it boxes 8 to 13 people per frame where the SSD boxes one or
two and captions some seen from above as birds, and 340 of 341 frames present.

`MODEL=coco80` runs an 80-class COCO YOLOv8n that
`tools/stm32mp2-yolov8n-fixture.sh` builds without ST's toolchain. Ultralytics
exports it at 256x256 with boxes normalised to 0..1, onnx2tf quantizes it
per-tensor to int8 on coco128, and the board's TFLite VX delegate writes the
network it compiles through its `cache_file_path` option. Per-tensor int8 gives
a multiply by a constant one scale on both sides, so a box decode in grid units
followed by the stride multiply steps in 1.6 grid units. The export scales the
distances and anchors by stride over input size before decoding instead. On
coco128 the int8 model finds 97% of the float model's detections. On the camera
it infers in 17 to 22 ms with 4 to 7 ms of postprocessing, where a 320x320
export takes the whole 33 ms frame period. On the pedestrian clip it boxes 4 or
5 people per frame, half what the person-only model finds.

`MODEL=pose` runs ST's 17-keypoint YOLOv8n pose at 256x256 with
`detectionpostprocess head=pose`, and the overlay draws each skeleton. On the
camera it infers in 17 to 22 ms with up to 5 ms of postprocessing and presents
every frame. It needs people that fill a good part of the picture: on the
pedestrian clip seen from above, its person score never passes 0.33.

`TRACK=1` adds `tracker` after the postprocess, the same CPU ByteTrack ST's
people-tracking demo runs on its person model, and has the overlay draw ids and
trails. It costs 0.5 ms per frame at the median on the pedestrian clip. With the
camera, every model with or without tracking holds the camera's 30 fps over 450
frames. The SSD is at the limit, its inference taking about 33 ms, and drops 3
of 450 frames when tracking.

### Microcontrollers

A heap-free int8 model runs on a microcontroller through `g2g-mcu`'s
`TensorInference`, with a C runtime such as TFLite Micro behind `CTensorModel`,
and `MicroFrontend`, `LogMelSpectrogram`, `ImageResize` and `Int8Quantize` as the
preprocessing. The design and its host, Cortex-M and ESP32-S3 checks are in
[embedded.md](embedded.md#tinyml-inference).

### whisper.cpp and llama.cpp

Two elements run speech and language models rather than the `[1, 3, H, W]`
tensor contract, each on the ggml runtime its model family ships with.

`WhisperTranscribe` (`g2g-ml/src/whispertranscribe.rs`, `whisper` feature,
launch name `whispertranscribe`) takes 16 kHz mono f32 `Caps::Audio` and emits
one UTF-8 `Caps::Text` frame per transcribed segment, stamped with the segment's
start and length on the input timeline: `audioconvert ! audioresample !
whispertranscribe model=ggml-tiny.en.bin`, where the converters take that format
from whisper's one input-output pair (`CapsConstraint::Mapping`).
Audio is gathered into `chunk-seconds` windows and each full window is
transcribed in one whisper call, so text arrives one window late; the remainder
is transcribed at EOS, padded to the one second whisper.cpp needs. `language`
(whisper's names, or `auto`), `translate` and `threads` map onto whisper's full
params. The `whisper-rs` crate builds whisper.cpp from its vendored source with
cmake, CPU kernels only under `whisper`.

`word-timestamps=true` sets whisper.cpp's token timestamps with one-character
segments split on words, so each frame carries one word and its own time.
`commit=agreement` is for live captions. Every `chunk-seconds` of new audio the
whole unconfirmed buffer is transcribed again, word by word, and the words this
pass and the last one read the same, ignoring case and surrounding punctuation,
are emitted. The rest wait for the next pass. Words a pass reads again are dropped
by time (starting more than 100 ms before the last emitted word ends) and by
matching up to five leading words against the end of what was emitted. Agreement
also drops invented tail words, since two passes rarely invent the same ones. Past
15 seconds the buffer is cut at the last emitted sentence end, and a buffer with no
speech in it keeps only its last step. At 30 seconds, the most whisper.cpp reads,
every word of the pass is emitted. On jfk.wav with tiny.en, 4-second windows back
to back read "asked" at one window's end and lose "not" at the next one's start.
Agreement with a 2-second step reads the sentence the way one 30-second window
does, about two steps behind the speech, at the cost of transcribing the buffer
again on every step.

`dtw-preset` names the model size (`tiny.en`, `base`, ..., `large.v3.turbo`, as
whisper.cpp's `-dtw` does) whose alignment heads time each token by DTW. The model
loads again with it. A word then starts at its first token's DTW time and runs to
the next word. tiny.en's own word times are often a second off. With a 1-second
step and no DTW, agreement loses "not" because "ask" ends too late, and with DTW it
keeps it.

Live captions are `whispertranscribe commit=agreement ! c.` into `ccinsert
name=c mode=roll-up2`, which types each word onto a scrolling roll-up window in
the caption SEI of the H.264 or H.265 on its video pad. `live_words_become_roll_up_captions_in_h264` runs
jfk.wav through both and reads the sentence back with `extract_cc_data` and the
CEA-608 decoder.

`LlamaChat` (`g2g-ml/src/llamachat.rs`, `llama` feature, launch name
`llamachat`) answers each UTF-8 text frame as one chat turn on a GGUF model and
emits the reply as a text frame with the input's timing. By default turns are
independent: every frame starts a fresh llama context holding the
`system-prompt` and that frame's text, so `textdigest ! llamachat` yields one
answer per digest. A model with a chat template gets the messages through it;
one without gets their contents joined by newlines as a raw completion prompt.
`max-tokens`, `context-size` (prompt plus reply, checked before decoding),
`temperature` (`0` is greedy) with `seed`, and `threads` are the knobs. The
`llama-cpp-2` crate builds llama.cpp from its vendored source with OpenMP; the
backend initialises once per process and is shared by every element.

`history-turns=N` turns it into a conversation. The element keeps the last N
user and assistant exchanges and renders them between the system prompt and the
new text, through the chat template when the model has one. One llama context
then stays alive across frames, along with the list of tokens in its KV cache.
Each turn tokenizes the whole rendered prompt, keeps the cached tokens it shares
as a prefix, removes the rest from the KV cache and decodes only the remainder,
so a turn that appends to the conversation pays for its new tokens alone. When
the prompt plus `max-tokens` exceeds `context-size`, the oldest exchange is
dropped and the prompt rendered again, down to none, after which the prompt
alone failing to fit is an error as before. Once N exchanges are kept, each new
one pushes the oldest out, the shared prefix shrinks to the system prompt and the
turn decodes the whole window again. A change of `context-size` or `threads`
makes a new context, and loading a model drops it. `reset=true` clears the kept
exchanges and reads back `false`. `history-turns=0` (the default) keeps no
context between frames.

GPU kernels come from four features: `whisper-cuda` and `whisper-vulkan` turn on
`whisper-rs`'s `cuda` / `vulkan` (whisper.cpp built with `GGML_CUDA` /
`GGML_VULKAN`), `llama-cuda` and `llama-vulkan` turn on `llama-cpp-2`'s. CUDA
needs nvcc and the toolkit at build time, Vulkan needs the loader, headers and
`glslc`, and llama.cpp's Vulkan backend also needs the SPIRV-Headers CMake
package. Both build scripts pass `CMAKE_*` environment variables to cmake, so
`CMAKE_CUDA_ARCHITECTURES=86` builds the CUDA kernels for one GPU generation
only and `CMAKE_BUILD_PARALLEL_LEVEL` caps the compile jobs (llama.cpp's build
script uses every core when it is unset). `llama-cuda` also needs
`CMAKE_CUDA_FLAGS=-Xcompiler=-fPIC`: llama-cpp-sys-2 compiles the CUDA objects
without it, and linking them into a position-independent executable fails
(whisper-rs-sys sets the flag itself). Neither build script reruns when a
`CMAKE_*` variable changes, so changing one needs `cargo clean -p` on that crate.
With a GPU feature, `whispertranscribe`
gains `use-gpu` (default true, `false` keeps whisper.cpp on the CPU) and
`gpu-device` (default 0, the index among the GPU devices ggml lists; whisper.cpp
falls back to the CPU past the last one), and `llamachat` gains `n-gpu-layers`.
Its default, -1, is llama.cpp's own `llama_model_default_params()` value and
means every layer; `0` keeps the model on the CPU. All three are fixed when the
model loads, so setting one after `model=` loads the model again. CI builds the
CPU kernels only.

The test models are fetched, not committed: `tools/whisper-fixture.sh` (the
quantized tiny.en model and whisper.cpp's jfk.wav sample) and
`tools/llama-fixture.sh` (the stories260K GGUF llama.cpp's own CI uses), into
gitignored dirs that CI caches.

### WgpuInference

`WgpuInference` (`g2g-ml/src/wgpuinfer.rs`, `wgpu` feature) is the GPU-resident
counterpart of `BurnInference`: a raw wgpu compute pass that binds the
GPU-resident tensor `WgpuPreprocess::with_gpu_output` produced directly, rather
than taking `RawVideo` in System memory and uploading.

It runs one of a small op zoo on that tensor, selected at construction, each its
own WGSL shader behind the shared device-adopt, dispatch and read-back
machinery:

- `linear`, the original `input * W + b` matmul
- `conv2d`, a same-padding stride-1 2D convolution over the `[1, Cin, H, W]` NCHW
  tensor with `[Cout, Cin, KH, KW]` weights, leaving a `[1, Cout, H, W]` feature
  map
- `relu` and `sigmoid`, the elementwise activations
- `maxpool2d` and `avgpool2d`, spatial pooling

The weighted ops, linear and conv2d, bind a 5-entry group of meta, input,
weights, bias and out, while the weightless ops, activation and pooling, bind a
3-entry group of meta, input and out, the bind-group layout following the active
shader.

The conv is the keystone that lets the chain run an actual CNN layer rather than
just a final classifier, the activation is the nonlinearity that keeps stacked
convs from collapsing to one linear map, and the pool is the spatial
downsampler. Chained GPU-resident as `conv2d -> relu -> maxpool`, each in
`with_gpu_output` mode so the data never leaves the device between layers, they
are a real small-CNN body, validated on the RTX 3060 against a CPU reference
folding the same ops (`conv2d_reference`, `relu_reference`,
`maxpool2d_reference`) over the exact tensor the GPU preprocess produced.

Trained weights are imported at runtime from a `safetensors` file via a
dependency-free reader (`g2g-ml::safetensors`, a focused parser for the format's
`u64` length plus JSON-subset header plus raw tensor bytes, with no `serde` and
no `safetensors` crate). `conv2d_from_safetensors` reads the
`[Cout, Cin, KH, KW]` weight and `[Cout]` bias by name and infers the kernel
dims, so picking a different trained checkpoint is parsing a different file while
the layer topology stays this compiled element. This is the weights half. Truly
dynamic graphs at runtime are the `ort` backend's job, and `burn-onnx` build-time
codegen is the Burn-side topology path.

It owns no device. Because a `wgpu::Buffer` is bindable only on the device that
created it, the element adopts the producer's device and queue, carried by the
incoming `WgpuBufferOwner`, on the first frame and submits its compute on the
producer's queue, which orders it after the producer's work with no fence or
read-back. The logits are read back to `MemoryDomain::System` by default or left
GPU-resident under `with_gpu_output` for a downstream GPU consumer. A burn or ort
consumer cannot do this zero-copy: their tensor handles are opaque, with no
foreign-buffer adopt, and run on their own device, so they would force the
GPU-to-CPU-to-GPU round-trip the GPU-resident preprocess and inference paths
exist to delete.

## Batching

`g2g-ml::batcher` provides a lock-free, multi-channel execution sink that groups
separate asynchronous video input streams into a single hardware tensor execution
array:

```
[ Camera Stream 1 ] ──► Async Channel ──┐
[ Camera Stream 2 ] ──► Async Channel ──┼─► [ Bounded Batcher ] ──► [ GPU Tensor Core ]
[ Camera Stream 3 ] ──► Async Channel ──┘     (Select / Timeout)
```

## Per-frame metadata

Inference output is only useful once it is structured and travels with the
picture.

The metadata system is `g2g-core::meta` (`metadata` feature). The `Frame` carries
a `FrameMetaSet`, a list of typed `FrameMeta` trait objects, the GstMeta analog,
with attach, typed-get and iterate plus a
`propagate(Transform) -> Propagation` survival contract, so a re-encode drops
pixel-derived meta while a scale, crop or copy keeps it. It is off by default, so
the RTOS baseline pays nothing and `FrameMetaSet` is a ZST.

The standard `AnalyticsMeta` is the `GstAnalyticsRelationMeta` analog: a relation
graph of `ObjectDetection`, `Classification`, `Tracking`, `Segmentation`,
`Roi`, `Pose`, `OrientedDetection` and `RecognizedText` nodes plus directed edges, so a detector
to tracker to classifier to overlay chain reads results by node kind and
traversal instead of re-deriving joins through tensor offsets.
Bounding boxes are normalized to `[0,1]`, so they survive a downstream resample
without a coordinate rewrite.
A `NamedTensor` that stacks one row per region lists the `AnalyticsMeta` node
each row was cut from in `row_nodes`, so a decoder relates its result to that
node. A whole-frame tensor leaves it empty.

### Producers

`g2g-ml::DetectionPostprocess` (`analytics` feature) decodes a YOLOv8-style
`[1, 4+C, A]` output tensor, applying a confidence threshold and per-class NMS,
into `ObjectDetection`s, attaches an `AnalyticsMeta`, and forwards the frame.

The `head` property picks the Ultralytics YOLOv8/11 export layout, all
channel-major with the four box channels `cx, cy, w, h` first:

- `detect` (default): `[1, 4+C, A]`, `C` class scores, giving `ObjectDetection`
  nodes.
- `pose`: `[1, 5+3K, A]`, one person score then `K` keypoints as `x, y,
  visibility` rows, giving `Pose` nodes whose `Keypoint`s carry the visibility
  as their confidence. NMS is class-agnostic.
- `ssd`: ST model zoo SSD MobileNet, three outputs attached as
  `<tensor-name>.0` to `.2`: `[1, A, 1+C]` scores with background in column 0,
  `[1, A, 4]` box offsets and `[1, A, 4]` anchor boxes, both as corners. Each
  offset scales by its anchor's width or height and adds to the anchor corner.
  Labels leave out the background column, so COCO person is 0. NMS is
  class-agnostic.
- `obb`: `[1, 4+C+1, A]`, the class scores then the angle in radians as the last
  channel, giving `OrientedDetection` nodes (normalised centre and size, the
  angle as the model emits it). Suppression is Ultralytics' Fast-NMS on its
  `probiou` Gaussian overlap, per class, computed in model input pixels.

A channel count the head cannot read (a pose width where `ch - 5` is not a
positive multiple of 3, an OBB width with no class channel) fails negotiation.

`label-file` names a text file whose line N is the name of label N, read when the
property is set and published as the meta's class-name table, so the overlays'
`show-label` captions show names. ST ships its SSD labels with `background` on
the first line, which `head=ssd` leaves out, so that line comes off first.

Coordinates leave the decoder normalised to the picture. With `picture-width`
and `picture-height` at 0 the model input is taken as a plain stretch of the
picture, so a model pixel `v` maps to `v / input`. Setting both says the input
was letterboxed the Ultralytics way (`LetterBox(center=True, auto=False)`):
`scale = min(input_w / picture_w, input_h / picture_h)`, the picture centred
with `pad = (input - picture * scale) / 2` on each axis, and `v` maps to
`(v - pad) / (picture * scale)`. Boxes and keypoints are then clipped to
`[0, 1]` as Ultralytics clips them, oriented boxes are not. Setting only one of
the two is refused. NMS runs before the mapping, in model pixels, so it matches
Ultralytics' order.

`g2g-ml::OrtSegmentation` (`ort` plus `analytics`) runs a YOLO `-seg` export,
Ultralytics YOLOv8-seg or YOLO11-seg, and attaches `Segmentation` plus `Roi`
nodes to the frame it forwards, an identity transform that adds metadata, so the
picture and its masks reach an overlay together. Both of the model's outputs stay
inside the element, unlike the detection split of
`OrtInference -> DetectionPostprocess`, because a tensor frame carries one tensor
and a mask needs both the box-plus-coefficient output `[1, 4+C+M, A]` and the
prototype planes `[1, M, mh, mw]`.

An instance's mask is the coefficient-weighted prototype sum through a sigmoid,
read over the instance's box at prototype resolution, so a consumer places sample
`i` of `mask.width()` at `bbox.x + (i + 0.5) / mask.width() * bbox.w` and needs
nothing else. The `Roi` is the mask-tight sub-box, the region an encoder or
tracker should treat specially, related to its `Segmentation` by `Contains`. The
decode is pure Rust (`g2g-ml::segmentation`), so an `ort-web` caller in the
browser that already holds both outputs reuses it without an element.

### Tracking

`g2g-plugins::tracker::Tracker` (`tracker`, `analytics` feature) is ByteTrack
(Zhang et al. 2022) over the `ObjectDetection` nodes of each frame. Every
detection on a confirmed track gets a `Tracking { object_id }` node and a
`Detection -Tracks-> Tracking` relation, the shape the hosted Python element
writes and `analyticsoverlay show-track=true` draws. A tracked detection's box
becomes its track's Kalman-filtered box, as Ultralytics reports tracked objects,
which keeps detector noise off the screen. Nothing else on the frame changes,
and a frame with no `AnalyticsMeta` passes through without advancing the
tracker, so a detector that skips frames does not age the tracks.

Each track is a constant-velocity Kalman filter over box centre, aspect ratio and
height in normalised coordinates, with the SORT noise terms. A frame first
matches every confirmed track, lost ones included, against detections at or
above `track-high-thresh` on the cost `1 - IoU x confidence` under
`match-thresh`. The tracks tracked last frame that are still unmatched then try
the low band above `track-low-thresh` on `1 - IoU` under 0.5. Assignment is
Kuhn-Munkres with the lapjv cost-limit extension, so a pair is made only when it
is cheaper than leaving both sides unmatched. A leftover detection at or above
`new-track-thresh` starts a track, which takes its id on its second consecutive
match (on the first frame of the stream at once). A track unmatched for more than
`track-buffer` frames is dropped. Ids count up from 1 and are never reused.
Matching ignores the class label, as ByteTrack does, so a detector that
flips an object's class keeps its id. The property defaults are Ultralytics'
`bytetrack.yaml`, so ids follow the hosted Python path.

### Joining a detector branch

`g2g-plugins::analyticsjoin::AnalyticsJoin` (`analyticsjoin`, `metadata` feature)
puts detections made on a scaled, rate-reduced copy back onto the full-resolution
video:

```
analyticsjoin name=j ! ...
src ! tee name=t
  t. ! videorate framerate=5/1 ! videoscale width=640 height=640
     ! ortinfer model=yolo11n.onnx ! detectionpostprocess ! tracker ! j.analytics
  t. ! j.video
```

`j.video` is pad 0 and must be raw video. Any other pad name is the analytics
pad, which takes any caps and only reads `AnalyticsMeta` off its frames. Each
video frame waits in the element until the analytics stream reaches its PTS, then
takes the meta of the analytics frame closest in time within half its duration
(20 ms when the duration is 0, the window `metareplay` uses). A frame that
already carries `AnalyticsMeta` keeps it and gains the branch's nodes, so two
joins in a row put two detectors' results on one frame, and two different
class-name tables fail the run with `CapsMismatch`. A frame with no match passes
through unchanged, unless `hold-last` (nanoseconds, default 0) is set: then it
takes the newest earlier analytics no older than that, so boxes from a detector
at a lower rate stay on every frame in between instead of flickering. A box on
a track (a `Tracks` relation, as `tracker` writes) moves toward its track's box
in the next analytics by the frame's share of the time between the two, when
the next analytics is also within `hold-last`. The next analytics has always
arrived by then, since the frame waited for the analytics stream to pass its
PTS. An untracked box, or a track missing from the next analytics, stays where
it was and lags the picture by up to one detection stride. When the analytics
pad ends the held video is released in order. A mid-stream caps change on the video pad is queued with the held frames,
so it reaches downstream after the frames that came before it. The wait adds one
detection stride plus inference time of latency. The element cannot measure that
wait ahead of time, so the `latency` property (nanoseconds, default 0) states it
and is reported as buffered latency, and synchronized sinks downstream allow for
it instead of dropping late frames. Stretching to the model size
keeps the normalised boxes valid on the full frame, and `videorate` restamps onto
its own grid, which the half-frame window absorbs.

### Cropping detections into a tensor

`g2g-ml::videotensorpreproc::VideoTensorPreproc` (`videotensorpreproc`,
`analytics` feature) turns RGBA or RGB video into a model input without taking
the picture off the wire. It attaches one f32 NCHW `NamedTensor` under
`tensor-name` and forwards the frame unchanged.

The crop runs where the picture is. A system-memory frame is cropped on the CPU.
An RGBA `Rgba8Unorm` wgpu texture (`wgpu` feature) is cropped by a compute shader
on the texture's device into a pooled wgpu buffer, and an RGBA or RGB frame in
HIP memory (`hip` feature) by a kernel on its device, one launch per row. The
tensor's `TensorMemory` is then `WgpuBuffer` or `Hip`, so the values stay on the
GPU. A decoder's NV12 frame goes through `wgpucolorconvert` or
`hipconvertscale` first. Both GPU paths sample as the CPU path does, and the
values agree with it to within float rounding.

With `label` unset the tensor is the whole frame stretched to `width` x `height`,
shape `[1, 3, H, W]`. With `label` set, each `ObjectDetection` or
`OrientedDetection` of that class becomes one row of `[N, 3, H, W]`, in node
order, and `row_nodes` lists the node each row came from. An oriented box is
sampled along its own axes, so a turned line of text comes out level. Boxes
under one pixel on a side are skipped, and a frame with no box of the class
passes through with no tensor. `keep-aspect=true` scales each crop to `height`
at its own aspect ratio, capped at `width`, and fills the rest of the row with
zeros, which is the input a CTC text recogniser expects. Each sample is
`(value / 255 - mean) / std` per channel, with `mean` and `std` given as one
value or three comma-separated (`mean="0.485,0.456,0.406"`).

These settings are properties, where GStreamer's `videotensorpreproc` reads them
from a `.modelinfo` file kept next to the model. Most of that file repeats the
ONNX model's input shape and type, which `ortinfer`, `ortsegment` and
`orttensorinfer` read from the model itself. The rest is the normalization and
the labels, a few properties. A second source would need a rule for which one
applies when a property and the file differ.

`g2g-ml::orttensorinfer::OrtTensorInference` (`orttensorinfer`, `ort` and
`analytics` features) runs an ONNX model on a tensor attached to the frame
instead of on the picture. `input-tensor` names the tensor (empty takes the only
one), and every output is attached under `tensor-name` as `ortinfer
attach-tensor=true` names them, with the input's `row_nodes` copied. Shapes are
read off the tensor on each frame, so the model may have dynamic dims, such as
a text recogniser's width. A model whose batch dim is fixed at 1 runs once per
row, and the outputs are stacked into one tensor. Caps pass through unchanged,
and a frame without the tensor goes on without a run. `execution-provider` and
`device-id` behave as on `ortinfer`. A tensor in a wgpu buffer (`ort-cuda-wgpu`,
`ort-hip-wgpu`) or in HIP memory (`ort-hip`) is bound in place through the same
import `ortinfer` uses for a GPU tensor frame, and a model with a batch of one
reads each row at its offset in that memory.

`g2g-ml::ctcdecode::CtcTextDecoder` (`ctctexttensordec`, `analytics` feature)
decodes a CTC text recogniser's `[rows, steps, classes]` probability tensor.
`decoding-method=beam-search`, the default, runs a CTC prefix beam search: each
step extends the `beam-width` likeliest prefixes (10) with every class, or the
`top-k` likeliest when it is set, sums the probability of every path that
collapses to the same prefix, and keeps the best. The confidence is the per-step
geometric mean of the winning prefix's probability. `greedy` takes the best class
at each step, collapses repeats and drops blanks, with the mean probability of the
kept steps as confidence. Greedy misses a token whose probability is spread over
several steps that each favour the blank, where beam search sums them. Each row becomes a
`RecognizedText` node with a `Contains` relation from the node in `row_nodes`, so
the text belongs to the box it was read from. `dictionary-file` lists the tokens in class
order without the blank, `blank-index` places the blank (0 by default), and
`implicit-space=true` adds a space class after the tokens. A class count that
differs from the dictionary fails the frame.

`g2g-ml::craftdecode::CraftDecoder` (`crafttensordec`, `analytics` feature)
turns the `[1, H, W, 2]` score map of a CRAFT text detector (region score, then
affinity score, per pixel) into boxes, following EasyOCR's `getDetBoxes`. Pixels
above `low-text` in region score or `link-threshold` in affinity are grouped
into 4-connected areas. An area under 10 pixels, or whose peak region score is
under `text-threshold`, is dropped. Each area loses its affinity-only pixels, is
grown by a margin that scales with how much of its bounding box it fills, and
is boxed by its minimum-area rectangle, turned so its width is within 45 degrees
of horizontal. A rectangle within 10% of square is replaced by its upright
bounds. An upright box becomes an `ObjectDetection` and a turned one an
`OrientedDetection` of class `label` (0 by default) with the area's peak region
score as confidence. A `[1, H, W, 2]` map without `row_nodes` covers the whole
frame, so `videotensorpreproc` feeds the detector the stretched frame with
`label` unset. A `[N, H, W, 2]` map with `row_nodes` has one row per crop that
`videotensorpreproc label=` cut, and each box found in a row is carried onto the
frame through the upright or turned box the row came from, with a `Contains`
relation from that box. A turned source box turns the text boxes with it, and a
crop stretched unevenly keeps each box's area. The crops have to be stretched,
since `keep-aspect` padding is not recorded on the tensor. The boxes are placed
in frame pixels, so the element takes fixed-size raw video caps. Text read inside
detected signs sets `label` past the sign detector's classes so the recogniser
crops only text:

```
... ! videotensorpreproc label=0 width=320 height=128 tensor-name=craft-input ...
    ! orttensorinfer model=craft.onnx input-tensor=craft-input tensor-name=craft
    ! crafttensordec tensor-name=craft.0 label=1
    ! videotensorpreproc label=1 width=320 height=48 keep-aspect=true ...
```

The four elements read text in one straight chain on the full-resolution
frame, no `tee`:

```
cargo run -p g2g-ml --example ml_launch --features ml-launch,ort,g2g-plugins/png -- \
  'filesrc location=sign.png ! pngdec ! videoconvert ! video/x-raw,format=RGBA
    ! videotensorpreproc width=640 height=352 mean="0.485,0.456,0.406"
        std="0.229,0.224,0.225" tensor-name=craft-input
    ! orttensorinfer model=craft.onnx input-tensor=craft-input tensor-name=craft
    ! crafttensordec tensor-name=craft.0
    ! videotensorpreproc label=0 width=320 height=48 keep-aspect=true mean=0.5 std=0.5
        tensor-name=crops
    ! orttensorinfer model=rec.onnx input-tensor=crops tensor-name=ctc
    ! ctctexttensordec dictionary-file=dict.txt implicit-space=true tensor-name=ctc
    ! analyticsoverlay show-score=true ! videoconvert ! pngenc ! filesink location=out.png'
```

`tools/ocr-fixture.sh` fetches the models, pinned by revision and checksum, into
`g2g-ml/tests/fixtures/ocr`: a CRAFT ONNX export (`craft.0` is its score map,
`craft.1` a feature map nothing reads) and the PP-OCRv5 English recogniser,
which takes a 48-pixel-high crop of any width and has 438 classes, the 436
dictionary tokens plus a space and the blank at 0. It also renders a 640x360
test picture, and `m2758_ocr_pipeline` runs the chain on it and checks that each
of its four words is read once, the turned word from an `OrientedDetection`. A
second test gives the frame a detection around the sign and reads only its two
words, each from a box inside it.

`g2g-ml::classifydecode::ClassifierDecoder` (`classifiertensordecoder`,
`analytics` feature) decodes a classifier's `[rows, classes]` f32 scores. Each
row's best class becomes a `Classification` node when its score reaches
`class-confidence-threshold` (0.7 by default), after a softmax when
`apply-softmax=true`. With `row_nodes` set, each node gets a `Classifies`
relation from the box its row was cropped from, so a crop chain can name a car's
colour. Without it the tensor must have one row, and the classification belongs
to the whole frame. `labels-file` is required, one label per line in class
order, and its class count must match the tensor's. The labels are appended to
the frame's one `class_names` table and the label ids start past its existing
entries, so the detector's names and the classifier's stay apart. A frame whose
boxes carry labels but no table fails, since the classifier's names would be
read as theirs.

### Following a region

`g2g-plugins::trackcrop::TrackCrop` (`trackcrop`, `analytics` feature) cuts a
window of the output's aspect ratio from each frame and scales it to `width` x
`height`, so `trackcrop width=1080 height=1920` turns 16:9 video into 9:16. The
window is the largest of that aspect that fits the input, and it pans to keep the
union of the frame's `Roi` nodes in view. Choosing what to frame is left to the
graph: whatever writes the `Roi` decides, so one ball, two players or a speaker
are all the same element.

The window centre moves only when the target leaves the `dead-zone` (a fraction
of the window size around the centre), follows it through a low-pass filter with
time constant `smoothing-time`, and moves at most `max-pan-speed` frame widths per
second, all measured on PTS. A frame with no `Roi` keeps the last target, which
covers the frames between detections. When none of the frame's `Roi` ids was on
the previous target, the window jumps instead of panning. Output caps stay fixed,
and the output frames carry no metadata, because their pixels no longer match the
input coordinates.

`g2g-ml/examples/vertical_reframe.rs` has the selection side as an example
element, `followtarget`. It adds a `Roi` for the most confident detection of
`label` (the ball). While the ball has been missing for more than a second, it
frames the densest group of `group-label` detections (the players) instead. Every
`Roi` it writes has the same id, so switching between ball and players pans
instead of jumping. The ball model sees a 1280x1280 letterbox of the frame and the
player model a 640x640 one, each through its own `analyticsjoin`:

```
cargo run --release -p g2g-ml --features "vertical-reframe cuda" --example vertical_reframe -- \
  analyticsjoin name=p ! b.video \
  analyticsjoin name=b ! followtarget label=0 group-label=2 \
    ! trackcrop width=540 height=960 dead-zone=0.25 smoothing-time=800 max-pan-speed=0.3 \
    ! videoconvert ! autovideosink \
  filesrc location=match.mp4 ! decodebin ! videoconvert ! video/x-raw,format=RGBA ! tee name=t \
  t. ! p.video \
  t. ! videorate framerate=10/1 ! videoscale width=640 height=360 ! videobox top=-140 bottom=-140 \
     ! ortinfer model=football.onnx execution-provider=cuda \
     ! detectionpostprocess conf-threshold=0.3 picture-width=640 picture-height=360 ! p.analytics \
  t. ! videorate framerate=10/1 ! videoscale width=1280 height=720 ! videobox top=-280 bottom=-280 \
     ! ortinfer model=ball11n.onnx execution-provider=cuda \
     ! detectionpostprocess conf-threshold=0.4 picture-width=1280 picture-height=720 ! b.analytics
```

`football.onnx` (ball, goalkeeper, player, referee) and `ball11n` are the
gst-python-ml football demo's models; export `ball11n.pt` with ultralytics at
`imgsz=1280`. Letterboxing matters: on a 720p match clip `ball11n` finds the ball
on 52% of frames at confidence 0.3 when letterboxed and 18% when stretched to the
square. `execution-provider=cuda` needs cuDNN 9 and the CUDA runtime that ort's
prebuilt was built against on `LD_LIBRARY_PATH`. Setting `G2G_DEBUG` prints the
run's log.

### Records

`g2g-plugins::metasink` (`analytics-json` feature) writes one JSON line per frame:
`pts` in seconds, `detections` as the class name and the box in whole pixels of the
negotiated geometry, and one key per `BlobMeta` blob whose payload is JSON, under
the blob's canonical header. A `Caps::Text` frame writes its text instead, and a
record holding nothing but a `pts` is not written at all. Each line also goes on
the bus as `BusMessage::MetadataRecord`, so a tool watching the run (`g2g-mcp`)
reports results as they happen rather than tailing the file. The record is
gst-python-ml's `pyml_metasink` format, key for key, so either side reads the
other's files.

`mqttsink` (`mqtt` feature) publishes that same record, one message per frame, to
a topic on an MQTT broker, so a fleet dashboard or a rules engine subscribes to
detections and alerts without a file in between. The rumqttc event loop runs on a
task of the pipeline's tokio runtime and reconnects on its own. A record is queued
to it and never awaited: a dead broker costs dropped records (counted), never a
stalled pipeline. `Eos` drains the queue before the connection closes. The client
id defaults to the element's instance name, so two sinks in one graph do not evict
each other from the broker. `mqttsrc` is the other direction: it subscribes to a
topic filter and emits each message as a `Caps::Text` frame stamped with its
arrival time, so a control channel (`mqttsrc ! textdigest ! ...`) or a remote
detector's records (`mqttsrc ! metasink`) enter a graph the same way. The source
polls the connection in its own loop, subscribing again after every reconnect,
and only `num-buffers` ends it. Both share the broker settings and their
properties (`g2g-plugins::mqtt`).

`metareplay` puts such a file back: each frame takes the record whose time is
nearest its own, within half a frame duration (20 ms where the duration is
unknown), and gets an `AnalyticsMeta` whose boxes are normalized back against the
negotiated geometry, with a class-name table interned in the order the file first
mentions each name. Every key that is not `pts`, `text` or `detections` comes back
as a blob. A detector therefore runs once and its results replay onto the video as
often as wanted.

`analyticsalert` turns detections into events. A rule is `{class, min_score,
zone}`, all optional, matching on a substring of the class name, a confidence
threshold and the box centre; a matching frame fires at most one alert per rule,
attaches them as the `alert` blob, outlines the frame in red and POSTs the alert
JSON to `webhook-url`. The cooldown between repeats is measured in stream time,
the frame's pts, where the Python element uses wall time, so a replayed file fires
the same alerts at the same frames every run.

`alertrecorder` catches the seconds around each alert. It holds a ring of recent
frames by pts and, on the first frame carrying the `alert` blob, opens a clip: a
child graph `appsrc ! <encoder> ! filesink`, parsed from the launch registry and
run on its own thread, fed the ring and then each following frame with the pts
rebased to the clip's first. A further alerted frame pushes the end out by
`seconds-after`. The ring holds a reference-counted handle on each frame's bytes,
so frames crossing the element are not copied, and the child graph is built on the
thread that runs it, since a graph's elements are not `Send` in a
single-threaded build. `trim` is the other half of getting a clip out of a
recording: it keeps a pts range of any stream, rebases it onto the range's start,
and pushes `Eos` at `stop`, so a sink closes its file there rather than at the
source's end.

`embeddingsink` (`embedding-index` feature) stores one sqlite row per embedded
frame, `(source_id, pts, model_name, vector)`, the schema gst-python-ml's
`embedding_index.py` creates and its `search_video` queries. The `embedding` blob
is read in both shapes that exist: a length-prefixed JSON header then the
little-endian `f32` vector, or the bare vector. One index holds one model, so a
second model name is refused rather than mixed into a table a search compares
across.

### Metadata through fan-out and transforms

`FrameMetaSet` holds each `FrameMeta` as an `Arc<dyn FrameMeta>` and is `Clone`,
so a tee clone shares the analytics graph by refcount rather than dropping it: the
graph runner's `PipelinePacket::share` carries `frame.meta.clone()`, landing the same
`AnalyticsMeta` on both branches of a `decode -> tee -> {detect, video}` diamond.
Mutation is copy-on-write via `FrameMeta::clone_box`, the GstMeta `copy_func`
analog: `FrameMetaSet::get_mut` deep-copies a shared entry before the mutable
borrow, so a branch editing its analytics never aliases the sibling. It is still
a ZST no-op when the `metadata` feature is off.

Fan-out shares the same frame, so meta rides for free. A transform that emits a
new frame, videoscale, videoconvert, videocrop or a re-encode, would otherwise
drop it. An element declares `AsyncElement::meta_transform() -> Option<Transform>`
and when it returns `Some(t)` the graph runner clones the input frame's
`FrameMetaSet`, applies `propagate(t)`, and stashes the survivors on the transform
arm's output adapter, which attaches them to any outgoing `DataFrame` whose own
meta is empty. Element-authored meta is never overwritten, and a Drop verdict that
empties the set clears the stash so nothing stale leaks.

`None`, the default, opts out: a pass-through that forwards the same frame already
carries its meta, and an element that produces none wants nothing added. The stash
is recomputed per input frame, so association is exact for a 1-in-1-out transform
and most-recent-input for a pipelined one such as an encoder with lookahead.
`mfencode` leaves it at `None` and matches metadata to its output by PTS
(`PendingInputStamps`), dropping what `Transform::Encode` drops: a hardware MFT can
emit a frame while a later one is fed, and the stash would then repeat that later
frame's captions. `vtencode` completes each frame before it takes the next, so it
declares `Encode`. The
standard elements declare the obvious mapping: videoconvert `Copy`, videoscale
`Scale`, videocrop `Crop`, and the software video encoders (av1enc, vpxenc,
ffmpegenc, mjpegenc) `Encode`. It is still a no-op when the `metadata` feature is
off, since the method and stash are cfg'd out and the baseline build is
byte-identical.

### Metadata on demand

`meta_transform` moves metadata that already exists.
`AsyncElement::meta_requests() -> MetaRequests` is how a consumer says which
metadata it wants to exist in the first place, the GStreamer allocation-query
`add_meta` analog. `MetaRequests` is a fixed-capacity `Copy` set of
`(TypeId, RequestPolicy)` entries, four of them, sorted so equality is
order-independent, carried as a field of `AllocationParams`, so the demand travels
on the allocation cascade that already runs sink to source. A producer reads
`params.meta_requests.wants::<T>()` in `configure_allocation` and can then skip
work nobody reads.

Downstream demand also crosses a fan-in's output boundary, where its pool
parameters deliberately do not, because a compositor writes the frames the demand
describes. An element with no pool requirement of its own still forwards the
demand as `AllocationParams::meta_demand`, which accepts every memory domain and
which the source-side reconciliation skips, so a metadata request can never decide
a producer's memory domain. A request is a hint, never a guarantee, so a consumer
still handles a frame arriving without the meta. With nothing declared the cascade
is byte-identical to before, and without the `metadata` feature `MetaRequests` is
a ZST empty set.

Every request carries a `RequestPolicy`, because two kinds of metadata combine
differently when several consumers read one producer's frames. `AnyConsumer`, the
default from `request::<T>()`, covers metadata whose attachment costs a consumer
that did not ask nothing, so one asking consumer is enough and the demands union:
`AnalyticsMeta`, `CaptionMeta`, `TimecodeMeta`. `EveryConsumer`, from
`request_from_every_consumer::<T>()`, covers metadata whose honouring changes the
buffer, so a consumer that did not ask would misread it, and the demand only
stands where every consumer asked.

Two folds implement this: `join_branches` at a tee, where a branch that proposed
nothing is still a branch that asked for nothing and vetoes, and `carry_upstream`
at each hop, where the producer's frames pass through that element first so a hop
that does not share the request vetoes it exactly as a sibling branch does. The
strictest policy wins when two elements ask for one meta differently. A demand
that dies leaves the cascade as it found it: a proposal carrying neither pool
constraints nor demand collapses back to none.

### PlaneLayout

`PlaneLayout` is the first meta produced on demand and the `GstVideoMeta` analog:
per-plane byte offset and row stride, up to four planes with every derived offset
checked, for a raw frame whose rows are padded. Without it a raw frame is assumed
tightly packed, so a producer whose rows are not, a GPU readback at the API's
256-byte row alignment or a capture driver's `bytesperline`, has to repack them
row by row.

`WgpuCompositor` asks `wants::<PlaneLayout>()` when the cascade configures its
output: when a consumer downstream requested one it hands over the canvas as the
GPU wrote it and declares the pitch, and the per-frame repack disappears.
`V4l2Src` and `PipeWireVideoSrc` ask the same question of the same cascade. They
hand over the driver's or daemon's mapped buffer at its `bytesperline`, deriving
each later plane's stride from plane 0's, the same pitch for NV12's interleaved
chroma and half of it for I420's.

A `WgpuBuffer` frame carries the layout on its `OwnedWgpuBuffer` rather than as
meta, which is why `PlaneLayout` sits outside the `metadata` gate. `DmaBufToWgpu`
stamps the imported dma-buf's plane layout there, `wgpudownload` reads the rows
where they lie and packs them tight for a system-memory consumer, and
`wgputodmabuf` exports them as they are.

A frame in a dma-buf carries the layout whether or not anyone asked, since its
rows sit at the producer's pitch either way and a consumer that maps the buffer
has no other way to find them. `VideoConvert` is that consumer: it requests the
layout and reads a packed RGBA or BGRA input's rows where they lie, and a padded
planar input it packs out first, which is correct and costs what the producer
skipped.

It is the `EveryConsumer` request the policy above exists for. `VideoConvert` asks
with `request_from_every_consumer`, so any consumer or hop that would take the
padded rows for tightly packed ones vetoes the padding and the producer repacks as
it always did. The meta is dropped by every `meta_transform`, since an element
only declares one when it writes a new buffer, and a tee's clone shares the
described buffer and keeps it.

### OrientationMeta

`OrientationMeta` is one member of `Orientation`, the dihedral group of the square
(four rotations, four mirrors, with `compose`, `inverse` and `swaps_dims`), saying
how the buffer as stored has to be turned to be shown the right way up. It exists
so a rotation upstream of a display sink that can turn a picture for free does not
have to remap every pixel. The turn is relative to the buffer, so a consumer
working in display coordinates applies it itself. It survives a scale or a colour
convert (`Propagation::Keep`) and dies under a crop, whose rectangle is chosen in
the coordinates the turn has not been applied to yet.

A sink that can apply it names the orientations it applies with
`AsyncElement::absorbed_orientations`, an `OrientationSet`, and each runner's sink
arm sends `Reconfigure::AbsorbOrientation` with that set up the sink's input link,
skipping a set with no turn besides `Identity`, while the arms are still being wired, before any frame is pulled. The
advertisement travels the reverse channel the same way a keyframe request does,
but the relay decision is per variant (`ReconfigureAnswered`): a transform relays
it toward the source unless `handles_orientation` says it answers the signal
itself. `VideoFlip` answers it, being the element the advertisement is aimed at,
and `VideoCrop` answers it to stop it, since a crop rectangle means something else
once the picture is turned. Relaying costs one push per hop, so a transform
between the flip and the sink delays the switch by the frames already in flight.
Nothing is lost, they arrive rotated.

`VideoFlip` sees the advertisement as `PushOutcome::Reconfigure` from its own
push. It keeps the set and switches to the descriptor only while the set contains
its method, checked per frame since `method` can change at runtime, so a method
outside the set is still remapped. The pre-send check holds that packet back rather than enqueuing it, so the
flip re-announces the output caps, now the input's with no dimension swap, and
sends the packet again as a descriptor: the buffer goes through in the same memory
domain with `OrientationMeta` attached, composed with any turn already on the
input. Negotiation still solves for the swapped shape, which the runtime
`CapsChanged` corrects on the mid-stream re-solve path.

Two rules follow from the hold-back. A `Reconfigure::AbsorbOrientation` only ever
surfaces from the pre-send check, since a post-send one is held for the next push
or the producer would resend a packet that already crossed, and an `Eos` is never
held back at all, since nothing sends one twice.

`WaylandSink` absorbs every turn. It maps the descriptor to a
`wl_surface::set_buffer_transform` argument, re-issued only when the turn changes,
and swaps the window's size hint for a turn that transposes the picture, with the
buffer and its damage staying in buffer coordinates. The argument is the inverse
of the descriptor, because `set_buffer_transform` names the transform already
applied to the buffer and the compositor applies its inverse.

`KmsSink` absorbs through the `rotation` property of the plane showing the
picture, and `CudaKmsSink` through the primary plane's, reading the value names
and their bits from the plane and passing the descriptor as is, since the plane
applies its rotation directly. They advertise the turns the plane can show, so a
plane with only rotate-0 and rotate-180 absorbs the half turn and leaves quarter
turns to the flip. `KmsSink` sets the value in the frame's atomic commit, with the
plane's on-screen size swapped for a quarter turn, and gives the composition
plane the same value. `CudaKmsSink` turns the CRTC off and back on around a
change so `set_crtc` sizes the plane for the new turn. `D3D11Sink` absorbs every turn through
`VideoProcessorSetStreamRotation` and `VideoProcessorSetStreamMirror`, and resizes
the swapchain and window for a turn that transposes the picture. Its processor
caps are only known at the first frame, so a processor without rotation or mirror
support fails that frame.

### CropMeta

`CropMeta` carries a `CropRectangle` (left, top, width, height in the stored
picture's pixels), the part of the buffer meant to be shown. The MP4 demuxers
attach it to every access unit of a track whose sample entry has a `clap` box,
computed as ffmpeg's `mov_read_clap` does against the entry's own size (a
malformed box is ignored with a warning). `Mp4Src` attaches it to its
frames from the same parse of the first track. Decoders and the re-framing
parsers (NAL, AV1, start-code) carry it to the decoded picture. `videocrop` with
no inset set cuts the frame to it, rounding the origin and size down to whole
chroma samples as ffmpeg's `crop` filter does. Every decode chain the parser or a
playbin hook builds from a probed stream adds that bare `videocrop` after the
decoder when the stream reports a clean aperture: `PrimaryStream`,
`UriFanoutPort` and `UriSource` each carry `has_clean_aperture`, and a fan-out
port goes through `Registry::decodebin_port`. Without the `metadata` feature the
probes clear the flag and log a warning. `Registry::build_uridecodebin` /
`build_source_decodebin`, `gapless_playbin` and a single-stream `fallbacksrc`
add the same crop from `UriSource.has_clean_aperture`. It survives a
colour convert and an encode, and is dropped by a scale or a crop, which move the
pixels it counts in.

## The analytics overlay

The visible end of the detector chain reads the `AnalyticsMeta` carried onto the
display frame through the fan-out path and draws it, so
`decode -> tee -> {detect, video} -> overlay -> display` works.

There are four shapes in one shared palette: a detection box as a solid outline
in its class colour, an instance segmentation as a translucent fill of its mask
under `mask-alpha`, a region of interest as a dashed rectangle, and a pose as its
box plus a black or white dot on each keypoint. A 17-keypoint pose is COCO's
layout, so its keypoints are also joined along COCO's 19 limbs in the box colour.
A keypoint scored under `keypoint-threshold` (0.25, the Ultralytics plotting
default) and every limb touching it are left out. A mask spans
exactly its instance's box at the model's own grid resolution, which is the whole
placement rule either backend needs, and an ROI takes the palette slot of the
segmentation that `Contains` it, so a mask and its tight box read as one instance
rather than two findings. An `OrientedDetection` is outlined along its four
turned edges, its width and height scaled by the frame before the turn, as
`videotensorpreproc` reads it.

Two backends. The CPU `g2g-plugins::analyticsoverlay::AnalyticsOverlay`
(`analytics` feature) paints onto RGBA8 with the compositor's integer source-over
blend, the `no_std` baseline. On NV12 it paints the shapes onto a transparent
RGBA layer and blends that into the luma plane per pixel and into the chroma
plane per 2x2 block. The GPU `vellooverlay::VelloAnalyticsOverlay`
(`vello-overlay` feature) strokes antialiased boxes and scales each mask on as an
alpha image fill over a full-frame image with the Vello GPU 2D renderer, emitting
the result in the `MemoryDomain::WgpuTexture` domain.

Both backends draw the same caption above a detection box when `show-label`,
`show-track` or `show-score` is set: the class name from the meta's name table,
`ID:n` and the two-decimal confidence, in a bar of the box colour with black or
white text. Text in a `RecognizedText` node that the box `Contains` leads the
caption, and shows even with all three off. Each `Classification` that
`Classifies` the box follows the box's own class, as its class name and
confidence under the same three flags. A turned box takes its caption above
its upright bounds. Non-empty `RecognizedText` that no box `Contains` captions
the frame at its top left, ahead of any frame classification, also with the flags
off, in the bar colour of the first frame classification or palette slot 0. The CPU backend draws the 8x8 bitmap font. The Vello backend shapes
the text with cosmic-text from the system fonts, which is why `vello-overlay`
pulls in `text-shaping`, and draws the glyph outlines as Vello glyph runs.

`objectdetectionoverlay` draws the same detections with gst's look and properties,
for a `gst-launch` line that names it: boxes in `object-detection-outline-color`,
outlined or filled, `class (c=0.92)` above the box and `Track: n` in it. It shares
the shape collection, palette and `paint::Canvas` drawing of `analyticsoverlay`,
which has the masks, regions, poses and trails. It is a `DrawnOverlay`, so it takes
RGBA, BGRA and NV12, and a sink can blend the drawing. The boxes stay on the frames
without an `AnalyticsMeta` for `expire-overlay` nanoseconds, until a seek.

The domain of the Vello backend, an `OwnedWgpuTexture` whose `wgpu::Texture` lives in a
`WgpuKeepAlive` owner since `g2g-core` never links wgpu, is the render-side analog
of the decode-side CUDA and D3D11 texture domains: the rendered frame stays on the
GPU with no readback, so a GPU sink presents it directly.

## Barcodes

`zxing` (feature `zxing`) posts `BusMessage::Barcode` for a barcode it reads in a
frame, and passes the frame on. The reader is the pure-Rust `rxing` crate. Type
names, properties and values are gst's. As in gst, one frame posts one barcode at
most. `attach-frame=true` adds a copy of the picture with its caps, and `try-rotate`
also reads the picture turned by 90 degrees. It reads the luma plane of YUV, and RGB
is converted to luma first.

## The GPU sink

`g2g-plugins::wgpusink::WgpuSink` (`wgpu-sink`) is that consumer. It presents a
`WgpuTexture` frame by sampling it in a small fullscreen blit pass onto its
target, an owned offscreen texture for render-to-texture and screenshots, or a
caller-built `wgpu::Surface` for an on-screen window, again with no readback.

Because a wgpu texture is bound to its device, the overlay and the sink share one
device through a cloneable `gpu::GpuContext`, the overlay's `with_context` and the
sink's constructors, and the producer's texture is recovered by the sink through
the shared `gpu::WgpuTextureKeepAlive` type. This closes the analytics path end to
end: `decode -> tee -> {detect, video} -> overlay -> WgpuSink`, detections
rendered on the GPU reaching the display with no system-memory round-trip.

A CUDA-decoded frame takes the same path with no download:
`nvdec -> inference -> CudaToWgpu -> WgpuColorConvert -> VelloAnalyticsOverlay ->
WgpuSink`. `CudaToWgpu` keeps the frame's metadata, so the detections an
inference element attached in CUDA memory survive the bridge.
`wgpucolorconvert::WgpuColorConvert` (`wgpu-sink`) renders the NV12 texture into
an `Rgba8Unorm` texture with the sink's YCbCr -> RGB shaders, at the output caps'
size (nearest-neighbour, as the sink scales), and the overlay
registers an RGBA texture input with Vello as the frame image, which Vello copies
into its image atlas on the GPU. Both elements adopt the device the incoming
texture lives on, so the whole chain runs on the CUDA bridge's interop device and
the sink presents on that device too.

Window and event-loop ownership stay with the application, since wgpu surfaces are
built from a window handle and must drive the app's event loop, so the sink
presents to a surface the app supplies rather than opening its own window. The app
also owns the resize event and forwards it as `WgpuSink::resize(width, height)`,
which reconfigures the swapchain or reallocates the offscreen texture at the new
size. The frame's negotiated geometry is untouched and the blit just scales it to
whatever the target now is.

### Window input

On Linux, `WgpuPresentSink::input_events()` returns a receiver of
`windowinput::WindowInput` from the window the sink opens: keyboard focus, keys
as evdev codes, pointer positions, the left, right and middle buttons, and wheel
steps. A pointer position is in picture pixels, mapped back through the
letterbox, and a point over the bars around the picture is not sent. Wheel steps
are 120 per notch, and a positive `dy` scrolls up, the sign of Linux
`REL_WHEEL`. A compositor that sends neither high-resolution nor discrete steps
is read at 10 pixels per notch. Held keys are sent once, with no repeat. The GL
sinks share the window code but offer no receiver.

### Bring your own device

The same `GpuContext` sharing extends one step further out, to an embedding
application that already owns a `wgpu::Device`, a game engine, a Bevy or Tauri
app, or an editor's renderer. `GpuContext::from_wgpu(instance, adapter, device,
queue)` wraps the embedder's device instead of opening one, so every GPU element
produces textures on that device.

A decoded frame's `MemoryDomain::WgpuTexture` is then a first-class object in the
embedder's own render graph, recovered with `gpu::texture_of` and bindable
directly, sampled onto a 3D surface or composited in the UI, with no second
device, no surface hand-off and no copy, the opposite of `for_surface` where g2g
opens the device. This is the integration path for the lightweight-app and engine
use case where the application drives rendering and g2g is just the pipeline that
hands it textures, validated on the RTX 3060 where a texture produced through a
`from_wgpu` context reads back correctly on the embedder's own device handles. The
frame still flows to the app through any sink, including the `appsink` pull
channel, which carries a GPU-domain `Frame` unchanged.

The `bevy-g2g` crate's `VideoPlayerPlugins` uses a device opened by
`g2g-player` for Vulkan Video decode. It gives the same device to Bevy via
`RenderCreation::Manual`. The render-world system draws the decoded texture
into the screen image bound to `VideoScreen` meshes. If opening the decode
device fails, Bevy opens its own device and the player uploads CPU-decoded
frames. [Bevy playback](../bevy-g2g/README.md#video-playback---features-decode-videoplayerplugins)

`examples/g2g-egui-video` goes the other way round. g2g opens the device with
`GpuContext::headless` and eframe renders on it through egui-wgpu's
`WgpuSetup::Existing`, because egui-wgpu's `RenderState` exposes no
`wgpu::Instance` for `from_wgpu`. The app keeps the newest frame the appsink
pull channel delivers and re-points one egui texture id at it with
`update_egui_texture_from_wgpu_texture`, again through an sRGB view. A
`clocksync` before the appsink paces the pipeline to the stream's timestamps.

GTK4 takes no wgpu device, so `examples/g2g-gtk4-video` hands frames over as
`GdkTexture`s instead. A `MemoryDomain::DmaBuf` frame becomes a
`GdkDmabufTexture` whose release function drops the frame, which keeps the fd
open for as long as GTK holds the texture. A system-memory frame is copied into
a `GdkMemoryTexture`. The format and size come from `AppSinkPull::caps`.

### Presenting on the producer's device

A GPU decoder cannot be handed a device: Vulkan Video decode needs queues and
extensions wgpu never asks for, so `VulkanVideoDec` opens its own, and its
textures bind to no other. A launch line has no application to pass a
`GpuContext` between the two, so the decoder publishes its own
(`gpu::publish_producer_context`, only when the device's swapchain extension is
enabled) and a windowed sink builds its surface on that instance and presents from
that device (`gpu::present_on_producer_device`, shared by every wgpu display
sink), falling back to opening its own device when nothing published or the
published one cannot drive this display.

The decode device is opened once per codec and kept across the repeated
`configure_pipeline` a launch line does, since a second device would leave the
sink presenting from one nothing produces on. So `filesrc ! decodebin ! wgpusink`
decodes on the GPU and presents the frame where it already lies, with no
application code.
