# Deployment targets

See the [portability walkthrough](../PORTABILITY.md) for a shared pipeline and
the evidence on each target.

## Portability: one pipeline, five targets

`g2g-core` is pure Rust, `no_std` with `alloc` optional, and sans-IO. The
graph, the element traits, `Caps` negotiation, and the runner are the same on
every target. Only the executor and the hardware elements change.

| Target | What runs | How |
| :--- | :--- | :--- |
| **MCU** | a heap-free static pipeline on bare-metal Cortex-M or RISC-V | no allocator linked, proven panic-free, KB-scale footprint budget. `g2g-mcu` supplies the peripheral elements. See [Embedded](#embedded-heap-free-pipelines-on-a-bare-metal-mcu). |
| **RTOS** | the same static pipeline under an RTOS task | bit-exact under bare-metal, Embassy, FreeRTOS, and Zephyr. `embassy-sync` stack channels via the `embassy` / `embassy-link` features. |
| **CPU** | the full media and protocol stack | Tokio, multi-thread on servers or current-thread on edge. |
| **GPU** | zero-copy hardware pipelines | frames stay in Vulkan / CUDA / wgpu / DMABUF domains. Apps can share their own wgpu device with `GpuContext::from_wgpu` or render on a device opened by g2g, as the Bevy playback and egui examples do. Bevy also demonstrates [remote rendering](guide.md#61-remote-rendering-with-bevy) with GPU-resident H.264 encoding on supported NVIDIA devices. `examples/g2g-gtk4-video` hands DMABUF frames to GTK4 as textures. |
| **WASM** | the same graph in the browser | `wasm32`, single-threaded, optionally in a Worker presenting to an `OffscreenCanvas`. WebCodecs H.264 / H.265 decode, WebGPU present, in-browser or server-offloaded ML. |

[PORTABILITY.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/PORTABILITY.md) runs one detection-overlay pipeline, with its
processing stages defined once in `overlay_stages()`, on the native runner and
in the browser, and records the evidence for each target: Cortex-M footprint,
Embassy smoke, CPU render, GPU-resident wgpu, in-browser canvas.

OS-, GPU-, and device-coupled elements (camera, display, NVDEC / VA-API /
Vulkan Video, VideoToolbox, MediaCodec, ML device EPs) are **experimental**.
They compile and some have host tests, but their runtime is not a CI promise.
`g2g-inspect` prints `Stability      experimental` on those factories. See
[STABILITY.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/STABILITY.md).

### QNX

QNX is the POSIX microkernel used as the reference platform for ISO 26262 and
IEC 62304 certification. It runs on application processors, so it takes the
`std` path, not the MCU one. The current state is a compile-checked spike with
no QNX SDP (`cargo +nightly -Zbuild-std`): `g2g-core` (the no-alloc subset and
the full `alloc` + `runtime` layer), `g2g-mcu`, and the `g2g-plugins` `no_std`
baseline build for `aarch64-unknown-nto-qnx800` and `x86_64-pc-nto-qnx800`
with no code changes. Every OS element is gated on a specific `target_os`,
never `cfg(unix)`, so the Linux hardware paths stay out of the `nto` build.
The roadmap for `std` transports and a QNX Screen sink is in
[PORTABILITY.md](https://github.com/Glass2GlassHQ/glass2glass/blob/master/PORTABILITY.md#spike-qnx-safety-certified-rtos).

## Embedded: heap-free pipelines on a bare-metal MCU

The MCU build is the same graph with a hard guarantee: `alloc` is an optional
feature and the default build links no allocator. That fits safety-critical,
no-heap targets (MISRA, certification processes).

- **Static element model.** A heap-free pipeline is a compile-time-static
  graph of concrete typed elements (`g2g_core::staticelem`: `StaticSource` /
  `StaticTransform` / `StaticSink` with `async fn` in trait, const-arity
  runners, a `Chain` combinator). Every stage's future is unboxed, with no
  `dyn`, no `Box`, and no allocation. Buffers are lent zero-copy from a
  const-generic `StaticLendRing` sized at compile time. The dynamic runner
  keeps the same steady-state contract on the host: `run_graph` processes 100k
  frames without a per-frame heap allocation (counting-allocator test).
- **CI-checked guarantees.** The linked archive carries zero allocator
  symbols and zero panic symbols (`tools/noalloc-check.sh`). A gc-sectioned
  ELF is measured for ROM, static RAM, and worst-case stack against a budget
  (`tools/footprint-report.sh`). The pipeline then runs on emulated Cortex-M
  (`tools/qemu-check.sh`) with a per-frame timing and jitter report under
  deterministic QEMU `-icount` (`tools/timing-report.sh`). App code on this
  surface needs no `unsafe`.
- **One graph, four executors.** The same static pipeline runs bit-exact under
  a bare poll loop, Embassy, FreeRTOS (C-ABI staticlib), and Zephyr (a module
  the app lists in its west manifest).
- **C integration in both directions.** A C or RTOS app links the pipeline as
  a static library and calls in. Or existing C drivers are the peripheral:
  `g2g-mcu::cffi`'s `CFrameGrabber` / `CPacketSender` wrap C capture and send
  function pointers, and `step_source_sink` returns to the superloop after
  each frame. Proven from a real C caller in `examples/g2g-cffi`, heap-free
  and panic-free.
- **`g2g-mcu` peripheral elements.** Written against `embedded-hal` traits
  rather than chip registers, so the driver logic is host-tested with mock
  peripherals and a board port is the vendor HAL's trait impls:
  `SpiDisplaySink` (ST7789 / ILI9341, whole-frame or banded for panels too
  large to ring-buffer), `GrabberSrc` (DCMI/CSI camera), `PcmSink` (I2S/SAI),
  fixed-point G.711 and IMA ADPCM codecs (bit-exact vs ffmpeg), the
  `HwJpegDec` / `HwH264Enc` hardware codec seams, `YuyvToI420`, and `RtpSink`.
- **Interrupt/DMA capture.** `SpscFrameRing` is a lock-free, heap-free
  single-producer/single-consumer FIFO that a DMA-completion ISR fills while
  the pipeline drains it (`SpscCaptureSrc`, sleeping on `wfi` between frames).
  A full ring drops and counts, never stalls the interrupt. Atomic load/store
  only, so it works on cores without CAS (`thumbv6m`).
- **Fault recovery.** `g2g_core::supervise` turns a peripheral fault into a
  bounded action: a `FaultPolicy` picks retry, skip, reset, or escalate, a
  `Recover` seam re-initializes the stage, and a `Watchdog` is petted only on
  real forward progress, so an escalated pipeline lets the hardware watchdog
  reset the chip. A `SupervisorReport` accounts every fault for the safety
  case.
- **RTP ingress and jitter buffer.** `RtpSrc` parses RTP with the
  bounds-checked header parser shared with the std depayloader, a heap-free
  `JitterBuffer<N, BYTES>` reorders by sequence number and counts reorder /
  duplicate / late / loss, and `G711Dec` decodes.
- **I2C sensors and UART.** `Sht3xSrc` is an SHT3x temperature/humidity
  driver over `embedded-hal` I2C (single-shot command, CRC-8 checked against
  the datasheet vector, fixed-point conversion). `UartSink` / `UartSrc` carry
  byte streams over serial.
- **Safety case.** [`docs/safety/`](https://github.com/Glass2GlassHQ/glass2glass/tree/master/docs/safety) holds a requirements
  traceability matrix (15 requirements, each linked to the proof script, test,
  or CI job that verifies it) and a safety manual (conditions of use,
  assumptions, the `unsafe` inventory). `tools/traceability-check.sh` fails CI
  if cited evidence goes missing. `tools/qualification-kit.sh` runs the whole
  proof set into one report. Pre-1.0 and emulated, so this is a down payment
  on a functional-safety case, not a certificate.
- **ARM, RISC-V and Xtensa.** The no-alloc core and `g2g-mcu` build unchanged for
  `riscv32imafc` (ESP32-P4 class). The symbol proofs and the footprint report
  run on both `thumbv7em` and RISC-V, and the heap-free, panic-free proof also
  runs on the ESP32-S3 (Xtensa). `examples/g2g-esp32s3` runs those graphs on a
  XIAO ESP32S3 Sense with checksums matching the host.
  `examples/g2g-stm32mp2-m0plus` runs the heap-free display pipeline on the
  STM32MP257's Cortex-M0+ (`thumbv6m`), loaded from Linux on the same chip.
  [MCU_BOARDS.md](../MCU_BOARDS.md) lists each board g2g has run on and what it
  could do next. The `alloc` core builds for targets without 64-bit atomics.
- **TinyML inference.** `TensorInference` runs a model on each `Caps::Tensor`
  frame through a `TensorModel` backend seam, output into a static ring slot.
  A C runtime links in through `CTensorModel`. On the ESP32-S3 that is TFLite
  Micro with Espressif's ESP-NN kernels, built outside ESP-IDF. `MicroFrontend`
  (the TFLite Micro audio frontend, bit-exact with TensorFlow's),
  `LogMelSpectrogram`, `ImageResize` and `Int8Quantize` are the heap-free audio
  and vision front ends. A keyword graph (spoken clip -> `MicroFrontend` -> int8
  features) gives the same features on the host and on emulated Cortex-M4. On a
  XIAO ESP32S3 Sense the micro_speech model detects spoken yes and no live from
  the microphone, and person_detect runs on the OV3660 camera while the frames
  stream over WiFi as RFC 4175 RTP to a host window.
- **Reference deterministic-audio graph.** `capture -> convert -> resample ->
  mix -> encode -> RTP` as one static heap-free pipeline, fully fixed-point,
  so its RTP wire bytes are bit-exact on every target. Pinned by a host test
  against an independent float reference and re-verified on all four
  executors.

The capture, fault-recovery, RTP ingress, and sensor pipelines each run on
emulated Cortex-M in CI, checked bit-exact against a synchronous or in-order
reference.

**`g2g-mcugen`, the host graph compiler.** A declarative graph document
compiles to the monomorphized static pipeline, with every ring sized from the
graph's frame geometry and the total ring memory reported. It covers an audio
catalog and a video / display one:

```yaml
# camera -> SPI panel, one static pipeline. `g2g-mcugen display.yaml -o graph.rs`
name: display
frame_ns: 33333333   # ~30 fps
frames: 64
nodes:
  - { id: cam,  element: grabbersrc,     props: { width-px: 4, height-px: 4, format: rgba8888 } }
  - { id: disp, element: spidisplaysink, props: { driver: st7789, width-px: 4, height-px: 4 } }
edges:
  - { from: cam, to: disp }
```

A mis-wired graph (an encoder fed the wrong sample width, a mixer whose inputs
disagree, a display fed the wrong pixel format) is rejected before any Rust is
emitted. The generated pipeline reproduces the hand-written reference's wire
output byte-for-byte, checked in CI for both catalogs by
`tools/mcugen-check.sh`.

## The four pillars

1. **Async execution.** Every element is a cooperative `Future`. The
   framework is runtime-agnostic: Tokio on servers, Embassy on RTOS,
   `wasm-bindgen-futures` in the browser.
2. **Hardware-first, zero-copy.** Buffers live in DMABUF / Vulkan / CUDA /
   D3D11 / WebGPU memory domains. Negotiation settles a zero-copy path per
   link where one exists and auto-plugs a converter where none does, so every
   remaining copy is explicit (`g2g-launch -v` shows each link's domain).
3. **`no_std`, `alloc`-optional, sans-IO core.** The same pipeline shape runs
   on a bare-metal Cortex-M with no heap, an RTOS (Embassy / FreeRTOS /
   Zephyr), a multi-threaded server, a GPU-resident pipeline, or `wasm32`
   (see [Portability](#portability-one-pipeline-five-targets)).
4. **First-class ML.** Tensor allocation, reshaping, and pipeline batching are
   part of graph orchestration.
