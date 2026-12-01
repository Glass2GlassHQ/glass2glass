# Embedded and heap-free targets

The `alloc`-optional core, the static element model, the MCU peripheral and
codec elements, the RTOS executors, and the proofs that hold all of it to a
measured footprint. Part of the design in [README.md](README.md).

## The heap-free (`alloc`-optional) core

For the safety and no-heap MCU market that forbids a heap outright, `alloc` is
an optional cargo feature. `g2g-core` built `--no-default-features` links no
allocator and carries only the data-plane subset: `Frame`, the `Caps` enum with
`intersect` / `fixate` including `Caps::Tensor` (`TensorShape` is a fixed-rank
inline array of at most `MAX_TENSOR_RANK` dims, so the ML caps kind is heap-free
and `Copy` like the media kinds), `MemoryDomain::System` lending a
`StaticLendRing` slot zero-copy, and the pure clock, time, error, and state
modules. The dynamic layer, the negotiation solver, `parse_launch`, the `dyn`
element traits, and the tooling sit behind `alloc`, which `std` / `runtime` /
`metadata` imply, so host consumers are unaffected.

A heap-free pipeline is a compile-time-static graph of concrete elements using
the static element model (`g2g_core::staticelem`: `StaticSource` /
`StaticTransform` / `StaticSink` with `async fn` in trait, so each stage's future
is unboxed, plus const-arity runners and a `Chain` combinator). It is the generic
twin of the object-safe `AsyncElement`, which boxes a future per frame.
Application code on this surface needs no `unsafe`: `StaticLendRing::new` is
`const`, so the ring lives in a `static` and `GrabberSrc`'s safe constructor
makes the zero-copy lend sound by construction, and the single-poll executor is
the safe `drive_ready`. A test builds a full pipeline under
`#![forbid(unsafe_code)]`.

## Heap-free proofs and footprint

The guarantee is machine-checked. `examples/g2g-noalloc` links a full
source -> transform -> sink pipeline for `thumbv7em-none-eabihf` with no
`#[global_allocator]` and no `alloc` crate dependency, so any heap use fails the
build, `tools/noalloc-check.sh` asserts the archive references zero allocator
symbols, and a counting-allocator test (`m616_no_steady_state_alloc`) confirms the
runner allocates nothing over 100k frames at runtime.

The same archive is panic-free: every reachable path avoids unwrap, slice-index,
and overflow panics, and the single-poll executor lets the optimizer discharge
the compiler's resumed-after-completion guard, so the archive contains zero
`core::panicking` symbols and the mandatory `#[panic_handler]` is provably dead
code. The check script asserts that, then runs the pipeline on the host through a
C harness, so the symbol proofs describe code that executes.

Footprint is reported and budget-enforced at build time
(`tools/footprint-report.sh` + `footprint.py`), computed from the disassembly
call graph rather than estimated. The gc-sectioned ELF of the
source-transform-sink pipeline measures about 4 KB ROM, 0 bytes static RAM, and
about 1.25 KB worst-case stack, dominated by the entry frame holding the capture
ring plus the monomorphized pipeline state machine. The same pipeline, shared as
the `noalloc-pipeline` rlib, executes on the Cortex-M ISA: `examples/g2g-qemu`
boots it on QEMU's MPS2-AN386 Cortex-M4 and verifies the checksum on-target
(`tools/qemu-check.sh`, in CI), with the conformance row marked as emulated.

## MCU peripheral elements

`g2g-mcu` (`no_std`, no `alloc`) holds heap-free `staticelem` elements written
against portable trait seams rather than chip registers, so the driver logic is
host-tested against the datasheet with mock peripherals and a board port is only
the vendor HAL's trait impls.

- `SpiDisplaySink` (ST7789 / ILI9341 over `embedded-hal` `SpiDevice` plus a D/C
  pin): DCS command sequences, window addressing, streaming RGBA to RGB565
  through a fixed stack chunk.
- The `FrameGrabber` camera seam and `GrabberSrc`, the DCMI/CSI shape: capture
  into a lent `StaticLendRing` slot, published downstream zero-copy with
  sequence and PTS. PTS is the capture time a grabber reports through
  `capture_timed`, or sequence × the nominal frame interval for a grabber with
  no clock. Safe over a `'static` ring, `unsafe` over a borrowed one.
- The `PcmWriter` audio seam and `PcmSink`, the I2S/SAI shape: S16LE interleaved
  decode through a fixed chunk.
- `Sht3xSrc` reads a Sensirion SHT3x temperature and humidity sensor over the
  `embedded-hal` `I2c` seam: the datasheet single-shot command, both CRC-8 check
  bytes validated (polynomial `0x31`, the datasheet `0xBEEF -> 0x92` vector as a
  test), and the datasheet transfer functions `i64`-widened so the fixed-point
  multiply cannot overflow. A CRC mismatch is a bus-integrity fault, not data.
- `g2g-mcu::uart` adds local `SerialTx` / `SerialRx` seams, embedded-hal 1.0
  keeping blocking serial in `embedded-io`, plus `UartSink` (frame payload as a
  byte-stream egress) and `UartSrc` (fixed-size frame ingress).

The camera and display elements are the proof pipeline's source and sink, so
every guarantee above covers real peripheral elements: 4286 B ROM, 0 B static
RAM, 1508 B worst-case stack. Its transform link negotiates `Caps::Tensor` and
validates each frame against it, so the tensor caps kind is covered by the same
proofs. A `Sht3xSrc -> UartSink` pipeline streaming a datasheet reading out a
mock UART is proven on the Cortex-M ISA (`examples/g2g-qemu`'s `sensor` bin,
`g2g-sensor: uart-bytes=32 OK`).

## MCU codecs and the reference audio chain

The MCU-fit codecs are G.711 (mu-law / A-law), pure-integer `const fn`
conversions validated bit-exact against ffmpeg over the entire domain (every
encoder input, every decoder code), and IMA ADPCM (the WAV / DVI4 block layout,
validated bit-exact against ffmpeg in encode, decode, and cross-decode). Both
carry persisted `Oracle` evidence and are wrapped as `G711Enc` / `G711Dec` /
`AdpcmEnc` / `AdpcmDec`, payload-producing static transforms that lend output
frames from a `StaticLendRing` through one shared helper.

The reference audio chain resamples with a fixed-point polyphase resampler over
the {8, 16, 48} kHz set: generated Q14 Blackman-sinc tables with exactly-unity
phase sums so DC gain is exact, and streaming state that makes chunking
byte-invisible. Validated analytically at about 86 dB tone SNR and about 120 dB
alias rejection.

The mix stage uses the const-arity multi-input surface, the `StaticFanIn2` trait
plus the `run_sources_fanin_sink` runner (lockstep pull, EOS when either source
ends, monomorphized like the linear runners). `g2g-mcu`'s `Mixer` implements it
with saturating Q15 gains per input via `const fn mix_q15`, an i64 accumulator
because two full-scale-negative products overflow i32, unequal payloads rejected
rather than truncated, and input `a` as the timing master.

Egress uses the RFC 3550 fixed header defined once for the whole workspace
(`g2g_core::rtp::RtpHeader`, a heap-free `const fn` shared across `rtppay` and
the ST 2110 cores). `g2g-mcu`'s `RtpSink` emits one RTP packet per frame through
the `PacketSender` seam, a header plus payload scatter-gather datagram in the
lwIP / Zephyr-sendmsg shape, mapping PTS to timestamp via `MediaClock` and
rejecting over-MTU payloads rather than fragmenting. It is validated against
ffmpeg as the receiving RTP peer byte-for-byte in the CI conformance job.

## The flagship graph and `g2g-mcugen`

The flagship demo graph is `capture -> convert -> resample -> mix -> encode ->
RTP` as one static pipeline (`noalloc-pipeline::audio`). `SourceChain` /
`SinkChain` fuse transforms into the fan-in runner's source and sink slots, the
static bin analog, and `PcmConvert` narrows left-justified 24-in-32 I2S capture
slots to S16. It is host-validated against an independent float reference,
checksum-pinned, and re-verified bit-exactly on QEMU Cortex-M4 and Cortex-M3
under all four executors (bare, Embassy, FreeRTOS, Zephyr), with a footprint
budget row of 10572 B ROM, 0 B static RAM, 6504 B worst-case stack.

The host graph compiler `g2g-mcugen` emits the same graph from a declarative
YAML/JSON document, monomorphized, with every ring sized from the graph's frame
geometry plus a ring-memory budget report. The generated flagship graph
reproduces the hand-written reference's RTP wire byte-for-byte
(`examples/mcugen-graphs`, checked in CI against `AUDIO_EXPECTED_CHECKSUM`).

The compiler is not audio-specific. Frame geometry is a sum of audio (rate,
width, channels) and raster (pixels, bpp), the sink seam varies per sink kind (an
RTP `PacketSender`, or an SPI bus plus D/C pin plus delay bound on
`embedded-hal`), and a second catalog compiles a `camera -> SPI display` graph
(`g2g-mcugen/examples/display.yaml`) whose generated pipeline reproduces the
hand-written display reference's panel wire byte-for-byte (`EXPECTED_CHECKSUM`,
the reference's byte no-op transform making camera-to-display equivalent). A
timing and jitter row is measured under QEMU icount, deterministic virtual time
where two boots must report identically: steady-state worst case about 764 us of
a 10 ms frame with about 360 ns jitter, budget-enforced in CI like the memory
numbers.

## Hardware codec peripherals

`JpegDecoder` is the hardware-decoder seam, the STM32H7-shaped whole-bitstream
contract, and `HwJpegDec` validates JFIF framing before the peripheral,
cross-checks the emitted byte count against the header-derived MCU tiling with
checked math, and surfaces a self-contradicting peripheral as a fault.
`g2g-mcu::hwh264` is the encode twin: the `H264Encoder` contract (one raw I420
frame in, one Annex-B access unit out, byte count plus keyframe flag reported)
and `HwH264Enc`, which validates 4:2:0 geometry with checked sizing,
cross-checks the reported byte count, and surfaces a faulting peripheral. Both
are datasheet-tested on mocks. The `CH264Encoder` C bridge lets the vendor's
hardware encoder driver be the peripheral, alongside `CFrameGrabber` /
`CPacketSender`, host-tested through a mock and a real `extern "C"` callback,
byte-identical.

A DCMI/DVP camera emits packed YUYV 4:2:2 while `HwH264Enc` wants planar I420,
so `g2g-mcu::videoconvert::YuyvToI420` is the heap-free `StaticTransform` for
that conversion, the MCU twin of the `alloc`-based host `VideoConvert`,
converting in place through a ring slot with checked geometry. An integration
test drives `camera -> YuyvToI420 -> HwH264Enc -> RtpSink` as one static pipeline
and traces a camera-stamped byte to the RTP payload.

## TinyML inference

`g2g-mcu::inference::TensorInference` is the heap-free inference
`StaticTransform`, the ML twin of `HwJpegDec`. The backend sits behind the
`TensorModel` seam: it reports its input and output `TensorFormat` (dtype,
shape and layout, the three fields of `Caps::Tensor`) and runs one forward pass
from an input byte slice into an output byte slice. `run` is async so an NPU
backend can await its completion interrupt. The element rejects a frame whose
payload is not exactly the input tensor's byte length before the backend sees
it, and writes the output into a lent `StaticLendRing` slot, so the output
buffer is static memory sized by the ring's const generics. A backend that needs
a tensor arena, such as a C-bridged LiteRT for Microcontrollers interpreter,
holds it itself, since a compiled backend keeps its intermediates on the stack
and has no arena. `input_caps` and `output_caps` give the app the
`Caps::Tensor` of each side for wiring a static graph.

A vendor runtime written in C or C++, such as ExecuTorch with CMSIS-NN or
Ethos-U kernels or LiteRT for Microcontrollers, links into the firmware and is
called through `g2g-mcu::cffi::CTensorModel`. The firmware registers one
`InferFn` pointer, an opaque context and the two `TensorFormat`s, and each frame
calls the pointer once with the input tensor and the ring slot for the output.
A negative return is `HardwareError::Peripheral`. The runtime's arena is its
own static memory behind the context, and g2g allocates nothing.

On the ESP32-S3, `examples/g2g-esp32s3` runs TFLite Micro with Espressif's
ESP-NN kernels (esp-tflite-micro 1.4.3, esp-nn 1.5.0) through this seam,
compiled outside ESP-IDF by the example's build script with the `cc` crate,
from tarballs `tools/esp-tflm-fetch.sh` pins by sha256. ESP-NN uses its
ESP32-S3 assembly kernels only when the shim `sdkconfig.h` is force-included.
Without it the same build runs the plain C kernels, 439 ms per 96x96
person_detect frame against 51 ms. The micro_speech keyword model and its TFLite
2.15 interpreter scores are committed under `g2g-mcu/tests/fixtures/keyword`,
regenerated by `tools/keyword-model-fixture.sh`.

Preprocessing runs heap-free too. `LogMelSpectrogram` turns one fixed-length
S16LE mono clip into `frames x MELS` log-mel energies, an f32 `[1, frames *
MELS]` tensor: periodic Hann windows of `window_samples` every `hop_samples`, a
512-point radix-2 FFT, triangular filters evenly spaced on the HTK mel scale
between two band edges, then `ln(energy + 1)`. The window, twiddle and
filterbank tables are computed once at construction into the element, and the
math is f32 through `libm`, so the features are the same bits on the host and on
a Cortex-M. A test checks them against a direct f64 DFT and filterbank within
about 1e-5. `Int8Quantize` maps an f32 tensor to int8 with the model's input
scale and zero point, `round(x / scale) + zero_point` saturated, the formula
`g2g_core::tensor::quantize` that the host `TensorConvert` also uses.

`MicroFrontend` is the front end keyword models trained with TensorFlow's
speech_commands expect: the TFLite Micro audio frontend (Hann window, KISS FFT's
fixed-point real FFT, a mel filterbank, per-channel noise reduction, PCAN gain
control and a fixed-point log), ported to Rust integer for integer, with the
noise estimate reset at the start of each clip as TensorFlow's
`audio_microfrontend` op does. It emits the op's output times 10/256, the scale
speech_commands trains on, as an f32 `[1, frames * channels]` tensor. Its
features for the "yes" clip equal the op's bit for bit (`frontend.f32le`, from
TensorFlow 2.15.1). `LogMelSpectrogram` features are a plain log-mel, which
micro_speech scores as "no" in a quiet room.

For vision, `ImageResize` scales a packed 8-bit image of one to four channels
to the model's input size with bilinear interpolation on half-pixel centres, the
placement TFLite's and OpenCV's resize use, in integer math with 1/2048 weight
steps, and emits a u8 NHWC tensor. `Int8Quantize` also takes that u8 tensor,
reading each pixel as `p / 255` like the host inference elements normalize RGBA,
so a model with scale 1/255 and zero point -128 gets `p - 128`.
`PixelMapping::Int8Range` maps a pixel straight to `p - 128`, the input
TFLite Micro's person_detect example feeds its model, whose input scale is
1/127.5.

The keyword graph puts these together as one static pipeline
(`noalloc-pipeline::keyword`): a one-clip capture of a spoken "yes" ->
`MicroFrontend` (49 windows, 40 channels) -> `Int8Quantize` -> a digest stage,
ending at the int8 features the keyword model takes. The features are pinned in
`g2g-mcu/tests/fixtures/keyword/features.i8`, and the same graph reproduces them
bit for bit on QEMU's Cortex-M4 (`examples/g2g-qemu`'s `keyword` bin, in
`tools/qemu-check.sh`). `g2g-noalloc` exports it as `g2g_keyword_run`, so the
zero-allocator and zero-panic symbol proofs cover it on both `thumbv7em` and
RISC-V, and it has a footprint budget row: 53308 B ROM, 0 B static RAM, 76528 B
stack on `thumbv7em`. The 31680-byte clip is most of the ROM, and the clip,
frontend and feature rings plus the frontend's tables and FFT scratch are most
of the stack. The model itself runs through `CTensorModel` on the board, outside
the symbol proofs.

## RTOS executors and C integration

The same pipeline runs under a real Embassy task (`examples/g2g-embassy`, the
future awaited directly), under a FreeRTOS task (`examples/g2g-freertos`, the
C-ABI staticlib linked into a static-allocation-only FreeRTOS image) on the
emulated Cortex-M, and as a Zephyr application (`examples/g2g-zephyr`, the same
staticlib built for the `qemu_cortex_m3` board's soft-float thumbv7m, booted on
QEMU's lm3s6965evb). Zephyr consumes it through a reusable module
(`examples/g2g-zephyr-module`: `module.yml` plus CMake that import the archive
and expose `include/g2g.h`, so the app does `#include <g2g.h>` and links nothing
g2g itself), which is the packaging a Zephyr shop lists in its west manifest. The
static element model needs no adaptation layer for an RTOS executor, from either
the Rust or the C side.

`g2g-mcu::cffi` carries peripheral callbacks the other way: `CFrameGrabber` /
`CPacketSender` implement the `FrameGrabber` / `PacketSender` seams over C
function pointers (`CaptureFn` / `SendFn` plus an opaque `ctx`), so a board
registers its existing C capture routine and C network stack and g2g calls them
back. `g2g_core::step_source_sink`, with the `Step` enum, is the frame-at-a-time
runner that hands control back after one frame, so a C superloop owns the loop.
Compose a tail with `SinkChain` to step any linear graph.

`examples/g2g-cffi` proves it: a `no_std` staticlib exposing
`g2g_audio_egress_init` / `_step` / `_reset` (a `capture -> G.711 -> RTP`
pipeline over the C seams) plus `include/g2g_cffi.h`, linked for `thumbv7em` with
zero allocator and zero data-panic symbols. The one-frame-step future leaves only
a benign, runtime-unreachable async re-poll guard that the run-to-EOS runners
discharge, and `tools/cffi-check.sh` permits that alone. A real C caller
(`harness.c`) drives it and its wire matches the pipeline's Rust reference
byte-for-byte.

## Interrupt and DMA capture

A DMA-completion or timer ISR produces frames in interrupt context while the
pipeline consumes them in the main or task context, so the two hand frames across
the ISR boundary through `g2g_core::SpscFrameRing<N, BYTES>`, a fixed-capacity
single-producer, single-consumer FIFO. The producer's `produce`, called from the
ISR, fills the next free slot and publishes it. The consumer's `borrow` /
`release` drains it in capture order, zero-copy, the frame borrowing the ring slot
and releasing it after the frame drops. It uses only atomic load and store, no
compare-and-swap, so it builds on Cortex-M targets without atomic CAS
(`thumbv6m`). Back-pressure is explicit and non-blocking because an interrupt
cannot wait: a full ring drops the frame and bumps an overrun counter the
consumer reads.

`g2g_core::SpscCaptureSrc` is the consumer-side `StaticSource`, the concurrent
twin of the synchronous `GrabberSrc`. It drains the ring and, while empty, calls
a caller-supplied idle hook (`cortex_m::asm::wfi` on hardware, so the consumer
sleeps until the capture interrupt) and retries. Proven on the Cortex-M ISA
(`examples/g2g-qemu`'s `isr_capture` bin, in `tools/qemu-check.sh`): a SysTick
interrupt is the producer, the main-context pipeline drains it through
`SpscCaptureSrc -> G.711 -> checksum` sleeping on `wfi`, and the wire equals
synchronous delivery frame-for-frame (`captured=64 overruns=0 OK`). Host thread
tests cover lossless-when-paced and drop-and-count-under-back-pressure.

## Fault recovery and supervision

The static runners propagate a returned fault straight out, so the first glitch
ends the pipeline. `g2g_core::supervise`, in the no-alloc subset, supplies the
opposite default: bounded, deterministic recovery. A `FaultPolicy` maps each
fault to a `Recovery` action, `Retry` (re-drive a transient fault), `Skip` (drop
the frame and keep cadence, a degraded mode), `Reset` (re-initialize the stages),
or `Escalate`. The supplied `RetryThenReset` and `SkipBounded` cover
recover-in-place and degrade-and-continue, and both escalate a persistent fault
in finite steps.

`Recover` is the per-stage re-init seam, default no-op. `GrabberSrc` re-arms via
`FrameGrabber::reset`, `RtpSink` re-opens via `PacketSender::reset`, and
`SpscCaptureSrc` flushes stale buffered frames so real-time capture resumes from
live data, so a supervised pipeline declares each stage's recovery behavior.
`SupervisorReport` accounts the faults, retries, resets, skips, and escalation. A
`Watchdog` is petted only on real forward progress, so a wedged or escalated
pipeline stops petting and a hardware watchdog resets the chip
(`g2g-mcu::watchdog` supplies the `WatchdogTimer` HAL seam, embedded-hal 1.0
having dropped its watchdog trait, plus the `SupervisorWatchdog` adapter).
`step_supervised`, where a C superloop or RTOS task owns the loop, and
`run_supervised` drive it, bounded by a hard `MAX_ATTEMPTS` cap so even a buggy
never-escalating policy cannot hang.

Proven on the Cortex-M ISA (`examples/g2g-qemu`'s `supervised` bin): a
`capture -> G.711 -> checksum` pipeline recovers a mid-stream latched capture
fault (retry, then reset via the `FrameGrabber::reset` seam, then continue, all
64 frames delivered, wire checksum equal to a clean reference, watchdog fed once
per frame) and then escalates a dead peripheral within its bounded ladder without
hanging, watchdog never fed (`delivered=64 resets=1 wd=64 escalated=4 OK`).

## RTP receive on MCU

`g2g_core::rtp::RtpHeader::parse` is the wire-tolerant inverse of `to_bytes`,
covering the CSRC list, extension header, and padding, every offset checked and
bounds-guarded so a malformed datagram returns `None`. The std H.264
depayloader shares it. `g2g-mcu::rtprecv` adds the `PacketReceiver` ingress seam
and `RtpSrc`, the heap-free `StaticSource` that receives a datagram, parses it,
and lends the payload downstream with `Frame::sequence` set to the RTP sequence
number.

`g2g-mcu::jitter::JitterBuffer<N, BYTES>` is the reorder element: a fixed
`N`-slot reorder window that absorbs arrival jitter, emits the next-in-sequence
packet after a prime depth, and handles reorder, duplicate, late, and loss
explicitly and countably. A packet more than `depth` ahead marks the missing head
lost and advances, so one loss never stalls the stream. Its output frame borrows
the buffer's own slot zero-copy under the single-frame-in-flight discipline.

These compose into the RX flagship `RtpSrc -> JitterBuffer -> G.711 decode`,
validated on mocks (a reordered, duplicated, lossy wire reconstructs the ordered
decoded PCM byte-for-byte) and on the Cortex-M ISA (`examples/g2g-qemu`'s `rx`
bin, proved by an order-sensitive rolling hash equal to an independent in-order
decode, `played=14 reordered=3 lost=0 OK`). Both RX elements are
`Recover`-capable for the supervisor: the source re-opens its socket, the buffer
flushes and re-syncs.

## Safety process artifacts

`docs/safety/REQUIREMENTS.md` is a requirements traceability matrix, 15
requirements across memory, timing, faults, concurrency, input validation, and
data integrity, each linked to the proof script, test, or CI job that verifies
it. `tools/traceability-check.sh` fails if any cited evidence is missing or if a
cited proof script is not wired into CI, so the matrix cannot drift, and it runs
in CI alongside the proofs it indexes. `docs/safety/SAFETY_MANUAL.md` documents
the conditions of use, per-property assumptions, the localized `unsafe`
inventory, and integrator responsibilities, and `tools/qualification-kit.sh` runs
the whole proof set and emits a consolidated requirement-to-evidence-to-result
report. This is a down-payment on a product safety case, emulated rather than
silicon and pre-1.0, not a substitute for one.

## RISC-V and board ports

[MCU_BOARDS.md](../MCU_BOARDS.md) lists the boards g2g has run on.

None of this is ARM-specific. The static element model is ISA-agnostic pure Rust,
only the QEMU harness bins carrying ARM startup, so the `g2g-core` no-alloc
subset and `g2g-mcu` build unchanged for `riscv32imafc-unknown-none-elf`, the
ESP32-P4 class. `tools/noalloc-check.sh` asserts the zero-allocator and
zero-panic guarantees on both `thumbv7em` and RISC-V archives, and
`tools/footprint.py` with an `--isa riscv` stack-frame model budgets the RISC-V
video pipeline at 3718 B ROM, 0 B static RAM, 1328 B stack.

The RISC-V model also budgets the flagship audio graph. rustc encodes that frame
as a constant too large for `addi`'s 12-bit immediate, so it materializes the
size into a register and does `sub sp, sp, <reg>`. The stack model resolves that
register to its compile-time constant, following the `lui` / `addi` / `slli`
materialization chain and failing rather than under-reporting if it is ever not a
known constant, so the RISC-V audio graph is budgeted exactly like the others at
10852 B ROM, 0 B static RAM, 6432 B stack, within the ARM audio budgets.

The RISC-V board path adds two capabilities. `SpiDisplaySink::with_stripe`
streams a panel too large to ring-buffer whole (240x240 RGBA is 230 KB) in
horizontal bands: each frame is one `width x rows` band written to the next
vertical sub-window, so the pipeline ring holds a single 15 KB band.
`noalloc_pipeline::run_display_banded_with` is the board-agnostic full-panel
runner, and the whole-frame path is byte-identical, so the same proofs cover it.

On the ARM side, `examples/g2g-stm32h743` targets a NUCLEO-H743ZI2. It runs the
flagship audio graph and egresses RTP over the H743's on-chip Ethernet through a
pure-Rust `embassy-net`/smoltcp stack, the whole g2g-to-network bridge being one
`EmbassyNetSender: PacketSender` that maps the RTP egress seam onto an
embassy-net `UdpSocket`, with no C in the network path unlike the P4's WiFi. It
compiles for `thumbv7em` and stays outside CI because of embassy's build weight.

`examples/g2g-esp32s3` runs the display, audio and keyword-feature graphs on a
XIAO ESP32S3 Sense (Xtensa LX7 at 240 MHz) and prints each result next to the
pinned constant. All three match the host bit for bit. It then runs micro_speech
on the pinned features, scoring exactly what the TFLite 2.15 interpreter does,
and person_detect on the ten sample images esp-tflite-micro ships, scoring
exactly what TFLite Micro's reference kernels do on the host
(`tools/esp-tflm-reference.sh`). One run takes 1.3 ms for the display graph,
277 ms for the 50-frame audio graph, 83 ms for the keyword features and 64 ms
per person image. The firmware is built without LTO, because esp toolchains
1.94 to 1.98.0 fail to compile esp-hal's DMA code under LTO and later ones
miscompile it (esp-rs/rust issue 283).

The same binary then runs the keyword graph on the board's PDM microphone
through esp-hal's I2S PDM receive mode with hardware PDM-to-PCM conversion. A
`FrameGrabber` over the DMA stream buffer slides a one-second window forward by
500 ms per capture, and each window takes about 240 ms to score. With
`MicroFrontend` the board scores spoken "yes" and "no" at 0.93 to 1.00 and a
quiet room as "silence", though single windows of background noise sometimes
lean "no" at 0.4 to 0.75 because the harness does not average scores over time.

The board's camera is an OV3660 (ID 0x3660 at I2C address 0x3c), though the
board's listing says OV2640. `g2g-mcu`'s `Ov3660` writes esp32-camera's register
setup for 96x96 grayscale over `embedded-hal` I2C, and a test checks it write
for write against a transaction log recorded from esp32-camera
(`tools/ov3660-fixture.sh`). esp-hal's `lcd_cam` camera driver streams frames
into a DMA ring, and the person graph (camera -> `Int8Quantize` with
`Int8Range` -> person_detect) runs beside the microphone graph, scoring a face
at 0.85 to 0.96 and an empty view below 0.4.

Internal RAM is what limits the board. Both TFLite Micro arenas sit in the 8 MB
PSRAM, which makes person_detect 64 ms per frame instead of 52 ms, because the
WiFi driver takes 32 KB of internal RAM for code that must not run from flash.
Its 72 KB heap sits in the RAM the bootloader frees after boot, and its measured
peak is 47 KB.

The camera frames also go to the laptop. `G2G_WIFI_SSID`, `G2G_WIFI_PASSWORD`
and `G2G_RTP_DESTINATION` are read at build time. The person graph's first stage
copies each frame into one of two slots in PSRAM and passes it on to inference.
With `detection-boxes`, the slot copy has every YuNet detection above the
confidence threshold pixelated in 8x8 blocks, so only the classifier sees faces.
The score sink writes the label ("person" or "nobody" and its confidence) after
that frame's picture. A second graph takes the newest labelled frame through a
`FrameGrabber` and sends it with `RawVideoRtpSend` as RFC 4175 RTP through
embassy-net UDP on esp-radio, with the label as header extension id 1 (see
"Uncompressed video" in [transports.md](transports.md)). The 96x96 gray frame goes out
as YCbCr-4:2:2 with neutral chroma, 14 packets of at most 1400 bytes. A host
shows it with `st2110videosrc format=gray8` or GStreamer's `rtpvrawdepay`. At
-74 dBm the person graph takes a median of 71 ms per frame and 82 ms at the 90th
percentile, against 64 ms for person_detect alone.

The graphs run as tasks on esp-rtos's embassy executors, which suspend their
core while every task waits, so the Wi-Fi driver threads run as soon as they are
ready. Core 0 runs only the person graph. Core 1 runs the keyword graph, the
sender graph and the embassy-net runner. A TFLite Micro call is one synchronous
poll that holds its executor for 65 ms, so a runner on core 0 would move no
packets to the Wi-Fi driver during inference. The Wi-Fi driver task itself stays
on core 0, the core that started it. Core 1's 128 KB stack sits in PSRAM, but
its task storage is on the internal heap, with a second 64 KB region for the
keyword graph's 61 KB task. The ESP32-S3's atomic compare-and-set is not atomic
on PSRAM (esp-hal issue 2027), and Wi-Fi and timer interrupts on core 0 wake core
1's tasks. With the storage in PSRAM, a wake racing the executor left a task's
run-queued flag set while it was off the queue, so the embassy-net runner was
never polled again and the stream stopped after seconds to minutes. Core 0's
person task stays in the frame of its executor, which never returns, on the
internal main stack. The camera
and microphone grabbers poll their DMA rings every 2 ms and 10 ms, because
esp-hal has no async wait for either stream. ESP-NN keeps its conv, depthwise
conv and softmax scratch pointers in C globals, so an async mutex lets only one
TFLite Micro interpreter run at a time. When a stall such as Wi-Fi connect
leaves the microphone DMA ring full, the DMA stops and the grabber restarts it.

