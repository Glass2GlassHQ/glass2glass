# Design TODO

Outstanding work, tracked against the architecture in [README.md](README.md).
This file is a terse catalogue of open tasks only. Completed work and the
rationale for shipped architecture live in [README.md](README.md) and
[CHANGELOG.md](../CHANGELOG.md), not here.

## Roadmap (high level)

Highest leverage first:

1. **Platforms.** Run the Windows and macOS device providers on a real host,
   and persist conformance evidence for the macOS device paths.
2. **Egress / transports.** Real-peer FlexFEC interop when a peer
   implementation is available (GStreamer here lacks `rtpflexfecenc`).
3. **Depth.** Pure-Rust codec paths to cut the remaining ffmpeg FFI reliance.
   No credible pure-Rust VP8 / VP9 decoder exists (a
   libvpx-FFI `VpxDec` stays deferred: it would only duplicate the ffmpeg
   path), and the one complete pure-Rust Opus, `opus-rs` 0.1.26, fails the
   RFC 8251 vectors (re-run `tools/opus-rs-gate` to revisit on a new release).
   `VulkanVideoDec` residuals: Intel validation runs (see "Receive / decode").
4. **Embeddable player.** Qt, Flutter and Android hosts (see "Embeddable
   player").
5. **Browser demo (speculative product path).** A native sibling of the
   in-browser `ort-web` ONNX chain, running the same graph. The GPU-resident
   in-browser chain is not achievable from idiomatic Rust (wgpu can't import a
   WebCodecs `VideoFrame` as an external texture or adopt ORT's device on wasm);
   it would need raw `web_sys` WebGPU + hand-rolled onnxruntime-web bindings.

## Remote desktop

The plan is [remote.md](remote.md).

- The macOS client, then `display-index` on `screencapturesrc` and a macOS
  host through `vtencode`.
- Pin `g2g-wayland-display` back to upstream smithay once it flushes in
  `X11Wm::new_selection`, and drop the `boxerab/smithay` fork.
- Register the Windows service from the MSI.
- Rotate the Windows service host's remotewt certificate before it expires
  once a browser client exists, since browsers reject an expired pinned
  certificate.
- Feel the remote desktop's rumble on a real pad on the Linux and Windows
  clients.
- A Chrome client on the same signaling and the same data channel.
- OIDC in front of the bearer token, a `g2g://` URL, and install packages.

## Moonlight host

The design is [gamestream.md](gamestream.md).

- HDR: a 10-bit PQ capture source (FP16 `d3d11screencapturesrc` or a KMS
  source on Linux), HEVC Main10 encode, and Moonlight's HDR mode message.
- Run a real Moonlight controller through the host on Linux and Windows, the
  Windows one with ViGEmBus installed, and feel a game's rumble on it.

## Embeddable player (`g2g-player`)

- Expose the player ABI through the C#, Kotlin and Python bindings.
- Qt, Flutter and Android hosts, with one texture export per
  platform (dmabuf, shared D3D handle, IOSurface, AHardwareBuffer), and Android
  native apps drawing into an app-owned `Surface`.

## Architecture guarantees (validation-first)

- **Grow the conformance matrix.** Persist evidence from the resource-owning
  tests still uncovered as they are validated (`ffmpegvaapidec` on Intel and AMD, the Android and
  macOS device paths). Get the device-tagged `Hardware` rows into CI by wiring a
  runner that has the hardware: a `Hardware` row can only come from a run on the
  device, so a runner without a GPU or a camera will never produce one.
- `m681_mcp` does not compile with `tooling-json,multi-thread` alone, since `base64` comes
  only with features such as `mcp`.

## Release binaries

The release `g2g-launch` binaries and wheels must start on a host with no media
libraries installed.

- **Bare-host check.** Before publishing, run each release binary on a GPU-less
  host on an H.264 + AAC MP4 and a camera to WebRTC pipeline, and check that
  `decodebin` picks a software decoder rather than `vulkanvideodec` on Linux.

## Alloc-optional (heap-free) MCU core

- **On-device `Hardware` rows (ARM) on a NUCLEO-H753ZI.** The H753 has the
  H743's core, memory map and Ethernet MAC. Switch `examples/g2g-stm32h743` to
  the `stm32h753zi` embassy feature and the `STM32H753ZITx` probe-rs chip, then
  finalize the RCC, clock, RMII pin and RTP destination settings. Put the
  Ethernet DMA buffers in non-cached D2 SRAM, since the H7 Ethernet DMA cannot
  reach DTCM.
  - **Fixed input.** Run the flagship audio graph on the reference tone, with
    ffmpeg receiving the RTP on the host, and require the payload checksum to
    equal `AUDIO_EXPECTED_CHECKSUM`: the first `Hardware` conformance row. Then
    run `HwJpegDec`.
  - **Measure against the published budgets.** ROM and static RAM from the
    flashed ELF, peak stack by stack painting (budget 10572 B ROM, 0 B RAM,
    6504 B stack), per-frame worst case and jitter from the DWT cycle counter
    (QEMU figure 764 us per 10 ms frame), power-on to first packet, RTP
    sequence, timestamp and packet-spacing jitter on the receiver, and a 24 h
    soak with zero ring overruns.
  - **Live microphone.** An I2S MEMS microphone on SAI with DMA into
    `SpscCaptureSrc`: wire the DMA-completion ISR into `StaticLendRing` and
    connect `EmbassyClock` to a HAL tick. Capture-to-send latency from
    cycle-counter stamps, and a 24 h soak with zero overruns.
  - **Nightly run.** A self-hosted runner with the board attached flashes
    master nightly and writes the `Hardware` row. It takes scheduled and
    master-push jobs only, never pull requests from forks. Publish the numbers
    in the conformance matrix, README and docs site.
  - **Comparison.** The same graph with g2g on Linux and with GStreamer on the
    smallest Linux board: ROM, RAM and boot time beside the MCU numbers.
  - Add the same conformance and timing evidence for an NXP i.MX RT board.
- **TinyML inference on MCU.** Run ExecuTorch (CMSIS-NN, Ethos-U) and LiteRT
  for Microcontrollers through `CTensorModel` on real boards.
  - **Host and device check on silicon.** Reproduce the keyword graph's pinned
    features and scores (`g2g-mcu/tests/fixtures/keyword`) on a real Cortex-M
    board, and run the model's ONNX twin through `OrtInference`, which takes
    only a `[1, 3, H, W]` input today.
  - **Keyword spotting on the H753.** Live microphone -> 16 kHz -> log-mel ->
    int8 keyword model -> smoothed detection out over UART or RTP.
  - **Camera detector on an STM32N6 board.** The Rust-native NPU target:
    embassy-stm32 and probe-rs support the N657, and ST's Neural-ART runtime
    goes behind the C bridge.
  - **Camera detector on Ethos-U.** An Alif Ensemble E7 AppKit (two Ethos-U55)
    through ExecuTorch, with g2g as a static library in Alif's C or Zephyr
    project, since Alif has no Rust HAL or probe-rs target.
  - Add `thumbv8m.main-none-eabihf` (Cortex-M55 / M33) to the heap-free,
    panic-free and footprint checks.
- **ESP32-P4X board bring-up (RISC-V on-device).** Put a pipeline on the
  P4X-EYE board in two tiers. Verify these
  unknowns before committing to a toolchain: whether `esp-hal` has any
  pure-Rust MIPI-CSI / ISP / HW-H.264 support (expect C-only, so the C-seam),
  and whether bare `no_std` Rust can reach the on-board ESP32-C6 WiFi stack
  without pulling in `esp-idf`/`std` (this decides Tier 2's toolchain).
  - **Tier 1: esp-hal harness + display.** When esp-hal publishes an `esp32p4`
    release, switch `examples/g2g-esp32p4` to it. Then verify
    the GPIO map + esp-hal API calls on the board and light the ST7789. Add an
    esp-hal `I2c` adapter to reuse `Sht3xSrc` on metal, and the on-device
    evidence row (a checksum verified on the P4 plus a real-silicon timing
    sample).
  - **Tier 2: camera -> encode -> RTP flagship (needs vendor C drivers).**
    Wire the P4's HW H.264 C driver behind `CH264Encoder` on silicon. MIPI-CSI
    camera source: bridge the ESP-IDF C camera driver (`esp_cam_sensor` /
    `esp_video`) through `CFrameGrabber`, since esp-hal almost certainly lacks
    pure-Rust CSI/ISP. WiFi/RTP egress via the ESP32-C6 network stack behind
    `CPacketSender`; if bare `no_std` cannot reach the C6 stack, this forces the
    esp-idf staticlib path (FreeRTOS-on-RISC-V, the analog of
    `examples/g2g-freertos`), optionally a Zephyr `esp32p4` board target. Then
    the on-silicon flagship, `camera (MIPI-CSI) -> convert -> HW-H.264 -> RTP
    -> C6/WiFi`, wire-validated against a host RTP peer, with a tee'd branch to
    `SpiDisplaySink` for an on-panel preview.
- **ESP32-S3 on a XIAO ESP32S3 Sense (Xtensa on-device).** Build with
  Espressif's Rust toolchain (`espup`) for `xtensa-esp32s3-none-elf`.
  - Add the target to the footprint report (`tools/footprint.py` parses only
    ARM and RISC-V disassembly).
  - Boot the heap-free pipeline on Espressif's QEMU fork (`-machine esp32s3`),
    as `tools/qemu-check.sh` does for Cortex-M.
  - Run a detector larger than person_detect (MobileNet v2, FOMO) through
    TFLite Micro and ESP-NN.
  - Stream the microphone over Wi-Fi to a host graph ending in
    `whispertranscribe`.
- **Pure-Rust MCU inference backend.** Portable int8 kernels matching TFLite
  Micro's reference kernels, plus `asm!` fast paths for the ESP32-S3's vector
  instructions, bit-exact with ESP-NN, so a model runs without the C runtime.
- **QNX (safety-certified RTOS, automotive/medical).** Tier 1 (needs the free
  QNX SDP 8.0): the `std` transports; the one dependency question is `tokio`
  on QNX 8. Tier 2 (needs an SoC + partner): QNX Screen display sink + vendor
  VPU via the C-seam + GPU, as `target_os = "nto"` elements. Free to test
  (non-commercial SDP); commercial use is license-gated (confirm the
  open-source-interop clause).

## Receive / decode

- **`VulkanVideoDec` residuals.** Run the `vulkanvideo` GPU tests on Intel ANV.
- `vulkanvideodec` on RADV: after a jump back of 1 to 9 pictures to an intra refresh
  recovery point, the pictures stay damaged once the refresh is complete. On NVIDIA they
  are bit-exact again.
- **Windows GPU decode on D3D12:**
  - Run `d3d12h265dec` and `d3d12av1dec` on an AMD and an Intel GPU, superres and
    film grain included.
  - Run the JVT conformance streams through `d3d12h264dec` with a calliope
    adapter on japan.
  - The Media Foundation decoder MFT with a DXGI device manager stops producing
    output after about 120 frames, so `MfDecode` decodes in software only.
- `mfh265dec` refuses a stream cropped at its left or top edge: take the crop out of
  the SPS and cut the picture afterwards, as `mfh264dec` does.
- Run `mfh264dec`, `mfh265dec` and `mfaacdec` behind `breakmydata` on Windows. They pass on
  every error of Media Foundation, so a damaged unit it refuses ends the pipeline.
- `v4l2slh264dec` sets up its queues again on a mid-stream size change instead of
  refusing the stream.
- **Decoder features:**
  - H.264 field pictures (PAFF) on `v4l2slh264dec`.
  - Field-coded H.265 (`field_seq_flag`): an alternate-field interlace mode in
    caps, full-frame height and frame rate from the parsers, and decoders that
    pair fields.
  - H.264 custom scaling matrices on `v4l2slh264dec`
    (`V4L2_CID_STATELESS_H264_SCALING_MATRIX`).
  - AV1 and VP9 on `mediacodecdec`.
  - Interlaced output caps on `vtdecode`.
  - Interlaced output caps on the GPU H.264 decoders for frame pictures whose
    picture timing SEI alone marks them interlaced (`pic_struct`, `ct_type`).
  - Deinterlacing of frames in GPU memory, for `playbin` on a GPU decoder: `nvdec` can
    do it in NVDEC's own deinterlacer.
  - AV1 at 12 bits, in monochrome or in 4:4:4 on `VulkanVideoDec`, for a GPU whose
    driver reports the profile.
  - HEVC 4:4:4 and 12-bit on `nvdec`.
- **RTSP:**
  - retina joins an absolute `a=control:/path` onto the base URL. Report it
    upstream.
  - RTSPS in `rtspsrcn`, once retina 0.5 is released. retina 0.4 opens only plain
    TCP, and the client core on the 0.5 prototype branch takes a TLS stream from
    the caller.
## CUDA / display

- Run `CudaKmsSink` from a bare VT with DRM master and verify the in-tree
  `// VERIFY:` points.
- `WgpuToCuda::new` leaks the exported Vulkan image when the CUDA import fails.

## Heterogeneous devices

- Pick the cheapest converter by `DomainTransferCost` in the domain-converter
  splice, with each converter's cost measured, once two converters compete on
  one edge (a dma-buf import into wgpu against a download and an upload, or a
  peer copy against staging through the host).
- Peer copies between two GPUs of one vendor (`hipMemcpyPeerAsync`,
  `cuMemcpyPeerAsync`), validated on a two-GPU host.
- Report `gpu_device()` from the wgpu elements.
- Placement: time `nvdec`'s decode engine in `--profile` (a CUDA counterpart of
  `HipSync` after it), charge copies on a discrete GPU to its copy engines apart
  from its compute, and account for the host memory contention that makes a
  cross-GPU copy take 3.9 ms per 1080p frame in a running pipeline against the
  2.8 ms the model charges.
- Wait for a dma-buf frame's fence on the GPU in `hipupload` once ROCm supports
  semaphore import on Linux.

## Supply chain

- Move `rumqttc` off `rustls-webpki` 0.102, upstream or with a replacement,
  then drop its five ignores from `deny.toml`.

## Egress / transports

- **RTMP authentication:** publish through `rtmpsink`'s Adobe and Limelight
  (llnw) auth to a real Wowza or Limelight server.
- **RTMP:** multiple NetStreams over one connection. Deferred by design: it needs
  a dynamic-arity multi-output `RtmpSrc` (the stream count is only known once the
  client `createStream`s at runtime), which collides with g2g's fixed-arity-from-caps
  model. Niche in practice (OBS / ffmpeg / CDNs publish one stream per
  connection); revisit only with a concrete need. Egress to a real CDN stays
  user-side.
- **WebRTC.**
  - FEC is blocked upstream (str0m has no FEC payload; loss recovery is
    NACK/RTX).
  - Text messages on a data channel: `DataChannelEnds` carries bytes and sends
    them as binary, and gst's `control` channel reads only text.
  - Move the bevy-g2g input backchannel from its WebSocket side channel to
    `livekitdatasink` / `livekitdatasrc`.
- **Distributed pipeline latency on a real network.** Measure glass-to-glass
  latency of `remotesink` / `remotesrc` and `remotewtsink` / `remotewtsrc`
  between two machines that reach each other directly, not through an ssh
  tunnel.
- **`remotewtsink max-bitrate` on a busy CPU.** Late acknowledgements raise the
  round trip, which counts as congestion, so the target sits near `min-bitrate`
  on a clear link. Tell a late acknowledgement from a queue on the link.
- Pass D3D11 and D3D12 textures between processes on Windows, as gst's
  `d3d11ipcsink` and `d3d12ipcsink` do. `shmsink` copies system memory there.
- **io_uring receive for ST 2110.** Profile an uncompressed 1080p60 receive
  (about 200k packets a second) on the `recvmmsg` path first. If system calls
  still show up, try multishot receive into provided buffer rings on Linux,
  keeping the `recvmmsg` path as the fallback. tokio has no io_uring backend,
  and Android apps and Docker's default seccomp profile block it.
- `remotewssink listen=true` and `remotewtsink` as a listener: a client that finishes its
  handshake and leaves at once fails the first send, unless `reconnect-attempts` is set.
- `ristsink_feeds_gst_ristsrc_through_loss` (ignored) fails in some runs: gst builds the loss
  reports, and none reaches the relay of the test. Find out which of the two loses them.
- `rist_common` picks ports from the process id, so two test files that run side by side can
  take the same ones.

## Adaptive streaming (HLS / DASH)

- `v4l2h264enc`, `v4l2vp8enc` and the WebCodecs encoder answer keyframe requests and
  open a keyframe at an SCTE-35 splice time.
- `playbin` on a live MPD with its audio in a separate AdaptationSet: one playback rate
  for both `dashsrc`. Each works out its own, so the sound can be off by up to a few
  hundred milliseconds while they catch up.
- `fallbacksrc` and `gapless_playbin` on an encrypted playlist or MPD: give the demuxer
  the content keys of the source it wraps, and of each source that follows it.
- `g2g-discover --mpd`: a trick mode AdaptationSet for fMP4 I-frame ranges that end
  inside an `mdat`, which needs new segment files with one whole fragment each.
- `mp4mux key-server-aws-credentials`: profiles with `role_arn`, `sso_session` or
  `credential_process`, and the container credentials of ECS and EKS.
- `matroskademux`: an audio track with a `CodecDelay` whose first block comes after the
  start of the file gets a `Segment` that plays it from running time 0, ahead of the pictures.
- The demuxers that seek through `DemuxSeek`: refuse a reverse seek, or play it one group of
  pictures at a time as `Mp4Src` does. They play it forward, with a warning.
- The demuxers that seek through `DemuxSeek`: a `TRICKMODE` seek sets `key_units_only` on
  their `Segment`.
- `teletextdec` without `open-ended`: one cue for a page the broadcaster repeats, not one
  cue for each repetition.
- Properties that can change while a source runs (`SourceLoop::running_properties`)
  in the other sources, only `dashsrc` has one.
- ROUTE: FEC repair packets.
- `routesrc unicast-repair-hosts`: a DVB-MABR segment whose File Delivery Table was
  lost too, whose name only the MPD gives.
- `dashsink atsc-service-id`: the signed low level signalling tables of A/360, which
  A/331 requires of a broadcast.
- `hlsmultivariantsink` `VIDEO-RANGE=HLG` for a backward compatible HLG stream,
  whose SPS says BT.2020 and only its alternative transfer characteristics SEI
  says HLG.
- **HLS / CENC:** the multi-key shapes (`senc` v1/v2, multi-key `seig`
  entries) stay declined fail-loud: the 23001-7:2023 syntax is paywalled and
  the two available sources (the MPEG proposal and GPAC) contradict each
  other on the flag position and field widths, so a decode would be an
  unvalidated claim. Revisit with the published spec text or a second
  independent implementation.

## Capture sources

- `mfvideosrc`: first Windows build + camera smoke test; D3D11 zero-copy;
  size/rate request beyond device default.
- Device discovery on Android (Camera2 id list) and web (enumerateDevices)
  providers.
- Camera controls (exposure, focus, white balance) as element properties on
  AVCaptureDevice and Camera2.
- ONVIF PTZ and event subscriptions.
- Bump retina once a release carries scottlamb/retina PR 167: before it, an
  RTSP camera that never sets the RTP marker bit grows rtspsrc's memory
  without bound.
- ONVIF metadata tracks with an EXI coding (`vnd.onvif.metadata.exi.onvif`,
  `vnd.onvif.metadata.exi.ext`): g2g has no EXI decoder, so they are skipped.
- Run the Windows (`mfdevice` / `wasapidevice`) and macOS (`avfdevice` /
  `coreaudiodevice`) device providers on a real host: enumeration against
  attached hardware, endpoint selection by id through each element's `device`
  property, and the `IMMNotificationClient` hotplug path. Both are
  compile-checked only (CI cross-compiles them; the runners have no camera and
  no way to replug one).
- `libcamerasrc` should hand out its dma-bufs instead of copying each frame. Run it
  into `dmabuftowgpu import-adapter=integrated` on an integrated GPU, and with a CSI camera.
- `decklinkvideosrc` should hand downstream the SDK's frame instead of a copy.
- Validate DeckLink input on a board, including audio/video sync, input format
  detection, VANC and the board clock.

## Sinks

- Validate `wasapisink` U8, S24, and S32 acceptance on a Windows host.
- Run `wasapisink` on a Windows host with a `device` set while it plays and
  with `continue-on-error` against an unplugged endpoint.
- SDI output for Blackmagic Design DeckLink (`decklinkvideosink`,
  `decklinkaudiosink`) on Windows and macOS.
- Run `decklinkvideosink` and `decklinkaudiosink` on a board: scheduled
  playback, the board clock, audio against video and VANC output have only run
  against a mock device.
- An example that shows pipeline video inside a Qt/QML window.
- Measure `wgpusink`'s first-frame startup on the Windows laptop (about 1.3 s
  there) and move any part that does not need the window ahead of the first
  frame.
- **Dma-buf modifiers:** pass each consumer's accepted format and modifier pairs
  to the producer through `AllocationParams`, import tiled buffers in
  `dmabuftowgpu` and `hipupload`. First find which producers hand out
  tiled buffers (Vulkan decode on RADV, PipeWire screen capture).

## Containers

- Fragmented `mp4mux` into a pipe or a socket: gst's `qtdemux` drops nearly all of an
  audio track with encoder delay, since the `moov` durations are only filled in at
  EOS by an overwrite, which needs a seekable output.
- Fragmented MP4 audio: end a track on its last sample's duration, not on the
  edit's whole milliseconds, in the demuxers.
- **FLV:** Speex decode (no Speex encoder exists anywhere to build a validated
  decode vector, and gst's header-in-tag layout is rejected by libavcodec, so
  wiring a decoder would be an unvalidated claim).
- **AV1 in MPEG-TS:** write the AOM spec's 'AV01' `registration_descriptor`
  instead of GStreamer's 'AV1G' once any demuxer reads the former (GStreamer's
  `tsdemux` activates no program for an 'AV01' stream, and ffmpeg's muxer writes
  no descriptor at all, so it identifies neither).
- Refuse new caps after the header, as `aiffmux` does, in `avimux` with several inputs.
- **Live muxers with `latency=0`:** give raw H.264 a frame duration in `h264parse`.
  Without one the file opens at the first frame, and a B-frame stream gets wrong
  decode times.
- **Splice cue ahead of the first video frame in `mpegtsmux`:** the cue opens the
  file, and video that decodes ahead of its segment start then repeats its first
  decode times.
- **WebVTT track writing** (mkv, mp4 `wvtt`): blocked on a reference peer.
  ffmpeg reads only the WebM `D_WEBVTT/*` carriage (different block payload)
  and cannot write WebVTT into MP4 at all; reading both stays supported.
- **ST 2038 elements:** `st2038ancdemux` should add a port when a stream no pad
  names appears, once a launch line can link a pad that appears at run time.
- **AVC-Intra in MOV:** files whose samples carry no SPS and PPS, which ffmpeg fills
  in from its own table.
- **`atscmux`:** E-AC-3 streams with associated services in independent
  substreams 1 to 3, which needs their `bsmod`, the event tables
  (EIT, ETT), and a rating table (RRT).
- **`mxfmux`:** VC-3 pictures in 4:4:4 or with alpha, a time stamp in the D-10 system item,
  VANC, OP-Atom, start timecode from the
  frames, one edit unit for the two fields of an H.264 field picture pair, and
  the AVC-Intra picture coding labels.
- **AC-4:** the channel count and the `dac4` of object audio, alternative
  presentations and `bitstream_version` 0 and 1, encrypted `ac-4` tracks, and the
  CMAF brands `ca4m` and `ca4s`.
- **Dolby Vision:** the `hvcE` box of a single dual-layer track, equal sample counts in
  the fragments of a base layer and its enhancement layer track, and joining the two
  tracks or PIDs of a dual-layer stream into one.
- **MXF colorimetry:** read the transfer characteristic, coding equations and colour
  primaries labels of a picture descriptor into the caps in `mxfdemux`.
- **MXF essences:** 10-bit and 4:4:4 YCbCr uncompressed pictures, pictures stored
  as separate fields, and Avid's uncompressed RGBA OP-Atom in `mxfdemux`.
- MJPEG in MP4 as `mp4v` (object type 0x6C) is skipped by the MP4 demuxers. ffmpeg and gst
  play it. A test expects it as unsupported.
- Vorbis in MP4: the demuxers do not read it.
- AAC and MP3 from MP4 and Matroska: decode ahead of a seek target, as for Opus and Vorbis.
  The first 20 to 40 ms after a seek are damaged.
- Mastering and content light metadata: write and read `mdcv`, `clli` and the Matroska
  `MasteringMetadata`. Only the SEI carries them.
- `matroskademux`: read `PixelCrop`, without it a cropped picture is shown whole.
- `avimux`: write a gap inside the sound.

## Codecs

- `mfaacdec` and `mfdecode`: check that a damaged unit is skipped, as in the other decoders.
- **V4L2 mem2mem decode and encode**, the hardware codec path on Raspberry Pi
  and most ARM SoCs: stateful decode and encode (gst `v4l2h264dec`,
  `v4l2h264enc`), and stateless H.265 and VP8 decode.
- **VideoToolbox:** decode H.265 Main10 to P010 in `vtdecode`, which fails on it.
- `wgpupreprocess gpu-output=true ! ortinfer` with `ort-winml-wgpu` needs a D3D12
  texture, but `decodebin` picks `vulkanvideodec` where `vulkan-video` is also
  built, and `ortinfer` then returns `UnsupportedDomain` (from reading the code).
- **JPEG 2000** (`jpeg2000dec`, `jpeg2000enc`):
  - Output RGB deeper than 10 bits, once `videoconvert` takes `RGBA64_LE`.
  - 4:1:1, 4:1:0 and grey-with-alpha pictures, JP2 palettes and Part 2 streams.
  - Encode the digital cinema and IMF profiles, which needs an XYZ raw format.
  - Tell YCbCr 4:4:4 from RGB in MXF by the picture descriptor's kind.
- Run `vaav1enc` on a GPU with VA-API AV1 encode (AMD RDNA3, Intel Arc).
- **MPEG-H:** name the speakers of the CICP target layouts with wide or height
  speakers, which need new `ChannelPosition` variants, and build and test the
  `mpegh` feature on Windows and macOS.
- **Pure-Rust / wasm decode** to drop the ffmpeg FFI: VP8 / VP9 decode and a
  pure-Rust Opus path (see the roadmap for why both are blocked).
- `vtenc`, `mediacodecenc` and `webcodecsencode` open a new encoder on repeated caps.
- `h266parse` cuts too many units out of H.266 with several layers (conformance streams
  `OPI_B_3` and `VPS_A_3`).
- `pnmdec`: an ASCII picture whose last number is cut by a buffer end gets a wrong last sample.
- `av2parse` loses the last unit when other bytes come after it (from reading the code).

## Colorimetry

- Run `mediacodecenc` on a device and check the colour description it writes.
- `metalvideosink` converts with the BT.601 limited range matrix whatever the caps
  colorimetry is. Use `Colorimetry::yuv_conversion`.

## Pixel aspect ratio

- Carry the caps ratio through `webcodecsencode` into its bitstream.
- `aspectratiocrop` ignores the pixel aspect ratio. gst crops 64x48 with 16:15 pixels to
  46x48 for 1/1, g2g to 48x48.

## Transforms and effects

- **`textoverlay` font backend:** font-variation axes beyond `wght` on the
  shaped horizontal path (cosmic-text exposes only weight); vertical-mode
  shaping if cosmic-text ever grows writing modes.
- Add a carrier for non-default channel orders when a source needs an
  interleave order outside the per-count `ChannelLayout` convention.
- `analyticsjoin` and `st2038combiner` queue video without a limit.
- `lamemp3enc` behind 5.1 sound fails without a caps filter, since `audioconvert` does not
  mix down for it.

## Metadata (FrameMeta / AnalyticsMeta)

- `NvEnc` AV1 encode (needs RTX 40-series hardware).
- `videorate`: move the captions of a dropped picture to the next output, within the
  31 triples one picture can carry.
- Return `Transform::Encode` from `meta_transform` in `MediaCodecEnc` and
  `WebCodecsEncode`, so frame metadata (captions, HDR10+) reaches a `ccinsert` or
  `seiinserter` after them. Each needs a run on its platform.

## Clock-synchronised presentation

- **KMS vblank reconciliation** in `kmssink`. Validate on a real display.
- **PTP clock polish** (not blocking): a live multi-machine / `ptp4l`-grandmaster
  soak of `PtpClient` (host/root/reference-gear gated); a direct PHC
  (`/dev/ptpN`) read; hardware RX/TX timestamping for uncompressed ST 2110-20
  timing; BMCA/Announce, peer-delay, unicast.
- **`pulsesink` clock across a PipeWire quantum change:** the clock moves by up to
  43 ms when another client starts or stops with a different quantum. The pulse
  protocol does not report the quantum.
- **Skew slaving on a real device:** run an audio sink under a `mpegtslivesrc`
  clock from a sender whose clock runs measurably off the receiver's, and
  confirm the corrections hold sync over an hour. Run `aaudiosink`'s playout
  clock on a device: CI only cross-compiles it.
- **ST 2110 media transport:** wire compliance of -20/-22/-30/-40 + multicast
  validated against reference gear (built from the RFCs, not yet
  interop-tested).
- **Pace `surfacesink`.** It offers no clock, so with no other clock provider
  in the graph nothing paces it: `videotestsrc` reaches the screen at the
  display's 60 fps instead of 30. Offering a clock fixes the bars but blanks
  `camera2src ! videoflip ! videoconvert ! surfacesink`, every frame consumed
  and none drawn. `camera2src` stamps sensor time since boot, and restamping it
  through `CaptureAnchor` with one frame of live latency did not help. Log the
  sink's per-frame lateness on the Pixel before the next attempt.

## Properties / introspection / DSL

- `ElementSlot::swap`: give the new element the caps, segment and tags in force.
- A GUI / tooling introspection surface beyond the text dump.

## GStreamer element coverage

The GStreamer names `g2g-inspect --gst` still answers with "unknown" or a hint,
grouped by what a port would need. Each line is a future element (or family)
unless it says otherwise.

- **Audio encoders:** `vorbisenc`, `fdkaacenc` on Linux, `webpenc`, `lc3enc`.
- **Audio decoders:** `lc3dec`.
- **`httpsrc`:** find the format of a body whose `Content-Type` names none, such as
  `application/octet-stream`, from its first bytes.
- **Audio filters:** `audiolatency`.
- **`audiointerleave`:** send silence for a live input that stalls once `latency` has
  passed, and take `channel-positions`.
- **DTS:** in a WAV file whose format tag is PCM, which gst's `wavparse` finds by the
  DTS sync words in the samples.
- **WavPack:** DSD audio in `wavpackparse`, and `.wvc` correction files.
- **ReplayGain:** `rgvolume` with an APEv2 tag at the end of an MP3, which
  `apedemux` reads after the audio, and the `R128_TRACK_GAIN` and `R128_ALBUM_GAIN`
  tags of an Opus file.
- **Tags in the stream:** `matroskamux` and fragmented `mp4mux` write the tags that
  arrive after the header, as in a remux of a Matroska file whose `Tags` element is
  behind the clusters. A stream selection during a run sends the tags of the newly
  selected track. `dashsink` writes the tags of its inputs.
- **ReplayGain analysis:** `rganalysis forced=false`, which skips a track
  that already has gain tags, and an album gain for the items of a
  `uriplaylistbin`, which reach `rganalysis` as one track.
- **Video parsers:** `jifmux`, `h264timestamper` / `h265timestamper`.
- **Video codecs:** `openh264enc` / `openh264dec`, `svtav1enc`,
  `vp8alphadecodebin` / `vp9alphadecodebin` and `decodebin` on WebM video
  with alpha.
- **Lossless compression:** compress and decompress frames on a worker pool so
  4K capture keeps up (one core compresses 4K NV12 at level 6 in about 180 ms);
  read tiled `uncv`, multi-Y 4:2:2 with sample blocks or higher bit depths,
  and multi-Y 4:1:1.
- **Bayer:** Bayer formats from `libcamerasrc`, and `v4l2src` Bayer capture
  when the driver row stride is under the width rounded up to four pixels.
- **Subtitles / captions:** `assrender`, `textrender`, `dvbsubenc`.
- **TTML:** ruby, the blur radius of `textOutline`, times on a region and the IMSC image
  profile.
- **CEA-708 styling:** in `cea708overlay`, the raised, depressed and shadow edges, sizes,
  fonts and flashing of a pen, window borders, vertical and right-to-left print
  directions, and full justification.
- **`pcapparse`:** IPv6 packets and pcapng files.
- **SVG:** an SVG picture in a data URL, and a limit on the memory of long paths and
  texts that `use` or a marker repeats, in `rsvgdec` and `rsvgoverlay`.
- **Video transforms:** `lcms`, and a field structure on each frame (one field,
  repeated field, top field first), which `fieldanalysis` sets for telecine and
  `ivtc`, `interlace` and `deinterlace` read.
- **Timecode:** add wall-clock, LTC and ST 12 ancillary sources, caption input,
  upstream timecode rate scaling, and timecode bus messages to `timecodestamper`.
- **Playlists:** `cache` / `cache-dir` in `uriplaylistbin`.
- **Flow / bins:** encoder presets (a named quality / speed set an encoding profile's
  stream part selects, which needs a `preset` property on the encoders first),
  `switchbin`, `insertbin`, `msesrc`.
- **IPC:** `proxysink` / `proxysrc`.
- **gst-plugins-rs:** the hyphenation `dictionary` of `textwrap`, seeks in `jsongstparse`,
  `ndisrc` / `ndisink`, `originalbuffersave` / `originalbufferrestore`.
- **Network:** `curlhttpsrc` and the `curl*sink` uploaders, `sctpenc` / `sctpdec`
  outside WebRTC, `avtp*` (IEEE 1722).
- **Devices:** `dvbsrc` / `dvbbasebin`, `rfbsrc`, `uvcsink`, `v4l2sink`,
  `vapostproc` / `vacompositor` / `vadeinterlace`.

## Browser / Wasm

- Raw-`web_sys` WebGPU path (only if the GPU-resident browser claim is revived):
  external-texture import + compute + `ort.Tensor.fromGpuBuffer` on one
  ORT-owned `GPUDevice`. Large, browser-unverifiable on the dev host.

## ML

- Detector on the Edge TPU is blocked device-side: this Pixel's older Android ORT
  NNAPI EP rejects YOLO's op set (int8-weight initializers, SiLU `Mul` QDQ
  "unsupported quantized type", and an `AddNnapiSplit` divide bug on the C3k2
  channel split); a simple conv stack (MobileNet) places fine. Needs a newer
  ORT build or a TPU-friendly detector (SSD-MobileNet-style, conv-only).
- Hand-rolled GPU inference path: masked / causal attention + KV cache, if an
  autoregressive use case ever appears (unmasked full attention is in).
- D3D11 decoder surface import into `WgpuPreprocess` (bind the surface directly
  into the compute pass, the Windows counterpart of the dma-buf import).
- Run the QNN and CoreML execution providers on Qualcomm and Apple hardware.
- `ortinfer execution-provider=migraphx` on `ball11n.onnx` aborts at process exit
  with heap corruption in libgcc's frame deregistration, on both the GPU-tensor
  and the system-memory input. Find the cause.
