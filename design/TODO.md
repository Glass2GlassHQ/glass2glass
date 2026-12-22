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
- **Windows GPU decode on D3D12:** `d3d12h265dec` and `d3d12av1dec` on the D3D12
  video decode API, with their DXVA structs sized against `dxva.h`.
  - Move the H.265 and AV1 parsing and reference state out of `vulkanvideo.rs`
    with their decoders, as the H.264 code is in `h264parse` and `h264dpb`.
  - Run the JVT conformance streams through `d3d12h264dec` with a calliope
    adapter on japan.
  - Rebuild the decoder and heap on a mid-stream size change instead of
    refusing the stream.
  - The Media Foundation decoder MFT with a DXGI device manager stops producing
    output after about 120 frames, so `MfDecode` decodes in software only.
- **Decoder features:**
  - H.264 field pictures (PAFF) on `VulkanVideoDec` and `d3d12h264dec`.
  - Field-coded H.265 (`field_seq_flag`): an alternate-field interlace mode in
    caps, full-frame height and frame rate from the parsers, and decoders that
    pair fields.
  - H.264 custom scaling matrices on `VulkanVideoDec` and `d3d12h264dec`.
  - AV1 and VP9 on `mediacodecdec`.
  - HEVC 4:4:4 and 12-bit on `nvdec`.
- **RTSP:**
  - retina joins an absolute `a=control:/path` onto the base URL. Report it
    upstream.
  - RTSPS in `rtspsrcn` (retina has no TLS) and `rtspclientsink`.
## CUDA / display

- Run `CudaKmsSink` from a bare VT with DRM master and verify the in-tree
  `// VERIFY:` points.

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

- **sapsrc:** join the IPv6 SAP groups, end a session whose announcements
  stop arriving, and rebuild the pads when a later announcement changes the
  SDP, as gst's sapsrc does.

- **RTP over QUIC (RoQ):** implement after the draft becomes an RFC with an
  assigned ALPN. Candidate peers: mengelbart/roq (Go), meetecho/imquic.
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
  - A data channel signalled through a WHIP / WHEP session.
  - Move the bevy-g2g input backchannel from its WebSocket side channel to
    `livekitdatasink` / `livekitdatasrc`.
- **Distributed pipeline latency on a real network.** Measure glass-to-glass
  latency of `remotesink` / `remotesrc` and `remotewtsink` / `remotewtsrc`
  between two machines that reach each other directly, not through an ssh
  tunnel.
- **`remotewtsink max-bitrate` on a busy CPU.** Late acknowledgements raise the
  round trip, which counts as congestion, so the target sits near `min-bitrate`
  on a clear link. Tell a late acknowledgement from a queue on the link.
- Pass video and audio between processes on Windows. `shmsink`, `unixfdsink`
  and the DMABUF / CUDA IPC elements are Linux only.
- **io_uring receive for ST 2110.** Profile an uncompressed 1080p60 receive
  (about 200k packets a second) on the `recvmmsg` path first. If system calls
  still show up, try multishot receive into provided buffer rings on Linux,
  keeping the `recvmmsg` path as the fallback. tokio has no io_uring backend,
  and Android apps and Docker's default seccomp profile block it.

## Adaptive streaming (HLS / DASH)

- `dashsink` multi-period MPDs: start a new Period at a splice point, so an ad
  can replace a stretch of content (GPAC issue #3022).
- `dashsink` events: SCTE-35 splice signals as an MPD `EventStream` and as
  in-band `emsg` boxes in the segments (GPAC issue #3342).
- `dashsink` low-latency DASH: write `availabilityTimeOffset` and
  `availabilityTimeComplete="false"` when `mp4mux chunk-duration` sends chunks
  ahead of the whole segment.
- `dashsink` MPEG-TS segments, as GPAC's `muxtype=ts` writes them.
- An MPD from an HLS playlist (GPAC's `MP4Box -mpd`, issue #290).
- An encrypted HLS fMP4 stream plays from a launch line: `hlssrc` refuses
  `SAMPLE-AES` without a key store wired in code and refuses DRM-only
  `KEYFORMAT`s, so `fmp4demux decryption-keys` never sees the segments.
- The `qtdemux name=d` fan-out, `decodebin`, `uridecodebin` and `playbin` take
  content keys for an encrypted MP4, HLS or DASH stream.
- `dashsrc` fetches ClearKey licenses from the MPD's `dashif:Laurl` into the
  demuxer's `CencKeyHandle`.
- `mp4demuxn`: decrypt a progressive file whose sample aux info sits only behind
  `saiz` and `saio`, with no `senc`.
- `mp4mux` encryption of VP8 (the VP codec binding keeps its frame header clear)
  and of AV1 streams with a decoder model or frame ids, which `av1frameheader`
  does not parse.
- `ivfdemux` negotiates a VP8 placeholder before it reads the file header, so an
  encrypting `mp4mux` straight after it refuses a VP9 or AV1 file.
- `mp4mux key-server-url`: a key per track type (SPEKE usage rules other than
  `ALL`), encrypted content keys (`DeliveryDataList`), request headers or SigV4
  signing for key servers that authenticate other than by URL, and KIDs and
  period indexes that stay the same across an encoder restart.
- `hlssink` FairPlay keys for SAMPLE-AES MPEG-TS segments.
- `mpegtsmux` SAMPLE-AES for E-AC-3, once `mpegtsmux` carries E-AC-3.
- SAMPLE-AES playback from a launch line: register `sampleaesdecrypt` and wire the
  `hlssrc` key handle to it and to `fmp4demux`.
- A `.ttml` file writer: `ttmlenc` writes one document per cue, so
  `ttmlenc ! filesink` does not make one TTML file.
- `hlsmultivariantsink` CODECS for AC-3, E-AC-3 and MP3 streams in an MPEG-TS variant.
- `hlssink` I-frame entries for fMP4 keyframes that do not open a fragment.
- Tile-adaptive playback of an H.265 tile set MPD in `dashsrc`: fetch the tile
  base and only the chosen tiles' segment streams, once `Mp4DemuxN` rebuilds a
  picture from the tiles kept.
- ROUTE: send `dashsink`'s H.265 tile sets, one flow per track.
- ROUTE: pace `dashsink`'s ROUTE packets to the stream bitrate, as GPAC's
  `routeout` does, instead of sending each file as fast as the socket takes it.
- ROUTE: ATSC 3.0 service discovery (the SLT on 224.0.23.60), DVB-MABR (FLUTE
  with an FDT), low-latency chunked objects sent before their length is known,
  and FEC repair packets.
- `routesrc` streams one representation: play a received session's audio and
  video together, for example by handing its MPD and segments to `dashsrc`.
- `hlsmultivariantsink` `VIDEO-RANGE` (`PQ` / `HLG`) from the init segment's
  colour description or Dolby Vision compatibility id, which Apple's HLS
  authoring spec requires for HDR variants, and `FRAME-RATE`.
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

- **FLV:** Speex decode (no Speex encoder exists anywhere to build a validated
  decode vector, and gst's header-in-tag layout is rejected by libavcodec, so
  wiring a decoder would be an unvalidated claim).
- **Enhanced RTMP:** E-AC-3 (`ec-3`) audio once g2g has an E-AC-3 caps format.
- **AV1 in MPEG-TS:** write the AOM spec's 'AV01' `registration_descriptor`
  instead of GStreamer's 'AV1G' once any demuxer reads the former (GStreamer's
  `tsdemux` activates no program for an 'AV01' stream, and ffmpeg's muxer writes
  no descriptor at all, so it identifies neither).
- **WebVTT track writing** (mkv, mp4 `wvtt`): blocked on a reference peer.
  ffmpeg reads only the WebM `D_WEBVTT/*` carriage (different block payload)
  and cannot write WebVTT into MP4 at all; reading both stays supported.
- **ST 2038 elements:** `st2038ancdemux` should add a port when a stream no pad
  names appears, once a launch line can link a pad that appears at run time.
- **Demuxer features:** VP8 and VP9 alpha from Matroska BlockAdditions, ONVIF
  `metx` tracks and `cstb` start times in MP4, AVC-Intra fourccs in MOV, and
  AC-4 and E-AC-3 in MPEG-TS.
- **Dolby Vision:** the `dvcC` / `dvvC` BlockAdditionMapping in `matroskamux`
  and `mkvdemux` and the DOVI descriptor in MPEG-TS, dual-layer profiles 4 and
  7 (an enhancement layer in its own track, linked by `vdep`), H.264 profile 9
  (`dva1` / `dvav`), compatibility id 6 from the VUI chroma siting, and the
  CMAF Dolby Vision brands (`dv58`, `chd1`, `clg1`).
- **Decode times for raw H.26x:** `h264parse`, `h265parse` and `h266parse`
  stamp a reordering elementary stream's pts only, so fragmented `mp4mux`
  output presents its frames in decode order. Give the parsers a rising dts (as
  gst's `h264timestamper` / `h265timestamper` do).
- **MXF essences:** DV-DIF pictures, A-law sound, and uncompressed pictures
  (the generic container's mapping and Avid's RGBA OP-Atom) in `mxfdemux`.
- **HEIF / AVIF:** writing `grid` items (a tile splitter before the encoder
  and grid output in `heifmux`).
- **H.265 tiles:** read `hvc2` tile base and `hvt1` tile tracks back in
  `Mp4DemuxN` and rebuild the picture from the tiles kept (GPAC's `tileagg`),
  drop chosen tiles in `h265tilesplit` (GPAC's `tiledrop`), and set the `trif`
  `independent_idc` to 1 when the stream signals motion-constrained tile sets.
- **360 video:** read the sphere rotation SEI into the pose. Write the
  projection SEI in `h265parse`, and the Matroska `Projection` and `StereoMode`
  elements.

## Codecs

- **V4L2 mem2mem decode and encode**, the hardware codec path on Raspberry Pi
  and most ARM SoCs: stateful decode and encode (gst `v4l2h264dec`,
  `v4l2h264enc`), and stateless H.265 and VP8 decode.
- Run `vaav1enc` on a GPU with VA-API AV1 encode (AMD RDNA3, Intel Arc).
- **MPEG-H:** name the speakers of the CICP target layouts with wide or height
  speakers, which need new `ChannelPosition` variants, and build and test the
  `mpegh` feature on Windows and macOS.
- **Pure-Rust / wasm decode** to drop the ffmpeg FFI: VP8 / VP9 decode and a
  pure-Rust Opus path (see the roadmap for why both are blocked).

## Colorimetry

- Write the caps colorimetry into the colour description the platform encoders
  emit (Media Foundation, VideoToolbox, MediaCodec), so a tagged stream
  survives a re-encode there too.
- Tag the raw output of the platform decoders that still leave colorimetry
  unknown (Media Foundation, VideoToolbox, MediaCodec).

## Pixel aspect ratio

- Write the VUI sample aspect from `openh264enc` once the `openh264` crate can
  set `bAspectRatioPresent`, and carry the caps ratio through `mfencode`,
  `vtencode`, `mediacodecenc` and `webcodecsencode` into their bitstreams.

## Transforms and effects

- **`textoverlay` font backend:** font-variation axes beyond `wght` on the
  shaped horizontal path (cosmic-text exposes only weight); vertical-mode
  shaping if cosmic-text ever grows writing modes.
- Add a carrier for non-default channel orders when a source needs an
  interleave order outside the per-count `ChannelLayout` convention.

## Metadata (FrameMeta / AnalyticsMeta)

- `NvEnc` AV1 encode (needs RTX 40-series hardware).
- Return `Transform::Encode` from `meta_transform` in `MediaCodecEnc`,
  `MfEncode`, `VtEncode` and `WebCodecsEncode`, so frame metadata (captions,
  HDR10+) reaches a `ccinsert` or `seiinserter` after them. Each needs a run on
  its platform.

## Clock-synchronised presentation

- **KMS vblank reconciliation** in `kmssink`. Validate on a real display.
- **PTP clock polish** (not blocking): a live multi-machine / `ptp4l`-grandmaster
  soak of `PtpClient` (host/root/reference-gear gated); a direct PHC
  (`/dev/ptpN`) read; hardware RX/TX timestamping for uncompressed ST 2110-20
  timing; BMCA/Announce, peer-delay, unicast.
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

- A GUI / tooling introspection surface beyond the text dump.
- `g2g-discover --boxes`: print the KID, IV size and pattern of each `seig`
  entry in an `sgpd`, and each `trun` sample's size, duration, flags and
  composition offset.

## GStreamer element coverage

The GStreamer names `g2g-inspect --gst` still answers with "unknown" or a hint,
grouped by what a port would need. Each line is a future element (or family)
unless it says otherwise.

- **Audio encoders:** `flacenc`, `vorbisenc`, `lamemp3enc` / `twolamemp2enc`,
  `fdkaacenc` on Linux, `webpenc`, `speexenc`, `wavpackenc`, `gsmenc`, `amrnbenc`
  / `voamrwbenc`, `sbcenc`, `lc3enc`, `ldacenc` (Bluetooth codecs pair with
  `a2dpsink` / `avdtpsink` / `avdtpsrc`).
- **Audio decoders:** `speexdec`, `wavpackdec`, `gsmdec`, `amrnbdec` / `amrwbdec`,
  `sbcdec`, `lc3dec`, `musepackdec`, `sfdec`, `gmedec` / `openmptdec` / `modplug`,
  `dvdlpcmdec`, `dsdconvert`, `sirendec` / `isacdec`.
- **Audio parsers:** `dcaparse`, `sbcparse`, `wavpackparse`,
  `vorbisparse`, `theoraparse`, `icydemux` (SHOUTcast metadata in `httpsrc`).
- **Audio filters:** `audiointerleave`, `audiolatency`, `rganalysis` /
  `rgvolume` / `rglimiter`, `bs2b`, `freeverb`, `pitch` / `bpmdetect`,
  `spanplc`, `accurip`, `chromaprint`.
- **Audio visualisers:** `wavescope`, `spacescope`, `spectrascope`, `synaescope`,
  `goom` / `goom2k1`.
- **Video parsers:** `h263parse`, `diracparse`, `jpeg2000parse`,
  `jifmux`, `h264timestamper` / `h265timestamper`, `codec2json`
  (`h2642json` ...).
- **Video codecs:** `openh264enc` / `openh264dec`, `svtav1enc`, `mpeg2enc`,
  `openjpegenc` / `openjpegdec`, `openexrdec`,
  `gdkpixbufdec`, `rsvgdec`, `flxdec`, `vmncdec`,
  `codecalpha` (`alphacombine`, `codecalphademux`,
  `vp8alphadecodebin`), `jp2kdecimator`.
- **Lossless compression:** compress and decompress frames on a worker pool so
  4K capture keeps up (one core compresses 4K NV12 at level 6 in about 180 ms);
  read tiled `uncv`, multi-Y 4:2:2 with sample blocks or higher bit depths,
  and multi-Y 4:1:1.
- **Bayer:** Bayer formats from `libcamerasrc`, and `v4l2src` Bayer capture
  when the driver row stride is under the width rounded up to four pixels.
- **Containers:** `mxfmux`, `asfdemux` / `asfmux` / `asfparse`,
  `rmdemux` / `rademux`, `mpegpsmux`, `mplex`, `atscmux`, `tsparse`,
  `matroskaparse`, `oggparse` / `ogmaudioparse` / `ogmvideoparse` /
  `ogmtextparse` / `oggaviparse`, `3gppmux` / `ismlmux` / `mj2mux` (mp4mux
  brands), `qtmoovrecover`, `avisubtitle`, `pcapparse` /
  `irtspparse`, `bz2enc` / `bz2dec`, `midiparse`.
- **Subtitles / captions:** `ttmlparse` / `ttmlrender`, `assrender`,
  `textrender`, `dvbsubenc`, `dvdsubparse`, `cea608mux` / `cc708overlay`,
  `h264ccinserter` / `h265ccinserter` / `h264ccextractor` / `h265ccextractor`.
- **Line-21 VBI captions:** `line21encoder` / `line21decoder`. Writing the
  waveform means the biphase signal itself (7 clock run-in cycles at 32x the
  line rate, 240 ns rise/fall shaping, a 50 IRE swing) and reading it back means
  a bit slicer with threshold tracking. Both also need a raw-video convention
  that includes the VBI lines: `Caps::RawVideo` here is active picture, and no
  source produces the 720x525 interleaved frame line 21 sits in.
- **Overlays:** `cairooverlay`, `rsvgoverlay`, `gdkpixbufoverlay`, `qroverlay` /
  `debugqroverlay`, `faceoverlay`, `zxing`,
  `objectdetectionoverlay` (vs `analyticsoverlay`).
- **Video transforms:** `interlace`, `ivtc` / `combdetect`, `fieldanalysis`,
  `smpte` / `smptealpha`, `shapewipe`, `alphacolor`, `lcms`,
  `simplevideomark` / `simplevideomarkdetect`,
  `videoframe-audiolevel`, `avwait`, `navigationtest`.
- **Timecode:** add wall-clock, LTC and ST 12 ancillary sources, caption input,
  upstream timecode rate scaling, and timecode bus messages to `timecodestamper`.
- **Flow / bins:** `uritranscodebin` (a URI in, an encoding profile out),
  encoder presets (a named quality / speed set an encoding profile's stream part
  selects, which needs a `preset` property on the encoders first), `autoconvert`
  / `autovideoconvert` / `autodeinterlace` / `autovideoflip`, `switchbin`,
  `insertbin`, `roundrobin`, `playsink` / `streamsynchronizer` (playbin
  internals), `nlecomposition` /
  `nlesource` / `nleoperation` / `nleurisource` and `gessrc` / `gesdemux`
  (editing), `camerabin` / `viewfinderbin` / `wrappercamerabinsrc`, `bin` /
  `pipeline` as launch keywords, `msesrc`.
- **IPC:** `proxysink` / `proxysrc`, `intervideosink` / `intervideosrc` /
  `interaudiosink` / `interaudiosrc` / `intersubsink` / `intersubsrc`.
- **Network:** `curlhttpsrc` and the `curl*sink` uploaders, `souphttpclientsink`, `giosrc` /
  `giosink` / `giostreamsrc` / `giostreamsink`, `shout2send`, `sctpenc` /
  `sctpdec` outside WebRTC, `multifdsink` / `multisocketsink` / `socketsrc`,
  `netsim`, `avtp*` (IEEE 1722), `rtspwms`, `asteriskh263`, `aesenc` / `aesdec`.
- **Devices:** `dvbsrc` / `dvbbasebin`, `dvdreadsrc` / `rsndvdbin`, `cdparanoiasrc`
  / `cdiocddasrc`, `dc1394src`, `rfbsrc`, `uvch264src` / `uvch264mjpgdemux`,
  `uvcsink`, `v4l2sink`, `v4l2radio`, `fbdevsink`, `osssrc` / `osssink` /
  `oss4src` / `oss4sink`, `openalsrc` / `openalsink`, `alsamidisrc`,
  `vaapisink` / `vaapipostproc` / `vapostproc` / `vacompositor` /
  `vadeinterlace` / `vaapidecodebin`.
- **Debug:** `fakevideodec`, `testsink` / `testsrcbin` / `videocodectestsink`,
  `clockselect`, `compare`, `cpureport`, `navseek`, `pushfilesrc`,
  `flitetestsrc` / `festival`, `ssdobjectdetector`.
- **gst-plugins-rs:** `gifenc` / `gifdec`, `gopbuffer`, `textwrap`,
  `jsongstenc` / `jsongstparse`, `gstregex`,
  `colordetect`, `videocompare`, `uriplaylistbin`, `ndisrc` / `ndisink`,
  `originalbuffersave` / `originalbufferrestore`.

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
