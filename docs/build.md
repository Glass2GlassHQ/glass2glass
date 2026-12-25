# Build and feature reference

Use the [getting started guide](getting-started.md) to install the tools.

## Build

Stable Rust, `resolver = "2"`. MSRV 1.96, except `g2g-core`, `g2g-mcu`,
`g2g-mcugen`, and `g2g-plugin`, which build on 1.86 so a vendor-pinned
toolchain can consume the portable core (see `STABILITY.md`). In a clone:

```sh
cargo check --workspace          # workspace default features
cargo test  --workspace          # workspace default tests
cargo clippy --workspace --all-targets
```

Check the portable crates separately to avoid workspace feature unification.

```sh
cargo check -p g2g-core --no-default-features
cargo check -p g2g-plugins --no-default-features
```

### Feature-gated elements

| Element | Feature | Platform / system dep |
| :--- | :--- | :--- |
| `RtspSrc` (video) / `RtspSrcN` (video + audio, plus the ONVIF analytics metadata track under `onvif-metadata=true`) | `rtsp` | retina |
| `RtspClientSink` (`rtspclientsink`: publishes H.264 / H.265 + AAC / Opus to an RTSP or RTSPS server with ANNOUNCE / RECORD, TCP-interleaved or UDP, Basic / Digest auth, RTCP sender reports, keepalive, reconnect) | `rtsp-client-sink` | none |
| `RtspServerSink` (serves the pipeline's H.264, and an ONVIF metadata track on a second pad, to RTSP players) / `RtspServerSrc` (`rtspserversrc`: records a publisher's H.264 / H.265, plus its AAC on a second pad in sync by RTCP sender reports, over UDP or TCP-interleaved) / `RtspServerSrcN` (one video publisher per pad, concurrently) | `rtsp-server` | none |
| `OnvifSrc` (camera discovery + stream-URI resolution) / `OnvifMetadataParse` / `OnvifMetadataCombiner` / `RelationMeta2OnvifMeta` / `OnvifMetadataExtractor` | `onvif` | reqwest + roxmltree |
| `H264Parse` | (default) | none |
| `FfmpegVideoDec` (software / `NvdecCuvid` / `NvdecCuda` / `Vaapi`) | `ffmpeg` | Linux or macOS + libavcodec, or Windows + shared FFmpeg via `FFMPEG_DIR`. Hardware backends depend on the OS and FFmpeg build. |
| `FfmpegVideoEnc` (`x264enc`, `ffmpegenc`), and `vah264enc` / `vah265enc` / `vaav1enc` on VA-API GPUs | `ffmpeg` | Linux or macOS + libavcodec, or Windows + shared FFmpeg via `FFMPEG_DIR`. VA-API encoding requires the Linux GPU driver. |
| `OpenH264Dec` / `OpenH264Enc` (`openh264dec` / `openh264enc`, `num-slices` encodes the slices on separate threads) | `openh264` | Linux, OpenH264 built from source |
| `LameMp3Enc` (`lamemp3enc`, MP3 at constant, average or variable bitrate) | `mp3-encode` | none to build; loads `libmp3lame` at run time and fails without it |
| `AacDec` / `MpegAudioDec` (`aacdec` / `mpegaudiodec`, AAC-LC and MP2 / MP3 in pure Rust via symphonia) | `aac-decode`, `mpeg-audio-decode` | none |
| `MpeghDec` / `MpeghUiManager` (`mpeghdec` / `mpeghuimanager`: MPEG-H 3D Audio from MP4 `mha1` / `mhm1` or MPEG-TS, decoded to a CICP speaker layout with loudness and DRC control, and user interactivity through ActionEvent XML) | `mpegh` | Linux + Fraunhofer's mpeghdec built from source (see [MPEG-H](#mpeg-h)) |
| AVI / QuickTime / Matroska streams g2g has no caps type for (Cinepak, Indeo, Ut Video, QuickTime RLE, ADPCM, MACE, ...), demuxed under their container tag and decoded by `ffmpegdec` / `ffmpegaudiodec` | `ffmpeg-long-tail` | Linux, macOS, or Windows + libavcodec + libavformat |
| `MfDecode` / `MfEncode` / `MfAacEncode` / `MfAacDecode` | `mf-decode`, `mf-encode`, `mf-aac` | Windows + Media Foundation |
| `D3D12H264Dec` / `D3D12H265Dec` / `D3D12Av1Dec` (`d3d12h264dec`: 8-bit 4:2:0 H.264, `d3d12h265dec`: H.265 Main and Main 10, `d3d12av1dec`: AV1 Main in 8 and 10 bits, on the D3D12 video decode API, zero-copy NV12 or P010 wgpu textures or system memory) | `d3d12-decode` | Windows + a GPU with D3D12 video decode |
| `V4l2SlH264Dec` (`v4l2slh264dec`: 8-bit 4:2:0 H.264 on a V4L2 stateless decoder such as Hantro, zero-copy NV12 dma-bufs or system memory) | `v4l2` | Linux + a stateless decoder with a media controller |
| `V4l2SlH264Enc` / `V4l2SlVp8Enc` (`v4l2slh264enc` / `v4l2slvp8enc`: NV12 or YUY2 to H.264 or VP8 at a constant quantizer or bitrate on a V4L2 stateless encoder such as Hantro H1, dma-bufs imported with no copy) | `v4l2` | Linux + a stateless encoder with ST's downstream encode controls |
| `VtDecode` / `VtEncode` (H.264 / H.265, H.265 with alpha from BGRA, zero-copy `CVPixelBuffer` output via `cv-output`) | `vtdecode`, `vtencode` | macOS + VideoToolbox |
| `AtEnc` (`atenc`: PCM to ADTS AAC-LC, mono or stereo) | `audiotoolbox-aac` | macOS + AudioToolbox |
| `MediaCodecDec` (H.264 / H.265, zero-copy GPU output via `with_gpu_output`) | `mediacodec`, `mediacodec-wgpu` | Android + NDK MediaCodec (+ wgpu / Vulkan for GPU output) |
| `WaylandSink` (the compositor's `wl_shm` formats from system memory, its linear dma-buf formats zero-copy) | `wayland-sink` | Linux + Wayland |
| `KmsSink` | `kms-sink` | Linux + libdrm, needs DRM master / tty |
| `D3D11Sink` (`d3d11videosink`: owns its window, any raw format from system memory or zero-copy NV12 from D3D11 textures) | `d3d11-sink` | Windows |
| `MetalVideoSink` (zero-copy from `CVPixelBuffer`) | `metal-sink` | macOS + Metal |
| `WgpuPresentSink` (`wgpusink`: owns its Wayland or Win32 window, presents GPU-resident frames with no upload) | `wgpu-present` | Linux + Wayland, or Windows |
| `NvDec` (native NVDEC H.264 / H.265 / VP9 / AV1 to CUDA NV12 or 10-bit P010) | `nvdec` | Linux or Windows + NVIDIA driver (libnvcuvid / nvcuvid.dll) |
| `NvEnc` (native NVENC CUDA NV12 / P010 to H.264 / H.265, incl. HEVC Main 10) | `nvenc` | Linux or Windows + NVIDIA driver (libnvidia-encode / nvEncodeAPI64.dll) |
| `CudaDownload` (CUDA to System), `CudaUpload` (System to CUDA, offering pinned host buffers upstream) | `cuda` | Linux or Windows + NVIDIA driver (libcuda / nvcuda.dll) |
| `HipUpload` (System, CUDA or a dma-buf to HIP, offering pinned host buffers upstream and importing linear dma-bufs on AMD on Linux), `HipDownload` (HIP to System or CUDA) | `hip` | Linux + ROCm (libamdhip64) or Windows + the AMD driver (amdhip64), or the NVIDIA driver on either |
| `HipConvertScale` (`hipconvertscale`: format conversion, scaling and `video-direction` rotation on HIP, including planar and float RGB for model input; `hipconvert` and `hipscale` do one of the two) | `hip` | Linux + ROCm (libamdhip64, libhiprtc) or Windows + the HIP SDK (amdhip64, hiprtc), or NVIDIA on either (CUDA driver, nvrtc) |
| `HipCompositor` (`hipcompositor`: picture-in-picture and grids of Hip inputs in any `hipconvertscale` format, on the GPU) | `hip` | Linux + ROCm (libamdhip64, libhiprtc) or Windows + the HIP SDK (amdhip64, hiprtc), or NVIDIA on either (CUDA driver, nvrtc) |
| `WgpuDownload` (`wgpudownload`: wgpu texture or buffer to System), `WgpuUpload` (`wgpuupload`: System to wgpu buffer) | `wgpu-sink` | wgpu adapter |
| `VulkanDownload` (`vulkandownload`: Vulkan image to System) | `vulkan-video` | Linux or Windows + a Vulkan Video decoder |
| `WgpuBayer2Rgb` (`wgpubayer2rgb`: system-memory Bayer to an RGBA wgpu texture, the same output as `bayer2rgb`) | `wgpu-sink` | wgpu adapter |
| `CudaGlSink` (CUDA-GL present), `CudaKmsSink` (CUDA-GL on KMS) | `cuda-gl`, `cuda-kms` | Linux + NVIDIA + EGL + GL (+ libdrm for KMS) |
| `CudaToWgpu` / `WgpuToCuda` (zero-copy bridge) | `cuda-wgpu` | Linux + NVIDIA + Vulkan |
| `UdpSink` (`udpsink2` alias) + H.264 / Opus RTP packetizer, or raw datagrams (`multiudpsink` / `multiudpsink2` `clients=`) | `udp-egress` | none |
| `UdpSrc` (`udpsrc2` alias: H.264 / H.265 / Opus / AAC (RFC 3640 or RFC 6416 MP4A-LATM, from an SDP) RTP ingest + jitter buffer + RTCP / NACK, or raw MPEG-TS datagrams; batched reads, GRO, kernel timestamps, source-specific multicast on several interfaces, a `ReceiveTimeout` bus message after `timeout` with no data) | `udp-ingress` | none |
| `SrtpEnc` / `SrtpDec` (RFC 3711 / RFC 7714 SRTP and SRTCP, per-SSRC receive contexts) | `srtp` | none |
| `DtlsSrtpEnc` / `DtlsSrtpDec` (DTLS-SRTP handshake over the media socket keys SRTP) | `dtls-srtp` | none |
| `SrtSrc` / `SrtSink` (SRT caller, listener and rendezvous, AES-128 / 192 / 256 via `passphrase` and `pbkeylen`, gst's `uri`, a listener that accepts callers by `streamid`) | `srt` | none |
| `RistSink` / `RistSrc` (RIST Simple Profile: MPEG-TS over RTP with NACK retransmission) | `rist` | none |
| `TcpServerSrc` / `TcpClientSrc` / `TcpServerSink` / `TcpClientSink` | `tcp` | none |
| `HttpServerSink` (`httpserversink`: streams MPEG-TS, fMP4 or Matroska to HTTP clients, a late client starting at the next keyframe) | `http-server` | none |
| `IcecastSink` (`icecastsink`: MP3, AAC, FLAC or Ogg audio to an Icecast mount over `ice+http` or `ice+https`, reconnecting with the stream headers resent) | `icecast` | url, rustls |
| `ShmSink` / `ShmSrc` (GStreamer's `shm` protocol: shared-memory frames + unix control socket; on Windows a named pipe + file mapping between g2g processes) | `shm` | Linux, Windows |
| `UnixFdSink` / `UnixFdSrc` (GStreamer's `unixfd` protocol: memfd / dma-buf descriptors over a unix socket) | `unixfd` | Linux |
| `IpcPipelineSink` / `IpcPipelineSrc` (run part of a graph in a child process over a socket descriptor, the child following the parent's state, everything it sends validated) | `ipcpipeline` | unix |
| `RtmpSrc` (RTMP publisher ingest) | `rtmp` | none |
| `WebRtcSink` (WHIP egress) / `WebRtcWhepSrc` (WHEP ingest), H.264 / VP8 / VP9 / H.265 / AV1 + Opus: ICE / DTLS / SRTP, trickle ICE + ICE restart, WHIP reconnect, NACK / RTX, live stats handle | `webrtc` | str0m (rust-crypto) + reqwest |
| `WhipServerSrc` (WHIP server ingest: a browser or `webrtcsink` publishes into the graph, CORS, trickle ICE, ICE restart, HTTPS, a pad pair per publisher, live stats handles) | `webrtc` | str0m |
| `WebRtcDataSrc` / `WebRtcDataSink` (P2P data channels on SCTP) | `webrtc` | str0m |
| `MoqtSink` (MoQ Transport draft-16/18 publisher: fMP4 to groups / objects over WebTransport, subgroup streams or datagrams) | `moqt` | web-transport-quinn |
| `MoqtSrc` (MoQ Transport draft-16/18 subscriber: catalog read, stream + datagram reassembly to fMP4, or a moq.dev `.hang` broadcast's H.264 / H.265 video) | `moqt` | web-transport-quinn, serde_json |
| `LiveKitSink` (publish into a LiveKit room: JWT + protobuf signalling) | `webrtc-livekit` | + tokio-tungstenite |
| `LiveKitDataSink` / `LiveKitDataSrc` (LiveKit user data packets as a data-only room participant: topic, reliable or lossy, destination identities) | `webrtc-livekit` | + tokio-tungstenite |
| `KvsWebRtcSink` / `KvsWebRtcSrc` (Amazon Kinesis Video Streams WebRTC signalling: SigV4-signed WebSocket, master answers a viewer's offer, TURN from the service) | `webrtc-kvs` | + tokio-tungstenite + serde_json + base64 |
| `JanusVrSink` / `JanusVrSrc` (publish into or subscribe from a Janus VideoRoom: JSON WebSocket signalling, keepalive, unpublish + leave on EOS) | `webrtc-janus` | + tokio-tungstenite + serde_json |
| `aesenc` / `aesdec` (AES-CBC over any stream, the format of `openssl enc` with `per-buffer-padding=false`) | `aes` | none |
| `HttpSrc` (HTTP(S) byte-stream source, its format read from the `Content-Type`) | `http-src` | reqwest |
| `HttpClientSink` (`httpclientsink`, gst's `souphttpclientsink`: sends a byte stream with PUT requests, Basic or Digest authentication) | `http-client-sink` | reqwest |
| `HlsSrc` (TS + fMP4 / CMAF, live, LL-HLS parts + blocking reload, AES-128 / SAMPLE-AES, a warning when a live playlist stops updating) | `hls` | reqwest + aes |
| `DashSrc` (`SegmentTemplate` / `SegmentTimeline`, live, CMAF chunked low latency) | `dash` | reqwest + roxmltree |
| `V4l2Src` | `v4l2` | Linux + V4L2 (`/dev/videoN`) |
| `WasapiSink` / `WasapiSrc` | `wasapi-sink`, `wasapi-src` | Windows |
| `AlsaSink` | `alsa-sink` | Linux + libasound at run time |
| `PulseSink` | `pulse-sink` | Linux + libpulse |
| `PipeWireSink` / `PipeWireSrc` (audio) | `pipewire` | Linux + libpipewire |
| `PipeWireVideoSrc` (video capture, `io-mode=mmap` or `dmabuf`) | `pipewire` | Linux + libpipewire |
| `PipeWireVideoSink` (`pipewirevideosink`: publishes video as a PipeWire camera node that other applications capture from) | `pipewire` | Linux + libpipewire |
| `PipeWireVideoSrc portal=true` (screen capture via xdg-desktop-portal) | `portal` | Linux + libpipewire + a desktop portal |
| `XImageSrc` (`ximagesrc`: X11 screen, region or window capture over MIT-SHM, with the pointer drawn in) | `x11` | Linux + an X server |
| `WaylandDisplaySrc` (`waylanddisplaysrc`: a headless Wayland compositor that apps connect to, producing its picture as RGBA frames, a dma-buf from a GPU render node or system memory, and taking keyboard and pointer input) | `display` (in `g2g-wayland-display`, unpublished) | Linux + libpixman + libgbm |
| `DeckLinkVideoSink` / `DeckLinkAudioSink` / `DeckLinkVideoSrc` / `DeckLinkAudioSrc` (SDI output and synchronized video and PCM capture for Blackmagic Design DeckLink) | `decklink` | Linux + a C++ compiler at build, the Desktop Video driver at run time |
| `MfVideoSrc` (camera) | `mf-video-src` | Windows + Media Foundation |
| `Av1Enc` (pure-Rust `rav1e`) | `av1-encode` | none |
| `VpxEnc` (VP8 / VP9 via libvpx, in the Linux, macOS and Windows release binaries) | `vpx` | libvpx, libclang at build |
| `SvtAv2Enc` (`svtav2enc`: AV2 from 8 or 10 bit 4:2:0, 4:2:2 and 4:4:4, for recording rather than live use) | `svt-av2` | SVT-AV2 built from source (below), libclang at build |
| `Dav2dDec` (`dav2ddec`: AV2 to 8 or 10 bit 4:2:0, 4:2:2 and 4:4:4) | `dav2d` | dav2d built from source (below), libclang at build |
| `MjpegDec` / `MjpegEnc` (pure Rust) | `mjpeg`, `mjpeg-encode` | none |
| `PngDec` / `PngEnc` (pure Rust) | `png` | none |
| `WebPDec` (lossy + lossless, pure Rust) | `webp` | none |
| `GifEnc` / `GifDec` (animated GIF, pure Rust) | `gif` | none |
| `VideoCompare` (perceptual hash distance between streams, posted on the bus) | `videocompare` | none |
| `TextWrap` (`textwrap`: text cues broken into lines, pure Rust) | `text-wrap` | none |
| `TextRegex` (`regex`: regular expression replacement in text cues, pure Rust) | `text-regex` | none |
| `JsonGstEnc` / `JsonGstParse` (`jsongstenc`, `jsongstparse`: timed JSON as lines, pure Rust) | `json-lines` | none |
| `ColorDetect` (dominant color of each picture, posted on the bus) | `colordetect` | none |
| `Jpeg2000Dec` / `Jpeg2000Enc` (`jpeg2000dec`, `jpeg2000enc`, pure Rust) | `jpeg2000` | none |
| `OpenExrDec` (`openexrdec`, OpenEXR to 16-bit or 8-bit RGBA, pure Rust) | `openexr` | none |
| `QrOverlay` / `DebugQrOverlay` (a text or a description of each frame as a QR code on the video) | `qroverlay` | none |
| `RsvgDec` / `RsvgOverlay` (SVG to RGBA, and SVG over the video, pure Rust) | `svg` | none |
| `Zxing` (reads barcodes and posts them on the bus) | `zxing` | none |
| `ObjectDetectionOverlay` (detection boxes as gst draws them) | `analytics` | none |
| `AnalyticsOverlay` (CPU) / `VelloAnalyticsOverlay` (GPU) (detection boxes, segmentation masks, ROIs) / `WgpuSink` | `analytics`, `vello-overlay`, `wgpu-sink` | wgpu (GPU variants) |
| `H264SeiInserter` / `H265SeiInserter` (write a frame's SEI user data metadata into its access unit) | `metadata` | none |
| `Tracker` (ByteTrack: a persistent track id on each detection) | `analytics` | none |
| `MetaSink` / `MetaReplay` (one JSON line per frame: detections, blobs, text; replay onto frames) / `AnalyticsAlert` (rules, cooldown, `alert` blob, webhook) / `AlertRecorder` (a clip around each alert) | `analytics-json` | none |
| `MqttSink` (the same record per frame, published to an MQTT topic) / `MqttSrc` (each message on a topic filter as a text frame) | `mqtt` | none |
| `EmbeddingSink` (sqlite index of embedding vectors, searchable from `pyml-mcp`) | `embedding-index` | none (sqlite bundled) |
| `VelloTextOverlay` (subtitle cues drawn on the GPU, `WgpuTexture` out) | `vello-text-overlay` | wgpu |
| `OrtInference` (+ CUDA / TensorRT / DirectML / OpenVINO / ROCm / MIGraphX EPs, and Windows ML's catalog providers such as TensorRT-RTX, `execution-provider=` on the launch line; a GPU tensor from `wgpupreprocess` on CUDA, MIGraphX or TensorRT-RTX, or `RGBP_F32LE` from `hipconvertscale` on CUDA or MIGraphX) | `ort`, `cuda`, `tensorrt`, `directml`, `openvino`, `rocm`, `migraphx`, `winml`, `ort-cuda-wgpu`, `ort-winml-wgpu`, `ort-hip-wgpu`, `ort-hip` (in `g2g-ml`) | onnxruntime (`openvino` / `rocm` / `migraphx` register only on an ONNX Runtime built with them, `winml` loads the Windows ML runtime DLLs beside the executable on Windows 11 24H2) |
| `ExecutorchInference` (a `.pte` model on ExecuTorch's portable CPU kernels) | `executorch` (in `g2g-ml`) | ExecuTorch 1.5.1 static libs (`tools/executorch-build.sh`, `EXECUTORCH_RS_EXECUTORCH_LIB_DIR`) |
| `OvxInference` (a network binary graph `.nb` on a VeriSilicon NPU, such as the STM32MP257's) | `openvx` (in `g2g-ml`, Linux) | the board's `libOpenVX.so.1`, loaded at run time |
| `BurnInference` (linear layer, or an ONNX topology imported by `burn-onnx` codegen) | `burn` (in `g2g-ml`) | wgpu (Vulkan / Metal / DX12) |
| `WhisperTranscribe` (16 kHz mono f32 in, timed text segments out, whisper.cpp) | `whisper`, `whisper-cuda`, `whisper-vulkan` (in `g2g-ml`) | whisper.cpp built from source (cmake, libclang), plus nvcc or the Vulkan headers and `glslc` for the GPU features |
| `LlamaChat` (one chat turn per text frame on a GGUF model, llama.cpp; `history-turns` keeps a conversation, `reset` clears it) | `llama`, `llama-cuda`, `llama-vulkan` (in `g2g-ml`) | llama.cpp built from source (cmake, libclang), plus nvcc, or the Vulkan headers, `glslc` and SPIRV-Headers, for the GPU features |
| `WgpuPreprocess` (NV12 / YUYV system bytes, a dma-buf, or a GPU texture in, NCHW tensor out) | `wgpu`, `dmabuf-wgpu`, `mediacodec-wgpu` (in `g2g-ml`) | wgpu (Vulkan for the dma-buf import) |
| Embassy / RTOS pool + clock | `embassy`, `embassy-link` | none |
| Browser elements | `web`, `web-codecs` | `wasm32-unknown-unknown` |

`alsasink`, `pulsesink` and `pipewiresink` (with `slave-method=skew`), and
`wasapisink`, `coreaudiosink` and the AAudio sink, follow a pipeline clock they
do not provide by skipping or inserting samples. The last three also offer their
own playout clock. `alsasink`, `pulsesink`, `pipewiresink` and `wasapisink`
switch device while playing and take `continue-on-error`.

### In the default `no_std + alloc` build

`g2g-inspect` lists every registered element. By group:

| Group | Elements |
| :--- | :--- |
| Container demuxers and muxers | `qtdemux` / `mp4mux` / `3gppmux`, `tsdemux` / `mpegtsmux` / `atscmux` (188, 192 and 204-byte packets in, constant bitrate out), `matroskademux` / `matroskamux`, `flvdemux` / `flvmux` / `eflvmux` (Enhanced RTMP H.265, AV1 and VP9 video, Opus, FLAC, AC-3 and E-AC-3 audio, and multitrack audio and video), `oggdemux` / `oggmux`, `avidemux` / `avimux`, `mxfdemux` / `mxfmux` (OP1a with H.264, MPEG-2, JPEG 2000, ProRes or VC-3 pictures, or D-10), `fmp4demux`, `mpegpsdemux` / `mpegpsmux`, `multipartdemux` / `multipartmux`, `y4mdec` / `y4menc`, `aiffparse` / `aiffmux`, `auparse` / `avmux_au` |
| Bitstream parsers | `h264parse`, `h265parse`, `aacparse`, `mpegaudioparse` + `id3demux` / `apedemux`, `ac3parse`, `ac4parse`, `dcaparse`, `wavpackparse`, `amrparse`, `opusparse`, `vorbisparse`, `vp8parse`, `vp9parse`, `av1parse`, `av2parse`, `jpegparse`, `pngparse` |
| Headerless framers | `rawvideoparse` / `rawaudioparse`: a `.yuv` / `.pcm` dump cut into buffers from declared properties |
| Bayer sensors | `bayer2rgb` / `rgb2bayer` (byte for byte as in GStreamer); `v4l2src` and `rawvideoparse` carry `video/x-bayer` |
| Packet captures | `pcapparse`: the UDP and TCP payloads of a libpcap file, filtered by `src-ip`, `src-port`, `dst-ip` and `dst-port` |
| GStreamer Data Protocol | `gdppay` / `gdpdepay`: buffers, caps and segments in a byte stream that GStreamer's `gdppay` / `gdpdepay` read and write; `filesrc` types a GDP file by the caps in its first packets, and `tcpclientsrc` / `tcpserversrc` take it from their `caps` property |
| Lossless compression | `zlibcompress` / `zlibdecompress`, `deflatecompress` / `deflatedecompress`, `brotlicompress` / `brotlidecompress`: any stream compressed buffer by buffer, its caps kept as `original-caps`; `decodebin` plugs the decompressor. `mp4mux` / `qtdemux` store raw, Bayer and compressed video as ISO/IEC 23001-17 `uncv` |
| Audio codecs | G.711 `mulawenc` / `mulawdec`, `alawenc` / `alawdec`, IMA ADPCM `adpcmenc` / `adpcmdec`; `flacenc` (16 and 24-bit, 1 to 8 channels) |
| Video transforms | `videoscale`, `videorate`, `imagefreeze`, `videocrop`, `videoflip`, `videobalance`, `videobox`, `colorspace`, `alpha`, `gamma`, `deinterlace`, `interlace`, `ivtc`, `combdetect`, `fieldanalysis`, `smpte`, `smptealpha`, `shapewipe`, `alphacolor`, `timeoverlay`, `aspectratiocrop`, `gaussianblur`, `videomedian`, `smooth`, `coloreffects`, `chromahold`, `zebrastripe`, `videodiff`, `solarize`, `chromium`, `dilate`, `dodge`, `exclusion`, `burn` |
| Audio transforms | `audioconvert` (`dithering` and `noise-shaping` on bit-depth reduction), `audioresample` (windowed sinc, `quality` 0 to 10), `audiorate`, `audiomixer`, `interleave`, `audiointerleave`, `deinterleave`, `scaletempo`, `volume`, `audiopanorama`, `audioamplify`, `audioecho`, `audiodynamic`, `audiowsinclimit`, `audiocheblimit`, `audiochannelmix`, `audiomixmatrix`, `stereo`, `audiofirfilter`, `audioiirfilter`, `removesilence`, `audiobuffersplit`, `speed`, `audioreverse`, `equalizer-3bands`, `rganalysis`, `rgvolume`, `rglimiter` |
| Audio analysis | `level`, `ebur128`, `cutter`, `spectrum` |
| Telemetry | `klvdecode` (MISB ST 0601 / STANAG 4609) |
| Ad markers | SCTE-35 splice sections pass from `tsdemux` to `mpegtsmux scte-35-pid` and to `dashsink splice-periods` and `scte-35` |
| Broadcast ancillary data | SMPTE ST 2038 (`meta/x-st-2038`) passes from `tsdemux stream=st2038` to `mpegtsmux` |
| HLS timed metadata | ID3 tags (`meta/x-id3`) pass from `tsdemux stream=id3` to `mpegtsmux` |
| JPEG XS in MPEG-TS | `mpegtsmux` writes and `tsdemux stream=jpegxs` reads the `JXS_video_descriptor` carriage gst uses |
| MPEG-TS packet alignment | `tsparse` cuts a TS into buffers of `alignment` whole packets and stamps them from the PCR (`filesrc ... ! tsparse alignment=7 set-timestamps=true ! clocksync ! udpsink ...` sends a file in real time), and `tsparse name=p p.program_2 ! ...` sends one program of a multi-program stream |
| Live MPEG-TS clock | `mpegtslivesrc` paces a live TS pipeline on the sender's PCR (`udpsrc ... ! mpegtslivesrc ! tsdemux`, or gst's `mpegtslivesrc source="udpsrc ..."`) |
| WebM alpha | `matroskademux ! codecalphademux name=a a.src ! <decoder> ! videoconvert ! c.sink a.alpha ! <decoder> ! c.alpha alphacombine name=c ! ...` decodes VP8 and VP9 with alpha to A420 (`metadata` feature) |
| Subtitles and captions | bitmap decoders `vobsubdec` (alias `dvdsubdec`), `dvbsubdec`, `pgsdec` with `subpictureoverlay` to blend their cues onto video, `teletextdec`, `subparse`, `srtenc`, `webvttenc`, `ttmlenc`, `ccextract` / `cccombiner`, `ccinsert` (text to CEA-608 pop-on or roll-up captions in H.264 / H.265 SEI), `ccconverter` (between cc_data, CDP, S334-1A, and raw CEA-608), `cctost2038anc` / `st2038anctocc` (captions in SMPTE ST 2038), `st2038ancdemux` / `st2038ancmux`, `st2038combiner` / `st2038extractor` (ST 2038 on video frames) |
| Flow control and debug | `concat`, `input-selector`, `output-selector`, `roundrobin` (each buffer to the next branch in turn), `framesplit` / `framemerge` (one stream split across branches by which has room, then put back in order), `valve`, `fakesrc`, `fdsrc`, `fdsink`, `watchdog`, `capssetter`, `taginject`, `rndbuffersize`, `errorignore`, `breakmydata`, `chopmydata`, `checksumsink`, `fakevideosink`, `fakeaudiosink`, `progressreport` |
| Composition and DSL | `compositor` (pad `operator` and `sizing-policy`, as on every compositor), the tag system, `parse_launch` |

### Added by the `std` build

| Element | What it does |
| :--- | :--- |
| `clockoverlay`, `fpsdisplaysink` | |
| `multifilesink` / `multifilesrc` | image sequences (`imagesequencesrc` when it stamps a framerate) |
| `splitfilesrc` | the parts of a cut recording read as one byte stream |
| `dataurisrc` | a `data:` URI's payload |
| `jpeg2000parse` | JPEG 2000 codestreams cut out of a byte stream or a JP2 file |
| `vobsubsrc` | a DVD subtitle `.idx` / `.sub` sidecar pair |
| `splitmuxsink` | segmented recording, `muxer=mp4\|matroska\|mpegts` |
| `splitmuxsrc` | plays a `splitmuxsink` recording's parts as one stream |
| `edlsrc uri="edl://..." stream=0 media=video` | plays the video or audio of one stream of an mpv EDL timeline, its segments decoded back to back |
| `togglerecord` | starts and stops several streams together on the main stream's keyframes: one element per stream joined by `group=`, `main=true` on the one that decides |
| `avwait` | drops video and audio until a timecode or a running time, and again after the end: `video ! w.vsink  audio ! w.asink  avwait name=w ...  w.vsrc ! ...  w.asrc ! ...` (`metadata` feature) |
| `videoframe-audiolevel` | posts the audio level during each video frame on the bus, linked like `avwait` |
| `hlssink` | HLS packaging, segment files plus an `.m3u8` playlist, fed by `mpegtsmux` or `mp4mux`. `single-media-file` writes one file addressed by byte range. With the `http-server` feature, `http-port` also serves them over HTTP |
| `fallbackswitch` | forwards the highest-priority input still delivering, input 0 being primary |
| `fallbacksrc uri=X` | wraps `fallbackswitch` around a URI's decode chain, rebuilds the source when it dies, and reports each restart on the bus. On its own it carries every stream kind in the container through a switch and a sink of its own |
| `netsim` | drops, duplicates, delays and rate-limits packets to imitate a bad network |
| `livesync` | keeps a stalling live input's output going by repeating the last video frame or filling audio silence |

## System dependencies

Cargo features select elements and their dependencies. Install the system
libraries needed by the features you build. The native network transports use
rustls for TLS.

| Distro | Decoder (`ffmpeg`) | Wayland sink | KMS sink |
| :--- | :--- | :--- | :--- |
| Fedora | `ffmpeg-devel` (RPM Fusion) or `ffmpeg-free-devel` | `wayland-devel libxkbcommon-devel` | `libdrm-devel` |
| Debian / Ubuntu | `libavcodec-dev libavformat-dev libavutil-dev libswscale-dev` | `libwayland-dev libxkbcommon-dev` | `libdrm-dev` |
| Arch | `ffmpeg` | `wayland libxkbcommon` | `libdrm` |

Each of these features also needs `pkg-config` and a C compiler to build:
`pkgconf-pkg-config gcc` on Fedora, `pkg-config build-essential` on Debian /
Ubuntu, `pkgconf base-devel` on Arch.

`opus` builds libopus from source with cmake, and `openh264` builds OpenH264
with the C++ compiler. Both add their x86 assembly when `nasm` is installed.

USAC (xHE-AAC) decode needs libavcodec 62 (ffmpeg 8) or later.
Software H.264 encoding through `x264enc` or `ffmpegenc backend=software`
requires FFmpeg built with libx264. The bundled LGPL FFmpeg leaves out libx264.

`ffmpegvaapidec` also needs the GPU's VA-API driver at runtime.

`cuda`, `nvdec` and `nvenc` need no NVIDIA libraries at build time. They load
`libcuda`, `libnvcuvid` and `libnvidia-encode` (`nvcuda.dll`, `nvcuvid.dll`,
`nvEncodeAPI64.dll` on Windows) when the element starts, and an element whose
library is missing reports which one. `Backend::NvdecCuvid` /
`Backend::NvdecCuda` need an `ffmpeg` build with cuvid support.

The loopback RTSP relay is `mediamtx`, run from docker or as a single binary
(see [A standing RTSP feed](validation.md#a-standing-rtsp-feed)).

### MPEG-H

Distros do not package Fraunhofer's mpeghdec, so build it from source. The
`mpegh` feature needs 3.0.2 or later, and the tests pass against r4.0.1. The
build also produces the `mpeghDecoder` program that decodes the reference WAVs.

```sh
git clone --branch r4.0.1 https://github.com/Fraunhofer-IIS/mpeghdec ~/opt/mpeghdec-src
cmake -S ~/opt/mpeghdec-src -B ~/opt/mpeghdec-src/build -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX=$HOME/opt/mpeghdec
cmake --build ~/opt/mpeghdec-src/build --target install
export PKG_CONFIG_PATH=$HOME/opt/mpeghdec/share/pkgconfig LD_LIBRARY_PATH=$HOME/opt/mpeghdec/lib
tools/mpegh-fixtures.sh
cargo test -p g2g-plugins --features std,mpegh --test m2620_mpegh_demux --test m2621_mpeghdec --test m2622_mpeghuimanager
```

### SVT-AV2

No distro packages SVT-AV2, so build it from source. Its API changes between
commits, and the tests pass against the one below.

```sh
git clone https://github.com/AOMediaCodec/SVT-AV2 ~/opt/svt-av2-src
git -C ~/opt/svt-av2-src checkout 641d8b9d7469242a367f874a2303d972f0ec681d
cmake -S ~/opt/svt-av2-src -B ~/opt/svt-av2-src/build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX=$HOME/opt/svt-av2
cmake --build ~/opt/svt-av2-src/build --parallel --target install
export PKG_CONFIG_PATH=$HOME/opt/svt-av2/lib/pkgconfig LD_LIBRARY_PATH=$HOME/opt/svt-av2/lib
cargo test -p g2g-plugins --features svt-av2 --lib svtav2enc
```

`svtav2enc` writes an AV2 OBU stream, which `filesink` saves as a `.obu` file that
libavm's `avmdec` plays and `filesrc ! av2parse` reads back. `mp4mux` and
`matroskamux` take it too.

### dav2d

No distro packages dav2d, and its API has changed since its only release, so
build the commit below. It needs nasm.

```sh
git clone https://code.videolan.org/videolan/dav2d.git ~/opt/dav2d-src
git -C ~/opt/dav2d-src checkout c09df20f6c14bab4488c24f1642a3f42a319c1b1
uvx meson setup ~/opt/dav2d-src/build ~/opt/dav2d-src --buildtype release \
      --libdir lib --prefix $HOME/opt/dav2d
ninja -C ~/opt/dav2d-src/build install
export PKG_CONFIG_PATH=$HOME/opt/dav2d/lib/pkgconfig:$PKG_CONFIG_PATH
export LD_LIBRARY_PATH=$HOME/opt/dav2d/lib:$LD_LIBRARY_PATH
cargo test -p g2g-plugins --features svt-av2,dav2d --lib dav2ddec
```

Without the `svt-av2` feature the tests decode only the two committed streams.

The test streams are CC BY-NC-ND, so `tools/mpegh-fixtures.sh` downloads them
into the gitignored `g2g-plugins/tests/fixtures/mpegh` and the tests skip
without them. `MPEGH_SOURCE` points the script at another source checkout.

## Workspace

| Crate | Role | Profile |
| :--- | :--- | :--- |
| `g2g-core` | Traits, `Frame` / `PipelinePacket`, caps algebra, clock, runner, static element model. | `no_std`, `alloc` optional |
| `g2g-mcu` | Heap-free MCU peripheral elements (SPI display, camera / PCM capture, I2C sensor, UART, G.711 / ADPCM codecs, hardware JPEG / H.264 seams, RTP egress + ingress, jitter buffer, fault-recovery watchdog, TinyML inference with log-mel / resize / int8 preprocessing) over `embedded-hal` and C-callback seams. | `no_std`, no alloc |
| `g2g-mcugen` | Host graph compiler: a declarative MCU graph (YAML / JSON) to a monomorphized heap-free static pipeline. | `std` (host tool) |
| `g2g-plugin` | SDK for dynamically loadable plugins: same-toolchain (`declare_plugin!` + ABI tag) and the frozen C ABI v2 for cross-toolchain Rust and plain-C plugins. | `no_std + alloc` |
| `g2g-plugins` | Sources, sinks, and transforms (RTSP, RTP, HTTP / HLS / DASH / RTMP, V4L2 / PipeWire / MF capture, ffmpeg, VAAPI, MF, VideoToolbox, MediaCodec, Wayland, KMS, WASAPI, ALSA / PulseAudio / PipeWire audio, compositor, Embassy, web), container mux / demux, codec parsers and encoders, the tag system, and the `gst-launch` text DSL. | mixed |
| `g2g-ml` | ORT, Burn, `WgpuPreprocess`, `TensorPostprocess`, multi-stream tensor batcher. | `std` |
| `g2g-bridge` | GStreamer C-FFI bridge. | `std` |
| `g2g-desktop` | Native remote desktop host and client. | Linux and Windows |
| `g2g-wayland-display` | Headless Wayland display for desktop capture. | Linux |
| `g2g-python` | Hosts gst-python-ml elements in-process (embedded CPython via pyo3). | `std` |
| `g2g-capi` | C ABI (cdylib / staticlib + `g2g.h`): pipelines, bus, appsrc / appsink from any language. | `std` |
| `g2g-pyapi` | Python (pyo3) bindings: pipelines, bus, appsrc / appsink. | `std` |
| `g2g-player` | Embeddable player in the style of libmpv: load a URI or launch line, play, pause, seek, observe properties, draw video into the host's OpenGL framebuffer or wgpu texture. | `std` |
| `g2g-uniffi` | Kotlin and Swift bindings (UniFFI): pipelines, bus, appsrc / appsink, and Android display through `surfacesink`. | `std` |

`bevy-g2g` is a standalone crate built from the checkout. It demonstrates
remote rendering and also provides a video playback plugin. See the
[Bevy crate setup](../bevy-g2g/README.md).

## Layout

```
g2g-core/        # traits, runner, solver, frame, caps, clock, static element model
g2g-mcu/         # heap-free MCU peripheral elements over embedded-hal seams
g2g-mcugen/      # host graph compiler: a declarative MCU graph -> a static pipeline (heap-free Rust)
g2g-plugin/      # dynamic-plugin SDK (declare_plugin! + ABI tag)
g2g-plugins/     # all source/sink/transform elements
g2g-ml/          # ORT, Burn, WgpuPreprocess, batcher
g2g-bridge/      # GStreamer C-FFI bridge (libgstglass2glass.so, gstglass2glass.dll)
g2g-desktop/     # native remote desktop host and client
g2g-wayland-display/ # headless Wayland display for desktop capture
g2g-python/      # gst-python-ml element host (embedded CPython)
g2g-capi/        # C ABI (cdylib/staticlib + include/g2g.h, C++ wrapper include/g2g.hpp)
g2g-pyapi/       # Python (pyo3) bindings
g2g-player/      # embeddable playback API
g2g-uniffi/      # Kotlin and Swift bindings (UniFFI) + Android Surface attach
g2g-dotnet/      # C# bindings over g2g-capi (not a cargo crate)
xtask/           # dev-command crate (cargo xtask ci | test --here | size | wasm | bench | ffi-probe)
g2g-bench/       # criterion benchmarks (excluded from the workspace)
bevy-g2g/        # standalone Bevy remote rendering and playback integration
design/          # architecture overview, track documents and open work
DEVTOOLS.md      # developer tooling reference
docs/            # user guides, build reference and GitHub Pages site
```
