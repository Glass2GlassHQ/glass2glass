# Changelog

Pre-release. Work is tracked by milestone (Mn) following the roadmap in `design/TODO.md`.
Versioning and the stability tiers are defined in `STABILITY.md`; `g2g-core` is the
semver-covered surface, the plugin/binding crates are provisional or experimental.

## Unreleased

- M2793: `mp4mux encryption-keys=` and `crypto-period-duration=` rotate the CENC key in-band through `seig` sample groups.
- M2792: `hlssink` writes one key tag per DRM system (Widevine, PlayReady, FairPlay) and `SAMPLE-AES-CTR` for `cenc`, and `hlsmultivariantsink` lists them as session keys.
- M2791: `dashsink` writes `dashif:Laurl` license URLs and PlayReady's `mspr:pro`.
- M2790: `mp4mux encryption-pssh=` writes DRM key servers' `pssh` boxes into the `moov`.
- M2789: `hlssink part-target=` writes LL-HLS parts, and its HTTP server holds blocking playlist reloads.
- M2788: `hlsmultivariantsink` writes an HLS multivariant playlist with audio and WebVTT subtitle renditions.
- M2787: `dashsink profile=on-demand` writes one `sidx`-indexed file per Representation.
- M2786: `dashsink` groups a bitrate ladder into one AdaptationSet and writes WebVTT text sets.
- M2785: `mp4mux cmaf=true` writes text pads as WebVTT (`wvtt`) tracks.
- M2784: `dashsink` writes ContentProtection for encrypted tracks, and `hlssink key-uri=` writes the SAMPLE-AES key tag for `cbcs`.
- M2783: `mp4mux` writes `cenc` and `cbcs` Common Encryption for H.264, H.265, AAC, Opus and AC-3 under one clear key.
- M2782: `dashsink dynamic=true` writes a live MPD after every segment, prunes with `max-files`, and serves over HTTP.
- M2781: `dashsink` packages CMAF track files from `mp4mux cmaf=true` into a static DASH MPD.
- M2780: the project site runs YOLOv8 object detection on a clip or the camera in the browser, with `WebHttpSrc` and a paced `CanvasSink`.
- `whispertranscribe` negotiates its 16 kHz mono f32 input through `audioconvert ! audioresample` with no caps filter.
- M2779: `WgpuSink` presents HDR on a PQ or scRGB surface and replaces `VulkanHdrSink`.
- M2778: `sapsrc` receives the RTP session a SAP announcement describes.
- M2777: `eflvmux` takes gst's `flv-track-mode` as `audio-flv-track-mode` and `video-flv-track-mode`.
- M2776: `flvmux` and `eflvmux` write tags in decode order.
- M2775: `flvdemux` and `eflvmux` carry Enhanced RTMP Opus, FLAC and AC-3 audio.
- M2774: `eflvmux` writes Enhanced RTMP H.265, AV1 and VP9 video and multitrack `video_N` tracks.
- M2773: `flvdemux` reads Enhanced RTMP H.265, AV1 and VP9 video and multitrack `video_N` tracks.
- M2772: the fragmented `mp4mux` writes its `moov` again at EOS with each edit list's duration, so gst trims the Opus end padding.
- M2771: `rtmpsrc location=` plays a stream from an RTMP server, and a bare `rtmp://` URI opening a chain builds it.
- M2770: `file://` URIs are percent-decoded in launch stages, `playbin`, `uridecodebin` and `g2g-discover`.
- M2769: bare `file`, `udp`, `srt`, `rtmp` and `http(s)` URIs are launch stages, a source when they open a chain and a sink when they end one.
- M2768: `wgpupreprocess` takes `vendor` and `device-id` to choose the GPU system-memory frames are uploaded to.
- M2767: `videotensorpreproc` crops wgpu and HIP frames on the GPU, and `orttensorinfer` reads the tensor there.
- wgpu instances are created one at a time, where two threads creating them at once could segfault in the Vulkan loader.
- M2766: `ccinsert` is a launch element with a pop-on or roll-up `mode`.
- M2765: a test carries live whisper words through `ccinsert` roll-up captions and reads them back from H.264.
- M2764: `ccinsert` writes CEA-608 roll-up captions for live text.
- The CEA-608 decoder erases a roll-up row once it scrolls above the 2, 3 or 4 row window, where it kept every row.
- M2763: `whispertranscribe` emits timed words, confirms live words across two passes, and times words by DTW.
- M2762: `crafttensordec` finds text inside detected boxes and places it back on the frame.
- M2761: `analyticsoverlay` captions the frame with recognized text that no box contains.
- M2760: `ctctexttensordec` decodes by CTC prefix beam search by default, with `greedy` still available.
- M2759: `classifiertensordecoder` turns a classifier's scores into classifications of the boxes they were cropped from, which `analyticsoverlay` adds to the box caption.
- M2758: `analyticsoverlay` outlines turned boxes and captions a box with the text read from it, and a CRAFT plus PP-OCRv5 chain reads text end to end.
- M2757: `crafttensordec` turns a CRAFT text detector's score map into upright and turned text boxes.
- M2756: `ctctexttensordec` reads text out of a CTC recogniser's output and ties it to the box it came from.
- M2755: `orttensorinfer` runs an ONNX model on a tensor attached to the frame, at that tensor's own shape.
- M2754: `videotensorpreproc` crops the detections of one class into a batched model input tensor attached to the frame.
- M2753: `AnalyticsMeta` gains a `RecognizedText` node and `NamedTensor` maps each batch row to its source node.
- M2752: `av2parse` splits a raw AV2 `.obu` file into units, reads its size and colour, and times units by display order when the rate is declared.
- M2751: `matroskamux` and `matroskademux` carry AV2 as `V_AV2` with the `av2C` body as `CodecPrivate`.
- M2750: `mp4mux` and `qtdemux` carry AV2 with its colour, after the AOM draft of December 2026.
- `mp4mux` with one fragment per frame starts each fragment at its frame's decode time, where a gap moved one frame late.
- M2749: `ivfdemux` reads AV2, and `svtav2enc` outputs one unit per picture with its exact pts and a rising dts.
- M2748: `dav2ddec` decodes AV2 with dav2d behind the `dav2d` feature.
- M2747: `svtav2enc` encodes AV2 with SVT-AV2 behind the `svt-av2` feature, and `VideoCodec::Av2` is `video/x-av2`.
- `remotewtsink max-bitrate` in `datagrams` mode counts its repair shards, so a link that slows down no longer keeps a long queue.
- `remotewtsink max-bitrate` drops below the rate of a link that slows down within two 250 ms steps, where it counted queued packets as delivered.
- `remotewtsink` succeeds when the receiver process exits at the end of the stream, where it failed after 5 s.
- `remotewtsrc` logs both wire versions when the sender is another release, and a 0.20.0 receiver fails on a newer sender, where it waited forever.
- `remotewtcamerasrc` fails at startup when the sender has no camera of its number, where it waited forever.
- `glsink` keeps playing and closes when its window is hidden, where Mesa blocked it forever.
- `g2g-control-latency --passphrase` lets the robot listen beyond loopback, which it refused before.
- A seek relayed to a follower pipeline by two `ipcpipelinesrc` at once is answered on both, where one waited forever.
- M2746: `remotewtcamerasink` and `remotewtcamerasrc` carry more cameras on a `remotewtsink` connection with shared timestamps and one bitrate target split by `max-bitrate`.
- `remotewtsink` with `max-bitrate` below `min-bitrate` fails at startup instead of panicking once connected.
- M2745: `remotewtcommandsink`, `remotewtsensorsink`, `remotewtdatasink`, `remotewttracksink` and their sources join a `remotewtsink` or `remotewtsrc` connection from a launch line by `connection-name`.
- `appsrc` marks raw frames as keyframes, so `remotewtsink` over a WebSocket no longer drops all its video after one full queue.
- M2744: `nvdec max-display-delay` defaults to 0, so a picture is shown as soon as it decodes.
- M2743: `RemoteWtSrc::open_operator_command_channel` sends commands to `RemoteWtSink` where a newer command replaces an unsent one, and commands sent while disconnected are dropped.
- M2742: `RemoteWtSink::open_sensor_channel` sends timestamped sensor readings to `RemoteWtSrc` where a newer reading replaces an unsent one, and the wire version is 9, so both ends need the same release.
- M2741: `audiotestsrc samplesperbuffer` sets the samples in each buffer.
- M2740: `Media::ImageSequence` plays DPX, TIFF, EXR and BMP frame files in g2g-player with an optional sound file cut at the last frame, through `multifilesrc list=` with time seeking.
- M2739: `SoftwareRenderContext` draws the player's frame, overlay and subtitles into an RGBA buffer on the CPU.
- M2738: the `hip` elements and `ortinfer`'s HIP input run on Windows, on AMD through the HIP SDK and on NVIDIA through CUDA.
- M2737: `ortinfer execution-provider=winmlcg` runs the session on Windows ML's experimental compute graph provider.
- M2736: `wgpucolorconvert` scales to its output caps and `wgpupreprocess` reads RGBA, so a GPU-decoded frame reaches a model of any input size.
- M2735: `ortinfer` waits for `wgpupreprocess`'s D3D12 tensor on the GPU through a shared fence instead of on the CPU.
- M2734: `ortinfer` on `nvtensorrtrtx` reads `wgpupreprocess`'s GPU tensor on Windows with no copy, through shared D3D12 buffers.
- M2733: `ortinfer` loads ONNX Runtime from Windows ML under `winml` and takes the providers its catalog downloads, such as `execution-provider=nvtensorrtrtx`.
- M2732: `ort` moves to 2.0.0-rc.15, still needing ONNX Runtime 1.24 or later, with one ONNX Runtime environment shared by every session.
- M2731: `ortinfer execution-provider=dml` runs the session on DirectML.
- M2730: `sapsink` sends RTP like `udpsink` and announces the stream with SAP.
- M2729: `rtph264depay`, `rtph265depay`, `rtpopusdepay` and six more are standalone elements behind the new `udpsrc caps=` property.
- M2728: `rtph264pay`, `rtph265pay`, `rtpopuspay` and `rtpmp4gpay` are standalone elements emitting the new `Caps::Rtp`, and `udpsink` sends RTP packets instead of payloading.
- M2727: `loop` moves from `udpsrc` to `udpsink` except on Windows, and `udpsink` gains `multicast-iface` and IPv6 multicast and answers to `udpsink2` and `multiudpsink2`.
- M2726: `g2g-desktop` host stops its `--run` app and removes its X display lock on SIGTERM and SIGINT.
- M2725: `wgpusink` creates its wgpu instance while the source connects, so the first frame shows about 200 ms sooner.
- M2724: window sinks drop live frames while their window opens instead of stalling the pipeline behind it.
- M2723: `remotewtsink` slow start no longer ends on the round trip left over from the receiver starting up.
- M2722: `remotewtsrc` keeps its round-trip estimate current, so glass-to-glass figures no longer carry the startup round trip.
- M2721: `g2g-desktop` host and client derive the remotewt passphrase from the token, so the host starts on a non-loopback address again.
- M2720: `nvenc` limits its rate control buffer to two frames, so keyframes stay small.
- M2719: the `g2g-desktop` host opens its encoder at the adaptive bitrate floor.
- M2718: `mfencode` applies bitrate targets from a downstream sink.
- M2717: `remotewtsink` bitrate adaptation starts at `min-bitrate` and doubles until the path congests.
- M2716: encoders apply a bitrate target that answers their first caps push.
- M2715: `remotewtsink` no longer lowers the bitrate target on a datagram link with room to spare.
- M2714: `g2g-control-latency` takes bitrate adaptation and congestion control flags for shaped-link runs.
- M2713: `nvdec` decodes each H.264 and H.265 access unit without waiting for the next one.
- M2712: `remotewtsink max-bitrate` adapts the encoder's bitrate to the QUIC path, and the desktop host turns it on.
- M2711: `nvenc` applies the bitrate target a downstream sink reports.
- M2710: `zenohsrc` and `zenohsink` exchange messages with zenoh and with ROS 2 nodes on rmw_zenoh.
- M2709: `g2g-control-latency` measures the command round trip over `remotewt` on the operator's clock.
- M2708: `remotewtsink` datagram video drops frames on a slow link instead of queueing them.
- M2707: `waylandsink` sizes its window from decoded video caps.
- M2706: The documentation highlights Bevy remote rendering and updates pipeline examples.
- M2705: the docs status section shows when an idle canary stream runs next.
- M2704: `cotsink` converts the ST 0601 timestamp to UTC with the tag 136 leap seconds.
- M2703: `cotsink` takes track course, ground speed and callsign from ST 0601 tags 112, 56 and 59.
- M2702: `Imapb` is checked against jmisb's 2128 ST 1201 test vectors.
- M2701: `vmti` reads the pre-version 4 integer encodings for sets older than ST 0903.4.
- M2700: `cotsink` SPI links to the platform event uid and the cone carries the sensor model.
- M2699: `cotsink` converts MSL heights to ellipsoid heights with EGM96 and drops cone roll.
- M2698: `cotsink` sets SPI ce/le from ST 0601 tags 45/46 and drops cone elevation.
- M2697: `cotsink` fills CoT hae from the ST 0601 ellipsoid height tags when present.
- M2696: the GitHub Pages site adds current quick-start pipelines and feature highlights.
- M2695: the README adds an ONNX object detection pipeline and a developer tools overview.
- M2694: the README and guide highlight the libmpv-style embeddable player.
- M2693: the README quick start adds six playback, recording, and streaming pipelines.
- M2692: the README introduces g2g and links to the new chaptered guide.
- M2691: `esp32-preview.sh --record` saves the overlaid preview as H.264 in MPEG-TS.
- M2690: the ESP32-S3 camera demo pixelates every detected face on the board before sending the frame.
- M2689: `GrabberSrc` stamps PTS with a capture time from `FrameGrabber::capture_timed`, and the ESP32-S3 camera reports one.
- M2688: `bevy-g2g`'s `VideoPlayerPlugins` plays through `g2g-player` with Bevy rendering on the Vulkan Video decode device.
- M2687: `Player::with_gpu_decode` hands H.264, H.265 and AV1 pictures to a wgpu host as textures on the player's Vulkan Video device.
- M2686: closing `st2110videosrc` no longer waits forever on a serial board that keeps streaming.
- M2685: `st2110videosrc` reopens its serial device after an unplug, and `esp32-preview.sh` restarts the viewer if it exits with an error.
- M2684: `pysrc` advertises its `framerate` in the caps as the rate it runs at, where it gave 30/65536 fps for 30.
- M2683: `pyelement` measures a late frame from its end, as the sinks do, and the `g2g-python` tests run in CI.
- M2682: pyo3 0.30 in `g2g-pyapi` and `g2g-python`, which also build against Python 3.15.
- M2681: `vulkanvideodec` decodes one-CTB-wide H.265 wavefront streams, refusing them only on RADV older than Mesa 26.2.7.
- M2680: retina 0.4.22 and host MSRV 1.96, so `rtspsrc` survives an SDP media line with no format and a clock rate of 0, and plays `vnd.onvif.metadata+gzip` tracks.
- M2679: The remote sinks and transforms refuse a property missing from their own list instead of accepting one that only the other role applies.
- M2678: WebSocket remote dials give up after 5 seconds when the server never finishes the handshake.
- M2677: WebSocket and WebTransport senders fail their run unless the receiver confirms it read the `Eos`, so a listener refusing a sender without the passphrase is no longer missed.
- M2676: Headless checks cover `WsWireSink` and a wrong browser passphrase, and tests cover wss listeners given a certificate without its key or without a passphrase.
- M2675: `spawn_sandboxed_follower` starts an ipcpipeline follower under Landlock, a seccomp filter and optional network namespaces on Linux.
- M2674: `WsWireSrc`, `WsWireSink` and `WsWireTransform` take a `passphrase` and reach a `wss` WebSocket listener beyond loopback.
- M2673: The WebSocket remote listeners serve `wss` from a `certificate` and `private-key` and take the passphrase as the first message, and the WebSocket dialers reach them over `wss://`.
- M2672: A follower feeding several controlling `ipcpipelinesrc` seeks once per seek instead of once per socket.
- M2671: `ipcpipelinesink` sends the path latency again when it changes mid-run, and `configure_path_latency` takes a `PathLatency` handle.
- M2670: The browser `WsWireTransform` runs on the shared remote-transform core and takes `in-flight`.
- M2669: The WebTransport remote elements take the `passphrase` and refuse to listen beyond loopback without one.
- M2668: The WebSocket remote elements and `serve_ws_stage` take the `passphrase` and refuse to listen beyond loopback without one.
- M2667: `remotesrc` and `remotesink` take a `passphrase` that runs the link over TLS, and `remotesrc` refuses to listen beyond loopback without one.
- M2666: CI runs the ipcpipeline tests on macOS.
- M2665: Tests cover an ipcpipeline controller with several followers and a follower with several ipc elements.
- M2664: An ipcpipeline follower sends its bus messages, position and duration to the controlling process.
- M2663: CI fails on any new RustSec advisory, and SECURITY.md says how to report a vulnerability.
- M2662: Dependencies with published vulnerabilities, among them quinn-proto, rustls, h2 and the bundled SQLite, moved to fixed releases.
- M2661: A fuzz target covers wire packet and seek decoding, and the fuzz crate builds again.
- M2660: The TCP and WebTransport remote sources refuse packets over 512 MiB.
- M2659: `ipcpipelinesrc` passes seeks to the other process and reports that process's latency.
- M2658: `ipcpipelinesink` and `ipcpipelinesrc` run part of a graph in another process that follows the controlling pipeline's state.
- M2657: `remotesrc`, `remotewssrc` and `remotewtsrc` listen on `127.0.0.1` unless `address` is set.
- M2656: Thirteen pass-through elements, `identity` and `valve` among them, report that frames leave in the memory they arrived in.
- M2655: `run_graph` fails before the first frame when a GPU-only transform feeds a consumer that cannot take its memory, naming both elements.
- M2654: `g2g-launch-py` runs network elements, whose tokio runtime lacked IO.
- M2653: The remote transforms take an `in-flight` window of frames sent before the oldest reply is awaited.
- M2652: The remote sinks and transforms declare the memory domains the wire encodes, so a GPU frame gets a download spliced in.
- M2651: Closing a `waylandsink` window ends the run cleanly, and `g2g-launch` logs start on their own line.
- M2650: `st2110videosrc` rejects `serial-device` combined with `redundant`.
- M2649: The ESP32-S3 Wi-Fi and USB camera demos share a preview launcher.
- M2648: The ESP32-S3 sends detection boxes as RTP metadata over USB and Wi-Fi.
- M2647: `st2110videosrc` receives the ESP32-S3 camera preview over USB serial.
- M2646: `g2g_player.h` accepts calls from several threads and reports new pictures through an update callback.
- M2645: Remote desktop rumble waits the effect delay before each replay and restarts an effect uploaded again.
- M2644: `ffmpegdec backend=nvdec-cuvid` decodes on its `cuda-device-id`.
- M2643: A `decklinkaudiosrc` failure or exit leaves DeckLink video capture running.
- M2642: `udpsrc` sends FEC wrapped in RED to its FEC decoder and skips RED repairs across an Opus DTX gap.
- M2641: `decklinkaudiosrc` captures audio alongside video on the same DeckLink input.
- M2640: `ffmpegdec` reports the NVIDIA device used by its NVDEC backends.
- M2639: `g2g_player.hpp` wraps the player ABI for C++ hosts.
- M2638: `g2g_player.h` exposes a versioned C ABI for playback and OpenGL rendering.
- M2637: `mxfdemux` reads Sony MPEG-4 Visual picture groups and their decoder configuration.
- M2636: `decklinkvideosrc` attaches captured timecode selected by `timecode-format`.
- M2635: `udpsrc` unwraps RTP RED and uses redundant audio to repair packet loss.
- M2634: CUDA upload, download and GL display report their GPU devices.
- M2633: The Linux virtual gamepad applies attack and fade to periodic rumble effects.
- M2632: `mxfdemux` seeks count from the leading B frames of a file that opens on an open GOP.
- M2631: `g2g-launch-py --device-path` reports video link memory and refuses implicit frame downloads.
- M2630: `qtdemux` takes keyframes from the bitstream when an MP4 `stss` lists no sample.
- M2629: `qtdemux` seeks count from where an edit list starts presenting.
- M2628: `decodebin` names the MXF essences `mxfdemux` cannot read instead of failing on a default H.264 port.
- M2627: `mxfdemux` reads run-ins, MPEG-4 Visual and Avid OP-Atom PCM, and demuxes unseekable sources in linear time.
- M2626: The Windows Moonlight host encodes with `nvenc` and offers reference invalidation when the primary monitor is on an NVIDIA GPU.
- M2625: The Windows remote desktop host encodes with `nvenc` when the captured monitor is on an NVIDIA GPU.
- M2624: `d3d12h264dec` keeps up to four decodes in flight instead of waiting for each one on the CPU.
- M2623: `mfh265dec` logs that the HEVC Video Extensions are missing when Windows has no HEVC decoder.
- M2622: `mpeghuimanager` applies MPEG-H user interactivity from ActionEvent XML.
- M2621: `mpeghdec` decodes MPEG-H 3D Audio through Fraunhofer's mpeghdec.
- M2620: MP4 and MPEG-TS demuxers read MPEG-H 3D Audio tracks.
- M2619: DeckLink, H.264 and H.265 read AFD and bar data for active-picture cropping.
- M2618: DeckLink video output selects widescreen SD modes from the pixel aspect ratio.
- M2617: Scalers derive an open width that preserves display aspect when downstream pins pixel aspect.
- M2616: `d3d11videosink` and `metalvideosink` size and letterbox their windows by display aspect.
- M2615: `glsink` and `cudaglsink` size and letterbox their windows by display aspect.
- M2614: The CUDA, HIP and D3D11 scalers keep display aspect through a resize.
- M2613: `uridecodebin` and `edlsrc` decode MP4 and QuickTime files whose video codec `Mp4Src` cannot parse, such as FFV1.
- M2612: The `web-gpu`, `release-aar` and `libcamera` builds compile and pass clippy again.
- M2611: The MP4, Matroska and Ogg muxers share their AAC, Opus and Vorbis track header capture.
- M2610: Elements and tests build system-memory frames with `Frame::from_system_bytes`.
- M2609: `mp4mux` follows audio layout changes, `flvmux` writes new sequence headers, and `matroskamux` refuses caps changes its track header cannot describe.
- M2608: `mp4mux` writes a new sample entry when a video input changes resolution mid-stream.
- M2607: Network sinks keep their sequence numbers and sockets across a mid-stream caps change.
- M2606: The Windows remote desktop and Moonlight hosts follow a desktop size change without restarting the session.
- M2605: The remote desktop client reconnects when the host restarts.
- M2604: A Windows service runs the remote desktop host as SYSTEM, so it reaches UAC prompts and the lock screen.
- M2603: Windows desktop capture survives a secure desktop switch, and input injection follows the input desktop.
- M2602: Remote desktop gamepads: the client captures them and plays rumble, the host injects them.
- M2601: The Windows remote desktop client grabs the keyboard.
- M2600: X11 apps on the `--run` desktop can copy after a remote clipboard arrives.
- M2599: The Windows remote desktop client syncs the clipboard.
- M2598: The Windows remote desktop client shows the host's cursor.
- M2597: The remote desktop's audio track plays through a jitter buffer instead of dropping bursts.
- M2596: The Windows remote desktop host and client send and play audio.
- M2595: The Moonlight host sends game rumble back to the client's controller.
- M2594: The Windows Moonlight host injects gamepads through ViGEmBus when it is installed.
- M2593: The Moonlight host injects gamepads on Linux through a virtual Xbox 360 pad.
- M2592: The Moonlight host streams 5.1 and 7.1 audio, and `opusenc` encodes up to eight channels.
- M2591: The headless Moonlight host lists each `--app TITLE=COMMAND` and runs it on launch.
- M2590: The Moonlight host invalidates lost reference frames instead of sending an IDR, through `nvenc`.
- M2589: The Moonlight host injects touch and pen input.
- M2588: The Moonlight host types the text Moonlight pastes.
- M2587: Remote desktop and Moonlight hosts inject the back and forward mouse buttons.
- M2586: The Moonlight host runs on Windows with audio, and `wasapisrc` loopback keeps capturing while the output is silent.
- M2585: The Moonlight host injects keyboard, mouse and scroll input, and the `--run` host takes relative mouse moves.
- M2584: Stream encrypted Opus audio to Moonlight with `moonlightaudiopay`, and `opusenc` takes `bitrate-type`.
- M2583: The Moonlight host captures the portal and `--run` displays, and `videorate` passes GPU memory and takes `drop-only`.
- M2582: `d3d11convert` resizes to the size a downstream caps filter sets, so the Windows Moonlight host streams at the size the client asks for.
- M2581: `cudascale` resizes NV12 and RGBA frames in CUDA memory, so the Moonlight host on Linux streams at the size the client asks for, and `parse_chain` accepts caps between elements.
- M2580: Stream encrypted H.264 or HEVC video from an X display to Moonlight with `moonlightvideopay`, `udpsink bind-port` and `nvenc ref-frames`.
- M2579: `g2g-desktop host --protocol gamestream` lets stock Moonlight clients find and pair with the host and list its desktop.
- M2578: Run the `g2g-desktop` client's audio graph on the video graph's runtime instead of its own thread.
- M2577: Audio sinks wait for room in the device queue on a waker instead of polling the executor.
- M2576: Send the Linux host's desktop audio to the Linux `g2g-desktop` client as Opus, and add `buffer-time` to `pulsesink`.
- M2575: Add `open_track` to `remotewtsink` and `remotewtsrc`, a second packet stream on the same connection.
- M2574: Split each power of two in `LatencyHistogram` into 16 buckets, so percentiles resolve to within 1/16.
- M2573: Keep the capture stamp through the encoders and print glass-to-glass latency when `g2g-desktop client` exits.
- M2572: Hand each plane of a dma-buf frame to the GStreamer bridge shell, not just the first.
- M2571: Carry caps alignment over the remote wire and mark the H.264/H.265 encoders `alignment=au`.
- M2570: Carry the dma-buf modifier across `unixfd`, `localdmabuf` and the GStreamer bridge.
- M2569: Read the modifier suffix of GStreamer's `drm-format`, accepting an explicit linear modifier.
- M2568: Host an X11 display in `g2g-desktop` through `ximagesrc` and XTest (`--x11-display`).
- M2567: Follow a resized window or screen in `ximagesrc` with `CapsChanged`.
- M2566: Grab the desktop's shortcuts in the Linux `g2g-desktop` client window, released by Escape (`--keyboard-grab`).
- M2565: Send the portal host's pointer to the client from PipeWire cursor metadata (`portal-cursor-mode`).
- M2564: Sync clipboard text between the `--run` desktop and the Linux `g2g-desktop` client.
- M2563: Close the `g2g-desktop` client's connection on Ctrl-C, and let the host listen again once a closed connection drains.
- M2562: Test that an X11 app's drag drops into a Wayland window in `waylanddisplaysrc`.
- M2561: Keep X11 menus and tooltips above the window a press raises in `waylanddisplaysrc`.
- M2560: End a QUIC `remotewt` session 5 s after its peer goes silent, with a keep-alive every second.
- M2559: Keep the `remotewt` QUIC data channel delivering to a peer that closed its own sending side.
- M2558: Keep the `g2g-desktop host --run` display and app across reconnects, and send its cursor to the client.
- M2557: Drop Wayland drags onto X11 windows in `waylanddisplaysrc`.
- M2556: Keep forwarding the startup consumer demand through a muxer's pass-through pad when a pad caps change drops the muxer's own proposal.
- M2555: Skip the SSD decoder's argmax index pass for anchors whose best score is under the confidence threshold.
- M2554: Report `onvifmetadatacombiner` latency as `latency` plus one video frame, and forward a mid-stream consumer demand through it to the video producer.
- M2553: Carry the output link's memory domain through `onvifmetadatacombiner` to its video producer, so `v4l2slh264dec` decodes into dma-bufs ahead of it.
- M2552: Release a video frame from `onvifmetadatacombiner` once the metadata has passed its window, instead of always waiting out `latency`.
- M2551: Convert NV12 and I420 straight to packed RGB layouts in `videoconvert`, without an RGBA intermediate.
- M2550: Hand an unrecognized file with an unknown extension from `filesrc` on as plain bytes, so `rawvideoparse` reads it.
- M2549: Ask the encoder for a keyframe when a player joins a multi-track `rtspserversink`.
- M2548: Wake parked tasks after releasing the runtime channel lock.
- M2547: Name every track with a shared `rtptime` in `rtspserversink`'s RTP-Info so a player keeps video and metadata on one timeline.
- M2546: Stamp `rtspsrcn` frames in pipeline running time, including after a reconnect.
- M2545: Serve analytics as an ONVIF metadata track beside H.264 with `relationmeta2onvifmeta`, `onvifmetadataextractor` and a two-track `rtspserversink`.
- M2544: Let a format-less `video/x-raw` filter match every non-Bayer raw format.
- M2543: Add `ximagesrc` for X11 screen and window capture.
- M2542: Support drag and drop between apps in `waylanddisplaysrc`.
- M2541: Take the `waylanddisplaysrc` size and rate from a downstream caps filter.
- M2540: Run an app on a headless desktop with `g2g-desktop host --run`.
- M2538: Add `dmabuftocuda` so `nvenc` encodes `waylanddisplaysrc` output on NVIDIA.
- M2537: Run X11 apps in `waylanddisplaysrc` through Xwayland.
- M2539: Encode NV12 and P010 dma-bufs in `ffmpegenc` VA-API without a copy.
- M2536: Output NV12 from `waylanddisplaysrc` through a GLES conversion pass.
- M2535: Render `waylanddisplaysrc` on a GPU render node and carry a DRM format modifier on `OwnedDmaBuf`.
- M2534: Add `waylanddisplaysrc`, a headless Wayland compositor source in `g2g-wayland-display`.
- M2533: Resize the `waylandsink` window in place when the caps change size.
- M2532: Pace and report `waylandsink` QoS by when frames reach the screen.
- M2531: Take `waylandsink` formats from the compositor and show them without conversion.
- M2530: Commit `waylandsink` frames at target times with `wp_fifo_v1` and `wp_commit_timing_v1`.
- M2529: Time `waylandsink` frames with `wp_presentation` feedback.
- M2528: Release evicted dma-buf imports in `kmssink` and `waylandsink`.
- M2527: Blend overlays in `kmssink` without an ARGB plane and scale to the display.
- M2526: Move tracked boxes between detections in `analyticsjoin hold-last`.
- M2525: Report tracked detections at their Kalman-filtered boxes in `tracker`.
- M2524: Scan out dma-bufs and overlay compositions on `kmssink` planes with atomic commits.
- M2523: Update smithay-client-toolkit to 0.21.
- M2522: Show `analyticsoverlay` shapes on a `waylandsink` overlay plane.
- M2521: Retry interrupted HTTP response bodies in HLS and DASH fetches.
- M2520: Fix the HTTP connection-refusal test race and overlay Clippy failure.
- M2519: Add `overlaycomposition` with software blending and wgpu sink rendering.
- M2518: Add `timecodestamper` for SMPTE timecode on raw video.
- M2517: Add `audiosegmentclip` and `videosegmentclip` for raw media.
- M2516: `mpegpsdemux` reads DVD LPCM as raw audio.
- M2515: `avidemux` reads Xan DPCM audio.
- M2514: `matroskademux` reads True Audio tracks.
- M2513: `matroskademux` reads DTS audio tracks.
- M2512: `udpsrc` reassembles interlaced JPEG fields over RTP.
- M2511: `udpsrc` receives progressive Motion JPEG over RTP.
- M2510: `udpsrc` receives spatially scalable VP9 over RTP.
- M2509: The SSD label tests can run in parallel.
- M2508: `udpsrc` receives AV1 over RTP.
- M2507: `udpsrc` receives VP8 and single-spatial-layer VP9 over RTP.
- M2506: `rtspsrc` and `rtspsrcn` receive Motion JPEG cameras.
- M2505: `mxfdemux` reads D-10 AES3 audio as PCM.
- M2504: `g2g-player` can hand decoded PCM to the host.
- M2503: RTP ingest uses in-band NTP-64 for synchronization before sender reports arrive.
- M2502: `qtdemux` reads alternate 8-bit multi-Y `uncv` component orders.
- M2501: Restore NV12 conversion throughput and refresh standalone lockfiles.
- M2500: `qtdemux` reads word-aligned 10- and 12-bit mixed-interleave `uncv` tracks.
- M2499: `qtdemux` unpacks 10- and 12-bit mixed-interleave `uncv` tracks.
- M2498: `qtdemux` reads 8-bit mixed-interleave `uncv` with either chroma order.
- M2497: `qtdemux` reads row-interleaved RGB and 4:4:4 YUV in `uncv` tracks.
- M2496: `qtdemux` reads padded bit-packed chroma rows in `uncv` tracks.
- M2495: `qtdemux` unpacks high-bit-depth Bayer and planar `uncv` tracks.
- M2494: `qtdemux` reads reordered 8-bit planar YUV and RGB in `uncv` tracks.
- M2493: `qtdemux` reads indexed Bayer patterns and implicit pixel sizes in `uncv` tracks.
- M2492: `filesrc` takes its output caps from a downstream caps filter.
- M2491: Matroska and RTSP metadata inflation use `zlib-rs`.
- M2490: `analyticsoverlay` skips transparent pixel pairs when blending onto NV12, about three times faster on the STM32MP257.
- M2489: `stm32mp2-imx335-detect.sh` takes `TRACK=1` for ByteTrack ids and trails.
- M2488: `analyticsjoin hold-last` keeps the newest earlier detections on frames between detector runs.
- M2487: `analyticsoverlay` and `vellooverlay` draw pose keypoints and limbs, and `stm32mp2-imx335-detect.sh` takes `MODEL=pose`.
- M2486: `tools/stm32mp2-yolov8n-fixture.sh` builds an 80-class YOLOv8n for the STM32MP2 NPU, run by `MODEL=coco80`.
- M2485: `tools/stm32mp2-imx335-detect.sh` takes `MODEL=person` for ST's person YOLOv8n.
- M2484: `tools/stm32mp2-imx335-detect.sh` runs detection on an H.264 MP4 clip as well as the camera.
- M2483: a mid-stream allocation re-cascade through a tee is joined with the tee's other branches.
- M2482: `tools/stm32mp2-imx335-detect.sh` runs the STM32MP2 camera detection graph.
- M2481: audio and DeckLink sinks add a 20 ms `processing-deadline` to a live path's latency, as GStreamer's do.
- M2480: `H264Picture` is crate-private in builds with no hardware H.264 decoder, so Vulkan-only builds pass clippy.
- M2479: a video sink takes a frame with no duration to last one period of its caps framerate.
- M2478: sinks measure lateness from a frame's end, and the video sink `max-lateness` default is GStreamer's 5 ms.
- M2477: synchronizing video sinks add a 15 ms `processing-deadline` to a live path's latency, as GStreamer's do.
- M2476: `analyticsoverlay` draws onto RGBA frames with padded rows.
- M2475: `ovxinference` attaches half-precision outputs as `F16` tensors, which `detectionpostprocess` reads in place, 5.4 ms less per SSD frame on the STM32MP257.
- M2474: the STM32MP2 IMX335 main and aux pipe setup scripts are in `tools/`.
- M2473: `analyticsoverlay` draws into dma-buf frames, and `analyticsjoin` asks `v4l2src` for enough buffers, so camera frames reach `waylandsink` without a copy.
- M2472: `waylandsink` gets Weston's frame callbacks, so it paces on the compositor instead of counting nearly every frame dropped.
- M2471: `v4l2src` takes its capture size from downstream caps, so a capsfilter picks any size the driver enumerates.
- M2470: `v4l2src` captures packed RGB, so the STM32MP257's camera interface scales the NPU input in hardware.
- M2469: `detectionpostprocess` takes a `label-file` of class names, and the SSD path on the STM32MP257 runs 21 ms faster per frame.
- M2468: `detectionpostprocess head=ssd` decodes ST's SSD MobileNet, inference elements attach every model output, `analyticsoverlay` draws on NV12 and `analyticsjoin` reports a `latency`.
- M2467: `ovxinference` runs network binary graphs on VeriSilicon NPUs such as the STM32MP257's, and u8 models take RGB video as pixel values.
- M2466: the heap-free display pipeline runs on the STM32MP257's Cortex-M0+, loaded through remoteproc.
- M2465: `mediacodecdec` emits rising timestamps from streams stamped in decode order.
- M2464: `wgpusink` names why each GPU adapter it finds cannot present.
- M2463: `waylandsink` scales the picture into any window size the compositor sets, letterboxed.
- M2462: `videoscale` bilinear runs 2.4 times faster with the same output.
- M2461: `v4l2slh264dec` and `d3d12h264dec` emit rising timestamps from streams stamped in decode order.
- M2460: `v4l2slvp8enc` encodes VP8 at a constant quantizer or bitrate on V4L2 stateless encoders such as Hantro H1.
- M2459: `v4l2slh264enc` warns once when `rate-control=cbr` cannot reach the bitrate at `qp-max`.
- M2458: `timestampburn` takes the 8-bit YUV formats and burns dma-bufs in place.
- M2457: `udpsink` keeps sending while its receiver is down.
- M2456: `v4l2slh264enc` holds a constant bitrate with `rate-control=cbr`.
- M2455: `v4l2slh264dec` and `d3d12h264dec` emit each picture as soon as it is decoded.
- M2454: `v4l2slh264enc` encodes H.264 at a constant QP on V4L2 stateless encoders such as Hantro H1.
- M2453: `waylandsink` imports dma-bufs in the negotiated format, not only NV12.
- M2452: links after a pass-through element report the producer's memory domain in `-v` and the copy plan.
- M2451: `g2g-launch -v` prints the links the run negotiated instead of negotiating twice.
- M2450: `dmabufsink` holds each frame until `dmabufsrc` releases it.
- M2449: `unixfdsink` and `unixfdsrc` pass buffer releases while no frame flows.
- M2448: `dmabufsink`, `unixfdsink` and `hipupload`'s CPU copy keep a dma-buf's per-plane layout.
- M2447: `deinterlace mode=auto` weaves interlaced frames that arrive as dma-bufs.
- M2446: `waylandsink fullscreen=true` fills the output, the picture scaled to fit.
- M2445: `v4l2slh264dec` sleeps instead of spinning while downstream holds every capture buffer.
- M2444: `deinterlace` asks for system memory when it weaves, so it follows a dma-buf decoder.
- M2443: Synchronizing sinks present a late frame when none was presented for a second, as gst does.
- M2442: `autovideosink` skips `wgpusink` when no GPU adapter can run it.
- M2441: `glimagesink` opens its Wayland EGL display through `eglGetPlatformDisplay`, which Vivante GPUs need.
- M2440: auto-plug skips `vulkanvideodec` and `nvdec` on a machine where they cannot decode.
- M2439: `v4l2slh264dec` hands its pictures to `waylandsink` as dma-bufs with no copy.
- M2438: `videoconvertscale` preserves display aspect ratio when resizing.
- M2437: Launch pipelines accept bare RTSP URLs.
- M2436: `mp4mux` preserves video clean apertures when remuxing MP4.
- M2435: `g2g-discover` reads tags from audio-only MP4, FLAC and MP3.
- M2434: `g2g-player` lists and switches tracks in local media files.
- M2433: `g2g-inspect` and the element reference list fan-out sources and `uridecodebin`.
- M2432: `mxfdemux` prefetches partition indexes for seeking in long files.
- M2431: `matroskamux` writes QuickTime DV as a VFW track.
- M2430: write cover art in MP4, FLAC, VorbisComment and ID3.
- M2429: `flvdemux` falls back to the last media tag for file duration.
- M2428: `oggdemux` reports duration for video-only Theora and VP8 files.
- M2427: changing picture filters refreshes the paused preview at its current position.
- M2426: player picture filters use source coordinates with reduced-resolution decoding.
- M2425: the wgpu video renderer preserves the depth of system-memory P010 frames.
- M2424: `v4l2slh264dec` decodes H.264 on V4L2 stateless decoders, sharing its element with `d3d12h264dec`.
- M2423: `tcpclientsrc` and `tcpserversrc` take a `caps` property, so a GDP stream over TCP reaches `gdpdepay`.
- M2422: `gdppay` / `gdpdepay` write and read GStreamer Data Protocol streams that GStreamer's own elements read and write.
- M2421: `mp4mux` and `qtdemux` carry raw, Bayer and losslessly compressed video as ISO/IEC 23001-17 `uncv`.
- M2420: `brotlicompress` / `brotlidecompress` losslessly compress any stream with brotli.
- M2419: `zlibcompress` / `zlibdecompress` and `deflatecompress` / `deflatedecompress` losslessly compress any stream, and `decodebin` plugs the decompressor.
- M2418: `wgpubayer2rgb` demosaics Bayer into an RGBA wgpu texture on the GPU.
- M2417: `bayer2rgb` and `rgb2bayer` convert between Bayer and packed RGB on the CPU, including RGBA64_LE.
- M2416: raw video carries Bayer sensor formats as `video/x-bayer`, captured by `v4l2src` and framed by `rawvideoparse`.
- M2415: the wgpu video renderer draws planar 10 and 12 bit YUV on the GPU instead of converting it to NV12 on the CPU.
- M2414: the GL video renderer draws planar 10 and 12 bit YUV on the GPU instead of converting it to P010 on the CPU.
- M2413: player render contexts clear the target to black until the first frame arrives.
- M2412: audio sinks play again after a seek made while paused.
- M2411: the GL video renderer turns off Apple client storage a host left on, so its textures allocate on macOS.
- M2410: `wasapisink` drops queued audio when the pipeline stops instead of waiting for it to play.
- M2409: `g2g-player` takes `wasapi` and `coreaudio` features for sound on Windows and macOS.
- M2408: `g2g-player`'s GL and wgpu renderers dither the picture to the target's depth.
- M2407: `g2g-player` reports mpv's dropped and delayed frame counts, filter fps and demuxer cache duration.
- M2406: `ffmpegdec` takes gst-libav's `lowres`, and `g2g-player` sets it and reports the demuxed picture size.
- M2405: `g2g-player`'s GL renderer draws 10-bit video at 10 bits, and the GL and wgpu shaders centre chroma on 128.
- M2404: Matroska `V_FFV1` tracks decode, and a tagged Matroska video track fans out as video.
- M2403: `g2g-player` can discard its sound, as mpv's `ao=null`, and its `ffmpeg` feature decodes MJPEG.
- M2402: `playbin` sound branches hold 2 s, so B-frame video with sound shows its first picture.
- M2401: `playbin` fans out every container a `decodebin_select` hook opens, AVI included.
- M2400: `playbin` decodes FLV files, each stream on its own branch.
- M2399: `g2g-player` reports `video-params` and `audio-params` from the stream's caps, never the negotiation placeholder.
- M2398: a single-output `mxfdemux`, so bare `decodebin`, `edl://` timelines and `g2g-discover` open MXF files.
- M2397: `g2g-player` reports `container-fps` from the stream's caps, never the 1 fps negotiation placeholder.
- M2396: a non-live path adds no latency to presentation deadlines, so seeks play on without a decoder's held pictures.
- M2395: `g2g-player` plays DCP and IMF JPEG 2000 pictures, and an MXF file holding program stream bytes plays as MXF.
- M2394: `metasink` writes each detection's `track_id` and a line for every frame.
- M2393: `mxfdemux` reads MPEG-2, H.264, ProRes, DNxHD, JPEG 2000 and PCM tracks, and `ffmpegdec` decodes JPEG 2000.
- M2392: `g2g-player` reports `container-fps`, the video frame rate.
- M2391: `fakeaudiosink` plays an audio-only file in real time on a host with no audio device.
- M2390: an audio sink plays again after a seek past the end of the stream.
- M2389: an audio sink stops playing out when the pipeline stops while paused.
- M2388: audio sinks report the position they have played, not the position they have queued.
- M2387: `autoaudiosink` passes over an ALSA device that does not open.
- M2386: a single-stream `playbin` plays an audio-only file on its audio sink.
- M2385: `g2g-player` draws subtitle files in a bottom and a top slot, at display size.
- M2384: `g2g-player` reports `audio-params`, the decoded rate and speaker layout.
- M2383: every audio sink pauses with the pipeline, resyncs after a start, and shares one device worker.
- M2382: audio sinks start at their deadline, and `g2g-player` prerolls every sink before playing and on each seek.
- M2381: audio sinks drop queued audio on a flush, and the audio clock keeps running through a pause or seek.
- M2380: `fmp4demux` position counts from the first frame, as its seek targets do.
- M2379: `g2g-player` converts frames off the UI thread and shows a seek's target in `time-pos`.
- M2378: position is the furthest sink, and a seek while playing drops the frames queued before it.
- M2377: `level` reads every raw PCM format, and `videoconvert` converts planar YUV straight to NV12 and I420.
- M2376: `g2g-player` draws overlay rectangles over the picture, and redraws a paused frame when they change.
- M2375: `hqdn3d` denoises 8-bit planar YUV, and `g2g-player` applies the ffmpeg `hqdn3d` filter string.
- M2374: `g2g-player` meters the decoded audio, `set_level_meter` and `audio_levels`.
- M2373: `level` posts each channel's peak and RMS in dB on the bus once per `interval`, from S16 or F32 audio.
- M2372: `g2g-player` reports `video-params`, `video-out-params` and `osd-dimensions`.
- M2371: `g2g-player` applies ffmpeg `vf` filter strings (`crop`, `scale`, `pad`, `transpose`, `hflip`, `vflip`, `yadif`) to the picture while it plays.
- M2370: `videoscale` scales with lanczos, as `method=lanczos`.
- M2369: `edlsrc` plays the audio stream of an `edl://` timeline, and `g2g-player` loads `edl://` URIs with their sound stream.
- M2368: `wavparse` seeks, landing on the sample at the target.
- M2367: a named demuxer (`tsdemux name=d d.video_0 ! ...`) posts its streams and tags to the bus, and `matroskademux name=d` posts its duration once.
- M2366: `tsdemux` and `qtdemux` post their streams and tags to the bus in a launch line.
- M2365: `matroskademux`, `avidemux`, `mpegpsdemux`, `flvdemux` and `oggdemux` post their streams and tags to the bus in a launch line.
- M2364: an `edlsrc` segment with no length plays to the end of its file, as mpv's does.
- M2363: `matroskademux` reports the duration from the stream's first frame, so a file that starts after zero reports the span its seeks cover.
- M2362: `uridecodebin` and `build_uridecodebin` decode a Matroska file instead of passing its compressed stream through.
- M2361: `edlsrc` plays the video of an mpv `edl://` timeline whose segments all give a length, and seeks within it.
- M2360: `g2g-player` seeks relative to the current position and steps one frame forward or back.
- M2359: `h264parse`, `h265parse` and the start-code parsers no longer stamp the frames one frame late after a seek back to the start of the stream.
- M2358: `g2g-player` loads a file at a start position and in a given pause state, as mpv's `loadfile` `start=` and `pause=` do.
- M2357: `g2g-player` stays open at the end of a seekable file, paused on the last frame with `eof-reached` set, and a paused seek after the end prerolls its target frame.
- M2356: `gl-render` builds on Windows and macOS, and the GL renderer compiles beside `smartstring`.
- M2355: `httpsrc bytestream-format=mp4` names a whole MP4 file as `filesrc` does, so `httpsrc ! qtdemux` plays and seeks.
- M2354: `flvdemux`, `oggdemux`, `tsdemux` and `mpegpsdemux` report their duration, the last three by reading the tail of the file first in a run that takes seeks.
- M2353: `avidemux` streams a file chunk by chunk after reading its `idx1` through a byte seek, seeks from that index, and reports its duration.
- M2352: `qtdemux` streams an MP4 whose `moov` follows the `mdat` by seeking its source to the `moov` and back, in a run that takes seeks.
- M2351: `httpsrc` seeks with HTTP range requests, so a demuxer after it seeks as it does after `filesrc`.
- M2350: `matroskademux` prefetches its `Cues` for a seek only when the run parks its source at the end, so a seek in a pipeline with a muxer no longer fails.
- M2349: `qtdemux` streams a progressive MP4 from its sample tables when `filesrc` feeds it, and seeks to the keyframe the index names.
- M2348: `MkvDemuxN` seeks through `Cues` a `SeekHead` locates, `OggDemuxN` guesses the landing byte offset for audio, and AVI keyframes after a seek carry the H.264 parameter sets.
- M2347: Every multi-output demuxer seeks across all its ports, so A/V files in TS, Matroska, FLV, Ogg, MPEG-PS, AVI and MP4 seek in `playbin`.
- M2346: `g2g-player`, a libmpv-style player that draws video into the host's OpenGL framebuffer or wgpu texture, with demuxers reporting their duration and seeking through demux nodes.
- M2345: Pausing and resuming a pipeline no longer drops the frames after the resume as late.
- M2344: RFC 4175 frames carry a classification label that `st2110videosrc` attaches as analytics meta and the overlays caption, and the ESP32-S3 sends its person label with each frame and no longer stalls its Wi-Fi stream.
- M2343: ST 2110 receive sources wait for packets until stopped unless `idle-timeout` is set, and the audio, ancillary and JPEG XS sources gain that property.
- M2342: The ESP32-S3 runs its graphs on sleeping embassy executors, with the keyword graph and the camera's RTP sender on the second core.
- M2341: Paced video sinks and `fpsdisplaysink` gain gst's `sync`, so `sync=false` presents every frame on arrival.
- M2340: `st2110videosrc` runs in `g2g-launch` with an `idle-timeout`, and lost RFC 4175 rows show the previous frame's rows instead of black.
- M2339: `RawVideoRtpSend` sends RFC 4175 video from a heap-free MCU graph, and the ESP32-S3 streams its camera over Wi-Fi to a host window.
- M2338: `Ov3660` camera driver, and the ESP32-S3 runs live person detection on it with TFLite Micro and ESP-NN.
- M2337: MicroFlow is removed, the ESP32-S3 runs TFLite Micro models outside ESP-IDF, and `Int8Quantize` gains `PixelMapping::Int8Range`.
- M2336: `MicroFrontend`, the TFLite Micro audio frontend bit-exact with TensorFlow's, so the ESP32-S3 keyword graph detects spoken yes and no.
- M2335: `examples/g2g-esp32s3` runs the keyword graph live on the board's PDM microphone.
- M2334: `g2g-desktop host` on Linux saves the portal restore token, so a restarted host does not ask for the screen again.
- M2333: `examples/g2g-esp32s3` runs the heap-free display, audio and keyword graphs on a XIAO ESP32S3 Sense with checksums matching the host.
- M2332: `nvenc` encodes D3D11 NV12 textures on Windows, opening its session on the texture's device.
- M2331: `g2g-desktop client` runs on Windows, decoding with `d3d12h264dec` and forwarding the window's keyboard, mouse and wheel input.
- M2330: `remotewt` falls back to a WebSocket over TLS on the same port when UDP is blocked, and `g2g-desktop client` takes `--transport`.
- M2329: `remotewt` datagram video splits frames into Reed-Solomon shards with repair sized to the measured path loss.
- M2328: Sources can change their reported latency mid-run, `videotestsrc`, `audiotestsrc` and `shmsrc` gain `is-live`, and the MoQ, ST 2110, browser, wire-stage and live HLS / DASH sources report live.
- M2327: Remote, local IPC, SRT, RTMP, RTSP ingest and the Android, Apple, Windows and web capture sources report themselves live, and remote receivers move the sender's timestamps onto the local clock.
- M2326: `remotewtsink video-mode` adds stream-per-frame and ordered datagram video, with keyframe requests from `remotewtsrc` back to the encoder.
- M2325: `remotewtsrc` frame age includes the network leg, plus `send-window` on `remotewtsink` and `quality-vs-speed` on `mfencode`.
- M2324: `g2g-desktop` runs over raw QUIC with a pinned self-signed certificate instead of WebRTC.
- M2323: `remotewtsink` can listen with a generated self-signed certificate that browsers accept by hash.
- M2322: `remote*` sinks can connect before the graph runs, so a listening `remotewtsink` reads the data channel before sending video.
- M2321: Run reports and traces show each element's frame age, and the wire codec carries frame age across `remote*` carriers.
- M2320: `mfencode` hardware encode keeps no input backlog and follows bitrate feedback, and WebRTC duplex sessions gain `start-bitrate` and `bandwidth-estimation`.
- M2319: `wgpusink` gains `sync` and `present-mode`, and the `g2g-desktop` client presents every frame on arrival without `livesync`.
- M2318: The `g2g-desktop` client window shows the Windows host's cursor shape.
- M2317: `remotewtsink` and `remotewtsrc` carry a data channel of byte messages beside the video.
- M2316: `mfencode hardware=true` encodes D3D11 NV12 textures in place, so the Windows `g2g-desktop` host keeps frames on the GPU.
- M2315: `d3d11convert` converts D3D11 BGRA textures to NV12 on the GPU, and `d3d11screencapturesrc` can output D3D11 textures.
- M2314: str0m 0.25, so WebRTC receivers keep single-packet frames recovered by retransmission instead of dropping them.
- M2313: WebRTC elements send str0m packets without waiting for a timer tick, which capped Windows senders at about 40 packets per second.
- M2312: Mid-stream caps with a placeholder framerate forward it as unknown, so parsers keep the bitstream rate.
- M2311: WebRTC receivers stamp frames with the local arrival time and report themselves live.
- M2305: `remotewtsink` / `remotewtsrc` carry raw QUIC on `quic://` beside WebTransport, and `mode` swaps which side listens.
- M2304: `g2g-desktop host` runs on Windows, capturing with `d3d11screencapturesrc`, encoding with `mfencode` and injecting input through `SendInput`.
- M2303: `d3d11screencapturesrc` captures a Windows monitor through DXGI Desktop Duplication.
- M2302: `g2g-desktop` client and the `g2g-desktop host` / `client` binary.
- M2301: `g2g-desktop` host session sends x264 video over the duplex session and receives client input.
- M2300: `wgpusink` on Linux reports keyboard, pointer and wheel input from its window.
- M2299: `WebRtcDuplexSession::with_receive_only` runs a duplex session with no send sources, and a lingering session closes its peer.
- M2298: `g2g-desktop` maps scancodes to HID usages and injects input through uinput on Linux.
- M2297: `Graph::add_duplex` runs a `MultiDuplexSession` as a graph node, and `run_duplex_session` is built on it.
- M2296: `WebRtcDuplexSession::open_data_channel` carries a reliable, ordered data channel on the session's own connection.
- M2295: `g2g-desktop` crate with the remote-desktop input packets, input router and TCP signaling handshake.
- M2294: `matroskamux` writes tagged long-tail codecs, DV included, as `V_MS/VFW/FOURCC`, `V_QUICKTIME` and `A_MS/ACM` tracks.

## 0.20.0

- M2093: `analyticsjoin` attaches a detector branch's `AnalyticsMeta` to the full-resolution video frames at the same time.
- M2094: `trackcrop` crops and scales a fixed-size window that follows the frame's `Roi` nodes.
- M2095: `videorate` drops its held frame on a size change instead of sending it under the new caps.
- M2096: fan-in elements that follow an input pass mid-stream caps through unfixated, and can forward them in order with held frames.
- M2097: `analyticsjoin` adds a branch's detections to those already on the frame.
- M2098: `ortinfer` on CUDA takes `wgpupreprocess`'s GPU tensor without a copy through system memory.
- M2099: `ortinfer` on MIGraphX takes the same GPU tensor on an AMD GPU through HIP.
- M2100: wgpu 30, vello 0.11, burn 0.22 (`BurnModule` drops the backend type parameter), host MSRV 1.95.
- M2101: `wgpupreprocess` writes into pooled exportable buffers that `ortinfer` reads on CUDA and HIP without a copy.
- M2102: `MemoryDomain::Hip`, with HIP device memory, streams and events on AMD and NVIDIA.
- M2103: `HipKernelModule` compiles kernels at run time with hiprtc or nvrtc, and `HipStream::launch` runs them.
- M2104: `hipupload` and `hipdownload`, with CUDA frames crossing to and from HIP on NVIDIA without a copy.
- M2105: `hipconvertscale` and the public `HipConverter`, with planar RGB and GStreamer 1.30's float RGB formats in the caps.
- M2106: `ortinfer` reads `RGBP_F32LE` video and f32 tensors in HIP memory in place on CUDA and MIGraphX.
- M2107: `hipupload` imports linear dma-bufs on AMD with a per-buffer cache, copying through the CPU when the import fails.
- M2108: `hipupload` offers pinned host buffers that `v4l2src` and `libcamerasrc` capture into, and `hipconvertscale` takes YUY2.
- M2109: `hipcompositor`, with the three compositors sharing one canvas and packet loop.
- M2110: `hipconvert`, `hipscale`, and `video-direction` on `hipconvertscale`.
- M2111: the `operator` and `sizing-policy` pad properties on every compositor.
- M2112: GPU elements name their device, and the converter splice copies frames onto a consumer's GPU.
- M2113: the converter splice for graphs built in code and for dma-buf into HIP, and cross-GPU `hipcompositor` inputs.
- M2114: zero-stall dma-buf frames carry a sync_file that `hipupload` and `unixfdsink` wait on, and cross-GPU copies leave the runner free.
- M2115: `WgpuToCuda` waits for its texture copy in CUDA on an imported Vulkan timeline semaphore instead of on the CPU.
- M2116: `framesplit` and `framemerge` spread one stream over branches by which has room and restore the frame order.
- M2117: `g2g-launch --profile` records each GPU element's time on its device and the copy cost between GPUs, and `ortinfer` takes a `device-id`.
- M2118: `--placement-profile` places each GPU element with `device-id=-1` on the device that minimizes latency or the busiest GPU's load.
- M2119: `cudaupload`, `cudadownload` and `hipdownload` copy asynchronously through pinned memory, and CUDA frames carry a ready event.
- M2120: `nvdec` downloads to system memory asynchronously, and its frames carry a ready event recorded after the surface is mapped.
- M2121: `--profile` times every element's host, wait and GPU time, and the throughput objective counts the runner thread, each element, and each copy's wait for its producer.
- M2122: the planner places `nvdec cuda-device-id=-1` and `hipdownload`, and keeps a line's `execution-provider`.
- M2123: CUDA planes handed to Python hold their frame and free it after the consumer's stream passes the queued work.
- M2124: `hlssrc` warns when a live playlist publishes nothing new for three target durations, and again when it moves.
- M2125: `udpsrc` reads datagrams in batches with optional GRO and kernel receive timestamps, takes `udpsrc2`'s properties and name, and joins multicast per source.
- M2126: `udpsrc` posts `ReceiveTimeout` on the bus after `timeout` without data, joins multicast on several interfaces, and resolves host names in `source-filter`.
- M2127: `mpegtslivesrc` clocks a live MPEG-TS pipeline from the stream's PCR and maps `tsdemux` output onto it.
- M2128: `alsasink`, `pulsesink` and `pipewiresink` follow an elected clock they do not provide by skipping or inserting samples (`slave-method=skew`).
- M2129: `tsdemux stream=st2038` and `mpegtsmux` carry SMPTE ST 2038 ancillary data as `meta/x-st-2038`.
- M2130: ST 2038 ANC packet parsing and writing, sharing ST 291 words with `st2110anc`, which now keeps 10-bit user data words.
- M2131: `cctost2038anc` and `st2038anctocc` carry CEA-608 and CEA-708 captions in and out of ST 2038.
- M2132: a single link from a named `st2038anctocc` pad carries that pad's caption type.
- M2133: `st2038ancdemux` and `st2038ancmux`, live included, with ST 2038 caps alignment and framerate and a `Gap` packet.
- M2134: `st2038combiner` and `st2038extractor` move ST 2038 on and off video frames as `AncillaryMeta`.
- M2135: `hlssink single-media-file` writes one byte-range addressed file, and its HTTP server answers Range requests.
- M2136: `icecastsink` sends MP3, AAC, FLAC or Ogg audio to an Icecast mount, and a launch line may name a sink by its URI.
- M2137: `eflvmux` and `flvdemux` carry Enhanced RTMP multitrack AAC and MP3 audio, and `flvdemux name=d` splits an FLV into a pad per stream.
- M2138: `rtmpsink` sends `FCUnpublish` and `deleteStream` on EOS before closing, as gst `rtmp2sink` does.
- M2139: `jpegxsenc` and `jpegxsdec` code interleaved video as two field codestreams per buffer, marked `interlace-mode=fields`.
- M2140: caps strings accept gst's `alignment=frame` on `image/x-jxsc`.
- M2141: `alsasink`, `pulsesink`, `pipewiresink` and `wasapisink` switch device while playing and take `continue-on-error`, and `g2g-launch` prints bus warnings.
- M2142: audio sink and source clocks no longer jump back by the process age at their first device reading.
- M2143: `decklinkvideosink` takes `output-vanc` and plays a frame's `AncillaryMeta` packets as VANC.
- M2144: `decklinkvideosrc` captures SDI video, detects the input mode and attaches VANC as `AncillaryMeta`.
- M2145: release binaries, MSI and Python wheel for Windows on ARM64.
- M2146: `vtenc_h265a` encodes BGRA to HEVC with an alpha layer on VideoToolbox.
- M2147: `tsdemux` places a stream's first timestamp past a 33-bit wrap that the PCR or another stream already crossed.
- M2148: `wasapisink`, `coreaudiosink` and the AAudio sink offer a playout clock and skew-slave to a clock they do not provide.
- M2149: `mpegtslivesrc` keeps segment starts past a PCR wrap, and PES timestamps outside the header length are not read.
- M2150: hardened FLV, WAV, HLS key and DASH template parsing against malformed input.
- M2151: hardened H.264/H.265, AV1, FLAC and ST 2110-20 parsing, RTSP ingest and udpsink NACKs against malformed input, and rtspsrc keeps its session alive while downstream blocks.
- M2152: audio playout-clock helpers build only for the sinks that use them.
- M2153: flacparse no longer drops a frame whose samples contain a sync for the frame after next.
- M2154: hardened AV1 tile and OBU size, subtitle, FLAC header and MPEG audio / AAC / AC-3 junk parsing, and the MCU RTP source drops oversized payloads.
- M2155: an SRTP receiver set past 1024 sources evicts the least recently used one instead of refusing new sources.
- M2156: hardened H.264 / H.265 SPS, ST 2110-30 SDP, Matroska, ID3, WAV, HLS and DASH parsing, ULPFEC / FlexFEC repairs with a CSRC list or long mask, and SDP port ranges.
- M2157: the H.264 RTP depayloader drops the rest of a damaged access unit and closes unmarked ones on a timestamp change, HDR10 metadata ends at an IDR without it, and a second access unit in one buffer no longer repeats the first one's DTS.
- M2158: SEI messages whose size counts escape bytes still parse, an SPS cropped to nothing fails, LATM frames reusing their config no longer announce ADTS caps, and SRT / WebVTT cues keep a lone `<`, decode character references and close the span a close tag names.
- M2159: coded WAV payloads take their duration from the `fact` sample count, AIFF skips large chunks before `SSND` and drops trailing ones, and FLV reads enhanced MP3 tags' layout and muxes 8 kHz MP3 as sound format 14.
- M2160: ST 2110-20 and JPEG XS receivers drop a frame that lost a packet instead of merging or truncating it, and the KLV depayloader skips a unit it joins midway.
- M2161: the RTP receiver drops muxed RTCP with reports off and leaves RTX resends out of its receiver reports, and the RTSP server refuses a SETUP without a usable client port and omits an RTP-Info `rtptime` it does not know.
- M2162: SDP `rtpmap` / `fmtp` lines apply only to their own payload type, static PCMU / PCMA need none, ST 2110 `fmtp` tolerates bare flags, and RTSP digest auth reads quoted commas and answers `qop=auth`.
- M2163: `jpegparse` keeps an MPO or Ultra HDR file as one image, JPEG and PNG geometry is read only from a header long enough to hold it, and still-image caps re-declare after a flush.
- M2164: MP4 demux reads VP9 (`vp09`) tracks, and `mp4mux` writes a VP9 track's `vpcC` from its first keyframe's profile, bit depth, subsampling and colour.
- M2165: `wavparse` reads RF64 / BW64 files and posts the `LIST INFO` and ID3 tags found before or after the samples.
- M2166: `rtspsrc` and `rtspclientsink` take credentials from an `rtsp://user:password@host` location, with `user-id` / `user-pw` taking precedence.
- M2167: H.265 RTP depayloader (RFC 7798), and `udpsrc` receives H.265 with `encoding-name=H265` or an H.265 SDP.
- M2168: `rtspserversrc` and `rtspserversrcn` ingest H.265 with `encoding-name=H265` and refuse an ANNOUNCE for another codec.
- M2169: RTSP ingest and `udpsrc` put the SDP `sprop` parameter sets in front of a first keyframe that lacks them.
- M2170: `udpsink` with sender reports on sends a final sender report and an RTCP BYE at EOS.
- M2171: `flacparse` and typefind accept FLAC behind an ID3v2 tag.
- M2172: H.265 HDR10 metadata ends at a CRA that follows an end of sequence.
- M2173: `av1parse` attaches the HDR10 and ITU-T T.35 caption metadata OBUs as frame metadata.
- M2174: the RTP receiver locks to one sender's SSRC and accepts another only after that sender falls silent.
- M2175: H.265 timecodes keep frame counts above 255.
- M2176: typefind looks behind an ID3v2 tag longer than its window instead of calling the stream MP3.
- M2177: `uridecodebin`, `playbin` and `fallbacksrc` put the stream's parser ahead of the decoder, as `decodebin` does.
- M2178: a parser behind `id3demux` can seek.
- M2179: `h264parse`, `h265parse` and `av1parse` attach HDR10+ metadata, which `nvenc` keeps and `h265seiinserter` writes back.
- M2180: video caps carry gst's `pixel-aspect-ratio`, and square-pixel sources advertise 1/1.
- M2181: plugin ABI generation 3 carries the pixel aspect ratio, and generation 2 plugins still load.
- M2182: video parsers carry the bitstream sample aspect in caps, and an upstream ratio overrides it.
- M2183: mkvdemux, the MP4 demuxers and y4mdec carry the container pixel aspect ratio in caps.
- M2184: decoders, videoscale, wgpusink and waylandsink keep the pixel aspect ratio.
- M2185: encoders and the MP4, Matroska and y4m writers keep the pixel aspect ratio.
- M2186: `g2g-inspect` sorts its element list, and colours and pages its output on a terminal.
- M2187: element metadata `klass` is renamed `classification`, and in-tree elements name Aaron Boxer as author.
- M2188: bash completion for `g2g-inspect` and `g2g-launch` element and property names.
- M2189: y4m, still-image and raw container video feed an encoder without a capsfilter.
- M2190: `mp4mux` and `matroskamux` take the H.265 `hvcC` profile, level, chroma format and bit depth from the SPS without its emulation prevention bytes.
- M2191: H.265 parsing refuses a DPB size, reorder count or long-term reference count past the spec limits, and a long-term MSB cycle past the POC range no longer overflows.
- M2192: `rtspclientsink` ends cleanly at EOS when the server closed the control connection before answering TEARDOWN.
- M2193: `rtspserversink` and `udpsink` send no RTCP sender report before their first RTP packet, and `udpsink` says goodbye with a receiver report then.
- M2194: the H.264 `avcC` written by `mp4mux`, `matroskamux` and `flvmux` carries the chroma format and bit depth for every profile except Baseline, Main and Extended.
- M2195: MPEG-TS demuxing follows a PAT version change to its new programs and PMT PIDs, and unwraps a truncated last KLV cell.
- M2196: `dashsrc` lands a seek into a gap between timeline segments on the segment after it.
- M2197: `wavparse` times IMA and MS ADPCM by their block layout rather than the header byte rate.
- M2198: every source file carries a copyright and SPDX licence header, and CI fails on a file without one.
- M2199: `flvdemux` and `avidemux` declare H.264 and H.265 output as one access unit per buffer.
- M2200: `matroskademux` trims `CodecDelay` and `DiscardPadding` from AAC, MP2 and MP3 tracks as ffmpeg does, and `matroskamux` writes AAC `CodecDelay`.
- M2201: `hlssrc` reloads a live playlist whose `#EXT-X-MAP` init segment fails, instead of ending the run.
- M2202: the MP4 demuxers read a fragmented file that also keeps samples in its `moov`.
- M2203: an MP4 audio edit list that goes back in the media replays it to the sample.
- M2204: `matroskamux` writes an Opus end trim shorter than a millisecond.
- M2205: `d3d11videosink`, `wgpusink`, `kmssink`, `waylandsink` and `metalvideosink` take every format `videoconvert` reads, so `decodebin ! autovideosink` plays without a `videoconvert`.
- M2206: `wasapisink`, `wasapisrc` and `mfvideosrc` fail with the new `G2gError::DeviceNotFound` and log the device they looked for when it is missing.
- M2207: `d3d11videosink` builds its device and swapchain at startup, so the opening frames are no longer dropped as late.
- M2208: `mfh264dec`, `mfh265dec`, `mfh264enc`, `mfh265enc`, `mfaacenc` and `mfaacdec` work in launch lines, the MF AAC pair carries ADTS, and `MfDecode` loses its D3D11 output.
- M2209: the H.264 parameter-set, slice-header, reference marking and picture order code moves out of `vulkanvideo` into `h264parse` and `h264dpb`.
- M2210: `d3d12h264dec` decodes H.264 on a D3D12 GPU into wgpu textures or system memory, and `wgpusink` opens a Win32 window on Windows.
- M2211: `rtmpsink` writes RTMP extended timestamps, so a publish past 4 h 40 min keeps advancing.
- M2212: `flvmux` stamps its header tags with the first media timestamp and muxes a frame with no timestamp at once.
- M2213: `dav1ddec` and `rav1ddec` skip a unit they cannot decode instead of stopping.
- M2214: `vtdecode` outputs B-frame streams in presentation order and skips frames VideoToolbox cannot decode.
- M2215: `tsdemux` no longer reads a timed ID3 stream (type 0x15) as KLV.
- M2216: `wavparse` starts over at a `Segment` after a file, so `concat ! wavparse` reads each WAV.
- M2217: the byte-stream demuxers and `mp4demux` end the stream at a seek's stop.
- M2218: `httpsrc`, `hlssrc` and `dashsrc` take a `cookies` property and send back the cookies servers set.
- M2219: `hlssrc` and `dashsrc` play `file://` playlists, and `uridecodebin` sends a local `.m3u8` to `hlssrc`.
- M2220: `rtmpsink` fails when the server refuses the publish, and takes `extra-connect-args`.
- M2221: the byte-stream demuxers, their parsers and `mp4demux` serve SEGMENT seeks and refuse or resolve end-relative edges.
- M2222: `rtmpsink` answers Adobe and Limelight auth with `username`, `password` and `authmod`.
- M2223: the MP4 demuxers step over a zero-sized box in a sample entry, as Blackmagic ATEM recorders write ahead of `avcC`.
- M2224: live muxers stop waiting on a stalled input once its frames are past a deadline, with a `latency` property for slack.
- M2225: bottom-field-first video is carried in the caps, so `deinterlace tff=auto` weaves DV and SD captures in the right order.
- M2226: `mpegtsmux` and `tsdemux` carry JPEG XS with its `JXS_video_descriptor`, as gst does.
- M2227: `mpegtsmux` and `tsdemux stream=id3` carry timed ID3 metadata as `Caps::Id3`, as gst does.
- M2228: `mp4mux` and the MP4 demuxers carry track language and `Tag::ImageOrientation`, as gst's `image-orientation`.
- M2229: `av1parse` and `typefind` read Annex B AV1 and convert it to the OBU stream.
- M2230: `udpsrc` depayloads RFC 3640 AAC from an `mpeg4-generic` SDP.
- M2231: `amrparse` splits AMR-NB and AMR-WB storage files into frames, and `typefind` detects them.
- M2232: `rtspserversrc` records a publisher's AAC track on a second pad, in sync with the video through RTCP sender reports.
- M2233: `udpsrc` and `rtspserversrc` depayload RFC 6416 MP4A-LATM AAC, the format gst's `rtspclientsink` sends.
- M2234: RTP Opus packets carry the marker bit only at the start of the stream.
- M2235: `flacparse` accepts 32-bit FLAC frames.
- M2236: video parsers keep a container's frame rate over the bitstream's.
- M2237: the H.264 reorder depth covers the VUI `max_dec_frame_buffering` and the reference frame count.
- M2238: `nvdec` resets on a flush and resends the parameter sets after it.
- M2239: `d3d12h264dec` clears its references and POC state on a flush.
- M2240: `tsdemux` reads a spliced stream's PAT and PMT even when their versions repeat.
- M2241: `tsdemux` keeps the timestamps of a PES header split across TS packets.
- M2242: RTP receivers follow a sender that restarts its sequence numbers on the same SSRC.
- M2243: RTP video receivers wait for a keyframe at the start and after a loss, and request one with a PLI.
- M2244: `typefind` recognises MP4 files that open with sidx, emsg, prft or the other top-level boxes gst lists.
- M2245: `vp9parse` puts the stream's colorimetry in its caps.
- M2246: `av1parse` reads the frame rate from the sequence header's `timing_info`.
- M2247: H.264 SEI timecodes count frames by `nuit_field_based_flag`.
- M2248: `h264parse` drops a VUI frame rate above twice what the level allows.
- M2249: `jpegparse` drops a broken image and resyncs at the next one instead of failing.
- M2250: `tsdemux` reads every DVB Opus `channel_config_code` layout, dual mono and the extended mapping included.
- M2251: `tsdemux` matches a PMT to its program by `program_number` and skips a PMT that lists no streams.
- M2252: `tsdemux` drops a PTS more than 5 s from its DTS, and `psdemux` drops a DTS above the PTS.
- M2253: `tsdemux` rereads the PAT and PMT after a new segment, such as an HLS discontinuity.
- M2254: `ivfdemux` leaves the size out of its caps when the header says 0x0.
- M2255: MP4 `mp4a` entries without `esds` or with 0 channels play as AAC-LC, and AC-3 and E-AC-3 take channels from `dac3` and `dec3`.
- M2256: MP4 demuxers ignore a `ctts` whose offsets exceed twice the track duration.
- M2257: MP4 demuxers read a size-0 last box, and `mp4demuxn` reads 64-bit box sizes.
- M2258: HLS playlists keep each segment's `#EXT-X-MAP`, and `hlssrc` fetches a new init segment where it changes.
- M2259: `rtpklvdepay` resyncs at the next packet that starts with the KLV universal label.
- M2260: RTX receivers drop padding-only packets.
- M2261: RTP receivers report under a random SSRC each.
- M2262: an SDP rtpmap clock rate of 0 takes the encoding's default rate.
- M2263: `rtspclientsink` puts the stream control ahead of the URL's query, and `rtspserversrc` accepts a SETUP with the query after it.
- M2264: `rtspserversink` stops sending on PAUSE, starts each player on a keyframe, and drops a TCP player that stops reading for 2 s.
- M2265: H.264 reference marking trims the DPB to `max_num_ref_frames` after an MMCO that names a missing picture.
- M2266: `vulkanvideodec` and `d3d12h264dec` drop pictures to the next keyframe after a damaged access unit and request one, ending only after 10 failures in a row.
- M2267: the Vulkan and D3D12 H.264 decoders drop the pictures still waiting for output at an IDR with `no_output_of_prior_pics_flag`.
- M2268: `nvdec` drops VP9 frames from a size change on a non-keyframe until the next keyframe, instead of failing.
- M2269: `low-latency` on `vulkanvideodec` and `d3d12h264dec` keeps display order and releases a picture early only where gst's low-latency bump mode does.
- M2270: `vulkanvideodec` keeps a missing H.265 reference at its index in the reference lists.
- M2271: video decoders report the pictures they hold back as latency, and the runner re-folds it when it changes mid-stream.
- M2272: `tsdemux` and `psdemux` send a unit without a PTS untimed instead of at 0, holding units ahead of the first timestamp.
- M2273: `mp4demux` shifts a track with negative composition offsets and its segment instead of clamping its PTS to 0.
- M2274: `udpsrc` takes its source filter from an SDP's `a=source-filter`.
- M2275: RTP receivers take `wait-for-keyframe` and `request-keyframe` to turn off the keyframe gate and its PLI.
- M2276: a test covers a listening `srtsink` answering a caller's repeated conclusion.
- M2277: a bare fan-in ref after a typed demuxer pad (`d.text_0 ! o.`) takes the input of that kind.
- M2278: fragmented MP4 tracks with negative composition offsets shift with their segment instead of clamping PTS to 0.
- M2279: the `mp4demuxn` CENC unit test writes the `mvex` its fragments need and runs in CI.
- M2280: CI runs the decodebin stream-selection tests with both `ffmpeg` and `rav1d` built.
- M2281: `rtspserversrcn audio=true` records each publisher's AAC track on the pad after its video.
- M2282: an RTSP ingest track placed by arrival time moves onto its sender report's timeline when its first report arrives.
- M2283: `udpsrc` reads RTCP on `rtcp-port`, by default the port after RTP, and sends its feedback to the sender's RTCP address.
- M2284: `udpsrc` stamps PTS as running time on the pipeline clock, so several `udpsrc` elements share one timeline.
- M2285: with no element offering a clock, the runner hands sources a monotonic fallback clock, so live sources still share a running time.
- M2286: RTSP ingest over UDP counts the publisher's RTCP as session activity again.
- M2287: `matroskamux` takes Vorbis, FLAC, MP2, MP3, AC-3, PCM, A-law, mu-law and IMA ADPCM, and `matroskademux` PCM pads declare the track's rate.
- M2288: `mpegtsmux` takes MPEG-2 video, MPEG-4 Part 2, MP2, MP3 and AC-3, and `ffmpegaudiodec` reopens when its input format changes, so MP3 from TS decodes as MP3.
- M2289: `mp4mux` takes MPEG-4 Part 2, MP2, MP3 and AC-3, and `qtdemux` reads `ac-3` tracks as AC-3.
- M2290: `AudioFormat::Alac`, read by `qtdemux`, decoded by `ffmpegaudiodec` and written by `mp4mux`.
- M2291: `matroskamux` takes MPEG-2, MPEG-4 Part 2, Theora, ProRes and I420, YUY2 and UYVY raw video, and `matroskademux` reads MPEG-1, MPEG-2 and MPEG-4 Part 2 tracks.
- M2292: `flvmux` and `flvdemux` take U8 and S16LE PCM, A-law and mu-law.
- M2293: a demuxer's single named pad (`d.audio_0`) forwards the stream of that kind instead of the one its consumer's caps match first.

Breaking: `TimecodeMeta.frames` is a `u16`, `WIRE_VERSION` is 6, `FrameTiming` gains `start_discard_ns` and `end_discard_ns`, `RtpRecvConfig` gains `parameter_sets`, `RtmpPublisher::push` fails with a `PublishRefusal`, and `Interlace` gains `InterleavedBottomFieldFirst`.

## 0.14.0

- M2091: releases include `.deb` and `.rpm` packages, and the Linux binaries need glibc 2.28 instead of 2.35.
- M2092: releases include a Windows `.msi`, a Homebrew formula and an AAR upload to Maven Central.

## 0.13.0

- M2064: `d3d11videosink` takes system-memory NV12 and is what `autovideosink` picks on Windows.
- M2065: on macOS `g2g-launch` runs AppKit on the main thread, so `metalvideosink` shows video in a window.
- M2066: `g2g-inspect` dumps the element an alias such as `autovideosink` resolves to, and C plugins build and load on Windows.
- M2067: `wasapisink` plays PCM at any rate or layout by letting the audio engine convert it to the endpoint's mix format.
- M2068: `d3d11videosink` presents system-memory NV12 on a device without D3D11 video, such as WARP.
- M2069: the `ffmpeg` elements build on Windows against a shared ffmpeg named by `FFMPEG_DIR`.
- M2070: the ffmpeg integration tests run on Windows, and `tools/ffmpeg-build.sh` builds the DLLs with MSVC.
- M2071: Windows CI tests the ffmpeg elements, and the Windows release binaries and wheel ship the LGPL ffmpeg DLLs.
- M2072: `gstwrap` builds and runs on Windows against the GStreamer MSVC install, with system memory only.
- M2073: the `glass2glass` GStreamer plugin builds and loads on Windows as `gstglass2glass.dll`.
- M2074: the bundled ffmpeg links zlib statically, so the release binaries and wheels decode the zlib codecs (ZMBV, PNG, Screenpresso, ...).
- M2075: `videoconvertscale` with nothing to scale converts as fast as `videoconvert`, 267 fps instead of 107 on 720p NV12 to RGBA.
- M2076: `openh264enc` takes `num-slices` and encodes the slices on separate threads, 274 fps instead of 167 on 720p with four.
- M2077: `metalvideosink` shows video in its window on Intel Macs and macOS before 14.
- M2078: the release binaries and wheels include Intel macOS.
- M2079: closing the `metalvideosink` window ends the run, and audio sinks stop with the window instead of playing out their queue.
- M2080: `g2g-device-monitor` links on macOS before 14.
- M2081: `playbin` adds a `videoconvert` when no decoder produces a format its video sink takes.
- M2082: `autovideosink` skips `kmssink` when `/dev/dri/card0` does not exist.
- M2083: the macOS release binaries and wheels ship the LGPL ffmpeg libraries, adding VP8, VP9 and the long-tail decoders, and `vtdec` stays first for H.264 and H.265.
- M2084: `decodebin` skips libavcodec's hardware-only AV1 decoder, so AV1 decodes with `rav1ddec` on hosts without libdav1d.
- M2085: `decodebin` tries `ffmpegvaapidec` after the software decoders, and only when libavcodec has VA-API.
- M2086: `playbin` adds a `videoconvert` for sinks that list their formats only in their caps constraint.
- M2087: `metalvideosink` paces video-only streams and resizes its window to the real picture size.
- M2088: `deinterlace` passes the sink's memory domains to its decoder, so `playbin` draws NVDEC frames.
- M2089: `file:///C:/x` URIs open on Windows.
- M2090: closing the `d3d11videosink` window stops the run with exit 0.

## 0.12.0

- M2054: ALSA and EGL load at runtime, so the release binaries start on hosts without libasound or libEGL.
- M2055: `aacdec` and `mpegaudiodec` decode AAC-LC and MP2 / MP3 in pure Rust, and the release binaries include them.
- M2056: the `opus` feature builds libopus from source, and the release binaries include `opusenc` and `opusdec`.
- M2057: `openh264dec` decodes H.264 with Cisco's libopenh264 loaded at runtime, and the Linux release binaries include it.
- M2058: `openh264dec` builds OpenH264 from source and links it statically, so H.264 decode needs no installed library.
- M2059: the Linux release binaries and wheels ship LGPL ffmpeg 8.1 libraries built from source, adding HEVC, VP9 and AAC encode on a bare host.
- M2060: `openh264enc` encodes H.264 with the bundled OpenH264, and `encodebin` and `avenc_h264` fall back to it when libavcodec has no libx264 or NVENC.
- M2061: `atenc` encodes AAC-LC with macOS AudioToolbox, and the macOS release binaries include it.
- M2062: the Linux and macOS release binaries and wheels link libvpx 1.17 built from source, adding `vpxenc` for VP8 and VP9.
- M2063: the Windows release binary and wheel link a static libvpx from vcpkg, and the wheel uses the static C runtime.

## 0.11.0

Breaking: `QosMessage` gains `downstream_proc_ns`, `ElementProbe` is no longer `UnwindSafe`, `SpecError::UnknownProperty` / `BadValue` are replaced by `SpecError::Property(ParseError)`, `receive_rtp_h264` is renamed `receive_rtp`, `RtpRecvConfig` gains an `encoding` field, the `vaapi` feature with `vaapidec` / `vaapidech265` is removed, `MkvCodec` / `MkvStream` gain `Mp2` and `Mp3`, `srt::Handshake` gains `srt_flags`, `AesKeySize` gains `Aes192`, `srt::Role` gains `Rendezvous`, `SrtReceiver::on_data` returns the sequences to NAK, `SeekController::take_pending` is replaced by `take_seek` while `seek` returns a `SeekTicket`, `attach_seek` also returns the first seek's `SeekTicket`, and `Mpd` gains `max_segment_duration_secs`, `FrameTiming::default()` leaves `dts_ns` unset at `FrameTiming::DTS_NONE` rather than 0, `MkvFrame` and `SpsGeometry` gain a field, and `FfmpegH264Enc` is renamed `FfmpegVideoEnc` with `Backend` gaining `Vaapi`.

- M1900: `VelloAnalyticsOverlay` draws on RGBA wgpu textures, `WgpuColorConvert` converts NV12 wgpu textures to RGBA, and `CudaToWgpu` keeps frame metadata.
- M1901: `VelloAnalyticsOverlay` draws the `show-label` / `show-track` / `show-score` captions.
- M1902: `vellooverlay` and `wgpucolorconvert` are launch elements.
- M1903: `pyelement` skips late frames only after the sink reports a late one.
- M1904: hosted class names drop the `stream_<i>_` prefix, and `meta.track_upstream` tags an upstream detection.
- M1905: `g2g-launch --trace <file>` writes per-frame wait and work spans as a Perfetto-readable trace.
- M1906: `pyelement` QoS no longer adds the time a frame waits in downstream queues, so a live stream keeps running after the queues drain.
- M1907: a rejected property value in a JSON or YAML graph names its allowed range or values.
- M1908: every video decoder logs the frames it drops outside the segment at `log`.
- M1909: `g2g-launch` and `g2g-inspect` accept `-h` / `--help` and `--version`.
- M1910: linking an element downstream of a sink fails the graph build and names the sink, as gst refuses the link.
- M1911: `autovideosink` / `autoaudiosink` fall back to `fakevideosink` / `fakeaudiosink`, so a wrong-media stream fails negotiation headless too.
- M1912: a missing `filesrc` file logs its open error once, fails with the new `G2gError::FileNotFound`, and no longer triggers an unrelated `autovideosink` warning.
- M1913: a transform that derives no output from its input names the caps it accepts, and a raw format mismatch hints `videoconvert` or `audioconvert`.
- M1914: caps errors show a launch line's caps filter as written, and list the alternatives it parses to only at `G2G_CAPS_TRACE=trace`.
- M1915: `waylandsink`, `kmssink` and `webrtcsink` declare a sink pad template, so `g2g-inspect` lists the caps they take.
- M1916: `y4menc` sends the stream header inside the first frame's buffer as gst does, so each frame makes one packet.
- M1917: `font-family: monospace` picks an installed monospaced face when cosmic-text's default Noto Sans Mono is missing.
- M1918: `g2g-launch --trace` also records spans for sources, muxers, demuxers, fan-in sinks and elements a `GraphMutator` adds.
- M1919: `wgpusink`, `glsink`, `cudaglsink`, `kmssink`, `cudakmssink`, `d3d11sink`, `metalvideosink` and `VulkanHdrPresentSink` report presented and late-dropped frames, so the run summary prints a `present:` line for them.
- M1920: an `Observer` built with `with_visit_recorder` traces graph runs and the standalone runners' `_observed` entry points. A graph run given a recorder both there and through `RunBuilder::with_visit_recorder` fails with `G2gError::VisitRecorderConflict`.
- M1923: `udpsink` sends Opus over RTP, and `udpsrc` receives it with `encoding-name=OPUS` or an Opus SDP.
- M1924: text overlays use an installed sans-serif face when cosmic-text's default Open Sans is missing, instead of the 8x8 bitmap font.
- M1925: the `ffmpeg` feature builds against FFmpeg 9 as well as 7 and 8 (ffmpeg-next 9.0).
- M1926: the gst VA-API decoder names resolve to `ffmpegvaapidec` for H.264 and H.265, replacing the cros-codecs `vaapidec`, and `ffmpegvaapidec` emits NV12 by default.
- M1927: `vulkanvideodec` H.264 decodes correctly on Intel ANV, which reads each slice from three bytes past its offset.
- M1928: `hlssrc` also skips a live segment or part that answers 5xx or drops the connection past its retries, where it ended the run.
- M1929: `rtspsrc` `stall-timeout` reconnects a session that delivers nothing for that long.
- M1930: `rtspsrc` `stall-timeout` also retries a connect, DESCRIBE, SETUP or PLAY that gets no reply for that long.
- M1931: the Python host sets `MP_BACKEND=g2g`, the variable modelpipe reads, so hosted elements load the g2g backend instead of the gst one.
- M1932: a QoS report sums the processing time of the elements it crosses, and `pyelement` counts it, so a chain of slow hosted elements drops frames ahead of the slow stages instead of freezing the display.
- M1933: `cudaglsink` opens its EGL display on the EGL device of its new `cuda-device-id`, so it presents on a hybrid iGPU and NVIDIA laptop without `__NV_PRIME_RENDER_OFFLOAD`, and refuses a frame from another CUDA device.
- M1934: closing the window of `cudaglsink`, `glsink` or `wgpusink` fails the run with the new `G2gError::WindowClosed` instead of `Hardware(Other)`.
- M1935: `hlssrc` and `dashsrc` ABR average the download time per bit instead of the rate, so the first slow segment after fast ones switches down.
- M1936: an `hlssrc` ABR switch resumes at the next media sequence when the new variant's live window has moved on, instead of skipping segments.
- M1937: `tsdemux` keeps both access units at a splice whose continuity counter repeats or jumps, as at an HLS variant switch.
- M1938: a `dashsrc` ABR switch resumes after the last segment played when the new Representation's live window has moved on, instead of skipping segments.
- M1940: `x264enc` gains gst's `pass` (`cbr` / `quant`) and `quantizer` properties, and `pass=quant quantizer=0` encodes losslessly.
- M1941: a keyframe request no longer drops the encoded frame the encoder was pushing when it arrived.
- M1942: `srtsink` calls the listener again after a failed or silent connection, under the new `auto-reconnect` property (default on), and counts each call's packet timestamps from that call's start.
- M1945: `splitmuxsink` repeats the stream's parameter sets at the start of each file, so `qtdemux ! h264parse ! splitmuxsink` writes a playable second file.
- M1948: `rtspserversink` drops a player that leaves before PLAY and waits for the next one, instead of failing the stream.
- M1949: `h264parse` / `h265parse` keep a slice that follows repeated parameter sets in the picture before it, so an RTSP stream that marks every slice as a picture end decodes whole pictures.
- M1950: `set_state(Null)` on a running graph ends the run with its stats instead of `Shutdown`.
- M1951: `examples/g2g-api-soak` rebuilds or mutates a live RTSP decode graph forever through the Rust API, for the calliope canary.
- M1952: elements the `GraphMutator` starts get the run's bus, so a `checksumsink` added with `add_branch` posts its digests.
- M1953: naming an element the `GraphMutator` starts no longer rescans every name the run has given out.
- M1955: `g2g-core` with `alloc` builds for targets without 64-bit atomics.
- M1956: the heap-free, panic-free proof also runs on the ESP32-S3 (Xtensa).
- M1957: `rtspserversink` drops frames while no player is playing instead of holding the first one, so a player starts at the current frame.
- M1958: `rtspsrc` keeps frame timestamps when a server's RTP-Info `rtptime` is ahead of its first packets.
- M1959: `whipsink` posts a new offer after it loses its session when `reconnect` is set.
- M1960: `hlssrc` keeps `max-bandwidth` when its first ABR sample is unusable, and HLS and DASH share one byte range type and variant pick.
- M1961: `dashsrc` skips a live segment that still fails after its retries.
- M1962: `hlssrc` and `dashsrc` restart at the live edge when a live origin starts its numbering or timeline over.
- M1963: `dashsrc` sends the init segment and keeps its place when a manifest reload picks another Representation.
- M1964: `whipsink` reconnects when the server closes the session with a DTLS close_notify.
- M1965: a run mutated by `GraphMutator` reuses the slots of removed elements and finished arms, so its heap stays flat.
- M1966: every str0m element ends a session when the peer closes it with a DTLS close_notify.
- M1967: `g2g-dotnet` C# bindings drive pipelines, edits and appsrc / appsink through the C ABI.
- M1968: `g2g.hpp` is a header-only C++17 wrapper over the C ABI.
- M1969: `surfacesink` copies RGBA frames into an Android app's `Surface` attached by channel name.
- M1970: `g2g-uniffi` Kotlin bindings drive pipelines, edits and appsrc / appsink, and attach a `Surface` on Android.
- M1971: Kotlin `AppSrc.pushBuffer` pushes a direct `ByteBuffer` with one copy, and `push` copies once less.
- M1972: `camera2src` requests and advertises a fixed `framerate`, so a launch line can link it to `videoflip` and `videoconvert`.
- M1973: `g2g-uniffi` generates Swift bindings, run by an example in CI.
- M1974: `surfacesink` presents `mediacodecdec gpu-output=true` textures to the Android `Surface` with no copy.
- M1975: `whepsrc` subscribes again after it loses its session when `reconnect` is set.
- M1976: an FLV seek counts its target from the earliest track's first timestamp, as `ffmpeg -ss` does.
- M1977: `g2g-launch --seek-at <position>:<seconds>` seeks once the sink reaches a position, through the new `attach_seek_controller`.
- M1978: a flushing seek after the end of the stream restarts playback, as in GStreamer, through `RunBuilder::with_seek_controller`.
- M1979: `dav1ddec` and `rav1ddec` drop the pictures they hold on a `Flush`.
- M1980: `flacparse` timestamps restart at the demuxer's landing after a seek.
- M1981: `flacparse` accepts only FLAC, so `oggdemux ! flacparse` negotiates without a `stream` choice.
- M1982: a bare `.flac` file seeks through `flacparse`, sample-exact against ffmpeg.
- M1983: `matroskademux` reads MP2 and MP3 tracks (`A_MPEG/L2`, `A_MPEG/L3`).
- M1984: `tsdemux` and `psdemux` take `stream=mp3` for their MPEG audio stream.
- M1985: the compressed audio parsers take their format at any channel count and rate.
- M1986: a demuxer linked to one consumer with no `stream` set picks the stream that consumer takes, so `tsdemux ! aacparse` negotiates.
- M1987: audio element pad templates list the channel counts and rates the element accepts instead of a fixed stereo shape.
- M1988: g2g-core builds with `runtime` and without `std` again.
- M1989: `alawdec` and `mulawdec` drop their redundant 8 kHz sink template alternative.
- M1990: the PCM filters that keep their input caps share one constraint and template set, and the audiofx templates take any channel count and rate.
- M1991: demuxers, parsers and network sources share one video placeholder of 16 to 65535 pixels at 1 to 240 fps.
- M1992: `flacparse` timestamps its frames with the sample clock the other audio parsers use.
- M1993: bare `.mp3`, `.aac` and `.ac3` files seek through their parsers, matching ffmpeg's decode from the target.
- M1994: `fmp4demux` and `flvdemux` end the stream before a seek after the end through the same call as the audio parsers.
- M1995: `srtsrc` answers callers with libsrt's handshake flags, NAKs a new gap at once and takes libsrt's `lossmaxttl` reorder tolerance.
- M1996: `srtsink` resends a lost packet with its original timestamp.
- M1997: `srtsrc` measures RTT from ACKACKs and paces its loss reports by it, and `srtsink` answers full ACKs with ACKACKs.
- M1998: `tsdemux` keeps a source restart's `Flush` from its decoders, so `srtsrc` with `keep-listening` no longer drops their frames between callers.
- M1999: `srtsrc` answers a caller's handshake with an HSRSP block, as libsrt does.
- M2000: SRT streams take AES-192 keys, and `srtsink` takes gst's `pbkeylen` property.
- M2001: `srtsrc` calls a listener, both SRT elements take gst's `uri`, and a listening `srtsrc` rejects callers by `streamid` and `pbkeylen`.
- M2002: `srtsrc` takes `mode=rendezvous`.
- M2003: `srtsink` takes `mode=listener` and `mode=rendezvous`.
- M2004: `srtsink` delivers its last packets before its SHUTDOWN, which now reaches a libsrt peer.
- M2005: SRT elements call and meet peers by host name.
- M2006: `srtsrc` delivers the packets it still holds when the peer shuts down.
- M2007: a seek resolves to served, refused or superseded, and every seekable element refuses a seek it cannot serve instead of dropping it.
- M2008: HLS and DASH VOD streams take `g2g-launch` seeks and start at the target frame.
- M2009: HLS plays and seeks across `#EXT-X-DISCONTINUITY` with running and stream time continuing in playlist time.
- M2010: DASH seeks cross Period boundaries, with stream time continuing in presentation time across Periods.
- M2011: live HLS and DASH streams take seeks inside their live window, and `g2g-launch` fails a seek a stream refuses.
- M2012: HLS and DASH take a seek while a segment downloads instead of after it.
- M2013: HLS and DASH take a seek while a live stream waits for its next reload, and HLS while a part downloads.
- M2014: a DASH manifest fails, as in gst, when a Period start is unknown or not after the Period before it.
- M2015: a seek reaches every seekable element of a pipeline, so HLS plays its separate audio and subtitle renditions from the seek target.
- M2016: byte-stream demuxers serve non-flushing seeks, carrying running time on without a `Flush`.
- M2017: `Segment::time` is signed, so TS streams with B frames report positions from the first PTS.
- M2020: a Matroska seek taken before the first frame counts from the earliest B frame's pts, as gst does.
- M2021: `vtencode` and `mfencode` force a keyframe on a downstream request, and `mfencode` marks its keyframes.
- M2022: the KLV RTP depayloader keeps timestamps counting up past the 32-bit wrap.
- M2023: `srtsrc` drops packets past its receive buffer, reads NAK ranges across the sequence wrap and fits each loss report in one packet.
- M2024: `ristsink` resends each packet once per NACK datagram, however often the NACK repeats it.
- M2025: `mediacodecenc` forces a keyframe on a downstream request, and the `mediacodec` feature now needs Android API 26.
- M2026: `srtsrc` corrects TSBPD for clock drift from ACKACKs and keeps its schedule across pauses longer than 35 minutes.
- M2027: `ristsrc` follows a sender that restarts with a new SSRC.
- M2028: `udpsrc` and `rtspserversrc` wait 20 ms before requesting a lost packet and cap the retries, as gst's `rtpjitterbuffer` does.
- M2029: a demuxer named after a local `filesrc` forwards the file's first stream the next element takes.
- M2030: the FLV `rtmpsrc` writes ends with the last tag's size, so gst's `flvdemux` keeps the last frame.
- M2031: `pipewiresink` fills one graph cycle per callback, so its clock gets an observation per cycle.
- M2032: an unset decode time is `FrameTiming::DTS_NONE`, so `mpegtsmux`, `mp4mux` and `flvmux` keep a real DTS of 0.
- M2033: closing a display window ends the run cleanly: every source sends `Eos` and the run returns its stats.
- M2034: `matroskademux` derives H.264 and H.265 decode times from the reorder depth, so a B-frame remux into MP4 writes `ctts`.
- M2035: `flvmux` writes the stream duration into `onMetaData`, and `filesink` applies the new `PipelinePacket::Overwrite`.
- M2036: a test runs pipelines 200 times and checks that the heap, open file descriptors and threads return to their starting level.
- M2037: `h264seiinserter` and `h265seiinserter` write a frame's `SeiUserDataMeta` into its access unit as registered and unregistered SEI user data.
- M2038: `tsdemux` forwards SCTE-35 sections as the new `PipelinePacket::SpliceInfo`, and `mpegtsmux scte-35-pid` writes them.
- M2039: `pipewirevideosink` publishes raw video as a PipeWire camera node other applications capture from.
- M2040: `vah264enc`, `vah265enc` and `vaav1enc` encode on VA-API GPUs through libavcodec.
- M2041: encoders mark their keyframe output, so `hlssink` cuts segments after `x264enc ! mpegtsmux`.
- M2042: `hlssink http-port` serves its playlist and segments over HTTP, and `httpserversink` streams MPEG-TS, fMP4 or Matroska to clients that join at the next keyframe.
- M2043: `examples/g2g-egui-video` draws pipeline video in an egui window on a wgpu device shared with g2g.
- M2044: `AppSinkPull::caps` returns the caps of the last frame pulled.
- M2045: `examples/g2g-gtk4-video` shows any launch line in a GTK4 window, DMABUF frames as `GdkDmabufTexture`.
- M2046: every TLS client and the WHIP server use rustls on ring instead of native-tls, so no build links OpenSSL.
- M2047: each release tag attaches `g2g-launch` and `g2g-inspect` binaries for Linux, macOS and Windows.
- M2048: each release tag publishes the Python bindings to PyPI as `glass2glass`.
- M2049: each release tag attaches an Android AAR of the Kotlin bindings for arm64-v8a and x86_64.
- M2050: `nvdec` and `nvenc` load the NVIDIA libraries at runtime, and the Linux release builds include them.
- M2051: `cuda`, `nvdec` and `nvenc` build on Windows and ship in the Windows release binary, and an element that cannot run here says why.
- M2052: `matroskamux` writes MJPEG tracks.
- M2053: release archives, wheels and the AAR carry the licences of the third-party crates they include.

## 0.10.0

Breaking: `LaunchFactory::with_usable` / `usable` return `Result<(), String>`, `ElementProbe::new` / `with_journeys` take an `ElementLogName`, `NegotiationFailure::NoOutputForInput` and `ParseError::BadValue` gain a field, g2g-plugins' `required_feature` is now `feature_gated_element`, `FeatureGatedElement` gains two fields, and `GstEquivalent` gains `BuildsOnlyOn`.

- M1893: the runner logs each packet an element receives or a source pushes at `log` / `debug` under its instance name, and silent drop paths log at `debug`.
- M1894: a CI job installs the README quick start's packages, tools and program in a clean `rust:1` container and runs them against the checkout.
- M1895: `DEVTOOLS.md` walks from a failing pipeline's symptom to the tool that explains it, and the README opens with a start-here path.
- M1896: unknown-element hints name the feature for `x264enc` and in plain `g2g-inspect`, `--validate-json` lists the conflicting caps fields, and videotestsrc `num-buffers` counts frames pushed as gst does.
- M1897: an element name gated to another OS gets a hint naming that OS instead of a `--features` rebuild that cannot work there.
- M1898: `pipewiresink` and `pipewiresrc` time each clock observation by PipeWire's own sample instant, so a late callback no longer skews the playout-rate fit.
- M1899: the `observe` dashboard page ships inside `g2g-plugins`, so a crates.io build with `observe` compiles.
- M1892: a caps range left open after negotiation fixates to the value nearest the source's default, so videotestsrc through `width=[100,200]` gives 200 as gst does.
- M1891: videotestsrc sends one still frame at `framerate=0/1` as gst does, an out-of-range property value names the property's declared range, and g2g-core log-capture tests ignore records from other test threads.
- M1890: rustdoc and `g2g-launch --help` no longer carry internal milestone tags.
- M1889: a failed negotiation names the field that blocks it with both sides' values, `g2g-inspect` prints caps as gst strings, and the `auto*sink` fallback says which sinks were skipped and why.
- M1888: `AUTHORING.md` opens with a complete element, compiled and run as a doc test, and documents negotiation through `caps_constraint_as_*`, and the README installs `g2g-inspect` and lists libxkbcommon.

## 0.9.0

- M1887: `init_from_env` prints warnings by default, and an `autovideosink` or `autoaudiosink` that falls back to `fakesink` warns, as gst's does.
- M1885: `srtsrc` drops a packet once the one after it is due, as libsrt does, and with `keep-listening` takes a new caller after the last one shuts down or stays silent for 5 s.
- M1886: `hlssrc` skips a live segment or part that answers 4xx and reloads the playlist, where it ended the run.
- M1884: `g2g-launch` ends by SIGPIPE only on a closed stdout, where a socket write to a reset RTSP server killed it.
- M1883b: `h265parse` keeps the RASL pictures after a CRA when a demuxer only lowers its segment's start.
- M1883: the mkv, flv, TS, PS and fragmented-MP4 demuxers lower their segment for a unit presenting before it, as gst's `matroskademux` does, where they clipped it.
- M1882: the HLS probe and `hlssrc` fetch only the `#EXT-X-MAP` byte range of a single-file CMAF variant.
- M1881: `flvmux` ends the file with the last tag's size, so gst's `flvdemux` keeps the last frame.
- M1880: `aacparse` drops LOAS frames until one carries a config and fails at end of stream when none did, as gst's does.
- M1879: `rtspsrc` with `reconnect` set reconnects when a live server closes the connection, where it ended the stream.
- M1878: the fMP4 readers read every track of a `moof` that holds several, as ffmpeg and mediamtx write, where they read only the first.
- M1875: `Mp4Demux` is a one-port `Mp4DemuxN`, which now takes `stream`, `track-id` and a seek, and announces a video track's frame rate.
- M1874: `TsDemux` is a one-port `TsDemuxN`, which now takes `stream`, `pid` and seeks, and re-sends its segment, caps, in-band config and MPEG-2 tune-in after a flush.
- M1877: a lone `fallbacksrc` over an RTSP session advertises the codec the camera reports instead of the H.264 placeholder.
- M1873: `RtspSrc` is a one-port `RtspSrcN`, which now probes the camera's real codec, reports live latency and keeps PTS steady across an empty reconnect, and fan-out sources open with `StreamStart` and a `Segment`.
- M1876: `flvmux`, `mp4mux`, `matroskamux` and `oggmux` fail at EOS on an input that sent frames but never its codec config, and write no track for an input that sent no frames, instead of writing an empty file.
- M1872: the MoQ, WebRTC, LiveKit, remote, RTMP, SRT and RTSP-server elements fail with `G2gError::Network` at connect or mid-stream, and WHIP/WHEP SDP POST and ONVIF failures name the HTTP status.
- M1871: a one-pad `oggmux` builds the fan-in muxer, and the single-input `OggMux` is removed.
- M1870: a one-pad `mpegtsmux` builds the fan-in muxer, and the single-input `tsmux::TsMux` is removed.
- M1869: a one-pad `flvmux` builds the fan-in muxer, and the single-input `FlvMux` is removed.
- M1868: tsdemux keeps its output timestamps continuous across a source restart, a flush with no seek behind it.
- M1867: hlssrc resolves the multivariant playlist again when a media playlist reload answers 4xx, so it survives an origin restart that drops its session.
- M1866: rtspsrc fails with `G2gError::Network(NetworkFailure::Connect)` during session setup and `G2gError::RtspStream` once media flows, and logs retina's message.
- M1860: a one-pad `matroskamux` or `mp4mux` builds the fan-in muxer, and the single-input `MkvMux` and `Mp4Mux` are removed.
- M1863: muxers take an unknown audio rate or channel count from the AAC or Opus config and fail when the stream states neither.
- M1861: a compressed audio rate of 0 intersects as a wildcard, and a caps string with no `rate` or `channels` leaves both open.
- M1865: a fan-in muxer takes a mid-stream input caps with an unknown framerate or geometry instead of failing with CapsMismatch.
- M1862: oggdemux with no `stream=` emits the file's first stream of the kind its consumer takes.
- M1864: LOAS/LATM AAC clears a leading data stream element's byte alignment as ffmpeg does, and aacparse reads a LATM config whose channels are in a program config element.
- M1855: the fan-out upstream error names the bin, and the flvmux, avimux and CMAF mp4mux refusals log what they refuse.
- M1859: Opus out of MPEG-TS keeps its channel count and an OpusHead through every demuxer and muxer, and mpegtsmux keeps in-band Opus headers out of the multiplex.
- M1858: ac3parse keeps 44.1 kHz frames whose padding word alternates.
- M1854: wavparse reads MP3 and AC-3 and cuts MS ADPCM past stereo at one block per channel.
- M1852: H.264/H.265 caps carry gst's `alignment`, MP4 and Matroska samples are `au`, and h264parse/h265parse keep them whole.
- M1846: oggdemux fails loud when the file has no stream of its selected codec instead of ending with no output.
- M1853: a caps string field whose value does not parse fails the parse instead of taking the default.
- M1845: fMP4 fragments without a tfdt continue their track's timeline instead of restarting at 0.
- M1851: a Matroska BlockGroup without a ReferenceBlock is a keyframe, so seeks find frames stored in BlockGroups.
- M1856: mpegtsmux keeps its multiplex and AAC carriage across a mid-stream caps change, so continuity counters no longer restart.
- M1844: mpegtsmux carries LOAS/LATM AAC as it arrives under stream type 0x11, and the other muxers refuse it.
- M1850: a TS seek counts its target from the earliest stream's first timestamp, as `ffmpeg -ss` does.
- M1837: LATM frames ahead of the stream's first StreamMuxConfig decode, as ffmpeg's do.
- M1836: TS and PS video ahead of a stream's first PES stamp is back-filled from it instead of starting at 0.
- M1843: mpegtsmux refuses USAC, which neither ADTS nor ffmpeg's LATM decoder carries.
- M1848b: a PMT version change adds the PIDs it lists to the TS stream list.
- M1848: `mpegpsdemux` lists every audio track and pins one with `stream-id`, so `current-audio` reaches a second MP2 track.
- M1839: the FLV, AVI and Matroska demuxers send AAC whose SBR runs at the core rate raw behind its config instead of ADTS-framing it.
- M1826: MP4/MOV video edit lists that replay or reorder media play each edit in turn.
- M1842: muxers keep the program config element of channel-configuration-0 AAC in the codec config.
- M1832: wavparse reads XMA in whole 2048-byte packets, so its decode no longer depends on the read size.
- M1847: `decodebin` and `parsebin` fan-outs split every container the inline bins play, WAV, FLV, IVF and elementary audio included.
- M1825: DivX packed B-frames get their own display times, and a PES or container stamp names the access unit whose picture starts in that buffer.
- M1838: a raw-audio caps filter that names only the format leaves rate and channels open, as in gst.
- M1841: a fan-in muxer that refuses a pad's caps names them in an error log.
- M1824: mpegpsdemux stops reusing the previous PES pts for unstamped audio, parsers give a PES stamp only to its first access unit, and tsdemux reads M2TS whole at any read size.
- M1831: AAC whose SBR output rate is not double its core rate goes raw instead of ADTS, and audioresample stamps its EOS tail after the last frame.
- M1830: the audio frame parsers keep the frame ahead of a mid-stream ID3v2 tag, and AacParse finds the first ADTS sync past junk longer than one read.
- M1829: Matroska Vorbis output takes each packet's own pts, and laced Vorbis frames take their lapped block durations.
- M1823: avidemux counts empty video chunks as frame slots and reads every video chunk as one frame whatever dwSampleSize says.
- M1835: `filesrc ! matroskademux ! decodebin` and `filesrc ! fmp4demux` on a fragmented file negotiate.
- M1828: decoded Opus pts start after the pre-skip, and Matroska Opus lace frames take their own coded duration.
- M1822: raw H.264, H.265, MPEG-2 and MPEG-4 elementary streams take their frame times from the stream rate, and wavparse stamps each buffer from its data offset.
- M1834: reported positions count from the stream's start time, so seeking to a position read back lands on the same frame.
- M1833: every demuxer counts a seek target from the stream's first timestamp, so `--seek` matches `ffmpeg -ss` on files that do not start at 0.
- M1819: the m961 tests check the AV1 track the demuxer and the file URI select, not the decoder name, since `ffmpegdec` outranks `rav1ddec` when both are built.
- M1827: MP3 LAME and M4A iTunSMPB encoder delay and padding are trimmed from the decoded audio.
- M1818: an HLS MPEG-TS variant's fan-out ports come from its first segment's PMT, so two tracks of one codec each reach their own port.
- M1821: `g2g-launch` drains the bus as each message is posted, so `checksumsink` runs at decode speed.
- M1816: byte-stream demuxers seek to the keyframe before the target and start the segment at it, so `--seek` lands on the frame `ffmpeg -ss` gives.
- M1817: bare fan-out refs into a fan-in muxer pick a stream of a kind the muxer takes, so `p. ! queue ! m.  p. ! queue ! m.  mp4mux name=m` remuxes.
- M1820: `vulkanvideodec` sets up every DPB slot at a gap-allowing H.264 stream's first IDR, so frame_num gap frames reach the driver from the start.
- M1815: `livesync` numbers its output frames, so a filler no longer repeats the last frame's sequence.
- M1814: `splitmuxsrc` and `g2g-discover` type a stream selection's properties the way a launch line does.
- M1813: `nvdec` refuses H.264 slice groups and parses each frame of a VP9 superframe separately.
- M1812: a parse error for a missing decoder names the stream in gst caps syntax (`video/x-vp9,width=352,height=288`).
- M1808: `matroskademux`, `tsdemux` and decodebin fan-outs carry each of several same-codec tracks on its own port.
- M1810: `nvdec` refuses a stream outside the GPU's decode limits with the reason, and names the CUDA call and error that fail.
- M1804: `parsebin` demuxes and parses without decoding, so `filesrc ! parsebin name=p p.video_0 ! mux. p.audio_0 ! mux.` remuxes a file.
- M1811: `nvdec` repeats a VP9 frame that is still held downstream.
- M1809: `qtdemux` fails with `SeekRefused` on a seek that arrives once its samples have gone out.
- M1807: `g2g-launch` ends quietly when its stdout closes, as `gst-launch` does.
- M1806: `tsdemux` counts a seek target from the file's first PTS, and `qtdemux` seeks.
- M1803: `decodebin current-video=N` / `current-audio=N` decode the Nth video or audio stream of an mp4, mkv or ts file.
- M1802: `g2g-launch --seek <seconds>` runs a pipeline from one flushing seek made before the first frame.
- M1805: `vulkanvideodec` passes the frames an H.264 frame_num gap infers to the driver, which RADV needs.
- M1801: `nvdec` decodes VP9.
- M1800: a failed HLS or DASH fetch logs its URL and cause, and `rtspsrc` logs the RTSP error that ends a session.
- M1799: `nvdec` drops the pictures waiting for output at a CRA that follows an end of sequence.
- M1798: `nvdec` refuses 12-bit, mixed-depth, SP/SI-slice and tiles-with-WPP streams it decoded wrong.
- M1797: `videocrop` crops RGB, P010 and alpha frames, so a clean aperture no longer fails them.
- M1796: a tagged codec's 4:2:2 or 4:4:4 output reaches a converter again.
- M1795: embedded cover art reads into a `Tag::Image` from MP4, FLAC, VorbisComment and ID3.
- M1794: `mjpegdec` decodes JPEGs zune-jpeg rejects through libavcodec.
- M1793: `mjpegdec` decodes RGB-coded JPEGs.
- M1791: MP4 demuxing reads MPEG-1 and MPEG-2 video in an mp4v entry.
- M1790: `Registry::build_uridecodebin`, `gapless_playbin` and a single-stream `fallbacksrc` crop an MP4 clean aperture.
- M1789: a lone `playbin` plays through the `video-sink` and `audio-sink` its line names.
- M1788: a bare `uridecodebin` over an MP4 file declares its first video track's codec instead of H.264.
- M1787: `vulkanvideodec` emits AV1 frames coded below the sequence size at their own size.
- M1786: `vulkanvideodec` drops AV1 OBUs outside operating point 0.
- M1792: `matroskademux` and its multi-output form fail the stream on any selected track whose ContentEncoding they cannot undo, and playbin leaves such tracks out.
- M1785: `matroskademux` decrypts WebM Encryption (AES-CTR) tracks with keys supplied per `ContentEncKeyID`, behind `matroska-decrypt`.
- M1782: an MP4 clean aperture crops through mp4src, a bare uridecodebin, the uridecodebin / decodebin / fallbacksrc fan-outs and playbin, and survives av1parse and the start-code parsers.
- M1781: `vulkanvideodec` applies AV1 film grain to 10-bit pictures on the GPU-texture path.
- M1780: `vulkanvideodec` decodes AV1 frames split into frame header and tile group OBUs and outputs the top spatial layer of a scalable stream.
- M1784: `livekitdatasink` and `livekitdatasrc` send and receive LiveKit user data packets as data-only room participants.
- M1783: `matroskademux` undoes chained `ContentEncoding`s and a compressed `CodecPrivate`, plus bzip2 and lzo behind `matroska-compression`.
- M1779: `pipewirevideosrc` captures planar frames sent as one data block per plane.
- M1777: CI runs on Ubuntu 26.04 with rust-cache keyed on the runner image, pipewire-rs 0.10, and a vendored cros-libva that builds against libva 2.23.
- M1778: `vulkanvideodec` refuses H.264 and H.265 streams and AV1 frames above the GPU's maximum decode size instead of decoding zeros.
- M1776: `kmssink` and `cudakmssink` absorb the orientations their plane shows instead of all or none, and `videoflip` remaps any turn the sink cannot apply.
- M1775: `avidemux` reads I420 written by GStreamer's `avimux`, whose plane rows are padded to four bytes.
- M1774: `tsdemux` demuxes LOAS AAC carried under the ADTS stream type (0x0F), so `decodebin` plays it.
- M1769: `vulkanvideodec` refuses H.265 below the GPU's minimum decode size, as it already did H.264 and AV1, and auto-plug decodes such streams in software.
- M1735: `ristsink` adds the RIST RTP header extension (`sequence-number-extension`, `drop-null-ts-packets`) and `ristsrc` removes it, restoring deleted null packets.
- M1734: `ristsink` / `ristsrc` bond several links (`bonding-addresses`, broadcast or round-robin) and send or join multicast groups.
- M1773: `dav1ddec` and `rav1ddec` keep their in-flight pictures across a mid-stream reconfigure, and `av1parse` stops releasing temporal units early once its input has split one.
- M1770: an MP4 / MOV video track with a clean aperture (clap) box decodes cropped to it through decodebin, matching ffmpeg, and a bare videocrop crops to a frame's CropMeta.
- M1768: h264parse / h265parse no longer drop slice bytes from a TS stream whose PES packets split access units (Apple's HLS examples).
- M1729: avidemux reads BI_RGB, YV12 and Y800 / GREY, qtdemux reads `raw ` RGB and ARGB, via new GRAY8 / BGR / BGRx / ARGB raw formats.
- M1728: qtdemux reads QuickTime `in24` / `in32` / `fl32` PCM, version 2 `lpcm` and `msVo` Vorbis, and names the PCM layouts it cannot carry.
- M1767: `wgputodmabuf` exports a tight odd-width NV12 or I420 frame at the core row stride instead of refusing it.
- M1772: WgpuPreprocess rebuilds its GPU buffers when the input size changes mid-stream.
- M1737: kmssink and cudakmssink apply an OrientationMeta through the primary plane's rotation property and d3d11sink through the video processor's rotation and mirror, so a videoflip in front of them attaches the descriptor instead of remapping pixels.
- M1739: `vorbisdec` labels its output channel layout, so 3- and 4-channel Vorbis no longer resolve to the 2.1 and 4.0 defaults.
- M1738: `dav1ddec` and `rav1ddec` output only the highest spatial layer of a scalable AV1 stream, matching the reference md5s of `av1-1-b8-22-svc-L2T1` and `L2T2`.
- M1771: WgpuPreprocess forwards its own output caps when the runner sends them, so RGBA -> NV12 -> scale -> preprocess -> inference chains run.
- M1724: VulkanVideoDec AV1 passes 201/240 AV1-TEST-VECTORS on NVIDIA and 237/240 on RADV (CDEF strengths, global motion, inherited reference state, 10-bit film grain).
- M1731: tsmux and tsmuxn write ER AAC, ELD and USAC as LOAS/LATM (stream type 0x11), and tsdemux and ffmpegaudiodec play LOAS AAC.
- M1726: wgpupreprocess imports odd-size NV12 GPU textures, packed or two-plane, and odd-size NV12 dma-bufs whose stride holds a chroma row.
- M1725: videoflip flips and rotates odd-size subsampled frames plane by plane, matching ffmpeg byte for byte.
- M1765: DashSrc and HlsSrc retry a media segment or live playlist reload that fails with a transport error, 5xx, 404 or 425 before ending the run.
- M1733: DashSrc measures the server clock from the ntp and sntp UTCTiming schemes and falls through to the next UTCTiming element when one fails.
- M1732: a live DASH SegmentTimeline or SegmentList entry is fetched only once its availability time has passed, and a negative @r repeats to the next entry or the Period end.
- M1736: unixfdsink reuses memfds from a bounded pool once receivers release them, and stops holding a client's oldest memfds past 64 unreleased.
- M1727: decodebin and playbin weigh decoders by the picture size of MP4, Matroska and MPEG-TS input.
- M1766: an HTTP request that fails before a response status names the failed stage, such as a refused connection, instead of a generic hardware error.
- M1721: `VulkanVideoDec` outputs an odd-size picture on the two-plane `NV12` / `P010` texture as an even-rounded texture carrying the picture size, and `wgpudownload` reads it at the picture size.
- M1722: `WgpuSink` presents odd-size NV12 from system memory, packed textures and even-rounded two-plane textures.
- M1723: `wgpupreprocess` converts NV12 at an odd width or height from system memory.
- M1720: `ortinfer`, `executorchinfer` and `ortsegment` run the session on tokio's blocking pool under the `offload` feature, and `tools/ortinfer-bench.sh` takes `RUNNER=cooperative`.
- M1714: `whisper-cuda`, `whisper-vulkan`, `llama-cuda` and `llama-vulkan` build the GPU kernels, with `use-gpu`, `gpu-device` and `n-gpu-layers` properties.
- M1715: `llamachat history-turns=N` keeps the last N exchanges and one KV cache across frames, and `reset` clears them.
- M1716: `tools/ortinfer-bench.sh` times `ortinfer` against the hosted gst-python-ml detector on the same YOLO11m model.
- M1713: `detectionpostprocess` decodes YOLO pose and oriented-box heads and maps coordinates back through a letterboxed input.
- M1718: `decodebin` picks the cheapest decode chain by measured per-frame cost when the input's picture size is known.
- M1717: `vulkanvideodec` decodes 99 of 135 JVT H.264 vectors bit-exact and refuses field-coded, FMO and SP streams with a named error.
- M1719: `vulkanvideodec` decodes 146 of 188 HEVC vectors bit-exact and refuses 4:2:2/4:4:4, above-10-bit and range-extension streams with a named error.
- M1709: the hardware, platform and AV1 decoders carry each access unit's metadata to its decoded picture.
- M1710: `rtspclientsink`, the RTSP server ingest and the WebRTC elements carry each frame's capture time.
- M1711: `tracker` adds a persistent ByteTrack id to each `AnalyticsMeta` detection.
- M1712: `CTensorModel` runs a C inference runtime as a `TensorModel` through one callback, with no allocation.
- M1708: `rtspclientsink` reconnects from its session task, so a session dropped during a stall is back before the next frame.
- M1699: `rtspsrc` and `rtspsrcn` restart the `reconnect` budget after each session that carried media.
- M1698: `rtspclientsink` sends keepalives and sender reports from a session timer, so a stalled upstream keeps the session.
- M1697: `rtspclientsink reconnect=N` republishes from the next keyframe after the server drops the session.
- M1696: `rtspclientsink` sends a GET_PARAMETER or OPTIONS keepalive ahead of the session timeout, as gst does.
- M1695: `rtspclientsink` sends an RTCP sender report per stream every `rtcp-sr-interval`, on one NTP mapping of PTS.
- M1705: the MCU keyword graph's MicroFlow scores match the TFLite interpreter exactly and ONNX Runtime within 5 int8 steps, persisted as `Oracle` evidence.
- M1704: a heap-free keyword-spotting graph runs bit-exact on QEMU Cortex-M4 under the no-heap, panic-free and footprint proofs.
- M1703: heap-free `ImageResize` and u8 input to `Int8Quantize`, the vision front end of an MCU model.
- M1702: heap-free `LogMelSpectrogram` and `Int8Quantize` transforms in `g2g-mcu`, the audio front end of an MCU keyword model.
- M1701: the `microflow` feature of `g2g-mcu` runs a MicroFlow-compiled `.tflite` model as a `TensorInference` backend.
- M1700: `TensorInference`, a heap-free `g2g-mcu` inference transform over a `TensorModel` backend seam, `Caps::Tensor` in and out.
- M1692: a live `dashsrc` computes segment availability on the server clock its MPD's `UTCTiming` element measures.
- M1691: a live `dashsrc` entering a Period waits for its first segment instead of requesting segments not yet available.
- M1690: the HLS playlist fetch of `uridecodebin`, `playbin` and `decodebin` runs when the line is parsed inside a tokio runtime.
- M1685: `g2g-launch` and `g2g-launch-py` print the `running...` progress line only when stderr is a terminal.
- M1684: a terminal fan-in element (`rtspclientsink`, `webrtcsessionsink`, `livekitsink`) reports the `sink` telemetry role, so observers summing packets into sinks count its frames.
- M1683: `hlssrc location=X ! decodebin name=d` decodes each muxed stream of the playlist on its own `d.` branch.
- M1682: a bare `d.` or `s.` fan-out branch reads the first free stream its first element takes, as gst links a pad by caps.
- M1681: a fan-out stream no `d.` or `s.` branch reads is dropped and the linked branches play, as gst leaves its pad unlinked.
- M1680: the `rtsp://` probe of `uridecodebin` and `playbin` runs when the line is parsed inside a tokio runtime.
- M1673: `dashsrc`, `hlssrc` and `httpsrc` fail with the new `HardwareError::Http` carrying the status a server refused a request with.
- M1672: `moqtsrc` plays the H.264 or H.265 video of a `.hang` broadcast, the packaging moq.dev's public relay carries.
- M1671: `dashsrc` stops a live `@duration` Period at its end and joins the Period holding the live edge.
- M1661: `rtspclientsink` publishes H.264, H.265, AAC and Opus pads to an RTSP server over TCP-interleaved or UDP, with Basic or Digest auth.
- M1660: RTP packetizers for H.265, AAC and Opus, an SDP writer shared with the RTSP server, and a sans-IO RTSP publishing client.
- M1652: `rtspsrc name=s` with several linked pads plays a pad per stream off one session, as gst's `rtspsrc` does.
- M1651: an `http://` or `https://` URL ending in `.m3u8` is an HLS URI for `uridecodebin` and `playbin`.
- M1650: `uridecodebin uri=X name=d` decodes each stream of a file, RTSP or HLS URI on its own `d.` branch, and a bare `d.` decodes an audio port too.
- M1642: `decklinkaudiosink` plays 48 kHz S16LE or S32LE PCM in 2, 8 or 16 channels on the device of its `decklinkvideosink`.
- M1641: `decklinkvideosink` schedules UYVY, BGRA, v210 and r210 frames on an SDI output for Blackmagic Design DeckLink and offers the board clock.
- M1640: the `decklink` feature builds a shim over the vendored SDK 16.0 headers that loads `libDeckLinkAPI.so` at runtime.
- M1632: `videoconvert` converts to and from r210 through the new `GBR_10LE` raw format, matching ffmpeg's r210 codec byte for byte.
- M1633: `qtdemux`, `avidemux` and `matroskademux` emit `v210` video as v210 raw video.
- M1631: `videoconvert` converts to and from v210, matching ffmpeg's v210 codec byte for byte.
- M1630: `v210` and `r210` are new raw formats, with the row strides and bit layouts GStreamer gives them.
- M1625: `av1parse` tests cover the Main 10 colour config, operating parameters and a header cut before its trailer.
- M1624: `h265parse` tests cover the RASL filter reset on a flush and inter-predicted RPS edge cases.
- M1623: `av1parse` reads the uvlc stop bit, so timing info with the largest ticks per picture parses.
- M1622: `av1parse` tests cover the sequence header, OBU extension headers, reframing checks and keyframe detection.
- M1621: `h265parse` tests cover the SPS fields and bounds, scaling lists, sub-layers and short-term RPS derivation.
- M1620: `h264parse` tests cover the SPS fields, crop units, separate colour planes and per-level reorder depth.
- M1615: `ffmpegdec` skips a tagged codec's packet libavcodec rejects as an unknown error and converts to the packed RGB the negotiation picked.
- M1610: `checksumsink` posts each buffer's pts and digest as the new `BusMessage::Checksum` under its instance name, in launched pipelines too, and `g2g-launch` prints the lines on stdout as gst-launch does.
- M1608: `dashsrc` keeps playing the current Period of a live multi-Period MPD when older Periods age out.
- M1607: `rtmpsink` announces its acknowledgement window, so publishing to mediamtx no longer stalls.
- M1606: `fmp4demux` negotiates behind an HLS, DASH or MoQ source, where it failed to fixate before the init segment arrived.
- M1605: a `tsdemux name=d` behind a network source gives each branch the stream its first element takes.
- M1604: `srtsink` publishes to mediamtx, with a new `streamid` property and the live-mode handshake flags.
- M1603: `rtspsrc` and `rtspsrcn` play an H.265 track, which they labelled H.264.
- M1602: `avdec_h265` resolves to `ffmpegdec`, as `avdec_h264` does.
- M1601: a bare `decodebin` behind a network source no longer opens the source's `location` URI as a file and logs a spurious open error.
- M1600: `avidemux` keeps the cut last chunk of a truncated file for a tagged long-tail video stream, as libavformat does.
- M1599: with `ffmpeg-long-tail`, `wavparse` forwards a WAV codec g2g has no caps for under its format tag, so GSM 6.10 and TrueSpeech WAV files decode.
- M1598: Matroska PCM tracks negotiate through `audioresample`, `matroskademux` offering a fixed default rate and channel count as `avidemux` does.
- M1597: an AVI `##pc` palette change rides the next frame as the new `PaletteChange` frame meta, which `ffmpegdec` applies.
- M1596: `decodebin` fans a multi-stream Ogg file out to one decoder per stream.
- M1595: the mp4 demuxers keep the cut last sample of a truncated file for a tagged long-tail video track, as libavformat does.
- M1594: VC-1 in an ISMV track decodes with its `dvc1` sequence header as extradata.
- M1593: fragmented mp4 keyframes follow the `trun` and `tfhd` sample flags, and every sample of an intra-only codec is a keyframe.
- M1590: with `ffmpeg-long-tail`, AVI, QuickTime and Matroska streams of codecs g2g has no caps for decode through libavcodec under their container tag.
- M1592: `ffmpegdec` with the cuvid backend fails on a codec that has no cuvid decoder instead of panicking.
- M1589: the mp4 demuxers and `matroskademux` emit ProRes and DNxHD as typed codecs, which `ffmpegdec` decodes, ProRes 4444 alpha as the new `A444p12` raw format.
- M1588: `oggdemux` and `matroskademux` emit Theora as `VideoCodec::Theora` with its headers in band, which `ffmpegdec` decodes.
- M1587: `avidemux`, `matroskademux` and `qtdemux` emit uncompressed I420, YUY2 and UYVY video as `Caps::RawVideo`, UYVY being a new raw format.
- M1586: `aacparse` emits the last ADTS frame of a file that ends in an ID3v1 tag.
- M1585: `avidemux` reads `VP60` to `VP62` as plain VP6, which `ffmpegdec` decodes, and the mp4 demuxers read Avid `AVDJ` motion JPEG.
- M1584: typefind finds an ADTS, AC-3, MP3 or MPEG-PS stream that starts after leading bytes, as in a file cut mid-frame or padded.
- M1583: typefind recognizes an MPEG-1/2 video elementary stream, so `decodebin` decodes `.m2v` files.
- M1582: the mp4 demuxers read a truncated QuickTime PCM track up to the cut instead of refusing its frame count.
- M1581: `avidemux` reads the H.264 framing from the stream's `avcC`, and `h264parse` takes a buffer that walks as length-prefixed NALs for one.
- M1580: `jpegparse` keeps the two field images of an interlaced AVI motion JPEG frame together and `mjpegdec` weaves them into one frame.
- M1578: `FfmpegAudioDec` skips an access unit libavcodec rejects and decodes on, as the ffmpeg CLI does.
- M1577: a bare `decodebin` fails at launch naming an unsupported codec, or the missing audio or video stream, across TS, PS, FLV, MP4, Matroska, WAV and still images.
- M1576: `matroskademux` skips damaged data inside a Cluster to the next Cluster, as ffmpeg does.
- M1575: `flacparse` passes a chained Ogg-FLAC file through to its last link, so `decodebin` decodes every link.
- M1574: the mp4 demuxers end an audio track where its edit list ends, and cut raw PCM tracks to the edit themselves.
- M1573: the mp4 demuxers apply every media edit of an edit list, cutting the media between edits, and skip a leading empty edit.
- M1572: `flvdemux` reads every H.264 packet as length-prefixed, so a NAL of 256 to 511 bytes is no longer mistaken for Annex-B.
- M1571: `avidemux` walks a `rec ` list only directly inside `movi`, so nested lists no longer overflow the stack.
- M1570: `mjpegdec` decodes a frame that carries no Huffman tables with the ITU-T T.81 Annex K defaults, as AVI motion JPEG expects.
- M1569: a bare `decodebin` plugs `mulawdec` and `alawdec` for a mu-law or A-law AVI audio stream.
- M1568: `matroskademux` maps `A_PCM` tracks to raw PCM, `oggdemux` forwards VP8 video, and `decodebin` names a Theora stream instead of plugging an audio chain for a video request.
- M1567: the mp4 demuxers read QuickTime `twos`, `sowt`, `raw `, `alaw` and `ulaw` PCM and MP3 tracks, and `qtdemux stream=` names the audio track by format.
- M1566: `tsdemux` takes the last PMT entry of a PID listed twice and forwards DVB AC-3 from a private PES.
- M1565: `mpegpsdemux` forwards only the first stream of the selected codec, and a `PsDemuxN` selection picks one of several tracks of a codec.
- M1564: `avidemux` reads an AVI cut short by the end of the file up to its last complete chunk, as ffmpeg and gstreamer do.
- M1563: `qtdemux stream=aac` reads a fragmented file's audio from its fragments, and AAC with 960-sample frames leaves raw behind its AudioSpecificConfig.
- M1562: `matroskademux` ADTS-frames AAC blocks from the track's AudioSpecificConfig and sends ER AAC, ELD and USAC raw behind it, so Matroska AAC decodes.
- M1561: `ac3parse`, `aacparse` and `mpegaudioparse` stamp each frame with its own chunk's demuxer time when frames arrive one per chunk, so the segment clip no longer drops transport-stream audio.
- M1560: `tsdemux` and `mpegpsdemux` open the stream at the first DTS, so the open-GOP B frames ahead of the first I frame stay in the segment.
- M1559: `tsdemux` forwards only the first PMT stream of the selected codec, and a `TsDemuxN` selection picks one of several tracks of a codec.
- M1558: the mp4 demuxers read negative version 0 `ctts` and `trun` offsets as signed, so the segment clip no longer drops every other frame of those files.
- M1557: every audio decoder trims its decoded samples to the upstream segment, so an mp4 edit list drops the AAC priming as ffmpeg does.
- M1554: an `A420` raw format carries alpha, `ffmpegdec` emits it for VP6-alpha and `videoconvert` converts it to I420 and RGBA.
- M1553: every video decoder drops the pictures outside the upstream segment, so an mp4 edit list cuts frames whichever decoder runs.
- M1556: the MP4, Matroska and FLV muxers store ER AAC, ELD and USAC raw behind their AudioSpecificConfig, `flvdemux` and `avidemux` send them that way, and `mpegtsmux` refuses them.
- M1555: `h265parse` drops the RASL pictures of a CRA that starts the stream, so `decodebin` outputs only decodable pictures.
- M1550: FLV VP6 units keep their dimension byte and `ffmpegdec` decodes VP6-alpha to I420, so those files decode at the right size and remux byte-exact.
- M1548: `qtdemux` applies a video track's edit list, so `ffmpegdec` drops the frames the edit cuts.
- M1549: `qtdemux` sends ER AAC, ELD and USAC access units raw behind their AudioSpecificConfig, which `ffmpegaudiodec` opens the decoder with.
- M1552: `iv8demux` reads IndigoVision 8000 files, and `decodebin` plugs it from the file header.
- M1551: `tsdemux` keeps the PES packets a stream sends before its PMT and emits them once the PMT arrives.
- M1547: `vpxenc` binds libvpx in-tree with bindgen, so the `vpx` feature builds against libvpx 1.15 and libclang 22.
- M1546: a bare `decodebin` on an FLV selects the codec its tags carry, so VP6 and Sorenson FLV files decode.
- M1545: `filesrc` checks a container extension against the file header, and `mpegpsdemux` fails a stream with no pack header.
- M1544: `decodebin` puts `mpegvideoparse` ahead of the MPEG-2 decoder, so a transport stream whose PES packets split pictures decodes cleanly.
- M1543: `matroskademux` reads a Cluster block by block, so a file cut short inside a Cluster keeps its complete blocks.
- M1531: g2g-core tests pin the solver failure links and preferences, runner entry points, drift-clock fit, link reverse signals and slice sharing that cargo-mutants found untested.
- M1523: `whepsrc` drops video until the first keyframe through the shared WebRTC receiver, like the other WebRTC sources.
- M1495: `matroskademux` reads Vorbis and MJPEG tracks, including MJPEG behind a `V_MS/VFW/FOURCC` id.
- M1494: typefind needs two parameter sets and well-formed NALs for H.264 and H.265, skips ID3 ahead of ADTS, and types raw MPEG-4 Part 2.
- M1493: auto-plugging counts raw PCM in every sample format as decoded audio, so `decodebin` plays U8 PCM in AVI.
- M1492: a bare `decodebin` names the codec when the container's demuxer drops the stream, instead of falling through to the default H.264 port.
- M1491: a bare `decodebin` on Ogg selects any audio bitstream it reads, so Vorbis behind Theora no longer plugs the Opus default.
- M1490: a bare `decodebin` decodes the container stream the next element accepts, so `decodebin ! audioconvert` gets the audio track.
- M1542: `ffmpegdec` skips access units libavcodec rejects instead of failing the stream.
- M1541: `h264parse` and `h265parse` read a raw stream with bytes before its first start code as Annex-B.
- M1540: `jpegparse` skips padding and trailers between JPEG images instead of failing the stream.
- M1502: mp4 AAC with a program config element decodes, and ER AAC, ELD and USAC fail loud in the demuxer.
- M1501: mp4 demuxers put a new sample description's parameter sets in-band where the track switches to it.
- M1500: the single-output `qtdemux` reads fragmented, truncated and version 1 files, the video track behind an audio track, and VP8 / MJPEG.
- M1522: `mp4mux` text and audio samples with no decode timestamp decode when they present, so a first cue keeps its start time in a fragmented file.
- M1513: `flacparse` ends a frame only at a sync that continues the frame number or closes a valid CRC-16, and drops a truncated last frame.
- M1512: `opusdec` decodes multichannel Opus with the `OpusHead` channel mapping or the RFC 7845 defaults.
- M1511: `mkvdemux` and `MkvDemuxN` forward only the first track of the selected codec.
- M1510: `wavparse` stops at the end of the `data` chunk and emits whole sample frames only.
- M1521: `rtspsrc` and `rtspsrcn` negotiate a placeholder frame rate when the SPS declares none, so such streams decode.
- M1520: `srtsrc` sends full ACKs with its free receive buffer, so a libsrt caller no longer stalls after 8192 packets.
- M1482: duplex sessions expose their ICE, codec, linger and spare-pad knobs as runtime properties.
- M1481: the single-output `qtdemux` offers every mp4 video codec at negotiation, so `qtdemux ! h265parse` builds without `stream=h265`.
- M1480: `mpegtsmux` carries Opus as a private PES with the Opus descriptors and control headers.
- M1479: `matroskamux` writes DocTypeVersion 4 plus MuxingApp and WritingApp.
- M1478: `hlssink` times an fMP4 segment by its first track instead of adding every track's fragments.
- M1477: the fragmented mp4 muxers take an untimed first sample's duration from the caps framerate and write composition offsets in the `trun`.
- M1476: the str0m source elements share one receive helper for mid routing, the keyframe gate, and PLI.
- M1530: g2g-core tests pin the caps intersect, gst string, colorimetry code, pts and system-domain behavior that cargo-mutants found untested.
- M1475: the KVS elements take `ice-transport-policy` and default to the regional STUN server, and `kvswebrtcsink` serves viewers in turn over a reconnecting signalling socket.
- M1474: `WebRtcDataSink` ends the stream by closing the data channel, and `WebRtcDataSrc` ends on the peer's channel close.
- M1473: `kvswebrtcsink` and `kvswebrtcsrc` signal through an Amazon Kinesis Video Streams channel as master and viewer, behind the `webrtc-kvs` feature.
- M1472: `whipserversrc` takes `max-publishers` concurrent publishers, each on its own video + audio pad pair with its own stats handle.
- M1471: `janusvrsrc` subscribes to a Janus VideoRoom publisher and emits its video and Opus, and `janusvrsink` unpublishes before it leaves.
- M1470: the LiveKit elements allocate on the TURN servers the JoinResponse hands out (or `turn-server`), with `ice-transport-policy=relay` forcing the media through them.
- M1469: `janusvrsink` publishes one track into a Janus VideoRoom over the Janus WebSocket API, behind the `webrtc-janus` feature.
- M1468: `whipserversrc` serves HTTPS from `tls-cert-file` / `tls-key-file` and answers an ICE-restart PATCH with fresh credentials instead of 501.
- M1467: the WebRTC sink, WHEP sources and `whipserversrc` expose live connection counters (bytes, packets, NACK / PLI, RTT, loss, BWE) through `stats_handle()`.
- M1466: `whipserversrc` accepts a WHIP publisher (browser, OBS or `webrtcsink`) and emits its video and Opus on two pads.
- M1465: the WebRTC and LiveKit elements carry VP8, VP9, H.265 and AV1 as well as H.264, with a `video-codec` property on the receiving sources.
- M1464: `ortinfer` takes `execution-provider=tensorrt|openvino|rocm|migraphx` behind matching features, failing loud when the provider cannot be enabled.
- M1463: `whispertranscribe` and `llamachat` run whisper.cpp transcription and llama.cpp chat turns behind the `whisper` and `llama` features.
- M1462: `executorchinfer` runs a `.pte` model through the ExecuTorch runtime behind the `executorch` feature.
- M1461: `mfencode` stamps a frame that has no duration with the configured rate's period, since the MS encoder rejects a sample without one.
- M1460: Windows CI runs the `mfencode` test, which now covers frames with no duration.
- M1459: the LL-HLS test server starts publishing parts at the client's first request.
- M1458: `mp4src` and `fmp4demux` report a constant frame rate, and the start-code parsers keep an upstream-declared one.
- M1457: `dav1ddec` and `rav1ddec` keep an undeclared frame rate unknown instead of reporting 1 fps.
- M1456: `h264parse`, `h265parse` and `av1parse` keep an upstream-declared frame rate when the bitstream codes none.
- M1455: `mfencode` stamps a sample with the frame's own duration, or none when neither the frame nor the caps give one.
- M1454: `decodebin` fails a file whose content no sniff recognizes with `UnrecognizedContent` instead of assuming MPEG-TS.
- M1453: `mp4demux` and `mkvdemux` report a constant frame rate from the `stts` delta or `DefaultDuration` instead of leaving it unknown.
- M1452: `mfencode` keeps an undeclared frame rate unknown in its output caps instead of reporting 30 fps.
- M1451: `vtdecode` and `vtencode` keep an undeclared frame rate unknown instead of reporting 30 fps.
- M1450: `mediacodecdec` and `mediacodecenc` keep an undeclared frame rate unknown instead of reporting 30 fps.
- M1449: a mid-stream `videoscale ! videoconvert ! caps` chain scales to the downstream pin instead of passing its input size through.
- M1448: `ivfdemux` reads the header rate and scale as a timestamp timebase and leaves the frame rate unknown.
- M1447: a raw AV1 `.obu` file is typed by content and `av1parse` splits it into temporal units, so `filesrc ! decodebin` plays it.
- M1446: the ST 2110 RTP sinks declare native accept sets instead of the legacy sink bridge.
- M1445: the audio sinks declare native accept sets instead of the legacy sink bridge, and refuse a placeholder rate or channel count at configure.
- M1444: the solver's legacy intercept bridge (`LegacySource`, `LegacyTransform`, `LegacySink`) is gone, and an element that declares no constraint passes caps through.
- M1443: mid-stream re-solves and `ReFixate` retries seed the solver with a native `Produces` set.
- M1442: `wgpudmabuf` and `metalvideosink` declare native caps constraints.
- M1441: `svtjpegxsenc`, `svtjpegxsdec`, the SAMPLE-AES decrypter and v2 plugin elements declare native caps constraints.
- M1440: demuxers and muxers declare their input caps as native constraints, and a muxer's default output is a native `Produces` set.
- M1439: a source without its own caps constraint produces the caps its `intercept_caps` returns as a native `Produces` set.
- M1438: `vulkanvideodec` also refuses an AV1 frame coded below the device minimum, and auto-plug compares H.264 at its coded size.
- M1437: a test pins `cudaglsink` and `cudakmssink` refusing non-NV12 input at negotiation.
- M1436: `uridecodebin` fails an unreadable or unrecognized `file://` URI with its own error instead of falling back to `Mp4Src`.
- M1435: `ffmpegdec`'s CUDA backend rejects an explicit non-NV12 output format and a 10-bit surface instead of overriding or mislabelling them.
- M1434: `ffmpegdec` and `mfdecode` keep an undeclared frame rate unknown instead of reporting 30 fps.
- M1433: `vulkanvideodec` refuses H.264 and AV1 below the GPU's minimum decode size, and auto-plug skips it there, so small AV1 streams no longer decode to gray.
- M1432: decoder auto-plug skips `nvdec` below NVDEC's reported minimum size, so small AV1 streams decode in software.
- M1431: auto-plug builds `ffmpegdec` in `Auto` mode unless the downstream pins a format, so 10-bit AV1 decodes through `decodebin ! videoconvert`.
- M1430: `vulkanvideodec` announces the bit depth it decodes, so a Main 10 stream decodes through a launch line.
- M1429: a geometry capsfilter after a decoder offering several output formats, such as `vulkanvideodec`, now negotiates.
- M1428: ST 2110-20 packets are padded to one size and sent as UDP GSO writes, so 1080p60 meets its pacing schedule.
- M1427: Android clippy no longer fails on the parse-scope thread local.
- M1426: unused imports in `timestampburn`, `mfdevice` and the `mfcommon` tests no longer fail feature-gated builds, and the element docs are regenerated.
- M1425: g2g-core tests share one recording sink and one counting sink.
- M1424: one Vulkan bitstream buffer constructor serves the one-shot and streaming decode paths.
- M1423: the re-framing parser converts AVCC input in the framer's buffer instead of copying it twice.
- M1422: h265parse and the Vulkan decoder share one walk of the H.265 SPS between the conformance window and the VUI.
- M1421: `st2110audiortp` takes sample width from `AudioFormat::bytes_per_sample`.
- M1420: 61 integration test files use the shared collecting sink.
- M1419: source unit tests in seven elements use the shared collecting sink.
- M1418: `cuda.rs` calls the CUDA driver through the shared FFI module.
- M1417: compositor, wgpucompositor and deinterlace framerate math uses the core helpers.
- M1416: `mfencode` drops three redundant interlace patterns.
- M1415: unused gpu and dma-buf helpers are gated to the features that call them.
- M1414: rtcp, moqtsink and mp4box read through the shared big-endian reader.
- M1413: `st2110anc` reads with the shared bit reader and aacparse tests use the shared bit writer.
- M1412: NvEnc calls the CUDA driver through the shared FFI module.
- M1411: tsmux, tsmuxn, rtcp, dashsrc, mpd, avf and st2110audiortp tick conversions use the core time helpers, and avf audio PTS no longer drifts.
- M1410: Q16 framerate math in rtspsrc, avi, ivfdemux, the H.264/H.265 VUI, sdp, ffmpegdec, ffmpegenc, nvenc and the ST 2110 RTP elements uses the core helpers, so encoders get the exact fractional rate.
- M1399: the m16 hostile caps test expects the documented fail-loud outcome, and m859 builds audio timestamps with the rounding the demuxer now uses.
- M1398: the graph runner retries a startup ReFixate with the counter-proposal instead of failing.
- M1397: the graph runner resolves allocation before configuring elements, so a decoder sizes its pool at open time on every runner.
- M1396: the `MultiSenderSink` doc link resolves, so the rustdoc CI step passes.
- M1395: MP4 muxers drop the empty NAL that adjacent start codes split out, which the strict length-prefixed reader refused.
- M1394: the AAC-LC ADTS profile constant moves to `ffmpegaacenc`, its only user, so builds without that element have no dead code.
- M1393: the FFT FIR path filters partial blocks as they arrive, so a long-kernel filter holds back only its group delay.
- M1390: `sei` and `vobsub` read big-endian fields through `bereader`.
- M1389: the fuzz `block_on` pins with `pin!`.
- M1388: plugin ns to clock-tick conversions use the core time helpers and round to nearest.
- M1387: plugin Q16 framerate math uses the core caps helpers, and an overflowing framerate property is rejected instead of wrapping.
- M1386: integration tests share one ffmpeg and ffprobe presence check.
- M1385: test modules share `testutil::CollectSink` and a common collecting sink for integration tests.
- M1384: `alertrecorder` uses `xmlutil::civil` and `dvbsub` uses `annexb::BitReader`.
- M1383: the `fixed_or_zero` copies give way to `Dim::fixed`.
- M1382: one Android binder threadpool helper serves the on-device tests.
- M1381: `vtdecode` and `vtencode` share one set of CMTime helpers.
- M1380: one `cuda_driver_ffi` module declares the shared CUDA driver calls.
- M1379: Media Foundation elements share one `mfcommon` module for errors, samples and the ProcessInput/ProcessOutput loop.
- M1373: `webortdetect` reads fixed caps dimensions through `Dim::fixed`.
- M1372: g2g-ml shares one RGBA-to-NCHW converter and one f32 byte codec, and a short RGBA frame in `burninfer` fails instead of panicking.
- M1371: `wgpupreprocess` uploads frames without a padded copy, and wgpu readbacks reuse one staging buffer per element.
- M1370: the C and Python bindings share one bus-message projection and one host-bytes frame view, and Python reports state changes.
- M1369: `AppSink.pull(timeout_ms=...)` in the Python bindings waits on the channel instead of polling every millisecond.
- M1368: hosted Python sinks and non-anchor batch frames get read-only views instead of a forced writable copy.
- M1367: `g2g_bridge_push_buf` copies the buffer once instead of on every retry of a full feed.
- M1363: one bounds-checked big-endian reader replaces the per-parser copies.
- M1362: `rtmp` reuses the FLV tag reader and writer from `flv`.
- M1361: `mkvmux` and `mkvmuxn` share one settings type.
- M1360: one `WAVEFORMATEX` writer and `wFormatTag` table serve wavsink, wavenc, wavparse and AVI, and AVI reads float, G.711 and IMA ADPCM.
- M1359: fMP4 and `mp4audiosrc` share one `moof` walker with rounded tick conversion and composition offsets.
- M1358: `fmp4mux` and `mp4audiosink` use mp4muxn's `moov` and fragment writers, with rounded timescale conversion.
- M1357: MP4, Matroska, FLV and MPEG-TS muxers write each payload once into a pre-sized buffer.
- M1356: PS, Ogg, IVF, Matroska and fMP4 demuxers parse from a read offset instead of draining per unit.
- M1355: progressive MP4 and AVI demuxers de-frame only the selected tracks, and `mp4demuxn` interleaves its output by decode time.
- M1354: the AVI writer builds the file in one pre-sized buffer, and progressive MP4 emits each sample as its own frame.
- M1353: AVI `idx1` keyframe flags and MP4 `stsc` chunk lookups run in linear time.
- M1352: one heap-free YUYV to 4:2:0 converter serves g2g-mcu and `videoconvert`.
- M1351: `videotestsrc` keeps only its last few shared frames.
- M1350: `wgpusink` and `wgpucompositor` read back through the gpu helpers without blocking the runner, and the WGSL compositor samples like the CPU one.
- M1349: `timeoverlay` and `analyticsoverlay` draw through the shared paint canvas.
- M1348: NV12 and I420 plane sizes come from the shared pixel helpers.
- M1347: `waylandsink` converts NV12 straight into the shm buffer on its worker thread.
- M1346: the compositor scales with videoscale's sampling and clips each blit once.
- M1345: dma-buf imports are cached and wgpu dma-buf exports recycle a ring of four buffers.
- M1344: `deinterlace` holds its input frames and reuses the dropped one for output.
- M1343: `colorspace` looks up HDR gains and target codes in tables.
- M1342: `videoconvert` reuses its working planes, scales bit depth by table and converts P010 to NV12 directly.
- M1341: `tensorconvert` transposes directly and passes unchanged tensors through.
- M1340: `gaussianblur` filters in fixed point with a reused scratch.
- M1339: `textoverlay` caches shaped cue layouts and rasterized glyphs.
- M1338: `videorate` repeats share the held buffer instead of copying it.
- M1337: pixel filters edit the frame's own buffer instead of copying it.
- M1336: `gamma`, `videobalance` and `alpha` run on the shared videofx loop and forward `CapsChanged`.
- M1335: raw video format names and parsing come from g2g-core everywhere, so every format round-trips through the `format` property.
- M1332: the `only-on` gate is one core type shared by `ortinfer` and the Python host.
- M1331: uniquely held frames cross the plugin ABI writable in place.
- M1330: test polls use `pin!` instead of unsafe `Pin::new_unchecked`.
- M1329: clock reads, pacing judgements and blob-meta lookups stop cloning or allocating per call.
- M1328: wire encode sizes its buffer once and materializes views straight into it.
- M1327: `TensorView::materialize` copies whole contiguous runs.
- M1326: registry `inspect` and `describe` share one lookup, and launch reuses `maybe_prepend_parser`.
- M1325: fan-out senders are ordered by port in one function.
- M1324: the two muxer arms share pad-admit, wake and caps-change helpers.
- M1323: one arm planner feeds the cooperative and threaded graph runners.
- M1322: fan-in and duplex sinks use the shared sink arm.
- M1321: fan-out runners build a graph and use the shared sink arm, so branch sinks relay QoS upstream.
- M1320: linear runners drive the graph runner's source and sink arms, so they fail loud on a rejected mid-stream caps change and send the opening segment.
- M1319: hex and base64 helpers live in one `textencoding` module.
- M1318: remote senders share one caps de-dup type.
- M1317: LiveKit and WebRTC elements share the signalling, token, media-time and transmit helpers.
- M1315: ST 2110-20 builds packets and parses SRDs without per-packet allocations.
- M1314: H.264 RTP payloading copies each NAL once, RTSP serving packetizes once per access unit, and interleaved clients get one write per AU.
- M1313: remote TCP sets `TCP_NODELAY` and writes each frame's length and body together.
- M1312: `udpsink` answers NACKs from a sequence-indexed history shared with RIST.
- M1311: SRT encryption keeps the expanded AES key instead of rebuilding it per packet.
- M1310: ST 2110 senders pace from a dedicated thread and the -20/-22/-30/-40 sources receive off the executor.
- M1309: RTP and ST 2110 receivers keep PTS counting past the 32-bit timestamp wrap, share core's sequence extender, and RTCP jitter survives a timestamp wrap.
- M1308: one table-driven MPEG CRC-32 for PSI sections and Ogg pages.
- M1307: ADTS framing goes through the aacparse helpers everywhere.
- M1306: one length-prefixed to Annex-B converter refuses malformed input, and one avcC/hvcC parser keeps every parameter set.
- M1305: Vulkan AV1 uses the av1parse OBU walker and sequence-header parser.
- M1304: one H.265 SPS head and profile_tier_level reader.
- M1303: one H.264 SPS and VUI parser serves the parsers and Vulkan Video.
- M1302: ffmpeg encode reuses its input frame and offload decode copies each access unit once.
- M1301: NVENC registers each input surface once.
- M1300: Vulkan decode reuses mapped bitstream and readback buffers and emits decoded frames without a copy.
- M1299: one access-unit framer serves every elementary-stream parser, scanning each byte once and releasing aligned access units without holding one back.
- M1298: slice headers are read without de-escaping the whole NAL.
- M1297: Vulkan decode sizes field-coded H.264 by both fields.
- M1296: audio elements take sample width from `AudioFormat::bytes_per_sample()`, and i16 round-and-clamp is one `saturate_i16`.
- M1295: `audiotestsrc` plays tones at their exact frequency, sharing one phase helper with `tonegeneratesrc` and `dtmfsrc`.
- M1294: `spectrum` precomputes its window and FFT twiddles and reuses its buffers.
- M1293: `equalizer` runs on the shared `IirCascade`, and `audioiirfilter` keeps its history in a ring.
- M1292: FIR filters switch to FFT overlap-save convolution at 32 taps, as gst does.
- M1291: the f32 audio filters decode into a reused scratch and write back in place, and `volume` forwards unity gain untouched.
- M1290: block-cutting audio elements read from one shared FIFO buffer instead of front-draining.
- M1289: WASAPI, Core Audio and AAudio sinks hand frames to their device thread over `WorkerLink`, and no audio sink copies a buffer before its worker.
- M1288: `pipewiresink` queues PCM by slice copy and drains at EOS without blocking the executor.
- M1287: audio capture sources share one bounded drop-oldest capture loop with rounded timestamps and clock-sync anchoring.
- M1286: per-category log overrides cost disabled call sites one atomic load, and sinks write outside the log locks.
- M1285: a mutable run and `run_linear_chain` drive elements without boxing each packet's future.
- M1284: `Gate` and `Router` process a packet without a heap allocation.
- M1283: cloning a frame's metadata on a tee branch no longer allocates, and the tee moves the original packet into its last branch.
- M1282: a ticking fan-in builds one sleep per tick instead of one per wait.
- M1281: a packet crossing a link takes no lock for an absent signal or probe and reads the clock once per step.
- M1280: a playing sink passes its flow gate without a lock.
- M1279: muxer inputs feed the muxer directly and report their queue time.
- M1278: a woken arm re-polls only itself, and every sender parked on a full channel wakes when it drains.
- M1277: an observed run's sink transit no longer counts a paused flushing seek's pause as queue time.
- M1276: audioconvert forwards same-format buffers untouched and converts in whole-buffer passes.
- M1275: PCM decode and encode share one 2^(n-1) full scale, so every integer sample code survives a float round trip.
- M1274: one H.264/H.265 keyframe check serves every parser, muxer and receive source, so H264Parse flags AVCC keyframes and fMP4 seeks land on CRA pictures.
- M1273: fragmented MP4 demuxing applies trun composition offsets, so B-frame fragments get correct PTS.
- M1272: Vulkan Video rejects an H.264 SPS whose coded size overflows instead of panicking or wrapping.
- M1271: ffmpegdec gets a reorder seed from High-profile SPS that carry custom scaling matrices.
- M1270: ST 2110 video, audio, JPEG XS and ANC depacketizers handle CSRCs, header extensions and padding.
- M1269: srtsrc ACKs on the 10 ms SRT timer and only after the first packet, and the SRT sender trims its buffer correctly across the sequence wrap.
- M1268: SRTP keys HMAC-SHA1 once per context, batches counter-mode blocks, and runs AES-GCM in place.
- M1267: srtpdec and dtlssrtpdec keep a new source's context only once its first packet authenticates, capped at 1024 sources.
- M1266: ULPFEC, FlexFEC and ST 2022-1 recovery keep working after the RTP sequence wraps.
- M1265: every hand-rolled no-op waker is `Waker::noop()`, and the runtime state waker is a safe `Wake` impl.
- M1264: g2g-core has shared helpers for clock-tick and Q16 framerate conversion, PCM sample width, GStreamer format names and RTP sequence and timestamp unwrapping.
- M1263: g2g opens wgpu devices only on a fully WebGPU-compliant adapter and never starts the GL backend, so a software GL renderer gets a clean error instead of a vello panic.
- M1262: `udpsink` and `udpsrc` carry each frame's capture time in the `ntp-64` and `abs-capture-time` RTP header extensions, and sinks report per-frame loss, duplicates and latency on the bus.
- M1261: the `glass2glass` GStreamer element carries `GstAnalyticsRelationMeta` in and out as `AnalyticsMeta`, behind `g2g-bridge`'s `gst-analytics` feature.
- M1260: `videoconvert` converts to and from P010.
- M1259: `dav1ddec` and `rav1ddec` advertise every planar format they decode to, so `decodebin` reaches a 10-bit, 4:2:2 or 4:4:4 capsfilter.
- M1258: `wgpusink` presents to a non-sRGB surface format when the adapter offers one, so video no longer looks washed out from a second gamma encode.
- M1257: `linux-full` builds the EGL `glimagesink`, so a launch line's `glimagesink` takes RGBA instead of falling back to the NV12-only `waylandsink`.
- M1256: `decodebin` in a launch line decodes to a format the next element accepts, so `decodebin ! video/x-raw,format=I420` no longer gets an NV12 decoder.
- M1255: `G2G_PLUGIN_FEATURE_RANK` overrides auto-plug ranks with the syntax of `GST_PLUGIN_FEATURE_RANK`.
- M1254: `ivfdemux` offers every codec an IVF file can carry at negotiation, so an AV1 file reaches `av1parse` and AV1-only decoders.
- M1253: `mpegtsmux` gains `transport-stream-id`, `original-network-id`, `start-pid`, `pmt-start-pid` and `tables-version`.
- M1252: `mpegtsmux` gains a `bitrate` property for constant-bitrate output padded with null packets.
- M1251: `mpegtsmux` sets the random access indicator on keyframes, with a PCR on keyframes of the PCR stream.
- M1250: `mpegtsmux` sends each program's PCR ahead of its PES, adds a decoder delay to PTS and DTS, and interleaves inputs in decode order.
- M1249: `mpegtsmux` repeats PAT and PMT every 100 ms with intervals in 90 kHz ticks, and the SDT on its own `si-interval`.
- M1248: `MetaSink.text_output` tells a hosted class whether its `text_src` pad is linked.
- M1247: `tsdemux`, `typefind` and `decodebin` read 192-byte M2TS and 204-byte DVB-ASI packet strides as well as 188.
- M1246: the MPEG-TS demuxer reassembles PAT, PMT, SDT and EIT sections that span several packets.
- M1245: the MPEG-TS demuxer skips duplicate packets and drops an access unit or section that lost a packet.
- M1244: the MPEG-TS demuxer keeps PTS and DTS rising across the 33-bit wrap.
- M1243: `wgpusink` presents through Vulkan unless `WGPU_BACKEND` names another backend, so two windows opening at once no longer abort the process.
- M1242: a sink's QoS report crosses a tee, a demux and a muxer on its way to the source.
- M1241: `pyelement` with its `text_src` pad linked sends what the hosted class emits with `meta.emit(..., output="text_src")` out that pad as UTF-8 text, and `src` keeps carrying the frame.
- M1240: the Python and C bindings and the MCP server splice elements and chains into a running pipeline, remove them, replace its source or sink, set properties, add and drop tee branches and add muxer inputs, with a 5 s timeout and converters on by default.
- M1239: `GraphMutator::add_input` attaches a source to a free declared pad of a running muxer.
- M1238: `GraphMutator::add_branch` attaches a branch under a running tee and `remove_branch` drops one after its sink finalizes.
- M1237: `GraphMutator::insert_chain_after` / `insert_chain_before` splice several elements as one operation, and a handle `with_converters` splices `videoconvert` / `audioconvert` behind an element whose output the edge below refuses.
- M1236: a `GraphMutator` built `with_timeout` answers `TimedOut` with the graph untouched when the producer reaches no packet boundary in time.
- M1235: `RunBuilder` starts a run with any combination of bus, state, progress, observer, recorder, ticker and mutator, and a run with a bus posts `BusMessage::GraphMutated` for each mutation.
- A spliced element's output caps come from its transform constraint, so a spliced `videoconvert format=I420` no longer claims to pass its input through.
- Frame sequence numbers keep rising at the consumer across a splice, remove or source replacement.
- M1234: `pyelement` takes a `streammux` batch, runs `g2g_process_batch` over its frames in one call and puts each `stream_<i>_` result on its own stream's frame.
- M1233: `streammux` batches one raw video frame from each input into a `Caps::Batch` frame carrying them in its `BatchMeta`, and `streamdemux` splits the batch back out, one port per stream. The solver negotiates each stream through the batch, and registered demuxes now show in `--inspect` and `--docgen`.
- A `pyelement` or `pyaggregator` whose `output-caps=` differ from its input sends nothing on for a frame it emits nothing for, rather than the input frame.
- `g2g-inspect` and the element reference list every format `videotestsrc` and `pulsesrc` can produce (`SourceFactory::with_template_outputs`).
- `videotestsrc` produces every `videoconvert` raw format a downstream caps filter asks for, RGBA when none does.
- `pulsesrc` records the format, rate and channels a caps filter directly after it asks for when the property is unset.
- `videotestsrc` takes the width, height and framerate a downstream caps filter asks for when the property is unset.
- A `wgpusink` that reaches end of stream no longer crashes another `wgpusink` still presenting.
- A named `decodebin`, `qtdemux` and `playbin` find an mp4's `moov` after an `mdat` larger than the 4 MiB probe window.
- `pyelement` with `output-caps=` of another media type no longer fails with CapsMismatch on a mid-stream `CapsChanged`.
- M1232: `pysink` hosts a gst-python-ml element as a sink, so a launch line can end in a Python class. It calls the same per-frame hooks as `pyelement`, calls `g2g_eos()` at end of stream when the class defines it, and fails a frame whose hook returns a value or emits a buffer.
- M1231: a hosted Python element's worker thread attaches to the interpreter once for its life and detaches only while it waits for the next frame. Attaching per frame built and tore down a Python thread state each time, 5 ms a frame on free-threaded 3.14t.
- M1230: a hosted Python element whose buffer view is held only by a reference cycle no longer fails the frame. The host runs one `gc.collect()` before calling a view or `CudaPlane` retained. `torch.fx.wrap` leaves such a cycle when torchvision is first imported inside `g2g_process`.
- M1229: `g2g-launch-py --threads` runs each element on its own OS thread through `run_graph_threaded`, as `g2g-launch --threads` does.
- M1228: `pyelement` counts the hosted element's last run time toward a frame's lateness only for 100 ms after that run (`RUN_TIME_STALE_AFTER_NS`), so one slow run no longer drops every frame after it until the stream ends.
- M1227: `nvdec` keeps its open parser and CUDA context when a parser refines the caps mid-stream, instead of opening new ones and leaking the old parser.
- M1226: a sink pacing through `PresentationPacer` reports its lateness upstream at most every 100 ms while it presents frames (`UPSTREAM_QOS_INTERVAL_NS`), not only when it drops one, and `pyelement` drops a frame only when it would reach the sink past the sink's 20 ms bound, counting the delay it measured from its push to the sink.
- M1225: `nvdec` tags its raw output with the input stream's colorimetry, and a hosted `g2g_process_cuda` receives the frame's YUV conversion as `(kr, kb, full_range)`.
- M1224: `cudaglsink` is registered in the launcher registry under its gst name, so `g2g-launch` pipelines can present nvdec output from CUDA memory.
- M1223: a hosted `g2g_process_cuda` can return a new `(luma, chroma)` pair of CUDA planes, which `pyelement` sends on in place of the input frame with its timing and metadata.
- M1222: negotiation names a transform whose derived output is empty for its input (`NegotiationFailure::NoOutputForInput`) instead of reporting a mismatch with the element below it.
- M1221: `pyelement` passes a downstream QoS report on to the elements upstream of it as well as acting on it (`AsyncElement::relays_qos`).
- `g2g-launch --threads=pinned` pins each arm's thread to a core of its own, arms in graph order onto cores grouped by shared L3, then shared L2, then core id, with the second SMT thread of every core after all the first ones (`PinnedThreadSpawner`). Linux only.
- M1220: once a downstream sink reports a late frame, `pyelement` drops every frame that would reach it late too, given the hosted element's last run time, instead of running the element on it (`qos=true`, the default), and the video display sinks drop a frame more than 20 ms past its deadline by default (`max-lateness`, was never). A QoS report's `running_time_ns` is now the frame's running time, not its clock deadline, and `taken_ns` says when the sink judged it.
- `VulkanVideoDec` outputs the H.264 frame crop / H.265 conformance window instead of the whole coded picture.
- The `glass2glass` GStreamer element converts between GStreamer's padded rows and g2g's tight rows for system frames, so sizes whose rows are not a multiple of 4 bytes pass through intact.
- `videoconvert` produces YUY2 (the `format` property value used to fail negotiation); `videoconvertscale` refuses it, since the scaler takes no YUYV.
- M1219: `wgpuupload` moves system frames into a wgpu buffer, the system to `WgpuBuffer` converter the auto-plugger splices in (so `appsrc ! wgputodmabuf` works).
- `gstwrap` converts between g2g's tight rows and GStreamer's padded layout, so a wrapped element reads frames whose rows are not a multiple of 4 bytes.
- `videoconvert`, `colorspace`, `deinterlace`, `videocrop`, `videoscale` and the I420 video filters take odd-size NV12 / I420 / YUYV frames; a YUYV row at an odd width is `4 * ceil(w/2)` bytes.
- `VulkanVideoDec` decodes odd AV1 picture sizes to system memory and RGBA textures, and `CudaToWgpu` carries odd-size NV12 frames.
- M1216: `unixfdsink` and `unixfdsrc` (feature `unixfd`, Linux) pass frames as file descriptors over a unix socket, wire-compatible with GStreamer's elements.
- M1217: `ristsink` and `ristsrc` (feature `rist`): RIST TR-06-1 Simple Profile over MPEG-TS, with both NACK forms and retransmission, interoperable with GStreamer.
- M1218: `webrtcdsp` and `webrtcechoprobe` (feature `webrtcdsp`): echo cancellation, noise suppression, gain control and a high-pass filter on the pure-Rust `sonora` processor.
- M1215: `splitmuxsrc` plays the parts a `splitmuxsink` wrote (mp4, matroska, mpegts) as one continuous stream; matroska reads GStreamer's NUL-padded codec ids.
- M1214: `intersink` and `intersrc` connect independent graphs in one process by `producer-name` (system memory).
- M1213: `appsrc` gains `output-domains`, so a `g2g-bridge` fragment on `memory:DMABuf` caps can start with `dmabuftowgpu` and end in `wgputodmabuf`.
- An `appsink` pull handle ends when its graph is gone, including a graph that fails before the sink configures, and `try_pull` reports `Ended` on a closed channel.
- Odd-width and odd-height NV12 / P010 frames have one tight size everywhere (the chroma row holds the rounded-up pair), and a consumer that cannot take an odd size refuses it.
- `wgputodmabuf` and `dmabuftowgpu` handle a frame whose byte size is not a multiple of 4.
- M1212: `qtdemux` starts an audio track's segment past its edit-list priming and `mp4mux` writes it back as an edit list, so an AAC remux keeps its encoder delay.
- RTP senders (`udpsink`, `rtspserversink`, KLV) round PTS to the nearest 90 kHz tick through one shared conversion.
- Platform-only features (`ffmpeg`, `nvenc`, `vaapi`, `nvdec`, `shm`, ALSA / Pulse / PipeWire / V4L2) no longer break a build on another OS; `shm` is Linux-only.
- `mp4mux` rounds sample times to the nearest tick, so 1024-sample AAC frames and 30 fps video no longer lose a tick each and drift.
- `metalvideosink` no longer leaks the per-frame Metal objects on a pipeline thread, and `screencapturesrc` keeps running while the display is unchanged.
- `avfvideosrc` delivers the VGA geometry it advertises on cameras that ignore the session preset, and each macOS platform feature builds on its own.
- the `g2g-bridge` GStreamer element errors out when its sub-graph's caps do not negotiate, instead of hanging.
- M1211: `wgpudownload` packs a padded NV12 or P010 `WgpuBuffer` tight, and `wgputodmabuf` exports on the producer's device in the buffer's plane layout.
- M1210: the domain-converter auto-plug looks through `capsfilter`s, so a GPU producer feeding a system-memory sink through one gets its download spliced.
- M1209: the `g2g-bridge` `wgpu` feature puts `wgpucompositor` and `wgpudownload` in the GStreamer plugin, and `gstwrap` fails the stream when it cannot map a sample.
- M1207: `wgpudownload` reads GPU frames back to system memory and the launch auto-plug splices it, so a `g2g-bridge` fragment that ends on the GPU hands its frames back to GStreamer.
- M1208: `gstwrap` takes dma-buf frames in without a copy and, with `output-memory=dmabuf`, hands the hosted element's dma-buf output on.
- M1206: `oggdemux` and `mp4demux` report the page or fragment they hold, so their sinks pace with it.
- M1201: the DAG runners fold latency again when a demux reports a new value mid-run, so `tsdemux` and `mpegpsdemux` sinks pace with the unit the demux holds.
- M1203: a `fallbacksrc` with no `fallback-uri=` runs an application-built fallback source from a registered factory and rebuilds it on restart.
- M1202: `VelloTextOverlay` draws a variable font at the `font-variations=` axis positions, as the CPU `textoverlay` does.
- M1204: `g2g-launch-py --inspect`, `--docgen` and `--mcp` run the inspect, reference-page and MCP tools with the hosted Python elements listed.
- M1205: the dashboard spaces its node columns to the widest edge label, so caps and packet counts are no longer hidden behind the nodes.
- M1197: `filesrc bytestream-format=text` reads any file as plain text, and `g2g-launch-py --inspect` lists the properties a hosted Python class declares.
- M1200: the dashboard is validated live against an RTSP feed, and a finished run now hands each client its `eos` event and a close frame instead of dropping the socket.
- M1198: a `fallbacksrc` with no `uri=` runs an application-built main source from a registered factory and rebuilds it on restart.
- M1199: `tools/plugin-sdk-bundle.sh` stages the vendored SDK crates, the C header and a pkg-config file, so a plugin builds with no network.
- M1196: `VelloTextOverlay` draws `vertical:rl` / `vertical:lr` cues with the CPU `textoverlay`'s column layout.
- M1194: `MultiOutputElement::latency()` lets a demux add what it holds back to the pipeline latency query.
- M1195: `onvifmetadataparse` reads the `tt:Event` notifications of a metadata document and `onvifmetadatacombiner` puts them on the video frame.
- M1193: `serve_ws_stage` hosts a branching subgraph as a `Bin` and fails the run when a reply does not pair with its frame.
- M1192: the browser `WsWireSrc` is validated in a real Chromium against a native serving peer, and a dma-buf frame is played through `alsasink` on a real device.
- M1191: `serve_ws_stage` hosts a chain of transforms as the stage a `RemoteWsTransform` offloads, so a whole subgraph runs on the peer without a hand-written server.
- M1190: `RemoteWsSink listen=true` serves its stream to a client that dials in, and the browser `WsWireSrc` reads it, so a native graph can hand its tail to a browser.
- M1189: a remote transform can take the peer's metadata alone and keep each frame locally, so a stage that only attaches detections stops paying for the return pixels.
- M1188: `alsasink`, `pulsesink` and `pipewiresink` take a dma-buf frame and map it for reading, so a dma-buf producer feeding them no longer downloads to system memory.
- M1187: the runner hands every source the elected clock, and the capture sources stamp their frames on its running time instead of their own zero.
- M1186: the launch parser builds the fan-in muxer at one inbound link when the single-input element does not take what the producer puts out, so a lone subtitle track reaches `mp4mux`.
- M1185: `adpcmenc` / `adpcmdec` carry stereo IMA ADPCM blocks, and a converter pinned to a channel count keeps converting when the source announces its real layout mid-stream.
- M1184: `VulkanVideoDec` orders a decode after the cross-queue readback of every slot it references, on a driver that decodes into the reference slot but cannot copy on its decode queue.
- M1183: `VulkanVideoDec` runs clean under the Khronos validation layer with sync validation on NVIDIA and RADV, and the nightly GPU suite fails on any layer error.
- M1182: `tools/vulkan-refs.sh` generates the ffmpeg reference dumps the Vulkan decode tests compare against, `G2G_VULKAN_REF_DIR` points them at one directory, and the nightly GPU suite runs with them.
- M1181: `VulkanVideoDec` decodes on a driver that writes the picture into an image distinct from its DPB reference, so the Mesa RADV path runs bit-exact.
- M1180: `VulkanVideoDec` hands out a `P010` texture for a 10-bit stream, announces `P010` on the system path, and uploads an AV1 film-grain frame as a two-plane texture.
- M1179: `mqttsink` publishes the `metasink` record of each frame to an MQTT topic, and `mqttsrc` emits each message on a topic as a text frame.
- M1177: `g2g-mcp` reads `metasink` records live or from a file, sets and reads element properties on the running pipeline, snapshots a frame as PNG, cuts a clip out of a file, and serves the README's sample pipelines as prompts.
- M1176: `metasink`, `metareplay`, `analyticsalert`, `alertrecorder`, `embeddingsink`, `textdigest` and `trim` bring gst-python-ml's record, replay, alert and search-index elements to g2g.
- M1178: hosted Python elements read the detections, class names, tracking ids and blobs upstream attached, and `pyelement` / `ortinfer attach-tensor=true` take `only-on` to skip frames without a named blob or any detection.
- M1175: `GraphMutator` sets and reads an element's properties while the graph runs, transforms and sinks receive the bus, and blob headers are canonical.
- M1174: `g2g-mcp` tails bus events, and a host application registers its own running pipeline with the in-process `McpServer` while keeping its lifecycle.
- M1173: `g2g-mcp` diagnoses one managed live pipeline through telemetry, logs and packet samples, and applies revision-checked transform changes.
- M1172: `togglerecord name=t` takes gst's `sink_%u` / `src_%u` request pads, expanding into one element per stream in a shared group.
- M1171: a fanned-out `fallbacksrc` carries several streams of one kind, so a grouped Ogg file's audio bitstreams each get their own switch and sink.
- M1170: a lone `fallbacksrc` fans out an RTSP stream's tracks off one session, and restarts a dead session with every track back on one timeline.
- M1169: a lone `fallbacksrc` fans out an MPEG program stream and an HLS variant, muxed MPEG-TS or fMP4.
- M1168: a `fallbacksrc` that is the whole pipeline carries every stream kind its container holds, each through its own switch and sink.
- M1167: a `togglerecord` `group=` name joins only the elements of the same `parse_launch` call, so two pipelines in one process cannot record each other's streams.
- M1166: `fallbacksrc` takes gst's `manual-unblock`, holding every life of a restarted source until the application releases it through a shared handle.
- M1165: the message, error and vocabulary enums are `#[non_exhaustive]`, so adding a variant to one stops being a breaking change.
- M1164: a `fallbacksrc` source posts its status, role and retry tally on the bus, and the keyword names the two sources it builds after itself.
- M1163: `fallbacksrc` rebuilds a dead main or fallback source, with gst's `restart-on-eos`, `restart-timeout` and `retry-timeout`.
- M1162: `fallbackswitch` takes gst's per-pad `priority` as `sinkN-priority`, so an input other than 0 can be the primary.
- M1161: `fallbackswitch` takes gst's `min-upstream-latency`, a floor any fan-in can put under the latency the fold reports for the branches feeding it.
- M1160: the DAG runner's latency fold follows paths, so a fan-in reports its slowest input branch and a run its slowest sink instead of the sum of every node.
- M1159: `fallbackswitch` takes gst's `latency`, widening its stall window and reporting that slack to the runner's latency fold, which now includes fan-in elements.
- M1158: `livesync` holds an early buffer until its due time under `sync`, and keeps the output on one timeline across a restarted input under `single-segment`.
- M1155: `togglerecord` starts and stops several streams together on the main stream's keyframes, and `livesync` keeps a stalling live input's output going with repeated frames or silence.
- M1157: `vulkanvideodec` hands a decoded picture out as a two-plane NV12 wgpu texture when the caps pin `NV12`, or as the raw `VkImage` on the `VulkanTexture` domain, and `wgpusink` and `WgpuPreprocess` read either NV12 texture layout.
- M1152: `audioresample`'s sinc kernel scales its tap count with the downsampling ratio, so the stop-band rejection at a given `quality` holds at any ratio.
- M1153: `colorspace` converts PQ and HLG to and from the SDR transfers, tone mapping an HDR source down to SDR white with the BT.2390 EETF from `hdr-peak-nits`.
- M1156: `tsdemux` times a reordering H.264 / H.265 stream from its first PES timestamp when the SPS declares the frame period, instead of waiting for a second one.
- M1154: `fallbackswitch` forwards the highest-priority input still delivering, and the `fallbacksrc uri=X` launch keyword backs a URI with a `fallback-uri` or a black / silent dummy.
- M1151: `rtspsrcn onvif-metadata=true` gives the camera's ONVIF analytics track its own pad, `onvifmetadataparse` reads the scene description into `AnalyticsMeta`, and `onvifmetadatacombiner` attaches it to the video frames it describes by wall clock.

## 0.7.0

- M1150: `Mp4Src` announces every `moov` track in its `StreamCollection`, so `g2g-discover` lists an MP4's audio and text tracks too.
- M1149: `GraphMutator::replace_source` / `replace_sink` swap the element at either end of a running graph, stitching the new source's timeline onto the running time and finalizing the old sink before it comes back.
- M1147: `Caps::Audio` carries an explicit channel layout (wire v3, gst `channel-mask` interop); downmix and interleave honor it, and `wavparse` reads it from WAVE_FORMAT_EXTENSIBLE.
- tests: the vulkan caps expectations follow M1111's colour refinement, and every device-creating vulkan test file runs its cases sequentially (parallel decode devices crash the Vulkan loader).
- M1146: live splices land on the edge into a tee or demux, broadcast tees carry addressable names, and a refused remove no longer wedges the run; the runner also stops delivering a second `Eos` behind a fan-out element that forwards its own.
- M1148: `alsasrc` and `pipewiresrc` discipline a drift clock from the device position and offer it to election, below the sinks' priority.
- M1145: `audioconvert` dithers by default (tpdf, matching gst); byte-exact harnesses pin `dithering=none`.
- M1144: `tools/host-validation.sh` + systemd timers run the GPU and bench suites on the owner's hosts and post a commit status, replacing the self-hosted-runner idea.
- M1143: `ffmpegdec` packs decoded pictures into a recycled buffer pool instead of allocating per frame.
- M1142: `WaylandSink` `Block` pacing stops gating on `frame` callbacks while the compositor is not painting the surface, so an occluded window no longer freezes the video branch.
- M1140: `ffmpegdec` packs frames without the up-front zero fill and `videoconvert` forwards a same-format tight-pitch frame instead of copying it.
- M1141: `HlsSrc` no longer replays the live segment's parts on every reload when the playlist front carries `#EXT-X-GAP` padding, and the fetch path logs its cadence and failures under `G2G_DEBUG=hlssrc`/`fetch`.
- M1137: `Av1Parse` and the AV1 decoders read the sequence-header colour onto their caps, and `mjpegdec` tags its output per JFIF.
- M1136: `nvenc`, `av1enc` and `mjpegenc` write the caps colorimetry into the streams they encode.
- M1139: CI runs cargo-semver-checks on `g2g-core` against the latest crates.io release, and the workspace version moves to 0.7.0 (the caps colorimetry field was a breaking change over 0.6.0).
- M1138: the v2 plugin ABI structs carry compile-time size and offset asserts, so a layout drift fails the build on every target.
- M1135: CI fails on a stale `docs/elements.html` and on rustdoc warnings, and PORTING's known-gaps section is audited back to true.
- M1134: `AUTHORING.md` walks a new element author through traits, lifecycle, properties, and registration, with a from-scratch source example.
- M1133: `GraphMutator` splices on tee/demux branch edges and muxer input edges via the new `insert_before`, not just plain 1:1 edges.
- M1132: removing an element mid-`Playing` drains its internally buffered frames downstream instead of dropping them.
- M1127: `colorspace` converts matrix, range, and SDR transfer/primaries between tagged colorimetries, and `WgpuPreprocess` takes its YUV matrix from the caps instead of hardcoding BT.601.
- M1129: `audioconvert` dithers and noise-shapes bit-depth reduction per its gst-matching `dithering` / `noise-shaping` properties.
- M1128: `audioresample` interpolates through a windowed-sinc kernel selected by `quality` (default 4, 0 keeps the linear path).
- M1131: `ebur128` measures momentary, short-term and gated integrated loudness per ITU-R BS.1770 as a passthrough meter.
- M1130: `audioreverse` re-emits chunks of PCM with the sample frames in reverse order, the audio half of reverse playback.
- M1126: `HlsSrc` reloads live playlists on an absolute schedule instead of drifting behind the publisher by the per-cycle work time, and `WaylandSink` traces the clock, media and deadline timelines once a second.
- M1125: `hlssrc` plays low-latency HLS, blocking the playlist reload on the next `#EXT-X-PART` and emitting each partial segment as it is published.
- M1123: the runner hands its aggregated liveness down to every element, and `ffmpegdec`'s `thread-type=auto` frame-threads on a non-live pipeline.
- M1124: `ffmpegenc` writes the caps colorimetry into the H.264 VUI colour description and carries it on its output caps.
- M1122: `rtspsrcn` plays an RTSP stream's audio track alongside its video off one session, and `playbin uri=rtsp://...` fans both out.
- M1121: `HlsSrc` prebuffers two segments by default, so live playback no longer starves at segment boundaries (`prebuffer-ms=0` restores unbuffered).
- M1120: `examples/g2g-mutate-demo` splices a `videoflip` in and out of a live RTSP window, and PORTING.md maps pad-block reconfiguration onto the mutator.
- M1119: `ffmpegdec` threads its software decode, with gst's `max-threads` and `thread-type`; frame threading is opt-in and reports the pictures it holds back as latency.
- M1118: `WaylandSink` records per-frame presentation deadline error and a live A/V soak bounds it and its drift against the audio clock.
- M1117: `rtspserversink` offers the stream's parameter sets and profile in its SDP, so a player can negotiate from the DESCRIBE alone.
- M1116: `h264parse` / `h265parse` emit an access unit with the buffer it arrived in once the input proves access-unit aligned, instead of always holding it for the next start code.
- M1115: `GraphMutator` splices a transform onto a running graph's edge and lifts one back off, on both the cooperative and thread-per-arm runners.
- M1114: `timestampburn` plus the `g2g-latency-reader` binary measure g2g and GStreamer over one identical span, driving a same-metric latency bench (with a netem mode) and a throughput / CPU bench.
- M1113: the CPU converters and the display sinks convert with the caps colorimetry's matrix and range instead of a hardcoded BT.601 limited.
- M1111: caps carry colorimetry (matrix, transfer, primaries, range) with Unknown as a wildcard; `h264parse` / `h265parse` read it from the VUI and the decoders propagate it.

## 0.6.0

- M1112: live paths anchor presentation on the pipeline base time plus declared latency, so a decoder's startup stall drains instead of becoming the run's standing latency (nvdec live p50 265 ms to 50 ms).
- M1110: per-element `age_at_emit` telemetry (frame age at each output push), the metric that exposes in-element buffering.
- M1109: H.264 POC type 2 streams decode with zero reorder seed, cutting live glass-to-glass p50 from 177 ms to 19 ms, with a decoder pipeline-depth test and CI job pinning it.
- M1108: `WaylandSink` keeps raw glass-to-glass samples so the smoke harness prints exact percentiles.
- M1107: `g2g-discover` reports a file's container, streams, caps, duration and tags without decoding.
- M1106: `pipewiresink` provides a playout-disciplined `AudioProvider` clock for A/V sync.
- M1105: `hsvfilter`, `hsvdetector` and `roundedcorners`, plus launch aliases for the gst-plugins-rs names of existing elements.
- M1104: `pnmenc` / `pnmdec`, `tonegeneratesrc`, `dtmfsrc` / `dtmfdetect`, `videoanalyse`, `scenechange` and `debugspy`.
- M1103: `solarize`, `chromium`, `dilate`, `dodge`, `exclusion` and `burn` join the software video effects.
- M1102: `aiffparse` / `aiffmux`, `auparse` / `avmux_au` and `apedemux` add uncompressed audio containers and APEv2 tags.
- M1101: `srtpenc` / `srtpdec` add the RFC 3711 AES-ICM, HMAC-SHA1 and NULL profiles, DTLS-SRTP keys the counter-mode profile, and `peer-fingerprint` pins the DTLS peer.
- M1100: `dtlssrtpenc` / `dtlssrtpdec` run a DTLS handshake over the media socket and key SRTP from it.
- M1099: `srtpenc` / `srtpdec` add a configurable replay window, repeated transmission, MKI key selection and statistics.
- M1098: `srtpenc` / `srtpdec` protect RTP and RTCP packets with the RFC 7714 AES-GCM profiles.
- M1096: `srtenc` / `webvttenc` write subtitle documents, `ccconverter` converts between the closed-caption transport layouts, and `cccombiner` attaches captions to video.
- M1097: an encoding profile's stream part can pin a geometry, framerate, sample rate, channel count or bitrate.
- M1095: `mpegvideoparse`, `mpeg4videoparse` and `vc1parse` frame the legacy start-code video streams and read their geometry, and `VideoCodec::Vc1` joins the codecs.
- M1094: `id3v2mux`, `apev2mux`, `vorbistag` and `flactag` write a stream's tag block from a `tags=` property, and `xingmux` writes the seek header a VBR `.mp3` needs.
- M1093: `rawvideoparse` reads a padded dump through `plane-strides` / `plane-offsets`, packing the rows or declaring their layout for a consumer that asked.
- M1092: `wavenc` writes mu-law, A-law and IMA ADPCM, the payloads `wavparse` already reads.
- M1091: an encoding profile splices the converter its encoder needs, so a profile encodes whatever raw form the source produces.
- M1090: `avimux` takes a video geometry that only its runtime caps carry, instead of refusing a decoded stream.
- M1089: `encodebin` / `encodebin2` / `transcodebin` expand an encoding profile into the encoders it names and the muxer for its container.
- M1088: `splitfilesrc` reads the parts of a cut recording as one byte stream, `imagesequencesrc` stamps a file sequence on a framerate grid, and `dataurisrc` plays a `data:` URI's payload.
- M1087: `jpegparse` and `pngparse` frame a still-image byte stream into whole images, and a `.jpg` types by content.
- M1086: `rawvideoparse` and `rawaudioparse` frame a headerless `.yuv` / `.pcm` dump from the shape their properties declare.
- M1083: `fpsdisplaysink`, `checksumsink`, `fakevideosink` / `fakeaudiosink`, `errorignore`, `breakmydata` and `chopmydata` join the debug elements.
- M1084: `aspectratiocrop`, `gaussianblur`, `videomedian`, `smooth`, `coloreffects`, `chromahold`, `zebrastripe` and `videodiff` join the software video transforms.
- M1085: `audiochannelmix`, `audiomixmatrix`, `stereo`, `audiofirfilter`, `audioiirfilter`, `removesilence`, `audiobuffersplit` and `speed` join the audio filters.
- M1082: `g2g-inspect --gst` answers for twenty more GStreamer names g2g covers under another name or inside another element.

- M1081: `shmsink` and `shmsrc` carry frames over POSIX shared memory in GStreamer's `shmpipe` protocol.
- M1080: `multipartdemux` and `multipartmux` read and write the `multipart/x-mixed-replace` stream MJPEG-over-HTTP cameras push.
- M1079: raw (non-RTP) UDP byte streams: `udpsrc bytestream-format=mpegts`, `udpsink` sending a byte stream as datagrams, and the `multiudpsink` `clients` fan-out.
- M1078: `audiodynamic`, `audioinvert`, `audiokaraoke`, `audiowsinclimit`, `audiowsincband`, `audiocheblimit` and `audiochebband` complete the `audiofx` filter set.
- M1077: debug transforms `watchdog`, `capssetter`, `taginject` and `rndbuffersize` join the core elements.
- M1076: `y4mdec` and `y4menc` read and write YUV4MPEG2 (`.y4m`) raw video, and `typefind` types one by content.
- M1075: `scaletempo` stretches audio to the segment rate without changing its pitch.
- M1074: `ac3parse`, ADTS framing in `aacparse`, and content typing for raw `.aac` / `.ac3` files.
- M1073: G.711 and IMA ADPCM codec elements: `mulawenc` / `mulawdec` / `alawenc` / `alawdec` / `adpcmenc` / `adpcmdec`, and `wavparse` reads their WAV payloads.
- M1072: `interleave` merges N mono PCM streams into one N-channel stream and `deinterleave` splits one back into its channels.
- M1071: `avidemux` and `avimux` read and write the AVI container.
- M1070: `valve`, `fakesrc`, and the unix `fdsrc` / `fdsink` pair join the core elements.
- M1069: `autovideosrc` / `autoaudiosrc` aliases, plain decoder and mixer aliases, and `rtp*` / `gl*` / `cuda*` family hints in `g2g-inspect --gst`.
- M1068: plain TCP byte-stream elements: `tcpserversrc`, `tcpclientsrc`, `tcpserversink` and `tcpclientsink`.
- M1067: `imagefreeze` repeats one still frame as a video stream at a configured framerate.
- M1066: `audiorate` fills timestamp gaps with silence and drops overlapping samples to keep a PCM stream contiguous.
- M1065: `mpegaudioparse` and `id3demux` frame MPEG audio and read its ID3 tags, and `typefind` types an MP3 by content.
- M1064: the audio-master `DriftClock` rejects outlier observations and weights recent samples more heavily in its fit.
- M1063: in-process conformance batteries cover the container, ancillary-data and parser cores.
- M1062: the elements that open a CUDA context take the device ordinal from a `cuda-device-id` property.
- M1061: the plugin loader verifies a detached Ed25519 signature before `dlopen` when the host is given trusted keys.
- M1060: Vulkan Video DPB and decode-output images round up to the device's picture access granularity.
- M1059: `v4l2src`, `pipewirevideosrc` and `vaapidec` declare a `PlaneLayout` for their padded rows instead of repacking them when a consumer asks.
- M1058: `videoflip` attaches an orientation descriptor instead of rotating when the sink applies it itself, and `waylandsink` does.
- M1057: cue CSS adds `-webkit-text-stroke`, the `::cue(b)` type selectors, `<ruby>` annotations and `font-family`.
- M1056: the TS demuxers read the DVB EIT schedule tables and each event's start time and duration.
- M1055: cue text styling adds `font-weight` / `font-style` / `text-decoration` / `font-stretch` and the `<b>` / `<i>` / `<u>` tags.
- M1054: a whole browser graph runs inside a dedicated Worker, presenting to an `OffscreenCanvas` the page transfers in.
- M1053: `WebCodecsDecode` decodes H.265 as well as H.264, taking the codec from the negotiated caps.
- M1052: hosted Python elements stamp each emitted buffer's own `pts_ns`, and `FrameTiming::PTS_NONE` marks an unset presentation time.
- M1051: host- and device-only elements declare `experimental`; `g2g-inspect` prints it.

## 0.5.0

Second tagged release. Everything since 0.2.0 (M563–M1050), still pre-1.0.
Breaking: `run_graph_with_progress` / `run_graph_recorded` take a bus.

- M1050: still-image codecs: `pngdec` / `pngenc` and `webpdec` (pure Rust), typed by magic so `filesrc location=X.png ! decodebin` decodes to RGBA.
- M1049: MPEG-TS carries AV1 both ways (the AOM private-PES mapping, GStreamer-validated), and the demuxers post DVB EIT present/following event text as per-program tags.
- M1048: `deinterlace` gains `fields` (field-rate doubling) and `tff` (bff support), plus the planar YUV formats at 10 and 12 bits.
- M1047: `v4l2src` takes the picture, gain and pan/tilt/zoom controls as properties plus an `extra-controls` list, and the device monitor lists each camera's own controls with their ranges.
- M1046: the Matroska and MP4 muxers write container chapters and the demuxers post the parsed table of contents on the bus as `BusMessage::Chapters`.
- M1045: decodebin now has a real-media run test: the committed A/V MP4 decodes to EOS bit-exact against ffmpeg, single-line and A/V fan-out both.
- M1044: live hardware tee test: one RTSP feed fans out to a Wayland display branch and an MP4 recording branch, the file read back with the in-repo demuxer.
- M1043: the remaining sources (pipewire, libcamera, WHEP, LiveKit, local IPC) spell `num-buffers` like gst `basesrc`, gaining the property where it was builder-only.
- M1042: the MoQ and WHEP sources spell `num-buffers` like gst `basesrc` (-1 unlimited, 0 emits nothing then EOS).
- M1041: the overlay, caption, network-sink, and tensor-batching multi-pad elements declare their memory domains too.
- M1040: `num-buffers=0` on the capture and ingest sources emits nothing then EOS, matching gst `basesrc`, instead of reading 0 as unlimited or rejecting it.
- M1039: fan-in and fan-out elements declare their memory domains too, so a muxer or demux reading host memory gets its GPU download planned at negotiation.
- M1038: the platform capture sources (`aaudiosrc`, `camera2src`, `coreaudiosrc`, `avfaudiosrc`, `avfvideosrc`, `screencapturesrc`) take their constructor knobs as properties, so a launch line can set them.
- M1037: a fan-in or duplex session that ends while its send sources still stream winds the run down cleanly instead of failing with a shutdown error.
- M1036: `vaapidech265` decodes H.265 via VA-API, and a VA-API decoder's mid-stream resolution change reaches the upstream producer as a caps proposal.
- M1035: every CPU element that reads host memory declares it, so the allocation cascade plans a GPU download at negotiation instead of failing mid-run.
- M1034: `filesrc` takes `num-buffers`, so a launch line can cap the chunks a file source emits before EOS.
- M1030: WAV is a container g2g reads and writes: a `.wav` file types by its RIFF header and `decodebin` plugs `wavparse`, and `wavenc` wraps PCM back up for a file sink.
- M1029: `videoconvertscale` converts and resizes in one pass over the output, and packed 24-bit `RGB` is a raw video format, so a gst-python-ml pipeline reaches an inference element in the format it asks for.
- M1028: an element can declare whether it can run on this machine right now (`LaunchFactory::with_usable`), and the `auto*sink` aliases resolve through it, so `autovideosink` falls past a display sink that was compiled in but has no compositor to present on and reaches `fakesink`. Only alias resolution consults the check: a pipeline naming the sink outright still builds it and lets it report its own failure.
- M1027: the Vulkan decoder bounds its video session by the device's maximum coded extent instead of the picture's own, so small geometries the driver used to refuse outright now decode.
- M1026: the Vulkan decoder enables the `synchronization2` feature it barriers with, and zeroes the bitstream buffer padding it hands the driver instead of leaving fresh allocation garbage there.
- M1025: a `file://` URI is typed by sniffing the file's header, so `uridecodebin` plays an elementary stream or a non-MP4 container instead of reading every path as an MP4.
- M1024: inline `decodebin` builds each decoder for the caps the search chose it to produce, so a CPU decoder feeding a strict-format sink no longer needs an explicit `videoconvert`.
- M1023: `g2g-launch` retries a launch line without the decoder that refused the stream, while nothing has been presented and the source is not live; the runner names the failing element on the bus. Breaking: `run_graph_with_progress` / `run_graph_recorded` and their threaded siblings take a bus.
- M1022: the H.264 decoder honours a stream's own reference marking instead of always sliding-window, and a decode the GPU refuses says what it refused.
- M1021: a windowed `wgpusink` presents on the device the GPU decoder upstream opened, so `decodebin ! wgpusink` reaches the screen with no copy and no application code.
- M1018: a launch line's `decodebin` reads the memory its consumer takes, so a GPU sink gets a decoder that decodes into that memory instead of one whose frames need a download.
- M1020: an element refusing a frame says which memory domain arrived, and `--tui` replays its error lines on exit instead of losing them with the screen.
- M1019: an element's declared input memory domains reach the allocation cascade, so a CPU sink or transform makes a GPU decoder download instead of failing on the first frame.
- M1017: `wgpusink` presents on a Wayland window it owns, and a CUDA-resident decoded frame is bridged onto its device instead of downloaded.
- M1016: `g2g-launch --record-on-error <dir>` keeps a bounded ring of recent packets per link and dumps each one as a replayable recording when the run fails.
- M1015: pipeline errors name the failing element and the file path that failed, and an unknown launch name suggests the nearest spelling or the feature that compiles it.
- M1014: the duplex session grows its pad count live, so a new WebRTC track needs no reserved spare pad.
- M1013: the Cuda memory domain carries the device ordinal, reported through DLPack and torch-verified.
- M1012: `g2g-launch --tui` renders the live telemetry tap in the terminal, tables plus an ASCII topology view.
- M1011: `VpxEnc` validated against system libvpx and the encode/decode PSNR battery covers VP8 / VP9.
- M1010: plugin ABI v2: a frozen C ABI (descriptor, vtables, async-ffi poll boundary) with capability-gated loading, so cross-toolchain and plain-C plugins load; v1 stays for same-toolchain builds.
- M1009: the demux, muxer, and terminal fan-in arms drive their elements monomorphized, zero per-packet heap like the linear arms.
- M1008: `g2g-inspect --gst-map` dumps the gst-name synonym table and calliope's parity differ consumes it.
- M1007: the `portal` feature moves off the `=5.13.2` zbus pins onto the 5.19 line.
- M1006: a cue's `text-shadow` blur radius renders as a real gaussian-matched blur on all three overlay paths.
- M1005: `SubPictureOverlay` composites decoded VobSub/PGS/DVB bitmap cues onto the video, auto-plugged by the playbins.
- M1004: bus gains `SegmentDone`, `StreamStatus` (threaded-runner thread enter/leave), and `ClockLost` with mid-run re-election onto a swappable elected clock.
- M1003: the AV1 decoders drain their reorder tail on `Eos` instead of dropping the stream's last pictures.
- M1002: WebVTT cue CSS gains per-span `font-size`, `text-shadow`, and span-scoped `background-color` in all three overlay renderers.
- M1001: codec quality harness: decoder goldens, encode/decode PSNR floors, and ffmpeg-oracle PSNR recorded as `Quality` conformance evidence.
- M1000: `run_graph` is heap-free in steady state: poll-based `OutputSink` plus arms monomorphized over the element type.
- M999: MSRV splits, 1.86 for the embedded-facing crates and 1.92 for the rest, unpinning `web-transport-quinn` and `cosmic-text`.
- M997: `FfmpegVideoDec` sheds non-reference pictures on a downstream QoS report instead of relaying it.
- M996: `SyncSink` paces through the shared `PresentationPacer` and adopts the elected `ClockSync`.
- M998: `PtpClient` shares UDP 319 / 320 with a running `ptp4l`, and `PtpSystemClock` reports the daemon's port state.
- M995: `FrameMetaSet::attach` replaces the entry of the same type instead of adding an unreachable second one.
- M994: both analytics overlays draw segmentation masks as a translucent fill and ROIs as dashed rectangles.
- M993: `WgpuPreprocess` takes a webcam's YUYV dma-buf, importing on a GPU chosen by `import-adapter`.
- M992: `OrtSegmentation` runs a YOLO `-seg` model and attaches `Segmentation` / `Roi` masks to the frame.
- M990: `WgpuPreprocess` binds a dma-buf NV12 frame into its compute pass by Vulkan import, no CPU upload.
- M991: `WgpuSink::resize` follows the window, reconfiguring its surface swapchain.
- M989: `decodebin` takes its memory-domain preference from the consumer's declared input domains.
- M988: hosted Python elements run in parallel on a free-threaded interpreter, measured against stock.
- M986: hosted Python aggregators and sources take GPU frames too, and every CUDA plane exports DLPack.
- M985: `pyelement` declares the memory domain its frames arrive and leave in, and asks upstream for it.
- M984: a hosted Python element reads a CUDA frame's NV12 planes through `__cuda_array_interface__`.
- M987: `BurnInference` runs a multi-head attention topology imported from ONNX.
- M983: `BurnInference` runs an ONNX topology imported by `burn-onnx` build-time codegen.
- M981: `VelloTextOverlay` renders text cues on the GPU from the shared placement path.
- M982: the ffmpeg decoder keeps a mid-stream framerate refinement instead of its 30/1 fallback.
- M980: `g2g-launch --run-json` dumps per-edge caps observed at runtime.
- M977: `PlaneLayout` meta lets the wgpu readback skip its row repack under demand.
- M976: consumers declare meta demand on the allocation cascade, with per-meta policy.
- M979: `g2g-launch --validate-json` dumps the negotiated graph (nodes + per-edge caps).
- M972: MP4 demux carries DTS so a progressive B-frame remux keeps composition times.
- M971: single-page Vorbis streams no longer lose their tail to the end-granule clamp.
- M975: fan-in elements consent to a runtime input add; a refused add fails alone.
- M974: broadcast-tee late-branch and payload-sharing assertions.
- M978: windowed winit example driving `VelloAnalyticsOverlay -> WgpuSink`.
- M973: architecture diagrams on the docs site.
- M970: sources declare `CapsPreferences` costs over their produce set.
- M969: `typefind` element sniffs a byte stream mid-graph and retypes its output.
- M968: every public element type carries a rustdoc example block.
- M967: `WebSocketSrc` detaches its socket callbacks on a failed push (freed-closure throw).
- M966: V4L2 device discovery lists caps for every format `v4l2src` carries.
- M965: `CapsPreferences` costs steer fixation to the least-cost chain assignment.
- M964: `AutoplugParams` sets properties on auto-plugged elements by factory name.
- M963: MPEG-2 picture user-data captions (ATSC A/53) feed `CcExtract`.
- M962: str0m 0.22 (upstream now sends media unpadded), dropping the M709 `[patch.crates-io]` fork.

- M961: `qtdemux stream=` names the video codec and a bare `decodebin` selects it from the file's `moov`, the MP4 analog of M960.

- M960: a bare `decodebin` selects the Matroska demuxer's `stream=` from the file's actual video track, so a codec-specific decoder negotiates against truthful startup caps.

- M959: a mid-stream caps re-solve keeps the element's negotiated output shape, runner arms log caps rejections and forward resolutions, and vertical cues pull a covering system face for scripts the default font lacks.

- M958: `pipewirevideosrc portal=true` runs the xdg-desktop-portal ScreenCast handshake and captures the granted node on the PipeWire remote the portal hands back.

- M957: `pipewirevideosrc` gained `io-mode=dmabuf`, which takes the producer's dma-buf as `MemoryDomain::DmaBuf` instead of copying out of a mapped buffer.

- M956: `v4l2src io-mode=dmabuf` exports the driver's capture buffers as dma-buf fds and emits them in `MemoryDomain::DmaBuf` without a copy.

- M955: the fan-in and duplex runners select each branch's format from the source's produce set, per input pad.

- M954: `v4l2src` advertises every pixel format the device reports and captures in whichever one negotiation picks, now that the graph runner negotiates a source's full produce set: a downstream `mjpegdec` selects a camera's MJPEG mode.

- M953: the thread-per-arm runner takes its fan-in deadline tick from the pipeline clock.

- M952: `tsdemux` synthesizes per-picture PTS for MPEG-2 and for H.264 / H.265 streams that reorder, on shared POC machinery the Vulkan decoders now consume too.

- M951: the per-frame journey splits each stage's push-wait out of its work segment.

- M950: crates.io publish prep: versioned intra-workspace deps, per-crate LICENSE / README / docs.rs metadata, MSRV 1.86.

- M949: `v4l2src` and `libcamerasrc` persist camera-tagged `Hardware` conformance evidence from their host-validated capture tests.

- M948: `tsdemux` synthesizes per-frame PTS for sparsely stamped H.264 / H.265 video that provably cannot reorder.

- M947: the run summary splits per-element compute time from time blocked on downstream backpressure.

- M946: conformance evidence from the RTSP, dma-buf export and NVENC/NVDEC tests, plus RTP payload/jitter batteries.

- M945: `clocksync` paces a stream to the pipeline clock mid-graph, and the MoQT demo publisher is live-paced with per-access-unit objects.

- M944: `v4l2src` selects its camera by the device monitor's persistent id (`device-id=`, survives a replug) and exposes exposure, focus and white-balance controls as runtime properties.

- M943: device discovery on Windows (Media Foundation cameras, WASAPI endpoints with hotplug) and macOS (AVFoundation cameras, Core Audio devices), with each platform's capture elements selectable by the id the provider reports.

- M942: the MoQT browser demo gains a WebCodecs decode mode (`?decoder=webcodecs`) and a `prft` end-to-end latency HUD (median 46 ms MSE, 1 ms WebCodecs); `mp4mux` now writes the `prft` in its default per-access-unit mode too.

- M941: `bevy-g2g` streams to an IETF MoQ Transport relay (`StreamOutput::Moqt`, `G2G_MOQT_URL`), with `tools/moqt-demo/watch-bevy.mjs` running the relay, the render and the browser player from one command.

- M940: `g2g-device-monitor` binary (the `gst-device-monitor-1.0` analog): one-shot listing, class filter, `--json`, and `--follow` hotplug; device discovery is compile-checked on Windows and macOS in CI.

- M939: standard device providers: v4l2 cameras (probed YUYV modes), ALSA PCM devices, PipeWire nodes with native hotplug watch and `target-object` selection, and GPU/compute devices (wgpu adapters, CUDA ordinals, VAAPI render nodes) under `default_device_monitor`.

- M938: device discovery core: `Device` / `DeviceProvider` / `DeviceMonitor` (the `GstDeviceMonitor` analog) with class + caps filters, registry-backed element construction, and hotplug via native watch or poll-and-diff.

- M937: the ffmpeg audio decoder converts float samples to s16 like swresample (round to nearest at 1<<15 scale), so AC-3 / AAC decode is bit-exact with ffmpeg's.

- M936: `decodebin` on MPEG-TS selects the PMT's actual video codec instead of assuming the demuxer's H.264 default, so MPEG-2 and H.265 transport streams decode.

- M935: `Caps::RawVideo` carries an interlace field the ffmpeg decoder sets from the per-picture flag, and every playbin video branch inserts `deinterlace mode=auto`, so interlaced streams play clean from any container.

- M934: the PS demuxer synthesizes per-picture video PTS between PES stamps, fixing DVD playback stuttering in half-second bursts.

- M933: the run summary reports each display sink's presented / dropped frame counters, and `g2g-launch` prints a presented-fps figure.

- M932: `deinterlace` gains a yadif method and planar YUV support, and `playbin uri=file.vob` inserts it when the MPEG-2 sequence extension says the stream is interlaced.

- M931: `playbin uri=file.vob` composites a DVD's subpicture cues over the video, and a fan-in element now sees the `Segment` that maps its output to running time.

- M930: every demuxer opens with a stream-start segment, and launch lines accept gst-style parallel chains.

- M929: `mpegpsdemux` plays MPEG program streams (`.mpg` / `.vob`), DVD subpicture track included, and MPEG-2 video demuxes and decodes.

- M928: the single-track `matroskamux` takes a text or bitmap subtitle pad, so a sidecar subtitle file muxes over one link.

- M927: bitmap subtitle pads mux to Matroska `S_VOBSUB` / `S_DVBSUB` tracks and to a DVB subtitle stream in MPEG-TS.

- M925: `pgsdec` decodes Blu-ray PGS bitmap subtitles (`Caps::SubPicture`, mkv `S_HDMV/PGS`) into RGBA cue canvases, pixel-exact against ffmpeg.

- M926: `vobsubsrc` plays a DVD subtitle `.idx` / `.sub` sidecar pair.

- M924: MPEG-TS teletext subtitles decode to a `Caps::Text{Utf8}` cue stream through the new `teletextdec` element.
- M923: WebVTT `::cue(.class)` rules style only their own span, compound class selectors match, and SSA `{\pos}` / margins map through `PlayRes`.

- M922: HLS subtitle renditions play fMP4 `wvtt` segments as well as raw `.vtt`, and WebVTT `X-TIMESTAMP-MAP` headers rebase each segment's cues.

- M921: typed decoders for the known `BlobMeta` headers.

- M920: segmentation-mask and region-of-interest analytics nodes.

- M919: SMPTE 12M timecode rides `FrameMeta` from H.264/H.265 SEI, burnt in by `timeoverlay`.

- M918: HDR10 mastering-display and content-light-level metadata ride `FrameMeta` from SEI to the Vulkan HDR sink.

- M917: closed captions ride a decode/re-encode as `FrameMeta`.

- M916: an `opus-rs` conformance gate (`tools/opus-rs-gate`) rejects the pure-Rust Opus decoder; the FFI path stays.

- M915: the MoQ Transport browser demo publishes and plays audio alongside the video.

- M914: `moqtsessionsrc` plays several tracks of one MoQ Transport session, a pad each.

- M913: `moqtsink publish=true` offers its tracks with PUBLISH, and `moqtsrc` accepts one as a subscription.

- M912: `moqtsink` serves FETCH from a bounded per-track object cache and `moqtsrc` can catch up with a joining FETCH, on both drafts.

- M911: `remotewtsink` can carry data frames as QUIC datagrams (`datagrams=true`, oversized frames fall back to the stream), and the WebTransport elements take a `congestion-control` property.

- M910: `mkvdemux` inflates zlib and header-stripped `ContentEncoding` blocks.

- M909: runner arms no longer emit a second `Eos` after a transform forwards one itself.

- M908: `tsmuxn` carries the video pad's keyframe flag onto its output frames, so `hlssink` segments an A/V multiplex.

- M907: `moqtsink` and `moqtsrc` speak MoQ Transport draft-18 alongside draft-16, negotiated per session by offering both as WebTransport subprotocols (`versions` property).

- M906: `moqtsink` dials the relay at configure time and answers control messages from a dedicated pump task, so a subscriber attaching before the first frame or between fragments is served instead of abandoned.

- M905: `moqtsink` can carry media objects in QUIC datagrams (`datagrams=true`) and spread a group across several subgroup streams (`subgroups=N`), which `moqtsrc` reorders through the same bounded reassembly.

- M904: a browser plays a g2g MoQ Transport broadcast through a relay (`tools/moqt-demo`), decoded by the third-party MOQtail client and asserted headlessly on the decoded frames.

- M903: `moqtsrc` subscribes to a MoQ Transport broadcast, reordering concurrent subgroup streams into an fMP4 byte stream under a fixed memory bound, validated against `moq-pub` and against `moqtsink`.

- M902: `moqtsink` publishes an fMP4 stream as IETF MoQ Transport draft-16 groups and objects over WebTransport, validated through Cloudflare's `moq-relay-ietf` to `moq-sub`.

- M901: `remotewtsink` / `remotewtsrc` / `remotewttransform` carry the distributed-graph wire stream over WebTransport (HTTP/3 over QUIC), validated both directions against an independent aioquic peer.

- M900: `dvbsubdec` decodes DVB subtitles (EN 300 743) from TS `subtitling_descriptor` streams and mkv `S_DVBSUB` tracks, pixel-exact against ffmpeg.

- M899: `vobsubdec` decodes DVD VobSub bitmap subtitles (`Caps::SubPicture`, mkv `S_VOBSUB`) into RGBA cue canvases for the compositor, pixel-validated against ffmpeg.

- M898: subtitle track muxing: `mkvmuxn` writes `S_TEXT/UTF8`/`S_TEXT/ASS` and `mp4muxn` writes `tx3g` from a `Caps::Text` pad, ffmpeg-validated both directions.

- M897: reverse playback (`rate < 0`) through `mp4src`: backward GOP walk plus a `gopreverse` element after the decoder, bit-exact against forward decode.

- M896: `hlssink` HLS packager: segments a `tsmux`/`mp4mux` byte stream into files plus a rolling m3u8 playlist, validated against ffmpeg and `hlsdemux2`.

- M895: `timeoverlay` renders stream times as dates (`show-times-as-dates` / `datetime-format` / `datetime-epoch`), on one strftime formatter shared with `clockoverlay`.

- M894: runtime properties for the PipeWire audio elements (`target-object`, `format`, `samplerate`, `channels`, `num-buffers`) and a pinned capture `format` on `pipewirevideosrc`.

- M893: `textoverlay` gains a `font-size` property (pixels, 0 = canvas-derived), honoured by all render paths.

- M892: `textoverlay` shapes horizontal cues through cosmic-text (`text-shaping` feature): real shaping, bidi reordering, and automatic system-font discovery.

- M891: `glimagesink` is a real vendor-neutral EGL / GL ES display sink (`GlSink`, NV12 + RGBA, no CUDA), with the GL conversion verified headlessly against a CPU reference.

- M890: `pipewirevideosrc` captures video from a PipeWire node, and the audio PipeWire elements are launch-registered.

- M889: the Vulkan HDR swapchain present is a paced display-sink element (`VulkanHdrPresentSink`), holding and dropping frames by PTS like the other display sinks.

- M888: `dashsrc low-latency=true` consumes a CMAF segment chunk by chunk as the packager writes it.

- M887: `ffmpegdec` emits the semi-planar 10-bit `P010` layout, and the 10-/12-bit formats are selectable by property and reachable by auto-plug.

- M886: `alsasrc` / `pulsesrc` Linux audio capture elements, with the PCM format tables shared with the sinks.

- M885: `timeoverlay` gains the standard time modes and `clockoverlay` a `time-format` wall-clock renderer, both on shared placement/styling properties.

- M884: `pulsesink` provides the audio-master clock like `alsasink`, disciplined from the server latency query.

- M883: MP4 `c608`/`c708` raw closed-caption tracks demux, decode, and mux via `Caps::ClosedCaption`.

- M881: every display sink paces PTS through a shared `PresentationPacer` and reports late drops as `Qos`, on the bus and upstream.

- M882: a graph node's properties can be animated over stream time, from keyframed control sources the runner samples at each frame's PTS.

- M880: the cooperative runner takes a fan-in element's deadline tick from the pipeline clock itself, so `compositor timed-output=true` ticks from a `parse_launch` line.

- M879: `run_graph_threaded_ticked` gives every fan-in arm its deadline tick under the thread-per-arm runner.

- M878: each program of a multi-program TS carries its own SDT service text, and `BusMessage::Tag` names the program it describes.

- M877: the deadline tick also reaches fan-in elements through the DAG runner and the PTS-ordered muxer arm.

- M876: both compositors are `gst-launch` elements (`compositor` / `wgpucompositor`) with runtime properties for the canvas and per-pad placement.

- M875: a fan-in element can declare a deadline tick, and both compositors use it to hold their output rate (`with_timed_output`) when input 0 stalls.

- M874: `wgpucompositor` composites `WgpuTexture` input frames in place, binding each as a sampled texture instead of copying it through system memory.

- M873: the CPU and GPU compositors share one `CompositorState` for their latest-wins input cadence.

- M872: TS carries tags: the muxers write the SDT service name/provider and per-stream ISO-639 language descriptors, the demuxers post them as bus tags.

- M871: `mjpegdec` decodes straight to I420 without the RGBA intermediate, and a `mozjpeg` feature adds the libjpeg-turbo backend to both jpeg elements.

- M870: `tools/pushtax-bench.sh` benchmarks push-model batch demux against gst-launch pull; the gap is element CPU, not transport.

- M867: CENC decrypt gains the `cens` pattern-CTR scheme and movie-level `seig` tables; oversized subsample maps now fail loud instead of clamping.

- M869: the dynamic fan-out / fan-in / muxer-sink runners report per-element telemetry, registering arms on the observer as they attach.

- M868: `opusenc` gains the `audio-type` application-mode property and `wavsink` writes U8/S24/S32 PCM.

- M866: DASH honours `@presentationTimeOffset` (media time mapped onto the Period timeline) and `@availabilityTimeOffset` (segments published before they complete).

- M865: a two-pad chunked `Mp4MuxN` test pins per-track chunk state (CMAF output itself stays single-pad by design).

- M864: ogg seek guesses clamp to the byte length the source reports, and an idle upstream flush resets the mkv demuxer's parser fully.

- M862: ogg time seeks land near the target via anchored proportional byte guesses instead of re-reading the file.

- M863: `rtspserversrcn` ingests N concurrent RTSP publishers, one session per output pad, sharing the session machinery with the single-pad element.

- M861: `downloadbuffer` spills a pushed byte stream to a temp file and serves it seekable, so a moov-at-end MP4 plays over HTTP.

- M860: the mkv suites, mkv ffmpeg metadata oracles, dashboard/preview/MCP tooling tests now run in CI.

- M859: CMAF low-latency chunking (`chunk-duration` sub-fragment `moof`+`mdat`s, `cmfl` brand) and per-fragment `prft` (`write-prft`) on both fMP4 muxers.

- M858: oggmux writes chained streams, a new link per changed `Segment`, round-tripping oggdemux's chain boundary and validated against ffmpeg.

- M856: multi-head attention, matmul, layernorm, and softmax GPU ops in `WgpuInference`; a safetensors transformer block runs GPU-resident.

- M857: opusdec decodes in-band FEC from the next packet across a loss (`use-inband-fec`), and opusenc gains `inband-fec` / `packet-loss-percentage`.

- M854: NvDec mid-stream reconfigure, AV1, P010 10-bit, and `max-display-delay`; NvEnc Main10 10-bit encode plus `gop-size` / `repeat-sequence-header`.

- M855: `font-variations` axis selection on textoverlay, WebVTT `::cue(.class)` styling, and SSA / TTML placement mapped into cue settings.

- M852: S24/S32/U8 through convert, resample, and all three Linux audio sinks, which now open >2-channel layouts with device-order channel mapping.

- M853: `wgpucompositor`, a one-dispatch wgpu compute compositor bit-exact with the CPU element, System or GPU-texture output.

- M850: `g2g-mcp` gains a declarative `run_graph` tool, and both run tools stream live telemetry as MCP progress notifications.

- M851: single-frame latency waterfall in the dashboard: per-stage wait/work joined on the frame's sequence id, with the measured total against the `2 * capacity * frame_period` floor.

- M849: builder YAML export round-tripping through the declarative loader, and edge preview taps on the fan-in session arms.

- M848: a solve conflict now carries both candidate caps sets (`CapsConflict`), rendered by `validate` as gst caps strings.

- M847: launch-line `log-category=`, log-category setters on sources and fan payloads, and the runner now names muxer / demux / fan-out elements too.

- M846: live per-edge packet/byte/drop/blocked-time counters in the observer tap and dashboard, and observed entry points with per-element stats for the standalone fan-in / fan-out / session runners.

- M845: structured log fields + timestamps, a ring-buffer flight-recorder sink, per-instance category override, and self-log names on the remaining logging elements.

- M843: buffering posts on interior links (named per element), and a shared `QosTracker` gives synchronizing sinks periodic QoS stats plus the late-drop post.

- M844: `batcher` and `compositor` migrated onto `InputAggregator`, which gains a latest-wins release path for the compositor's overlay inputs.

- M842: launch `name=` sets the element's instance name, and the bespoke linear / fan-in runners now name and log elements like the graph runner.

- M841: `enum_values` declared on the `alpha` / `deinterlace` / `audioamplify` method properties, so their nicks validate at parse time.

- M840: launch value grammar: backslash escapes, mid-value quoting, `enum_values` validated at parse time with named choices, `PropKind::Flags` (`protocols=udp+tcp` on `rtspsrc`).

- M839: the β allocation re-cascade continues through muxers both directions (per-pad re-query, output pool re-derivation, bounded convergence).

- M838: MP4 `----` freeform + integer tag atoms, and a shared global-vs-per-stream tag merge policy (`resolve_tags` / `split_tags`) across mp4/mkv.

- M837: declarative `DerivedFields(CapsTransform)` replaces `DerivedCoupled`'s closure + mask pair, making passthrough drift unrepresentable.

- M836: DASH dynamic `@duration` live profile (edge start, `presentation-delay-ms`, time-shift clamp) and multi-period playthrough with boundary `Segment`.

- M835: CENC depth on the fMP4/HLS path (`saiz`/`saio`, `seig`, cbcs audio, `cenc` CTR, offset-bound key rotation), ffmpeg-vector-validated.

- M834: `rtspserversrc` serves publishers sequentially (`max-sessions`, `timeout`, 503 on concurrent), disconnect no longer stalls the graph; `docs/elements.html` regenerated.

- M833: `udpsrc` discovers caps from an `sdp` property or in-band SPS (shared `sdp` scanner extracted from st2110), ffmpeg-validated.

- M832: opt-in `cmaf` mode on the fMP4 muxers (brands, `styp`, sync-aligned fragments, explicit `tfhd`), and the demuxers honor `tfhd` default sample durations.

- M831: FLV carries Sorenson H.263, VP6(-alpha), MP3 and Speex (decode wired for the first three), ffmpeg/gst-oracle-validated.

- M830: `opusdec` rebuilds at a chain boundary (`Segment` + `OpusHead`), chained Opus decodes bit-exact to the parts.

- M829: `plc` packet-loss concealment on `opusdec` (TOC-cadence gap fill, 200 ms cap).

- M828: mkv two-pass mode writes definite-size Segment/Clusters; streamable mode stops accumulating an unemitted Cues index.

- M827: chained Ogg demux (sequential chains, offset-continued timeline, per-chain caps/tags), validated vs ffmpeg and GStreamer.

- M826: `frame-size` (2.5-60 ms) and `complexity` on `opusenc`, sample-exact across sizes; mp4mux reads Opus durations from the TOC.

- M825: `quantizer` constant-quality mode on `av1enc` (exclusive with `bitrate`), and bitrate mode no longer capped at qi 100.

- M824: opt-in `faststart` on `mp4mux` (progressive `moov` ahead of `mdat`), ffmpeg-oracle-validated.

- M823: `FfmpegH264Enc` mid-stream bitrate retarget (property + BWE, flush-then-reopen), NV12 and 10-bit (High 10) input.

- M822: runtime properties on `webrtcwhepsessionsrc` (`location`, `auth-token`, STUN/TURN, `num-buffers`), the last placeholder-registered source.

- M821: runtime properties on `vulkanvideodec` (`low-latency` coding-order mode, `device-index`, `num-dpb-slots`).

- M820: `g2g_ml::register` puts `ortinfer` / `wgpupreprocess` / `detectionpostprocess` in a launch line, with runtime properties and a deferred `model=` load on `ortinfer`.

- M819: duration-keyed prebuffer window (`prebuffer-ms`) on `hlssrc` / `dashsrc`, posting `Buffering` bus levels during the fill; `abr` exposed as a property.

- M818: runtime properties for the drifted builder knobs (`rtspserversrc` full set, `udpsrc`/`udpsink` RTP tuning, `rtspsrc` reconnect/dims, `srtsrc`/`filesrc`/`ffmpegdec`), plus bare `http-src` / `rtsp-server` feature builds fixed.

- M817: `httpsrc` prebuffer window (`prebuffer-bytes`) posting `Buffering` bus levels, refilled on mid-stream underrun.
- M816: position-aware multichannel down/upmix in `audioconvert` (BS.775 coefficients on the per-count `ChannelLayout` convention, matching ffmpeg's default rematrix).
- M815: `RtspServerSink` sends RTCP sender reports and a BYE during PLAY on both transports, reaps players silent past the advertised session timeout, and gains runtime properties.
- M814: `cotsink` can also emit the ST 0805.1 sensor point of interest event per local set, linked to the platform track.

- M813: VTargets decode and re-encode their nested ST 0903 VMask / VObject / VTracker / VChip sets.

- M812: the ST 1204 MIIS core identifier renders its standard text form, Appendix B check value included.

- M811: `cotsink` bridges ST 0601 telemetry to Cursor-on-Target XML events over UDP or TCP, so a drone track appears on a TAK / ATAK network.

- M810: SMPTE 2022-1 (Pro-MPEG COP3) FEC for TS over RTP, with the row / column repair streams built on the XOR core now shared with `ulpfec` and `flexfec`.

- M809: MISB ST 0604 MISP timestamps in H.264 / H.265 SEI: `misptimeinsert` stamps each access unit, `misptimeextract` mines it back out.

- M808: MISB ST 0903 VMTI moving-target reports (ST 0601 tag 74) both directions, plus a bridge turning a frame's detections and tracking ids into VTargets.

- M807: MISB ST 1204 MIIS core identifier (ST 0601 tag 94) decodes and re-encodes.

- M806: KLV validated against a real UAS capture (the public "Day Flight" STANAG 4609 sample), strict-parse clean and bit-exact with ffmpeg; local test via `G2G_STANAG_SAMPLE`.

- M805: KLV over RTP (RFC 6597): sans-IO `RtpKlvPacketizer` / `RtpKlvDepayloader` with KLVunit fragmentation and whole-unit loss discard.

- M804: synchronous KLV carriage (`klv-sync` on `mpegtsmux`): metadata-in-PES 0x15 with ST 1402 metadata AU cells and a PMT metadata descriptor, unwrapped on demux, ffmpeg-validated.

- M803: MISB ST 0102 security local set (tag 48) decodes and re-encodes: classification, country coding, classifying / object countries, version.

- M802: extended ST 0601 tag coverage: mission / platform / sensor identity strings, slant range, target width, offset corner points, and target location.

- M801: ST 0601 parse validated against the published MISMMS reference packet (klvdata as oracle), with a lenient no-checksum parse and a `verify-checksum` knob on `klvdecode`.

- M800: MISB ST 0601 UAS Datalink Local Set codec (`g2g-plugins::klv`) and the `klvdecode` element turning telemetry sets into timed text lines.

- M799: KLV metadata in MPEG-TS (STANAG 4609): `Caps::Klv`, mux with the `KLVA` registration descriptor, and `tsdemux stream=klv`, ffmpeg-validated both directions.

- M798: `bevy-g2g` windowed streaming: `RemoteRenderPlugins::windowed` keeps the app's window (a fullscreen mirror of the stream texture) while streaming, on both encode paths.

- M797: `bevy-g2g` input backchannel: a WebSocket serves viewer keyboard/mouse input into ordinary Bevy input messages, with a WHEP viewer page that captures input.

- M796: `bevy-g2g` integration crate: drop-in Bevy plugins for streaming a headless render over WHIP/WebRTC and for playing video on a mesh, replacing the two demo crates.

- M795: relicensed the whole workspace from LGPL v2.1+ to MPL-2.0.

- M794: the Matroska two-pass mode writes a real `Info` `Duration`, so a finished file reports its length instead of `N/A`.

- M793: `mp4mux` gains a progressive (non-fragmented) mode writing one `mdat` plus a `moov` with real sample tables at EOS, so a reader reports the exact trimmed duration.

- M792: Opus pre-skip and end trim survive Matroska both ways: the `CodecPrivate` demuxes into an in-band `OpusHead`, an in-band header builds it back, and the track carries `CodecDelay` / `SeekPreRoll` with the tail trim in a `DiscardPadding`.

- M791: Opus pre-skip survives MP4 both ways: the `dOps` demuxes into an in-band `OpusHead`, an in-band header builds the `dOps`, and the Opus `trak` carries the `edts`/`elst`.

- M790: grouped multi-stream Ogg both ways: `OggDemuxN` splits each logical bitstream onto its own port and `oggmuxn` writes several back into one file.

- M789: `oggmux` writes Opus, Vorbis and Ogg-FLAC logical bitstreams, the mux direction of the Ogg container.

- M788: a Matroska track's title and language ride its `TrackEntry` `Name` / `Language` in both directions, merged into the same per-stream tag view.

- M787: Matroska per-track tags: the muxer writes `Targets`-scoped `Tag`s and the demuxer posts them as `BusMessage::StreamTag` per stream, with nested SimpleTags flattened.

- M786: the WHIP simulcast session is validated against Broadcast Box: a three-layer publish is ingested as three rids with growing packet counts.

- M785: `DuplexControl::remove_track` stops a duplex track's m-line, freeing its pads on both peers for the next track to claim.

- M784: `WebRtcDuplexSession` adds tracks mid-session on spare pads reserved by `with_spare_tracks`, offering the peer a new m-line on the pad's first frame.

- M783: the MPEG-TS muxers write several programs, one per `prog-map` entry on `mpegtsmux`, each with its own PMT and PCR.

- M782: MPEG-TS PES carries DTS for reordered video (round-trips through mux/demux) and clocks the PCR on DTS.

- M781: `tsdemux` parses every PAT program and demuxes the one chosen by the `program-number` property (default the first).

- M780: the MPEG-TS muxers insert a PCR (100 ms ahead of the PTS) on the first stream's PID at the `pcr-interval` cadence (default 3600 ticks).

- M779: AV1 demux: the MP4 demuxers read the `av01` sample entry (av1C config, pass-through OBU samples), so M773's muxes round-trip byte-identical both ways and ffmpeg-muxed AV1 MP4s demux.

- M778: Ogg granule timing: Vorbis packets get sample-accurate pts/durations from the setup header's mode tables (ffmpeg's backward-scan technique), anchored to the first page's granule and clamped to the end granule, so decode length matches ffmpeg exactly.

- M777: Vorbis decode: `oggdemux stream=vorbis` + the pure-Rust `vorbisdec` (symphonia, `vorbis` feature), auto-plugged by `decodebin`/`playbin`; PCM within 1 LSB of ffmpeg's decode.

- M776: a mid-stream caps re-solve that defers no longer misfeeds the element's input caps to `configure_output`; Ogg-Opus files now play through `run_graph` / `playbin`.

- M775: Ogg-FLAC: `oggdemux stream=flac` demuxes the `\x7fFLAC` mapping (bit-exact decode vs ffmpeg), `decodebin`/`playbin` sniff the codec and auto-insert `flacparse`, and lone audio files (`.flac` / `.oga` / `.opus`) play via a `playbin` hook.

- M774: native `.flac` support: `filesrc` types the file (extension + `fLaC` sniff) and the new `flacparse` splits CRC-validated frames with STREAMINFO caps, framing oracled against ffprobe.

- M773: AV1 in the fan-in muxers: `mkvmuxn` writes `V_AV1` + av1C `CodecPrivate` and `mp4mux` an `av01` sample entry, the record byte-identical to ffmpeg's for the same stream.

- M772: `G2G_DEBUG` category names take `*` / `?` globs (`*sink*:5`); an exact override wins over a glob.

- M771: `OpusEnc` accepts F32 PCM input and `OpusDec` emits F32 when negotiated, via libopus' float APIs.

- M770: `matroskamux` / `mkvmuxn` gain a `seekable` two-pass mode that finalizes the file with a front `SeekHead`, so it seeks from byte 0.

- M769: `FfmpegAacEnc` end-to-end encode test (ADTS framing checked field-by-field, tone decoded back by ffmpeg and verified at 440 Hz).

- M768: the FLV muxers stamp tags with DTS and write the signed composition-time offset (`pts - dts`), so B-frame presentation times survive the mux.

- M767: the MP4 demuxers read the `Opus` sample entry (`dOps`), so an Opus track surfaces as `Caps::Audio { Opus }` with raw packets, validated against an ffmpeg-authored file.

- M766: the Matroska demuxers convert AVCC / HVCC H.264 / H.265 tracks to Annex-B (parameter sets prepended on keyframes), so `decodebin` on an `.mkv` NAL-splits cleanly.

- M765: the IMA ADPCM decoder reconstructs with the spec's bit-serial arithmetic (matching ffmpeg >= 8.1); the m639 oracle classifies a legacy ffmpeg by output and skips its decode-exactness asserts.

- M764: `VulkanVideoDec` rebuilds the session on a same-geometry parameter-set content change and sizes its reorder buffer from the stream's declared depth (H.264 VUI / H.265 SPS) instead of the DPB size.

- M763: sites that hand-rolled a `MemoryDomain::System` match to read CPU bytes now call `MemoryDomain::as_system_slice()`.

- M762: the browser runs a real ONNX model over decoded video via onnxruntime-web (`WebSocketSrc -> WebCodecsDecode -> WebOrtDetect -> CanvasSink`, CPU tensors, plain static HTTPS, no COOP/COEP), validated headless against a committed model fixture.

- M761: `UdpSink`'s FEC modes are settable via `fec-mode` / `fec-columns` / `fec-rows` / `fec-payload-type` / `fec-ssrc` launch properties, not builders only.

- M760: an `offload` feature lets a heavy synchronous element move its per-frame compute onto tokio's blocking pool, so the cooperative runner keeps rendering sibling arms without opting into thread-per-arm (`videoconvert`, `waylandsink`, `ffmpegdec`).

- M759: per-frame metadata survives a linear transform, not just a tee: an element declares a `meta_transform` and the runner propagates and re-attaches the surviving meta to its fresh outputs.

- the `revideo` streaming-adapter module is renamed `streamdec` (API rename, no behavior change).

- M758: FlexFEC gains 2-D (row + column) protection, so a burst of up to a full row of consecutive losses recovers via the column repairs.
- M756: device-validated that `MediaCodecDec` accepts and forwards the runner's pre-fixed output `CapsChanged`, with on-device regression coverage in the decode smoke test.
- M755: `audioresample ! audioconvert ! rate-pin` now flows like the reverse order; the resampler keeps its caps-resolved target across an intervening converter.
- M754: audio decoders negotiate a downstream pin at the stream's native sample rate with no resampler; a cross-rate pin without one still fails loud.
- M757: AC-3 decodes from MPEG-TS (ATSC and DVB carriage) and Matroska, and FLAC from Matroska (`CodecPrivate` forwarded as decoder extradata).
- M753: MPEG-TS demux carries MPEG audio (`mp2`) and Opus elementary streams, selectable and auto-plugged like AAC.
- M752: `audioresample` flushes its interpolation carry at end of stream when resampling, so the output reaches the rate-ratio-consistent sample count instead of stopping one window short.
- M751: `audioresample` at rate 1:1 is a byte-exact pass-through instead of losing the stream's final sample to the interpolation carry.
- M750: Opus decode discards the `OpusHead` pre-skip and the Ogg granule-position end padding, so decoded PCM has the same sample count as ffmpeg / gstreamer.
- M749: a linear decode chain whose infeasible mid-stream caps refinement cannot cross a downstream pin (e.g. 44.1 kHz decode reaching a `rate=48000` capsfilter with no `audioresample`) now fails loud naming the conflict instead of writing native-rate samples under the pinned label.
- M748: a bare `filesrc ! decodebin` on an audio-only MP4 sniffs the `moov` and selects the demux's audio track, so it plugs an audio decoder instead of failing on the default video port.
- M747: a `decodebin` fan-out audio branch survives a runtime sample-rate refinement (an `audioresample` bridges 44.1 kHz decode to a 48 kHz pin), and without a bridging converter the branch fails loud naming the conflicting caps instead of silently or opaquely.
- M746: a bare `filesrc ! decodebin` on an audio-only MPEG-TS sniffs the PMT and selects the demux's audio stream, so it plugs an audio decoder instead of failing on the default video port.
- M745: decode-to-PCM launch lines negotiate: audio decoders fixate a concrete PCM output, `audioconvert` is caps-driven (format/channels), and `wavsink` is registered.
- M744: `VulkanVideoDec` streams display order on the GPU-texture path (H.264/H.265 texture reorder) and on AV1 (per-AU op-walk incl. `show_existing_frame` + film grain); fixes an AV1 session use-after-free (the driver retains the Std sequence header).
- M743: Vulkan Video H.265 long-term reference pictures, bit-exact on the LTRPSPS conformance vector; also fixes slice-inline inter-predicted RPS parsing (`delta_idx_minus1`, `NumDeltaPocsOfRefRpsIdx`).
- M742: Android on-screen present harness (`examples/g2g-android-present` + `tools/android-apk-present-smoke.sh`): a NativeActivity APK decoding zero-copy to the GPU and presenting to the activity's real window, device-validated.
- M741: Bevy embedder example (`examples/bevy-g2g-decode`): a stock Bevy app adopts its own wgpu device via `GpuContext::from_wgpu` and samples g2g-decoded frames zero-copy on a 3D surface.
- M740: on-screen macOS present example (`metal_video_on_screen`): VideoToolbox zero-copy decode into an app-owned window's `CAMetalLayer` via `MetalVideoSink::with_layer`.
- M739: ScreenCaptureKit display capture (`screencapturesrc`, `screencapture` feature) with zero-copy `cv-output`; the CI runner denies screen recording, so the probe path is validated and real capture awaits a permitted Mac.
- M738: AVFoundation capture (`avfvideosrc` camera with zero-copy `cv-output`, `avfaudiosrc` mic, `avfoundation` feature); mic capture validated on the CI runner, the camera path probes the permission/no-device denial until a Mac with one.
- M737: Core Audio elements (`coreaudiosink` / `coreaudiosrc`, `coreaudio` feature) on the AudioToolbox AudioQueue API, with `autoaudiosink` / `osxaudiosink` aliases; render and capture validated on the CI runner's audio devices.
- M736: `MetalVideoSink` (`metalvideosink`, `metal-sink` feature): NV12 presented to a `CAMetalLayer` drawable, zero-copy from the CvPixelBuffer domain via IOSurface plane import; render + present validated on the macOS CI runner, `autovideosink` resolves to it on macOS.
- M735: `CVPixelBuffer` zero-copy memory domain (`MemoryDomain::CvPixelBuffer`): `VtDecode cv-output` emits retained IOSurface-backed buffers and `VtEncode` encodes them directly, transcode validated on the macOS CI runner.
- M734: the MF and MediaCodec codecs accept the graph runner's pre-fixed output caps and emit concrete output framerates (the M733 VideoToolbox fixes applied to the sibling platform codecs).
- M733: VideoToolbox elements in the launch registry (`vtdec` / `vtdech265` / `vtenc_h264` / `vtenc_h265`, `avdec_h264` alias fallback, encoder `bitrate` / `max-keyframe-interval` properties); text pipelines validated on the macOS CI runner.
- M732: migrate the VideoToolbox elements off the deprecated objc2 free functions to the associated-function forms.
- M731: `VtDecode` / `VtEncode` runtime-validated on the macOS CI runner (reference-fixture decode and encode round trip, H.264 and HEVC), with persisted hardware conformance evidence.
- M730: VP8/VP9 runtime force-keyframe and bitrate retarget (encoder rebuild on the reverse signals, hysteresis-gated).
- M729: duplex renegotiation (`DuplexControl::set_track_enabled` renegotiates the m-line direction mid-session; peers answer re-offers); pause/resume validated on a live P2P loopback.
- M728: `LiveKitDuplex` full participant (publisher + subscriber PCs over one signalling socket, on the duplex runner); two participants exchanging A/V validated live.
- M727: terminal fan-out source graph node (`Graph::add_fanout_src` + `FanoutSrcFactory` launch wiring), so session sources (`livekitsrc`, `webrtcwhepsessionsrc`) run inside graphs and launch lines; validated live against a LiveKit server.
- M726: mono Opus accepted on the WebRTC sinks and a graceful EOS pacer drain (queued RTP flushes before the socket drops).
- M725: `webrtcsessionsink` / `livekitsink` in the launch registry as terminal fan-in elements (track kinds from each linked pad's caps, endpoint/room via properties).
- M724: mid-stream caps re-solve through the fan-in session runners (a source's caps change re-configures its session input pad, standalone and graph arms).
- M723: simulcast on the WHIP session sink (`WebRtcSessionSink::with_simulcast`, shared `SimulcastPads` pad model with `LiveKitSink`); machinery unit-tested, live multi-rid WHIP ingest validation owed (no local server supports it).
- M722: per-layer simulcast bitrate targets (the allocator splits the BWE estimate across layers; `Bitrate(0)` idles a shed layer's encoder) and `FfmpegH264Enc` runtime retarget via reopen; shed + idle validated live through the encoder fan graph.
- M721: Opus runtime bitrate adaptation (`OpusEnc` retargets the live encoder from downstream BWE estimates).
- M720: keyframe-request / bitrate reverse signals relay past non-consuming transforms to the encoder (`handles_keyframe_requests` / `handles_bitrate_requests` element capability), in the linear and DAG runners.
- M719: multiple TURN servers per element (comma-separated list, GStreamer-style `turn://user:pass@host` credentials) and TURN on the duplex session; multi-allocation validated against coturn.
- M718: IPv6 STUN/TURN (v6 XOR address codec, RFC 6156 v6 relay allocation, v6-capable host-ip pick); relay round-trip validated against coturn over `::1`.
- M717: TURN-over-TCP / -TLS (`turn:...?transport=tcp` / `turns:` server forms via a datagram-to-stream bridge); validated against coturn on all three transports.
- M716: TURN channel binding (ChannelData framing once the per-peer bind lands) and 438 stale-nonce recovery; validated against a real coturn relay.
- M715: `wss://` (TLS) LiveKit signalling via tokio-tungstenite native-tls; ingest loopback validated through a TLS-terminating proxy.
- M714: `LiveKitSrc` room subscriber (answers the server-offered subscriber PC, video + audio outputs, PLI until first keyframe); validated live incl. a sink-to-src loopback on a real server.
- M713: terminal fan-in graph node (`Graph::add_fanin_sink`, session sinks in `run_graph`/`parse_launch` with per-input Eos flush and per-pad reverse-signal routing), enabling the live encoder fan graph (`tee -> videoscale -> ffmpegenc` per simulcast layer into `LiveKitSink`); validated live incl. a Chrome subscriber.
- M712: third simulcast layer (rids `f`/`h`/`q`) and per-rid `a=rid` max-width/max-height restrictions from each pad's fixated caps; all three layers validated live incl. Chrome LOW/MEDIUM/HIGH switching.
- M711: simulcast BWE layer allocator (aggregate estimate budgeted as whole-layer on/off, top layer sheds first with hysteresis, last layer never drops) plus a `max-send-bitrate` cap property; shed + fallback validated live in Chrome.
- M710: two-layer send simulcast on `LiveKitSink` (`with_simulcast`, shared `webrtc_simulcast` machinery: one m-line with rid-tagged layers, per-`(mid,rid)` keyframe routing); validated live incl. a Chrome subscriber switching layers.
- M709: patch str0m to send media packets unpadded (fork via `[patch.crates-io]`, pending upstream str0m#1014 / livekit#4689), fixing browser playback of a `LiveKitSink` stream; validated live in Chrome.
- M708: native WebRTC data-channel elements (`WebRtcDataSrc` / `WebRtcDataSink`) on str0m SCTP, P2P over the `SdpChannel` seam, mirroring the wasm `WebRtcSrc` byte-stream surface.
- M707: native LiveKit publish signaller (`LiveKitSink`, `webrtc-livekit` feature): hand-rolled JWT + protobuf signal codec over WebSocket, one str0m PeerConnection into a room, validated against livekit-server.
- M706: WHIP/WHEP trickle ICE (immediate offer POST, post-offer STUN/TURN candidates via `PATCH` sdpfrag with a numeric-mid retry for mediamtx), ICE restart on sustained disconnect, and `DELETE` teardown on session end.
- M705: NACK / RTX loss recovery proven for the native duplex WebRTC session over a lossy P2P relay, with a default-run localhost test asserting near-complete H.264 delivery under ~10% packet loss.
- M704: browser interop validated live (Chrome plays a g2g WHIP A/V publish via mediamtx WHEP, and a Chrome-encoded H264 canvas publish is ingested by `WebRtcWhepSrc`), with two harness tests and a `whip-publisher` example page.
- M703: raise the workspace MSRV to 1.85 and put the `webrtc` feature under CI (compile check plus the deterministic + localhost-only tests).
- M702: the dashboard's compressed edge card parses the packet header for the frame type (H.264 / H.265 IDR vs delta, VP8 key vs delta) and shows the packet size, no decoder.
- M701: the builder embeds the wasm caps solver as base64 and instantiates it from bytes, so the real solver runs in the static bundle and the self-contained artifact (not just `pnpm dev`).
- M700: `ffmpegdec` seeds libavcodec with the stream's parameter sets and SPS-derived reorder depth at open, so a stream that reorders around its first IDR no longer loses the opening GOP's leading pictures.
- M699: the visual builder validates links with g2g's real caps solver compiled to wasm (`g2g-validate-wasm`), showing negotiated caps and flagging failing links, falling back to the family heuristic when the blob is absent.
- M698: `g2g-launch --help` lists the rest of the dev tooling (live dashboard, DOT, inspect, visual builder, record/replay) so it is discoverable from the tool devs reach for first.
- M697: visual builder imports a gst-launch line or declarative JSON onto the canvas, warns on incompatible link caps, and emits a branched export that actually parses.
- M696: dashboard edge preview thumbnails NV12 / I420 raw video and MJPEG keyframes, and shows a codec card for other compressed edges instead of a hexdump.
- M695: `g2g-launch` prints the failing caps negotiation (the conflicting elements and the caps each wanted) by default, without `G2G_CAPS_TRACE`.
- M694: live telemetry covers the threaded runner (new `run_graph_threaded_observed`) and the muxer / demux fan nodes, so a branched or multicore pipeline reports per-element `process()` latency and fill too.
- M693: `filesrc` content-sniffs raw Annex-B H.264/H.265 elementary streams, so an unknown or mis-named extension (e.g. a `.jsv` conformance vector) types by content instead of the MPEG-TS default.
- M692: builder palette adds a dynamic group for `uridecodebin` / `decodebin` (gst-launch export only).
- M687: `decodebin` auto-plugs `ffmpegdec` as `output-format=auto`, so a 4:2:2 / 4:4:4 source decodes to its native chroma when a downstream caps pins it (the launch path, not just the element API); the decoder's source pad template advertises I422 / I444.
- M691: builder property panel shows every property with enum dropdowns, defaults, ranges, and descriptions.
- M690: live dashboard shows each edge's negotiated caps and gains zoom / pan / fit for large graphs.
- M689: visual pipeline builder rebuilt on React Flow (Vite + pnpm, `tools/builder/`): pan/zoom, either-direction linking, typed property panels, exports gst-launch / declarative JSON.
- M688: visual builder fixes: links to far nodes no longer clip (SVG sized to the canvas), ports connect from either drag direction, and edges attach at the true port center.
- M687: `g2g-launch --observe-host <addr>` binds the dashboard to a chosen address (default `127.0.0.1`; `0.0.0.0` serves all interfaces, with a no-auth warning).
- M686: `ffmpegdec output-format=auto` matches the source chroma automatically, resolving I420/I422/I444 per frame from the decoded pixel format.
- M685: `ffmpegdec` preserves 4:2:2 / 4:4:4 chroma (`output-format=i422|i444`) instead of forcing 4:2:0; a decoded 4:4:4 stream is now byte-identical to ffmpeg's own decode.
- M684: measured per-link transit (queue-residency) time via a send-time stamp on Block edges into transform/sink arms, feeding an `ElementLatency::transit` distribution and the dashboard's per-stage latency waterfall (wait + process).
- M683: dashboard edge tap: click an edge to stream a live content preview (RGBA/BGRA thumbnail, PCM waveform, or hexdump) over the WebSocket, via a per-edge `LinkInterceptor` slot on every link.
- M682: `negotiate_graph_explained` preserves the structured `NegotiationFailure`, so `validate` reports per-edge negotiated caps and names the conflicting link.
- M681: `g2g-mcp` MCP server (JSON-RPC over stdio) exposes list_elements / inspect / validate / launch for agent-driven dev, over shared `toolingjson` internals.
- M680: `recordsink` / `replaysrc` capture a pipeline's packet stream to a file and play it back byte-identically, for deterministic repro.
- M679: `cargo xtask new-element <name> --kind source|transform|sink` stamps a compiling element skeleton, a scaffold test, and the `lib.rs` module wiring.
- M678: `g2g-inspect --json` emits a machine-readable registry dump feeding a static visual pipeline builder (`tools/builder/`) that exports gst-launch lines and declarative JSON.
- M677: live pipeline dashboard: `g2g-launch --observe <port>` streams per-element telemetry + bus events over a WebSocket to a served page, backed by a runtime `Observer` tap (`run_graph_observed`).
- M676: `filesrc` types raw Annex-B elementary streams by extension (`.h264`/`.265` and variants), and name-based `decodebin` expansion now splices the M421 re-framing parser ahead of the decoder.
- M675: `splitmuxsink` gains a `muxer` property (`mp4`/`matroska`/`mpegts`) to pick the per-segment child container.
- M674: adds `equalizer-3bands`, `spectrum` (FFT analyzer), `clockoverlay`, and `splitmuxsink`; `equalizer-10bands`/`-nbands` alias to `equalizer-3bands`.
- M673: fills GStreamer element gaps: `audioamplify`, `audioecho`, `level`, `cutter`, `gamma`, `deinterlace`, `timeoverlay`, `concat`, `input-selector`/`output-selector`, `progressreport`, `multifilesink`/`multifilesrc`.
- M672: `RtspServerSink` serves TCP-interleaved transport (RFC 2326), framing RTP as `$`+channel+length on the control connection.
- M671: `SrtSink` retransmits rekey KM until a KMRSP arrives; `SrtSrc` answers each rekey KMREQ with a KMRSP.
- M670: `AacParse` handles LOAS/LATM framing (MPEG-TS/broadcast), bit-parsing `AudioMuxElement`/`StreamMuxConfig`/`AudioSpecificConfig`.
- M669: `OpusParse` reads the true channel count from an in-band `OpusHead` for multichannel streams instead of relying on the TOC.
- M668: `TextOverlay` truetype backend swaps `fontdue` for `ab_glyph`, so OpenType-CFF/CFF2 fonts rasterize.
- M667: `VideoTestSrc` zone plate is now a true sinusoidal chirp instead of binary square-wave rings.
- M666: `Compositor` mixes NV12/I420/I422/I444 directly via planar per-channel blending, no RGBA round-trip.
- M665: `VideoBalance` gains a `hue` property, rotating chroma about the luma axis; adds a `mathf` sin/cos module.
- M664: `AudioMixer` aligns inputs by PTS on a shared sample timeline instead of arrival order.
- M663: `H265Parse` reads framerate from the VUI `timing_info`; shares `H265ShortTermRps` parsing with the Vulkan decoder.
- M662: FLV codec-config side channel both directions; `FlvMux` now writes a real playable FLV instead of raw bytes.
- M661: heap-free YUYV->I420 convert for `g2g-mcu`, plus a drafted STM32H743 Ethernet/RTP harness (compiles for thumbv7em).
- M660: hardware H.264 encoder seam (`H264Encoder`/`HwH264Enc`) plus a C callback bridge for ESP32-P4.
- M659: `SpiDisplaySink::with_stripe(rows)` streams horizontal bands instead of a whole-frame blit, for large panels that can't hold a full framebuffer.
- M658: drafted ESP32-P4 (RISC-V) Tier-1 board harness; heap-free display pipeline now runs via board-agnostic `run_display_with`.
- M657: RISC-V footprint model handles register-materialized stack frames, closing the flagship audio graph's footprint report.
- M656: RISC-V added as a second ISA for the heap-free/panic-free proofs; noalloc-check + footprint tooling cover both ISAs.
- M655: certification artifacts: a machine-checked requirements traceability matrix, a safety manual, and a qualification-kit script.
- M654: adds a SHT3x I2C sensor driver (`Sht3xSrc`) and UART transport (`UartSink`/`UartSrc`) to `g2g-mcu`.
- M653: RX path on the MCU: wire-tolerant `RtpHeader::parse`, `RtpSrc` ingress, and a heap-free `JitterBuffer` reorder element.
- M652: runtime fault-recovery supervisor (`g2g_core::supervise`): `FaultPolicy`, `Recover` trait, watchdog integration.
- M651: interrupt/DMA capture concurrency: lock-free `SpscFrameRing` hand-off plus the consumer-side `SpscCaptureSrc`.
- M650: C seam ABI: `CFrameGrabber`/`CPacketSender` C-callback adapters plus a frame-at-a-time `step_source_sink` runner.
- M649: brought public docs current with the heap-free MCU wedge: README's embedded section and docs/index.html catch up through M623+.
- M648: generalized `g2g-mcugen` beyond audio to a video/display graph catalog, adding a `spidisplaysink` element and per-sink codegen.
- M647: packaged the heap-free build as a reusable Zephyr module (`examples/g2g-zephyr-module`), wired via west manifest or `ZEPHYR_EXTRA_MODULES`.
- M646: host graph compiler `g2g-mcugen` compiles a declarative audio graph (YAML/JSON) into a monomorphized static MCU pipeline.
- M645: per-frame timing/jitter report for the flagship audio graph, via SysTick + QEMU icount for reproducible numbers.
- M644: composed the flagship demo graph (capture->convert->resample->mix->encode->RTP) as one static pipeline, verified on every proof target.
- M643: RTP egress seam (`RtpHeader`, `PacketSender`, `RtpSink`); de-duped five hand-rolled RTP header writers into one.
- M642: static fan-in (`StaticFanIn2`) plus a Q15 mixer for the audio chain's mix stage.
- M641: fixed-point polyphase resampler (`g2g-mcu::resample`) for mono S16LE at 8/16/48 kHz.
- M640: hardware JPEG decoder peripheral seam (`JpegDecoder`/`HwJpegDec`) for `g2g-mcu`.
- M639: IMA ADPCM fixed-point codec in `g2g-mcu::adpcm`, bit-exact against ffmpeg in both directions.
- M638: G.711 (mu-law/A-law) fixed-point codec in `g2g-mcu::g711`, bit-exact against ffmpeg over the full domain.
- M637: Zephyr executor proof, the fourth leg of the executor matrix; `examples/g2g-zephyr` links `libg2g_noalloc.a` via a normal Zephyr CMake build, verified on QEMU Cortex-M3.
- M636: fixed-rank `TensorShape` (inline dims, no heap) brings `Caps::Tensor` into the no-alloc MCU subset like every other caps kind.
- M635: dissolved the `g2g-enterprise` crate; `TensorBatcher` moved to `g2g-ml::batcher`, its CUDA<->wgpu e2e tests to `g2g-ml/tests/`.
- M634: `forbid(unsafe)` application posture proven: a `#![forbid(unsafe_code)]` test crate runs a full camera->display pipeline.
- M633: FreeRTOS executor proof, completing the bare/Embassy/FreeRTOS executor matrix; `libg2g_noalloc.a` linked into a plain C FreeRTOS app.
- M632: Embassy executor proof: the proof pipeline exposed as a plain future, awaited from a real Embassy task on QEMU.
- M631: audio render seam `PcmWriter`/`PcmSink` (`g2g-mcu`), the I2S/SAI-shaped write contract for interleaved S16LE samples.
- M630: camera capture seam `FrameGrabber`/`GrabberSrc` (`g2g-mcu`), the DCMI/CSI-shaped capture contract over a `StaticLendRing`.
- M629: first MCU peripheral element, `SpiDisplaySink` (ST7789/ILI9341), in a new heap-free `g2g-mcu` crate.
- M628: emulated Cortex-M execution proof: the heap-free pipeline boots and checksum-verifies on QEMU's MPS2-AN386 Cortex-M4.
- M627: build-time worst-case RAM/stack/ROM footprint report tool (`tools/footprint-report.sh`), enforced as CI budgets.
- M626: link-time panic-free proof: the heap-free pipeline archive contains zero `core::panicking` symbols.
- M625: link-time no-heap proof: a standalone `no_std` staticlib pipeline builds with no `#[global_allocator]` and no allocator symbols.
- M624: static (heap-free) element model: `StaticSource`/`StaticTransform`/`StaticSink` traits, const-arity runners, and a `Chain` combinator.
- M623: made `alloc` optional in `g2g-core`; the dynamic/build-time layer moves behind a new `alloc` feature, leaving a no-alloc data-plane default.
- M622: extended time newtypes to the PTP servo's reference-vs-master seam; a new `RefNs` types the monotonic reference distinct from absolute `TaiNs`.
- M621: grew the conformance matrix to a real interop+hardware matrix (ffmpeg-peer Oracle evidence, GPU-tagged Hardware evidence) and added the CI job publishing it.
- M620: extended the no-steady-state-allocation proof from a single stage to a multi-stage source->transform->sink pipeline.
- M619: added a second conformance oracle, the native MPEG-TS muxer (`TsMux`) validated via ffprobe.
- M618: boundary-scoped time newtypes (`TaiNs`, `RtpTs`) at the clock/PTP/RTP seam, so the compiler rejects mixing them.
- M617: made zero-copy an enforced graph-level contract via `run_graph_with_copy_policy`, checked against the M613 copy plan before frames flow.
- M616: proved the no-steady-state-allocation embedded contract on the capture path with a counting `#[global_allocator]`.
- M615: conformance matrix gains persisted interop/hardware evidence via an append-only log, so resource-owning tests can lift derived maturity.
- M614: conformance harness + derived maturity metadata: `MaturityLevel` is derived from an evidence bag, never hand-set.
- M613: copy/allocation plan (`g2g-core/src/copyplan.rs`): static analysis of a graph's per-edge memory-domain transfers, enforceable via `CopyPolicy`.
- M612: full per-format ST 2110-21 VRX validator (`VrxValidator`), a leaky-bucket receiver-buffer model replacing the burst-tolerance approximation.
- M611: reused the ST 2110-21 `Pacer` in the -22 JPEG XS sink via a shared `pace_send` helper; adds a `pacing` property.
- M610: wired ST 2110-7 seamless protection into the -20 video source via `RedundantRtpReceiver` and new `redundant*` properties.

- M609: ST 2110-21 sender pacing: `st2110pacing::Pacer` spreads a frame's RTP packets across the period (linear or gapped); `St2110VideoSink` gains a `pacing` property.
- M608: ST 2110-7 seamless protection: `st2110dup::SeamlessDedup` merges duplicate RTP streams from two paths, forwarding the first copy of each sequence. SDP gains `a=group:DUP` grouping.
- M607: `AudioFormat::PcmS24Le` (24-bit signed PCM, 3 bytes LE), the integer sibling of `PcmF32Le` for the ST 2110-30/AES67 L24 wire.
- M606: multi-section ST 2110 session SDP (`St2110Session`) describes a whole program (video+audio+ancillary) in one document instead of one SDP per stream.
- M605: JPEG XS encode/decode via Intel SVT-JPEG-XS (`SvtJpegXsEnc`/`SvtJpegXsDec`, `g2g-plugins`, `jpegxs` feature, Linux), the actual -22 codec.
- M604: adds ST 2110-22 JPEG XS over RTP (RFC 9134): sans-IO packetizer/depacketizer, st2110jxsrtp UDP sink/src, SDP jxsv support.
- M603: adds SDP auto-config for ST 2110 audio and ancillary sources via apply_sdp()/sdp(), completing self-describing streams for all three essences.
- M602: adds L24/F32 audio to ST 2110-30 (St2110AudioSink/Src), with pcm_to_samples/samples_to_pcm/wire_depth helpers for format<->wire conversion.
- M601: adds ST 2110 SDP (RFC 4566 + ST 2110-10/-20/-30/-40) generator/parser, wiring -20 video sink/src to sdp()/apply_sdp() auto-config.
- M600: adds ST 2110-20 10-bit 4:2:2 (RFC 4175) via a per-pgroup Layout seam; St2110VideoSink/Src support i422_10le.
- M599: adds ST 2110-20 uncompressed video over RTP (RFC 4175): sans-IO packetizer/depacketizer for RGBA and YCbCr-4:2:2 8-bit, plus UDP sink/src.
- M598: adds ST 2110-40 caption network elements (St2110AncSink/Src) bridging CEA-608/708 captions over RTP via CDP; shares decode core with CcExtract.
- M597: adds ST 2110-30 audio network elements (St2110AudioSink/Src) over UDP, PTS via the elected clock's media-clock timestamp.
- M596: adds ST 2110-40 ancillary data over RTP (RFC 8331): sans-IO packetizer/depacketizer for SMPTE ST 291 ANC packets (captions, timecode, AFD).
- M595: adds MediaClock (ST 2110-10) mapping RTP to PTP, and st2110audio, a sans-IO ST 2110-30 PCM packetizer/depacketizer (RFC 3190 L16/L24).
- M594: adds an in-process software PTP client (SLAVE mode): wire parser, PtpSlave state machine, and a UDP PtpClient transport.
- M593 phase C: adds PtpSystemClock, an OS-delegate PTP backend reading CLOCK_TAI/CLOCK_MONOTONIC pairs for linuxptp hosts.
- M593 phase B: adds the PtpClock type and a PtpGrandmaster election tier above LiveSource, offered only once the servo locks.
- M593 phase A: adds PtpServo, a PTP (IEEE 1588/ST 2059-2) clock servo computing offset/mean-path-delay and disciplining a DriftClock, with lock/holdover states.
- M592: adds A/V lip-sync validation: a two-arm graph test confirms video slaves to the elected audio clock, not wall time.
- M591: adds AlsaSink DAC-disciplined playout clock (AudioProvider priority) feeding a DriftClock; bounds the ALSA ring buffer; adds MonotonicClock.
- M590: adds DriftClock, a disciplined pipeline clock that fits master playout time to a reference clock by least squares for A/V sync.
- M589: adds a Linux audio-sink host smoke test driving AlsaSink/PulseSink/PipeWireSink against a real device across format/channel combos.
- M588: VulkanVideoPlayer scrubs H.265 and seeks to the nearest IRAP (IDR/CRA/BLA) random-access point, not just IDR.
- M587: H265DpbDecoder discards RASL leading pictures on mid-stream random-access tune-in at a CRA, avoiding decode against a flushed DPB.
- M586: VulkanVideoDec reorders B-frames to display order on the streaming (per-AU) NV12 path via a ReorderBuffer keyed by (sequence, POC).
- M585: adds a searchable web element reference (docs/elements.html) via new Registry::describe/describe_all introspection and a g2g-docgen binary.
- M584: scriptrouter route() may return multiple output ports to fan a buffer out; adds Frame::share() as the shared fan-out primitive.
- M583: adds scriptrouter, a Rhai-scripted 1-to-N routing demux that sends each frame to an output port chosen by script.
- M582: adds native bulk frame ops (invert/fill/apply_lut) to scriptelement for speed; fixes an EOS-forwarding bug that could deadlock a run.
- M581: scriptelement edits frame bytes in place via a zero-copy FrameBuf handle instead of a copied-in/out blob.
- M580: adds scriptelement (script-rhai feature), a raw-video transform whose per-frame process(frame) is a Rhai function.
- M579: adds Rhai graph-building scripts via a builder API (add/caps/set/link/link_leaky) sharing the M578 GraphSpec.
- M578: adds a declarative JSON/YAML graph format (nodes+edges) that builds a runnable Graph through the same registry/role/caps machinery as parse_launch.
- M577: fixes H.265 open-GOP (CRA/RASL) decode: H265DpbDecoder now flushes the DPB only when NoRaslOutputFlag is 1, not on every IRAP.
- M576: VulkanHdrSink present now uses GPU semaphores (image_available/render_finished/in_flight) instead of CPU fence waits between acquire/blit/present.
- M575: adds HDR swapchain present (hdr-present feature): VulkanHdrSink owns a raw VK_KHR_swapchain and presents via vkCmdBlitImage with HDR10/scRGB colour-space negotiation.
- M574: adds PQ/HLG HDR->SDR tone-mapping to the GPU-texture converter (BT.2390 EETF, transfer stage selected by a push constant).
- M573: adds a 10-bit YCbCr->RGBA GPU-texture path: 10-bit frames sample through a 10-bit VkSamplerYcbcrConversion into an Rgba16Float texture.
- M572: adds 10-bit AV1 hardware decode (Main profile TYPE_10, G10X6 output), reusing the M571 bit-depth machinery.
- M571: adds 10-bit HEVC (Main 10) hardware decode: session derives bit depth from the SPS and selects the Main 10 profile + two-plane 10-bit output format.
- M570: adds colour-space-aware YUV->RGB conversion driven by the stream's VUI/color_config (BT.601/709/2020, studio/full range) instead of a fixed BT.601 matrix.
- M569: H.264/H.265 decode reorders B-frames to display order via reorder_to_display_order, keyed by (sequence, POC); streaming path stays coding-order.
- M568: AV1 film grain now applies on the GPU-texture decode path via a per-slot readback + CPU grain synth + re-upload.
- M567: fixes Vulkan Video AV1 loop-restoration decode: LoopRestorationSize was mapped to the unit pixel size instead of 1+lr_unit_shift.
- M566: adds Vulkan Video AV1 film grain synthesis on the decoded NV12 (parse_av1_film_grain + apply_film_grain_nv12), ported from re_rav1d.
- M565: adds Vulkan Video AV1 alt-ref + show_existing_frame decode via a reorder-aware decode path and two new DpbCore slot-emit primitives.
- M564: adds Vulkan Video AV1 multi-tile decode: av1_tile_layout parses tile_group_obu headers into the driver's tile offset/size arrays.
- M563: adds MPEG-4 Part 2 (Visual) software decode via libavcodec, with MP4/TS demux support for mp4v/esds and elementary-stream framing.

## 0.2.0

First tagged release. Closes the 1.0 extensibility gate (`#[non_exhaustive]` vocabulary,
M561) and publishes the stability policy (`STABILITY.md`). Contains all milestone work to
date; `g2g-core`'s execution surface is de-facto frozen and treated as Tier 1.

- M562: adds zero-stall external-semaphore sync for the GPU dma-buf egress path via an exportable VK_KHR_external_semaphore_fd timeline semaphore.
- M561: marks growth-prone public vocabulary enums #[non_exhaustive] and adds wildcard match arms across ~100 call sites, the 1.0 extensibility gate.
- M560: adds NV12/planar export to WgpuToDmaBuf, a full cross-process GPU-egress example, and validates external-semaphore sync as a primitive.
- M559: adds WgpuToDmaBuf, a GPU->DMABUF export element pairing with DmaBufToWgpu for zero-copy GPU frame handoff across processes.
- M558: adds reconnection to the distributed-graph TCP/WebSocket transports: deferred connect with backoff, mid-stream reconnect, and keep-listening sources.
- M557: adds local-dmabuf, a vendor-neutral DMABUF transport (DmaBufSink/DmaBufSrc) passing dma-buf fds via SCM_RIGHTS over a Unix socket.
- M556: adds local zero-copy IPC over CUDA IPC handles (localipc, LocalCudaSink/LocalCudaSrc), including a zero_copy() mode with no receive-side copy.
- M555: adds RemoteWsTransform/WsWireTransform, a generic remote-transform primitive offloading a single graph stage over WebSocket; retires the WebRemoteDetect shim.
- M554: adds the distributed-graph primitive over WebSocket (RemoteWsSink/RemoteWsSrc, browser WsWireSink), the WebSocket sibling of the TCP transport.
- M552/M553: adds GPU-texture and pipelined-streaming test coverage for H.265/AV1 in the re_video Vulkan Video adapter, closing codec test-parity gaps.
- M551: adds a distributed-graph primitive: a no_std wire codec for PipelinePacket plus RemoteSink/RemoteSrc TCP elements to run a subgraph in another process.
- M550: adds a portability showcase proving one graph (detection + overlay) runs unchanged across MCU/RTOS/CPU/GPU/WASM targets.
- M549: adds WebRemoteDetect, a thin browser client that ships frames to a native detection server over WebSocket and reattaches returned boxes as AnalyticsMeta.
- M548: adds WebOrtDetect, real in-browser YOLOv8 detection via ONNX Runtime Web, decoded through the shared DetectionPostprocess; fixes a WebCodecsDecode dimension bug.
- M547: adds WebDetect, an in-browser detection-chain stage attaching AnalyticsMeta from a synthetic tensor decoded via DetectionPostprocess.
- M546: adds a real 2-layer CNN head (conv3x3->ReLU->conv3x3->ReLU) to the browser WebGPU inference path, zero-copy from the decoded external texture.
- M545: adds browser GPU inference: WebGpuCanvasSink runs a per-pixel nearest-centroid classifier directly over the decoded frame in a WGSL fragment shader.
- M544: adds WebCameraSrc, real webcam capture via getUserMedia/MediaStreamTrackProcessor feeding the browser egress pipeline.
- M543: fixes four browser pipeline startup bugs (caps negotiation, CapsChanged handling, canvas dimension mismatch, socket reopen) so it runs end to end.
- M542: adds browser egress: WebCodecsEncode, WebSocketSink, and PatternSrc let a wasm pipeline capture, encode, and send H.264 over WebSocket.
- M541: adds WebGpuCanvasSink, zero-copy WebGPU presentation of WebCodecsDecode's GPU-resident output via GPUExternalTexture, no CPU readback.
- M540: adds g2g-web, a deployable browser (WebAssembly) pipeline cdylib with WebSocket/WebRTC entry points, plus a runnable demo harness.
- M539: adds pipelined streaming decode to the Vulkan Video system path (decode_push/decode_flush) so the element keeps the decode queue saturated across AUs.
- M538: chains Vulkan Video texture decode to its ycbcr conversion with a GPU semaphore, removing the mid-picture CPU fence wait (~1.9x throughput).
- M537: persists the Vulkan Video NV12->RGBA compute converter (YcbcrConverter) instead of rebuilding the pipeline every picture (~369fps at 640x480).
- M536: pipelines the Vulkan Video system-memory decode path through an in-flight ring, retiring slots only when the ring wraps (~16% higher throughput).
- M535: validates the zero-copy GPU-texture decode wedge (VulkanVideoDec->WgpuSink) for all three codecs (H.264/H.265/AV1) on the RTX 3060.
- M534: adds macOS VideoToolbox HEVC (H.265) encode + decode alongside the existing H.264 path, sharing the session and NV12 packing.
- M533: adds RTMP window-acknowledgement back-pressure: RtmpSession emits Acknowledgement per window, RtmpSink blocks while throttled.
- M532: RTSP TCP-interleaved ingest via SETUP `interleaved=N-M`; `RtspServerSrc` demuxes `$`-framed RTP off the control connection and depayloads it.
- M531: adds `WgpuInference::add` (residual op) and `StackLayer::SaveSkip`/`AddSkip` for `y = f(x) + x` blocks; safetensors loader now dequantizes F16/BF16 to f32.
- M530: adds `MultiDuplexSession::reverse_channel(input)`; `WebRtcDuplexSession` routes a remote per-mid PLI/BWE event back to the send source feeding that track.
- M529: fixes `accept_and_handshake` dropping the RECORD control `TcpStream`, which closed the RTSP control connection and broke ffmpeg ingest interop; `run` now holds it alive across the receive loop.
- M528: validates `UdpSrc`'s RFC 6184 depayloader and jitter buffer against ffmpeg's RTP H.264 stream, including FU-A fragmentation of a large IDR.
- M527: validates `RtmpSrc`'s handshake, chunk reassembly and AMF0 publish flow against ffmpeg's RTMP client. Also makes `RtmpSrc::from_listener` mark the element configured.
- M526: adds AES-128/256 reverse-direction SRT interop tests against an ffmpeg listener, completing the full 6-case (direction x encryption) matrix.
- M525: fixes `SrtSink` addressing its conclusion handshake to the wrong socket id, which libsrt silently dropped; it now sends to dst 0 and learns the real id from the conclusion response. Also bounds the whole handshake with an 8s deadline.
- M524: adds `WgpuInference::batch_norm`, a general `linear_shaped`, and `stack_from_safetensors`/`StackLayer` to run a full CNN (conv-BN-ReLU-pool x2 -> global-avg-pool -> linear) GPU-resident from one weight file.
- M523: adds `g2g-core` `ReverseChannel` and `MultiInputElement::reverse_channel(input)`; `WebRtcSessionSink` routes a remote PLI/BWE event by `mid` to the source feeding that track.
- M522: fixes `SrtSrc`'s listener echoing `KMREQ` instead of `KMRSP` in its conclusion response, which libsrt rejected; `Handshake` gains an `is_response` flag to pick the right TLV.
- M521: adds `rtmphandshake` (HMAC-SHA256 genuine FMS/FP complex handshake); `RtmpPublisher`/`RtmpSession` negotiate it by default, falling back to the simple echo against a non-genuine peer.
- M520: gives `RtspServerSrc` a receive-side jitter buffer by extracting `UdpSrc`'s jitter/RTCP/depayload loop into a shared `rtprecv::receive_rtp_h264` helper; adds `with_jitter`/`with_rtcp` builders.
- M519: fixes `VulkanVideoDec::ensure_decoder` ignoring a later keyframe's changed geometry; it now rebuilds the session and `DpbCore` for the new resolution and emits a fresh `CapsChanged`.
- M517: factors `H264DpbDecoder`/`H265DpbDecoder`/`Av1DpbDecoder` onto a shared `DpbCore` (device/session/DPB pool/command recording); `VulkanVideoDec` generalizes over a codec enum so one element decodes H.264/H.265/AV1.
- M516: adds a `gpu_texture: Option<G2gGpuFrame>` field to the `re_video` fork's `DecodedFrameContent`, so GPU mode decodes an mp4 straight into a GPU-resident RGBA texture with no CPU readback in the decode path.
- M515: adds a `pub use wgpu` re-export and public `gpu::read_rgba_texture(ctx, texture)` helper, so a downstream consumer (the `re_video` fork) can name g2g's exact wgpu version and verify a shared texture.

- M514: the `re_video` fork's g2g backend pulls `avcC`/`hvcC`/`av1C` from the mp4 `stsd` box via `extract_config` and builds via `VulkanStreamDecoder::from_config`, falling back to re_video's software path when no Vulkan Video device opens. No g2g crate changes (fork + docs only).

- M513: adds `VulkanStreamDecoder::from_config` building from an out-of-band `avcC`/`hvcC`/`av1C` record and reframing length-prefixed AVCC samples to Annex-B. Fixes a bug where a 4-byte NAL length in 256..=511 sniffed as an Annex-B start code and decoded to garbage.

- M512: adds `VulkanStreamDecoder::new_gpu`/`submit_chunk_texture` returning each decoded frame as a GPU-resident RGBA `wgpu::Texture` (via the M494 ycbcr compute pass), no CPU readback in the decode path. Adds `gpu_context()` and a `WrongOutputMode` error for the mutually-exclusive CPU/GPU modes.
- M511: adds cross-thread decode-determinism tests proving H.264/H.265 Vulkan decode is bit-identical on a spawned worker vs the main thread; AV1's equivalent is `#[ignore]`d for a driver-side residual off the main thread, not a g2g bug.
- M510: `open_decode_device` now enumerates Vulkan adapters and picks a discrete GPU passing the codec's decode probe, instead of trusting `request_adapter(HighPerformance)`. Also proves the M509 PoC double-free was re_video's detached thread racing process exit, not a g2g bug.
- M509: forks `re_video` (`g2g-vulkan` feature) with `impl AsyncDecoder for G2gVulkanDecoder` delegating to `VulkanStreamDecoder`; decodes AV1 bit-exact through the real crate API. Found a teardown double-free in re_video's pooled-thread `SyncDecoderWrapper`, not present on the inline main-thread path.
- M508: adds `g2g_plugins::revideo::VulkanStreamDecoder`, wrapping the H.264/H.265/AV1 DPB decoders in re_video's chunk-at-a-time `AsyncDecoder` contract (`new`/`submit_chunk`/`reset`), returning packed I420 frames with no re_video dependency. Adds `Av1DpbDecoder::reset`/`H265DpbDecoder::reset`.
- M506c: fixes `AV1_DEFAULT_LF_REF_DELTAS` for ALTREF/ALTREF2 (was `0`, spec requires `-1`), which mis-configured in-loop deblocking for compound blocks; all AV1 frames now bit-exact vs ffmpeg.
- M506b: adds `Av1DpbDecoder` mapping parsed headers onto `StdVideoDecodeAV1PictureInfo` and managing AV1's reference model directly. Intra and first single-reference inter frame are bit-exact vs ffmpeg; compound/temporal-MV inter frames carry a small residual (fixed in M506c).
- M506a: adds `parse_av1_frame_header`, reading the full AV1 uncompressed header (tile/quant/segmentation/loop-filter/CDEF/LR/global-motion) since Vulkan Video AV1 decode needs it pre-parsed. Validated field-by-field against `ffmpeg trace_headers`.
- M507: adds a byte-budgeted eviction bound (`cache_byte_budget`, default 512 MiB) to `VulkanVideoPlayer`'s frame cache alongside the frame-count LRU, and an opt-in `set_cache_traversed` mode caching every run-up picture for cache-hit backward scrubs.
- M505: adds `open_av1_decode_device` and `VulkanVideoDevice::create_av1_session`, carrying the Std AV1 sequence header via `VkVideoDecodeAV1SessionParametersCreateInfoKHR`; the driver validates the M504 `Std*` mapping on session creation.
- M504: adds `av1_obus` (LEB128 OBU walk), `parse_av1_sequence_header`, and `to_std_av1_seq_header` mapping onto `StdVideoAV1SequenceHeader`; `av1_frame_infos` classifies each coded frame. Verified against ffmpeg `trace_headers` on a libaom fixture.
- M503: adds `H265DpbDecoder`, parsing each slice header, computing POC, and applying the reference-picture set to the DPB; decodes bit-exact vs ffmpeg. Fixes an NVIDIA driver quirk needing a 3-byte start code (not 4) for non-IDR slices.
- M502: adds `open_h265_decode_device` and `VulkanVideoDevice::create_h265_session`, carrying the Std VPS/SPS/PPS from `StdH265Params`; the driver validates the M501 mapping on session creation. Generalizes `decode_format` for both codecs.
- M501: adds `parse_h265_vps`/`sps`/`pps` and `to_std_h265_params` mapping onto `Std*` layout, including short-term RPS explicit-form conversion. Main profile 4:2:0/4:2:2/4:4:4 8-bit; unsupported features rejected at parse.
- M500: proves a foreign wgpu pipeline built on the shared decode device (`VulkanVideoPlayer::gpu_context`) can bind and sample the decoder's imported texture zero-copy in its own render pass, no decoder change needed. Adds `examples/vulkan_video_engine_embed` for a visual check.
- M499: adds a forward-continue fast path (linear playback decodes each picture once, not O(n^2)), an LRU cache bound (`cache_capacity`, default 64), and fixes multi-GOP display order (sorted by (GOP, POC), not POC globally).
- M498: adds `VulkanVideoPlayer`, a pull-based scrubber indexing keyframes/POC via `H264DpbDecoder::index_pictures` and serving `frame_at_index`/`frame_at(pts)` as a cached GPU-resident texture, decoding from the enclosing keyframe on a cache miss. Adds an interactive `examples/vulkan_video_scrubber`.
- M497: adds `examples/vulkan_video_on_screen`, presenting decoded H.264 via `WgpuSink` in a real window with zero-copy present when the decode GPU drives the display, and a cross-GPU readback fallback on hybrid/PRIME hosts. Validated live on Wayland and X11.
- M496: registers `vulkanvideodec` in `register_autoplug_candidates` tagged `produces(WgpuTexture)` + `hardware()`, so a WgpuTexture-preferring `decodebin`/`playbin` search picks it for H.264; it remains a valid NV12 fallback for a plain System search.
- M494/M495: adds `H264DpbDecoder::decode_all_to_textures`, converting each decoded DPB slot in place via the ycbcr compute pass into an RGBA texture; `VulkanVideoDec` becomes a multi-domain producer negotiating `WgpuTexture` vs system NV12 with the downstream sink.
- M493: adds `VulkanVideoDec`, the `AsyncElement` wrapper around `H264DpbDecoder`: `Caps::CompressedVideo{H264}` in, `Caps::RawVideo{Nv12}` out, DPB state carried across `process` calls. Registered as `vulkanvideodec`. Adds `examples/vulkan_video_smoke` dumping PPM frames.
- M492: adds `H264DpbDecoder` with slice-header parse, POC computation and sliding-window reference marking, decoding P frames bit-exact vs ffmpeg. Fixes a `parse_h264_pps` bug (missing `more_rbsp_data()` check) that had corrupted every prior decode to flat mid-grey.
- M491: adds `decode_idr_to_rgba_texture_gpu`, converting NV12 to RGBA via a `VkSamplerYcbcrConversion` compute pass and importing the result straight into wgpu, with no CPU round-trip. Reuses the Android `mediacodec-wgpu` ycbcr shader.
- M490: adds `VulkanVideoDevice::decode_idr_to_rgba_texture`, decoding the IDR, converting NV12 to RGBA on the CPU (BT.601 limited range), and uploading to a wgpu texture on the decode device's own queue. Adds `read_rgba_texture` for validation.
- M489: adds `VulkanVideoDevice::decode_idr_luma`, the first end-to-end Vulkan Video decode: builds the DPB/output image and bitstream buffer, and runs `vkCmdDecodeVideoKHR` for the first IDR (constants only, no slice-header parse yet).
- M488: adds `open_h264_decode_device` (a wgpu device with a `VK_QUEUE_VIDEO_DECODE_BIT_KHR` queue) and `VulkanVideoDevice::create_h264_session`, carrying the Std SPS/PPS from M487; the driver validates the mapping on session creation.
- M487: adds `parse_h264_sps`/`pps` and `to_std_sps`/`to_std_pps` mapping onto the `Std*` layout since Vulkan Video does not parse the bitstream itself. Baseline/main/high 4:2:0 8-bit; unsupported features rejected at parse.
- M486: adds the `vulkan-video` feature and `probe_decode_caps(codec)`, finding a `VK_QUEUE_VIDEO_DECODE_BIT_KHR` queue family and querying decode limits (coded-extent range, DPB slot budget, alignments) for H.264/H.265/AV1.
- M485: `parse_caps_set` now accepts GStreamer range/list caps syntax (`[1,1920]`, `{I420,NV12}`); `queue max-size-buffers=N` sets a per-edge capacity override via new `Edge.capacity`/`Graph::link_full`.
- M484: `parse_launch` now handles `#` comments and single-quoted values, gives a clearer caps-filter error, and fixes stale `gst_compat` NVENC/NVDEC mappings (`nvh264enc`/`nvh265enc` -> `nvenc`, `nvh264dec`/`nvh265dec` -> `nvdec`).
- M483: adds `run_graph_threaded`, running each arm on its own OS thread via a `GraphSpawner` (`ThreadSpawner` or `TokioThreadSpawner`) instead of cooperative multiplexing; selected via `g2g-launch --threads`, cooperative stays the default.
- M482: adds `DecodebinSelectHook` so `decodebin name=d` fan-out probes the container and auto-plugs a decoder onto each requested `video_0`/`audio_0`/`text_0` port, decoding every branch to raw frames.
- M481: adds `MultiInputElement::input_pad_index(req, ordinal)` so a gst-launch line can route to a muxer's inputs by name (`o.video`, `m.audio_0`) instead of branch order; bare `m.` refs stay positional.
- M480: adds `SourceLoop::probe_output_caps`; `FileSrc` runs the `auto` header sniff at parse time so `decodebin` picks the demuxer from real file content even when the extension lies.
- M479: adds `ByteStreamEncoding::Mp4` (whole-file, distinct from streaming `IsoBmff`) and a single-output `Mp4Demux` element registered as `qtdemux`, so a plain (non-fragmented) MP4 runs through a linear `filesrc ! decodebin`/`qtdemux` chain.
- M478: adds MP4 detection to `typefind::sniff`, a new `typefind::sniff_caps` for subtitle documents, and extension-based typing (`FileSrc::untyped`/`caps_from_extension`) so a bare `filesrc` types itself with no `bytestream-format` hint.
- M477: adds `subparse` as a launch element and `TextOverlayN` fan-in muxer for subtitle-overlay lines; the M476 demux fan-out also selects embedded subtitle tracks (`d.text_0`) for Matroska and MP4.
- M476: adds a `DemuxSelectHook` registry slot so a named demuxer fed by a file source (`matroskademux name=d  d.video_0 ! ...`) splits into elementary streams by `video_N`/`audio_N` pad name instead of erroring on fan-out.
- M475: adds `with_stream_select(StreamSelectController)` to `TsDemuxN` and `Mp4DemuxN`, matching `MkvDemuxN`, so the app can re-map demuxer ports to named stream ids mid-stream.
- M474: adds `examples/gst_equivalents.rs`, running each PORTING.md recipe both via `parse_launch` and as a hand-built typed `Graph`, asserting matching frame counts.
- M473: `parse_launch` now splices a broadcast `tee` onto a non-tee node's output when it feeds multiple branches, instead of erroring `FanOutWithoutTee` (removed). Per-branch `queue` policies are preserved.
- M472: adds `MultiInputElement::metadata()` so `g2g-inspect` can construct a fan-in muxer instance and print its properties/caps, not just the name and role.
- M471: gives fan-in muxer variants the same runtime properties as their single-input siblings: `tsmuxn` gains `pat-interval`/`pmt-interval`, `mkvmuxn` gains `streamable`, `mp4muxn` gains `fragment-duration` (needing real multi-sample fragmentation).
- M470: adds a README "Coming from GStreamer?" on-ramp and a PORTING.md equivalence cookbook backed by the M469 corpus; fixes the stale "spaces in property values fail" note.
- M469: adds `tests/gst_launch_corpus.rs`, checking a portable-lines set parses/runs/lints clean and a needs-porting set (`theoraenc`, `x265enc`) is flagged by `lint_launch`.
- M468: `g2g-launch -v` now prints each link's negotiated caps, memory domain and `LinkPolicy` (via a throwaway `negotiate_graph` copy), instead of just the topology.
- M467: `runtime::parse_launch` now tokenizes double-quoted values as one token, so whitespace and `!` inside a value are literal (`gstwrap element="x264enc bitrate=4000"`), replacing the previous whitespace-split shortcut.
- M466: adds `gstwrap`, an `AsyncElement` that hosts a real un-ported GStreamer element inside a g2g graph via `appsrc ! <element> ! appsink` (a `gstwrap_host.c` C ABI helper), the mirror of `g2g-bridge`. System-memory copy each way; gated behind a new `gstreamer` feature.
- M465: wires the GStreamer bridge shell's `generate_output` override to import a dma-buf `GstBuffer` on input (`g2g_bridge_push_dmabuf`) and wrap a dma-buf output frame back via `gst_dmabuf_allocator_alloc`, a full zero-copy round-trip.

- M464: adds `dmabuftowgpu`, importing a `DmaBuf` frame into a GPU-resident `wgpu::Buffer` via `VK_EXT_external_memory_dma_buf`, no CPU copy. Validated on an RTX 3060 by exporting and re-importing device-local GPU memory as a dma-buf fd.

- M463: adds `AppSrcFeed::push_dmabuf` and C-ABI `g2g_bridge_push_dmabuf(bridge, fd, stride, offset, pts)`, importing a dma-buf fd into the bridge with no pixel copy. Not yet auto-routed from the shell's default transform.

- M462: adds `gst_compat::scan_source` behind `g2g-inspect --gst-scan <file>`, statically scanning a GStreamer C/Python app for unportable element factories and dynamic-pipeline idioms (`pad-added`, appsrc/appsink).

- M461: `gst_compat::lint_launch` now scans every `!`-separated segment and reports all unportable elements in a line at once, instead of stopping at the first the parser trips on.
- M460: gst_compat lint points x264enc/x265enc hints at ffmpeg/nvenc/mfencode; PORTING.md refreshed and gains §5.1 mapping dynamic-pipeline idioms to g2g primitives.

- M459: glass2glass gst element gains an output-caps property, non-in-place transform, and BridgeGraph::with_output_caps, so a fragment can rescale or reformat.

- M458: adds libgstglass2glass.so, a GstBaseTransform shell wrapping BridgeGraph as the glass2glass element; fixes an appsink bug dropping frames after a caps-changing upstream transform.

- M457: adds g2g-bridge's BridgeGraph, embedding a g2g sub-graph on its own thread behind a synchronous push/pull API for a GStreamer app's chain function.

- M456: mp4mux gains fragment-duration (batches AUs into keyframe-aligned moof+mdat fragments); matroskamux gains streamable (omits Cues in live mode). flvmux streamable skipped.

- M455: h264parse/h265parse gain config-interval (re-inserts cached SPS/PPS/VPS before a keyframe); mpegtsmux gains pat-interval/pmt-interval. mp4mux faststart skipped.

- M454: exposes missing properties across many encoders, sources, sinks, and overlays so parse_launch can configure them.

- M453: new detect_overlay example draws OrtInference+DetectionPostprocess boxes back onto the frame via AnalyticsOverlay, with a still-PPM path and a live Wayland path.

- M452: a full YOLO detector runs as one negotiated graph, TensorSource->OrtInference->DetectionPostprocess->DetectSink, via run_linear_chain, producing structured AnalyticsMeta detections.
- M451: fixes OrtInference/TensorConvert/TensorPostprocess to forward CapsChanged as output, not reinterpret as input, so TensorConvert works as an interior runner node.
- M450: adds a runner-driven quantized-inference graph via run_linear_chain; folds quantize into the source as a workaround M451 later fixes.
- M449: adds from_memory_with_qnn and from_memory_with_coreml execution-provider constructors for OrtInference; target-only features, compile-checked, runtime validation pending hardware.
- M448: a real YOLO runs through OrtInference->DetectionPostprocess and detects the dog in the sample photo; model fetched on demand via gen.py.
- M447: gen_u8in.py re-quantizes MobileNetV2 to a QDQ uint8-input NNAPI form; on-device probe confirms the conv body places on the Edge TPU with correct top-1.
- M446: a real int8 MobileNetV2 classifies an image through OrtInference->TensorPostprocess::argmax, top-1 matching the CPU reference exactly; model fetched via fetch.py.
- M445: TensorConvert gains NCHW<->NHWC transpose and f32<->F16 narrowing/widening, composable with a dtype conversion in one pass; layout property added.
- M444: new on-device probe wires Camera2Src->quantize->OrtInference through the Edge TPU end to end, validated live on a Pixel 10a with a synthetic-frame fallback.
- M443: OrtInference accepts uint8/int8 tensor input directly (via with_tensor_input/infer_tensor_int), so a quantized model runs without an f32 boundary conversion.
- M442: gen_qconv.py retypes the model input to uint8 and drops the boundary QuantizeLinear, so the whole conv graph places on the Edge TPU with zero CPU nodes.
- M441: new TensorConvert element (g2g-plugins) quantizes/dequantizes an f32 tensor to int8/uint8 and back (scale + zero-point affine), no_std-safe, registered as tensorconvert.
- M440: a committed int8 QDQ Conv->ReLU fixture proves the Edge TPU actually executes a quantized conv, confirmed on a Pixel via ORT profiling and DarwiNN logcat.
- M439: adds NNAPI and XNNPACK execution-provider constructors for OrtInference, Android-target only, validated linking and running byte-exact on a Pixel.
- M438: HlsSrc starts near the live edge (~3 target durations back) instead of the oldest segment; with_full_replay() opts back into full-DVR playback from the front.
- M437: Mp4DemuxN demuxes a fragmented file progressively, parsing and emitting each moof+mdat as it arrives instead of buffering to Eos; a non-fragmented file still parses whole at Eos.
- M436: hls_playbin reads #closed-captions=/#cc= and overlays in-SEI captions for muxed-TS, fMP4, and separate-audio HLS variants, winning over an auto-selected subtitle rendition.
- M435: new Cc708Enc builds DTVCC window commands (DefineWindow, SetPenLocation, DisplayWindows) into service blocks/packets; CcInsert::cea708(service) selects 708 encoding alongside the existing 608 path.
- M434: CcInsert warns once when cues never reach a video AU; new cc_author example authors a subtitle file into a captioned MPEG-TS.
- M433: new SubtitleSrc reads a .srt/.vtt/.ssa/.ttml file and emits it as a Caps::Text{format} stream, sniffing format from extension or a format= property; registered as subtitlesrc.
- M432: new CcInsert element writes a GA94 caption SEI (via cea::build_cc_sei) into each H.264/H.265 access unit from a timed Text{Utf8} cue stream, using an internal Cc608Enc for pop-on/erase sequencing.
- M431: new Cc608Enc builds the pop-on CEA-608 command sequence (RCL/PAC/EOC/EDM) from pushed cues and queues cc_data byte pairs with control doubling and odd parity, drained one pair per frame.
- M430: file-container playbin hooks overlay in-SEI captions via a #closed-captions= URI fragment, teeing video into a CcExtract branch; overrides an auto-selected subtitle track.
- M429: new CcExtract element decodes CEA-608/708 SEI captions from a compressed video stream into timed Caps::Text{Utf8} cues, run in parallel with the decoder via a tee.
- M428: new Cea708 decodes the windowed DTVCC caption state machine from cc_type 2/3 triples into cues, with service filtering and bounds-checked parsing.
- M427: rebuilds Cea608 around a 15x32 grid, adding channel selection (CC1-4), pop-on/roll-up/paint-on modes, mid-row styling, and extended character sets, with placement derived from the grid.
- M426: new cea module extracts SEI cc_data triples from H.264/H.265 (extract_cc_data), and Cea608 decodes the field-1 CC1 pop-on path into subparse::Cue with bounds-checked parsing.
- M425: H265Parse gains a reframing() mode splitting HEVC into access-unit-aligned buffers; playbin auto-plugs opusdec for muxed Opus audio.
- M424: plain playbin A/V fan-outs (MKV/TS/MP4/HLS) now route audio through audioconvert/audioresample via new build_av_fanout instead of feeding the sink raw stream format.
- M423: Caps::Audio.channels gains an ANY_CHANNELS wildcard (intersect/is_fixed/fixate handle it); AudioConvert handles general N->M round-robin downmix/upmix, not just mono/stereo.

- M422: new FfmpegAudioDec decodes AAC via libavcodec to interleaved PcmS16Le; playbin wires decode->audioconvert->audioresample; HLS keeps a muxed AAC default rendition.
- M421: H264Parse gains a reframing() mode splitting PES buffers into access units, auto-spliced before decoders; fixes corrupt MPEG-TS/HLS playback. g2g-launch's tokio runtime now enables IO.
- M420: new build_hls_separate_subtitle_overlay joins a video source, a separate audio rendition, and a SUBTITLES rendition into one graph.
- M419: HlsSrc gains a text mode (with_text); new build_hls_subtitle_overlay joins a muxed A/V source with a separate WebVTT rendition source into the overlay's text pad via SubParse.
- M418: variant_streams surfaces SUBTITLES-group renditions; new pick_rendition selects by language; hls_playbin reads #audio-lang=/#subtitle-lang= hints.
- M417: MkvCodec maps S_TEXT/ASS and S_TEXT/WEBVTT to Subtitle(Ssa)/Subtitle(WebVtt); the demuxer de-frames each block to plain UTF-8 cue text.
- M416: fmp4::parse_text_entry recognizes wvtt and stpp sample entries alongside tx3g, de-framing to Text{Utf8}/Text{Ttml} for the existing mp4_playbin overlay.
- M415: mkv_playbin routes an embedded subtitle track through TextOverlayN, the Matroska sibling of M412; the overlay-assembly subgraph is factored into shared wire_subtitle_overlay.
- M414: ffmpegdec/ffmpegvaapidec now build the decoder in the chosen output format (NV12 or I420) instead of always I420, fixing a CapsMismatch on a strict-NV12 sink.
- M413: MkvCodec gains Subtitle(TextFormat); S_TEXT/UTF8 tracks forward as Caps::Text{Utf8} with BlockDuration-derived timing; kept out of the A/V fan-out.
- M412: mp4_playbin routes video through TextOverlayN fed by a tx3g subtitle track when both are present; falls back to the plain M392 fan-out otherwise.
- M411: fmp4::parse_all_tracks reads a tx3g timed-text track into TrackKind::Text, de-framing to Caps::Text{Utf8} with per-cue PTS/duration; kept out of forwardable_streams.
- M410: parse_webvtt reads STYLE ::cue/::cue(#id) color/background-color rules and resolves them onto each cue's CueSettings; both bitmap and TrueType overlay paths use the new fields.
- M409: new truetype-overlay feature gives TextOverlay a fontdue backend with a fallback face chain, rendering CJK/accented text; fontdue only rasterizes glyf outlines, not CFF.
- M408: resolve_forward_output forwards an element's single producible output caps with no downstream snapshot, fixing a decode->overlay CapsMismatch; new subtitle_player example.
- M407: new WritingMode on CueSettings, parsed from vertical:rl/lr; plumbed through SubParse/TextOverlayN, bitmap overlay still renders it horizontally.
- M406: new TextCueMeta carries a cue's CueSettings behind the metadata feature; SubParse attaches it and TextOverlayN reads it, so WebVTT/SSA placement survives.
- M405: SRT/WebVTT/SSA parsing in SubParse emits each cue as its block terminates instead of buffering to Eos; handles chunk-split multi-byte chars. TTML stays batch.
- M404: new MultiInputElement::output_follows_input lets the CSP solver derive a muxer's output caps from one of its input pads; TextOverlayN::new() becomes argument-free.
- M403: new TextOverlayN overlays a streamed Text{Utf8} cue pad onto a video pad via MultiInputElement, PTS-ordered merge, pairing with SubParse.
- M402: new subparse::parse_ttml parses W3C Timed Text <p> paragraphs (clock/offset times, entity decode, markup strip); SubParse and TextOverlay::from_ttml gain Text{Ttml} support.
- M401: new subparse::parse_ssa reads [Events] Dialogue lines by Format column order into timed UTF-8 cues; SubParse gains Text{Ssa}, TextOverlay::from_ssa handles .ass/.ssa.
- M400: adds Caps::Text/TextFormat as a first-class caps kind; new SubParse converts a Text{Srt}/Text{WebVtt} stream to timed Text{Utf8} cues, batch-parsed at Eos.
- M399: new runtime::ElementProbe/ElementLatency times every DataFrame process() call and samples input-link fill; RunStats::report() prints a measured p50/p99 + fill table per element.
- M398: fmp4::parse_all_tracks reads encv/enca cbcs sample entries; Mp4DemuxN::with_cenc_key decrypts each traf's senc subsample map before de-framing, failing loud without a decryptor.
- M397: hls_playbin builds two independent HlsSrc->TsDemuxN->decode->sink chains, merged via Graph::merge, when a variant binds a separate AUDIO-group rendition.
- M396: hls_playbin picks Mp4DemuxN for an fMP4 (#EXT-X-MAP) variant via new build_hls_fmp4_fanout, otherwise stays on the muxed-TS path; fans out as VOD since Mp4DemuxN batches on EOS.
- M395: hls parser reads #EXT-X-MEDIA renditions and group bindings; new hls_playbin hook probes a hls:// master and fans out a muxed-TS variant via HlsSrc->TsDemuxN->{decode->sink}.
- M394: Mp4DemuxN re-frames demuxed AAC access units to ADTS from the track's esds AudioSpecificConfig, so a decoder can start without out-of-band config.
- M393: new fmp4::parse_progressive_multi demuxes a classic moov+mdat multi-track file by track_ID; Mp4DemuxN picks it when the file has no moof.
- M392: new mp4_playbin hook probes a fragmented MP4's moov and fans out FileSrc->Mp4DemuxN->{decode->sink}, declining a container whose moov is outside the probed prefix.
- M391: new multi-output Mp4DemuxN demuxes a fragmented MP4 into per-track elementary streams, de-framing video AVCC->Annex-B and passing audio through, with runtime CapsChanged refinement.
- M390: new fmp4::parse_all_tracks/parse_fragments_multi parse every moov/trak into TrackHeaders and route moof+mdat fragments by track_ID, the read-side groundwork for Mp4DemuxN.
- M389: `playbin uri=*.ts` auto-fans-out via new `ts_playbin` hook (MPEG-TS, alongside `mkv_playbin`); HLS reuses it via `TsDemuxN`.
- M388: adds multi-output MPEG-TS demuxer `TsDemuxN`, routing PES units to ports by codec and announcing a `StreamCollection`.
- M387: adds `gapless_playbin` builder: one call wires a playlist into `GaplessSrc` + auto-plugged decode to a sink.
- M386: `TsDemux`/`Mp4Src` now announce their streams via `BusMessage::StreamCollection`, extending M376 past Matroska.
- M385: adds `AvOffset` transform, shifting a stream's PTS/DTS by a signed offset (ns) to re-align A/V branches.
- M384: adds instant URI switch on `GaplessSrc` via `GaplessController::switch_now`, flushing and preempting the current item.
- M383: adds gapless playback: `GaplessController` + `GaplessSrc` concatenate a playlist with rebased PTS/DTS and no flush.
- M382: `playbin uri=X` in `parse_launch` auto-fans-out an MKV file via a new `Registry` `PlaybinHook` (`mkv_playbin`).
- M381: adds `MkvDemuxN::with_stream_select`, letting the app remap which stream each output port carries at runtime.
- M380: multi-output demux ports declare per-port caps (`port_output_caps`); the graph solver negotiates each branch's decoder.
- M379: adds `Registry::build_playbin_graph`, assembling `source -> demux -> {decode -> sink}` per selected stream.
- M378: adds multi-output Matroska demuxer `MkvDemuxN`, routing each track's access units to its own output port.
- M377: adds `StreamSelectController` + `MkvDemux::with_stream_select` for app-driven stream selection, confirmed via `StreamsSelected`.
- M376: adds stream discovery: `StreamCollection`/`Stream` types and `BusMessage::StreamCollection`; `MkvDemux` announces every track.
- M375: the Matroska muxer now writes a `Cues` index at EOS, closing the write side of the M373 seek round-trip.
- M374: `MkvDemux` seeks via a `SeekHead`-located `Cues` prefetch when the index itself isn't parsed yet.
- M373: `MkvDemux` seeks via a parsed `Cues` index, byte-seeking straight to the target Cluster instead of re-scanning.
- M372: adds throughput-driven ABR to `DashSrc` (`with_abr()`), reusing the shared `abr::BandwidthEstimator`.
- M371: adds throughput-driven ABR to `HlsSrc` (`with_abr()`) via a new EWMA `abr::BandwidthEstimator`.
- M370: adds DASH `SegmentBase` (sidx-indexed single-file CMAF) support, parsing `sidx` for byte-range subsegments.
- M369: adds DASH `SegmentList` byte-range addressing, generalizing `Representation` into a `SegmentSource` enum.
- M368: adds HLS `#EXT-X-BYTERANGE` support, fetching only the addressed sub-range via a new `fetch::get_range_bytes`.
- M367: `HlsSrc`/`DashSrc` gain `with_seek`, resolving a TIME seek to the containing media segment and re-emitting init.
- M362-M366: byte-stream demuxers (`Fmp4Demux`, `TsDemux`, `MkvDemux`, `FlvDemux`, `OggDemux`) gain seek via a shared `DemuxSeek` helper driving the upstream byte source.

- M361: `FileSrc` gains `with_seek`, a byte-offset seek that flushes and repositions the file read.

- M360: adds re-preroll after a flushing seek issued while paused, via `StateController::request_repreroll()`.

- M359: `Mp4Src` loops a clip gaplessly on a `SeekFlags::SEGMENT` seek; the idle park is now wakeful, not polling.

- M358: adds `SeekFlags::SEGMENT` playback/looping via a segment-done back-channel on `SeekController` plus `shutdown()`.

- M357: `g2g-pyapi` `Pipeline::wait` now surfaces the specific `G2gError` (or panic message) instead of one opaque failure.

- M356: `g2g.MetaSink` (embedded Python) becomes a plain `Sync` `pyclass` over a `Mutex`, safe to call from any thread.

- M355: caps the adaptive-streaming HTTP body read (`fetch::get_bytes`/`get_text`) to bound memory against a hostile server.

- M354: adds domain-converter auto-plug (`auto_plug_domain_converters`), splicing a converter onto an edge with no shared memory domain.

- M353: adds `CudaUpload` (System NV12 -> CUDA), the host-to-device converter feeding `NvEnc` from a CPU-side stream.

- M352: `NvDec` becomes multi-domain, advertising `{Cuda, System}` output and resolving via the M351 negotiation.

- M351: adds two-sided allocation-domain negotiation: `DomainSet` lets producer/consumer each advertise multiple acceptable domains, and the tee join picks the best common one instead of failing loud.
- M350: fixation for diamonds becomes a bounded backtracking search over arc-consistency-narrowed domains, fixing greedy per-edge fixation picking a jointly-inconsistent solution.
- M349: validates mid-stream `ElementSlot` hot-swap inside a running graph under load (previously only unit-tested in isolation).
- M348: adds `run_muxer_sink_dynamic`, merging runtime-added inputs' output into a trailing sink for a `muxer ! filesink` shape.
- M347: adds `GraphTemplate`, wrapping a graph-builder closure so a fresh element set can be instantiated per run (replay, retry, A/B).
- M346: adds `FanOutPolicy::AllowBranchDrop`, letting a tee drop just the branch that rejects a mid-stream `CapsChanged` instead of failing the whole run.
- M345: adds a `debug_assert!` guard on `DerivedCoupled` verifying its `passthrough` field mask matches what the `derive` closure actually passes through.
- M344: mid-stream β allocation re-cascade now crosses a muxer: a `CapsChanged` on one pad re-derives and re-cascades only that pad's branch.
- M343: fixes tee allocation join to intersect params (mismatched domains fail loud with `AllocationConflict`); muxers can now state a per-pad allocation demand via `propose_allocation_for_input`.
- M342: `videoconvert` now converts the full high-bit-depth/4:2:2/4:4:4 matrix via a general planar hub (`convert_via_hub`), not just the fast 8-bit pairs.
- M341: `videoscale`/`videocrop`/`videoflip` negotiate and process the full high-bit-depth/4:2:2/4:4:4 planar family via a shared generic per-plane path.
- M340: adds 10/12-bit AV1 encode to `Av1Enc` (rav1e `Context<u16>`), completing the high-bit-depth round trip end to end.
- M339: AV1 decoders (`Dav1dDec`/`Rav1dDec`) emit 4:2:2/4:4:4 and 10/12-bit; `Av1Enc` gains 8-bit 4:2:2/4:4:4 encode.
- M338: adds high-bit-depth and 4:2:2/4:4:4 raw-video `RawVideoFormat` variants (I420p10/12, I422*, I444*) as caps groundwork.
- M337: adds pure-Rust AV1 decode via `re_rav1d` (`Rav1dDec`, `rav1d` feature), the Rust-only counterpart of `Dav1dDec`.
- M336: adds AV1 decode via libdav1d (`Dav1dDec`, `dav1d` feature), `CompressedVideo{Av1}` -> `RawVideo{I420}`.
- M335: adds `CapabilityDescriptor` (memory domain + hardware + rank) for context-aware auto-plug element selection.
- M334: adds FlexFEC (RFC 8627) forward error correction, a wide-mask FEC on a dedicated SSRC covering up to 109 packets per repair.
- M333: adds SRT live-mode congestion control (`LiveCc`), pacing egress to a fixed or input-tracking bandwidth via `SrtSink::with_max_bandwidth`.
- M332: adds SRT mid-stream key rotation (`with_key_rotation`) using the even/odd `KK` slots so in-flight packets keep decrypting across a rekey.
- M331: adds AES-256 support to the SRT stream cipher (`with_aes256()`), alongside the existing AES-128, negotiated via the KM `KLen`.
- M330: adds interleaved (column) ULPFEC, recovering a burst of consecutive losses that single-level FEC cannot.
- M329: adds RTCP sender reports to `UdpSink` (`with_rtcp_sender_reports`), pairing NTP time with RTP timestamp and packet/octet counts.
- M328: adds SRT TSBPD receiver timing (`set_tsbpd`), holding packets to a fixed buffering delay for steady output.
- M327: `g2g-pyapi` now builds a portable abi3 wheel (py>=3.11) with type stubs, plus a new CI `bindings` job.
- M326: adds a redistributable `g2g-pyapi` wheel (maturin) plus in-tree C and Python example programs.
- M325: `g2g-pyapi` `AppSink.pull()`/`try_pull()` now return a zero-copy `FrameView` instead of copying into `bytes`.
- M324: adds progressive (non-fragmented) MP4 demux to `Mp4Src`, alongside the existing fMP4 fragment path.
- M323: runs a pure-g2g file -> hosted-YOLO -> overlay -> display pipeline via `pyelement`; fixes 5 real bugs in the file-decode path.
- M322: hosts the real gst-python-ml `objectdetector` under `GSTML_BACKEND=g2g`, running ONNX YOLO inference on frames through PyO3.
- M321: `g2g-python` forwards declared element properties (model-name, device, etc.) to the hosted Python instance via `setattr`.
- M320: adds fan-in request pads (`run_aggregator_dynamic`'s `DynamicFaninHandle::add_input`), attaching a source to a running aggregator.
- M319: adds dynamic broadcast tee (`run_source_tee_dynamic`), sharing every frame zero-copy to every attached branch.
- M318: probes zero-copy libcamera -> GPU dma-buf import on real hardware; finds it not viable on a USB camera + discrete GPU.
- M317: adds `LibCameraSrc` image controls (brightness/contrast/saturation) and camera selection by id substring.
- M316: adds `LibCameraSrc` exposure/gain controls (`with_exposure`/`with_gain`), the real lever for frame rate in low light.
- M315: adds `libcamera-wgpu` feature chaining `LibCameraSrc -> VideoConvert(NV12) -> WgpuPreprocess` into a GPU f32 NCHW RGB tensor.
- M314: `LibCameraSrc` gains MJPEG capture (`with_mjpeg`/`format=mjpeg`), emitting `CompressedVideo{Mjpeg}` via a new `OutKind` enum and `format` property.
- M313: `LibCameraSrc` pins requested fps on the camera via `FrameDurationLimits`, instead of only stamping PTS.
- M312: adds `LibCameraSrc` (`libcamera` feature, Linux), an NV12/YUYV capture source over the libcamera stack, registered as `libcamerasrc` with camera/width/height/framerate properties.
- M311: adds `OnvifSrc` (`onvif` feature): WS-Discovery + SOAP stream-URI resolution, delegating RTP/decode to `RtspSrc`; `RtspSrc` gains `with_credentials`.
- M310: adds runtime dynamic fan-out branches via `run_source_router_dynamic` / `DynamicFanoutHandle::add_branch`, built on a new no-spawn `DynamicJoin` primitive.
- M308: adds `Camera2Src` (`camera2` feature): NDK Camera2 capture to tight NV12, registered as `camera2src`.
- M307: adds `AAudioSink`/`AAudioSrc` (`aaudio` feature) via `ndk::audio`, registered as `aaudiosink`/`aaudiosrc`.
- M306: adds `MediaCodecEnc` (`mediacodec` feature): NV12 in, Annex-B H.264/H.265 out, registered as `mediacodecenc`/`mediacodecench265`.
- M305: presents the decoded wgpu texture through a `wgpu::Surface` over an Android `ANativeWindow`, closing the decode->GPU->display loop on-GPU.
- M304 (pipelining + negotiation): `YcbcrToRgba` pipelines conversion via a `RING_DEPTH` slot ring instead of blocking per frame, and caps negotiation now advertises both NV12 and RGBA for GPU-output mode.
- M304 (decode -> preprocess on GPU): `WgpuPreprocess` consumes the RGBA `WgpuTexture` from `MediaCodecDec`'s GPU-output mode via a new `TEX_SHADER_RGBA` compute path, closing the decode->preprocess loop on-GPU.
- M304 (complete): `MediaCodecDec::with_gpu_output()` keeps decoded frames on-GPU end to end via a reusable `YcbcrToRgba` converter, emitting `MemoryDomain::WgpuTexture` through a new `WgpuRgbaTexture` keep-alive.
- M304 (ycbcr conversion): `ahb_to_rgba_readback` converts the opaque AHardwareBuffer to RGBA in raw Vulkan via `VkSamplerYcbcrConversion` + a compute shader, since wgpu can't express the immutable sampler.
- M304 (first step): adds the `mediacodec_wgpu` bridge module + `create_android_interop_device` / `ahb_format_info`, and a capture hook on `MediaCodecDec` to probe a real decoded buffer's format.
- M303: adds H.265/HEVC to `MediaCodecDec` (registered `mediacodecdech265`), with codec-specific data packing VPS+SPS+PPS into `csd-0`.
- M302: `MediaCodecDec` reworks output onto an `AImageReader` Surface (vendor decoders only deliver gralloc buffers), packing `YUV_420_888` planes to NV12; registered as `mediacodecdec`.
- M301: adds a `linux-full` cargo feature bundling all Linux-desktop elements, plus `cargo xtask install-launch` to auto-detect host deps and install `g2g-launch` with the supported feature set.
- M300: adds VP8/VP9 video to A/V `mp4mux` (`Mp4MuxN`) via `vp09`/`vp08` sample entries + `vpcC` boxes; VP parsers moved to shared `fmp4mux`.
- M299: adds runner-level PTS-ordered fan-in: `MultiInputElement::input_pts_ordered()` opts into `muxer_arm_pts`, delivering frames via a runner-owned `InputAggregator` in global PTS order.
- M298: adds Opus audio to A/V `mp4mux` (`Mp4MuxN`) via an `Opus` sample entry + RFC 8316 `dOps` box.
- M297: adds VP8/VP9 video + Opus audio to A/V `matroskamux` (`MkvMuxN`), producing WebM with raw VP frames and a synthesised `OpusHead` `CodecPrivate`.
- M296: adds A/V `flvmux` (`FlvMuxN`): H.264+AAC fan-in muxer emitting FLV AVC/AAC sequence headers plus interleaved media tags by PTS.
- M295: removes the `Mp4Sink` convenience element; `mp4sink.rs` renamed `fmp4mux.rs`, keeping the muxer box-writer reused by `mp4mux`/`mp4muxn`/`mkvmuxn`.
- M294: adds A/V `matroskamux` (`MkvMuxN`): H.264/H.265 + AAC multi-track muxer, access units interleaved by PTS into shared Clusters.
- M293: adds A/V `mp4mux` (`Mp4MuxN`): H.264/H.265 + AAC fragmented-MP4 muxer with one `trak` per stream, interleaved by PTS.
- M292: adds `avenc_aac` (`aacenc`), a libavcodec AAC-LC encoder: PCM in, ADTS-framed AAC out.
- M291: adds `mp4mux`: H.264/H.265 Annex-B in, ISO-BMFF (`ftyp`+`moov` then `moof`+`mdat` per AU) out; extracted `Fmp4Muxer` shared by `Mp4Sink`/`Mp4Mux`.
- M290: `VideoRate::auto()` (new default) takes its target framerate from negotiated output caps via a `DerivedCoupled` constraint, instead of a fixed 30fps default.
- M289: fixes `x264enc` (`FfmpegH264Enc`) failing to open by allocating the context with `Context::new_with_codec` instead of generic defaults.
- M288: fixes stacked auto-converters (`videoconvert ! videoconvert`) mislabeling output; converters now forward the arg downstream and track `last_caps` instead of overwriting their input.
- M287: adds `RunStats::report()`: frame counts, drop rate, declared latency window, elected clock, negotiated allocation; `g2g-launch` prints it at end.
- M286: adds a `runner` criterion bench (bounded per-edge channel throughput) plus a `bench.yml` CI job that fails on >50% mean regression vs base.
- M285: adds `output_memory` to `AsyncElement`/`SourceLoop`; `negotiate_graph` reports per-edge memory domain so `g2g-launch --dot` bolds GPU/zero-copy links.
- M284: adds a standalone `g2g-bench` crate with `caps` and `convert` criterion benches, plus `cargo xtask bench`.
- M283: adds `xtask ffi-probe <header> <struct> [--field f]...`, generating a C probe for struct size/offsets and a ready-to-paste size assert.
- M282: adds `negotiate_graph` (caps solve without running the pipeline); `g2g-launch --dot` renders fixated caps per edge, falling back to topology-only on failure.
- M281: adds an `xtask` dev-command crate (`cargo xtask <cmd>`) with `ci`, `test --here`, `size`, and `wasm` subcommands.
- M280: `solve_graph` narrates DAG negotiation under a `caps` log category (setup + per-edge caps, or a failure explanation), enabled via `G2G_CAPS_TRACE`/`G2G_DEBUG=caps`.
- M279: adds `Graph::to_dot`/`ValidatedGraph::to_dot` (role-coded Graphviz DOT dump with caps/memory/policy annotations), wired into `g2g-launch --dot`.
- M278: rewires `examples/bevy-g2g-stream` to render on g2g's interop wgpu device and encode via native `NvEnc` through `WgpuToCuda`, with no GPU->CPU read-back.
- M277: `NvEnc` reuses a single output-bitstream buffer across frames instead of per-frame alloc, and supports runtime bitrate retarget via `nvEncReconfigureEncoder`.
- M276: adds `ElementDesc::output_memory` memory-feature metadata; auto-plug biases ties toward a chain matching a requested memory domain (e.g. `nvdec` for `Cuda`).
- M275: `WgpuToCuda` becomes a pipeline `AsyncElement` with a `LinearBufferPool` reuse pool, replacing per-frame `cuMemAlloc`/`cuMemFree`.
- M274: registers the ffmpeg H.264 encoder as `ffmpegenc`/`x264enc`, plus a software-first `avenc_h264` alias.
- M273: adds HEVC (H.265) support to native `NvEnc`/`NvDec` via a `codec` field/property and codec-inferred NVCUVID setup.

- M272: registers `NvEnc`/`NvDec` as `nvenc`/`nvdec` with GStreamer-canonical aliases; `NvDec` registered last as an auto-plug candidate to avoid hijacking CPU pipelines.

- M271: adds `WgpuToCuda` (`cuda-wgpu` feature), a zero-copy wgpu->CUDA bridge, plus RGBA input for `NvEnc`, for a no-PCIe-download GPU-render encode path.

- M270: adds `NvDec` (`nvdec` feature): native NVDEC H.264 decode via NVCUVID parser/decoder, emitting NV12 in CUDA device memory.

- M269: adds `NvEnc` (`nvenc` feature): native NVENC H.264 encode ingesting a CUDA NV12 surface in place via hand-rolled `nvEncodeAPI` FFI.

- M267: adds `examples/bevy-g2g-stream`: headless Bevy render joined to g2g via `GpuContext::from_wgpu`, read back and encoded through `FfmpegH264Enc(NVENC)` to file or WHIP.

- M268: fixes the Cortex-M build of `g2g-core` (switches `clock.rs` to `portable_atomic::AtomicU64`) and adds a `g2g-size` footprint-measurement harness (~3.2KB `.text`).

- M266: adds `FfmpegH264Enc` (`ffmpeg` feature, Linux): H.264 encoder via `ffmpeg-next` with `Nvenc`/`Software` backends, in-band SPS/PPS, PLI-forced IDR.

- M265: adds `relu`/`sigmoid` activations and `maxpool2d`/`avgpool2d` pooling as GPU compute passes in `WgpuInference`, with a weightless 3-entry bind-group path.

- M264: runs a pipeline as independently spawned tasks on a real `embassy-executor` via a new `Sync` `SharedPacketChannel`, instead of one joined future.

- M263: adds `GpuContext::from_wgpu(instance, adapter, device, queue)`, wrapping an embedder's existing wgpu device so GPU elements produce textures directly usable in its render graph.

- M262: adds a dependency-free `g2g-ml::safetensors` reader/writer and `WgpuInference::conv2d_from_safetensors` to import trained weights at runtime.

- M261: adds GPU-resident 2D convolution to `WgpuInference` (`conv2d`), sharing the linear op's device-adopt/dispatch/read-back machinery via a new `CONV_SHADER`.

- M260: adds `StaticLendRing`, a no-alloc zero-copy DMA capture ring with per-slot lease-based backpressure, proving a heap-free capture path end to end.

- M259: `DerivedOutput` re-derives on mid-stream input change via `caps::project_passthrough_derived`; also fixes `discover_passthrough` unsoundness on multi-valued closures.
- M258: mid-stream backward-feasibility snapshot now couples through a `DerivedOutput`'s discovered passthrough mask via `couple_passthrough_derived`, instead of returning `None`.
- M257: adds `caps::discover_passthrough` + `solver::derived_backward`, narrowing a `DerivedOutput`'s input field-by-field instead of only dropping input alternatives.
- M256: adds `PoolStage`, a passthrough transform that rebuilds its `BufferPool` on the mid-stream β allocation re-cascade.
- M255: adds `CudaKmsSink` (`cuda-kms` feature): CUDA-GL display on DRM/KMS via GBM + page-flips, sharing NV12 render state with `CudaGlSink` via a new `glnv12` module.
- M254: adds `CudaWgpuPool`, recycling `CudaToWgpu`'s exportable image/CUDA-import/texture instead of allocating per frame; ~2.6x faster bridge step at 1080p.
- M253: adds a `cudagl_vs_wayland` A/B present-latency benchmark; device-resident `CudaGlSink` is 10.7x faster than `WaylandSink` at 1080p.
- M252: `CudaGlSink` compiles and validates on-display on the RTX 3060; NV12 CUDA->GL interop, presents 60 frames at ~8ms p50 latency.
- M251: CUDA<->wgpu keep-on-GPU zero-copy chain (`NvdecCuda`->`CudaToWgpu`->`WgpuPreprocess`->`WgpuInference`) validated on RTX 3060, matches CPU reference with no PCIe download.
- M250: tee broadcast is zero-copy via `MemoryDomain::share`/`make_shareable` and new `SystemSliceInner::Shared`/`SharedPooled`, with copy-on-write on mutation.
- M249: bidirectional WebRTC on one PeerConnection via `MultiDuplexSession`/`DuplexInbound` and `run_duplex_session`; new `WebRtcDuplexSession` element.
- M248: multi-track A/V WebRTC session validated against mediamtx; `WebRtcSessionSink`/`WebRtcWhepSessionSrc` publish/subscribe H.264+Opus on one connection.
- M247: WebRTC WHIP/WHEP validated against mediamtx; fixed `WebRtcWhepSrc`/`WebRtcWhepSessionSrc` caps fixation (`Dim::Any`/`Rate::Any` -> `Range`).
- M246: multi-track WebRTC ingress via new `MultiOutputSource` trait + `run_fanout_session` runner; `WebRtcWhepSessionSrc` demuxes H.264 + Opus by `Mid`.
- M245: multi-track WebRTC egress via new `run_fanin_session` runner + `MultiInputElement`; `WebRtcSessionSink` carries H.264 video and Opus audio over one WHIP session.
- M244: WebRTC adaptive bitrate via `PushOutcome::Bitrate`/`take_bitrate`; `WebRtcSink` uses str0m BWE, `Av1Enc` retargets rav1e bitrate with 20% hysteresis.
- M243: WebRTC keyframe-request (PLI) via `Reconfigure::ForceKeyframe`/`take_reconfigure`; `WebRtcSink` relays remote PLI upstream, `WebRtcWhepSrc` requests keyframes on join.
- M242: WebRTC TURN relay client (`turn.rs`, RFC 5766/8656) for `WebRtcSink`/`WebRtcWhepSrc`; `WebRtcWhepSrc` also gains Opus ingest.
- M241: WebRTC ICE STUN candidate gathering (`with_stun_server`) on `WebRtcSink`/`WebRtcWhepSrc` for NAT traversal.
- M240b: g2g<->g2g WHIP->WHEP loopback smoke test (`webrtc_whip_to_whep_loopback`).
- M240: native WebRTC ingest (`WebRtcWhepSrc`, `webrtc` feature), the receive-side inverse of `WebRtcSink`; video-only via str0m.
- M239: `WebRtcSink` gains Opus audio track selection; adds `whep-player.html` and a WHIP smoke test.
- M238: native WebRTC egress (`WebRtcSink`, `webrtc` feature) publishes H.264 to a WHIP server over str0m (ICE/DTLS/SRTP).
- M237: ffmpeg VAAPI hwaccel decode (`FfmpegVideoDec` `Backend::Vaapi`); hardware-validated on AMD Rembrandt 680M, registered as `ffmpegvaapidec`.
- M236: Python bindings (`g2g-pyapi`, PyO3): `g2g.Pipeline`/`AppSrc`/`AppSink` drive whole pipelines from Python.
- M235: `appsink` pull mode + zero-copy held samples via `g2g_appsink_pull`/`g2g_appsink_try_pull` and `G2gSample`.
- M234: zero-copy `appsrc` lend via `SystemSlice::from_foreign` and `g2g_appsrc_push_lend`; mutating consumers copy-on-write.
- M233: `appsrc`/`appsink` elements + C API (`g2g_appsrc_new`/`push`/`end_of_stream`/`free`, `g2g_appsink_set_callback`); v1 copies bytes.
- M232: C ABI (`g2g-capi`, cdylib/staticlib + `g2g.h`): `g2g_pipeline_launch`/`bus_poll`/`wait`/`free` over the launch DSL.
- refactor: shared encoder frame-emit loop (`encoder_base::emit_packets`) and shared `pixel::is_yuv420`/`frame_byte_size` helpers.
- M231: macOS VideoToolbox H.264 encode (`VtEncode`, `vtencode` feature), NV12 -> Annex-B via `VTCompressionSession`.
- M230: multi-client RTSP server (`rtspserversink`), per-client handshake and RTP session, broadcasts to all connected players.
- M229: SRT encryption (`srtsink`/`srtsrc` `with_passphrase`): AES-128-CTR, PBKDF2-HMAC-SHA1 KEK, RFC 3394 key wrap.
- M228: RTSP server source (`rtspserversrc`) accepts a publisher (ANNOUNCE/SETUP/RECORD) and depayloads RTP H.264.
- M227: field-level bidirectional caps coupling (`DerivedCoupled` + passthrough mask); resolves the `scale_then_convert` limit.
- M226: per-frame keyframe flag + trick-mode KEY_UNIT playback (seek depth)
- M225: RTP forward error correction (ULPFEC, RFC 5109)
- M224: SRT transport (`srtsink` / `srtsrc`) - reliable low-latency contribution.
- M223: RTSP server (`rtspserversink`) - host an RTSP endpoint.
- M222: RFC 4588 RTP retransmission (RTX)
- M221: RTMP egress (`rtmpsink`) - the publish side of RTMP.
- M220 (Stage 1): CUDA->wgpu zero-copy bridge (`CudaToWgpu`) - GPU keep-on-GPU pillar complete.
- M220 (Stage 0): CUDA<->wgpu keep-on-GPU correctness scaffold.
- M219: Android platform track begins -- NDK MediaCodec H.264 decode (`MediaCodecDec`)
- M218: macOS platform track begins -- VideoToolbox H.264 decode (`VtDecode`)
- M217: input-side GPU surface-import for `WgpuPreprocess`.
- M216: GPU-resident tensor inference consumer (`WgpuInference`)
- M215: GPU-resident tensor output for `WgpuPreprocess`.
- M214: zero-copy GPU fan-out validated on a real GPU.
- M213: zero-copy GPU frame fan-out.
- M212: reverse playback at the sink.
- M211: non-flushing (accumulating) seek.
- M210: demux node in `run_graph` + `gst-launch` fan-out wiring.
- M209: flattening bins + ghost pads.
- M208: `gst-launch` fan-in for the multi-stream TS muxer.
- M207: multi-stream MPEG-TS muxing (A+V into one TS)
- M206: bus breadth (`StreamStart`, `Info`)
- M205: content-based demultiplexer (multi-output fan-out)
- M204: PTS-ordered muxer fan-in.
- M203: application query system (position + duration)
- M202: `tracing` bridge for the logging facade.
- M201: dynamic plugin loading via cargo (`dlopen` a `cdylib`)
- M200: GStreamer porting story (guide + infra)
- M199: `InputAggregator`, a shared per-input collector for muxers.
- M198 (skeleton): host gst-python-ml elements as first-class g2g elements.
- M197 (coverage): branching decode pipelines.
- M196: `uridecodebin` / `playbin` in gst-launch lines.
- M195: reflect `bytestream-format` into decodebin's auto-plug input.
- M194: container-demux auto-plug.
- M193: `decodebin` in gst-launch lines (auto-plug a decode chain)
- M192: gst-canonical-name element aliases.
- M191: `g2g-launch` CLI flag parity with gst-launch.
- M190: `queue` in gst-launch lines (maps to per-edge LinkPolicy)
- M189: mid-stream re-cascade re-resolves caps-driven transform output.
- M188: forward-resolve walk (stacked auto transforms)
- M187: audio sample-rate "any" + caps-driven audioresample.
- M186: caps-driven videoconvert (format from the solve)
- M185: caps-driven transforms (videoscale takes its target from the solve)
- M184: format-less / partial geometry caps.
- M183: align videocrop / videobox property model with GStreamer.
- M182: harmonize the gst-launch DSL vocabulary with GStreamer.
- M180: strided `TensorView` substrate + zero-copy `VideoFlip`.
- M179: element-granular logging framework (`GST_DEBUG` analog) + instance names.
- M178: rich `gst-inspect` introspection (element metadata + detailed properties)
- M177: Opus audio encode + decode (`OpusEnc` / `OpusDec`, `opus` feature)
- M176: presentation base time anchored at the `Playing` transition.
- M175: relay QoS through a transform (multi-element pipelines shed at the source)
- M174: upstream QoS propagation, a source sheds load when its sink falls behind.
- M173: QoS late-drop in `WaylandSink`.
- M172: PTS pacing in the DAG runner, `run_graph` delivers `ClockSync`.
- M171: subtitle overlay (`textoverlay`) with SRT and WebVTT.
- M170: `g2g-launch` / `g2g-inspect` command-line binaries.
- M169: clock-synchronised presentation, frames present at their PTS.
- M168: Linux audio sinks and capture via alsa/pulse/pipewire, plus mfvideosrc.
- M167: RTMP ingest via `RtmpSrc` and a sans-IO RTMP session.
- M166: DASH live dynamic MPD reload.
- M165: DASH SegmentTimeline + $Time$ addressing.
- M164: fMP4 cbcs Common Encryption decryption in Fmp4Demux.
- M163: HLS SAMPLE-AES key auto-wiring, `HlsSrc` to `SampleAesDecrypt`.
- M162: HLS SAMPLE-AES sample decryptor (TS H.264 + AAC)
- M161: HLS AES-128 segment decryption (EXT-X-KEY)
- M160: DASH (MPD parser + DashSrc, SegmentTemplate)
- M159: fMP4 / CMAF over HLS (EXT-X-MAP wiring)
- M158: Fmp4Demux (fragmented-MP4 / CMAF byte-stream demux)
- M157: live HLS playlist reload.
- M156: HLS playlist parser + HlsSrc (adaptive streaming, VOD)
- M155: HttpSrc (HTTP(S) byte-stream source)
- M154: I420 in/out for the MJPEG codecs.
- M153: MjpegEnc (Motion-JPEG encode, pure Rust)
- M152: MjpegDec (Motion-JPEG decode, pure Rust)
- M151: VpxEnc (VP8 / VP9 encode via libvpx FFI)
- M150: Av1Enc (pure-Rust AV1 software encode)
- M149: accurate seek, segment clipping at the sink.
- M148: Mp4Src seek-aware for scrub / edit repositioning.
- M147: mp4sink writes udta/ilst tags.
- M146: compositor configurable background.
- M145: matroskamux Cluster batching.
- M144: matroskademux DefaultDuration frame timing.
- M143: matroskademux unknown-size Clusters for live WebM.
- M142: flvmux writes onMetaData.
- M141: matroskamux writes Tags.
- M140: mp4src udta/ilst tags.
- M139: matroskademux Tags + Segment Title.
- M138: flvdemux onMetaData tags (AMF0)
- M137: tag system for stream metadata on the bus.
- M136: av1parse (AV1 sequence-header parser)
- M135: vp9parse (VP9 uncompressed-header parser)
- M134: vp8parse (VP8 keyframe parser)
- M133: opusparse (Opus TOC parser)
- M132: V4l2Src + CudaGlSink native caps_constraint.
- M131: UdpSrc + RtspSrc native caps_constraint.
- M130: audiomixer (summing fan-in muxer)
- M129: videobox (borders / letterbox)
- M128: audiopanorama (stereo pan)
- M127: alpha (alpha control / chroma key)
- M126: volume (audio gain)
- M125: AudioTestSrc waveform coverage.
- M124: videobalance (brightness / contrast / saturation)
- M123: VideoTestSrc pattern coverage.
- M122: gst-launch muxer fan-in.
- M121: fix double-EOS forward in demux/mux/overlay transforms.
- M120: FLV muxer (`flvmux`)
- M119: FLV demuxer (`flvdemux`)
- M118: gst-launch branching (`tee` / named pads)
- M117: gst-launch caps-filter syntax (Caps text grammar)
- M116: Ogg / Opus demuxer (`oggdemux`)
- M115: Matroska / WebM muxer (`matroskamux`)
- M114: MPEG-TS muxer (`mpegtsmux`)
- M113: Matroska block lacing (Xiph / EBML / fixed)
- M112: filesrc byte-stream caps + content typefind.
- M111: multi-codec ffmpeg video decoder (VP8 / VP9 / AV1 / H.265)
- M110: Matroska / WebM demuxer (`matroskademux`)
- M109: TsDemux audio (AAC) + H.265 stream selection.
- M108: MPEG-TS demuxer + `Caps::ByteStream`.
- M107: property coverage + `default_registry` for out-of-the-box gst-launch use.
- M106: `gst-launch` text pipeline parser.
- M105: registry build-by-name + `gst-inspect` dump.
- M104: runtime property system.
- M103: `WgpuSink` GPU presentation sink.
- M102: Vello GPU analytics overlay + `MemoryDomain::WgpuTexture`.
- M101: analytics overlay element (CPU)
- M100: analytics metadata through fan-out (Arc/COW)
- M98-M99: per-frame metadata system and detection post-processing.
- M97: compositor per-pad scaling.
- M96: RTCP feedback loop and NACK-based retransmission.
- M94: RTP receive-side jitter buffer for raw RTP ingest.
- M93: `Compositor`, a software RGBA8 video mixer.
- M92: `uridecodebin` URI front door to the autoplug registry.
- M91: `UdpSrc` UDP/RTP H.264 ingress source.
- M90: `V4l2Src` Linux V4L2 capture source.
- M89: `RawVideoFormat::Yuyv` packed 4:2:2 + videoconvert unpacking.
- M88: reserve the `FrameMeta` extension point on `Frame`.
- M87: `Buffering` bus messages from link occupancy.
- M86: leaky `LinkPolicy` queue with drop observability.
- M85: QoS bus messages + late-frame dropping in `SyncSink`.
- M84: `AudioResample` audio transform.
- M83c: source registry + `playbin`-style assembly + VAAPI decoder templates.
- M83b: caps-aware factories + `decodebin` splice + decoder templates.
- M83a: auto-plug search + element registry for `decodebin`.
- M82: end-to-end flush seek via `SeekController` + seek-aware source.
- M81: runner emits opening SEGMENT + error-priority fix.
- M80: `PipelinePacket::Segment` carrier.
- M79: seek + segment model with running-time / stream-time math.
- M78: state machine + preroll over the DAG runner.
- M77: preroll + live/non-live state changes.
- M76: pipeline state machine (NULL/READY/PAUSED/PLAYING).
- M75: `AacParse` ADTS header parser.
- M74: `run_linear_chain` as thin builder + topology-derived rejection policy.
- M73: legacy-bridge support in `solve_graph` + `run_muxer_sink` thin builder.
- M72: lifetime-generic graph runner for borrowed graphs.
- M71: DAG runner stat folds + muxer MX-1/MX-2 in `run_graph`.
- M70: DAG runner mid-stream re-solve + beta allocation re-cascade.
- M69: DAG runner fan-in muxer nodes in `run_graph`.
- M68: `H265Parse` HEVC SPS parser.
- M67: DAG runner `run_graph`.
- M66: `VideoFlip` software flip / rotate.
- M65: DAG runner muxer fan-in via `NodeConstraint`.
- M64: DAG runner `solve_graph` topological CSP.
- M63: DAG runner `Graph` builder + validation.
- M62: `VideoCrop` software rectangular crop.
- M61: native end-to-end ML pipeline test.
- M59: `OrtInference` tensor-input mode.
- M58: `WebCodecsDecode` GPU-resident output.
- M57: `WebGPUExternalTexture` memory domain + `WebGPUKeepAlive`.
- M56: `VideoRate` software temporal resampler.
- M55: `VideoScale` software spatial resampler.
- M54: `FfmpegH264Dec` accepts YUV444P source, chroma downsampled to 4:2:0.
- M53: CUDA execution provider for `OrtInference`.
- M52: `H264Parse` AVCC framing + VUI framerate.
- M51: pure-Rust Burn inference backend, `BurnInference`.
- M50: inline GPU tensor preprocessing, `WgpuPreprocess`.
- M47: UDP egress sink, `UdpSink`.
- M46: sans-IO H.264 RTP packetizer, `RtpH264Packetizer`.
- M45: embassy-sync zero-alloc packet link, `PacketChannel`.
- M44: Cortex-M readiness, `portable-atomic` for the metrics histogram.
- M43: Embedded/Embassy foundation, `StaticBufferPool` + `EmbassyClock`.
- M42: WebRTC data-channel ingest, `WebRtcSrc`.
- M41: in-browser presentation, `CanvasSink`.
- M40: WebCodecs decode, `WebCodecsDecode`.
- M39: Browser/Wasm foundation, `WasmClock` + `WebSocketSrc`.
- M38: WASAPI loopback capture in `WasapiSrc`.
- M37: AAC audio in fMP4 container, `Mp4AudioSink` / `Mp4AudioSrc`.
- M36: `MfAacDecode` AAC audio decoder.
- M35: `MfAacEncode` AAC audio encoder.
- M34: `AudioConvert` PCM converter.
- M33: async-MFT support in `MfEncode` for hardware encoders.
- M32: `WasapiSrc` WASAPI capture source.
- M31: HEVC in fMP4 container, `Mp4Sink` / `Mp4Src`.
- M30: HEVC support in the MF encode/decode elements.
- M29: `WasapiSink` WASAPI render sink.
- M28: `Mp4Src` fragmented-MP4 demuxer source.
- M27: `TensorPostprocess` classification head.
- M26: DirectML execution provider for `OrtInference`.
- M25: first audio elements, `AudioTestSrc` / `WavSink`.
- M24: `Mp4Sink` fragmented-MP4 muxer sink.
- M23: `VideoConvert` software raw-format converter.
- M22: `TensorBatcher` bootstraps `g2g-enterprise`; per-input Eos contract.
- M21: first `g2g-ml` element, `OrtInference` (ONNX Runtime).
- M20: file I/O elements, `FileSink` / `FileSrc`.
- M19: `MfEncode` Windows H.264 encode element.
- M18 item 4 follow-up: dyn interior elements contribute clock + latency.
- M18 item 4 follow-up: caps-alpha mid-stream re-solve over downstream subgraph.
- M18 item 4 follow-up: beta allocation re-cascade over N hops.
- M18 item 7 (complete): bus wiring across every runner.
- M18 item 4: arbitrary-length linear runner, `run_linear_chain`.
- M18 item 7: structured negotiation failures on the bus.
- M18 item 1 (Session E): beta allocation re-cascade, single hop.
- M16 step 5: migrate the display sinks to native `caps_constraint`.
- M16 step 6 audit: CapsFilter + ACCEPT_CAPS confirmed fully wired.
- M12: allocation query runs before `configure_pipeline`.
- M18 item 6: pad templates for the Windows decode/display elements.
- W1: allocation-query handshake for the D3D11 path.
- W1 (Phase 4): `D3D11Sink` present sink.
- W1 (Phase 3): `MfDecode` zero-copy D3D11 texture output.
- W1 (Phase 2): `MfDecode` DXVA / D3D11 hardware decode.
- W1 (Phase 1): Direct3D 11 memory domain foundation.
- M13: `MfDecode` NV12 stride handling.
- C3 (Phase 3, step 3): allocation-query handshake for the CUDA path.
- C3 (Phase 3, step 2b): `CudaGlSink` (first draft, owed first compile)
- C3 (Phase 3, step 2a): CUDA-GL interop foundation.
- C3 (Phase 3, step 1): `CudaDownload` device->host bring-up element.
- C3 (Phase 2): NVDEC CUDA hwframe output (`Backend::NvdecCuda`)
- C3 (Phase 1): CUDA memory domain foundation.
- LatencyProfile knob on runners.
- RtspSrc: stash post-SETUP session, skip duplicate connect.
- M17: split `VideoFormat` into codec vs. raw pixel layout.
- M18 item 5: async `SourceLoop::intercept_caps`.
- caps-nego: drop per-frame `Frame.caps`.
- NVDEC backend low-latency defaults + `wayland_smoke` knobs.
- NVDEC backend for `FfmpegH264Dec` (NVIDIA hardware H.264 decode)
- M18: GStreamer parity push, item-by-item.
- M16: Caps negotiation redesign (CSP framing)
- M12: Live-source surface (latency + allocation + clock election)
- M15: RTSP reconnect + long-running stability soak.
- M14: Wayland display sink (Linux, NV12, desktop-dev convenience)
- M14: KMS/DRM display sink (Linux, NV12)
- M13: End-to-end RTSP → ffmpeg decode (Linux software path)
- M13: Windows hardware decode (Media Foundation)
- M11: Application control surface.
- M10: True muxer fan-in.
- M9: Dynamic fan-out / fan-in.
- M8: Caps negotiation + dynamic element swap.

## M0-M5 (prior)
- M0/M1: Cargo workspace scaffold and minimal `no_std + alloc` pipeline runtime.
- M2: async `OutputSink`, identity transform, 3-element runner.
- M3: `AsyncClock` + `WallClock` + `SyncSink` for PTS-paced presentation.
- M4: Arc-recycled `BufferPool` with async `acquire`; DMABUF close-on-drop fix.
- M5: `RtspSrc` element wrapping `retina`.
