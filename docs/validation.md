# Testing and host validation

Run these commands from a checkout of the repository.

## Running smoke tests

These recipes run in a clone. Tests that require a live RTSP feed, a display,
or specific hardware are often marked `#[ignore]`. Run them explicitly:

```sh
cargo test -p g2g-plugins \
  --features "<comma-separated feature list>" \
  --test <test_name> -- --ignored --nocapture
```

### A standing RTSP feed

A loopback setup uses [mediamtx](https://github.com/bluenviron/mediamtx) as
the relay and `ffmpeg` as the publisher. The quickest relay is the docker
image on the host network, which listens on 8554/tcp:

```sh
docker run --rm -it --network=host bluenviron/mediamtx
```

Where host networking is unavailable (Windows, macOS), map the port and pin
RTSP to TCP, since UDP needs the real source address and docker's network
stack rewrites it:

```sh
docker run --rm -it -e MTX_RTSPTRANSPORTS=tcp -p 8554:8554 bluenviron/mediamtx
```

A native `mediamtx` binary from the
[releases page](https://github.com/bluenviron/mediamtx/releases) works the
same with no arguments. In a second terminal, push a synthetic H.264 feed
into it:

```sh
ffmpeg -re -f lavfi -i testsrc=size=1280x720:rate=30 \
       -c:v libx264 -pix_fmt yuv420p -preset ultrafast -tune zerolatency -g 30 \
       -f rtsp -rtsp_transport tcp rtsp://localhost:8554/pattern
```

Any RTSP feed works, including a public demo stream or an IP camera on the
LAN.

The multi-track tests need audio in the same stream, so add an AAC track:

```sh
ffmpeg -re -f lavfi -i testsrc=size=1280x720:rate=30 -f lavfi -i sine=frequency=440 \
       -c:v libx264 -pix_fmt yuv420p -preset ultrafast -tune zerolatency -g 30 \
       -c:a aac -ar 48000 -ac 1 \
       -f rtsp -rtsp_transport tcp rtsp://localhost:8554/avpattern
```

```sh
G2G_RTSP_AV_TEST_URL=rtsp://localhost:8554/avpattern \
  cargo test -p g2g-plugins --features "rtsp ffmpeg" \
  --test m1122_rtsp_audio_track -- --ignored --nocapture
```

### Software decode + Wayland

```sh
G2G_RTSP_TEST_URL=rtsp://localhost:8554/pattern \
  cargo test -p g2g-plugins \
  --features "rtsp ffmpeg wayland-sink" \
  --test wayland_smoke -- --ignored --nocapture
```

A window titled "glass2glass" shows the feed.

### Splicing an element into the running pipeline

```sh
cd examples/g2g-mutate-demo && cargo run --release
```

The RTSP feed plays in a window while a `videoflip` is spliced onto the
decoded-video edge every few seconds, held, and removed again. The stream
keeps running with no gap and no restart, and removing the flip first drains
the frames it still holds, so none is lost or reordered. `cargo run --release
-- tee` runs the structural variant: the decoder feeds a `tee` with a window
on each branch, and the splice lands on one branch, named by the sink at its
far end (`insert_before`), while the sibling window plays on untouched.

The calls it makes are covered in
[Changing a running pipeline](pipeline-control.md#changing-a-running-pipeline). The demo is a
standalone crate outside the workspace because it needs the `rtsp` + `ffmpeg` +
`wayland-sink` feature set. `G2G_RTSP_URL` picks the feed, `G2G_DEMO_SECONDS`
bounds the run, ctrl-c ends it.

### NVIDIA NVDEC (system memory) + Wayland

```sh
G2G_DECODER=nvdec \
G2G_RTSP_TEST_URL=rtsp://localhost:8554/pattern \
G2G_TARGET_FRAMES=300 \
  cargo test -p g2g-plugins \
  --features "rtsp ffmpeg wayland-sink" \
  --test wayland_smoke -- --ignored --nocapture
```

`G2G_TARGET_FRAMES >= 300` amortizes cuvid startup (libnvcuvid load, CUDA
context, surface pool) so the p50 / p95 latency numbers mean something.
Compare against `G2G_DECODER=software` on the same feed.

### NVIDIA NVDEC → CUDA → CUDA-GL zero-copy display

Run on a Wayland session with an NVIDIA adapter and an FFmpeg build with
CUVID support. The smoke test takes an Annex B H.264 file.

```sh
G2G_H264_FIXTURE=/path/to/clip.h264 \
  cargo test -p g2g-plugins \
  --features "ffmpeg cuda-gl" \
  --test cudagl_smoke -- --ignored --nocapture
```

On a machine with multiple GPUs, make sure the EGL context opens on the
NVIDIA adapter. [Fixture creation and GPU selection](../g2g-plugins/tests/cudagl_smoke.rs)

### KMS scanout (no compositor)

Drop to a tty, stop the display manager, then:

```sh
G2G_RTSP_TEST_URL=rtsp://localhost:8554/pattern \
  cargo test -p g2g-plugins \
  --features "rtsp ffmpeg kms-sink" \
  --test kms_smoke -- --ignored --nocapture
```

### ML inference

```sh
# ORT with the CUDA execution provider (silently falls back to CPU):
cargo test -p g2g-ml --features cuda --test ort_inference -- --nocapture

# ORT with MIGraphX on an AMD GPU, fed wgpupreprocess's GPU tensor. On Fedora 45:
#   sudo dnf swap onnxruntime onnxruntime-migraphx
#   sudo dnf install onnxruntime-devel
# ONNX Runtime 1.26 fails every MIGraphX model load without a cache directory.
mkdir -p ~/.cache/g2g-migraphx
ORT_LIB_LOCATION=/usr/lib64 ORT_PREFER_DYNAMIC_LINK=1 \
  ORT_MIGRAPHX_MODEL_CACHE_PATH=~/.cache/g2g-migraphx \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json \
  cargo test -p g2g-ml --features ort-hip-wgpu --test ort_wgpu_tensor

# ortinfer reading hipconvertscale's output in place. The CUDA provider needs
# cuDNN 9 for CUDA 13 on the library path (e.g. the nvidia-cudnn-cu13 wheel).
LD_LIBRARY_PATH=<dir with libcudnn.so.9> \
  cargo test -p g2g-ml --features ort-hip,cuda,launch,g2g-plugins/nvdec --test m2106_hip_ortinfer
ORT_LIB_LOCATION=/usr/lib64 ORT_PREFER_DYNAMIC_LINK=1 \
  ORT_MIGRAPHX_MODEL_CACHE_PATH=~/.cache/g2g-migraphx \
  cargo test -p g2g-ml --features ort-hip,migraphx,launch --test m2106_hip_ortinfer

# videotensorpreproc cropping a wgpu texture or HIP memory on the GPU, checked
# against its CPU crop, and orttensorinfer reading the crops in place.
cargo test -p g2g-ml --features analytics,ort-cuda-wgpu --test videotensorpreproc_gpu
LD_LIBRARY_PATH=<dir with libcudnn.so.9> \
  cargo test -p g2g-ml --features analytics,ort-hip,cuda --test videotensorpreproc_gpu

# Windows ML on Windows 11 24H2. Unpack the Microsoft.Windows.AI.MachineLearning
# NuGet package and copy its runtimes\win-x64\native DLLs next to the test
# executables. The catalog downloads each provider the host lists on first use.
cargo test -p g2g-ml --features ort,directml,winml --test ort_inference --test ort_execution_providers --no-run
cp <package>/runtimes/win-x64/native/*.dll "$CARGO_TARGET_DIR/debug/deps/"
cargo test -p g2g-ml --features ort,directml,winml --test ort_inference --test ort_execution_providers -- --nocapture
# winmlcg needs the 2.9.42-experimental package's DLLs and the Microsoft.Direct3D.D3D12
# 1.620.1 package's build/native/bin/x64/D3D12Core.dll in a D3D12 folder beside the exe
cargo run -p g2g-ml --example ml_launch --features ml-launch,ort-winml-wgpu -- \
  'filesrc location=g2g-plugins/tests/fixtures/h264_320x180.h264 ! h264parse ! d3d12h264dec
    ! wgpupreprocess
    ! ortinfer model=identity.onnx tensor-input=true execution-provider=winmlcg
    ! filesink location=tensors.bin'
# wgpupreprocess's D3D12 tensor and d3d12videodec's textures read by TensorRT-RTX,
# with the same DLLs copied first:
cargo test -p g2g-ml --features ort,ort-winml-wgpu --test ort_wgpu_tensor --test m2734_d3d12_decode_ortinfer
# the same chain as a launch line, with the DLLs next to ml_launch.exe and an
# identity model of shape [1, 3, 180, 320]; it writes ten 691200-byte tensors
cargo run -p g2g-ml --example ml_launch --features ml-launch,ort-winml-wgpu -- \
  'filesrc location=g2g-plugins/tests/fixtures/h264_320x180.h264 ! h264parse ! d3d12h264dec
    ! wgpupreprocess gpu-output=true
    ! ortinfer model=identity.onnx tensor-input=true execution-provider=nvtensorrtrtx
    ! filesink location=tensors.bin'
# scaled on the GPU for a model of shape [1, 3, 640, 640]; it writes ten
# 4915200-byte tensors
cargo run -p g2g-ml --example ml_launch --features ml-launch,ort-winml-wgpu -- \
  'filesrc location=g2g-plugins/tests/fixtures/h264_320x180.h264 ! h264parse ! d3d12h264dec
    ! wgpucolorconvert ! video/x-raw,width=640,height=640
    ! wgpupreprocess gpu-output=true
    ! ortinfer model=identity640.onnx tensor-input=true execution-provider=nvtensorrtrtx
    ! filesink location=tensors.bin'

# Pure-Rust Burn over wgpu (any Vulkan/Metal/DX12 adapter):
cargo test -p g2g-ml --features burn --test burn_inference -- --nocapture

# An ONNX topology imported into that element by build-time codegen. Standalone
# (workspace-excluded): keeps burn's codegen tree out of the workspace lockfile.
cd examples/g2g-onnx-import && cargo test
```

### UDP egress (loopback, no network)

```sh
cargo test -p g2g-plugins --features udp-egress --test m47_udp_egress -- --nocapture
```

Binds a UDP receiver on localhost, drives the H.264 RTP packetizer, and
asserts the datagrams parse back byte-exactly, with sequence numbers, marker
bit, and FU-A reassembly correct.

### UDP ingress + resilience (loopback, no network)

```sh
cargo test -p g2g-plugins --features "udp-ingress udp-egress" --test udp_loopback -- --nocapture
```

End-to-end over localhost: depayload round-trip, the jitter buffer reordering
out-of-order packets, and NACK-driven recovery. A lossy relay drops chosen
sequences, the receiver NACKs, the sender retransmits, and every access unit
arrives in order.

### Benchmarks against GStreamer

`tools/latency-bench-e2e.sh` measures receive latency on both stacks with the
same code over the same span. A g2g publisher burns the current
`CLOCK_MONOTONIC` into each frame's luma plane (`timestampburn`) before the
encoder and serves it over RTSP. A g2g consumer and a `gst-launch-1.0`
consumer each decode to raw I420 and pipe it into `g2g-latency-reader`, which
subtracts the burned value from its own clock and prints n / p50 / p95 / p99 /
max. No display server is involved. `DECODER=software|nvdec` picks the decode
path, `PARSE=0` drops `h264parse` from both lines, and
`NETEM="delay 20ms loss 1%"` reruns everything inside an unprivileged network
namespace with that qdisc on `lo`. The older `tools/latency-bench.sh` covers
arrival to present, which the two stacks cannot report over one span.

`timestampburn` takes I420, NV12, Y42B, Y444, A420, GRAY8, YUY2 and UYVY, and on
Linux it writes into a dma-buf frame in place, so a camera to encoder path stays
zero-copy. `g2g-latency-reader --format` reads the same formats, I420 by default.

### Command round trip over QUIC

`g2g-control-latency` measures how long a command takes to show up in the
video it controls. The operator sends its `CLOCK_MONOTONIC` reading over the
`remotewt` data channel every 100 ms. The robot burns the latest reading it
received into each frame with `timestampburn` before encoding. The operator
decodes the strip and records its own clock minus the stamp, once per stamp.
Both readings come from the operator's clock, so the two sides can run on
different machines. The span includes the wait for the robot's next frame, but
not camera exposure or anything the robot does with the command.

```sh
cargo build --release -p g2g-plugins --features latency-bench,webtransport,ffmpeg \
  --bin g2g-control-latency
g2g-control-latency robot --listen 0.0.0.0:4433 --passphrase SECRET       # prints --cert-hash
g2g-control-latency operator --connect quic://ROBOT:4433 --cert-hash HASH --passphrase SECRET
```

The passphrase is 10 to 79 characters, and the robot needs one to listen beyond
loopback.

`--source`, `--prepare` and `--encode` on the robot and `--decode` on the
operator take launch text. The defaults are `videotestsrc` at 1280x720 and 60
fps, `ffmpegenc` software x264 and `ffmpegdec`. `--video-mode` picks the
`remotewtsink` video mode. With the `nvenc` feature,
`--encode "videoconvert ! video/x-raw,format=NV12 ! cudaupload ! nvenc"` encodes
on an NVIDIA GPU. Over loopback on an RTX 3060 laptop, the p50 round trip is
23 ms with x264 and 14 ms with `nvenc`, both decoded with `ffmpegdec`. Between
that laptop on Wi-Fi and a wired desktop, with x264 and a 4 ms ping, it is 19 to
42 ms depending on the direction and the video mode.

The operator skips the first 5 stamps it reads back, since they arrive while
the decoder opens. `--warmup N` changes that count. On the robot,
`--max-bitrate BPS` turns on bitrate adaptation, `--min-bitrate BPS` sets its floor, and `--congestion-control`
sets the QUIC congestion controller. `G2G_DEBUG=remotewt:debug` logs each new
bitrate target. `--sensor-interval-ms N` on the robot sends a clock reading over
the sensor channel and the data channel every N ms, and the operator prints how
old the readings are on arrival. Those ages subtract the robot's clock from the
operator's, so run both sides on one machine. `--command-channel newest-wins` on
the operator sends the commands over the operator command channel instead of the
data channel. To test a slow link without root, run both sides in a user
network namespace with `lo` shaped by netem:

```sh
unshare -rn bash -c '
  ip link set lo up
  tc qdisc add dev lo root netem rate 2mbit delay 5ms limit 200
  g2g-control-latency robot --listen 127.0.0.1:4433 --max-bitrate 4000000 \
    --congestion-control low-latency > robot.log 2>&1 &
  sleep 1
  g2g-control-latency operator --connect quic://127.0.0.1:4433 \
    --cert-hash $(grep -o "cert-hash [0-9a-f]*" robot.log | cut -d" " -f2)'
```

Adaptation needs `low-latency` (BBR). The default CUBIC controller fills the
netem queue without losing packets, so the round trip grows to seconds.

### ROS 2 over zenoh

CI checks the rmw_zenoh layouts against captured bytes, not against a running
ROS 2. To run the elements against ROS 2 Jazzy, install it with pixi from
robostack (about 500 MB):

```toml
# pixi.toml
[workspace]
name = "ros2-zenoh"
channels = ["robostack-jazzy", "conda-forge"]
platforms = ["linux-64"]

[dependencies]
ros-jazzy-rmw-zenoh-cpp = "*"
ros-jazzy-ros2topic = "*"
ros-jazzy-ros2cli = "*"
ros-jazzy-geometry-msgs = "*"
```

```sh
pixi install
pixi run bash -c '$CONDA_PREFIX/lib/rmw_zenoh_cpp/rmw_zenohd' &
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
HASH=RIHS01_9c45bf16fe0983d80e3cfe750d6835843d265a9a6c46bd2e609fcddde6fb8d2a
ROS="ros2-type=geometry_msgs/msg/Twist ros2-type-hash=$HASH mode=client connect=tcp/127.0.0.1:7447"

# ROS 2 to g2g: three 52-byte CDR messages land in the file
pixi run ros2 topic pub -r 5 /cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.5}}' &
g2g-launch zenohsrc key-expr=/cmd_vel $ROS num-buffers=3 ! filesink location=twist.bin

# g2g to ROS 2: bridge a plain zenoh key onto /cmd_vel, then read it with no type given
g2g-launch zenohsrc key-expr=robot/twist mode=client connect=tcp/127.0.0.1:7447 \
  ! zenohsink key-expr=/cmd_vel $ROS &
pixi run ros2 topic list -t
pixi run ros2 topic echo --once /cmd_vel
```

Something must publish CDR Twist payloads on `robot/twist` for the second half,
for example the Python `eclipse-zenoh` package.

`tools/throughput-bench.sh` races the two offline on a cached ffmpeg fixture:
1800 frames of 1080p H.264 decoded to I420 with libavcodec on both sides,
reporting wall, CPU seconds, peak RSS, and fps from `/usr/bin/time -v`.

## Android on-device testing

The Android elements (`mediacodec` decode/encode, `mediacodec-wgpu` zero-copy
decode to GPU, `aaudio` audio, `camera2` capture) are cross-compiled in CI and
validated on a real device. Each has an on-device probe and a smoke script
that builds that test binary, pushes it to `/data/local/tmp` with `adb`, runs
it, and checks the libtest summary.

**Prerequisites:**

- `adb` on `PATH` with a phone attached and USB debugging authorised
  (`adb devices` lists it as `device`).
- `cargo-ndk` (`cargo install cargo-ndk`).
- The rustup target: `rustup target add aarch64-linux-android`.
- The Android NDK, with `ANDROID_NDK_HOME` pointing at it, e.g.
  `export ANDROID_NDK_HOME=$HOME/android-ndk-r27c`.

**Run a probe:**

```sh
export ANDROID_NDK_HOME=$HOME/android-ndk-r27c

tools/android-mediacodec-smoke.sh        # decode  (H.264 + HEVC -> NV12)
tools/android-mediacodec-enc-smoke.sh    # encode  (NV12 -> Annex-B H.264)
tools/android-aaudio-smoke.sh            # audio   (render; mic capture best-effort)
tools/android-camera2-smoke.sh           # camera  (caps + FFI; capture best-effort)
tools/android-surface-present-smoke.sh   # decode -> GPU -> present (headless ImageReader window)
tools/android-apk-present-smoke.sh       # decode -> GPU -> on-screen present (NativeActivity APK)
tools/android-nnapi-smoke.sh             # ML inference (NNAPI + XNNPACK ORT EPs)
tools/android-nnapi-conv-smoke.sh        # ML on the Edge TPU (int8 conv, NNAPI placement + DarwiNN logcat)
tools/android-camera-tpu-smoke.sh        # live camera -> quantize -> Edge TPU inference, end to end
```

Each takes an optional ABI argument (default `arm64-v8a`, also `x86_64` and
`armeabi-v7a`). To drive an element by hand, build the test the same way and
push the binary yourself:

```sh
cargo ndk --platform 26 -t arm64-v8a build --release \
  -p g2g-plugins --features camera2 --test android_camera2_probe
adb push target/aarch64-linux-android/release/deps/android_camera2_probe-<hash> /data/local/tmp/probe
adb shell /data/local/tmp/probe --nocapture --test-threads=1
```

`--platform` is 24 for `AImageReader`, 26 for `AHardwareBuffer` / AAudio.

The APK harness (`examples/g2g-android-present`) is the one probe that is a
real app: a `NativeActivity` whose window `WgpuSink` presents to. It is built
without gradle, from aapt2 + zipalign + apksigner in the SDK build-tools plus
`keytool` for the one-time debug keystore. Point `ANDROID_SDK_ROOT` at an SDK
with `build-tools/` and `platforms/`. The device must be unlocked while it
runs. Its manifest declares `RECORD_AUDIO` / `CAMERA`, granted by the script
via `pm grant`, so permission-gated capture can run in-app.

**Permission caveats.** A bare `/data/local/tmp` binary has no app manifest,
so mic capture (`RECORD_AUDIO`) and camera capture (`CAMERA`) cannot run
there. Those probes assert what they can check headlessly (device open, caps,
FFI linkage, encode/render) and report the denial rather than failing. Full
capture and an on-screen `SurfaceView` present need the APK harness. If `adb`
reports "insufficient permissions", run `adb kill-server && adb start-server`
and re-accept the prompt on the phone.

## Host validation

The GPU and bench suites need hardware CI cannot reach, on hosts that are
powered off most of the day. There is no self-hosted runner. A systemd user
timer runs `tools/host-validation.sh`, which fast-forwards the host's checkout
to `master`, runs one suite, and posts a commit status on the SHA it tested.
Nothing on GitHub can start a process on the host, and an offline host queues
nothing.

Two suites, one per host:

| Suite | Host | Steps |
| :--- | :--- | :--- |
| `desktop-gpu` | RTX 3060 desktop | the `vulkan-video` test files, the CUDA / NVDEC / `cuda-wgpu` tests, `g2g-ml`'s `cuda_wgpu_e2e`, and the A/V lip-sync soak |
| `bench` | headless bench box | `tools/throughput-bench.sh`, with the g2g and GStreamer fps in the status description |

A step whose hardware or feed is absent reports SKIP (no Vulkan ICD, no NVIDIA
driver, no Wayland session, no HLS feed). A `cargo test` that passes with zero
tests is a FAIL, since that is what a feature-gated test file does when its
feature is missing.

The `desktop-gpu` suite first runs `tools/vulkan-refs.sh` to decode each Vulkan
fixture with ffmpeg and points `G2G_VULKAN_REF_DIR` at the dumps, so the decode
tests compare their hardware output bit for bit instead of checking geometry
alone; without ffmpeg that step reports SKIP and the decode steps still run.

It then runs the same Vulkan test files again under the Khronos validation layer
with synchronization validation on, once per driver, and fails on any validation
error or sync hazard. A test file that opens no Vulkan instance is counted
separately, and a log without the layer's startup line fails, so a layer that
never loaded cannot pass as clean.

**Create the token.** GitHub → Settings → Developer settings → Personal
access tokens → Fine-grained tokens → Generate new token. Resource owner: the
account that owns the repository. Repository access: Only select repositories
→ `Glass2GlassHQ/glass2glass`. Repository permissions: **Commit statuses →
Read and write**, nothing else. Generate, copy, then on the host:

```sh
install -d -m 700 ~/.config/glass2glass-validation
touch ~/.config/glass2glass-validation/token
chmod 600 ~/.config/glass2glass-validation/token
cat > ~/.config/glass2glass-validation/token   # paste the token, then Ctrl-D
```

The script refuses to run unless that file is mode 0600 and owned by the
caller. `$G2G_VALIDATION_TOKEN_FILE` overrides the path.

**Install the timer.** With the checkout at `~/src/glass2glass` (anywhere
else, override `ExecStart` with `systemctl --user edit`):

```sh
install -d -m 755 ~/.config/systemd/user
install -m 644 tools/systemd/glass2glass-validation@.service \
               tools/systemd/glass2glass-validation@.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now glass2glass-validation@desktop-gpu.timer  # 3060 desktop
systemctl --user enable --now glass2glass-validation@bench.timer        # bench box
loginctl enable-linger "$USER"   # headless host: start the user manager at boot
```

The timer fires 10 minutes after the user manager starts and once a day after
that, so a boot-and-work session gets one run.

**Read the results.** The statuses appear on the commit in the GitHub UI, or:

```sh
gh api repos/Glass2GlassHQ/glass2glass/commits/master/status \
  --jq '.statuses[] | "\(.context)\t\(.state)\t\(.description)"'
journalctl --user -u glass2glass-validation@desktop-gpu.service -n 200
```

`tools/host-validation.sh <suite> --dry-run` prints the status payload instead
of posting it, and needs no token.

The timer runs whatever is on `master`, so this is exactly as safe as push
access to `master`.
