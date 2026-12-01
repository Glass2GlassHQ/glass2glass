# g2g on ESP32-S3

Runs on a Seeed XIAO ESP32S3 Sense. At boot it checks the heap-free display,
audio and keyword-feature graphs from `noalloc-pipeline` against the checksums
the host computes, then the micro_speech and person_detect models against
TFLite's own scores. Then it runs two live graphs. The keyword graph scores the
PDM microphone for "yes" and "no". The person graph scores the OV3660 camera for
a person and streams each frame over Wi-Fi as RFC 4175 RTP.

## Setup

```bash
cargo install espup espflash
espup install
tools/esp-tflm-fetch.sh
```

`tools/esp-tflm-fetch.sh` downloads TFLite Micro and Espressif's ESP-NN kernels
into `third_party`, which `build.rs` compiles.

The serial port is `root:dialout`. Either join `dialout` or add a uaccess rule:

```bash
echo 'SUBSYSTEM=="tty", ATTRS{idVendor}=="303a", TAG+="uaccess"' | sudo tee /etc/udev/rules.d/70-espressif.rules
sudo udevadm control --reload && sudo udevadm trigger
```

Plug the Wi-Fi antenna into the U.FL socket on the main board. Without it the
board finds no networks.

## Build and run

The build reads three variables:

| Variable | Value |
| :--- | :--- |
| `G2G_WIFI_SSID` | a 2.4 GHz WPA2 network |
| `G2G_WIFI_PASSWORD` | its password |
| `G2G_RTP_DESTINATION` | the receiving host as `ip:port` |

They are compiled into the firmware, so keep them in a file outside the repo and
source it before building.

```bash
export PATH="$HOME/.rustup/toolchains/esp/xtensa-esp-elf/esp-15.2.0_20250920/xtensa-esp-elf/bin:$PATH"
source ~/.config/g2g-esp32s3/wifi.sh
cargo run --release
```

`cargo run` flashes with QIO at 80 MHz, which makes inference about 30% faster
than espflash's default DIO at 40 MHz, and opens the monitor. The board reports:

```
g2g on esp32s3
OK display: 2261 (expected 2261), 1291 us
OK audio: 214749012174 (expected 214749012174), 277203 us
OK keyword features: 17655463838127690952 (expected 17655463838127690952), 83007 us
OK speech: [128, 128, 127, 129] (TFLite interpreter [128, 128, 127, 129])
OK person: 10 of 10 sample images equal the reference kernels, 64037 us per image
PASS
listening: say yes or no
joining <network>
address 192.168.2.201/24, sending RTP to 192.168.2.21:5004
person  0.92 166 ms
yes      silence 0.00 unknown 0.00 yes 1.00 no 0.00 peak 3659
```

Keyword scores are per window with no averaging, so background noise sometimes
leans "no" at 0.4 to 0.75.

## Watch the camera

With g2g (`g2g-plugins` built with `std,wayland-sink,st2110,analytics`), which
captions each frame with the board's person label:

```bash
g2g-launch st2110videosrc port=5004 format=gray8 width=96 height=96 classification-extension-id=1 detection-extension-id=2 ! videoconvert ! videoscale ! video/x-raw,format=RGBA,width=480,height=480 ! analyticsoverlay show-label=true show-score=true ! fpsdisplaysink video-sink=autovideosink sync=false
```

With GStreamer:

```bash
gst-launch-1.0 udpsrc port=5004 caps="application/x-rtp,media=video,clock-rate=90000,encoding-name=RAW,sampling=YCbCr-4:2:2,depth=(string)8,width=(string)96,height=(string)96,colorimetry=(string)BT601-5,payload=96" ! rtpvrawdepay ! videoconvert ! videoscale ! video/x-raw,width=480,height=480 ! autovideosink sync=false
```

The person-only build sends about 13 frames per second. A weaker signal sends
fewer, with longer gaps. For the Wi-Fi camera demo with boxes, load the Wi-Fi
settings from the setup above and flash with
`cargo run --release --features camera-preview,detection-boxes`.
`camera-preview` skips the keyword model and per-frame serial logging.
Close the serial monitor after flashing and run `./esp32-preview.sh --wifi` from
this directory. It builds and runs `g2g-launch`, listens on port 5004 by default
and waits for the board to join the network. Pass the port after `--wifi` if your
`G2G_RTP_DESTINATION` uses a different one.

## Wired camera preview

From this directory, flash the wired firmware with `cargo run --release
--features usb-preview,detection-boxes`. This build skips Wi-Fi startup and runs the camera,
on-device face localization and person classification. YuNet detects front and
side faces, and the board tracks the highest-scoring detection. It captures
96×96 grayscale and sends the pixels, classification and detection as RTP over
USB serial. Before sending, the board pixelates every face YuNet detects in
8×8 blocks, so unblurred faces never leave the device. The person classifier
still sees the original frame. The laptop draws the box and labels. Use just
`usb-preview` for the person classifier and preview alone, with no
pixelation.

After flashing, close the serial monitor. Plug the board into the laptop with
a data USB cable and run `./esp32-preview.sh` from this directory. This is the
equivalent Glass2Glass receiver command:

```bash
g2g-launch st2110videosrc serial-device=/dev/ttyACM0 format=gray8 width=96 height=96 classification-extension-id=1 detection-extension-id=2 ! videoconvert ! videoscale ! video/x-raw,format=RGBA,width=480,height=480 ! analyticsoverlay show-label=true show-score=true ! autovideosink sync=false
```

`./esp32-preview.sh --record preview.ts` also records the window's video, with
the boxes and labels drawn in, as H.264 in MPEG-TS. It works with `--wifi` too.
The file plays after Ctrl-C. If the viewer restarts after an unplug, the next
recording goes to `preview-2.ts`, then `preview-3.ts`.

The default `cargo run --release` build uses the Wi-Fi instructions above and
restores that mode when flashed.

The `detection-boxes` build bundles an int8 grayscale conversion of
[OpenCV Zoo's YuNet model](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
under the MIT license in `models/LICENSE-YUNET`. To regenerate the model, run
`python3 models/convert_yunet.py face_detection_yunet_2023mar.onnx` after fetching
the TFLite Micro fixtures. The conversion was verified with TensorFlow 2.19.1,
ONNX 1.22.0, and onnx2tf 1.28.8.

## Notes

- The release profile has no LTO: esp toolchains 1.94 to 1.98.0 fail to compile
  esp-hal's DMA code under LTO and later ones miscompile it (esp-rs/rust issue 283).
- Internal RAM is nearly full. Both TFLite Micro arenas and the microphone window
  live in the 8 MB PSRAM, and large buffers are static and left uninitialized so
  they are never built on the stack.
- The camera is an OV3660, not the OV2640 the board listing names.
