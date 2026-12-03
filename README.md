# glass2glass (`g2g`)

[![CI](https://github.com/Glass2GlassHQ/glass2glass/actions/workflows/ci.yml/badge.svg)](https://github.com/Glass2GlassHQ/glass2glass/actions/workflows/ci.yml)

glass2glass is a Rust framework for low-latency multimedia pipelines. Its
typed, async core runs from heap-free microcontrollers to GPU servers and
browsers. Compose pipelines in Rust or run them from the command line.

## Quick start

Get `g2g-launch` and `g2g-inspect` from the
[release binaries](https://github.com/Glass2GlassHQ/glass2glass/releases/latest) or follow the
[Cargo and Rust quick start](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/getting-started.md#quick-start).
Run these examples in a directory with a short `clip.mp4` containing H.264
video and AAC audio. For the camera example, substitute your H.264 RTSP URL.

**Play the clip with audio**

```sh
g2g-launch 'playbin uri=file://clip.mp4'
```

**Extract audio to WAV for editing**

```sh
g2g-launch 'filesrc location=clip.mp4 ! qtdemux stream=aac ! aacparse
  ! ffmpegaudiodec ! audioconvert ! wavenc ! filesink location=audio.wav'
```

**Export 320×180 PNG thumbnails at 1 fps**

```sh
g2g-launch 'filesrc location=clip.mp4 ! decodebin ! videorate drop-only=true
  ! video/x-raw,framerate=1/1 ! videoconvertscale ! video/x-raw,width=320,height=180
  ! pngenc ! multifilesink location=thumb-%03d.png'
```

**Record 120 frames from an RTSP camera to MP4**

```sh
g2g-launch 'rtspsrc location=rtsp://camera.example/stream num-buffers=120
  ! h264parse ! mp4mux ! filesink location=camera.mp4'
```

**Transcode both tracks to a 360p WebM preview**

```sh
g2g-launch 'uridecodebin uri=file://clip.mp4 name=d
  d.video_0 ! videoconvertscale ! video/x-raw,width=640,height=360
    ! vpxenc codec=vp9 ! m.video_0
  d.audio_0 ! audioresample ! audioconvert ! audio/x-raw,format=S16LE,rate=48000,channels=2
    ! opusenc ! m.audio_0
  webmmux name=m ! filesink location=preview.webm'
```

**Package both tracks as HLS for HTTP hosting**

```sh
g2g-launch 'filesrc location=clip.mp4 ! qtdemux name=d
  d.video_0 ! h264parse ! m.video_0
  d.audio_0 ! aacparse ! m.audio_0
  mpegtsmux name=m ! hlssink target-duration=2 playlist-length=0 max-files=0
    location=segment-%05d.ts playlist-location=clip.m3u8'
```

## Documentation

**[Read the chaptered g2g guide](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/guide.md)** for the design, codecs, streaming, GPU pipelines, and ML.

- [Pipeline examples](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/pipelines.md) and [element reference](https://glass2glasshq.github.io/glass2glass/elements.html)
- [libmpv-style embeddable player](https://github.com/Glass2GlassHQ/glass2glass/blob/master/g2g-player/README.md)
- [Build features and system dependencies](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/build.md)
- [Architecture](https://github.com/Glass2GlassHQ/glass2glass/blob/master/design/README.md) and [developer tooling](https://github.com/Glass2GlassHQ/glass2glass/blob/master/DEVTOOLS.md)
- [Authoring elements](https://github.com/Glass2GlassHQ/glass2glass/blob/master/AUTHORING.md) and [porting from GStreamer](https://github.com/Glass2GlassHQ/glass2glass/blob/master/PORTING.md)

## License

[MPL-2.0](https://github.com/Glass2GlassHQ/glass2glass/blob/master/LICENSE).
