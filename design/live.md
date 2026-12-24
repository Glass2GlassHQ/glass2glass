# Live capture, ingress and egress

Camera and audio capture, device discovery, the RTP, RTMP, RTSP and SRT paths
in both directions, and the fallback switching that keeps a live source
running. Part of the design in [README.md](README.md).

## Live capture

### V4l2Src

`V4l2Src` (`v4l2src.rs`, `v4l2` feature, Linux-only) streams frames off a
`/dev/videoN` device through V4L2 mmap streaming I/O, wrapping the pure-Rust
`v4l` crate with no libv4l C dependency. Packed YUYV, 4:2:2, the near-universal
UVC output, is the preferred format, and `VideoConvert` unpacks it to a planar
or RGB target (the raw formats in [README.md](README.md)), so the canonical
chain is
`V4l2Src -> VideoConvert(Yuyv -> Nv12) -> sink`.

V4L2 dequeue is a blocking ioctl, so capture runs on a dedicated `std::thread`
that owns the device and the mmap stream borrowing it, and copies each frame's
payload into a bounded channel that `SourceLoop::run` drains into `DataFrame`s.
The channel bound `BUFFER_COUNT` applies backpressure: the capture thread
blocks rather than growing memory when the pipeline falls behind. The source
reports a live `LatencyReport` of one frame period.

Negotiation runs up front on a probe device. It enumerates the pixel formats,
sets each one it can carry at the requested geometry and reads back what the
driver chose, which may snap to a supported mode. The probe device is dropped
and the capture thread re-opens the device under the negotiated format. Keeping
no device handle in the struct between negotiation and `run` sidesteps `Send`
and borrow entanglement with the stream. Errors surface as
`G2gError::Hardware(HardwareError::V4l2(errno))`.

Every confirmed format becomes one alternative of the source's
`CapsConstraint::Produces` set, in a fixed preference order: YUYV, NV12, I420,
then MJPEG last because it needs a decoder. A chain that constrains nothing
takes YUYV. A downstream `MjpegDec` or a pinned `image/jpeg` link drops the raw
alternatives during arc consistency and the camera runs in its MJPEG mode,
which is what fits 1080p over USB. `configure_pipeline` reads the solved caps
back to learn which mode the capture thread runs, and MJPEG's per-frame length
comes from the buffer's `bytesused`, not the format's `sizeimage`. What a pixel
format means on a link, its `Caps` and its frame size, is in
`capturepixelformat.rs`, shared with `LibCameraSrc`, which sits on a different
fourcc registry but agrees on the meaning.

After every probed mode the set lists the other frame sizes the driver
enumerates for each confirmed format (`VIDIOC_ENUM_FRAMESIZES`): discrete sizes
as fixed caps, stepwise and continuous ones as `Dim::Range`, all at the probed
rate. The `width` and `height` properties pick the size when downstream leaves
it open, since the solver fixes on a producer's first alternative. A capsfilter
that pins another size, such as `video/x-raw,width=256,height=256`, selects it
from the enumerated sizes. `configure_pipeline` sets such a size on the device
and fails negotiation unless the driver keeps it exactly, because a range drops
the stepwise step size.

`io-mode` selects how a buffer leaves the element. `auto` and `mmap` copy.
`dmabuf` exports each MMAP buffer once at stream start with `VIDIOC_EXPBUF` and
emits frames in `MemoryDomain::DmaBuf` carrying a share of the fd their buffer
was filled into, so a GPU consumer imports the camera buffer with no copy. The
buffer is the frame there, so it goes back to the driver only once every share
of its fd has dropped: the element holds one share per buffer for the whole
stream and re-queues when the count falls back to it, and the in-flight bound
stays below `BUFFER_COUNT` so the driver always has a buffer to fill. An
element that holds frames, such as `analyticsjoin` across its `latency` window,
asks for buffers through the allocation cascade's `min_buffers`, and dmabuf
mode requests that many from the driver on top of `BUFFER_COUNT`, so capture
keeps running while those frames are held. An
exported fd carries no payload length, so dmabuf mode advertises only the raw
formats and MJPEG stays on the copy path.

### LibCameraSrc

`LibCameraSrc` (`libcamerasrc.rs`, `libcamera` feature, Linux-only) captures
through the system libcamera via the `libcamera` crate. It drives UVC webcams
through the `uvcvideo` pipeline handler, the same devices as `V4l2Src`, plus
CSI/ISP cameras that need an ISP pipeline V4L2 alone cannot provide. It follows
`V4l2Src`'s two design points, blocking work off the async path and up-front
negotiation with a re-configure for capture, and differs in two ways.

It asks for NV12 and falls back to YUYV only when the camera does not offer
NV12, mapping whatever survives `validate()` to `Caps::RawVideo`, so a camera
producing planar frames needs no `VideoConvert`. `with_mjpeg(true)` or
`format=mjpeg` negotiates MJPEG instead and emits `CompressedVideo{Mjpeg}` for
`MjpegDec`, the on-camera-compression path for resolutions and frame rates
uncompressed YUYV cannot sustain over USB. Because libcamera is callback-driven
and thread-affine, the capture thread owns the whole libcamera object graph,
manager, camera, request-buffer ring and completion callback, rather than a
single device handle, and packs each completed request's planes contiguously,
Y then interleaved UV for NV12, before forwarding them over the bounded
channel.

The frame rate is bounded on the camera with a `FrameDurationLimits` start
control whose minimum frame duration caps the fastest rate, the maximum left
generous so an unachievable request degrades to the camera's own ceiling
instead of collapsing. Manual exposure and gain, `with_exposure` and
`with_gain`, turn auto-exposure off, ride the same start-control path, and are
the frame-rate lever in low light: auto-exposure lengthens exposure until the
rate collapses to about 9 fps on a dim webcam, the same rate in every format
and resolution, and a fixed short exposure restored 8.8 to 24.9 fps.
`Brightness`, `Contrast` and `Saturation` are post-capture adjustments that do
not touch exposure time, so they brighten a dim short-exposure frame without
giving back the frame rate, measured mean luma 16 to 117 at a fixed exposure.
`with_camera_id` selects the camera by id substring rather than enumeration
index, stable across reboots. Start controls are applied only after a support
check against the camera's `ControlInfoMap`, because libcamera aborts the
process with a C++ exception across the FFI boundary if a control list carries
an id the pipeline handler does not advertise, and a UVC webcam may expose
`ExposureTime` but not `AnalogueGain`. The `libcamera` crate requires libcamera
`>= 0.4`, newer than some distro packages, so the feature is host-validated
rather than built in CI.

The g2g-ml `libcamera-wgpu` feature chains
`LibCameraSrc -> VideoConvert(NV12) -> WgpuPreprocess` to turn live frames into
a normalized f32 NCHW tensor on the GPU, validated from camera to tensor on an
RTX 3060. Zero-copy dma-buf import of libcamera buffers into wgpu, the Linux
analog of the CUDA and AHardwareBuffer interop, sits under `libcamera-dmabuf`.
libcamera exports a real dma-buf fd, but on a USB camera plus discrete NVIDIA
GPU the driver advertises the buffer as importable through
`vkGetMemoryFdPropertiesKHR` while `vkAllocateMemory` fails to bind it, because
the buffer is CPU/vmalloc backed and the dGPU cannot map it. CPU upload is the
correct path for that configuration. Zero-copy is expected to work on an
integrated GPU with shared memory or a CSI/ISP camera with GPU-visible buffers,
so the import-to-texture element is gated behind the on-hardware probe rather
than shipped blind.

### PipeWireSrc and PipeWireVideoSrc

Both follow the blocking-work-off-the-async-path shape. `PipeWireSrc`
(`pipewire` feature, Linux) captures interleaved PCM off the PipeWire graph by
running a `pw::stream` input on a dedicated main-loop worker thread feeding the
`run` loop over a channel, and requests a fixed PCM format the PipeWire adapter
converts to, so the produced caps are deterministic.

`PipeWireVideoSrc` captures raw frames from any PipeWire video node, a camera,
another client, or a portal-opened screen-cast node named through
`target-object`, and its `io-mode` property picks the buffer path. `mmap`
copies each frame out of the mapped block into `System` memory. `dmabuf`
negotiates a `Buffers` param accepting `SPA_DATA_DmaBuf` alone and hands the
descriptor on as `MemoryDomain::DmaBuf`, holding each buffer until every share
of its frame is released. The domain is fixed by negotiation, hence a property
rather than a per-caps feature.

Screen capture on a Wayland desktop goes through `portal=true` (`portal`
feature) instead of `target-object`, which only reaches the session's own
PipeWire remote. The element runs the xdg-desktop-portal `ScreenCast`
handshake, `CreateSession` then `SelectSources` then `Start`, each answered on
an `org.freedesktop.portal.Request` object, then `OpenPipeWireRemote`, on the
capture worker thread over a blocking zbus connection, and connects the stream
to the granted node id on the private remote fd the portal returns. Every step
is bounded by `portal-timeout`, so an unattended consent dialog fails the
capture instead of hanging, and `portal-restore-token` re-opens an earlier
grant without asking. `portal-cursor-mode` asks the portal for the pointer
`hidden` (the portal's default), `embedded` in the picture, or as `metadata`.
A mode missing from the portal's `AvailableCursorModes` fails the handshake.
With `metadata` the stream also asks for `SPA_META_Cursor` (64 to 1024 pixel
bitmaps, the range OBS asks for) and `cursor_shapes()` publishes the pointer
image in straight RGBA from RGBA, BGRA, ARGB or ABGR bitmaps. The bitmap arrives
only when the image changes, and a cursor with id 0 (the pointer is off the
captured output) or an empty bitmap publishes `None`. The cursor is read before
the picture chunk, because a pointer-only update carries an empty chunk.

### MfVideoSrc

`MfVideoSrc` (`mf-video-src`, Windows) is the camera sibling of `WasapiSrc`. It
enumerates video capture devices and drains NV12 and YUY2 frames through an
`IMFSourceReader` on a COM/MTA worker thread.

### D3D11ScreenCaptureSrc

`D3D11ScreenCaptureSrc` (`d3d11screencapturesrc`, `d3d11-screen-capture`,
Windows) captures one desktop monitor through DXGI Desktop Duplication.
`monitor-index` counts the desktop-attached outputs of every adapter in DXGI
order, and -1 picks the primary monitor. A rotated monitor fails the probe.
Geometry is read with the thread set to per-monitor DPI awareness, so the caps
are physical pixels. A worker thread blocks in `AcquireNextFrame` and copies a
changed image through a staging texture into tight BGRA system memory, then
sends it at once, at most one changed image per `1/fps`. After a full period
with no change, the last image goes out again as a refcounted share. The
channel to the `run` loop holds only the newest frame, so a frame the pipeline
has not taken is replaced.
After `DXGI_ERROR_ACCESS_LOST` (the secure desktop, a mode change, a full-screen
exclusive app) the last image keeps going out, and every 100 ms the worker
switches its thread to the input desktop and reopens the duplication. A
process not running as SYSTEM gets it back only once the secure desktop is
gone. A reopened duplication of a different size fails the source.
`monitor_bounds` gives a monitor's position on
the virtual desktop for input injection.

When the next element accepts `MemoryDomain::D3D11Texture`, the device is
created with video support and multithread protection, and each changed image
is copied into a new BGRA texture instead of system memory. DXGI reuses the
duplicated texture for the next frame, which is why each frame gets its own.

`D3D11Convert` (`d3d11convert`, `d3d11-convert`, Windows) converts those BGRA
textures to NV12 with a D3D11 video processor on the texture's device, shared
with `d3d11videosink` in `d3d11video.rs`. It keeps the input size unless a
downstream caps filter sets another, which the video processor scales to
during the same blit. Output is a new NV12 texture per
frame, or tight system NV12 read back through a staging texture when the
consumer takes only system memory. The matrix and range come from the output
caps, BT.601 limited range when they are untagged, which is what
`videoconvert` writes for the same caps.

### XImageSrc

`XImageSrc` (`ximagesrc`, `x11`, Linux) captures an X11 screen or one window
through MIT-SHM 1.2, with the properties of gst's `ximagesrc`. `display-name`
picks the display and screen as `DISPLAY` does. `xid`, or `xname` matched
exactly against `WM_NAME` depth first, picks a window, and the root window is
the default. `startx`, `starty`, `endx` and `endy` cut an inclusive region out
of it, where an end of 0 is the far edge, and a region outside the window fails
the probe. Output is BGRx in system memory, and a window whose pixels are not
32-bit BGRx fails the probe. The rate comes from a downstream caps filter and
is 25 fps when none asks, the rate gst fixates.

The worker runs on the same desktop capture loop as `D3D11ScreenCaptureSrc`.
With `use-damage` an XDamage object on the window marks a change, and the image
is read only then. Without it every period reads the image. With `show-pointer`
the XFixes cursor image is blended in at the pointer, refetched when XFixes
reports a new cursor, and a pointer move counts as a change. The worker
selects structure events on the window, and a `ConfigureNotify` makes it cut
the region out of the new geometry. A new size reallocates the shared image and
the next frame goes out behind a `CapsChanged` with that size, which the
capture loop pushes whenever a frame's caps differ from the last pushed ones.
The X server refuses a read whose area is not on screen and inside the window,
so a window that shrinks below a fixed region, moves partly off screen or
unmaps fails the source.

### WaylandDisplaySrc

`WaylandDisplaySrc` (`waylanddisplaysrc`, Linux) runs a headless Wayland
compositor built on smithay and produces its output picture. It lives in the
`g2g-wayland-display` crate behind the `display` feature. The crate is not
published, since it depends on smithay's git master, and its elements reach a
launch line through `g2g_wayland_display::register`.

The run opens the next free `wayland-N` socket in `XDG_RUNTIME_DIR` and
publishes the name on `display_names()`. The compositor offers `wl_compositor`,
`wl_subcompositor`, `wl_shm`, `xdg_wm_base`, `wl_seat` with a keyboard and a
pointer, `wl_output` with `xdg_output`, and `wl_data_device_manager`. GTK 4
refuses a display without the last one. The clipboard and drag and drop work
between Wayland clients, and the drag icon is drawn at the pointer. Every toplevel is configured fullscreen at the output size and
takes keyboard focus. The output is RGBA. A downstream caps filter picks the
size and rate, and each field the filter leaves unset takes its `width`,
`height` or `framerate` property, as `videotestsrc` does.

`render-node` picks the renderer. With a DRM render node path (the default is
`/dev/dri/renderD128`) smithay's GLES renderer composites on that GPU and the
compositor also offers `zwp_linux_dmabuf_v1` with feedback for the node, so GPU
clients hand it dma-bufs (GTK 4 picks its Vulkan renderer). With `software`
smithay's pixman renderer composites into system memory and clients draw into
`wl_shm`. The GLES path renders into a pool of up to eight GBM buffers and reuses
one once downstream drops every share of it. Each buffer is linear when the node
can render linear RGBA (AMD) and otherwise uses one of the node's renderable
modifiers, which the frame carries (NVIDIA renders only block-linear). When the
allocation query settles on `DmaBuf`, which a sink that declares
`DmaBuf` in its `input_domains` (`waylandsink`) brings about, the frames are
those buffers with no copy. Otherwise the picture is read back through GLES into
system memory.

With a render node the source also offers NV12 at even sizes with BT.709
limited-range colorimetry, after RGBA, so a caps filter or an NV12-only consumer
picks it. The compositor then renders into an RGBA texture, and two shader passes
write the luma plane as an R8 view and the chroma plane as a GR88 view of one
linear R8 buffer, `height * 3 / 2` rows tall, the chroma rows after the luma rows
at the same stride. The chroma pass samples between four pixels, so linear
filtering averages them. A node that cannot render linear R8 and GR88 (NVIDIA)
fails the run when NV12 is negotiated.

The `run` loop asks the compositor thread for one frame at a time. The thread
renders once a client has committed since the last frame and a frame period has
passed, and otherwise sends the last picture again after one second. Clients get
frame callbacks only when a frame is rendered, so they draw at the rate the
pipeline takes frames.

The compositor thread belongs to a `WaylandDisplay`. A launch-line source starts
its own at the negotiated size and rate and stops it when the run ends.
`WaylandDisplaySrc::on_display` instead attaches to a display the caller
started, at that display's size and rate, and the display keeps its clients
when the run ends. Each run picks its own format and memory domain, and the
GPU renderer rebuilds its output buffers when it attaches. When a run detaches,
the display releases every key and button that run left held. A render failure
fails the run that asked for the frame and leaves the display running.

`WaylandDisplay::clipboard_texts()` publishes the text a Wayland or X11 client
copies, read in one of `CLIPBOARD_TEXT_MIME_TYPES` and capped at 64 KiB.
`set_clipboard` makes the display own the selection with that text, offered to
Wayland clients and through the X11 window manager to X11 apps, and is never
published back. A Wayland copy is read on the next loop pass, since smithay
stores the new selection on the seat only after `new_selection` returns.

`WaylandDisplay::cursor_shapes()` publishes the pointer image as a
`CursorShape`: the `wl_shm` buffer of the surface the focused client set
(re-read on each commit), a named cursor from the `XCURSOR_THEME` theme at
`XCURSOR_SIZE` (libXcursor's `default` and 24 when unset), or `None` while the
pointer is hidden. Both sources store premultiplied alpha, which the shape
converts to straight alpha. The picture itself has no pointer drawn in it.

With `xwayland=true` the run also starts Xwayland (the binary must be on `PATH`)
and smithay's X11 window manager, and publishes the X display (`:N`) beside the
Wayland socket once the window manager runs. `N` is the lowest display with
neither a `/tmp/.X{N}-lock` file nor a `/tmp/.X11-unix/X{N}` socket, since Xvfb
listens without a lock file and smithay deletes the socket of a display whose
lock it takes. A managed X11 window is mapped
fullscreen at the output size and takes keyboard focus, which the window manager
passes on as X input focus. Override-redirect windows (menus, tooltips) keep the
position they set and stay above every managed window. A Wayland drag over an X11 window reaches it as XDND, since
the pointer focus there is the window's `X11Surface` rather than its Wayland
surface. An X11 drag drops into a Wayland window through the window
manager's XDND proxy window.

Input arrives as `WindowInput` through `input_sender()`: evdev key codes,
pointer positions in output pixels, buttons, and wheel steps of 120 per notch,
the same events `wgpusink` reports from its window. A button press raises and
focuses the window under the pointer. `Focus(false)` releases every held key and
button.

## PipeWire camera output

`PipeWireVideoSink` (`pipewirevideosink`, `pipewire` feature) publishes raw
video as a PipeWire node with `media.class=Video/Source` and
`media.role=Camera`, named by `client-name`, so WirePlumber lists it among the
video sources that OBS and browsers capture from. It is gst's `pipewiresink
mode=provide` for video. The stream offers the negotiated format as its only
`EnumFormat`, drives the graph itself and calls `trigger_process` for each
frame, so a consumer receives frames at the source's rate. A frame goes into the
next free buffer whole and tightly packed, and only the newest frame waiting
is sent, so a consumer that stalls skips frames instead of holding up the
pipeline. The `Buffers` param, one shareable memfd block per buffer, goes out
from `param_changed` once the format settles, since the buffers are allocated
after it. gst's `pipewiresrc` captures frames identical to the ones g2g renders
to a file (`m2039_pipewire_camera`), and it needs `media.type=Video` in its
`stream-properties` for WirePlumber to link it.

## Linux audio output

The audible-output end of the audio path on Linux mirrors the Windows-only
`WasapiSink` across the three Linux audio stacks. Each is a `std`-gated element
with a dedicated render worker thread: `AlsaSink` (`alsa-sink`, libasound,
lowest level), `PulseSink` (`pulse-sink`, a libpulse `pa_stream` on a mainloop
the worker thread iterates), and `PipeWireSink` (`pipewire`). ALSA backpressures
through the blocking write, Pulse by waiting until the server-side buffer has
room. PipeWire's `process` callback pulls on its own clock and cannot
backpressure, so that sink's hand-off queue is leaky, bounded to about 1 s and
dropping the oldest bytes, the `LinkPolicy::DropOldest` analog for an external
clock. All accept interleaved `PcmS16Le` and `PcmF32Le` and reject compressed
audio structurally. Errors surface as
`HardwareError::{Alsa,PulseAudio,PipeWire}`. The stream opens with the speakers of the
caps' `channel_layout`, or those of the default layout for the channel count.

All three take a `MemoryDomain::DmaBuf` frame as well as a system one. The
device takes a host pointer either way, so `dmabufmap` maps the exporter's
buffer for reading (whole, from the frame's offset on: the kernel refuses a
partial dma-buf mapping) inside the `DMA_BUF_IOCTL_SYNC` CPU-access bracket,
and a dma-buf producer feeding an audio sink no longer downloads through the
allocation cascade first. A dma-buf carries no payload length, so the payload
is the buffer from its offset to the end. The mapping is tested against the
kernel's own exporter (a sealed memfd through `/dev/udmabuf`) and played through
`alsasink` on ALSA's `null` device, so the whole path runs against a real card
without making a sound; the other two sinks read their payload through the same
`dmabufmap` reader.

## SDI output and capture

`decklinkvideosink` and `decklinkaudiosink` (`decklink` feature, Linux) play
out through an SDI output for Blackmagic Design DeckLink. `decklinkvideosrc`
and `decklinkaudiosrc` capture from its input.
`g2g-plugins/vendor/decklink/linux` holds the SDK 16.0 headers and its dispatch
file, unchanged and with Blackmagic's notice. `build.rs` compiles them with
`csrc/decklink_shim.cpp`, a C ABI over the output and input calls of the SDK's
COM-style C++ interfaces. The dispatch file opens `libDeckLinkAPI.so` with `dlopen` on
first use, so the crate builds and runs without the driver. Opening a device on
a host without it fails with `HardwareError::LibraryNotFound("libDeckLinkAPI.so")`,
and any other SDK failure carries its HRESULT in `HardwareError::DeckLink`.

The elements reach the board through the `DeckLinkOutput` trait. The shim
implements it, and the tests replace it with a mock. A video sink claims its
`device-number` in a process-wide registry when it is created, and the audio
sink with the same number finds that device at configure, so the order the
two configure in does not matter. An audio sink with no video sink on its
number fails configure with `NotConfigured`, since the board schedules audio
against the video frames. A second video or audio sink on one number fails
configure too.

`mode` takes GStreamer's mode names, including the widescreen SD variants.
`auto` matches size, frame rate and scan, with undeclared scan counting as
progressive. It selects the widescreen variant for NTSC 40:33 and PAL 16:11
pixel aspect ratios and uses the base mode otherwise. An explicit widescreen
mode also pins the ratio in caps. Both aspect variants use the same SDK
timing, so an input caps change between them keeps the output running.
Widescreen mode selection is a caps convention. SDI aspect signaling uses
ancillary data supplied by the pipeline.

The video sink takes UYVY, BGRA, v210 and r210 at the strides `RawVideoFormat`
gives them. The audio sink takes 48 kHz S16LE or S32LE in 2, 8 or 16 channels,
as GStreamer's does.

With `output-vanc`, as in GStreamer 1.28, the video sink enables video output
with the SDK's VANC flag and hands each frame's `AncillaryMeta` packets to the
board. The shim attaches them through `IDeckLinkVideoFrameAncillaryPackets`, so
the SDK encodes the VANC lines, where GStreamer writes them with its own VBI
encoder. User data goes as 8-bit words and the SDK adds the parity bits. Packets
on lines 0x7FE and 0x7FF, which ST 2038 uses for no line, are sent on line zero,
and the SDK picks their line. GStreamer drops them. As in GStreamer, the horizontal
offset and the C/Y channel flag are not passed on. The property cannot change
once video output is enabled.

Playback is scheduled, as in GStreamer: a buffer goes to the board 30 ms before
it is due, and the board shows it at its stream time. A buffer is due at a
deadline on the elected clock. On a live path that is the pipeline base time
plus its running time. Otherwise the first buffer of either sink on the device
fixes running time zero 200 ms after it arrived, so audio and video line up by
timestamp whichever reaches the device first. The sink reads the board clock
and the elected clock together to move the deadline onto the board clock, and
rounds a picture's display time up to the frame grid. The first picture starts
scheduled playback with stream time equal to the board's hardware clock, and
samples scheduled before that are preroll. When the board's audio buffer is
full, the rest of the samples go again 10 ms later at their own stream time.
End of stream stops playback at the end of the last picture and waits for it.
A flush on the video sink stops playback at once and clears running time zero.

The video sink offers the board clock to election at `AudioProvider` priority,
as `AlsaSink` offers its DAC: a `DriftClock` over the monotonic clock, fed a
board reading each time a buffer is scheduled and offset so it starts at the
monotonic time. GStreamer's audio sink offers the same clock as its video sink.
Here only the video sink offers it, which elects the same clock.

`decklinkvideosrc` reaches the board through the `DeckLinkInput` trait. The
SDK calls the shim on its own thread for each captured frame. The shim copies
the picture and the frame's VANC packets into a channel of `buffer-size` frames,
GStreamer's default 5, which drops its oldest frame when downstream falls
behind. With a `mode` set, the caps come from the mode and `video-format`
(8-bit YUV when `auto`) without opening the board. With `mode=auto`, as in
GStreamer, the board starts in ntsc with input format detection, and
negotiation waits for the first frame. When the SDK reports a new input format,
the source restarts capture in that mode and pixel format the way GStreamer
does (pause, enable, flush, start), drops the frames still queued in the old
mode, and sends `CapsChanged` before the next frame. 8-bit RGB input is
captured as BGRA, where GStreamer picks ARGB. A set `video-format` that differs
from the detected one fails the run, as in GStreamer. Frames flagged as having
no input source still flow and clear `signal`, unless `drop-no-signal-frames`
drops them. `output-vanc` attaches each frame's packets as `AncillaryMeta`, with
the line numbers the SDK reports and 8-bit user data words.

In automatic mode, the coded-frame aspect in a valid ST 2016 VANC packet
selects the SD pixel aspect. It takes effect before the affected frame and
holds until the next valid aspect or a display timing change. With a mode
set explicitly, its caps govern the capture. `output-cc` attaches captions
from CEA-708 CDP and CEA-608 S334-1A as `CaptionMeta`. `output-afd-bar`
attaches `AfdBarMeta` from the shared `afd` parser, with the VANC line of each
entry. Both properties default to false and work independently of `output-vanc`.
`timecode-format` selects the SDK timecode to attach as `TimecodeMeta`, with
`rp188any` taking the first RP188 timecode in the SDK's order (HFRTC, VITC1,
VITC2, LTC), so the full-rate ST 12-3 count wins. Legacy counts above 30 fps use the field mark. The metadata
carries the current input frame rate and the SDK's drop-frame flag.

`decklinkaudiosrc` uses the session of a `decklinkvideosrc` with the same
`device-number`. Both branches can configure in either order. The one SDK
callback dispatches pictures and audio packets to separate bounded queues,
so a stalled audio branch can drop its own oldest packets independently of
video. The source negotiates 48 kHz interleaved S16LE or S32LE. `channels`
selects 2, 8 or 16, with 2 by default. With `connection=auto`, audio follows an
explicit digital video connection as embedded audio or an analog video
connection as analog audio. With both connections on automatic the board's
settings apply. The video source's `drop-no-signal-frames` also drops audio
packets flagged as having no signal. An audio capture failure ends only the
audio branch. When the audio source ends while video runs, the board's audio
input is disabled, so a later audio source can take a different channel count.
Enabling or disabling audio on a running board pauses, flushes and restarts the
streams, the same steps as a mode restart. Latency follows the detected mode.

Both sources offer the same board clock at `LiveSource` priority. The
`DriftClock` receives hardware readings through a `DeviceClockOffset`. The
shim translates audio packet timestamps onto the board clock using the
video frame's stream and hardware timestamps. It keeps that correlation for
audio-only callbacks and refreshes it after a capture restart. The sources
share a `CaptureAnchor` that maps the first packet onto pipeline running
time. Capture across a mode restart keeps the same timeline, since the
hardware clock does not restart.

No board has run any of these elements yet.

## Echo cancellation

`webrtcdsp` and `webrtcechoprobe` (`webrtcdsp` feature) are GStreamer's voice
processing pair over `sonora`, a pure-Rust port of WebRTC's audio processing
module: AEC3 echo cancellation, noise suppression, AGC2 gain control and a
high-pass filter. Both take interleaved `PcmS16Le` or `PcmF32Le` at 8, 16, 32
or 48 kHz.

The probe sits on the playback path and forwards its input unchanged, keeping
the last 2 s of it with the pts of each buffer. It registers in a process-wide
list under its `probe-name` (default `webrtcechoprobe0`), since an element
never learns its launch-line `name=`. On configure, `webrtcdsp` acquires the
first unclaimed probe whose name equals its `probe` property, and fails with
`NotConfigured` when echo cancellation is on and none matches, or with
`CapsMismatch` when the probe runs at another rate. Channel counts may differ.

The dsp owns the processor. It cuts the capture stream into 10 ms periods
and, for each one, pulls the far-end period whose timestamps match, as
`gst_webrtc_echo_probe_read` does: far-end samples older than the capture
period are dropped and a far end that starts later is padded with leading
silence. That far-end period goes to the render side, its lead over the
capture period goes to `set_stream_delay_ms` (0 without timestamps), and the
capture period is processed. GStreamer adds the probe's downstream sink latency
to that delay. g2g has no latency query, so that term is zero, and AEC3
estimates the echo path delay itself.

Each input frame yields one output frame holding every whole period it
completed, stamped from the input pts plus the samples consumed. At EOS, a `Gap`,
new caps or a new `Segment` the partial period left over is padded with silence, processed, and emitted at its
real length, so samples out equal samples in. The added latency is one period,
reported through `latency()`. A property set at runtime re-applies the
processor config.

## Device discovery

The `GstDeviceProvider` and `GstDeviceMonitor` analog is in
`g2g-core/src/runtime/device.rs` and `g2g-plugins/src/devicemon.rs`. A
`DeviceProvider` probes one backend for the devices it can see. A
`DeviceMonitor` aggregates providers behind class and caps filters with
`gst_device_has_classes` semantics, where `Video/Source` requires both parts
and `Source` matches any source, and once started it watches for hotplug.
Events arrive on the monitor's own channel, not the pipeline bus: a monitor is
application-side, not part of a running graph.

A `Device` does not own an element factory. It carries the launch name of the
element that drives it plus the textual `key=value` properties that select it,
so construction rides the same `Registry` and `PropertySpec::parse_value` path
as `parse_launch`. `Device::create` builds and configures the element, and
`Device::launch_fragment` prints the `v4l2src device=/dev/video0` fragment a
text pipeline would use. `persistent_id` is the monitor's hotplug diff key and
is chosen per backend for cross-reboot stability: USB/PCI bus info for v4l2,
the direction-prefixed hint name for ALSA, and `node.name` for PipeWire, which
survives daemon restarts where `object.serial` does not.

### Hotplug

A provider with a native event source implements `watch()`: PipeWire registers
a registry listener on a dedicated loop thread, relies on the daemon replaying
existing globals for the initial `Added` set, and posts through a
filter-applying `DeviceSink`, a try-send retry loop so N watcher threads never
depend on the channel's single send waker. Shutdown closes the receiver first,
so a watcher blocked on a full queue exits instead of deadlocking the join.
Providers without events, v4l2, ALSA and GPU, are covered by the monitor's
poll-and-diff fallback thread keyed on `persistent_id`.

### Standard providers

`default_device_monitor` gathers them, mirroring `default_registry`'s
per-feature gating.

- v4l2: capture nodes with YUYV modes probed into real caps alternatives.
  Other fourccs are listed in `detail`.
- ALSA: PCM hints in both directions, formats probed through `HwParams`. A busy
  device is still listed, with empty caps.
- PipeWire: media-class nodes mapped to `pipewiresrc`, `pipewiresink` and
  `pipewirevideosrc`, selected through their `target-object` property.
- GPU: `Compute/GPU`, a g2g extension beyond GStreamer's capture/render model,
  covering wgpu adapters, CUDA ordinals and VAAPI render nodes. Only the render
  nodes name a driving element, the rest are informational.
- `mfdevice` and `wasapidevice` on Windows, `avfdevice` and `coreaudiodevice`
  on macOS.

The `g2g-device-monitor` binary is the CLI over all of this, the
`gst-device-monitor-1.0` analog: one-shot listing, class filter, `--json`, and
`--follow` for live hotplug.

### Windows and macOS providers

`mfdevice` lists the `MFEnumDeviceSources` video capture devices with the NV12
and YUY2 native modes `mfvideosrc` can deliver. Reading them activates the
source, so a camera another application holds open lists with empty caps.
`wasapidevice` lists the active `IMMDeviceEnumerator` render and capture
endpoints with their shared-mode mix format as caps. `avfdevice` lists cameras
from an `AVCaptureDeviceDiscoverySession`, and `coreaudiodevice` the HAL's
`kAudioHardwarePropertyDevices` entries, one device record per direction a
duplex device carries.

WASAPI is the one non-Linux backend with a native watch, an
`IMMNotificationClient` whose callbacks wake a re-probe on the watch thread,
since the callback carries only an id and must not block. The other three are
polled, because MF has no hotplug callback short of a `WM_DEVICECHANGE` window
and the AVFoundation and CoreAudio listeners need a run loop a library has no
business owning.

On these platforms the selection property is the persistent id, so no separate
`device-id` is needed. `mfvideosrc device-path=` takes the MF symbolic link,
`wasapisrc` and `wasapisink device=` the endpoint id, `avfvideosrc` and
`avfaudiosrc device=` the `AVCaptureDevice` unique id, and `coreaudiosrc` and
`coreaudiosink device=` the Core Audio device UID, since the `AudioDeviceID` is
reassigned every boot and the UID is not. Each element has that selector and
shares one open-by-id helper with its provider, `wasapipcm` on Windows, so the
id a listing reports and the id `device=` accepts cannot drift.

### v4l2src device-id

V4L2 is the exception: its selection handle is the node path, which the kernel
renumbers across a replug, so `v4l2src` takes a separate `device-id` carrying
the provider's `bus_info:card:path` id and resolves it against a fresh probe at
negotiation. The exact id wins. Failing that, the hardware half, bus plus card,
matches, which is what survives a replug into the same port, and the
lowest-numbered node of a multi-node camera is chosen, the capture node on
every UVC device. An id nothing carries fails the negotiation with
`HardwareError::V4l2(ENODEV)` rather than silently falling back to `device`.

### V4L2 camera controls

`v4l2src` exposes the user and camera control classes as runtime properties
under the names `v4l2-ctl` uses: exposure, focus and white balance
(`exposure-auto`, `exposure-absolute`, `focus-auto`, `focus-absolute`,
`white-balance-temperature-auto`, `white-balance-temperature`), the picture
controls GStreamer's `v4l2src` also names (`brightness`, `contrast`,
`saturation`, `hue`, `gamma`, `gain`, `sharpness`, `backlight-compensation`,
`power-line-frequency`), and pan, tilt and zoom (`pan-absolute`,
`tilt-absolute`, `zoom-absolute`).

One table drives both the property specs and the `VIDIOC_S_EXT_CTRLS` ids, and
its order is the apply order: an auto switch precedes the manual value it
gates, because a driver rejects a manual exposure while auto exposure is on.
Each is applied with its own ioctl, since a batch may not span the user and
camera control classes. Only a control that was set is touched, and one the
camera does not implement fails the negotiation instead of being quietly
ignored. A control's property kind follows its range: a switch is `Bool`, the
four picture controls GStreamer also gives a signed property to plus pan and
tilt are `Int`, and the rest, whose range starts at zero on every device that
has them, are `Uint`.

Anything past that table is reachable through `extra-controls`, GStreamer's own
spelling, as a comma-separated `name=value` list. The names are the driver's
own, kebab-cased, which is how `g2g-device-monitor` lists them: the provider
walks `VIDIOC_QUERY_EXT_CTRL` and records every numeric control as a
`control.<name>` detail entry with the range and default the driver reports, so
a listing tells the caller exactly what an `extra-controls` entry may say. The
walk is g2g's own rather than the `v4l` crate's `query_controls`, which panics
on a control type its enum predates, uvcvideo's region-of-interest rectangle.
A malformed list fails the property. A name this device does not offer, or a
value outside its reported range, fails the negotiation and logs the names the
device does carry.

## Live egress

The receive path in [decode.md](decode.md) has an inverse:
encoded video out over RTP. The protocol logic is sans-IO. A pure packetizer
produces the RTP packets and a thin sink does the UDP I/O.

`RtpH264Packetizer` (`rtppay.rs`) implements RFC 3550 and RFC 6184. An H.264
access unit becomes a single-NAL RTP packet when the NAL fits the MTU, and FU-A
fragments when it does not. The marker bit lands on the access unit's last
packet, sequence numbers increment across packets and across calls, and one RTP
timestamp covers one access unit. The logic is pure `no_std` and host-testable.

`RtpPayloader` (`rtppayloader.rs`, `udp-egress` feature) is the transform
registered as `rtph264pay`, `rtph265pay`, `rtpopuspay` and `rtpmp4gpay`. It
drives the packetizer over each access unit and pushes one RTP packet per output
frame, as `Caps::Rtp`. The RTP timestamp is `FrameTiming::pts_ns` on
the payload's clock, moved by running time onto the timeline of the stream's
first `Segment` (`FirstSegmentTimeline`, shared with `rtspserversink`,
`rtspclientsink`, `ristsink` and the WebRTC senders). It goes on over a loop and starts over at a
flushing seek, as in gst's `rtpbasepayload`. A `Segment` rate other than 1 is not
applied. `pt`, `ssrc` and `mtu` match gst's `rtpbasepayload`. The
caps state the payload format, payload type, clock rate and the SDP `fmtp`
(parameter sets, AAC config, `sprop-stereo`) once a frame has carried them, so a
sink can describe the stream without reading it. `StreamConfig` in
`rtpstream.rs` reads those from a stream's frames for both the payloader and
`rtspclientsink`.

`UdpSink` (`udpsink.rs`) sends each RTP packet as one datagram on a tokio
`UdpSocket`. It reads the SSRC, sequence number and timestamp from each packet
header, keeps a bounded history of recently sent packets and honours a
receive-side RTCP NACK by retransmitting from it (`with_retransmit(enabled,
capacity)`), checking for feedback at most once a millisecond. With `auto-multicast` on it joins every
multicast destination, on the `multicast-iface` interfaces when set, for IPv4
and IPv6. `udpsink2` and `multiudpsink2`, the gst-plugins-rs names, are aliases
for `udpsink`.

`rtpopuspay` uses `RtpOpusPacketizer` (RFC 7587): one Opus packet per RTP
packet with no fragmentation, and the RTP timestamp at the 48 kHz Opus clock.
NACK, RTX, FEC and sender reports in `udpsink` work the same for every payload.
A demuxer's leading `OpusHead` / `OpusTags` frames are not sent.

### SAP

`SapSink` (`sapsink.rs`, `udp-egress` feature) is `udpsink` plus an RFC 2974
announcement of the stream's SDP, one stream per session. It wraps a `UdpSink`,
so every `udpsink` property applies, and adds gst sapsink's `session-name`,
`session-id`, `session-version`, `source-address` and `sap-addresses`. The SDP
is built from the `Caps::Rtp` it receives (`sdp::rtp_caps_media_section` under
`sdp::session_description`), so the payload type, clock rate and `fmtp` are the
payloader's. Announcements go to port 9875 on the group of the destination's
multicast scope (`sap::announcement_group`), uncompressed, first with the first
packet and then every 200 to 400 s. A caps change that alters the media section
raises the `o=` version and announces at once. EOS sends one deletion carrying
the `o=` line. The message hash is the low 16 bits of FNV-1a 64 over the SDP.

`SapSrc` (`sapsrc.rs`, `udp-ingress` feature) is a fan-out source with one pad
per media line of the announced session, `src_N` for the Nth `m=` line, as gst
names them. `resolve_output_caps` joins the four IPv4 SAP groups and the IPv6
group of every scope (`ff01::2:7ffe` to `ff0f::2:7ffe`) on port 9875, one socket
per IP version. A host that can join on only one of them logs a warning for the
other. It waits for an announcement whose `o=` session id matches `session-id` and
whose origin matches `originating-source` (at least one must be set).
`sap::parse_sap_packet` skips authentication data, inflates zlib payloads and
drops encrypted ones. Each pad is a `UdpSrc` built from its media section
(`SdpMedia` plus `apply_sdp`), so depayloading, the jitter buffer (`latency`),
`multicast-iface` and `timeout` are udpsrc's. RTCP is off, as in gst's sapsrc.
A unicast `c=` address binds the port on every interface. The pads run
concurrently through `padforward::forward_pads`. A deletion with the same origin
and session id, or an hour without an announcement of the session, ends the run
with EOS on every pad. gst ignores deletions, which anyone on the network can
forge, and has the same hour. An announcement whose media sections map to
different `SdpMedia` rebuilds every pad's `UdpSrc` in place: no EOS, a
`CapsChanged` where the caps differ, and frame numbers that continue. gst sends
EOS, then removes and adds its pads.

### SRTP

The `srtp` module (`srtp` feature) protects raw RTP and RTCP packets under an
`SrtpPolicy` of cipher (NULL, AES-128-CM, AES-256-CM, AES-128-GCM,
AES-256-GCM) and authentication (NULL, HMAC-SHA1-32, HMAC-SHA1-80), covering
RFC 3711, RFC 6188 and RFC 7714. `SrtpSender` and `SrtpReceiver` derive
separate RTP and RTCP session keys with the RFC 3711 KDF, track one SSRC's
rollover and SRTCP indices, and reject replayed packets. `SrtpReceiverSet`
keeps one receiver per SSRC and asks an `SrtpKeyProvider` for the master key
and initial rollover counter when a new SSRC appears.

`srtpenc` and `srtpdec` are the pipeline elements. Each instance carries one
flow, RTP or RTCP, chosen by the negotiated `ByteStreamEncoding`. The `key`
property is the hex master key followed by the master salt, 12 bytes for GCM
and 14 for counter mode. `rtp-cipher`, `rtcp-cipher`, `rtp-auth` and
`rtcp-auth` take GStreamer's names. Left unset, the cipher follows the key
length (28 or 44 bytes GCM, 30 or 46 counter mode) and the authentication is
HMAC-SHA1-80 for the non-AEAD ciphers.

The encoder takes its SSRC from the first packet, keeps its packet indices,
resets its usage counters on `replace_key`, and posts a bus `Info` once the
soft key-use limit is reached. The decoder keys every SSRC from `key` and `roc`
or from a programmatic provider, drops packets that fail authentication or
replay checks, and keeps its indices across a rekey. SRTCP supports encrypted
and authentication-only packets.

The replay window is `replay-window-size`, 64 to 32768 packets, default 128, a
`Vec<u64>` bitmap sized once. `allow-repeat-tx` lets the sender protect a
repeated index again under the same nonce. An MKI selects among the receive
keys a provider returns for one SSRC, placed after the AES-GCM tag, or between
the body and the HMAC tag for RFC 3711. `stats()` on both elements reports
packet counts and each context's rollover counter.

The module is `no_std + alloc` with software AES and no socket, thread, or OS
dependency. RFC 6904 encrypted header extensions, hardware AES, and heapless
packet storage are outside this layer.

### AES-CBC

`aesenc` and `aesdec` (`aes` feature) encrypt and decrypt any stream with
AES-128-CBC or AES-256-CBC, as gst's do, and leave its caps unchanged. One cipher
chain runs over the whole stream. With `per-buffer-padding=true`, the default,
every buffer is padded, and the decoder needs the buffers at the size the encoder
sent. With `false` only the end of the stream is padded, which is the format of
`openssl enc`, and the buffers can be cut anywhere. `serialize-iv` puts the IV
ahead of the first buffer. A flush starts the cipher stream over. CBC does not
authenticate, so changed ciphertext is noticed only when it damages the padding.

### DTLS-SRTP

`dtlssrtpenc` and `dtlssrtpdec` (`dtls-srtp` feature, `std`) key that layer
from a DTLS 1.2 handshake run over the media socket, RFC 5764, on the `dimpl`
sans-IO DTLS stack. Both elements share one `DtlsSrtpConnection`, found by
`connection-id` or passed in.

`dtlssrtpenc` is a fan-in with one `rtp_%u` or `rtcp_%u` pad per flow and one
`application/x-dtls` output. Its tick services the handshake, meaning
retransmits and outbound flights, and it holds a bounded queue of media per
input until the keys arrive. `dtlssrtpdec` is the fan-out taking that datagram
stream, splitting DTLS from SRTP on the first byte (RFC 7983) and RTP from RTCP
by payload type (RFC 5761), with RTP on port 0 and RTCP on port 1.

The exporter block splits into client and server key and salt for the
negotiated profile, either of the two GCM ones or `SRTP_AES128_CM_SHA1_80`, the
only one GStreamer's `dtls` plugin offers. The client sends under the client
key. The local certificate is a self-signed ECDSA P-256 one unless `pem`
supplies it, `peer-pem` reads the peer's, and `peer-fingerprint`, in the SDP
`a=fingerprint` value form, aborts a handshake whose peer certificate does not
match. Any DTLS failure stops the run: nothing falls back to clear media.
[PORTING.md](../PORTING.md#srtp-gaps) compares the host integration surface with
GStreamer's SRTP elements.

## Live ingress over UDP and RTP

`UdpSrc` (`udpsrc.rs`, `udp-ingress` feature) is the receive-side inverse of
`UdpSink`. It receives RTP on a tokio `UdpSocket` and by default depayloads
H.264 into Annex-B access units pushed downstream as `CompressedVideo` H.264, so
the canonical chain is `UdpSrc -> FfmpegH264Dec -> sink`. It reads the socket
asynchronously. `RtspSrc` handles RTSP sessions ([decode.md](decode.md)).

The protocol logic is sans-IO, mirroring the egress split. `rtpdepay.rs`'s
`RtpH264Depayloader` is a pure, `no_std`, host-testable function that inverts
`RtpH264Packetizer`. Single-NAL and STAP-A payloads pass through, FU-A
fragments reassemble with the original NAL header rebuilt from the FU
indicator's F and NRI bits plus the FU header's type, and the RTP marker bit
closes an access unit. A sequence-number gap drops the in-flight reassembly, so
loss or reorder never welds two access units together.

`udpsrc` takes the RTP codec and optional geometry hints from its properties
or SDP. Coded video headers supply the actual dimensions, which the source
sends in `CapsChanged` before the affected frame. `encoding-name=VP8` (RFC 7741)
joins consecutive fragments into one coded frame per buffer.

`encoding-name=VP9` (RFC 9628) collects spatial-layer frames until the RTP
marker closes the picture. It adds a VP9 superframe index to multilayer
pictures and announces the highest layer geometry it can read from the key
picture. A sequence gap drops an incomplete picture.

`encoding-name=AV1` or an SDP with an `AV1/90000` rtpmap selects the AV1
depayloader. It rejoins OBU fragments, restores OBU size fields, and emits
one low-overhead temporal unit per buffer. The RTP marker or a timestamp
change closes the unit. A sequence gap drops the in-flight unit.

`encoding-name=JPEG` or SDP payload type 26 selects RTP/JPEG (RFC 2435).
The depayloader reassembles each 4:2:0 or 4:2:2 scan into a
standalone JPEG image. It reconstructs the headers from the JPEG type
and quantization data, retains static tables by SSRC and quality ID,
and preserves restart intervals. Consecutive odd and even fields form one
top-field-first access unit at the odd field's RTP timestamp. A single-field
picture supplies both fields. The source announces the full height and
`FieldPair` alignment, which `jpegparse` preserves and `mjpegdec` uses to
weave alternate rows.

`encoding-name=OPUS` (`RtpEncoding::Opus`), or an SDP whose first mappable
section has an `opus` rtpmap, switches the source to Opus. Each RTP payload goes
downstream as one Opus packet, typed `Caps::Audio { format: Opus, channels: 2,
sample_rate: 48000 }` (the RFC 7587 rtpmap always says two channels, and libopus
decodes a mono packet into stereo). PTS comes from the 48 kHz RTP timestamp, and
an empty payload or a packet too short for its header is dropped. The jitter
buffer, RTCP, NACK, RTX and FEC path is shared: `RtpRecvConfig::encoding` picks
the depayloader and the media clock, and nothing else in the loop depends on the
codec. `width` / `height` are refused in Opus mode.

An SDP whose first mappable section is `mpeg4-generic` AAC (RFC 3640) in
AAC-hbr or AAC-lbr mode switches the source to AAC. The fmtp gives the AU header
field widths and the AudioSpecificConfig, so AAC has no `encoding-name` alone.
`RtpAacDepayloader` reads the AU headers, cuts the data section into access units
stepped one frame apart on the RTP clock, and joins a fragmented unit, which
repeats the whole unit's size in each packet, up to the marker bit. A sequence
gap drops the fragment in flight. Each unit goes out ADTS-framed from the
config, as `rtspsrc` delivers AAC, typed `Caps::Audio { format: Aac }` with the
rate and channels left for the ADTS headers to give. An fmtp with interleaving,
CTS or DTS fields, auxiliary data, a 960-sample frame or a config ADTS cannot
carry is refused. Validated live: ffmpeg's RTP muxer, which puts several frames
in a packet, and gst's `rtpmp4gpay` both arrive frame for frame.

`MP4A-LATM` AAC (RFC 6416), what gst's `rtpmp4apay` and so gst's
`rtspclientsink` send, is read when the fmtp has `cpresent=0` and a `config`
holding the StreamMuxConfig (audioMuxVersion 0, one program of one layer). The
AudioSpecificConfig inside it starts on bit 15 and is copied out to a byte
boundary. `RtpLatmDepayloader` joins packets up to the marker bit into one
AudioMuxElement and cuts it into frames by their PayloadLengthInfo, stepped one
frame apart on the RTP clock, then ADTS-frames each as the RFC 3640 path does.
A sequence gap drops the element in flight. The StreamMuxConfig in band
(`cpresent=1`, the RFC default) is refused.

`RtpDepayloaderElement` (`rtpdepayloader.rs`, `udp-ingress` feature) is the
standalone depayloader, registered as `rtph264depay`, `rtph265depay`,
`rtpopusdepay`, `rtpmp4gdepay`, `rtpmp4adepay`, `rtpvp8depay`, `rtpvp9depay`,
`rtpav1depay` and `rtpjpegdepay`, with gst-plugins-rs `*depay2` names as aliases.
It takes `Caps::Rtp` and runs the same `RtpDepayloader` as `udpsrc`, the
encoding coming from `RtpEncoding::from_rtp_caps`. The AAC formats need the
clock rate and `fmtp` in the caps, so they follow a payloader rather than a
gst caps string, which carries no `fmtp`. `rtpmp4gpay` knows the `fmtp` with its
first frame, so caps that name the payload format without one are accepted and a
packet ahead of the `fmtp` is an error. A frame's PTS is the first
packet's PTS plus the RTP clock's advance since it, so `pcapparse` output stays inside
its segment. A new SSRC, or a sequence number 100 or more behind, starts that over.
Repeated and late packets are dropped, as gst's `max-reorder` does, and the end of the
stream closes an H.264 or H.265 access unit whose marker bit was left off
(`m3190_rtp_depayload_capture`). RTP has no decode times, so
`RtpDecodeTimes` makes them for H.264, H.265 and H.266 in the depayloaders, `udpsrc`,
the RTSP server sources and `rtspsrc`. A frame decodes when the last frame known to be
next on screen is shown, which `PresentationOrder::prompt` finds. No frame is held, and
frames sent in order decode at their PTS (`m3193_rtp_decode_times`). `udpsrc caps=application/x-rtp,...`
pushes each datagram as it arrives, so this path has no jitter buffer, RTCP or
NACK. Those stay in `udpsrc`'s RTP mode, since the runner ticks only fan-in
elements on a deadline and a one-in one-out element cannot release held
packets on time.

### Socket reads

`UdpReceiver` (`udprecv.rs`) reads the socket for `udpsrc` and the RTP ingest
loop that `udpsrc` and the RTSP server sources share. It reads up to
`batch-size` datagrams per wakeup through `quinn-udp` (`recvmmsg` on Linux,
Android and the BSDs). With `allow-gro` the kernel merges consecutive equal-size
datagrams from one sender into one buffer, and the reader splits it at the
segment stride. Each buffer then has room for 64 datagrams of `mtu` bytes.
`mtu` defaults to 65507, the largest IPv4 UDP payload, instead of gst's 1500,
so no datagram is ever truncated, as with gst's C `udpsrc`. Linux kernel receive
timestamps (`SO_TIMESTAMPNS`) are wall-clock time, so a datagram's age on that
clock is subtracted from the monotonic clock to give its `arrival_ns`.

`source-filter` drops datagrams by sender, its host names resolved when the
socket binds, and an inclusive filter on a multicast group also joins only those
senders (source-specific multicast), as gst's `udpsrc2` does. An
`a=source-filter` in the `sdp` property (RFC 4570) sets the same filter, the
media-level line replacing the session-level one. `multicast-iface`
lists interfaces to join the group on. With exactly one the socket is also bound
to it (`SO_BINDTODEVICE`). Binding, port reuse and the group joins live in
`udpsocket.rs`, shared with `udpsink`, the RIST links and `PtpClient`. Every
socket bound there has `IP_MULTICAST_ALL` off on Linux, so it receives only the
groups it joined itself. Linux and macOS apply `IP_MULTICAST_LOOP` to the
sending socket and Windows to the receiving one, so `loop` is a `udpsink`
property except on Windows, where it is a `udpsrc` property. `timeout` posts
`BusMessage::ReceiveTimeout`, gst's `GstUDPSrcTimeout`, each time that long
passes with no datagram. The quiet time is kept in the receiver, since the RTP
loop drops a pending read at every jitter or report deadline. Raw mode
keeps one buffer per datagram unless `preserve-packetization=false`, which joins
each read batch into one buffer. `udpsrc2` is an alias for `udpsrc`.

### Jitter buffer, RTCP, NACK, RTX, FEC and RED

Between the socket and the depayloader sits a sans-IO jitter buffer
(`rtpjitter.rs`, `RtpJitterBuffer`). It orders packets by an extended sequence
number, the 16-bit RTP sequence unrolled to a monotonic counter so wraparound is
handled, releases them in order, holds a gap only until its predecessors fill or
a bounded deadline elapses and then declares loss, and drops duplicates and
too-late packets. Five consecutive packets older than the buffer depth, as gst's
`rtpjitterbuffer` counts them, mean the sender restarted its sequence numbers on
the same SSRC: the buffer restarts on them and the receiver rebuilds its
per-sender state, continuing the timeline as it does when the SSRC changes.

Video access units wait for a keyframe at the start and after every declared
loss, since the pictures in between reference ones the decoder never got. While
video waits and RTCP is on, the receiver sends an RFC 4585 picture loss
indication to the sender once a second. `wait-for-keyframe=false` passes those
pictures through, for a stream with no keyframes such as periodic intra refresh,
and `request-keyframe=false` stops the indication. `rtspsrcn` drops video the
same way after a frame retina reports loss before.

RTCP (`rtcp.rs`) is sans-IO RFC 3550 SR, RR and BYE plus RFC 4585 Generic NACK,
with `ReceptionStats` carrying loss fraction, cumulative loss and interarrival
jitter. `UdpSrc` reads RTCP on `rtcp-port`, by default the port after its RTP
port as gst and ffmpeg send it, and also muxed on the RTP port (RFC 5761).
`rtcp-port=0` reads only the muxed RTCP. A source built on a caller's socket
(`from_socket`) defaults to muxed only. Feedback goes out from the RTCP port to
the address the sender's RTCP comes from, and before any arrives to the port
after the sender's RTP port. A sender report already received is read before
the RTP behind it. `UdpSrc` sends
periodic receiver reports and requests each detected gap through RIST's
`NackScheduler` on GStreamer `rtpjitterbuffer`'s timing before it has measured
jitter and RTT: first after 20 ms, so a reordered packet is not requested, then
every 40 ms or more, as many times as fit in the jitter hold. `UdpSink` honours
those NACKs from its send history. A retransmit arriving inside the
jitter hold window heals the gap before it is declared lost, so the loop
recovers packet loss end to end.

RFC 4588 RTX (`rtx.rs`) wraps a NACK resend in a distinct payload type and SSRC
with the original sequence prepended (`UdpSink::with_rtx`, `UdpSrc::with_rtx`),
which stays unambiguous under heavy loss. ULPFEC (`ulpfec.rs`, RFC 5109) adds
feedback-free recovery: the sender XORs each group of media packets into a
repair packet (`with_fec`), and the receiver reconstructs a single per-group
loss from the repair plus the survivors and injects it into the jitter buffer.
That costs no round trip, which is the better fit for one-way or high-RTT
paths. NACK, RTX and FEC compose.

`udpsrc encoding-name=OPUS red-payload-type=116` receives RFC 2198 RED on the
configured dynamic payload type. It unwraps the primary and preserves its RTP
header extensions. Redundant audio blocks of the primary's payload type fill
pending jitter-buffer gaps when the surrounding primary timestamps place them
on an exact constant-cadence sequence slot. Once two adjacent packets have
arrived, their timestamp step must match that cadence, since Opus DTX keeps
sequence numbers contiguous across a timestamp jump. Blocks with another
encoding or an ambiguous sequence position are skipped. ULPFEC or FlexFEC
wrapped in RED, as libwebrtc sends it, feeds the FEC decoder and holds its
sequence slot without reaching the depayloader. The codec is set through the
ordinary `encoding-name` or SDP configuration.

`UdpSrc` stamps PTS as running time on the `ClockSync` the runner hands it: the
frame's local instant minus the base time, so several `udpsrc` elements share
one pipeline timeline, as gst's `udpsrc` does. A late sender report moves the
track as it does for RTSP ingest.
Run without a runner, `udpsrc` starts at PTS zero on its first frame.
Validated against ffmpeg sending H.264 and Opus to two `udpsrc` with the audio
delayed 500 ms: the recorded offset matches the delay less Opus's 6.5 ms
lookahead within 1 ms, where arrival times alone give 0 ms.

### Per-frame identity

A frame's identity is its capture time, the `WallClockMeta` it carries. Over
RTP it rides two RFC 8285 header extensions, each a 64-bit NTP time: WebRTC's
`abs-capture-time` and RFC 6051's `ntp-64`, which GStreamer's `rtphdrextntp64`
maps to a `timestamp/x-ntp` reference timestamp meta. A session picks the ids
with the `abs-capture-time-id` and `ntp-64-id` properties on the payloaders and
`udpsrc`, or through the `a=extmap` lines of the SDP given to `udpsrc`. Either
extension can run alone.

UDP and RTSP RECORD ingest can place a track from an NTP-64 stamp before RTCP
arrives. The first synchronization timestamp ties the sender clock to local
monotonic time, shared by the tracks in one RECORD session. A track with no
sender report or NTP-64 stamp starts on arrival time and moves onto the sender
timeline when a synchronization timestamp becomes available. Absolute capture
time takes precedence for `WallClockMeta` when both extensions are present.

RTSP carries both extensions too. `rtspclientsink` takes the same two
properties and writes one `a=extmap` line per id into each video section of its
ANNOUNCE, and the RTSP server ingest reads the ids from the H.264 section of the
ANNOUNCE it receives. The WebRTC elements carry `abs-capture-time` only, with no
property: every `RtcConfig` maps it, and str0m takes the peer's id from its SDP.
They do not carry `ntp-64` because str0m has no public writer for an extension
outside its own list. str0m converts the time through `f64` seconds, so it
arrives within a microsecond.

The wire code is in `g2g-core`'s `rtp` module, so the MCU and every packetizer
share it. `RtpHeader::write_with_extensions` writes the one-byte form when
every id is 14 or below and the two-byte form otherwise.
`RtpHeader::find_extension` reads both forms, and an element that overruns its
block rejects the whole block. `CaptureTimeExtensionIds` turns the ids into
elements on send and back into an NTP time on receive. The NTP conversion
rounds the fraction up on write and to the nearest nanosecond on read, so a
time crosses to and from GStreamer, which rounds down both ways, unchanged.

The payloader stamps the first packet of each access unit, as `rtphdrextntp64`
does by default. The time is the frame's `WallClockMeta` when it has one,
otherwise the moment the frame entered the sender's pipeline (`arrival_ns`)
read on the Unix clock. The shared receive loop reads the extension off each
packet and attaches a `WallClockMeta` to the access unit with the same RTP
timestamp. `ffmpegdec`, `nvdec`, `vulkanvideodec`, the AV1
decoders and the platform decoders key each input's metadata and arrival time
by PTS in `DecoderInputs` and put them on the picture that PTS decodes
to, so the capture time survives a software or hardware decode.

The graph runner's sink arm reports on every frame that carries a
`WallClockMeta`, whatever the sink. A capture time already seen among the last
64 frames is a duplicate. A step to the next capture time of at least one and a
half frame periods counts the frames missing from it as lost, where the frame
period is the median of the last 16 steps, and a late frame that fills a gap
takes one loss back. Latency is the Unix clock after the sink's `process()`
returns minus the capture time, so it needs the two hosts' clocks in sync (NTP
or PTP). Once a second and at end of stream the arm posts
`BusMessage::FrameIdentity` with the cumulative frame, loss and duplicate
counts and that interval's latency minimum, mean and maximum. `g2g-launch -v`
prints it and the tooling JSON carries it as a `frame-identity` event.

## RTMP

`RtmpSrc` (`rtmpsrc.rs`, `rtmp` feature) accepts one RTMP publisher, ffmpeg or
OBS pushing `rtmp://host/app/key`, over TCP and streams the result downstream as
`Caps::ByteStream{Flv}`, so the chain is `RtmpSrc -> flvdemux -> h264parse`.
The protocol is sans-IO (`rtmp.rs`, `RtmpSession`): the simple non-digest
handshake publishers fall back to, the chunk-stream reassembly with
per-chunk-stream header inheritance and `Set Chunk Size`, and the AMF0
`connect` / `createStream` / `publish` command flow, where the session emits the
Window-Ack, Set-Peer-Bandwidth, `_result` and `onStatus` replies. An RTMP audio
or video message payload is exactly an FLV tag body, so the session reframes the
messages into an FLV byte stream that the existing `flvdemux`
([containers.md](containers.md)) recovers the H.264 and AAC access
units from. Scope is one publisher, one stream, H.264 plus AAC, AMF0.

`RtmpSink` (`rtmpsink.rs`, `rtmp` feature) is the inverse. It connects out to an
RTMP server and publishes an incoming FLV byte stream, so the chain is
`flvmux ! RtmpSink location=rtmp://host/app/key`. The protocol is sans-IO
(`rtmp.rs`, `RtmpPublisher`), the mirror of `RtmpSession`: it sends C0 and C1,
drives the `connect` / `createStream` / `publish` command ladder off the
server's `_result` and `onStatus` replies, then splits the FLV stream back into
tags and reframes each as an RTMP audio, video or data message, the tag body
being the message payload. Both directions share one `ChunkReader` and one
fragmenting `write_message` writer, so the publisher and the session are true
inverses rather than parallel re-implementations. The element opens the socket
lazily on the first buffer, after `flvmux`'s header, and drives the publish
ladder before sending media. It is validated sans-IO by pitting the publisher
against the server session, where an access unit survives the RTMP round trip.
Live publish to a real endpoint is operator-validated.

With `location` set, `RtmpSrc` is instead a play client, as gst's `rtmpsrc` is:
it connects to the server and plays that stream, so `rtmp://host/app/stream !
flvdemux` pulls. `RtmpPublisher` and `RtmpPlayer` share one `RtmpClient` that runs
the handshake, the `connect` and `createStream` commands, the window
acknowledgements and the ping replies. The player then sends `play` and a Set
Buffer Length, writes audio, video, `onMetaData` and the tags inside aggregate
messages into the FLV stream, and ends on `NetStream.Play.Stop` or
`NetStream.Play.UnpublishNotify`. `address` and `port` configure only the
listener, so setting them together with `location` is refused. Play is validated
against ffmpeg serving a stream (`-listen 1`) in `rtmp_ffmpeg_interop`.

Both halves also speak the HMAC-SHA256 "genuine FMS / FP" digest handshake that
strict CDNs require (`rtmphandshake.rs`). `RtmpPublisher` sends a digest C1 and
response C2 by default and `RtmpSession` answers and validates it, each falling
back to the simple handshake against a non-genuine peer.

Window-acknowledgement back-pressure runs in both directions. `RtmpSession`
emits an `Acknowledgement` every Window-Ack-Size bytes received
(`with_window_ack_size`), and `RtmpPublisher` tracks the server's window against
the acknowledged sequence and exposes `throttled()`, on which `RtmpSink` blocks
feeding media, so a slow server back-pressures the pipeline instead of bloating
the socket buffer. Ingest is validated against a real peer
(`rtmp_ffmpeg_interop`, ffmpeg publishing into `RtmpSrc`).

## Icecast

`IcecastSink` (`icecastsink.rs`, `icecast` feature) is a source client for an
Icecast server, after gst-plugins-rs's `icecastsink`, with its properties
(`location`, `timeout`, `public`, `stream-name`, `auto-reconnect`). It sends
`PUT <mount>` with Basic credentials from the URL, `Content-Type`,
`Ice-audio-info`, `Ice-public`, `Ice-name` and `Expect: 100-continue`, then
writes the encoded stream once the server answers 100 or 2xx. `ice+https` runs
the same exchange over rustls, verified against the OS roots. Input is MP2 or
MP3 frames, ADTS AAC, FLAC frames, or an Ogg byte stream. gst reads FLAC and Ogg
stream headers from caps. g2g caps carry none, so the sink keeps FLAC's leading
`fLaC` frame and, for Ogg, holds the stream until the first page with a
granule position other than 0 or -1. The pages before it are the headers, and
their identification header gives the channels and rate for `Ice-audio-info`.
With `auto-reconnect` (the default) a failed write drops that buffer, posts a
`Warning`, and the next buffer reconnects and resends the headers first. It is
validated against Icecast 2.4.4 for every input format (`m2136_icecastsink`,
ignored, `G2G_ICECAST_SOURCE_URL`), each mount read back by ffprobe. `ice+https`
has not been run against a TLS server.

## RTSP server

`RtspServerSink` (`rtspserversink.rs`, `rtsp-server` feature) hosts the server
side of RTSP. A player connects over TCP, runs OPTIONS, DESCRIBE, SETUP and
PLAY, and the sink streams the pipeline's H.264 to the player's negotiated UDP
port as RTP, reusing `RtpH264Packetizer`. The protocol is sans-IO
(`rtspserver.rs`, `RtspResponder`, `RtspRequest::parse`, `sdp_h264`): a
per-session state machine answering each method and returning an `RtspEvent`
(`Setup{client_rtp_port}`, `Play`, `Record`, `Teardown`) that the element acts
on. It also speaks the publisher path, ANNOUNCE and RECORD, served by the
receive-side `RtspServerSrc`.

The sink is multi-client, each player getting its own RTP session broadcast per
frame. A frame with no PLAYing player is dropped, so a player starts at the frame
current at its PLAY, as gst-rtsp-server does for a live source. Either transport
works: unicast UDP or TCP-interleaved, `$`-framed on the
control connection and validated against `ffmpeg -rtsp_transport tcp`. During
PLAY the sink runs RTCP and keepalive: periodic RFC 3550 sender reports per
player, over UDP from the socket adjacent to the RTP one so the advertised
`server_port` pair is real, or `$`-framed on the RTCP channel, a BYE at EOS, and
a session timeout advertised as `Session: id;timeout=N` at SETUP. A player is
reaped when it is silent past the timeout on both the control channel
(GET_PARAMETER, OPTIONS) and RTCP, whose receiver reports arrive `$`-framed
mid-stream on an interleaved control connection and are consumed there.
Validated end to end over loopback: handshake, RTP recovery, SR delivery on both
transports, RR-extended lifetime, and silent-client reap.

Linked on several pads (`v ! s.sink_0  m ! s.sink_1  rtspserversink name=s`),
the sink serves one track per pad, each H.264 or ONVIF metadata
(`vnd.onvif.metadata/90000`) by the caps its pad configures with, in pad order in
the SDP. Each track has its own RTP/RTCP socket pair, SSRC (`ssrc` plus the pad
index) and sequence numbering per player. The responder routes each SETUP to a
track by `a=control` as it does for a publisher's ANNOUNCE, and PLAY starts every
track the player SETUP. A metadata document is split across packets with the
marker on the last, as RFC 6597 does KLV. Only H.264 waits for a player's first
keyframe, and while a playing player waits the sink posts `ForceKeyframe` on
that pad's `ReverseChannel`, which reaches the encoder upstream. The PLAY reply's `RTP-Info` names each SETUP track by its URL with
`seq=0` and one `rtptime`, the RTP timestamp of the newest frame sent on any
track, which every track's timestamps share, so a player that starts the
metadata before the delayed video still puts both on one timeline. The
`Content-Base` is the request path with a trailing slash, as gst-rtsp-server
sends, since RTP-Info separates its fields with `;`. Sender reports of every track map PTS to wall clock through one
`PtsWallClock`, fixed by the first frame's `WallClockMeta`, else the time of day,
and each report names the instant of the 90 kHz tick its RTP timestamp rounds
to, so a receiver rebuilds the same wall clock for a picture and for the
document describing it. gst's `rtspsrc` with `rtponvifmetadatadepay` plays both
tracks over UDP and TCP-interleaved.

`RtspServerSrc` and `RtspServerSrcN` record what a publisher sends. The
handshake (`rtspingest.rs`) binds an RTP/RTCP UDP socket pair for each track the
ANNOUNCE lists, and the responder routes each SETUP by its URL to the track whose
`a=control` it names. A lone track matches any URL, and an unknown control gets
a 404. Each output pad records the first SETUP track of its format.
`rtspserversrc` takes video on pad 0 and, when a second pad is linked, the first
AAC track (`mpeg4-generic` or `MP4A-LATM`) on pad 1 as ADTS. `rtspserversrcn`
gives each publisher one video pad, or with `audio=true` a video pad and then an
AAC pad, so publisher k records on pads 2k and 2k+1. Its `max-sessions` counts
publishers, so the pad count does not depend on which of the two properties is
set first. Tracks no pad records are SETUP and their packets
dropped, where gst-rtsp-server refuses an ANNOUNCE whose stream count differs
from its media.

The tracks of one session share a timeline (`SessionTimeline` in `rtprecv.rs`).
The session's first RTCP sender report fixes the offset between the publisher's
wall clock and local monotonic time, each track maps its RTP timestamps through
its own latest report, and the session's first frame is PTS zero. A track with
no report before its first frame is placed by its arrival time until its first
report arrives, and the frames after that report are placed by it, as gst's
`rtpbin` does with `rtcp-sync=always`. Moving forward leaves a gap. Moving back
drops frames until their PTS passes the last one emitted. Frames from before the
session's first frame are dropped. ffmpeg sends a report before each track's
first RTP packet. A UDP track reads a waiting report before its RTP, but the two
ports wake separately, so the report can still be read after the packet.
Validated against ffmpeg publishing video and AAC over UDP and TCP-interleaved
with the audio delayed 500 ms by `-itsoffset`: the recorded offset matches
within 2 ms. gst's `rtspclientsink` sends its first report 1 to 2 s after its
first frames, so those frames are placed by arrival time.

## RTSP publishing

`RtspClientSink` (`rtspclientsink.rs`, `rtsp-client-sink` feature) is the
client side of RECORD, gst's `rtspclientsink`: a terminal fan-in with one
`sink_%u` request pad per stream. It takes encoded H.264, H.265, AAC and Opus
and payloads them itself (`rtppay.rs`), so a launch line links the encoder
straight to it. Retina has no RECORD, so the handshake is hand-written: the
sans-IO `rtspclient.rs` numbers requests, keeps the session id, parses
responses and answers a 401 with Basic or MD5 Digest, and the element drives
OPTIONS, ANNOUNCE, one SETUP per pad and RECORD over tokio, then TEARDOWN once
every pad has ended.

The ANNOUNCE needs each stream's parameters, so frames are held until every pad
has delivered its first one: H.264 / H.265 parameter sets from the first access
unit, the AAC AudioSpecificConfig from its ADTS header or leading config frame,
the Opus channel count from the caps or the first packet. The SDP is built by
the writer side of `sdp.rs`, which the RTSP server's DESCRIBE shares. Media goes
TCP-interleaved on channel `2 * pad`, or over UDP from a bound even/odd port
pair per stream. `protocols` lists the transports to try at the first SETUP, and
the rest of the session keeps the one that succeeded. Server RTCP arriving on
the control connection is read and dropped before every frame so it cannot fill
the socket.

Each stream sends an RTCP sender report, with an SDES CNAME shared by the
session's streams, after its first frame and then every `rtcp-sr-interval`
(5 s), spread over 0.5 to 1.5 times the interval as RFC 3550 does. The report's
NTP time is the wall-clock time of PTS zero, fixed when the session starts, plus
the frame's PTS, so a player lines the streams up by PTS. Reports go out on
channel `2 * pad + 1` or to the server's RTCP port. A task spawned for each
session sends the reports and keepalives that fall due between frames and
drains the control connection, so a stalled upstream still keeps the session.
The task and the element share the session behind a `tokio::sync::Mutex`. It
sleeps until the
next due report or keepalive, but no longer than half the report interval,
which is the soonest a report made due by a frame sent meanwhile can fall due.

An `rtsps://` location, default port 322, runs the control connection and its
interleaved media over rustls (`tlsstream.rs`, shared with `icecastsink`). The
server's certificate must chain to a root the operating system trusts, or to one
in the `tls-ca-file` PEM. `tls-validation-flags` is gst's property with two of
its values: `validate-all`, and `no-flags` or `0` for a server with a
self-signed certificate. RTP over UDP is not encrypted, so `protocols` with
`udp` in it fails an `rtsps://` publish.

With `do-rtsp-keep-alive` (on by default) the session is kept alive the way gst
does it: a GET_PARAMETER, or an OPTIONS when the OPTIONS answer does not list
GET_PARAMETER, goes out ahead of the `Session: id;timeout=N` timeout (60 s when
the server names none), 5 s early from a 20 s timeout, 20% early from 5 s and
1 s early below that, and never more often than once a second. Its answer is
dropped with the server's RTCP. mediamtx keeps a RECORD session
alive on the media alone, so the keepalive matters only for servers that count
RTSP requests.

`reconnect=N` (0 by default, gst's `rtspclientsink` has no reconnect) makes a
lost session non-fatal: a failed send, a closed control connection or a failed
first publish drops frames while the session task retries the whole OPTIONS to
RECORD handshake, with the `reconnect-backoff` doubling up to
`reconnect-backoff-max` from the `ReconnectPolicy` `rtspsrc` uses. The task
sleeps out the backoff itself, so a session lost while upstream is stalled is
back before the next frame. The budget of N starts again with each loss, the
new session keeps the first session's NTP time of PTS zero, and a video pad
sends nothing on it until a keyframe. When the budget runs out the next frame
or EOS fails the element. Errors a retry cannot fix, a bad `location` or an AAC
access unit too large for RTP, fail it at once. `rtspsrc` and `rtspsrcn` share
`ReconnectState` and also give each loss the whole budget once the session
before it carried media.

Validated against mediamtx 1.21: ffprobe, ffmpeg and gst `rtspsrc` decode the
published streams back over both transports and both auth schemes, its API
counts the sender reports in `inboundRTCPPackets`, and a `podman restart` of the
server is followed by a new publishing session within a second, also while the
source sends nothing. The tests run
against `RtspServerSrc` and a scripted recorder. mediamtx also records an
`rtsps://` publish, which ffmpeg reads back over RTSPS. gst's `rtspsrc` cannot
read any stream from mediamtx 1.21 over RTSPS, ffmpeg's included: mediamtx
refuses the MIKEY key type (TEK+SALT) in its SETUP with a 400.

## SRT

`SrtSink` (egress) and `SrtSrc` (ingress, `srt` feature) carry
an MPEG-TS byte stream over UDP with SRT's reliable but low-latency ARQ, the
contribution-link transport. The protocol is sans-IO (`srt.rs`): the 16-byte
packet header plus data and control wire codec (HSv5 HANDSHAKE with the
HSREQ-latency and Stream-ID extensions, ACK, NAK loss report, ACKACK,
KEEPALIVE, SHUTDOWN), the caller and listener handshake driver (`SrtHandshake`,
induction to conclusion with a listener cookie challenge), and the ARQ pair
`SrtSender` and `SrtReceiver`. The sender buffers and resends on NAK with the
retransmit flag and the original timestamp, and the receiver reorders by wrap-aware sequence, NAKs gaps,
and delivers in order, the same shape as the RTP jitter and NACK path.
`SrtSrc` sends full ACKs that report its free receive buffer: libsrt sets its
flow window from that field and shrinks it on every light ACK, so a caller fed
only light ACKs stops sending after one window.

`SrtReceiver` drops what a live sender has given up on, as libsrt's receiver
does with TLPKTDROP: once a packet past a gap is due under TSBPD, it is released
and the missing packets before it are dropped. A DROPREQ that covers the
delivery cursor moves the cursor past the dropped range. A loss of 8192 packets
or more, the whole receive buffer, leaves nothing buffered and every later packet
out of range. libsrt breaks the connection there, and `SrtReceiver` goes on from
the first two far packets in a row, so one stray packet moves nothing. TSBPD times are computed
from the 32-bit microsecond sender timestamp relative to the last released
packet, so the 71-minute wrap does not make every later packet due at once, and
the local time since that packet picks how many wraps a pause in data crossed.
Each ACKACK is a drift sample, as in libsrt: its arrival time against the time
its timestamp is scheduled for, less half the RTT change since the first sample.
Every 1000 samples the average delays later deliveries, with anything past 5 ms
moved into the schedule base.
`SrtSrc` NAKs a new gap when the packet after it arrives and resends the whole
loss list every half RTT plus four RTT deviations, at least 20 ms, libsrt's
live-mode NAK report period. It measures RTT from the delay between each full
ACK and the ACKACK that echoes its number, smoothed as libsrt does, and reports
it in its ACKs. `SrtSink` answers each full ACK with an ACKACK stamped with the
microseconds since the handshake, which a libsrt receiver also reads for clock
drift as `SrtSrc` does. Its handshake reply
carries libsrt's listener flags (TSBPD both ways, too-late drop, periodic NAK
report, and the retransmit bit when the caller offers it), so a libsrt caller
drops packets it has given up on and marks its retransmissions. With
`lossmaxttl`, a gap from a caller that marks retransmissions waits that many
packets for a reordered packet before its NAK. As in libsrt, the wait starts at
`lossmaxttl`, drops by one after 50 packets in a row arrive in order or after 10
reordered packets arrive with more than 2 packets of their wait left, and rises
to the distance of a late packet without the retransmit bit. The periodic report
still names a held gap.

`SrtSrc` listens by default and `SrtSink` calls by default. Both call with
`mode=caller`, listen with `mode=listener` and meet a peer with
`mode=rendezvous`, where both sides send to each other and libsrt's cookie
contest picks the side that sends the HSREQ. A listener echoes the caller's
initial sequence number in its conclusion and both directions start from it,
as libsrt does. A listening `SrtSink` holds its first frame until a caller
completes the handshake, as gst's srtsink does with `wait-for-connection`, and
sends under the key the caller made. A rendezvous `SrtSink` sends under the
initiator's key, its own when it wins the contest. Both elements take
gst's `uri`: `srt://host:port` calls, `srt://:port` listens, `?mode=` overrides
that, and the query options g2g applies (`localaddress`, `localport`,
`latency`, `passphrase`, `pbkeylen`, `streamid`, `lossmaxttl`) set the
matching properties. Any other libsrt option fails the property set instead of
being ignored. The host a caller calls or a rendezvous meets may be a name,
resolved again on every call, so a reconnect follows a DNS change. A calling or
rendezvous `SrtSrc` binds its socket on the first call, in the resolved
address's family unless `localaddress` names one. A listener binds an address,
never a name. A calling or rendezvous `SrtSrc` with `auto-reconnect` calls again 1 s after a
failed call or a lost connection, as `SrtSink` does. A listening `SrtSrc` with
`streamid` or `pbkeylen` set answers a caller with another stream id or key
length with libsrt's rejection codes (`SRT_REJX_NOTFOUND`, `SRT_REJ_UNSECURE`),
so a libsrt caller fails at once. A listener of either element also rejects a
caller with another passphrase (`SRT_REJ_BADSECRET`) or with one where the other
end has none (`SRT_REJ_UNSECURE`). A rejected caller is not the one connection of
an `SrtSrc` without `keep-listening` or an `SrtSink` without `auto-reconnect`: both
wait for the next caller, as gst's do. A caller that receives a rejection stops
calling instead of waiting out its 8 s handshake deadline.

On a SHUTDOWN `SrtSrc` delivers the packets TSBPD still holds at once, in
order, skipping gaps no sender will fill. A libsrt sender shuts down right
after its last packet, and libsrt's receiver and gst's srtsrc drop that last
latency's worth.

Both ends apply the larger of the two latencies in the handshake. `SrtSrc`
reports it as its latency once a caller connects.

Each connection has its own random socket id. A conclusion from the address of the
connected peer with another socket id means that the peer restarted: a listener
answers it and starts over with the new sequence numbers and key, `SrtSrc` behind
a `Flush` and only with `keep-listening`. A rendezvous meets again instead.

`SrtSrc` ends a connection after 5 s without a packet from the peer, libsrt's
`SRTO_PEERIDLETIMEO` default, and fails the run with a network error, where gst's
listener posts a warning and ends the stream. With `keep-listening`, a SHUTDOWN or
an idle peer instead sends `Flush` downstream and returns to the listener
handshake, and `tsdemux` continues the timeline across the next caller's stream.

`SrtSink` drops its connection on a socket error, a SHUTDOWN, or after the same
5 s without a packet from the peer and, with `auto-reconnect` (default on, as
gst's srtsink), connects again on the next frame, dropping frames until a
handshake completes and waiting 1 s after a failed one. A listening `SrtSink`
waits for the next caller instead. Between frames a task of `SrtSink` answers the
peer's packets, so a loss right before a pause is still resent, and sends a
KEEPALIVE after 1 s without another packet, as libsrt does. The caller resends an unanswered
handshake packet every 250 ms, as libsrt does, so a call made during an outage
completes as soon as the link returns. Packet timestamps count from the first
frame of each connection, because a listener schedules TSBPD from the start of
the call and holds packets stamped minutes ahead. They follow the running time of
the frames, so they go on over a loop. A frame whose time is not past the last
timestamp, as every frame of `tcpclientsrc` or `udpsrc` with MPEG-TS, gets the time
since the first frame was sent: with a constant timestamp the receiver finds each
packet due on arrival and skips every gap.

On EOS `SrtSink` waits until the peer has acknowledged every packet, then one
latency plus however far the last timestamp ran ahead of the clock, before it
sends SHUTDOWN to the peer's socket id. A libsrt receiver drops the packets
TSBPD still holds when SHUTDOWN arrives, so gst's srtsink loses its tail on EOS. The
acknowledgement wait gives up after the 5 s peer idle timeout.

Validated g2g to g2g end to end over a lossy loopback: handshake, data, and a
dropped packet recovered via NAK. The wire format follows the SRT draft so
real-peer interop is the design target. AES-192 and AES-256 encryption
(`pbkeylen`),
mid-stream key rotation (`with_key_rotation`), the TSBPD timing model, and
live-mode congestion control and pacing (`with_max_bandwidth`) are in place. A
rotated key's KM message is retransmitted until the peer answers with a KMRSP,
so a rekey survives KM-packet loss. Real-peer interop with libsrt and ffmpeg is
validated for the full matrix by the ignored `srt_ffmpeg_interop` test, which
needs ffmpeg built with libsrt: both directions, ffmpeg caller into `SrtSrc`
listener and `SrtSink` caller into an ffmpeg listener, across plaintext,
AES-128, AES-192 and AES-256, and a listening `SrtSink` to an ffmpeg caller.
The rendezvous tests meet gst's srtsink and srtsrc, since ffmpeg's rendezvous
binds the address it calls and cannot run on loopback. `srt_loopback` covers a
listening `SrtSink` and both rendezvous roles g2g to g2g in CI.

## Fallback switching

`fallbackswitch` is `input-selector` with the choice made for it. Input 0 is the
primary and each higher index the next fallback, so the input index is the
priority until `sinkN-priority` says otherwise. gst defaults a request pad's
`priority` to its pad serial and g2g defaults input N's to N, the same order. A
lower number is preferred and ties go to the lower index. gst spells it on the
request pad (`sink_1::priority`), which a `&'static` property table has no room
for, so g2g flattens it into the element's own table for inputs 0 to 7, the
convention `compositor`'s `sinkN-xpos` already uses. A switch with more inputs
sets the rest at construction. The best-priority input is also the one the
startup hold waits for, where gst tests literally for priority 0 and so holds the
output for a whole timeout when every pad was given a nonzero priority.

An input is healthy while it delivered a `DataFrame` within `timeout` plus
`latency` nanoseconds. `latency` is the slack an upstream running late is
allowed and what the element reports to the pipeline latency query, live, so
downstream buffers it. The lowest-index healthy input is forwarded, frames on
the rest are dropped, and when none is healthy the current input keeps the
output rather than blanking it. Health is re-checked on every arriving packet
and on the tick the element declares, `tick_interval_ns` being the timeout, so a
primary going silent is noticed while the other inputs are quiet too.

- `immediate-fallback=false` holds a lower-priority frame until the primary has
  had one stall window from the first frame the element saw
- `auto-switch=false` hands the choice back to `active-pad`
- `stop-on-eos` ends forwarding when any input ends
- `min-upstream-latency` floors what the fold reports for the branches feeding
  the switch, which is how a run makes room for an input slower than the ones it
  negotiated at startup. gst carries it on the aggregator base class and g2g on
  `MultiInputElement`, so any fan-in can raise it.

A switch re-announces the new input's caps downstream when they differ from the
last ones emitted, since the branches negotiate independently. The element is
`std`-only, because the health rule measures against the process monotonic
clock.

### fallbacksrc

`fallbacksrc uri=X` is the launch macro over the switch, flattened at parse time
like `uridecodebin`: the URI's source auto-plugged to raw on input 0, and on
input 1 the decode chain of `fallback-uri` or of an application-built fallback
source, or else a dummy generator, `videotestsrc pattern=black` or `audiotestsrc wave=silence` behind a
`clocksync`. Neither test source is live by default, so without the pacer the dummy would
run as fast as the CPU allows. `timeout` and `immediate-fallback` pass through to
the switch, and a `name=` names the switch, so a line can hang a further branch
off it by pad reference. Inline, the expansion is single-stream, as
`uridecodebin`'s is: `enable-video` and `enable-audio` say which kind the decode
chain may reach, video first. The dummy carries its own geometry rather than the
main stream's, which is not known until the main branch negotiates, and the
switch's caps re-announcement is what carries that difference downstream.

### Multi-stream fan-out

A `fallbacksrc uri=X` that is the whole pipeline instead carries every kind the
container holds, the way a lone `playbin` fans out. The split is the same one
`playbin` draws and for the same reason: the multi-stream form has an output per
kind and a launch line has no way to name a second one, so only the form with
nothing downstream of it can take it.

The URI is probed by a `Registry::register_uri_fanout` hook, the open-ported
sibling of the `playbin` hook. Where that returns a graph already closed on its
own sinks, this returns the byte source, its rebuild, the multi-output demuxer,
and each port's caps and `StreamType`, because a `fallbackswitch` has to sit
between every port and its sink. What produces the ports is either a restartable
byte source feeding one demuxer or, for a session protocol, one restartable
multi-output source with nothing after it: an RTSP stream's video and audio
tracks come off one `DESCRIBE`, so there is no byte stream to demux.

Each port gets its own decode chain into input 0 of its own switch, its own
fallback on input 1, and its own automatic sink: `autovideosink`, or
`audioconvert ! audioresample ! autoaudiosink`, the tail that fixes one PCM
format for the sink while the converters absorb the stream's real channels and
rate. A `fallback-uri` is probed by the same hooks and its matching port feeds
each switch. A kind the fallback does not carry falls back to the dummy
generator.

The switches are named after the keyword with the kind appended, so
`fallbacksrc name=fb` gives `fb-video` and `fb-audio`, and the sources take the
suffixes on the keyword's own name. A kind may repeat: a container carrying two
audio tracks gets two audio branches, and the second and later port of a kind
takes its ordinal too (`fb-audio-1`), so a one-track container's names are
unchanged. Each main port pairs with the fallback port of the same ordinal, so
the second audio track backs the second audio switch rather than every audio
switch backing onto the first.

Hooks are registered for Matroska, MPEG-TS, ISO-BMFF, MPEG program streams, HLS,
RTSP and Ogg, sharing each container's probe with its `playbin` hook. Ogg is
what needs the repeated kind, since every Ogg mapping g2g reads is audio, so a
grouped file's ports are all audio ports. An HLS variant fans out through the
demuxer its packaging needs, `TsDemuxN` for muxed MPEG-TS segments and
`Mp4DemuxN` for fMP4 and CMAF, with the tracks read from the `#EXT-X-MAP` init
segment. A rendition with its own playlist is a second `UriFanout` in
`other_sources`, as an MPD's audio AdaptationSet is. A hook declines a container it does not parse, and
the fan-out declines one whose ports are fewer than two or include a kind it has
no generator and no sink for, so either way the line falls back to the
single-stream expansion plus one automatic sink.

A demuxed head is the `RestartSrc` wrap with a demuxer after it and a
`RestartedTimeline` behind each demuxer port. The rebuild comes from the hook
rather than from `Registry::uri_source_rebuilder`, because the container's byte
source is not what the URI's scheme handler builds, and for `file://` that
handler self-demuxes MP4. A session head takes `RestartFanoutSrc` instead, the
multi-output sibling of `RestartSrc`: the same policy over a life that pushes to
several ports, with one shared timeline offset for all of them, so a rebuilt
session keeps the alignment its tracks had. The two wrappers share the policy
state, meaning the timeline offset, the retry tally and the budget arithmetic,
and the timestamp-shift rule. What differs is that there is no per-port
configure to repeat, since a multi-output source answers `output_caps` itself,
and the terminal EOS goes to every port. The port count and each port's caps are
read once from the first session and answered from there, because between a
death and the next life there is no inner session to ask.

The sources of a URI with separate audio run as one session, `JoinedSources`: a
multi-output source with one output per byte source and a demuxer behind each.
`RestartFanoutSrc` wraps it, so a failed video source restarts the audio too and
both play from the same presentation time. A stall is counted for the session,
not for each source. A source that sends a `Flush`, as `hlssrc` and `dashsrc` do when a
live origin restarts its numbering, ends the session too, because its timestamps
start over and those of the other sources do not.

### Keeping a source alive

Both the `uri=` and the `fallback-uri=` source are wrapped in `RestartSrc`
(`g2g-plugins/src/fallbacksrc.rs`), a source that runs the inner one and rebuilds
it from the URI when it fails, delivers nothing for `restart-timeout` (5 s by
default, 0 disables the check), or ends under `restart-on-eos`. Both sources take
the same policy, where gst loops its fallback source on EOS unconditionally, so a
line over two files still runs to EOS unless it asks for the loop.

Each life is stitched onto one timeline through the `ShiftSink` adapter shared
with `gaplesssrc`, so a rebuilt file source that starts again at PTS 0 continues
where the last life stopped, and the inner `Eos` packets are swallowed.

A byte source has no timestamps to shift. When one ends, `RestartSrc` sends a `Gap`,
at which the demuxer puts out what it holds as it does at `Eos`. The next
life starts with a `Flush`, which resets the parser. Every demuxer that `decodebin`
plugs behind a byte source does both, and a life that ends before its first byte is
not an error (`m3143_restarted_byte_streams`). `RestartedTimeline`
(`g2g-core/src/runtime/restarted_timeline.rs`) stops that `Flush` behind the demuxer and
shifts the next life's timestamps to follow on from the running time reached, by one
amount for all ports of the source, so tracks stay in time and decoders keep the
pictures they hold. The first frame of a life waits until every port has passed on the
`Flush` that starts it, since a slow sink can leave pictures of the last life in one
port's links after the others have ended. The source sends that `Flush` to every port
ahead of any new byte, so the port with the fewest restarts never waits
(`m3144_restart_after_every_port`, `m3144_separate_audio_restart`). SCTE-35 cues move with
the frames, through the function registered with `Registry::register_splice_info_shift`. A
life's segment is sent on only when it cuts frames. `tsdemux`
keeps its own timeline over a restart and holds the `Flush` back, so nothing is shifted.
It passes the `Flush` on when a segment follows, which `RestartFanoutSrc` sends behind each
one, so TS and fMP4 sources of one session restart together, also after a life that ended
before its first byte (`m1170_fallback_session`).
The single-stream form has the same element behind the first element of its decode chain.

A fixed one-second pause separates a death from its rebuild, gst's hardcoded sleep.
`retry-timeout` (60 s) is the budget for repeated failure, counted from the first
failure after the last delivered frame: a rebuild starts only while it would
begin inside it, and once it is spent the wrapper ends its stream, handing the
switch to the fallback for good. gst stores `retry-timeout` but never arms its
timer, so this is the property's plain reading rather than its upstream
behaviour.

The wrapper is installed through the registry's `RestartSourceHook`, with
`Registry::uri_source_rebuilder` handing it a closure that builds a fresh source
for the URI. Core owns the policy and the hook type and the plugin crate owns the
timer-driven wrapper, the same split as the `playbin` hooks. Without a registered
hook the keyword runs its sources unwrapped. The rebuilt source is negotiated by
the wrapper and configured with the caps the runner gave the wrapper at startup,
since a source arm cannot renegotiate the decode chain below it mid-run, and a
source that refuses them counts as a failed attempt.

`manual-unblock=true` holds every life, the first included, until the application
releases it, where gst blocks the restarted source's pads. gst releases through
an `unblock` action signal. g2g has no signals, so the release is an
`UnblockHandle` (`g2g-core/src/runtime/unblock.rs`), the app-holds and
source-holds-a-clone shape `GaplessController` already uses, registered on the
`Registry` and passed to the wrapper by the expansion. One `unblock` frees one
life and the handle re-arms, so an application releases again after every
restart. A held life delivers nothing and does not report itself `Running`. Both
sources take the handle, since either can be the one that restarted.
`manual-unblock=true` without a registered handle is a parse error rather than a
pipeline nothing could ever release.

### Application-built sources

gst's `source` and `fallback-source` properties hand `fallbacksrc` an element to
use in place of `uri` and `fallback-uri`. g2g takes a `FallbacksrcSourceFactory`
for each side, registered with `Registry::register_fallbacksrc_main_source` and
`Registry::register_fallbacksrc_fallback_source`. A line with no `uri=` builds its
main branch from the main factory, and a line with no `fallback-uri=` builds its
fallback branch from the fallback factory instead of the dummy generator. A URI
on the line still wins on either side, as in gst. A line with neither `uri=` nor
a main factory is `ParseError::MissingUri`, and one with neither `fallback-uri=`
nor a fallback factory takes the dummy.

It is a factory rather than an instance because a g2g source runs once. gst
restarts a custom source by cycling the same element through `NULL` and back to
`PLAYING`, but `SourceLoop` has no reset, so there is nothing to run a dead
instance again. The factory returns a fresh source and the caps it produces. It
is called once when the line is parsed, the caps choosing the decode chain, and
again for every rebuild, where it stands in for `Registry::uri_source_rebuilder`
under the same `RestartSrc` policy. A factory-built source gets the treatment
the URI source on its side would: the same `FallbackSourceRole`, the same
`manual-unblock` handle, the same generated name, and its caps auto-plugged to
the kind the branch reaches.

Each factory is one per registry, like the unblock handle, so every
`fallbacksrc` in a line that needs one builds from it. A lone `fallbacksrc` over
a main factory takes the single-stream expansion plus its automatic sink, since a
`DynSourceLoop` has one output and there is no container to fan out. A lone
`fallbacksrc uri=X` that fans out over a fallback factory puts the one fallback
stream on one port: the first port of the first kind its caps decode to, video
before audio as in the single-stream expansion. Every other port takes its dummy,
and a fallback that decodes to no kind the main carries is
`ParseError::NoDecodeChain`.

### Restart status on the bus

What gst exposes as `fallbacksrc`'s read-only `status` and `statistics`
properties, g2g posts on the bus as `BusMessage::SourceRestart`, because a source
arm owns its element for the whole run and nothing can read a property off it
mid-run. The message carries the status, the rebuild tally gst calls `num-retry`,
and the reason the last life ended.

- status: `Running` as each life starts, `Retrying` once a rebuild is decided
  and before the one-second pause, `Stopped` at a clean end or a spent retry
  budget
- reason: `Error`, `Eos`, `Timeout` for the stall, and g2g's `Rebuild` and
  `Negotiate` where gst folds both into `StateChangeFailure`

gst's fourth status, `buffering`, has no analog, since there is no buffering
stage on this path. The main and the fallback source, which gst separates by
carrying `num-retry` and `num-fallback-retry` side by side, are told apart by the
message's `FallbackSourceRole`. The source's instance name rides along as a label
for logs rather than as the discriminator, since a launch line's `name=` chooses
it. A `RestartSrc` built directly from Rust has no role. The runner hands the bus
to a source through `SourceLoop::set_bus`, which only the graph runner calls.

The expansion also names the sources it builds off the `fallbacksrc`'s own name:
`fallbacksrc name=fb` yields `fb-source` and, with a fallback source,
`fb-fallback-source`, so a name is what `GraphMutator::replace_source` addresses
to swap either one during a run. The generated names collide with a line's own
`name=` the way the generated switch name does, reported as
`ParseError::DuplicateName`. The other source macros, `uridecodebin` and
`playbin`, leave their nodes unnamed.

## livesync

`livesync` has one input and is still a fan-in, because
`MultiInputElement::tick_interval_ns` is the only way an element is called with
no packet arriving, and a stalled input is exactly that case. So `parse_launch`
builds a name registered only as a muxer into a fan-in at link degree one
(`is_muxer` in `g2g-core/src/runtime/launch.rs`), while a name registered both
ways, `avimux` and `textoverlay`, keeps its single-input element there.

The tick period is one output buffer, the frame period of the negotiated
`Caps::RawVideo` framerate or the last audio buffer's duration, and
`output_follows_input` makes the output caps the input's. On a tick past a
buffer's due time plus `latency` the element emits a filler at the next PTS and
counts it in `duplicate`: for video the last frame again, refcounted rather than
copied, and for PCM audio a silence run the size and span of the last buffer. A
flush starts the timeline again from the next buffer.

A frame behind the timeline already emitted is dropped and counted in `drop`,
unless it is more than `late-threshold` behind, in which case the output timeline
follows it, so an upstream that restarts its clock recovers instead of being
dropped forever. The timeline is running time: a new `Segment` moves the next expected
PTS by the difference of the two segments, so a loop is not late. `single-segment` sends
only the first `Segment` and moves the timestamps of the later ones onto it. Under
`single-segment` a frame past `late-threshold` is stamped at the slot the
output timeline expects next and every later one is shifted by the same offset,
so the output PTS never goes backwards. Under `sync` a buffer that arrives before
its due time is held and goes out on the first tick at or past it. The input is not
read while a buffer is held, so at most one is, and a buffer read late keeps its slot. It defaults to
false here, unlike gst, because the arm's tick period is fixed, so a held buffer
leaves up to one period late.

## netsim

`netsim` drops, duplicates, delays and rate-limits packets, with the properties of
gst's `netsim`. Like `livesync` it is a fan-in with one input, for the tick: a
delayed packet goes out on the first tick past its time, one a millisecond, so
the clock must be one that ticks. The end of the stream and a caps change send
everything still delayed, and a flush drops it.

With `allow-reordering=false` a packet that is not delayed waits behind the
delayed ones, where gst's passes them. gst draws from an unseeded generator. Here
`seed` sets the choices, and two `netsim` on one line need different seeds to
lose different packets.

## gopbuffer

`gopbuffer` holds encoded video so a recorder behind it starts in the past. It
sends its oldest GOP once the GOPs after it last `minimum-duration` (1 s by
default), so what it holds always starts on a keyframe. With `max-size-time` set,
the oldest GOP is also sent once its last frame is older than that. Each GOP counts
for its own length, so a jump back in time holds nothing longer, and a jump ahead
under a new segment does not count. gst measures
running time instead, which goes back too when no new segment comes with the jump.
Frames ahead of the first keyframe are dropped. Caps changes, segments and splice events stay
in order with the frames, a flush empties the buffer, and an end of stream sends
all of it. It takes H.264, H.265, H.266, VP8, VP9 and AV1, and reports
`max-size-time`, or else `minimum-duration`, as its latency, as gst's does.

## togglerecord

`togglerecord` is an N-in N-out shape: each input has its own output, and the
streams share only a decision. There is no node kind for that, so it is several
1:1 `AsyncElement`s sharing a `RecordGroup`, flattened at parse time the way
every other g2g bin is. From Rust the group is an `Arc<RecordGroup>`.

GStreamer's spelling parses here: `togglerecord name=t` plus `t.sink_K` and
`t.src_K` request pad pairs. The inline keyword is stream 0, the main stream, and
each pad pair becomes a second element in the same group, named `t-K`. The group
is the keyword's own `name=` unless the line set `group=`. A pad with no partner
is a parse error, since it would leave a stream with one end dangling.

A `group=` name is scoped to one `parse_launch` call: the launch layer marks the
parse a factory is building for, so two pipelines in one process that pick the
same name get separate groups. Looking the name up from outside any parse reaches
the earliest parse still holding it, which is how an application toggles a text
pipeline once the run owns its elements.

The group holds the `record` flag, the `Stopped` / `Starting` / `Recording` /
`Stopping` state, the main stream's last frame end, and the keyframe-aligned
spans of running time the main stream decided. Each stream's own segment turns its
timestamps into running time, so a segment that loops goes on in the same span, and a
frame outside the segment counts as being at its nearest edge. A segment with a rate
other than 1 is an error, as in GStreamer. Exactly one member declares
`main=true`. Its next keyframe opens a span when `record` goes true and closes
one when `record` goes false, so a recording is a whole number of GOPs. A
secondary looks its frame up in the spans, and parks on the group's notify until
the main stream's position has passed that frame's end, so it never decides ahead
of the main.

With `is-live=false` every member subtracts the same quantity, the recorded time
before its own timestamp, so the not-recording gaps vanish and the streams stay
aligned across a pause. `is-live=true` passes timestamps through.

A flush of the main stream closes its open span. If `record` is still set, the next
keyframe opens a new one, and the output goes on at the recorded time so far, as
gst's does after a flush while stopped. Each secondary counts its flushes against the
main stream's with the `FlushPair` that `avwait` uses, so a secondary frame from
before a seek is dropped and one from after it waits for the main stream's flush.

Rewritten timestamps get their own segment, sent ahead of the first recorded frame.
After a flush it starts at the recorded time so far with base 0. Each later input
segment moves its start and base to the recorded time that segment begins at. Frames
from before the input segment stay outside, and the input segment's stop is kept. With
`is-live=true` the input's segments pass unchanged.

Two departures from GStreamer. GStreamer blocks a non-live upstream while paused
where g2g drops, because a g2g source keeps producing. And GStreamer rejects any
delta frame on a secondary pad where g2g rejects one only when that pad's caps
are compressed video, since a raw or compressed-audio frame sets no `keyframe`
flag and can be cut anywhere.

## avwait

`avwait` drops video and audio until a timecode or a running time is reached, and
again after the end. Like `togglerecord` it is one element per stream in a shared
group, and the caps tell each one whether it carries the video or the audio. The
video decides: each frame opens or closes a span of running time. An audio buffer
waits until the video has reached its end, then leaves cut to those spans at the
sample. The cuts and the `BusMessage::AvWaitStatus` times equal gst's. At the end of
the stream the audio stops at the end of the last video frame, where gst's stops at
its start.

`mode=timecode` compares hours, minutes, seconds and frames with the `TimecodeMeta`
of each frame, and frames without one are dropped with a warning until the target.
`mode=video-first` holds the video until the first audio buffer. `recording=false`
drops everything, and `WaitGroup::named` reaches it while the pipeline runs.

A seek flushes both streams, each at its own place in its link. The group counts the
flushes of each. Audio from before its own flush is dropped once the video has
flushed, unless the video has already passed it, and audio after its own flush waits
for the video's. A flush that reaches only one stream counts for both after the
other one has sent 64 more frames. If the flush of the other one arrives later than
that, from a long `queue`, it is not counted a second time.

## videoframe-audiolevel

`videoframe-audiolevel` posts one `BusMessage::Level` per video frame, over the audio
from that frame's running time to the next one's. The levels are in dB with a
peak, as `level` posts them, where gst's are linear RMS values. Neither stream waits
for the other: decoded samples are held until the video frame that ends them has
arrived, where gst's blocks the audio.

Both parse gst's lines: `asink` / `asrc` and `vsink` / `vsrc`, or a bare `w.` pair for
the second stream, with the keyword inline in one stream or on its own.
