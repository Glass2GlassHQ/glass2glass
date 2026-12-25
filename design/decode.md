# Hardware decode

Decoder and encoder elements: VAAPI, Windows Media Foundation, libavcodec,
NVDEC / NVENC and Vulkan Video, plus the RTSP receive pipeline that feeds them
and the GPU-resident output paths.

Part of the design in [README.md](README.md).

## Decoder element contract

`RtspSrc` then `H264Parse` cover encoded-bitstream processing: mux, re-stream,
record. Decoded-pixel output, which ML inference, display and colour-space
conversion need, uses a decoder `AsyncElement` that accepts
`Caps::CompressedVideo { codec: H264 | H265, .. }` and emits
`Caps::RawVideo { format: Nv12 | I420, .. }` backed by `MemoryDomain::System`,
`MemoryDomain::DmaBuf`, `MemoryDomain::Cuda` or `MemoryDomain::D3D11Texture`
depending on backend.

The parsers `h264parse`, `h265parse`, `h266parse`, `av1parse`, `av2parse`, `vp8parse`,
`vp9parse`, `mpegvideoparse`, `mpeg4videoparse` and `vc1parse` take the frame rate an upstream `CapsChanged`
declared, such as a demuxer's container rate, as gst's parsers do. Without one
they take it from the bitstream (the SPS VUI `timing_info`, the H.266 SPS HRD timing, the sequence header
or VOL, `av2parse`, `vp8parse` and `vp9parse` read none), else `Rate::Any`. They never take it from
`configure_pipeline`, whose caps carry the negotiation placeholder fixated to
1 fps. A colorimetry that upstream declared overrides the bitstream's too, as in gst, and
the bitstream fills the fields upstream leaves unknown.

The decoders skip that placeholder too. `ffmpegdec`, `dav1ddec`, `rav1ddec` and `dav2ddec`
ignore the rate in the first `configure_pipeline` call and take it from the
runner's later calls, which carry the caps an upstream `CapsChanged` declared.

In re-framing mode `h265parse` drops the RASL access units of a BLA, and of a
CRA that starts the stream, follows an end-of-sequence or end-of-bitstream NAL,
or follows a `Flush` or `Segment`. Those pictures reference pictures before the
random access point that the decoder never received (`NoRaslOutputFlag == 1`,
H.265 8.1.3). RASL pictures of any other CRA decode normally and pass through.
A `Segment` that only lowers the previous one's start (same rate, base and stop), as a
demuxer sends for a unit presenting earlier, continues the bitstream and leaves the
filter alone.

The access-unit framer behind `h264parse`, `h265parse` and the MPEG video parsers
releases a buffer's trailing access unit at once only while every buffer so far
has begun on an access-unit start, at least two in a row. One buffer that begins
inside an access unit turns that off for the rest of the stream, and the framer
goes back to holding each access unit until the next one starts. MPEG-TS muxers
like Apple's fill each PES to a packet boundary, so a PES can begin with the
previous picture's last bytes while some PES still open on a picture by chance.

A NAL unit with `forbidden_zero_bit` set stays in the access unit it follows and opens
none. The same goes for an H.265 NAL unit with a `nuh_layer_id` above 0, as in ffmpeg's
HEVC parser.

## MfDecode (Windows Media Foundation Transform)

`MfDecode` (`g2g-plugins/src/mfdecode.rs`, feature `mf-decode`,
`cfg(target_os = "windows")`) wraps `CLSID_MSH264DecoderMFT` via `windows-rs` in
an MTA COM apartment. Input `Caps::CompressedVideo { codec: H264, .. }`, rejected
at `intercept_caps` otherwise. Output `Caps::RawVideo { format: Nv12, .. }` in
`MemoryDomain::System`, a CPU copy out of the MFT output buffer. The MFT outputs the
coded picture, 1088 rows for 1080p, and the copy takes the part its media type names
as the display aperture. The MFT leaves the far edge of a picture cropped at its left
or top edge unwritten. For H.264 such a crop is taken out of the SPS before the MFT
reads it, and each picture is cut by the crop of the SPS it was coded with. An H.265
stream with such a crop is refused. The H.265 decoder of the Store's HEVC Video
Extensions is found with `MFTEnumEx`.

`MF_LOW_LATENCY` is set by default: the MFT then holds only the pictures the stream
reorders. With `low-latency=false` it decodes frames on several threads and holds about
40 pictures back on a 64-thread EPYC 7542, 1.6 s at 25 fps, which goes into the pipeline
latency of a live source. A 1080p picture takes about 7 ms with it on and 2.5 ms with it
off on that CPU. The two fields of an H.264 frame can be two access units, and
`AccessUnitPoc` pairs them, so the latency counts frames.

The MFT stays open over a mid-stream caps change, so the pictures it still holds
leave, each with the caps of its own access unit. The MFT reports a size change itself
and the element renegotiates the output type.

`PipelinePacket::Flush` forwards `MFT_MESSAGE_COMMAND_FLUSH` downstream, and EOS
sends `MFT_MESSAGE_COMMAND_DRAIN` to flush the B-frame reorder buffer before
emitting `Eos`. The type is `!Send` by default because of COM, and
`unsafe impl Send` rests on MTA free-threading: the MS H.264 decoder MFT is
callable from any MTA thread without marshaling.

`MfEncode` (feature `mf-encode`) wraps `CLSID_MSH264EncoderMFT` with
`MF_LOW_LATENCY` set, so no B-frames, converting
`Caps::RawVideo { format: Nv12 }` to `Caps::CompressedVideo { codec: H264 }`,
Annex-B framed. `hardware=true` enumerates a hardware encoder MFT instead,
which also takes NV12 as `MemoryDomain::D3D11Texture` and proposes that domain
upstream. The first texture frame rebuilds the MFT with an
`IMFDXGIDeviceManager` on the texture's device (`MFT_MESSAGE_SET_D3D_MANAGER`),
and each frame enters as an `MFCreateDXGISurfaceBuffer` sample, so the picture
is not copied. An MFT without `MF_SA_D3D11_AWARE` fails the frame with
`UnsupportedDomain`. A hardware MFT is asynchronous and asks for one input per
output, so `process()` blocks until the MFT has taken the frame, or a stall
would leave a backlog that never drains, and then waits up to one frame period
for that frame's output. A downstream `PushOutcome::Bitrate` retargets the MFT
in place through `CODECAPI_AVEncCommonMeanBitRate`. The caps colorimetry and
pixel aspect ratio are written into the VUI of each emitted SPS, and a change of
either rebuilds the MFT as a size change does. The old MFT is drained first, and its
pictures leave ahead of the new caps. After a drain or a flush the MFT gets
`MFT_MESSAGE_NOTIFY_START_OF_STREAM`, since an asynchronous one asks for no input
until then. `quality-vs-speed` (0 to
100, default 50 as in gst) sets `CODECAPI_AVEncCommonQualityVsSpeed` before the
media types. On Intel's UHD 620 MFT, 100 takes 14.9 ms per 1080p frame against
9.4 ms at 50, and 0 is no faster than 50. `MfAacEncode` / `MfAacDecode` (feature `mf-aac`) cover the AAC
audio path. Like every AAC element in a pipeline they carry ADTS: the encoder
frames each access unit, and the decoder opens on the AudioSpecificConfig of the
first ADTS header and strips the headers. An ADTS header with another configuration
drains the decoder and opens another one. A `Gap` and a new `Segment` drain and flush it.

Launch names follow GStreamer's `mediafoundation` plugin: `mfh264enc`,
`mfh265enc`, `mfaacenc`, `mfaacdec`. GStreamer has no Media Foundation video
decoder, so `MfDecode` takes `mfh264dec` / `mfh265dec`. None are auto-plug
candidates.

## D3D12 video decode (Windows)

`D3D12H264Dec`, `D3D12H265Dec` and `D3D12Av1Dec` (`g2g-plugins/src/d3d12videodec.rs`,
launch names `d3d12h264dec`, `d3d12h265dec` and `d3d12av1dec`, feature
`d3d12-decode`, `cfg(target_os = "windows")`) decode with the D3D12 video decode
API on wgpu's own `ID3D12Device`, reached through
`wgpu_hal::dx12::Device::raw_device`. `D3D12Backend<C>` is the device, textures
and submission, and the `D3D12Codec` trait is what differs per codec: the session
shape, the reference state and the driver arguments of a picture. The DXVA structs
are hand-written `#[repr(C)]` in `dxva.rs`, `dxvah265.rs` and `dxvaav1.rs`, because
the `windows` crate has none, with sizes and offsets asserted against a C program
built on `dxva.h`. The parsing and reference code is shared with `vulkanvideodec`:
`h264parse` and `h264dpb`, `h265parametersets` and `h265dpb`, `av1frameheader` and
`av1dpb`.

| codec | accepted |
| :--- | :--- |
| H.264 | 8-bit 4:2:0, frames and field pictures |
| H.265 | Main and Main 10 |
| AV1 | Main profile in 8 and 10 bits, not monochrome, up to 256 tiles |

The scaling lists of an H.264 SPS and PPS are read in `h264scalinglists.rs`, which
fills the lists a parameter set leaves out by the fall-back rules of table 7-2. Both
this decoder and `vulkanvideodec` give the driver complete lists.

Two H.264 field pictures (PAFF) decode into one texture, the second one into the
lines the first left, and the frame leaves with the first field's timestamp.
`H264DpbState` in `h264dpb.rs` pairs the fields and marks each field of a frame as a
short-term or long-term reference by itself. `vulkanvideodec` uses the same state. It
opens a field-coded stream with the interleaved-lines picture layout, and refuses
field pictures on a driver without that layout. A field whose other field never
comes is still a reference. ffmpeg does not show such a field, except in a run of
fields of one parity, where it shows the third and every later one with each line
doubled. Both decoders do the same. `d3d12h264dec` doubles the lines with row copies
on the GPU. `vulkanvideodec` reads the field back and doubles them on the CPU.

A device below decode tier 2, or one that needs reference-only allocations, is
refused. H.265 parameter sets are checked against the ranges of the specification
before their values reach a driver struct.

NVIDIA's D3D12 `CheckFeatureSupport` accepts every picture size, and decoding one
outside the driver's range removes the device, `wgpusink`'s included. The range comes
from a D3D11 device on the same adapter: `GetVideoDecoderConfigCount` is 0 for a size
the driver does not decode. The decoders refuse such a size, and `decodebin` picks
another decoder. On an RTX 3090 the answers match the range its Vulkan driver reports:
48x16 to 4096x4096 for H.264, 144x144 to 8192x8192 for H.265 and 128x128 to 8192x8192
for AV1. An AV1 frame can be below the minimum in a sequence that is not.

A change of coded size, bit depth or DPB size starts a new session: the pictures
waiting in the reorder buffer go out, the decodes in flight finish, and the decoder,
heap and textures are created again on the same device. Textures downstream keep the
old size. AV1 frames of several sizes within one sequence share the session, each
with its own caps.

Each picture decodes into its own NV12 or P010 texture from a growing pool. A texture
goes back to the pool once the DPB no longer references it and downstream
dropped the frame. The decode queue waits on a fence that wgpu's queue signals,
so a recycled texture is not overwritten while wgpu still reads it.

The GPU applies AV1 film grain. Such a frame decodes into two textures through the
decode conversion arguments, the one later frames reference and the grained one that
is shown, and a later `show_existing_frame` shows the grained one again. For a frame
with superres, the DXVA reference widths are scaled down by the frame's superres
denominator. The RTX 3090 needs that to match dav1d, and neither the upscaled width
ffmpeg sends nor the reference's own coded width that gst sends does.

Up to four decodes are in flight. Each has its own command allocator and
bitstream upload buffer, and the CPU waits only before reusing them, for the
decode four pictures back. After each decode, wgpu's queue and the crop copy
queue wait on the GPU for the decode fence, so a texture leaves the element
before its decode finishes and every wgpu read of it is ordered after the
decode. Dropping the decoder waits for its last decode, because D3D12 frees a
released resource even while a queued decode still uses it.

Output is either domain. In `WgpuTexture` the texture is wrapped through
`texture_from_raw` with no copy. It keeps the padded coded size, and the caps
carry the visible size, as GStreamer's d3d12 decoders do. A crop with a nonzero
left or top offset is copied on a D3D12 copy queue into a pooled texture of the
visible size, because wgpu does not copy one plane of a two-plane texture into
another. In `System` the visible rectangle is read back to tight NV12 or P010, as
`vulkanvideodec` does. H.264 and H.265 pictures leave in display order through the
`ReorderBuffer` in `displayorder.rs`, shared with `vulkanvideodec`, and AV1 pictures
in the order the stream shows them. Under
`low-latency` the reorder buffer also releases a picture before the reorder depth
fills in the
cases gst's `gst_h264_dpb_needs_bump` does: consecutive non-reference pictures,
a non-reference lowest picture, a negative POC once a positive one arrives, and
the picture after an IDR. `d3d12av1dec` has no `low-latency`.

The decoder publishes its `GpuContext` as the producer context, so `wgpusink`
presents on the same device. On Windows `wgpusink` builds its surface over a
Win32 window from `win32window.rs`, which `d3d11videosink` uses too. H.264 is verified
on screen on an Intel UHD 620, and all three codecs offscreen on an RTX 3090.

wgpu-hal unloads `d3d12.dll` when its last instance, adapter and device drop. Every
raw D3D12 object must be released before that, so `D3D12DecodeDevice` and
`D3D12Backend` declare the wgpu handles last, and each pooled texture holds a
`wgpu::Device` clone.

`decodebin` offers each decoder when a probe at 1920x1088 finds D3D12 video decode
support for its codec, with the cost in the next section. The probe opens one device
for all three. Caps carry no bit depth, so `d3d12h265dec` and `d3d12av1dec` are
offered only where the GPU decodes both 8 and 10 bits.

## Shared hardware decoder element

The D3D12 decoders and `v4l2slh264dec` are all `HardwareDec<B>` (`hardwaredec.rs`),
generic over a `HardwareDecoder` backend, whose `HardwareCodec` (`H264`, `H265` or
`Av1`) splits an input buffer into pictures and reads the format, colorimetry and
reorder depth from their parameter sets. The element
owns what does not depend on the API: the newest parameter sets, the
keyframe recovery after a damaged access unit, input timestamps, the
`ReorderBuffer`, segment clipping, output caps and the `low-latency` property. Its
log category is the backend's `LOG_CATEGORY`, so `G2G_DEBUG` keeps the
per-decoder names. The backend opens the device in `configure_pipeline`, starts a
session for the first picture and for one of another size or DPB, decodes one
picture into its `PictureMeta` and output picture, and turns a picture into the
output memory domain. `v4l2slh264dec` refuses the second session. The element waits for a free picture buffer before each
picture and emits what the reorder buffer releases right after it, so a buffer
holding a whole stream needs no more picture buffers than one picture does.
Each picture leaving the reorder buffer takes the earliest input PTS still held,
not the PTS of its own access unit, as gst's video decoder base class does. MP4s
written with no composition offsets stamp a B-frame stream in decode order, and
pictures taking their own PTS would leave with timestamps going backwards, which
a sink drops as late. `openh264dec` and `mediacodecdec` stamp their pictures the same
way, all through `HeldPictures`, which counts repeated PTS values. A picture that
starts a coded video sequence, as an IDR does, takes its PTS after every picture fed
before it, so a jump back in time mixes no timestamps (`m3184_decoder_backward_jump`).
At a jump back to a keyframe or an H.264 recovery point SEI, `HardwareDec` first sends
the pictures it holds, since an H.265 CRA picture and a recovery point continue the
picture order count. It also restarts its decoder at a keyframe and at a recovery point
with `recovery_frame_cnt` 0, so the leading pictures of a CRA are dropped, as after a
flush. With a higher count, as intra refresh has, the references stay
(`m3229_d3d12_recovery_point_jump`).
`vtdecode` gets pictures from VideoToolbox in decode order, each with its own PTS,
and holds as many as the SPS says can be reordered. `HeldPictures` gives the order
they leave in: a PTS below the last output starts another pass, and the pictures of
the earlier pass leave first. At an IDR or BLA picture everything held leaves.

Every decoder that holds pictures keeps its inputs in `DecoderInputs`
(`decoderinputs.rs`), each with the segment it arrived under. A picture is clipped
to that segment. A new segment is sent on ahead of the first picture decoded
under it, as gst's video decoder base class does, or at once when no access unit
is inside the decoder. A `Gap` is sent on in the same place.
The re-framing video parsers finish the access unit they hold before a segment
that starts another timeline, so that unit reaches the decoder under its own.
The audio parsers and the caption extractors also send what they hold ahead of a `Gap`.

`H264DecodeSession` in `h264dpb.rs` is the H.264 reference state both backends
share: the POC state and the `H264References`
slots. `begin_picture` returns the order counts, the
active references and the target slot, and `end_picture` runs the reference
marking. `H265References` in `h265dpb.rs` and `Av1References` in `av1dpb.rs` are the
same for the other codecs, shared with `vulkanvideodec`.
`tests/common/hardware_decode.rs` holds the decode tests the backends run.

## V4L2 stateless decode (Linux)

`V4l2SlH264Dec` (`g2g-plugins/src/v4l2h264dec.rs`, launch name `v4l2slh264dec`,
feature `v4l2`, `cfg(target_os = "linux")`) decodes H.264 on a V4L2 stateless
decoder, such as Hantro G1, through the media request API, as gst's
`v4l2slh264dec` does. The first `/dev/videoN` with multi-plane mem2mem caps and
the `S264` output format is used, with the `/dev/mediaN` its sysfs device
directory lists. The decoder runs frame-based with Annex B start codes. Each
picture sets the SPS, PPS and decode parameters controls in one request, queues
the bitstream and the target picture buffer, and waits on the request fd. The
control and request structs are hand-written `#[repr(C)]` with size and offset
asserts, because the `v4l2-sys-mit` bindings come from the build host's headers
and those older than 5.11 lack them.

The capture queue holds the DPB slots, the SPS reorder depth and six buffers
for frames downstream (`g2g-launch` queues four per link, and Weston holds the
buffer on screen and the next one). A session refuses a driver that grants fewer
than the DPB slots plus the reorder depth plus one. DPB slots map to capture
buffers the way `d3d12h264dec` maps them to textures, and a DPB entry names its
reference by the timestamp of the bitstream buffer that decoded it. A buffer is
reused once no slot references it and no frame downstream holds a share of its
export. Each export carries a `DmaBufReleaseWaker`, which wakes the element
when a downstream share drops. When no buffer is free the element waits on it,
so a consumer that keeps every dma-buf frame stalls the decoder without using
CPU.

Each capture buffer is exported once with `VIDIOC_EXPBUF`. A consumer that takes
`DmaBuf` (`waylandsink`) gets the export with a `PlaneLayout` on the
`OwnedDmaBuf`, because the chroma plane starts after the decoded rows (1088 at
1080p), not the visible ones, and a cropped picture starts at its top-left
sample in both planes. A system-memory consumer gets the visible picture copied
to tight NV12 in a buffer from a pool sized for the reorder depth and the frames
downstream. When a consumer keeps every pooled copy, the copy goes to a fresh
heap buffer. Only 8-bit 4:2:0 frame pictures are accepted, and a
stream with scaling matrices or field pictures is refused.

## V4L2 stateless encode (Linux)

`V4l2SlH264Enc` (`g2g-plugins/src/v4l2h264enc.rs`, launch name `v4l2slh264enc`)
and `V4l2SlVp8Enc` (`v4l2vp8enc.rs`, `v4l2slvp8enc`), both feature `v4l2` and
`cfg(target_os = "linux")`, encode H.264 and VP8 on a V4L2 stateless encoder,
such as the STM32MP257's Hantro H1, as ST's patched gst elements of the same
names do. Each sets its codec's encode controls from ST's kernel patches in one
media request per frame. Both are `V4l2StatelessEnc<C>` (`v4l2statelessenc.rs`),
which holds the request session, the raw frame import, the rate control and the
element, with the codec's controls and headers behind the `V4l2StatelessEncoder`
trait. The request plumbing they share with `v4l2slh264dec` is in
`v4l2stateless.rs`.

Input is NV12 or YUY2. NV12 goes to the driver as two-plane NV12M, because the
H1 has no single-plane NV12 input. A system frame is copied into one MMAP raw
buffer. A dma-buf frame is imported into one of eight DMABUF slots, each plane
at its offset in the buffer, and is refused when its row stride differs from
the driver's `bytesperline`.

The H1 writes each slice with its start code and NAL header, so the element
writes only the SPS and PPS, before every IDR. The SPS has POC type 2, one
reference frame and a VUI that declares no reordering. The profile follows the
settings: `dct8x8` gives High, `cabac` gives Main, and otherwise the stream is
Constrained Baseline. Changing `cabac`, `cabac-init-idc` or `dct8x8` forces an
IDR, and a downstream keyframe request forces one on the next frame.

The H1 driver writes QP limits of 0 and 51 and turns off the hardware's
in-frame QP adjustment, so the QP the element sends is the QP of the whole
frame. `rate-control=cqp` (default) sends `quantizer` for every frame.
`rate-control=cbr` needs `bitrate` and a fixed frame rate. The first IDR is
coded at `quantizer`, then coded again at the QP that fits it into four frames'
budget, and only the second encode is sent. The H1 takes the next P frame's
reference from its latest encode, so the second encode is the reference. On
1080p the trial costs one more encode, about 30 ms, at stream start. Later
frames take their QP from the bits the last P frame and the
last IDR took, times the quantizer step size, which doubles every six QP. The QP is the one
at which a whole keyframe interval averages the bitrate, less the bits coded over
the bitrate so far spread across one second. Unspent bits carry over up to one
second's worth. `qp-min` and `qp-max` (defaults 10 and 51) bound the QP and
`qp-step` (default 4) bounds its change from one frame to the next, with gst's
`v4l2slh264enc` defaults and names. A `bitrate` change mid-stream keeps the
measurements.

On the 30 fps 1080p clip, `cbr` at 4 and 8 Mb/s codes 3.99 and 8.00 Mb/s over
the ten seconds, and the first second codes 3.97 and 7.96 Mb/s. Every second
lands within 6% of the bitrate at 4 Mb/s and within 14% at 8 Mb/s. At 2 Mb/s,
239 of the 300 frames code at QP 51 and the clip still codes 2.37 Mb/s. gst's
`v4l2slh264enc` at 4 Mb/s codes 9.5 Mb/s, between 3.5 and 28.6 Mb/s per second, because its controller skips IDRs and moves the QP by
0.0001 per bit/s of error per macroblock.

The IMX335 camera on the same board feeds `v4l2slh264enc` 1280x720 NV12
dma-bufs at 30 fps with no copy, and the H1 takes 8.4 ms per frame. Sent to
`rtspserversink` at 4 Mb/s CBR and played by gst's `rtspsrc` over TCP, the
stream arrives at 30 fps with no drops and 3.5 to 4.4 Mb/s per second.
`timestampburn` in the camera dma-buf, then RTP over UDP on the board to
`v4l2slh264dec` and `g2g-latency-reader --format NV12`, measures 24.2 ms p50 and
26.9 ms p99 from the burn to the decoded frame. That span includes the
decoder's 720p copy to system memory, which the `waylandsink` path skips, and
excludes the sensor exposure, the ISP and the display.

On an STM32MP257F-EV1, the 300-frame 1080p clip decoded by `v4l2slh264dec`
and encoded at QP 18 matches ST's element within 0.005 dB PSNR and 0.2% in size
in all three profiles. The size difference is the parameter sets g2g repeats.

When `cbr` sits at `qp-max` with the stream a second's worth of bits over the
bitrate, the element logs one warning that the bitrate cannot be reached.

The H1 driver writes the whole VP8 frame, frame tag and header included, and
keeps the last, golden and altref references itself. `v4l2slvp8enc` sends
`V4L2_CID_STATELESS_VP8_ENCODE_PARAMS` and the `_ENCODE_QP` quantizer index,
0..127. The driver refuses loop filter levels other than 26 on keyframes and 12
on inter frames, and it codes no golden or altref refresh whatever the flags
say, so every inter frame references the last frame. The element sends the
inter-frame probabilities 63 for intra, 255 for the last frame and 128 for
golden, where ST's element sends zeros. At the same quantizer that codes the
1080p clip 4 to 11% smaller at the same PSNR (43.45 dB at 20, 41.10 dB at 40).
Rate control is the H.264 one, with the quantizer step taken from RFC 6386's AC
table, and the defaults are `quantizer` 10 (45.4 dB on the clip, near H.264
QP 18's 46.0 dB), `qp-min` 0, `qp-max` 127 and `qp-step` 20, which spans the
same step ratio as four H.264 QP in the middle of the table. At 1080p even
quantizer 127 codes 4.6 Mb/s, with inter frames larger than keyframes in both
g2g's and ST's encodes. So `cbr` reaches 8 Mb/s (7.97 to 8.03 Mb/s every
second) but not 4 Mb/s, where it warns. ST's element at `bitrate=4000000`
codes 17 Mb/s, as its quantizer stops at 63. The camera's 720p NV12 dma-bufs
encode at 4 Mb/s with no copy, 3.84 to 4.17 Mb/s per second after the first.

## FfmpegH264Dec (ffmpeg / libavcodec)

`FfmpegH264Dec` (`g2g-plugins/src/ffmpegdec.rs`, feature `ffmpeg`,
`cfg(target_os = "linux")`) wraps system libavcodec via `ffmpeg-next`. Input caps
are `Caps::CompressedVideo { codec: H264, .. }`. The backend is selectable:

| `Backend` variant | Codec opened | Output domain | Notes |
| :--- | :--- | :--- | :--- |
| `Software` | `h264` | `System` | Software decode, broadest hardware coverage. |
| `NvdecCuvid` | `h264_cuvid` | `System` | GPU decode, host copy. Pairs with CPU sinks. |
| `NvdecCuda` | `h264` + `AV_HWDEVICE_TYPE_CUDA` | `Cuda` | Zero-copy device-memory output. |
| `Vaapi` | `h264` + `AV_HWDEVICE_TYPE_VAAPI` | `System` | GPU decode, surface downloaded with `av_hwframe_transfer_data`, NV12 unless `output-format` says otherwise. The Linux AMD / Intel hardware path for H.264 and H.265. Pin the render node with `with_vaapi_device` or the `device` property. Launch name `ffmpegvaapidec`, which the gst `va*dec` / `vaapi*dec` names resolve to. |

The Linux hardware-decode ranking is `VulkanVideoDec` first, vendor-neutral and
picked by the domain-aware search for GPU-domain consumers, with `Vaapi` as the
hardware route into system memory.

BMP, TIFF and DPX files are joined from their buffers first (`picturefile.rs`), up to
512 MiB. The end of a file comes from its header, or from the directories of a TIFF.
A file whose end is not known goes to the decoder at the end of the stream, or when
the next buffer opens another file. `typefind` knows the three formats by content.

An empty packet is skipped, since libavcodec takes one as the end of the stream.

A decoder skips a unit that does not decode, with a warning, and goes on with the
next one, as the ffmpeg CLI does. `opusdec` with `plc=true` fills the hole as it
fills a lost packet, and mpeghdec conceals a damaged unit itself. `aacdec`,
`mpegaudiodec`, `mjpegdec` and `jpegxsdec` still fail for a format they do not take,
as long as no unit has decoded. The still image decoders and `jpeg2000dec` fail the
run on a file that does not decode.

The other codecs libavcodec decodes open the same way. H.266 opens
libavcodec's native `vvc` decoder (FFmpeg 7.0 and later) with the SPS and PPS
as extradata. A ProRes decoder gets
the profile fourcc as its `codec_tag`, which picks its sample depth. Theora's identification,
comment and setup packets arrive in band ahead of its frames, from `oggdemux`
or `matroskademux`. The decoder holds them, opens libavcodec's `theora` decoder
on them Xiph-laced as extradata, and drops the copies a demuxer re-sends after
a flush.

### Output formats

Output caps are `Caps::RawVideo` with the layout chosen by `with_output_format`
or the `output-format` property. All are also pad-template alternatives, so a
downstream that pins one auto-plugs a decoder built for it. A downstream taking
any raw format gets an `OutputFormat::Auto` decoder, since I420 leads the
template.

- `I420` is the default, libavcodec's native 8-bit 4:2:0. `Nv12` is a U/V
  interleave with no swscale.
- `I422` / `I444` preserve a High 4:2:2 / 4:4:4 source's chroma. A 4:4:4 source
  feeding an `I420` / `Nv12` request is box-averaged down.
- 10-bit and 12-bit sources (High 10 / Main10) keep their depth: `I420p10`
  through `I444p12` are a lossless 2-byte-per-sample plane copy.
- `P010` is the semi-planar 10-bit layout, NV12's shape with the value in each
  16-bit word's top bits, which 10-bit samplers and overlay planes take. It is
  packed from a planar 10-bit software decode or taken verbatim from a `P010LE`
  hardware frame.
- `OutputFormat::Auto` emits the source's own chroma and depth, advertising the
  whole set at negotiation and fixing the concrete format per frame via
  `CapsChanged`.
- `YUVJ*P` is accepted with the same plane layout as its studio-range sibling.
- `A420` is I420 followed by a full-resolution 8-bit alpha plane. `Auto` emits
  it for a `YUVA420P` source (VP6 with alpha), all four planes copied, and
  `videoconvert` drops the alpha for I420 or carries it into RGBA / BGRA.
- `A444p12` is `I444p12` followed by a full-resolution 12-bit alpha plane, the
  `YUVA444P12` ProRes 4444 decodes to with transparency. `videoconvert` narrows
  that alpha to 8 bits for RGBA and widens 8-bit alpha by repeating its top bits,
  so opaque stays 4095.

Mismatches needing a real conversion, chroma upsampling or an 8-bit request from
a 10-bit source, are rejected with `CapsMismatch` instead of silently converted.
Put a `videoconvert` downstream, which takes the planar 10-bit and 12-bit family.
Bit-exact against ffmpeg's own raw decode of a High 10 clip for `I420p10` and
`P010`.

### Feed loop and threading

One access unit per `Packet::copy`. PTS is forwarded verbatim because libavcodec
echoes it back on the decoded frame. `send_packet()` then `receive_frame()`
drained until `EAGAIN`. `PipelinePacket::Flush` calls `decoder.flush()`, and EOS
calls `send_eof()` plus a final drain before forwarding `Eos`.
`ffmpeg::decoder::Video` wraps a raw `*mut AVCodecContext` and is `!Send` by
default, so `unsafe impl Send` rests on the same ownership-transfer argument as
`MfDecode`.

## Dav1dDec, Rav1dDec and Dav2dDec

`dav1ddec` (libdav1d), `rav1ddec` (`re_rav1d`) and `dav2ddec` (libdav2d, AV2) are
one element body, the `dav1d_api_decoder!` macro over a backend module with the
dav1d-rs API. `dav2d.rs` is that module for libdav2d, over bindgen's bindings.

AV2 units come in decode order, and a picture can be shown long after it is
decoded. An SVT-AV2 packet, like an IVF frame from libavm, has every unit up to the
next picture shown and that picture's timestamp only. `av2obu.rs` splits it and
places each unit by its order hint, the display position in its frame header.
`svtav2enc` looks up the input pts of that position, so its pts are exact at any
frame rate. `ivfdemux` multiplies the position by the picture interval measured
between packets, which is exact at a constant frame rate. The decode times of a
packet's units are spread between the previous packet's pts and its earliest one.
dav2d outputs its last pictures only after an explicit end of stream, where dav1d
needs none.

Frame threads and reordering put several units ahead of a picture, so its keyframe flag
and duration are looked up by the pts of the unit it was decoded from.

`dav2ddec` output is byte-identical to libavm's `avmdec` on ten `svtav2enc`
streams of 90 pictures: all six formats, the default settings, a bitrate target,
low delay and open-loop keyframes.

## Jpeg2000Dec and Jpeg2000Enc

`jpeg2000dec` (feature `jpeg2000`) decodes JPEG 2000 and HTJ2K with the pure-Rust
`primejpeg` crate, pinned to an exact version. It takes one codestream or JP2 file
per buffer. `jpeg2000.rs` reads the headers for it and for `jpeg2000parse`, and
only the codestream reaches the crate, so a JP2 file cannot link to other files.

The picture size, component count and tile count are checked before anything is
allocated, under the still-image budget of 16384 samples a side and 256 MiB. The
crate's own limit, 1 GiB for one decode, bounds what precincts and code-blocks add.
That limit is one setting for the whole process. A damaged picture decodes around
the damage with a warning, and one that cannot be decoded fails the element.

The output format follows the codestream:

| Picture | Output |
| :--- | :--- |
| 4:2:0, 4:2:2, 4:4:4 YCbCr | the planar format of the same subsampling at 8, 10 or 12 bits, whichever holds the depth, and 12 for deeper ones |
| RGB | `RGB` or `RGBA` up to 8 bits, `GBR_10LE` above |
| digital cinema profile | `GBR_10LE`, converted to BT.709 primaries and the sRGB transfer |
| grey | luma with neutral chroma, tagged full range |

A codestream does not say whether three full-size components are RGB or YCbCr. The
matrix in the caps decides, and without one they are RGB, as in ffmpeg. Cinema
pictures are X'Y'Z' (SMPTE ST 428-1), recognised by the `Rsiz` profile. Their
reference white of 48 cd/m2 maps to full white. swscale, and so `ffmpegdec`, leaves
it at 96 percent, because the code range peaks at 52.37 cd/m2.

`lowres` has the values it has on `ffmpegdec` (`lowres.rs`) and stops at the number
of wavelet levels in the stream.

`decodebin` prefers it to `ffmpegdec` (rank 1). Measured on 2026-12-22 on an EPYC
7542 (32 cores, 64 threads) under Windows with ffmpeg 8.1: a release `g2g-launch`,
`filesrc ! jpeg2000parse ! decoder ! fakesink` over 100 copies of one noisy
`testsrc2` picture, wall time divided by pictures. The cinema picture is 1998x1080
at 1.3 MB, the largest a 24 fps 2K DCP allows. The other is 1920x1080 10-bit 4:2:2
at 0.49 MB.

| decoder | 2K cinema | 1080p 4:2:2 |
| :--- | ---: | ---: |
| `jpeg2000dec` | 19 ms | 17 ms |
| `ffmpegdec`, frame threads | 39 ms | 15 ms |
| `ffmpegdec`, slice threads, the choice for a live source | 393 ms | 163 ms |
| `jpeg2000dec`, 1 thread | 208 ms | 79 ms |
| `ffmpegdec`, 1 thread | 399 ms | 158 ms |
| `jpeg2000dec`, half size | 13 ms | 11 ms |
| `ffmpegdec`, half size, frame threads | 16 ms | 6 ms |

`jpeg2000dec` splits one picture over its threads and holds none back, while frame
threads hold one picture each.

Against ffmpeg 8.1, reversible streams decode to the same samples, and irreversible
ones differ by at most 1 on both pictures above and on an ffmpeg-encoded one.

`jpeg2000enc` writes one bare codestream per picture. Without a `bitrate` it is
lossless (the reversible wavelet), as gst's `openjpegenc` is. `bitrate` is in bits
per second, gives every picture an equal share, and needs a fixed frame rate.
`num-layers`, `num-resolutions`, `progression-order`, `tile-width`, `tile-height` and
`num-threads` are `openjpegenc`'s, except that 0 threads means one per core. The caps
always name a matrix, so a decoder can tell RGB from YCbCr 4:4:4. The crate does not
encode HTJ2K.

## OpenExrDec

`openexrdec` (feature `openexr`) decodes OpenEXR with the pure-Rust `exr` crate to
RGBA with 16 or 8 bits, scaled as gst scales it: 1.0 and above is the largest value.
A picture with only a `Y` channel becomes gray. It reads the first part and the
largest level of scan line and tiled files. Deep data and subsampled channels fail.
The pixel aspect ratio of the file is on the output caps.

A file can be cut into buffers anywhere: its end follows from the chunk offsets.
Before anything is decoded a file is limited to 512 MiB, a picture to 16384 a side
and 256 MiB of RGBA with 16 bits, and all its samples to 2 GiB.

## FfmpegVideoEnc

`FfmpegVideoEnc` (`g2g-plugins/src/ffmpegenc.rs`, feature `ffmpeg`,
`cfg(target_os = "linux")`) is the encode-side mirror:
`Caps::RawVideo { format: I420, .. }` in,
`Caps::CompressedVideo { codec: H264, .. }` Annex-B out, via `ffmpeg-next`. It
gives the Linux production path a hardware H.264 encoder, the codec `WebRtcSink`,
`RtpH264Packetizer` and the RTSP server require. The other Linux encoders are
AV1, VP8/9 and MJPEG, which those H.264-only sinks do not accept.

| `Backend` variant | Encoder opened | Notes |
| :--- | :--- | :--- |
| `Nvenc` (default) | `h264_nvenc` | NVIDIA NVENC, hardware, realtime. The server-side render-and-stream path wants this. Fails loud at configure if absent. |
| `Software` | `libx264` | Portable CPU fallback for CI and no-GPU hosts, present only if libavcodec was built `--enable-libx264`. |
| `Vaapi(VaapiCodec)` | `h264_vaapi` / `hevc_vaapi` / `av1_vaapi` | VA-API on a DRM render node, launched as `vah264enc` / `vah265enc` / `vaav1enc`. |

The VA-API backend takes NV12 (and P010 on H.265), as gst's `va` encoders do.
Each system-memory frame is copied into a VA surface from a pool built on a
hardware frames context, then encoded with `rc_mode` CBR or CQP and `async_depth=1`. Under those
launch names the element takes gst's property names and units: `bitrate` in
kbit/s, `rate-control` (`cbr` | `cqp`), `qpp` (`qp` for AV1, the base q index),
`key-int-max` and `device-path`. libavcodec 7.1's `hevc_vaapi` on radeonsi codes
the driver's 16-aligned picture size with no conformance window, so the element
adds the crop to any H.265 SPS whose coded size exceeds the caps.

On Linux the VA-API backend also takes NV12 and P010 dma-bufs with no copy.
Each one is described as a DRM PRIME frame with its format modifier and mapped
onto a VA surface with `av_hwframe_map`. The mapped frame holds a share of the dma-buf
until the encoder releases the surface, so the producer cannot reuse the buffer
during the encode.

`max_b_frames = 0`, so output is in presentation order with no reorder hold.
Parameter sets are in band: the `GLOBAL_HEADER` flag is not set, so SPS/PPS ride
each IDR, the Annex-B stream a network sink expects. Each backend gets a
low-latency preset and tune, `p4`/`ll`/CBR/`delay=0` for NVENC and
`veryfast`/`zerolatency` for libx264. A downstream PLI
(`Reconfigure::ForceKeyframe`) forces an IDR on the next frame via `pict_type`.
The input frame's nanosecond PTS is mapped through the encoder's frame-index PTS
(`time_base = 1/fps`) and recovered on the output packet, surviving any reorder.

Rate control follows gst's x264enc `pass`: `cbr` (default) encodes at `bitrate`,
`quant` at the constant `quantizer` (`qp`, with `rc=constqp` on NVENC) and sets
no bitrate. Quantizer 0 on libx264 is lossless, High 4:4:4 Predictive with 4:2:0
input, and a test decodes it back bit for bit.

A round-trip test on the RTX 3060 encodes I420 through `Nvenc` and `Software` and
decodes back through `FfmpegVideoDec`, asserting Annex-B framing and I420 at the
original geometry. The `ffmpeg` feature is CI-excluded for libav version
sensitivity, so this runs on libav hosts.

## NvEnc

`NvEnc` (`g2g-plugins/src/nvenc.rs`, feature `nvenc` which implies `cuda`,
`cfg(target_os = "linux")`) is the zero-copy device-resident H.264 encoder. The
ffmpeg `Nvenc` backend takes system-memory I420 and copies it into libavcodec.
`NvEnc` ingests an NVDEC/CUDA NV12 surface (`MemoryDomain::Cuda`) in place and
drives the NVIDIA Video Codec SDK (`nvEncodeAPI`) directly, so pixels never leave
the GPU. It closes the native `FfmpegH264Dec(NvdecCuda) -> NvEnc` loop with no
PCIe download, the encode-side mirror of the `CudaToWgpu` import bridge
([ml.md](ml.md)), and is the egress half of the server-side
render-and-stream path fed by the wgpu-to-CUDA hand-off.

- Caps: `Caps::RawVideo { format: Nv12 | Rgba8 | Bgra8, .. }` in,
  `Caps::CompressedVideo { codec: H264, .. }` Annex-B out, a native
  `DerivedOutput` at the same dims and framerate. Caps do not encode the memory
  domain, so negotiation is identical to a system encoder. At runtime the frame
  must be `MemoryDomain::Cuda`, else `UnsupportedDomain`, the symmetric contract
  `FfmpegVideoEnc` upholds for `System`.
- NV12 input, the NVDEC hwframe domain, must be a contiguous surface: chroma at
  `luma_ptr + luma_pitch * height`, one base pointer plus pitch. RGBA input, the
  GPU-render domain reached via `WgpuToCuda`, is a single packed plane at
  `luma_ptr` with `luma_pitch = width * 4`, registered as NVENC `ABGR` for wgpu
  `Rgba8` byte order or `ARGB`, NVENC converting to H.264 colour internally.
- A change of input format, size, rate, colorimetry or pixel aspect closes the
  session, and the next frame opens a new one on an IDR with new output caps. The
  first frame after a `Flush` or a new `Segment` is an IDR in the same session.
  `ffmpegenc`, `vpxenc`, `av1enc` and `svtav2enc` open a new encoder for each of these.
  All announce new caps too.
- Bindings are hand-rolled FFI. As in the `cuda` module
  (`g2g-plugins/src/cuda.rs`), `cudarc` is not used: the element loads
  `libnvidia-encode` and `libcuda` with `dlopen` on first use, so a binary
  built with it starts on a machine without the NVIDIA driver, and `nvdec` /
  `nvenc` drop out of auto-plug and `encodebin` there. The SDK's version-tagged structs are
  transcribed `#[repr(C)]` with compile-time size assertions
  (`const _: () = assert!(size_of::<T>() == N)`) checked against the installed
  `nvEncodeAPI.h` (SDK 13.0, field offsets verified with `offsetof`), so a
  mismatched SDK fails the build rather than corrupting the wire layout. The one
  field-heavy codec-config union stays opaque as a correctly-sized `[u32; N]`:
  the driver fills it via `nvEncGetEncodePresetConfigEx` and only rate control
  and GOP are overwritten.
- The session opens lazily on the first frame, on that frame's `CUcontext`, the
  NVDEC source's context. Per frame: `nvEncRegisterResource`
  (`CUDADEVICEPTR`, NV12), `nvEncMapInputResource`, `nvEncEncodePicture`,
  `nvEncLockBitstream` to copy out Annex-B, then unlock, unmap, unregister.
- Low latency: preset P4 with the LOW_LATENCY tuning info, CBR, no B-frames
  (`frameIntervalP = 1`), and an infinite GOP (`NVENC_INFINITE_GOPLENGTH`) so
  IDRs are emitted only on the first frame and on a downstream PLI
  (`Reconfigure::ForceKeyframe`). Each forced IDR sets `OUTPUT_SPSPPS` so in-band
  parameter sets ride it. The NV12 nanosecond PTS round-trips through NVENC's
  `inputTimeStamp`.
- HEVC sits alongside H.264: `with_codec(VideoCodec::H265)` or the `codec`
  property switches the encode GUID to `NV_ENC_CODEC_HEVC_GUID` and the output
  caps to `CompressedVideo{H265}`, the path otherwise identical. P010 input maps
  to the 10-bit buffer format and the HEVC Main10 profile. P010 with
  `codec=h264` is rejected because NVENC has no 10-bit H.264.
- `gop-size` (-1 means infinite, the low-latency default) and
  `repeat-sequence-header` write `gopLength` / `idrPeriod` / `repeatSPSPPS`,
  re-applied live through `nvEncReconfigureEncoder`. The output-bitstream-buffer
  pool and runtime bitrate retarget are in place.
- `input_domains = {Cuda}`, so a CPU-side NV12 source gets a `CudaUpload` spliced
  in by the converter auto-plug ([caps.md](caps.md), the allocation
  cascade). The encoder itself
  stays Cuda-only.
- An on-hardware round-trip on the RTX 3060 synthesizes a CUDA-resident NV12
  surface, encodes through `NvEnc`, and decodes the Annex-B back through
  `FfmpegVideoDec` to the original geometry. It skips with no NVIDIA GPU, and the
  `nvenc` feature is CI-excluded.
- The session is a raw NVENC handle plus CUDA context driven through `&mut self`
  only, so `unsafe impl Send` rests on the same ownership-transfer argument as
  `FfmpegVideoEnc`.

## DmaBufToCuda

`DmaBufToCuda` (`dmabuftocuda`, feature `dmabuf-cuda`, Linux) copies RGBA or
BGRA dma-bufs into CUDA device memory on the same NVIDIA GPU, so `nvenc`
encodes them. Each dma-buf is imported as an EGLImage on the EGL device of the
`cuda-device-id` GPU, with its DRM format modifier, so NVIDIA's block-linear
buffers import as they are. `cuGraphicsEGLRegisterImage` maps the image as a
CUDA array, and one device copy writes it into a pitched buffer from a recycling
pool. The copy finishes before the frame is pushed, since the producer renders
into the dma-buf again once its share drops. The image and its registration are
kept per buffer, keyed by the dma-buf's inode, for up to 16 buffers. A cached
import of a 160x128 frame takes about 0.1 ms on an RTX 3060, against 0.6 to
1.1 ms when each frame is registered.

## NvDec

`NvDec` (`g2g-plugins/src/nvdec.rs`, feature `nvdec` which implies `cuda`,
`cfg(target_os = "linux")`) is the decode half of the pair, the mirror of
`NvEnc`. It promotes NVIDIA hardware decode from the `FfmpegH264Dec`
`Backend::NvdecCuda` flag, which reaches NVDEC through libavcodec's cuvid
hwaccel, to a first-class element driving the NVCUVID parser and decoder API
directly. With `NvDec -> ... -> NvEnc` both native, the whole H.264 transcode
loop stays on the GPU and out of libavcodec.

- Caps: `Caps::CompressedVideo { codec: H264, .. }` Annex-B in,
  `Caps::RawVideo { format: Nv12, .. }` out, a native `DerivedOutput`. The
  runtime `CapsChanged` carries the cropped display geometry the bitstream
  declares.
- Multi-domain output: `output_domains = {Cuda, System}`, reconciled in
  `configure_allocation` against the negotiated proposal
  (`resolve_for_producer`, the allocation cascade in
  [caps.md](caps.md)). A CUDA-capable consumer
  keeps each surface device-resident, the default `MemoryDomain::Cuda`. A
  System-only consumer makes the decoder download through `cuda::download_nv12`
  before emitting. Downstream demand alone decides.
- Callback model: a parser (`cuvidCreateVideoParser`) is fed the elementary
  stream and synchronously invokes three callbacks from inside
  `cuvidParseVideoData`. A sequence callback creates the `CUvideodecoder` once
  the SPS geometry is known, a decode callback runs `cuvidDecodePicture`, and a
  display callback fires when a frame is ready in display order. The display
  callback cannot `await`, so it maps the surface with `cuvidMapVideoFrame64` and
  pushes a ready frame onto a queue that `process` drains after the parse
  returns. The callbacks reach element state through a `*mut DecoderState` passed
  as the parser user-data, targeting a heap `Box` so it survives the runner
  moving the element between worker threads.
- Bindings are hand-rolled FFI: `libnvcuvid` and `libcuda` directly, no `cudarc`.
  NVCUVID exports real symbols with no `CreateInstance` dispatch table, unlike
  NVENC, so the calls are plain `extern "C"`. Structs are transcribed
  `#[repr(C)]` with compile-time size assertions against the installed
  `cuviddec.h` / `nvcuvid.h`. The per-picture `CUVIDPICPARAMS` is opaque: the
  parser fills it and the pointer goes straight to `cuvidDecodePicture`.
- Frame lifetime: each output frame carries a `CudaKeepAlive` that calls
  `cuvidUnmapVideoFrame64` on drop plus an `Arc` to the decoder, so the decoder
  and its CUDA context outlive any frame in flight. Decoder, context lock and
  context are destroyed in that order once the last frame is released. The
  element owns its own CUDA context, created at configure.
- Device selection: every element opening a CUDA context, its own or the
  device's primary one, takes the ordinal from a `cuda-device-id` property, that
  is `NvDec`, `CudaUpload`,
  `LocalCudaSrc`, `FfmpegVideoDec` on `Backend::NvdecCuda`, and read-only on the
  `WgpuToCuda` bridge whose device is fixed by the wgpu device it was built over.
  `CudaUpload` and `CudaGlSink` report their configured NVIDIA ordinal to the
  graph. `CudaDownload` follows the incoming frame's ordinal and reports it
  once the copy device is open. `FfmpegVideoDec` reports its configured NVIDIA
  ordinal on `Backend::NvdecCuda` and FFmpeg's default CUDA ordinal (0) on
  `Backend::NvdecCuvid`.
  The spec is declared once in `g2g-plugins/src/cudadeviceid.rs` so name, range
  and default cannot drift. It defaults to 0, is read when the context opens, and
  a later set is refused with `PropError::ReadOnly` because frames already in
  flight carry the old ordinal. Each emitted `OwnedCudaBuffer` reports it as
  `device_ordinal`, so a consumer can tell which GPU a surface lives on.
- HEVC and AV1 sit alongside H.264: input caps accept
  `CompressedVideo{H264|H265|Av1}`, and the codec is inferred and mapped to the
  `cudaVideoCodec` the parser and decoder are created for. A 10-bit stream
  decodes to a `P016` surface announced as `RawVideoFormat::P010`.
- A mid-stream resolution change reconfigures the live decoder in place with
  `cuvidReconfigureDecoder` when the new size fits, else rebuilds it. The CUDA
  context rides a separate `Arc` so in-flight frames survive the rebuild.
- Display delay defaults to 0, which shows a picture as soon as it decodes, and
  `max-display-delay` raises it up to 16, each step one picture of latency.
  B-frames come out in display order at 0. GStreamer uses 0 only for live
  pipelines and 4 otherwise for throughput, but an RTX 3060 decodes 1080p H.264
  at the same 590 fps with 0, 1, 2 and 4.
- H.264 and H.265 packets carry `CUVID_PKT_ENDOFPICTURE`, since every input
  frame is one access unit. Without it the parser decodes a picture only once
  the next one starts, one frame late.
- Auto-plug skips `NvDec` for a stream outside the size range
  `cuvidGetDecoderCaps` reports for its codec, AV1 below 128x128 on the RTX
  3060. The factory registers an input check (`ElementFactory::accepting_input`)
  that the search runs after the sink template matches. The first check queries
  device 0 through a temporary CUDA context and caches the result for the
  process. With no CUDA device auto-plug never picks `NvDec`. The IVF probe reports the
  header size so `filesrc ! decodebin` knows it when it plugs. The solver does
  not refuse: a demuxer's placeholder caps fixate to its range minimum before the
  real size arrives.
- An on-hardware test on the RTX 3060 runs the full native loop, a synthesized
  CUDA NV12 surface encoded by `NvEnc` and decoded by `NvDec` back to CUDA NV12,
  asserting geometry and, via a small device-to-host copy, real luma content. It
  skips with no NVIDIA GPU, and the `nvdec` feature is CI-excluded.
- Before it creates or reconfigures a decoder, the sequence callback asks
  `cuvidGetDecoderCaps` about the stream's codec, chroma format and bit depth,
  caching each answer for the element's lifetime, and refuses the stream with
  `CapsMismatch` and a logged reason when the GPU has no decoder for it, cannot
  output it to NV12 or P016, or the coded size is outside the minimum, maximum or
  macroblock limit. A CUDA or CUVID call that still fails logs the call and the
  driver's error name from `cuGetErrorName`. The open-caps probe behind autoplug
  stays silent, so a host without a GPU logs nothing.
- nvdec gives NVIDIA's parser one VP9 frame per parse call, splitting each
  superframe itself: the parser builds picture parameters the decoder rejects for
  some superframes taken whole (two hidden frames then a show_existing_frame),
  and the same frames parsed one at a time decode bit-exact. H.264 streams with
  more than one slice group (FMO) are refused from the PPS: the CUVID picture
  parameters carry FMO fields, but on an RTX 2080 Ti `cuvidDecodePicture` rejects
  those pictures and ffmpeg's `h264_cuvid` returns wrong ones.

## Decoder cost model

When the input caps carry a fixed picture size, `decodebin` picks the decode
chain with the lowest per-frame cost rather than the shortest one (M1718, the
rule is in [caps.md](caps.md)). The constants are one table in
`g2g-plugins/src/registry.rs`, applied with `ElementFactory::cost` and
`Registry::register_transfer_cost`.

A container's picture size reaches the plan through the primary-stream hook's
stream caps, read from the file's first 4 MiB. MP4 takes it from the sample
entry and Matroska from the Tracks pixel size. MPEG-TS takes it from the first
SPS in the video PID's PES units within the 4 MiB prefix. The last unit is
completed at the end of the prefix, so a one-frame file is sized too. The
decodebin primary-stream hook and the playbin / fan-out probe share this read.
A size the prefix does not give, or one outside the 16..65535 placeholder range,
leaves the stream unpriced, and the chain falls back to registration order.

Measured on 2026-10-20 on a Ryzen 7 6800U with an RTX 3060, while other builds
were running: a release `g2g-launch`, `filesrc ! decodebin ! fakesink` over a
300-frame clip, wall time divided by frames.

| input | `ffmpegdec` | `nvdec` + download | `vulkanvideodec` + download |
| :--- | :--- | :--- | :--- |
| 1920x1080 H.264 (2.07 MP, 3.1 MB NV12) | 1.3 ms | 3.3 ms | 4.6 ms |
| 3840x2160 HEVC (8.29 MP, 12.4 MB NV12) | 5.0 ms | 4.9 ms | 7.3 ms |

Derived constants: `ffmpegdec` 600 us per megapixel (0.63 and 0.60 measured),
`nvdec` 2800 us per frame, `vulkanvideodec` 3700 us per frame, `cudadownload`
170 us per MB and `wgpudownload` 290 us per MB. The download is priced for one
frame of the decoder's chosen output format, NV12 at 1.5 bytes per pixel. A
System-memory consumer crosses over at about 8 MP, so 4K HEVC takes `nvdec` and
1080p keeps `ffmpegdec`. The larger gain at 4K is CPU time: 12.6 s for the clip
in software against 0.5 s with `nvdec`.

`d3d12h264dec` was measured the same way on an RTX 3090 under Windows: 6.7 ms
per frame to system memory on a 300-frame 1080p clip. Its constant is 5800 us
per frame, the measurement minus the `wgpudownload` price of one 1080p NV12
frame.
`d3d12h265dec` and `d3d12av1dec` measured 5.2 ms and 5.4 ms per frame there, with
constants of 4300 us and 4500 us. All three cost more than software decode for a
System-memory consumer at 1080p, and a `WgpuTexture` consumer takes them because
their output needs no transfer.

`v4l2slh264dec` was measured the same way on an STM32MP257F-EV1 (Hantro G1, two
Cortex-A35 cores, kernel 6.6): 12.9 ms per frame at 1280x720 and 28.6 ms at
1920x1080, both 300-frame High profile clips with B-frames. Both come to 14 ms
per megapixel, so its constant is 13900 us per megapixel. About 20 ms of the
1080p frame is the CPU copy out of the capture buffer, which the kernel maps
uncached. The Hantro queues lack the V4L2 cache hint flag, and that kernel has
no dma-heap or udmabuf, so no cached capture memory is reachable. The constant
prices that copy, which a `DmaBuf` consumer skips: `v4l2slh264dec ! waylandsink
sync=false` shows 57.6 fps at 1080p and 59.1 fps at 720p, the panel's 60 Hz
refresh. Weston 13 there converts the NV12 with its own matrix, since it offers
no colour representation protocol.

`dav1ddec`, `rav1ddec`, the VA-API decoders and the other platform decoders are not
measured. Their cost is unknown, so a chain through one is never priced and the
score order picks as before.

A size reaches the search only from a probe that reads it: a raw Annex-B H.264
or H.265 file through `filesrc` (the content sniff parses the SPS), an IVF
header, and the SDP of an RTSP stream with audio that `uridecodebin` or
`playbin` probes. MP4, Matroska and MPEG-TS probes report no picture size, and
`rtspsrc ! decodebin` has no parse-time DESCRIBE, so those inputs keep the
shortest chain.

With `ffmpeg` built, `ffmpegdec` decodes AV1 ahead of `rav1ddec` (rank -10) and
`dav1ddec` (unpriced), so a test that needs the AV1 track selected checks the
demuxer's `stream` or the source's caps, not the decoder name.

## End-to-end RTSP pipeline

```
RtspSrc ──► H264Parse ──► [decoder] ──► [ML / display / encode]
(System / H264)            (System / DmaBuf / Cuda / D3D11Texture; NV12)
```

| Platform | Decoder element | Feature | Output |
| :--- | :--- | :--- | :--- |
| Linux software | `FfmpegH264Dec` (`Software`) | `ffmpeg` | `System` / I420 |
| Linux + NVIDIA | `FfmpegH264Dec` (`NvdecCuvid` / `NvdecCuda`) | `ffmpeg` + `cuda` | `System` / `Cuda` / NV12 |
| Linux + VAAPI | `FfmpegH264Dec` (`Vaapi`) | `ffmpeg` | `System` / NV12 |
| Windows | `MfDecode` | `mf-decode` | `System` / NV12 |

### RtspSrc and RtspSrcN

`RtspSrcN` (`rtspsrcn.rs`, `rtsp` feature) is the one RTSP client. It connects
via `retina` using RTSP/RTP over TCP (or the `protocols` order) with
`FrameFormat::SIMPLE`, so H.264 and H.265 arrive Annex-B with SPS/PPS ahead of
every keyframe, and it drops access units until the first keyframe of each
session so a mid-GOP tune-in never feeds a decoder slices without parameter
sets. RTP/JPEG (RFC 2435) arrives as one complete JPEG image per frame. Output
0 is the video, output 1 the first audio stream the SDP offers,
AAC via `mpeg4-generic` or G.711 via `pcma` / `pcmu`, as a `MultiOutputSource`.
Every track takes the same lower transport and one `FrameFormat::SIMPLE` SETUP,
so AAC arrives ADTS-framed and needs no out-of-band config. `with_credentials`
supplies the DESCRIBE/SETUP account, threaded into retina's `SessionOptions`.

`RtspSrc` (`rtspsrc.rs`) is `OnePortSource<RtspSrcN>`: a video-only `RtspSrcN`
run as a `SourceLoop`, its port 0 the single output. `OnePortSource`
(`oneport.rs`) takes the properties the single-output form exposes, here every
`RtspSrcN` property except `audio-format` and `onvif-metadata`, which pick the
pad set.

Negotiation connects, DESCRIBEs and SETUPs every subscribed track, retrying a
failed connect per the reconnect policy, so the video pad advertises the real
codec and geometry. `RtspSrcN` does this in `resolve_output_caps`, which the
graph runner awaits for a fan-out source and `OnePortSource` awaits in
`intercept_caps`. The first session of `run` PLAYs that set-up session instead
of connecting again. The geometry starts at a placeholder range when it is
absent from the SDP. `CapsChanged` carries the actual dimensions from the
first SPS or JPEG frame before downstream receives that picture.
`with_expected_dims` (or `width` and `height`) skips the connect and advertises
fixed H.264 geometry. Framerate comes from the VUI `timing_info`
(`time_scale / (2 * num_units_in_tick)`) when present, else a fixable
placeholder range.

The source reports live latency with a zero minimum. On a network failure with
`reconnect` set it pushes a `Flush` to every open pad, waits the backoff, and
connects afresh. The new session's timeline starts at the running time its
first frame arrives at.

A server that closes the connection mid-stream ends a recording, an SDP whose
`a=range` has an end such as `npt=0-30`, with `Eos`. On a live feed the close
is a lost session when `reconnect` is set, failing with
`G2gError::Network(NetworkFailure::Stream)` once the attempts run out, and an
`Eos` without it, as GStreamer's `rtspsrc` ends on a server EOF.

`stall-timeout` (milliseconds, 0 by default) ends a session that delivers
nothing for that long with the same `NetworkFailure::Stream`, so `reconnect`
retries it. A TCP connection over a link that dropped otherwise stays open until
the server's retransmit timer fires, up to about 30 s after a 30 s outage, and
then delivers the held-back backlog. A new connection does not inherit that
backoff and starts at the live edge. The same timeout bounds connect, DESCRIBE,
SETUP and PLAY, as `NetworkFailure::Connect`: a reconnect made while the link is
still down resends its SYN on the kernel's doubling backoff and otherwise waits
for the next resend after the link returns. gst's `rtspsrc` has no equivalent:
its receive timeout sends a keep-alive and keeps waiting.

Both RTSP clients fail DESCRIBE, SETUP, PLAY and depacketizer setup with
`G2gError::Network(NetworkFailure::Connect)`, and any error after media starts
with `G2gError::RtspStream`, logging retina's message on the element's category.
Retina's error kind is private, so a bad NAL and a dropped transport map to the
same variant.

The pads run on different RTP clocks, so each frame's PTS is
`Timestamp::elapsed`, normal play time against the server's `RTP-Info` origin
which spans both streams, converted at that stream's clock rate and rebased on
the session's first frame: one timeline with the stream's A/V offset intact.
`SenderTimelineShift` moves it onto the pipeline's running time at the arrival
of that first frame, as a live source stamps, so a sink anchored on the base
time presents it on time instead of the RTSP handshake's length late. Without a
pipeline clock the first session starts at zero. `InitialTimestampPolicy::Permissive` keeps a server that omits
`rtptime` playable, each stream starting at its own first packet. With one
stream set up retina starts it at its first packet whatever the policy, so the
video-only form stamps from its first emitted frame.

The audio pad negotiates at the decoder-facing caps, not the SDP's. A compressed
`sample_rate` is matched for equality (the negotiation lifecycle in
[README.md](README.md)), so AAC advertises the
`0/0` sentinel the demuxers use and G.711 the 8 kHz rate its decoder declares.

Pad count is fixed before the run, so the `playbin uri=rtsp://...` hook DESCRIBEs
first (`blocking_probe_tracks`) and declines to the single-pad `RtspSrc` chain
for a video-only stream. A launch line declares the count by linking pads:
`rtspsrcn name=s location=... s. ! ... s. ! ...`. gst's `rtspsrc` has a pad per
stream, so `rtspsrc` is registered both as the `RtspSrc` source and as this
fan-out source, and the parser builds the fan-out form when more than one of its
pads is linked, or when the one linked branch does not take video. The fan-out
form always has a second pad, audio unless `onvif-metadata` takes it, and each bare `s.` takes the first free
pad whose kind its first element takes, as gst links a pad by caps.

### OnvifSrc

`OnvifSrc` (`onvif` feature) is the ONVIF control plane in front of `RtspSrc`. An
ONVIF camera does not stream over ONVIF: its SOAP services tell you the RTSP URL.
`discover` sends one WS-Discovery `Probe` to the `239.255.255.250:3702` multicast
group and collects each camera's device-service URL from the `ProbeMatch`
`XAddrs`. `resolve_stream_uri` then runs `GetCapabilities`, `GetProfiles`,
`GetStreamUri`, authenticated with a WS-Security `UsernameToken` digest
(`Base64(SHA1(nonce ++ created ++ password))`).

The element resolves the RTSP URI lazily during negotiation (`intercept_caps`),
builds an inner `RtspSrc` once forwarding the same credentials, since cameras
gate the media stream behind the device account, and delegates the rest of the
`SourceLoop` to it. The SOAP layer is hand-rolled, fixed request templates plus
`roxmltree` response reads, to avoid the git-only `onvif` / `schema` crate tree.
The footprint is reqwest, roxmltree, sha1, base64 and getrandom. Its scope is
discovery and stream-URI resolution.

### ONVIF analytics metadata

The camera's scene description is a separate RTSP track, `m=application` with an
`a=rtpmap` encoding name of `vnd.onvif.metadata` or `vnd.onvif.metadata+gzip`
(Streaming Specification 5.2.2.4). `RtspSrcN` subscribes it on a pad of its own
when `onvif-metadata` is set, after video and audio. The property is off by
default, so an existing consumer and the `playbin` hook negotiate what they did
before, and when a launch line links only two pads the metadata pad takes the
audio one's slot rather than growing the element past what was linked.

retina concatenates the RTP payloads to the marker bit, which closes one XML
document. The element inflates a gzip member with `zlib-rs` and
bounded output, and emits the whole `tt:MetadataStream` document as one
`Caps::OnvifMetadata` frame. retina builds no depacketizer for the
`vnd.onvif.metadata.gzip` spelling, and a set-up stream retina cannot
depacketize fails the whole session, so a track advertised with that spelling,
or with an EXI coding which g2g has no decoder for, is logged and left alone.

### onvifmetadataparse

`onvifmetadataparse` (`onvifmetadata.rs`, `onvif` feature) splits a document into
one frame per `tt:Frame`, sharing the input buffer rather than copying it, and
attaches that frame's objects as an `AnalyticsMeta`: one `ObjectDetection` per
`tt:Object` with a usable `tt:BoundingBox`, a `Tracking` node holding its
`ObjectId` related to it by `Tracks`, and a `Contains` relation for a `Parent`
attribute naming an object in the same frame. Class names come from either
encoding of `tt:Class`, the current `tt:Type Likelihood="..."` list and the
legacy `tt:ClassCandidate` pairs, the likeliest one naming the detection.

Coordinates pass through the `tt:Transformation` stack (`t' = v·s + t`,
`s' = u·s`) into the ONVIF normalized frame system, then are remapped from
`[-1, 1]` about the picture centre with `y` up to the `BBox` convention of
`[0, 1]` from the top-left with `y` down. Elements are matched by namespace and
local name, never by prefix. A payload holding several concatenated
`<?xml ...?>` roots is cut at each declaration and parsed separately. Frame and
object counts and element depth are bounded, and a malformed document yields no
output.

The `tt:Event` part becomes one more output frame, after the analytics ones,
carrying an `OnvifEventMeta` (defined in `onvifmetadata.rs`, not `g2g-core`)
with one `OnvifEventMessage` per `wsnt:NotificationMessage` directly under a
`tt:Event`: the `wsnt:Topic` text as written, the `tt:Message` `UtcTime`, its
`PropertyOperation` (`Initialized`, `Changed`, `Deleted`) and the `tt:SimpleItem`
name-value pairs of its `Source`, `Key` and `Data` groups. Field names follow
`onvif.xsd` (`tt:Message`, `tt:ItemList`), `metadatastream.xsd`
(`tt:EventStream`) and WS-BaseNotification `b-2.xsd`. `tt:ElementItem`s are
skipped. The frame takes the input document's `WallClockMeta` rather than a
message's `UtcTime`, as GStreamer's `onvifmetadataparse` times non-frame
elements by the buffer that carried them. A message that breaks the schema (no
readable `UtcTime`, an unknown `PropertyOperation`, an item without its `Name`
or `Value`) is dropped alone. Messages per document
(`MAX_EVENT_MESSAGES_PER_DOCUMENT`), items per message (`MAX_ITEMS_PER_MESSAGE`)
and topic, name and value length (`MAX_EVENT_TEXT_BYTES`) are bounded: past the
first bound the rest are dropped, past the other two the message is.

### onvifmetadatacombiner

Sync is by wall clock, not RTP time: the Streaming Specification gives the
metadata track's RTP timestamps no meaning and makes a `tt:Frame`'s `UtcTime` the
name of the picture it describes. `WallClockMeta` (`g2g-core`, nanoseconds since
the Unix epoch) carries that instant on both sides. `RtspSrcN` keeps the latest
RTCP sender report per stream and computes each frame's wall clock as the
report's NTP instant plus the signed 32-bit RTP difference converted at the
stream's clock rate, so a timestamp wrap reads as a frame just before the report
rather than most of a wrap after it. Before a stream's first report its frames
carry no wall clock.

`onvifmetadatacombiner` merges the two pads by that clock, falling back to PTS on
the play timeline when either side lacks it. It holds each video frame until
metadata at or past the end of the frame's window arrives, or for at most
`latency` (default 200 ms) of stream time, attaches the metadata whose instant
falls in the frame's window, its own duration else the next frame's start,
appends to whatever `AnalyticsMeta` a detector upstream already wrote rather than
replacing it, appends event messages to the frame's `OnvifEventMeta` the same
way, and drops metadata more than `max-lateness` (default 200 ms) behind
the video unless a held frame can still take it. An EOS on either pad flushes
what is held, so a silent metadata pad never stalls the video. Frames leave only
when a packet arrives, so with the metadata pad silent a frame waits until the
first video frame at or past `latency`, and the reported latency is `latency`
plus one video frame period.

### relationmeta2onvifmeta and onvifmetadataextractor

The sending half, after gst's elements of the same names.
`relationmeta2onvifmeta` writes each frame's `AnalyticsMeta` as one
`tt:MetadataStream` document (`write_metadata_document`) and attaches it as
`OnvifDocumentMeta`, an empty `tt:Frame` when the frame has no analytics. A
detection becomes a `tt:Object` with a `tt:BoundingBox` and `tt:CenterOfGravity`
in the normalized frame system, so no `tt:Transformation`, with y up as the
Analytics Specification has it. gst's reader and writer treat that system as y
down, so gst draws g2g's boxes upside down and g2g reads gst's upside down. The
`ObjectId` is the detection's tracking id, else its node index in the frame, and
the class is a `tt:Type` with its `Likelihood`. The element maps PTS to wall clock
through a `PtsWallClock` fixed by its first frame, attaches that instant as
`WallClockMeta`, which survives an encoder, and writes `UtcTime` one 90 kHz tick
later with nine fractional digits, since a receiver rebuilds the picture's time
from a 90 kHz RTP timestamp and a window that starts exactly there can lose it to
rounding. `onvifmetadataextractor name=e` sends the video on from `e.src` and
the document from `e.meta_src` as `Caps::OnvifMetadata`, a gap for a frame with
none, and `remove-metadata` strips the document from the video.

## Zero-copy NVDEC to CUDA to GPU display

`Backend::NvdecCuvid` decodes on the GPU but copies NV12 back to system memory,
and the glass-to-glass floor is then dominated by the PCIe round-trip plus the
sink's CPU NV12-to-XRGB convert. The CUDA-resident path keeps decoded NV12 in
device memory end-to-end so a GPU consumer such as a display takes the handoff
without a host round-trip.

`MemoryDomain::Cuda(OwnedCudaBuffer)` lives in `g2g-core` and is
platform-agnostic. `OwnedCudaBuffer` carries the two NV12 plane device pointers,
luma Y and interleaved chroma UV, row pitches, dims, the `CUcontext`, and a boxed
`CudaKeepAlive` owner. Core never links CUDA: the producing element supplies the
owner as a trait object, and dropping the buffer releases the backing allocation.
A producer that pushes a frame before its GPU writes finish returns the CUevent
recorded after them from `CudaKeepAlive::ready_event`. A consumer that reads on a
CUDA stream waits on it with `cuStreamWaitEvent`, and one that reads on the host
or hands the pointers to another API (`nvenc`, the GL interop sinks,
`localcudasink`, the Python host) calls `wait_until_ready` first. Both default to
a frame that is already complete. `nvdec` records its event after
`cuvidMapVideoFrame64`, which queues the surface's post-processing on the legacy
default stream, and a non-blocking stream does not wait on that stream. A consumer finishes reading a frame before it
drops it, since producers recycle the memory on drop. A consumer that hands the
pointers to work it cannot wait on, as the Python host does, passes the frame to
`release_after_stream`, which drops it once the work queued so far on a given
stream completes.
`AllocationParams::cuda(...)` makes `MemoryDomainKind::Cuda` a cross-element pool
domain in the allocation negotiation ([caps.md](caps.md)).

`Backend::NvdecCuda` opens the generic `h264` codec with an
`AV_HWDEVICE_TYPE_CUDA` device and a `get_format` hook selecting
`AV_PIX_FMT_CUDA`. The resulting `AVFrame` is the keep-alive that owns the device
pointers wrapped into `OwnedCudaBuffer`.

### CUDA and GL interop

CUDA can only export VMM-allocated memory (`cuMemCreate` / `cuMemMap`) to a
dma-buf fd, and NVDEC decoder frames come from libavcodec's CUDA hwframe pool,
not VMM. The NVIDIA proprietary driver also does not import foreign dma-bufs
reliably through `nvidia-drm`. Presentation therefore uses CUDA-GL interop, the
path NVIDIA's `FramePresenterGL` sample takes:

1. Create an EGL context on the display surface.
2. Register a GL texture with `cuGraphicsGLRegisterImage` once.
3. Per frame: `cuGraphicsMapResources`, `cudaMemcpy2D` (device→device,
   honouring source pitch) the NV12 planes into the GL resource,
   `cuGraphicsUnmapResources`.
4. Sample Y + interleaved UV in a fragment shader (BT.601/709 limited range),
   present via `eglSwapBuffers`.

This is not strictly zero-copy, one device-to-device copy goes into the GL
texture, but it removes the PCIe round-trip and the CPU colour convert.

Bindings are hand-rolled FFI. `cudarc` has no CUDA-GL interop wrappers such as
`cuGraphicsGLRegisterImage`, and its safe API assumes it owns the `CudaContext`,
whereas the `CUcontext` is created and owned by ffmpeg's hwdevice and carried on
`OwnedCudaBuffer`. The needed surface is small: `cuCtxPushCurrent_v2` /
`_PopCurrent_v2`, `cuMemcpy2D_v2`, and the GL-interop quartet
`cuGraphicsGLRegisterImage` / `cuGraphicsMapResources` /
`cuGraphicsSubResourceGetMappedArray` / `cuGraphicsUnmapResources`. The plugin
links `libcuda` directly.

### CudaDownload, CudaGlSink, CudaKmsSink

- `CudaUpload` and `CudaDownload` (`cuda` feature) are `Identity(NV12)`
  transforms between `MemoryDomain::System` and `MemoryDomain::Cuda`. Both run
  in the device's primary context, each on its own non-blocking stream, and copy
  with `cuMemcpy2DAsync` through pinned host memory from `cuMemAllocHost`.
  `CudaUpload` offers its pinned buffers upstream through
  `AllocationParams::host_allocator` and copies any other system frame into one
  first. It writes into pitched device buffers from a pool that the frames
  return to on drop, and pushes each frame once its copy is queued, with the
  copy's event as the frame's ready event. `CudaDownload` makes its stream wait
  on the input's ready event, copies into a pinned buffer, and waits for the
  copy on tokio's blocking pool, so the runner keeps polling the other elements
  while the copy runs. `nvdec` downloads through the same copier when
  negotiation settles its output on `System`, for NV12 and P010. A copy from a frame allocated in another context on the
  same device, such as an `nvdec` frame, matches an ffmpeg software decode byte
  for byte.
- `CudaGlSink` (`cuda-gl` feature, Linux + NVIDIA) holds an EGL context on a
  Wayland surface (`wl_egl_window` from SCTK), a `glow` GL ES 3 program with the
  two NV12 textures, and the per-frame map, copy and unmap render loop via the
  CUDA-GL interop entry points. On an RTX 3060 its present latency is about
  10.7x lower than `NvdecCuvid -> WaylandSink` at 1080p.
- `CudaKmsSink` (`cuda-kms` feature, Linux + NVIDIA) is the tty and
  no-compositor counterpart: the same CUDA-GL interop and NV12-to-RGB shader,
  shared via the `glnv12` module, but EGL renders into a GBM surface scanned out
  via DRM page-flips instead of a Wayland surface. It needs DRM master, a bare VT
  or a DRM lease. The shared render half is the validated `CudaGlSink` path.

## Vulkan Video (vendor-neutral GPU-resident decode)

The NVDEC to CUDA to wgpu path is vendor-locked: CUDA has no AMD or Intel analog,
so a wgpu-based consumer such as a game engine or visualization viewer that wants
hardware decode straight into its own render device gets it only on NVIDIA.
`VulkanVideoDec` decodes with `VK_KHR_video_queue` and `VK_KHR_video_decode_*` on
the same Vulkan device wgpu already runs, so the decoded `VkImage` is imported as
a `wgpu::Texture` with no download and no second interop bridge. One element
covers AMD (RADV), NVIDIA and Intel (ANV), each validated as hardware is
available.

### Capability probe

`vulkanvideo::probe_decode_caps` reaches the adapter's raw `ash` handles via
`as_hal::<Vulkan>()`, finds a decode-capable queue family, and queries
`vkGetPhysicalDeviceVideoCapabilitiesKHR` for H.264, H.265 and AV1. It returns
the coded-extent range, DPB slot and active-reference budget, and the
`DPB_AND_OUTPUT_COINCIDE` flag that `intercept_caps`, DPB sizing and the decode
model negotiate against. On the RTX 3060: H.264 to 4096 square, H.265 and AV1 to
8192 square, output coincides with the DPB. On the Radeon 680M under Mesa RADV:
H.264 to 4096 square, H.265 and AV1 to 8192x4352, output distinct from the DPB.

The query returns a generic `ERROR_INITIALIZATION_FAILED` unless the
codec-specific output caps struct (`VkVideoDecodeH264/H265/AV1CapabilitiesKHR`)
is chained alongside `VkVideoDecodeCapabilitiesKHR`, with a
`VkVideoDecodeUsageInfoKHR` on the profile.

### Device and session setup

The element is mostly reuse. The `VkImage` to `wgpu::Texture` import
(`cudawgpu.rs` / `dmabufwgpu.rs` `texture_from_raw` plus
`TextureMemory::External`, [ml.md](ml.md)), custom Vulkan device
creation with extra extensions from the `cuda-wgpu` device path, the multiplanar
NV12-to-RGBA `VkSamplerYcbcrConversion` compute pass shared with the Android
`mediacodec-wgpu` decoder, the Annex-B plus SPS/PPS front-end (`h264parse` and
h265parse), and the allocation-domain auto-plug (the allocation cascade in
[caps.md](caps.md)) all
already exist.

New is the decode session itself: a `VkDevice` with a
`VK_QUEUE_VIDEO_DECODE_BIT_KHR` queue adopted into wgpu via `create_from_hal`,
the integration point that matters since wgpu will not request a decode queue on
its own, a `vkGetPhysicalDeviceVideoCapabilitiesKHR` probe feeding
`intercept_caps`, a `VkVideoSessionKHR` / `VkVideoSessionParametersKHR` whose
`Std*` parameter structs are populated from the parsed SPS/PPS/VPS, DPB
reference-slot management, and the `vkCmdDecodeVideoKHR` recording with output
pipelined through the YCbCr pass on an in-flight ring. The `Std*` mapping is the
correctness-critical part, one mapping module per codec, re-emitted on mid-stream
change via `CapsChanged`.

A session's `maxCodedExtent` is the device's maximum, not the stream's geometry.
It is only an upper bound and each picture resource carries its real extent.
Sizing the session to the picture made the NVIDIA driver refuse whole small
geometries with `ERROR_INVALID_VIDEO_STD_PARAMETERS_KHR`.

Every image the session writes, DPB slot and decode output, is created at the
picture extent rounded up to the device's `pictureAccessGranularity`, the unit in
which a decode accesses a picture resource. The readback copy takes the picture's own extent back out of that
image, and the YCbCr compute pass is given the padded extent so its normalized
coordinates still land on the picture's texels. The padding never reaches an
output frame: `output_extent` is the picture size the caller gets, `coded_extent`
the size every picture resource is bound at, which the spec requires to stay
inside the device's coded-extent range.

Below the device's minimum coded extent no codec decodes correctly. H.264 comes
out wrong on RADV or loses the device on NVIDIA. AV1 comes out flat gray on
NVIDIA, whose AV1 minimum is 128x128. H.265 comes out wrong on the RTX 2080 Ti,
whose minimum is 144x144, though the RTX 3060 decodes it correctly. Session
creation refuses a stream of any codec below the minimum with `StreamRefused`,
which names the cause and which the element reports as `CapsMismatch`. H.264 other than 8-bit
4:2:0 or monochrome is refused the same way (`m3230_vulkan_h264_chroma_formats`). An AV1 frame can be coded smaller than its
sequence's maximum size, so the decoder also refuses each AV1 frame coded below
the minimum. Above the device's maximum coded extent the session clamps the
picture and decodes zeros, so session creation refuses an H.264 or H.265 stream
larger than the maximum the same way (the RTX 3060's H.265 maximum is 8192,
below `PICSIZE_A` / `PICSIZE_B` at 8440). An AV1 sequence maximum may exceed the
device's while its frames do not, so AV1 is refused per frame instead. Auto-plug skips `vulkanvideodec` for the same sizes through an input
check (`ElementFactory::accepting_input`), so `decodebin` takes a software
decoder. The check compares an H.264 stream at its macroblock-aligned coded size,
which is what the device minimum applies to. The check reads the decode capabilities of
the GPU the element would open, once per process on first use, and refuses every
input when no Vulkan video device answers, as on a GPU whose Vulkan driver has no
video queue.

An AV1 session is created with the stream's own profile, chroma subsampling and bit
depth. The driver is asked for the decode capabilities of that profile first, and a
stream it does not support is refused. The output is NV12 or P010, so a profile the
driver decodes to another format is refused too. An RTX 3090 supports 4:2:0 at 8 and
10 bits only: it decodes a monochrome stream to flat gray in a 4:2:0 session.

`H265ParameterSetTable::active` refuses H.265 parameter sets with a size or count
outside the range of the specification, before `vulkanvideodec` or `d3d12h265dec`
passes them to a driver.

`vulkanvideodec` drops pictures up to the next keyframe after a damaged access unit and
asks upstream for one, as `HardwareDec` does. The refusals that count as damage are
listed per codec in `h264dpb.rs`, `h265dpb.rs` and `av1dpb.rs`, shared with the D3D12
decoders. They include an AV1 frame that names an empty reference slot. Until the first
decoder is built, a damaged access unit is skipped.

The output is the stream's crop rectangle of the coded picture: the H.264 SPS
frame crop or the H.265 SPS conformance window, so a 1080p H.264 stream coded at
1920x1088 comes out 1920x1080. The session computes it once from the SPS as
`output_offset` plus `output_extent`, and every output path reads from that
offset: the readback copy, the YCbCr compute pass (pushed as the sample origin),
and the two-plane texture copy. The H.265 VUI default display window is not
applied, matching ffmpeg's default. A crop that reaches outside the coded picture
or leaves it empty fails session creation with `UnsupportedStream`.

Only AV1 produces an odd picture size, since its frame size is any value, while
H.264 and H.265 crop a 4:2:0 picture in two-sample units. The images are always
even, so the readback copies `ceil(w/2) x ceil(h/2)` CbCr pairs out of them, the
tight NV12 / P010 layout of the core caps, with the chroma plane starting on a
4-byte boundary of the readback buffer as a copy on a transfer-only queue needs.
Film grain repeats the last luma column for the chroma average of an odd width,
as dav1d does. The RGBA outputs carry any size. Vulkan and wgpu both reject a
4:2:0 multi-planar image with an odd side, so the two-plane `NV12` / `P010`
texture output of an odd picture is a texture one column or row larger, filled
from the coded image (decoded samples past the picture edge, since the coded
size is aligned) or left zero on the film-grain upload, and the frame's
`OwnedWgpuTexture` / `OwnedVulkanTexture` carries the picture size. A consumer
reads the picture at that size, never at the texture's: `wgpudownload` copies
each plane at the picture extent, which gives the tight layout again, and
`wgpusink` indexes both NV12 blits with the negotiated size.

A driver reporting `DPB_AND_OUTPUT_COINCIDE` decodes into its reference slot, and
one image per slot serves as both. A driver that does not, Mesa RADV for all
three codecs, writes the picture into a second image in the same decode
operation. There the format query runs twice, once for `VIDEO_DECODE_DST_KHR` and
once for `VIDEO_DECODE_DPB_KHR` alone (the combined query returns no format at
all, which is what used to fail every session create), and each DPB slot is
created in the reference format with the DPB usage bit alone, paired one to one
with an output image in the decode format carrying the output bit plus
`TRANSFER_SRC` and, on the GPU path, `SAMPLED`. The decode binds the slot as its
setup reference and the paired image as `dstPictureResource`; reference lists
keep naming slot images. Every reader, the readback copy, the YCbCr pass, the
two-plane copy and the film-grain read-back, takes the paired output image in
`VIDEO_DECODE_DST_KHR` layout instead of the slot in `VIDEO_DECODE_DPB_KHR`, and
skips the transition back that keeps a coincide slot a valid reference. Pairing
per slot rather than per decode is what makes AV1 `show_existing_frame` and
reorder re-display need no copy: a slot's picture stays readable until that slot
is decoded into again, which cannot happen while it is still referenced.

A driver that does not report `SEPARATE_REFERENCE_IMAGES`, the NVIDIA driver for
all three codecs, requires every reference slot of a
session to be a layer of one image. There the DPB is one image with an array
layer per slot and a single-layer view per slot. The picture resource binds that
view, so its `baseArrayLayer` is 0, and every barrier, readback copy, plane copy
and sampling view names the slot's layer: a barrier over the whole image would
take the other slots' references to `UNDEFINED` with it. A driver that reports the
capability, RADV, gets one image per slot. Distinct-model output images are never
references and stay one image per slot on both.

A video-decode-only queue family, which is what RADV exposes, supports no
transfer commands, so the readback copy cannot ride in the decode's own command
buffer. There the copy is recorded on the compute family's queue instead and
submitted after a per-ring-slot semaphore the decode signals, and every readable
picture image is `CONCURRENT` across the families that touch it. The decode queue
copies in its own command buffer when its family allows it, which is one
submission per picture instead of two.

Session and DPB rebuild mid-stream on any in-band parameter-set change, keyed by
a byte fingerprint of the AU's parameter sets. That covers geometry and
same-geometry content such as a profile or entropy-mode switch, while
byte-identical keyframe re-sends keep the session. The outgoing decoder's
pipelined tail is flushed first so no frame is lost.

Output caps are `Caps::RawVideo { format: Rgba8, .. }` in
`MemoryDomain::WgpuTexture`, optionally `VulkanTexture` or multiplanar NV12.
Negotiation and the frame keep-alive follow the `NvDec` multi-domain pattern.

### H.264

Session plus `Std*` SPS/PPS mapping, IDR then full-DPB P-frame decode bit-exact
against the ffmpeg software decoder, the zero-copy `VkSamplerYcbcrConversion`
NV12-to-RGBA import into a `wgpu::Texture`, the `VulkanVideoDec` streaming
element and its `WgpuSink` present, and `produces(WgpuTexture)` auto-plug.

The `WgpuTexture` output offers `Rgba8` first, then `Nv12` and `P010`. When the
solved caps pin either two-plane format, the converter copies the decoded slot's
two planes into a fresh image of the decoder's own format
(`YcbcrConverter::copy_nv12`, a plane-wise `vkCmdCopyImage` on the compute queue
in place of the ycbcr dispatch) and imports it as a `TextureFormat::NV12` (8-bit
`G8_B8R8`) or `TextureFormat::P010` (10-bit `G10X6`) wgpu texture behind
`WgpuNv12Texture`, so a consumer samples the planes through `Plane0` / `Plane1`
views with no colour conversion. Those views are in each plane's own format, so
the copy image is created `MUTABLE_FORMAT | EXTENDED_USAGE`, as wgpu creates its
own two-plane textures. The decode device requests whichever of
`TEXTURE_FORMAT_NV12` / `TEXTURE_FORMAT_P010` the adapter offers.

A stream's bit depth is only known once its parameter sets parse, long after the
caps solve, so the source pad offers both formats and the solve picks `Nv12`
when downstream takes either. The solved caps the runner hands the decoder
therefore choose only two-plane against RGBA: every path announces the format
its frames carry, `Nv12` or `P010`, from the decoded bit depth, in a
`CapsChanged` ahead of the first frame. A downstream capsfilter pinning the other
format refuses that `CapsChanged` with `CapsMismatch`, so samples are never
mislabelled or truncated.

The same copy backs the `VulkanTexture` output domain: the frame carries the raw
`VkImage` handle, `VkFormat` and geometry in `OwnedVulkanTexture`, and its
keep-alive downcasts to `VulkanImageOwner` for the `ash` device and the wgpu
texture that owns the image, so a Vulkan-native consumer such as an encoder or
presenter reads the picture where the decoder left it, idle in
`SHADER_READ_ONLY_OPTIMAL`. `vulkandownload` reads it back to system memory.

### Texture layouts

The caps say a `WgpuTexture` frame is NV12 but not which of the two NV12 texture
layouts it is, so a consumer reads that off the texture per frame.
`gpu::texture_layout` maps `R8Uint` to the packed plane the CUDA and dma-buf
bridges allocate, `TextureFormat::NV12` and `TextureFormat::P010` to the
decoder's two planes, and an uncompressed colour format to a finished picture.

wgpu refuses to bind a multi-planar texture whole, so the planes come from
`gpu::nv12_plane_views`: full-size `Plane0` and half-size `Plane1`, each viewed
in the plane format the texture's own format dictates (`R8Unorm` / `Rg8Unorm` for
NV12, `R16Unorm` / `Rg16Unorm` for P010) and each a `texture_2d<f32>`. A P010
sample is the 16-bit word over 65535, and the shader scales it by 65535/65280 to the
8-bit code over 255 that the YCbCr weights take. `WgpuSink` holds a blit
pipeline per layout and picks one per frame, so one sink negotiated for NV12
renders the same picture from a decoder's texture and from a system-memory upload
of the same clip. Its two NV12 fragment stages share one `ycbcr_to_rgb` step and both fetch
the nearest chroma texel, since a filtered chroma sample sits a quarter texel off
the chroma grid and shifts colour across edges. `g2g-ml`'s `WgpuPreprocess` does
the same on the compute side, with a second import pipeline binding the two plane
views. The consumers that only read a finished picture, `WgpuCompositor`
and the Bevy plugin, reject either NV12 layout rather than
sampling a luma plane as colour.

### Streaming and random-access models

Two consumption models sit on the same `H264DpbDecoder`. The streaming
`VulkanVideoDec` is a push `AsyncElement` for pipelines. `VulkanVideoPlayer` is a
random-access pull frame server (`frame_at(pts)` / `frame_at_index`) that indexes
GOPs and POC (`index_pictures`), `reset`s and decodes forward from the enclosing
random-access point on a seek (`decode_range_to_texture`), and caches decoded
textures keyed by decoding index. It is the timeline scrubber a wgpu
visualization viewer needs, whose native decode is typically CPU software plus a
GPU upload copy, and the `vulkan_video_scrubber` example drives it interactively.

The player drives H.264 and H.265, the codec sniffed by `sniff_annexb_codec`
behind a `PlayerDecoder` enum. Its seek point is the nearest IRAP, an IDR for
H.264 and an IDR / CRA / BLA for H.265 (`PictureMeta::is_random_access`), so
scrubbing into a late open-GOP GOP tunes in at that GOP's CRA and discards its
RASL instead of decoding from the leading IDR. A leading picture, a CRA's RASL /
RADL whose POC precedes its CRA, instead seeks from the random-access point
before that CRA and decodes continuously through it so its references exist.

A forward seek within reach keeps decoding rather than re-decoding from the
keyframe, so linear playback is O(n) coded pictures, not O(n^2). Display order is
by GOP then POC since POC resets at each IDR. The decoded-frame cache is LRU and
bounded by both a frame count and a byte budget, the bound that matters at 4K and
8K where a count alone pins gigabytes, and `set_cache_traversed` optionally
caches every traversed picture on a decode range so a backward scrub within a GOP
is free.

Decoded frames are consumable by an application-owned wgpu render pipeline, not
just `WgpuSink`: the imported RGBA texture carries `TEXTURE_BINDING`, so a
foreign pipeline on the shared decode device samples it zero-copy
(`m500_vulkan_video_embed` plus the `vulkan_video_engine_embed` example), the
integration primitive a Bevy viewer-renderer consumer builds on.

### H.265

`parse_h265_vps/sps/pps` plus `extract_h265_parameter_sets` read the RBSP, which
starts at `nal[2..]` because the NAL header is two bytes, including the full
`profile_tier_level` and the short-term reference-picture sets, parsed to
canonical explicit form. An inter-RPS-predicted set is derived per H.265 7.4.8.
`to_std_h265_params` maps them onto the `StdVideoH265*` layout, returning a
`StdH265Params` bundle that owns the pointee blocks the SPS/VPS reference by
pointer: profile-tier-level, DPB manager, short-term RPS list.
`create_h265_session`, via `open_h265_decode_device`, builds the
`VkVideoSession` plus parameters, driver-validated on the RTX 3060.

`H265DpbDecoder` decodes pixels: per-picture slice-segment-header parse
(`parse_h265_slice_header`), picture-order-count per 8.3.1,
reference-picture-set DPB management, and the reference-slot lists
(`RefPicSetStCurrBefore/After`, POC-keyed reference info) handed to
`vkCmdDecodeVideoKHR`, reusing the H.264 DPB machinery. The whole fixture of
IDR and CRA GOPs decodes bit-exact against the ffmpeg software decoder on the
3060, also straight to GPU-resident RGBA `wgpu::Texture`s.

The decoder keeps the newest VPS, SPS and PPS of each id and parses each slice
against the sets its PPS names. When a picture's sets differ from the ones its
session parameters hold, it creates new session parameters, draining the ring
first. The element rebuilds the session only when the active SPS of an access
unit's first slice changes the picture size, conformance window, DPB size or
bit depth, and that SPS can be activated by a slice in an access unit that
carries no SPS. Scaling lists, coded or default, and non-uniform tile widths go
into the Std SPS and PPS. The DPB is sized from the highest sub-layer's
`sps_max_dec_pic_buffering`. Every decoded picture stays a short-term reference
until a later reference-picture set drops it, so sub-layer non-reference
pictures still serve higher sub-layers. Output follows C.5.2: the reorder
buffer bumps on `sps_max_num_reorder_pics` or when the references plus the
waiting pictures exceed the DPB. It drops pictures with `pic_output_flag` 0. At
an IRAP that starts a coded video sequence it drops the waiting pictures on
`no_output_of_prior_pics_flag`, or on a CRA. An end-of-sequence NAL makes the
next CRA start a sequence, which skips its RASL pictures and resets the
order-count MSB.

Both paths frame slices with a 3-byte start code (`00 00 01`). NVIDIA's Vulkan
HEVC slice-header parser breaks every non-IDR slice on a 4-byte one, and ANV
starts the H.264 slice read three bytes past each slice offset.

### Long-term reference pictures

The SPS long-term table rides `pLongTermRefPicsSps`. The slice header's long-term
entries, SPS-indexed and slice-coded with the accumulated `DeltaPocMsbCycleLt`
per 7.4.7.1, resolve against the DPB by full POC when the MSB cycle is present
and by POC lsb alone otherwise. The RPS prune keeps long-term-listed pictures,
`RefPicSetLtCurr` carries the used-by-current slots, and each reference's `Std*`
info flags its short-term or long-term marking. That marking changes the driver's
MV scaling, so a wrong one corrupts prediction silently instead of erroring.

Two slice-RPS rules follow. An inline `st_ref_pic_set` coded in a slice header
does carry `delta_idx_minus1` when inter-RPS-predicted, and missing it desyncs
every later field. `NumDeltaPocsOfRefRpsIdx` must be the referenced set's delta
count, not 0, for the driver's own slice-header re-parse. All 500 frames of the
JCT-VC `LTRPSPS_A_Qualcomm_1` conformance vector decode bit-exact against ffmpeg
on the 3060, and the GPU-texture path shares the same DPB machinery.

The H.264 parameter-set and slice-header parsing is in `h264parse`, and the
reference marking, picture order and parameter-set table are in `h264dpb`. Neither
names a Vulkan type, and `vulkanvideo` maps them onto the `Std*` structs.

### Reference marking

Which decoded pictures stay available as references is the stream's decision, not
the decoder's. `dec_ref_pic_marking()` in each slice header either leaves it to
the default sliding window, evicting the smallest `FrameNumWrap`, or names the
pictures to retire, which is what x264 does for its B-pyramid. Reading the
marking means walking past the reference-list modification and the prediction
weight table first, so `poc::parse_h264_slice_marking` continues the shared slice
parse through them and returns the operations as `H264RefPicMarking`,
fixed-capacity so the header stays `Copy`. The DPB applies every marking
operation of 8.2.5.4, long-term ones included: a long-term picture carries
`used_for_long_term_reference` and its `LongTermFrameIdx` as the FrameNum in the
driver's reference info, and MMCO 5 resets the POC state and frame_num and
starts a new reorder group. A frame_num gap under
`gaps_in_frame_num_value_allowed_flag` makes the 8.2.5.2 non-existing frames
short-term references that hold a DPB slot and go to the driver with
`is_non_existing`, because a driver whose firmware builds the L0 / L1 lists from
the reference slots (RADV on VCN) counts them. Vulkan only takes a slot a decode
has set up since the session reset as a reference, so when the SPS allows gaps
the session's first IDR is also decoded into every other slot, and a gap frame
can take any of them. A stream that does not start at an IDR leaves a gap frame
in a slot nothing has set up out of the driver's list.

Parameter sets are kept by id. The decoder parses each slice against its SPS
and PPS tables and recreates only the `VkVideoSessionParametersKHR` when a
picture's sets differ from what the session holds, after draining the ring, so a
PPS re-sent with new content before a non-IDR picture keeps the DPB. The
element rebuilds the session only when the SPS shape changes (extent, crop,
reference count, chroma, bit depth, progressive or field coding). POC type 1
carries its offset cycle into the std SPS, `PicOrderCnt` goes to the driver as the
real top and bottom field counts, and the H.264 reorder hold falls back to the level-derived
`MaxDpbFrames` from `h264parse::sps_reorder_frames` when the SPS has no VUI
`max_num_reorder_frames`.

### B-frames and display order

The driver builds the L0 / L1 reference lists from the DPB and the per-picture
POC the decoder supplies, H.264 from every DPB slot's FrameNum and POC and H.265
from the `RefPicSetStCurrBefore/After` split by POC sign, so a
bidirectionally-predicted frame reconstructs bit-exact. What B-frames change is
order: a frame is coded after pictures that precede it on screen.

The whole-stream `decode_all` / `decode_all_to_textures` index the stream's POCs
(`index_pictures`) and reorder the coding-order output into display order via
`reorder_to_display_order`, keyed by coded-video-sequence and POC so POC resets
at each keyframe group correctly. For an I/P stream this is the identity.

The low-level streaming `decode_push` stays in coding order, since a low-latency
consumer such as the `streamdec` adapter reorders by PTS itself. The
`VulkanVideoDec` element does reorder its system NV12 path: `decode_push_meta`
returns one `PictureMeta` per submitted picture carrying the POC the decode
already computed, no second pass, and the element feeds retired frames through a
small `ReorderBuffer` keyed by the same coded-video-sequence and POC. The
GPU-texture path streams the same way: `decode_push_to_textures` decodes each
AU's pictures with the DPB and POC state intact across calls, since the
whole-stream `decode_all_to_textures` indexing pass resets it and cannot stream,
and the element reorders them through a texture `ReorderBuffer`. AV1 needs
neither buffer: its display order is the bitstream's op order, so the element
op-walks each temporal unit (`decode_display` / `decode_display_to_textures`, the
DPB persisting across calls), which also makes `show_existing_frame` re-displays
and per-frame film-grain synthesis work when streamed.

NVIDIA's driver retains the `pStdSequenceHeader` / `pColorConfig` pointers handed
to `vkCreateVideoSessionParametersKHR` and dereferences them per decode, so
`Av1DecodeSession` owns a stable boxed copy for its lifetime. Dropping the Std
block after creation gives small, nondeterministic pixel corruption.

The `ReorderBuffer` releases the whole previous coded video sequence at each
keyframe, where POC resets, and bumps the lowest-POC held frame once a sequence
exceeds the stream's own declared reorder depth: H.264 VUI
`bitstream_restriction` `max_num_reorder_frames` or H.265
`sps_max_num_reorder_pics`, with the DPB slot count as the fallback bound when
the stream declares none. An I/P stream emits without hold and a long GOP does
not buffer unbounded. `Eos` and a reconfig boundary drain it in display order,
and a `Flush` (seek) discards it, for H.264 and H.265. A jump back in time to a
keyframe or an H.264 recovery point SEI also drains it, since a CRA picture or a
recovery point continues the picture order count (`m3223_vulkan_backward_jump`). It
also resets the decoder at a keyframe and at a recovery point with
`recovery_frame_cnt` 0, so the leading pictures of a CRA are dropped. With a higher
count, as intra refresh has, the references stay: on RADV the pictures never get
clean again when they reference empty slots. AV1 stays in coding order
there, its display order coming from `show_existing_frame` / `order_hint`,
handled whole-stream by `decode_all`. Verified bit-exact against the software
decoder's display-order output for H.264 and closed-GOP H.265 B-frame clips on
the 3060, with the element's AU-by-AU streaming output matching that oracle byte
for byte.

The DPB is flushed only at an IRAP with `NoRaslOutputFlag == 1`, every IDR and
BLA and a CRA only as the first picture, so full-stream H.265 open-GOP decodes
bit-exact: a mid-stream CRA keeps the references its RASL followers use. After a
`reset` (a seek) the CRA is the first picture, so `NoRaslOutputFlag == 1` and its
RASL leading pictures, which reference now-absent pre-CRA frames, are discarded
rather than decoded against a flushed DPB. `h265_is_rasl` plus a `skip_rasl` flag
set from each IRAP's `NoRaslOutputFlag` is checked before POC derivation so a
dropped RASL leaves no trace. The flag is 0 in continuous decoding, so full-stream
open-GOP is unchanged.

### Colour space

Decoded YUV is converted to RGB with the stream's actual colour space, not a
fixed matrix. A `VideoColorSpace`, colour matrix plus quantization range, is
resolved at decoder build time from the H.264 / H.265 VUI colour description
(`parse_vui_color`, one helper since the VUI colour prefix is identical in both
codecs) or the AV1 `color_config`, keyed by the CICP `matrix_coefficients`
codepoint. Unspecified falls back by resolution, the ffmpeg heuristic. Both the
CPU `nv12_to_rgba`, a general Kr/Kb luma-weight formula over studio and full
range, and the GPU `YcbcrConverter`, whose `VkSamplerYcbcrConversion` is built
with the matching `YCBCR_601/709/2020` model and `ITU_NARROW/FULL` range, apply
it, so BT.709 HD and BT.2020 content get the right matrix instead of BT.601.

### 10-bit decode

HDR is 10-bit, so the decoder is not fixed to 8-bit NV12. The session derives its
bit depth from the SPS and, for a 10-bit HEVC stream, selects the Main 10 profile
and the `G10X6` two-plane 4:2:0 output format, 16-bit samples with the value in
the top 10 bits. The shared `DpbCore` scales its readback sizing to 2 bytes per
sample, and `Nv12Frame::bit_depth` marks the layout. HEVC Main 10 and AV1 Main
10-bit, whose `av1_profile(bit_depth)` comes from `color_config.BitDepth`, both
decode bit-exact against the software decoder on the 3060.

The GPU-texture path carries 10-bit too: the `YcbcrConverter` picks its formats
from the decode bit depth, so a `G10X6` frame samples through a 10-bit
`VkSamplerYcbcrConversion` and stores into an `R16G16B16A16_SFLOAT` image, the
`rgba16f` compute shader, imported as a `Rgba16Float` `wgpu::Texture` matching
the CPU reference under the stream's matrix. The float target preserves the full
10-bit precision and is where the transfer stage operates.

A consumer that wants the unconverted 10-bit planes pins `P010` instead: the
`G10X6` copy imports as a `TextureFormat::P010` texture, and the raw
`VulkanTexture` domain hands out the `G10X6` image itself. Both are bit-exact
with the system `P010` readback of the same clip.

### HDR transfer and tone mapping

The fixed-function ycbcr hardware does the matrix and range but not the transfer
function, so an HDR (PQ / HLG) stream reaches the compute pass as its raw
transfer-encoded R'G'B'. `VideoColorSpace` carries a `TransferFunction` (PQ =
CICP 16, HLG = 18, else SDR) resolved from the stream, and the
`create_*_dpb_decoder_gpu_tonemap` constructors turn on a transfer stage in the
`rgba16f` shader, selected by a push constant: EOTF (PQ ST 2084 / HLG B67), then
BT.2390 EETF display mapping (maxRGB, source 1000 to target 100 nits), then
BT.2020 to BT.709 gamut, then BT.709 OETF, yielding display-ready SDR. GPU output
matches a CPU port of the same pipeline, and the transfer math is unit-pinned to
spec anchors. It is opt-in: the default GPU path stays passthrough, matrix and
range only, with the stream's PQ / HLG encoding preserved in the float target for
an HDR surface.

### HDR present

`WgpuSink` presents HDR on a wgpu surface of the decode device. The present
extensions, `VK_KHR_swapchain` and `VK_EXT_hdr_metadata` when advertised, are
enabled conditionally in `open_decode_device` so a decode-only GPU is
unaffected.

`wgpusink::hdr_surface_format` picks the colour space for
`SurfaceConfiguration::color_space` from the surface capabilities: BT.2100 PQ,
else linear scRGB, each on an `Rgba16Float` or `Rgb10a2Unorm` format, else none
and the app keeps SDR. The sink's RGBA blit draws the passthrough PQ
`Rgba16Float` texture unchanged. wgpu writes no HDR metadata, so under
`hdr-present` the sink calls `vkSetHdrMetadataEXT` itself on the swapchain
behind the surface (`Surface::as_hal` then `raw_native_swapchain`), after every
surface configure and whenever a frame's `HdrStaticMeta` changes the grade. The
default grade is BT.2020 primaries at 1000 nits.

Colour-space selection and metadata construction are unit-tested. The on-screen
present is validated live via `examples/vulkan_video_hdr_on_screen.rs`, since
HDR depends on display and compositor. This completes the HDR chain: colour matrix, 10-bit decode, 10-bit
GPU texture, PQ/HLG tone-map, HDR10 present.

### AV1

AV1 is not NAL or Annex-B framed: `av1_obus` walks the low-overhead OBU stream by
its LEB128 size fields, bounds-checked. `parse_av1_sequence_header` reads the
sequence header OBU, operating points, optional timing and decoder-model info,
order-hint config and the full `color_config`, into an `Av1SequenceHeader`, which
`to_std_av1_seq_header` maps onto `StdVideoAV1SequenceHeader` plus an owned
`StdVideoAV1ColorConfig` block. The Std AV1 color enums are numeric-equal to the
AV1 spec codepoints, so they cast directly. `av1_frame_infos` classifies each
coded frame from its frame-header lead. GPU-free unit tests cover a real libaom
640x480 fixture. The full uncompressed frame header parses through
`parse_av1_frame_header` plus all sub-parses, validated field-by-field against
ffmpeg `trace_headers`. The sequence and frame header parse lives in
`av1frameheader`, which `mp4mux` encryption also uses to find each tile.

The session is `open_av1_decode_device` plus `av1_profile` plus
`create_av1_session`, the last carrying the Std sequence header in
`VkVideoDecodeAV1SessionParametersCreateInfoKHR`. Parameter creation makes the
driver validate the mapping. `Av1DpbDecoder` maps the header onto
`StdVideoDecodeAV1PictureInfo` plus sub-structs (`to_std_av1_picture_info`) and
manages AV1's reference model: a pool of `NUM_REF_FRAMES + 1` physical DPB
images, `ref_frame_idx` to slot mapping, `refresh_frame_flags` remap, per-tile
offsets, `vkCmdDecodeVideoKHR`. The whole fixture, 1 key plus 9 inter frames
including compound and temporal-MV inter frames, decodes bit-exact against the
ffmpeg software decoder on the 3060, SAD per pixel 0 on every frame.

That needed one non-obvious default: the loop-filter reference deltas from
`setup_past_independence` are `[INTRA=1, LAST/LAST2/LAST3=0, GOLDEN=-1,
BWDREF=0, ALTREF2=-1, ALTREF=-1]`. The ALTREF2 and ALTREF entries are -1, not 0.
Defaulting them to 0 leaves in-loop deblocking mis-configured for compound blocks
referencing the alt frames, a small residual on inter frames past the first.

`av1_tile_layout` parses each tile-group header plus the per-tile
`TileSizeBytes` size prefixes into the driver's per-tile offset and size lists,
and a 2x2 and a 4x4 libaom clip decode bit-exact on the 3060. A frame is an
`OBU_FRAME` or an `OBU_FRAME_HEADER` followed by `OBU_TILE_GROUP`s, written to the
bitstream buffer back to back, and its tile groups must cover the frame's tiles
in order. A frame header that arrives before the frame's last tile group is a copy
(spec 7.5) and is skipped, as is every `OBU_REDUNDANT_FRAME_HEADER`. Only the last
shown frame of each temporal unit is emitted, which in a scalable stream is its
highest spatial layer, the output of aomdec and dav1d with `all_layers` off. The
OBU walk first drops every OBU outside operating point 0 (spec 5.3.1: an OBU with
an extension header whose `temporal_id` or `spatial_id` is not in
`operating_point_idc[0]`), as dav1d and aomdec do by default. Each frame is read
back and converted at its own `UpscaledWidth x FrameHeight`, the size dav1d
outputs, so a frame coded below the sequence size leaves at that size behind a
`CapsChanged`. The readback layout is per picture, bounded by the session's
output extent, and a frame larger than the session is refused. The
driver takes an AV1 frame's size only from the picture resource `codedExtent`, so
each frame and each reference is bound at its own `UpscaledWidth x FrameHeight`:
the base layer of `svc-L2T1` is 640x360 under the 1280x720 layer that predicts
from it. A stream where decode order differs from display order takes a
synchronous reorder-aware path: `av1_scan_ops` builds the op list, non-shown alt-ref frames decode into the DPB
without emitting, and each `show_existing_frame` emits the referenced stored slot
at its display position.

Film grain is synthesized on the decoded NV12. The session never asks the driver
to apply it, on either decode model, and `apply_film_grain_nv12` runs the full AV1 grain
synthesis (spec 7.18.3, ported from the re_rav1d scalar reference) on the
grain-free hardware reconstruction, bit-exact against dav1d for luma and chroma.
The GPU-texture path applies the same grain: since the ycbcr compute pass
produces the grain-free reconstruction, `grained_picture_to_texture` reads the
displayed picture back to NV12, the GPU picture images carrying `TRANSFER_SRC`, runs
`apply_film_grain_nv12`, and uploads the result into a texture in whichever layout
the caps settled on: RGBA through the CPU convert, or a `TextureFormat::NV12`
texture written one `write_texture` per plane aspect when the caps pinned the
two-plane output. Grain is output-only, so the read-back leaves the DPB reference
untouched and a grain-free displayed frame stays on the zero-copy GPU convert.
The CPU convert and two-plane upload are 8-bit. A grained 10-bit picture is
uploaded instead into a staging image of the DPB slots' format and extent and
takes the converter pass a grain-free 10-bit slot takes, to `Rgba16Float`
(tone-mapped when enabled) or a P010 texture.

`StdVideoAV1LoopRestoration::LoopRestorationSize` is the `1 + lr_unit_shift`
encoding, not the pixel unit size, matching ffmpeg's Vulkan hwaccel. Getting it
wrong desyncs the whole frame, so Wiener and SGR loop restoration depend on it.

### DpbCore and the two submit paths

All three `*DpbDecoder`s fold their GPU plumbing onto one codec-agnostic
`DpbCore`: device, session, DPB image pool, readback buffer, command pool, and
the `record_decode` barrier plus begin/decode/end recording. The codec-specific
decoders carry only the `Std*` mapping and reference bookkeeping. `DpbCore` runs
two submit paths off that one recorder.

The texture path (`decode_all_to_textures`, the player) converts each decoded
slot to an RGBA `wgpu::Texture` through a persistent `YcbcrConverter`. The ycbcr
conversion, sampler, descriptor-set layout and compute pipeline are built once,
not rebuilt per picture, with formats chosen from the decode bit depth, 8-bit
`G8_B8R8` to `Rgba8Unorm` or 10-bit `G10X6` to `Rgba16Float`. It chains the
decode to its conversion with a `sem_dc` semaphore: the decode is submitted on
the decode queue signalling `sem_dc` with no fence, and the compute pass on the
compute queue waits `sem_dc`, so the per-picture CPU prep, RGBA image plus memory
allocation plus views plus descriptor set, overlaps the decode's GPU execution
with no mid-picture fence wait. That is about 1.9x over the naive per-picture
rebuild plus double fence wait, about 690 fps at 640x480 on the 3060.

It is not pipelined across pictures. The conversion transitions the DPB slot in
place and the next decode references that slot, so a decode must wait the
previous slot's conversion restore, and the required cross-queue semaphore is
exactly what forbids cross-frame overlap. An intermediate NV12 copy would
decouple them at the cost of the copy.

The system NV12 path (`decode_all`) is pipelined through a fixed-depth in-flight
ring: `DECODE_RING_DEPTH`, a second `RESET_COMMAND_BUFFER` command pool with a
persistent command buffer and fence per slot, and one readback buffer sized
`DECODE_RING_DEPTH` frames so each slot copies to its own region. Each picture is
recorded and submitted without waiting. The oldest slot is retired, fence waited,
its NV12 read back and its bitstream freed, only when the ring wraps onto it, and
a final drain collects the tail. `reset` (seek) and `Drop` drain the ring first.
This keeps CPU record and fence-wait latency behind GPU decode work instead of
stalling after every picture, about 16% higher batch decode throughput on the
3060 measured on H.264, and the bit-exact-vs-ffmpeg guards go through this path
unchanged.

Submission order on one queue does not by itself order one decode's reads after
another's writes, so `record_decode` opens every decode after the session's first
with a barrier whose source is the decode stage with decode read and write
access. It transitions the target slot's layer, and on the distinct model the
output image, after the earlier decodes that read or wrote them, and a global
memory barrier from decode writes to decode reads makes the references those
decodes wrote visible to this one. The first decode after a `RESET` takes the top
of the pipe as its source, since the reset drained every earlier decode.
Where the readback copy runs on another queue nothing orders a decode after the
copy of the same slot's previous picture, so a decode into a slot first retires
the ring entries through the newest one that decoded into it. On the coincide
model that copy also moves the slot image out of the decode layout and back, so
the decode retires through the newest entry for any slot it references as well.

The ycbcr pass and the two-plane copy wait the decode's semaphore at the compute
and transfer stage respectively, and their opening layout transitions take that
same stage as their source, which puts the transitions after the wait instead of
ahead of it at the top of the queue.

The streaming `VulkanVideoDec` element decodes one access unit per `process`
call, so it drains per AU by design. The ring win is on the batch `decode_all`
used by the player and tests.

## Conformance per backend

calliope's Fluster conformance run with each decoder pinned through
`G2G_PLUGIN_FEATURE_RANK` (see the calliope README), on an RTX 3060 with the
NVIDIA Vulkan driver, 2026-10-14. A pass is an output MD5 equal to the vector's
official one.

| Decoder | H.264 JVT-AVC_V1 | H.265 HEVC_V1 + RExt | AV1-TEST-VECTORS |
| :--- | ---: | ---: | ---: |
| `ffmpegdec` | 130 / 135 | 172 / 188 (2026-10-20) | 0 / 240 |
| `nvdec` | 129 / 135 | 141 / 188 | 202 / 240 |
| `vulkanvideodec` | 99 / 135 (2026-10-20) | 142 / 188 (2026-10-21) | 204 / 240 (2026-10-21) |
| `dav1ddec` | | | 240 / 240 (2026-10-21) |
| `rav1ddec` | | | 240 / 240 (2026-10-21) |

The H.264 failures every backend shares are the Extended-profile FMO and SP
slice vectors, which ffmpeg does not decode either. Every `vulkanvideodec`
H.264 failure is a nonzero exit naming the coding tool: FMO at the PPS and SP
slices at the slice header, so a stream the decoder cannot handle never ends as
an empty or wrong success.

`vulkanvideodec` decodes AV1-TEST-VECTORS at 204 / 240 on the RTX 3060 (NVIDIA)
and 240 / 240 on RADV (Rembrandt), 2026-10-21. The NVIDIA gap is the 36
`size-16..66` vectors below the device minimum coded extent, which decode on
RADV. The frame-header parse passes CDEF
secondary strengths as coded and keeps each reference slot's loop-filter deltas,
segmentation features and global-motion models for `load_previous()`. Film grain
is synthesized on the CPU at 8 and 10 bits from the grain-free luma, bit-exact
with dav1d.

Both software AV1 decoders open the backend with `all_layers` off, so a scalable
stream outputs one picture per temporal unit at its highest spatial layer
(operating point 0). This is what aomdec, ffmpeg's libdav1d wrapper and the
conformance md5s produce. GStreamer's `dav1ddec` has no property for it, so g2g
exposes none.

A mid-stream `configure_pipeline` (the runner calls it on every input
`CapsChanged`, for example av1parse refining the picture size) keeps the backend
decoder, so pictures still held by frame threading are not lost. av1parse turns
off early release of the trailing temporal unit for good once one input buffer
begins inside a unit, the same rule as the H.264 / H.265 access-unit framer.

Every `vulkanvideodec` H.265 failure is also a nonzero exit naming the coding
tool, raised when the parameter sets parse, before the driver sees the stream.
The sessions are Main and Main 10, so a chroma format other than 4:2:0, a bit
depth above 10, unequal luma and chroma depths, and SPS or PPS range extension
or screen content tools are all refused. Wavefront parallel processing on a
picture one coding tree block wide is refused on RADV older than Mesa 26.2.7,
read from the device's driver ID and version: Mesa 25.3.6 decodes `WPP_D_ericsson`
wrong, and 26.2.7 decodes its Main and Main 10 streams bit-exact, with g2g's
decoder unchanged between the two. RADV (Rembrandt, pinned with
`VK_DRIVER_FILES`) gave 146 of 188 for H.265 and 97 of 135 for H.264 on 2026-10-20.

`ffmpegdec`'s 16 HEVC misses are libavcodec's own: the ffmpeg command line on
libavcodec 61 (ffmpeg 7.1) and 62 (ffmpeg 8.1) misses the same 16 vectors, the
extended-precision and high-throughput 4:4:4 16-bit RExt streams, the 14-bit
CABAC bypass-alignment ones, `Bitdepth_A` / `Bitdepth_B`, `TSUNEQBD_A`,
`VPSSPSPPS_A` and `SAODBLK_A` / `SAODBLK_B`. The count is the same with the
decoder pinned through `G2G_PLUGIN_FEATURE_RANK` and through plain `decodebin`.
