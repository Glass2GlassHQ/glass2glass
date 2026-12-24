// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Linux video decode element using ffmpeg / libavcodec.
//!
//! Wraps any libavcodec video decoder the
//! negotiated caps name (H.264 / H.265 / VP8 / VP9 / AV1), so the MKV / TS
//! demuxers' VP9 / AV1 elementary streams decode. Construction is unchanged: the
//! codec is read from the input caps at `configure_pipeline` and the matching
//! decoder opened. `FfmpegVideoDec` is the struct's name (`FfmpegH264Dec`
//! remains a back-compat alias).
//!
//! Linux production path: consumes Annex-B `DataFrame`s (the
//! bitstream `RtspSrc` / `H264Parse` already emit, `MemoryDomain::System`)
//! and produces decoded I420 frames, also `MemoryDomain::System` (CPU copy
//! out of libavcodec's frame buffer). A `CapsChanged(I420, w, h)` is emitted
//! before the first decoded frame and again whenever the decoder signals a
//! resolution change.
//!
//! NVDEC (NVIDIA) hardware decode is available via the same element by
//! constructing with [`Backend::NvdecCuvid`]: libavcodec ships an
//! `h264_cuvid` standalone codec (not a hwaccel hook), so we just swap the
//! codec lookup. The decoder emits `Pixel::NV12` straight to system memory,
//! so no `AVHWDeviceContext` setup or `av_hwframe_transfer_data` plumbing is
//! needed. The `AsyncElement` shape is identical to the software backend;
//! output caps are still NV12 / I420 from the caller's chosen
//! [`OutputFormat`]. Requires the libavcodec build to include `h264_cuvid`
//! (Fedora `ffmpeg-free` includes it; check `ffmpeg -decoders | grep cuvid`)
//! and a working NVIDIA driver + `libnvcuvid.so` at runtime.
//!
//! [`Backend::Vaapi`] is the Linux AMD / Intel hardware path. It attaches an
//! `AV_HWDEVICE_TYPE_VAAPI` device to the generic decoder and a `get_format`
//! hook selecting `AV_PIX_FMT_VAAPI` (a true hwaccel, not a standalone codec
//! like cuvid), decodes on the GPU, then `av_hwframe_transfer_data`s the
//! surface into system memory (NV12 on radeonsi / Intel) and packs it like the
//! software path. Pin the render node with
//! [`FfmpegVideoDec::with_vaapi_device`] on multi-GPU hosts.
//!
//! [`Backend::NvdecCuda`] (C3) is that true-hwaccel path for NVIDIA: instead
//! of the standalone `h264_cuvid` codec (which copies NV12 back to system
//! memory), it attaches an `AV_HWDEVICE_TYPE_CUDA` device to the generic
//! `h264` decoder and registers a `get_format` hook that selects
//! `AV_PIX_FMT_CUDA`. Decoded NV12 then stays resident in GPU memory: each
//! frame is emitted as `MemoryDomain::Cuda`, carrying the two NV12 plane
//! device pointers and the `CUcontext`, with the owning `AVFrame` boxed as
//! the buffer's `CudaKeepAlive` so the pointers stay valid until a downstream
//! GPU consumer drops the frame. This removes cuvid's device->host copy; the
//! payoff lands when a CUDA-consuming sink (Phase 3) takes the handoff.
//! Output is always NV12 (the decoder's native device layout); requesting
//! `OutputFormat::I420` with this backend is rejected loud at configure time
//! (a GPU colour convert would be needed and is out of scope here).
//!
//! Pipeline:
//!
//! ```text
//! RtspSrc ─► H264Parse ─► FfmpegVideoDec ─► [downstream sink / ML]
//!  (System/H264 Annex-B)        (System/I420)
//! ```
//!
//! Threading: `ffmpeg::decoder::Video` wraps a raw `AVCodecContext*`, which
//! is `!Send` and `!Sync` by default. The element is moved between worker
//! threads but never shared (the runner holds at most one `&mut self`
//! reference at a time), so an `unsafe impl Send` is sound on the same
//! grounds as `MfDecode`: ownership transfer, never
//! aliasing.
//!
//! Output format: I420 by default; NV12 selectable via
//! [`FfmpegVideoDec::with_output_format`]. NV12 is what KMS overlay planes
//! prefer, so the `KmsSink` path opts into it. The conversion is a direct
//! interleave of the U/V planes after the YUV420P decode (no swscale).
//!
//! Chroma (software backend): the output format picks the chroma. A fixed
//! `OutputFormat::I422` / `I444` preserves a 4:2:2 / 4:4:4 source (no
//! downsample), `I420` / `Nv12` box-average a higher-chroma source to 4:2:0, and
//! `OutputFormat::Auto` matches the source: it advertises all three chromas at
//! negotiation, then per frame resolves to the decoded pixel format's native
//! chroma and emits the concrete output caps via `CapsChanged`. The GPU backends
//! stay NV12-only.
//! High bit depth: 10-/12-bit planar sources (`YUV4{2,4}0P1{0,2}LE`, e.g. HEVC
//! Main10 / H.264 High 10) decode under `Auto` to the matching `RawVideoFormat`
//! (`I420p10` .. `I444p12`) via a lossless 2-byte-per-sample plane copy.
//! `OutputFormat::P010` is the semi-planar 10-bit layout (NV12's shape at 16-bit
//! samples, value in the word's *top* 10 bits) GPU samplers and 10-bit overlay
//! planes want: it packs from a planar 10-bit software decode (interleave plus a
//! 6-bit left shift) or verbatim from a `P010LE` hardware frame, and a `P010LE`
//! source also unpacks to `I420p10`. A fixed 8-bit output request from a
//! high-depth source stays a loud `CapsMismatch` (no depth conversion here; put a
//! `videoconvert` downstream, which handles the planar 10-bit family).
//!
//! QoS: with the `qos` property set, a downstream lateness report makes
//! the decoder skip the pictures nothing references (`AVDISCARD_NONREF`) for
//! roughly as many pictures as the sink is behind, so decode cost drops without
//! breaking a reference chain. Off by default, and while off the runner relays
//! reports past this element to the source as before.
//!
//! Deferred:
//! - Packed formats.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use ffmpeg::codec::{self, Flags, Id};
use ffmpeg::format::Pixel;
use ffmpeg::frame::Video as FfVideo;
use ffmpeg::packet::Packet;
use ffmpeg::Dictionary;
use ffmpeg::Error as FfError;
use ffmpeg_next as ffmpeg;

use crate::decoderinputs::{DecoderInput, DecoderInputs};
use crate::inputstamp::InputStamp;
pub use crate::lowres::Lowres;
use crate::picturefile::PictureFiles;
use crate::yuv::downsample_chroma_420;
use g2g_core::caps::frame_period_ns_or_assumed;
use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::memory::{OwnedCudaBuffer, SystemSlice};
use g2g_core::{
    g2g_warn, AllocationParams, AsyncElement, BufferPool, Caps, CapsConstraint, CapsSet,
    ConfigureOutcome, CudaKeepAlive, Dim, ElementMetadata, FrameTiming, G2gError, HardwareError,
    Interlace, LatencyReport, MemoryDomain, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    PooledBuffer, ProResVariant, PropError, PropKind, PropValue, PropertySpec, PushOutcome,
    QosMessage, Rate, RawVideoFormat, VideoCodec,
};

/// Default cap on the pictures one QoS report can put into non-reference skip
/// mode: a second at 30 fps, long enough to absorb a stall, short enough that
/// the picture is whole again quickly.
const DEFAULT_MAX_SKIP_FRAMES: u64 = 30;

/// Framerate assumed when the input caps carry none, for turning a QoS report's
/// lateness into a count of pictures. Q16 fixed-point, as `Rate::Fixed`.
/// `max-threads` value meaning "let libavcodec choose", which it does per core
/// with its own cap. gst `avdec_*` spells auto the same way.
pub const AUTO_MAX_THREADS: u32 = 0;

/// Upper bound accepted for `max-threads`. libavcodec caps its own auto choice
/// well below this; the limit is here so a launch line cannot ask for a
/// thread count that is a resource exhaustion rather than a decode setting.
const MAX_DECODE_THREADS: u32 = 256;

/// Pixel layout emitted on the decoder's output side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    /// Planar 4:2:0 Y / U / V (default). Byte length = `w*h + 2 * ceil(w/2) * ceil(h/2)`.
    I420,
    /// Y plane followed by interleaved U/V (NV12). Same total byte length
    /// as I420; what KMS overlay planes (and many GPU samplers) prefer.
    Nv12,
    /// Planar 4:2:2 Y / U / V (half-width, full-height chroma). Preserves the
    /// chroma of a 4:2:2 (High 4:2:2 profile) source instead of downsampling to
    /// 4:2:0. Software backend only.
    I422,
    /// Planar 4:4:4 Y / U / V (full-resolution chroma). Preserves the chroma of a
    /// 4:4:4 (High 4:4:4 profile) source. Software backend only.
    I444,
    /// Match the source chroma: emit I420 / I422 / I444 (8-bit) or their 10-/
    /// 12-bit siblings to preserve whatever the stream carries, resolved per
    /// frame from the decoded pixel format. Software backend only; the caller
    /// sets it when it does not know (or want to fix) the source chroma up front
    /// (e.g. a differential-QA harness matching a reference of unknown chroma).
    Auto,
    /// High-bit-depth planar preserve formats: same chroma as I420 / I422 / I444
    /// but each sample a little-endian 2-byte word (10- or 12-bit in the low
    /// bits). Software backend only; emitted for a High 10 / High 12 / Main10
    /// source, and a lossless plane copy (no depth or chroma conversion), so the
    /// output depth must match the source. Reached via `Auto` or set explicitly.
    I420p10,
    I420p12,
    I422p10,
    I422p12,
    I444p10,
    I444p12,
    /// Semi-planar 4:2:0 10-bit (`P010_10LE`): NV12's Y-then-interleaved-UV shape
    /// with 16-bit little-endian samples carrying the value in the *top* 10 bits.
    /// The layout 10-bit GPU samplers and overlay planes take. Packed from a
    /// planar 10-bit software decode or verbatim from a `P010LE` hardware frame;
    /// a source of another depth is a loud `CapsMismatch`.
    P010,
    // only a YUVA420P source, such as VP6 with alpha, fills the alpha plane
    A420,
    // a YUVA444P12 source, such as ProRes 4444 with alpha
    A444p12,
    // packed 8-bit RGB with alpha, what `Auto` makes of a palettized or alpha RGB source
    Rgba,
    // packed 8-bit RGB, what `Auto` makes of an RGB source with no alpha
    Rgb,
}

impl OutputFormat {
    /// The concrete `RawVideoFormat` for a fixed variant. `Auto` has no single
    /// format (it is resolved per frame by [`resolve_output_format`]); it maps to
    /// `I420` only as a nominal fallback, never used for packing.
    fn raw_format(self) -> RawVideoFormat {
        match self {
            OutputFormat::I420 | OutputFormat::Auto => RawVideoFormat::I420,
            OutputFormat::Nv12 => RawVideoFormat::Nv12,
            OutputFormat::I422 => RawVideoFormat::I422,
            OutputFormat::I444 => RawVideoFormat::I444,
            OutputFormat::I420p10 => RawVideoFormat::I420p10,
            OutputFormat::I420p12 => RawVideoFormat::I420p12,
            OutputFormat::I422p10 => RawVideoFormat::I422p10,
            OutputFormat::I422p12 => RawVideoFormat::I422p12,
            OutputFormat::I444p10 => RawVideoFormat::I444p10,
            OutputFormat::I444p12 => RawVideoFormat::I444p12,
            OutputFormat::P010 => RawVideoFormat::P010,
            OutputFormat::A420 => RawVideoFormat::A420,
            OutputFormat::A444p12 => RawVideoFormat::A444p12,
            OutputFormat::Rgba => RawVideoFormat::Rgba8,
            OutputFormat::Rgb => RawVideoFormat::Rgb8,
        }
    }

    // the packed RGB layouts: the libavcodec pixel format and its bytes per pixel
    fn packed_rgb(self) -> Option<(Pixel, usize)> {
        match self {
            OutputFormat::Rgba => Some((Pixel::RGBA, 4)),
            OutputFormat::Rgb => Some((Pixel::RGB24, 3)),
            _ => None,
        }
    }

    // the libavcodec pixel format a fixed planar format packs from without conversion
    #[cfg(feature = "ffmpeg-long-tail")]
    fn planar_pixel(self) -> Pixel {
        match self {
            OutputFormat::I420 | OutputFormat::Auto => Pixel::YUV420P,
            OutputFormat::Nv12 => Pixel::NV12,
            OutputFormat::I422 => Pixel::YUV422P,
            OutputFormat::I444 => Pixel::YUV444P,
            OutputFormat::I420p10 => Pixel::YUV420P10LE,
            OutputFormat::I420p12 => Pixel::YUV420P12LE,
            OutputFormat::I422p10 => Pixel::YUV422P10LE,
            OutputFormat::I422p12 => Pixel::YUV422P12LE,
            OutputFormat::I444p10 => Pixel::YUV444P10LE,
            OutputFormat::I444p12 => Pixel::YUV444P12LE,
            OutputFormat::P010 => Pixel::P010LE,
            OutputFormat::A420 => Pixel::YUVA420P,
            OutputFormat::A444p12 => Pixel::YUVA444P12LE,
            OutputFormat::Rgba => Pixel::RGBA,
            OutputFormat::Rgb => Pixel::RGB24,
        }
    }

    /// Bytes per sample: 2 for the 10-/12-bit variants (LE `u16`), else 1.
    fn bytes_per_sample(self) -> usize {
        match self {
            OutputFormat::I420p10
            | OutputFormat::I420p12
            | OutputFormat::I422p10
            | OutputFormat::I422p12
            | OutputFormat::I444p10
            | OutputFormat::I444p12
            | OutputFormat::P010
            | OutputFormat::A444p12 => 2,
            _ => 1,
        }
    }

    /// Chroma subsampling shift `(x, y)` of the output: chroma plane dims are
    /// `ceil(w >> x)` by `ceil(h >> y)`. 4:2:0 -> (1,1), 4:2:2 -> (1,0),
    /// 4:4:4 -> (0,0). Not meaningful for `Auto` (resolved to a concrete format
    /// before packing); treated as 4:2:0.
    fn chroma_shift(self) -> (u32, u32) {
        match self {
            OutputFormat::I420
            | OutputFormat::Nv12
            | OutputFormat::Auto
            | OutputFormat::I420p10
            | OutputFormat::I420p12
            | OutputFormat::P010
            | OutputFormat::A420 => (1, 1),
            OutputFormat::I422 | OutputFormat::I422p10 | OutputFormat::I422p12 => (1, 0),
            OutputFormat::I444
            | OutputFormat::I444p10
            | OutputFormat::I444p12
            | OutputFormat::A444p12 => (0, 0),
            OutputFormat::Rgba | OutputFormat::Rgb => (0, 0),
        }
    }
}

/// Resolve the effective output format for a decoded frame. A fixed format is
/// returned unchanged; `Auto` maps to the source's native chroma (I420 for 4:2:0
/// / NV12, I422 for 4:2:2, I444 for 4:4:4), so the decode preserves it. An
/// unsupported source pixel format under `Auto` is a loud `CapsMismatch`.
fn resolve_output_format(requested: OutputFormat, src: Pixel) -> Result<OutputFormat, G2gError> {
    match requested {
        OutputFormat::Auto => match src {
            Pixel::YUV420P | Pixel::YUVJ420P | Pixel::NV12 => Ok(OutputFormat::I420),
            Pixel::YUVA420P => Ok(OutputFormat::A420),
            Pixel::YUV422P | Pixel::YUVJ422P => Ok(OutputFormat::I422),
            Pixel::YUV444P | Pixel::YUVJ444P => Ok(OutputFormat::I444),
            // high bit depth: preserve chroma and depth (LE 2-byte samples)
            Pixel::YUV420P10LE => Ok(OutputFormat::I420p10),
            Pixel::YUV420P12LE => Ok(OutputFormat::I420p12),
            Pixel::YUV422P10LE => Ok(OutputFormat::I422p10),
            Pixel::YUV422P12LE => Ok(OutputFormat::I422p12),
            Pixel::YUV444P10LE => Ok(OutputFormat::I444p10),
            Pixel::YUV444P12LE => Ok(OutputFormat::I444p12),
            Pixel::YUVA444P12LE => Ok(OutputFormat::A444p12),
            // A hardware 10-bit frame (VAAPI download / cuvid) is already
            // semi-planar; its native output is P010.
            Pixel::P010LE => Ok(OutputFormat::P010),
            Pixel::RGBA => Ok(OutputFormat::Rgba),
            Pixel::RGB24 => Ok(OutputFormat::Rgb),
            _ => Err(G2gError::CapsMismatch),
        },
        other => Ok(other),
    }
}

/// Whether a decoder configured with `requested` can emit `format`: any of the
/// three chromas (at any depth the sources carry) under `Auto`, else the one
/// configured format.
fn accepts_output(requested: OutputFormat, format: RawVideoFormat) -> bool {
    match requested {
        OutputFormat::Auto => matches!(
            format,
            RawVideoFormat::I420
                | RawVideoFormat::I422
                | RawVideoFormat::I444
                | RawVideoFormat::I420p10
                | RawVideoFormat::I420p12
                | RawVideoFormat::I422p10
                | RawVideoFormat::I422p12
                | RawVideoFormat::I444p10
                | RawVideoFormat::I444p12
                | RawVideoFormat::P010
                | RawVideoFormat::A420
                | RawVideoFormat::A444p12
                | RawVideoFormat::Rgba8
                | RawVideoFormat::Rgb8
        ),
        other => other.raw_format() == format,
    }
}

// The pixel format to convert a decoded picture to before packing, `None` when
// it packs as decoded. Only a source with no direct mapping converts, to the
// requested format, or under `Auto` to the nearest one g2g has.
#[cfg(feature = "ffmpeg-long-tail")]
fn conversion_target(requested: OutputFormat, source: Pixel) -> Option<Pixel> {
    if let Some((packed, _)) = requested.packed_rgb() {
        return (source != packed).then_some(packed);
    }
    match (requested, resolve_output_format(OutputFormat::Auto, source)) {
        (OutputFormat::Auto, Ok(_)) => None,
        (OutputFormat::Auto, Err(_)) => Some(crate::ffmpegtagged::nearest_output_pixel(source)),
        // the YUV packing decides what it takes from a YUV source
        (_, Ok(native)) if native.packed_rgb().is_none() => None,
        (fixed, _) => Some(fixed.planar_pixel()),
    }
}

/// How the software decoder is allowed to spread work over its threads. gst
/// `avdec_*`'s `thread-type`, same three nicks.
///
/// The two methods are not interchangeable. Slice threading splits work inside
/// one picture and releases it as soon as it is done. Frame threading pipelines
/// whole pictures across the threads, which is far faster on single-slice
/// content but makes libavcodec hold `thread_count - 1` pictures before
/// releasing the first: auto-sized to a 16-core machine that is 0.6 seconds at
/// 25 fps. [`FfmpegVideoDec::latency`] reports that delay, which a paced sink
/// on a live path adds to its deadlines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThreadType {
    /// Let the element choose, from the liveness the runner hands down
    /// (`AsyncElement::configure_liveness`): [`Slice`](Self::Slice) off a live
    /// source, which holds no pictures back, [`Frame`](Self::Frame) otherwise,
    /// where the throughput is worth the delay. gst's `auto` picks the same way.
    /// Asking for `frame` or `slice` stays a fixed instruction either way.
    #[default]
    Auto,
    /// `FF_THREAD_FRAME | FF_THREAD_SLICE`, as gst's `frame` sets. Fastest, and
    /// the only setting that adds output delay.
    Frame,
    /// `FF_THREAD_SLICE`. No added delay at any thread count.
    Slice,
}

impl ThreadType {
    /// The `AVCodecContext.thread_type` bits, with `Auto` resolved against the
    /// path's liveness.
    fn ff_bits(self, live: bool) -> i32 {
        match self {
            Self::Frame => ffmpeg::ffi::FF_THREAD_FRAME | ffmpeg::ffi::FF_THREAD_SLICE,
            Self::Auto if !live => ffmpeg::ffi::FF_THREAD_FRAME | ffmpeg::ffi::FF_THREAD_SLICE,
            Self::Auto | Self::Slice => ffmpeg::ffi::FF_THREAD_SLICE,
        }
    }

    /// The gst nick, which is also the launch-line spelling.
    fn nick(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Frame => "frame",
            Self::Slice => "slice",
        }
    }

    fn from_nick(nick: &str) -> Option<Self> {
        match nick {
            "auto" => Some(Self::Auto),
            "frame" => Some(Self::Frame),
            "slice" => Some(Self::Slice),
            _ => None,
        }
    }
}

/// libavcodec decoder backend. The element shape (input H.264 Annex-B,
/// output NV12 / I420 in system memory) is identical across variants —
/// only the codec used internally and the path through libavcodec change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// libavcodec's built-in software H.264 decoder. Works everywhere
    /// libavcodec is present. Default.
    Software,
    /// NVIDIA NVDEC via the `h264_cuvid` standalone codec. Requires the
    /// libavcodec build to include `h264_cuvid` and a working NVIDIA
    /// driver (`libnvcuvid.so`) at runtime. cuvid emits NV12 directly to
    /// system memory, so no AVHWDeviceContext / hwframe transfer is
    /// needed; the only difference from the software path is the source
    /// `AVFrame`'s pixel format.
    NvdecCuvid,
    /// NVIDIA NVDEC via the generic `h264` decoder with an attached
    /// `AV_HWDEVICE_TYPE_CUDA` device and a `get_format` hook selecting
    /// `AV_PIX_FMT_CUDA`. Decoded NV12 stays in GPU memory; frames are
    /// emitted as `MemoryDomain::Cuda` for a zero-copy handoff to a CUDA
    /// consumer. Output is always NV12; `OutputFormat::I420` is rejected
    /// at configure time. Requires libavcodec built with the CUDA hwaccel
    /// and a working NVIDIA driver at runtime.
    NvdecCuda,
    /// VAAPI hardware decode via the generic decoder with an attached
    /// `AV_HWDEVICE_TYPE_VAAPI` device and a `get_format` hook selecting
    /// `AV_PIX_FMT_VAAPI`. The decoded surface is downloaded to system memory
    /// with `av_hwframe_transfer_data` (radeonsi / Intel transfer to NV12),
    /// then packed into the element's `OutputFormat` like the software path, so
    /// frames are emitted as `MemoryDomain::System`. This is the Linux AMD /
    /// Intel hardware path. Pin the render node
    /// with [`FfmpegVideoDec::with_vaapi_device`] on multi-GPU hosts. Requires
    /// libavcodec built with the VAAPI hwaccel and a libva-capable render node.
    Vaapi,
}

/// One decoded picture. Either the pixels already copied out of the
/// libavcodec frame into system memory (Software / NvdecCuvid), or a CUDA
/// device buffer still resident on the GPU (NvdecCuda).
struct DecodedPicture {
    payload: DecodedPayload,
    width: u32,
    height: u32,
    pts_ns: u64,
    /// Source-side wall-clock stamp and metadata threaded through from the
    /// input frame so glass-to-glass latency and frame identity survive
    /// decode. Looked up in `pts_to_input` after libavcodec echoes the input
    /// pts back.
    input: DecoderInput,
    /// Concrete output format this picture was packed as. Equals the requested
    /// format for a fixed choice; for `Auto` it is the source's native chroma
    /// resolved at decode, so the emitted output caps match the payload.
    format: OutputFormat,
    /// libavcodec's per-picture interlaced flag, read before the frame
    /// is packed / moved so every backend reports it.
    interlaced: bool,
    top_field_first: bool,
    /// The scaler wrote BT.601 limited range YUV, whatever the stream declares.
    scaled_to_bt601_limited: bool,
}

/// Where a decoded picture's pixels live.
enum DecodedPayload {
    /// Packed `OutputFormat` bytes in system memory (CPU decode path or
    /// cuvid's system-memory output).
    System(PackedBuffer),
    /// NV12 still in CUDA device memory (NvdecCuda zero-copy path).
    Cuda(OwnedCudaBuffer),
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::ffmpegdec::{Backend, FfmpegVideoDec, OutputFormat};
///
/// let dec = FfmpegVideoDec::new()
///     .with_output_format(OutputFormat::Nv12)
///     .with_backend(Backend::Software);
/// ```
pub struct FfmpegVideoDec {
    decoder: Option<ffmpeg::decoder::Video>,
    last_caps: Option<Caps>,
    configured: bool,
    emitted: u64,
    requested_output_format: Option<OutputFormat>,
    backend: Backend,
    /// Number of internal output surfaces requested from `h264_cuvid`.
    /// `None` keeps the cuvid default (25 — throughput-oriented, adds
    /// ~25 frames of in-decoder latency). The `NvdecCuvid` constructor
    /// path defaults this to `Some(4)` for low-latency live use; callers
    /// who need throughput at the cost of latency can override via
    /// [`FfmpegVideoDec::with_cuvid_surfaces`]. Ignored on the software
    /// backend.
    cuvid_surfaces: Option<u32>,
    /// Set `AV_CODEC_FLAG_LOW_DELAY` at codec-open time. Tells the
    /// decoder to emit each picture as soon as it's decoded rather than
    /// holding it for reorder. Defaulted on for NVDEC (cuvid otherwise
    /// happily pipelines several frames before releasing the first), off
    /// for software (correctness on B-frame streams).
    low_delay: bool,
    /// Worker threads the software decoder may spawn (`thread_count`), `0` =
    /// let libavcodec pick one per core the way it caps that itself. gst
    /// `avdec_*`'s `max-threads`, same name and same meaning. Only the software
    /// decoder threads; cuvid and VAAPI decode on the device.
    max_threads: u32,
    /// Which threading method the software decoder may use. See [`ThreadType`].
    thread_type: ThreadType,
    lowres: Lowres,
    /// Whether the path this decoder sits on has a live source, from the
    /// runner's latency fold. Only [`ThreadType::Auto`] reads it. True
    /// until the runner says otherwise, so an element driven without one keeps
    /// the threading that holds no pictures back.
    live: bool,
    /// Pictures the opened decoder holds back before releasing the first, read
    /// off `AVCodecContext.delay` after open. Nonzero only under frame
    /// threading; folded into [`latency`](Self::latency).
    thread_delay_frames: u32,
    /// Most recent input caps, from
    /// `PipelinePacket::CapsChanged` or from a mid-stream
    /// `configure_pipeline`. Used to validate the format on
    /// mid-stream changes and to debug-assert that the decode-time
    /// output geometry agrees with the declared `DerivedOutput`
    /// closure. Phase B will use this as the input to a runner-side
    /// downstream subgraph re-solve.
    input_caps: Option<Caps>,
    /// Map input pts -> input arrival_ns and metadata. Survives the B-frame
    /// reordering libavcodec does internally because we key on pts,
    /// which the codec layer echoes verbatim.
    pts_to_input: DecoderInputs,
    /// `CUcontext` (as `u64`) of the CUDA hwdevice created for the
    /// `NvdecCuda` backend, extracted at `configure_pipeline`. `0` for the
    /// system-memory backends. Stamped onto every emitted `OwnedCudaBuffer`
    /// so a consumer can push the right context before touching the memory.
    cuda_context: u64,
    /// The downstream consumer's allocation proposal,
    /// recorded in `configure_allocation`. A `MemoryDomainKind::Cuda` request
    /// from a GPU sink (`CudaGlSink`) is satisfied by construction on the
    /// `NvdecCuda` backend (it already emits device-resident frames). The
    /// `min_buffers` hint sizes the CUDA hwframe pool's `extra_hw_frames` at
    /// open time: the runner's allocation query now runs before
    /// `configure_pipeline`, so this is recorded by the time the decoder opens.
    requested_alloc: Option<AllocationParams>,
    /// DRM render node the `Vaapi` backend opens its hwdevice on (e.g.
    /// `/dev/dri/renderD128`). `None` lets libva pick its default device, which
    /// on a multi-GPU host may not be the intended GPU. Ignored by the other
    /// backends.
    vaapi_device: Option<String>,
    /// CUDA device ordinal the NVDEC backends open, and the ordinal every
    /// emitted `OwnedCudaBuffer` carries. Read when the decoder opens.
    /// Ignored by the other backends.
    cuda_device_id: i32,
    /// Codec resolved at `configure_pipeline`; the libavcodec decoder is opened
    /// lazily on the first access unit so its parameter sets can seed the decoder
    /// as `extradata` (see [`Self::open_decoder`]).
    codec_kind: Option<VideoCodec>,
    picture_files: Option<PictureFiles>,
    /// Sticky once the stream has shown an interlaced picture, then the field
    /// order of the latest one. Telecine / mixed streams flip the per-picture
    /// flag frame to frame; latching keeps the output caps stable (one
    /// `CapsChanged` to interleaved) instead of flapping, which would reset the
    /// downstream deinterlacer's window.
    latched_interlace: Interlace,
    /// Act on a downstream QoS report by skipping non-reference pictures
    /// (`AVDISCARD_NONREF`) until the reported lateness is made up. Off by
    /// default, and while off the runner relays reports past this element to the
    /// source as before.
    qos: bool,
    /// Upper bound on the pictures one QoS report can put into skip mode, so a
    /// wildly late report cannot leave the decoder shedding for a whole GOP.
    max_skip_frames: u64,
    /// Access units still to be fed under `AVDISCARD_NONREF`. Counts down to
    /// zero, which restores full decoding: the recovery.
    skip_budget: u64,
    /// Whether `AVDISCARD_NONREF` is currently set on the codec context, so the
    /// field is written only when the state changes.
    skipping_nonref: bool,
    /// Access units fed while skipping. The non-reference pictures among them are
    /// the work shed.
    qos_skipped: u64,
    /// Recycled destination buffers for the packed pictures, so a decode
    /// at rate stops paying the kernel's page-zeroing on a fresh multi-megabyte
    /// allocation per frame.
    pack_pool: PackPool,
    // Theora's identification, comment and setup packets, held until the decoder opens on them
    theora_headers: Vec<Vec<u8>>,
    log_name: LogName,
    // a tagged stream's container header, which leads it and comes again after a flush
    #[cfg(feature = "ffmpeg-long-tail")]
    tagged_header: Option<Vec<u8>>,
    // the container palette, which the next access unit hands the decoder when it changed
    #[cfg(feature = "ffmpeg-long-tail")]
    palette: Vec<u8>,
    #[cfg(feature = "ffmpeg-long-tail")]
    palette_changed: bool,
    #[cfg(feature = "ffmpeg-long-tail")]
    converter: crate::ffmpegtagged::FormatConverter,
}

/// Back-compat alias from when this element decoded only H.264. The struct is
/// named for what it does now (any libavcodec video codec), so logs and the run
/// summary label its instances `FfmpegVideoDec`.
pub type FfmpegH264Dec = FfmpegVideoDec;

// SAFETY: `ffmpeg::decoder::Video` wraps a raw `*mut AVCodecContext` and is
// `!Send` by default. The multi-thread runner requires `Send` so it can move
// the element between worker tasks. We uphold that by construction: the
// runner drives the element through `&mut self` (never concurrently), so the
// context is owned and moved, never aliased.
unsafe impl Send for FfmpegVideoDec {}

impl core::fmt::Debug for FfmpegVideoDec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FfmpegVideoDec")
            .field("configured", &self.configured)
            .field("emitted", &self.emitted)
            .finish()
    }
}

impl Default for FfmpegVideoDec {
    fn default() -> Self {
        Self::new()
    }
}

impl FfmpegVideoDec {
    pub fn new() -> Self {
        Self {
            decoder: None,
            last_caps: None,
            configured: false,
            emitted: 0,
            requested_output_format: None,
            backend: Backend::Software,
            cuvid_surfaces: None,
            low_delay: false,
            max_threads: AUTO_MAX_THREADS,
            thread_type: ThreadType::Auto,
            lowres: Lowres::Full,
            live: true,
            thread_delay_frames: 0,
            input_caps: None,
            pts_to_input: DecoderInputs::default(),
            cuda_context: 0,
            requested_alloc: None,
            vaapi_device: None,
            cuda_device_id: crate::cudadeviceid::DEFAULT_CUDA_DEVICE_ID,
            codec_kind: None,
            picture_files: None,
            latched_interlace: Interlace::Any,
            qos: false,
            max_skip_frames: DEFAULT_MAX_SKIP_FRAMES,
            skip_budget: 0,
            skipping_nonref: false,
            qos_skipped: 0,
            pack_pool: PackPool::default(),
            theora_headers: Vec::new(),
            log_name: LogName::default(),
            #[cfg(feature = "ffmpeg-long-tail")]
            tagged_header: None,
            #[cfg(feature = "ffmpeg-long-tail")]
            palette: Vec::new(),
            #[cfg(feature = "ffmpeg-long-tail")]
            palette_changed: false,
            #[cfg(feature = "ffmpeg-long-tail")]
            converter: crate::ffmpegtagged::FormatConverter::default(),
        }
    }

    /// The downstream consumer's recorded allocation proposal, if any
    /// (see [`AsyncElement::configure_allocation`]).
    pub fn requested_alloc(&self) -> Option<AllocationParams> {
        self.requested_alloc.clone()
    }

    /// Whether this backend emits frames in CUDA device memory
    /// (`MemoryDomain::Cuda`) rather than copying them to system memory.
    fn outputs_cuda(&self) -> bool {
        matches!(self.backend, Backend::NvdecCuda)
    }

    /// Switch the output layout. NV12 is required by `KmsSink` and most GPU
    /// samplers; I420 is the default for backwards compatibility with
    /// existing tests and the documented Linux ML path, NV12 for `Backend::Vaapi`.
    pub fn with_output_format(mut self, format: OutputFormat) -> Self {
        self.requested_output_format = Some(format);
        self
    }

    pub fn output_format(&self) -> OutputFormat {
        match (self.backend, self.requested_output_format) {
            // NV12 is the CUDA surface's native layout
            (Backend::NvdecCuda, None | Some(OutputFormat::Auto)) => OutputFormat::Nv12,
            // NV12 is the VA surface's layout and what gst's va decoders emit
            (Backend::Vaapi, None) => OutputFormat::Nv12,
            (_, Some(requested)) => requested,
            (_, None) => OutputFormat::I420,
        }
    }

    /// Select the libavcodec backend. Defaults to [`Backend::Software`].
    /// [`Backend::NvdecCuvid`] opens `h264_cuvid` at `configure_pipeline`
    /// time and fails loud (`HardwareError::Other`) if the libavcodec
    /// build doesn't include it or the NVIDIA driver isn't reachable.
    ///
    /// Switching *to* `NvdecCuvid` from the default also enables
    /// latency-oriented tuning: `surfaces=4` (down from cuvid's default
    /// 25, which costs ~25 frames of in-decoder buffering) and the
    /// `AV_CODEC_FLAG_LOW_DELAY` codec flag (release each picture as
    /// soon as it's decoded). Switching back to `Software` clears those
    /// defaults. Override either explicitly via
    /// [`Self::with_cuvid_surfaces`] or [`Self::with_low_delay`] *after*
    /// `with_backend`.
    pub fn with_backend(mut self, backend: Backend) -> Self {
        self.apply_backend(backend);
        self
    }

    /// The shared body of [`Self::with_backend`] and the `backend` property.
    fn apply_backend(&mut self, backend: Backend) {
        self.backend = backend;
        match backend {
            Backend::Software => {
                self.cuvid_surfaces = None;
                self.low_delay = false;
            }
            Backend::NvdecCuvid => {
                self.cuvid_surfaces = Some(4);
                self.low_delay = true;
            }
            Backend::NvdecCuda => {
                // The generic CUDA hwaccel ignores the cuvid-private
                // `surfaces` option; pool depth is controlled via
                // `extra_hw_frames` at open time instead. Low-delay still
                // applies (release each picture as soon as decoded). The
                // device frame is NV12, so NV12 is this backend's default
                // output; an explicit other request is rejected at configure.
                self.cuvid_surfaces = None;
                self.low_delay = true;
            }
            Backend::Vaapi => {
                // The downloaded surface is packed by `copy_yuv` like the
                // software path, so either output layout works (no forced
                // format). cuvid's `surfaces` knob doesn't apply; leave
                // `low_delay` off so B-frame reorder stays correct (VAAPI has
                // no cuvid-style deep internal pipeline to flatten).
                self.cuvid_surfaces = None;
                self.low_delay = false;
            }
        }
    }

    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Pin the DRM render node the `Backend::Vaapi` hwdevice opens, e.g.
    /// `/dev/dri/renderD128`. `None` (the default) lets libva choose, which on
    /// a multi-GPU host may not select the intended GPU. Only consulted by the
    /// `Vaapi` backend.
    pub fn with_vaapi_device(mut self, path: Option<&str>) -> Self {
        self.vaapi_device = path.map(String::from);
        self
    }

    pub fn vaapi_device(&self) -> Option<&str> {
        self.vaapi_device.as_deref()
    }

    /// Pin the CUDA device the NVDEC backends open, on a host with more than
    /// one NVIDIA GPU. Also the `cuda-device-id` property; read when the
    /// decoder opens (on the first access unit), and the ordinal every
    /// emitted frame carries.
    pub fn with_cuda_device_id(mut self, ordinal: i32) -> Self {
        self.cuda_device_id = ordinal;
        self
    }

    pub fn cuda_device_id(&self) -> i32 {
        self.cuda_device_id
    }

    /// Override the `h264_cuvid` `surfaces` AVOption. Higher = more
    /// throughput headroom but more in-decoder latency (each extra
    /// surface is one extra frame the decoder may hold before releasing
    /// output). `None` reverts to the cuvid default (25). Ignored on the
    /// software backend.
    pub fn with_cuvid_surfaces(mut self, surfaces: Option<u32>) -> Self {
        self.cuvid_surfaces = surfaces;
        self
    }

    pub fn cuvid_surfaces(&self) -> Option<u32> {
        self.cuvid_surfaces
    }

    /// Set `AV_CODEC_FLAG_LOW_DELAY`. Defaults: on for NVDEC (the only
    /// way to keep cuvid from holding several frames before output),
    /// off for software. Setting this on a sw path with reordered
    /// streams (B-frames) is normally not what you want.
    pub fn with_low_delay(mut self, on: bool) -> Self {
        self.low_delay = on;
        self
    }

    pub fn low_delay(&self) -> bool {
        self.low_delay
    }

    /// Worker threads the software decoder may spawn, [`AUTO_MAX_THREADS`] (the
    /// default) to let libavcodec pick. gst `avdec_*`'s `max-threads`.
    pub fn with_max_threads(mut self, threads: u32) -> Self {
        self.max_threads = threads.min(MAX_DECODE_THREADS);
        self
    }

    pub fn max_threads(&self) -> u32 {
        self.max_threads
    }

    /// Which threading method the software decoder may use, gst `avdec_*`'s
    /// `thread-type`. See [`ThreadType`] for what each costs.
    pub fn with_thread_type(mut self, thread_type: ThreadType) -> Self {
        self.thread_type = thread_type;
        self
    }

    pub fn thread_type(&self) -> ThreadType {
        self.thread_type
    }

    /// Pictures the opened decoder holds back before releasing the first. Zero
    /// until the decoder is open, and zero at every thread count unless frame
    /// threading is in force (see [`ThreadType`]).
    pub fn thread_delay_frames(&self) -> u32 {
        self.thread_delay_frames
    }

    /// Act on a downstream QoS report by skipping non-reference pictures until
    /// the reported lateness is made up. Nothing else references those
    /// pictures, so the frames that are still emitted decode exactly as they
    /// would have. While this is off the runner relays reports past the decoder
    /// to the source instead.
    pub fn with_qos(mut self, on: bool) -> Self {
        self.qos = on;
        self
    }

    pub fn qos(&self) -> bool {
        self.qos
    }

    /// Cap the pictures one QoS report can put into skip mode, so a wildly late
    /// report cannot leave the decoder shedding for a whole GOP. A later report
    /// re-arms the budget.
    pub fn with_max_skip_frames(mut self, frames: u64) -> Self {
        self.max_skip_frames = frames;
        self
    }

    pub fn max_skip_frames(&self) -> u64 {
        self.max_skip_frames
    }

    /// Whether the decoder is currently skipping non-reference pictures, ie it
    /// is working through the budget a QoS report armed.
    pub fn skipping_nonref(&self) -> bool {
        self.skipping_nonref
    }

    /// Access units fed while skipping non-reference pictures. The non-reference
    /// ones among them are the decode work shed.
    pub fn qos_skipped(&self) -> u64 {
        self.qos_skipped
    }

    /// Push one packet downstream, arming the non-reference skip if the outcome
    /// carried a QoS report. Every push goes through here, so a report is
    /// acted on whichever packet it rides back on.
    async fn push_downstream(
        &mut self,
        out: &mut dyn OutputSink,
        packet: PipelinePacket,
    ) -> Result<(), G2gError> {
        let outcome = out.push(packet).await?;
        self.act_on_qos(&outcome);
        Ok(())
    }

    fn act_on_qos(&mut self, outcome: &PushOutcome) {
        if let PushOutcome::Qos(report) = outcome {
            self.arm_nonref_skip(report);
        }
    }

    /// Arm the skip budget from a downstream QoS report: skip roughly as many
    /// pictures as the sink is behind, the same `jitter / frame_period` rule
    /// `VideoTestSrc` sheds by. Latest report wins when it asks for more.
    fn arm_nonref_skip(&mut self, report: &QosMessage) {
        if !self.qos || report.jitter_ns <= 0 {
            return;
        }
        let behind = report.jitter_ns as u64 / self.frame_period_ns();
        self.skip_budget = self.skip_budget.max(behind.min(self.max_skip_frames));
    }

    /// Nominal picture duration from the negotiated input caps, used to turn a
    /// lateness in ns into a count of pictures.
    fn frame_period_ns(&self) -> u64 {
        let framerate = self.input_caps.as_ref().map_or(Rate::Any, Caps::framerate);
        frame_period_ns_or_assumed(&framerate)
    }

    /// Point the codec context's `skip_frame` at the state the budget asks for
    /// and spend one unit of it. Called per access unit, before it is fed:
    /// libavcodec copies `skip_frame` per packet, so this decides that packet's
    /// picture.
    fn apply_nonref_skip(&mut self) {
        let want = self.skip_budget > 0;
        if want != self.skipping_nonref {
            if let Some(decoder) = self.decoder.as_mut() {
                let level = if want {
                    ffmpeg::ffi::AVDiscard::AVDISCARD_NONREF
                } else {
                    ffmpeg::ffi::AVDiscard::AVDISCARD_DEFAULT
                };
                // SAFETY: the open codec context this element exclusively owns
                // (`&mut self`, never aliased). `skip_frame` is a plain field
                // libavcodec reads when a packet is decoded.
                unsafe {
                    (*decoder.as_mut_ptr()).skip_frame = level;
                }
                self.skipping_nonref = want;
            }
        }
        if self.skip_budget > 0 {
            self.skip_budget -= 1;
            self.qos_skipped += 1;
        }
    }

    /// Count of decoded `DataFrame`s pushed downstream. Useful in tests.
    pub fn decoded_count(&self) -> u64 {
        self.emitted
    }

    /// Send one access unit to the decoder and drain whatever it is ready
    /// to release. libavcodec buffers for B-frame reordering, so early
    /// inputs commonly yield zero outputs.
    // Offload builds call `feed_access_unit_into` directly from `process`.
    #[cfg(not(feature = "offload"))]
    fn feed_access_unit(
        &mut self,
        packet: Packet,
        pts_ns: u64,
        input: InputStamp,
        decoded: &mut Vec<DecodedPicture>,
    ) -> Result<u64, G2gError> {
        let cfg = self.decode_config();
        let mut state = DecodeState {
            decoder: self.decoder.as_mut().ok_or(G2gError::NotConfigured)?,
            pts_to_input: &mut self.pts_to_input,
            pack_pool: &mut self.pack_pool,
            #[cfg(feature = "ffmpeg-long-tail")]
            converter: &mut self.converter,
        };
        feed_access_unit_into(&mut state, &cfg, packet, pts_ns, input, decoded)
    }

    fn drain_frames(&mut self, decoded: &mut Vec<DecodedPicture>) -> Result<u64, G2gError> {
        let cfg = self.decode_config();
        let mut state = DecodeState {
            decoder: self.decoder.as_mut().ok_or(G2gError::NotConfigured)?,
            pts_to_input: &mut self.pts_to_input,
            pack_pool: &mut self.pack_pool,
            #[cfg(feature = "ffmpeg-long-tail")]
            converter: &mut self.converter,
        };
        drain_frames_into(&mut state, &cfg, decoded)
    }

    fn decode_config(&self) -> DecodeConfig {
        DecodeConfig {
            output_format: self.output_format(),
            backend: self.backend,
            cuda_context: self.cuda_context,
            cuda_device_id: self.cuda_device_id,
        }
    }
}

/// The mutable state one decode step touches: the libavcodec decoder, the
/// pts->input map, and the pool the pictures are packed into. Borrowed off the
/// element on the sync path and off the moved bundle under `offload`.
struct DecodeState<'a> {
    decoder: &'a mut ffmpeg::decoder::Video,
    pts_to_input: &'a mut DecoderInputs,
    pack_pool: &'a mut PackPool,
    #[cfg(feature = "ffmpeg-long-tail")]
    converter: &'a mut crate::ffmpegtagged::FormatConverter,
}

/// Config the offloadable decode helpers read instead of `&self`, so they can
/// run on tokio's blocking pool without borrowing the element (all `Copy`).
#[derive(Clone, Copy)]
struct DecodeConfig {
    output_format: OutputFormat,
    backend: Backend,
    cuda_context: u64,
    cuda_device_id: i32,
}

/// State the decode offload moves onto the blocking pool and hands back: the
/// decoder, its pts->input map, the decoded pictures, and the decode result.
#[cfg(feature = "offload")]
struct OffloadDecode {
    decoder: Option<ffmpeg::decoder::Video>,
    pts_to_input: DecoderInputs,
    pack_pool: PackPool,
    #[cfg(feature = "ffmpeg-long-tail")]
    converter: crate::ffmpegtagged::FormatConverter,
    decoded: Vec<DecodedPicture>,
    result: Result<u64, G2gError>,
}

// SAFETY: the bundle holds `!Send` libavcodec state (the decoder's raw
// `AVCodecContext`, and a decoded picture's `OwnedCudaBuffer` keeps a raw
// `AVFrame` alive). The offload moves the whole bundle to one blocking-pool
// thread, which is the sole thread that touches it until `run_blocking` hands
// it back; the arm future is suspended at the `await` meanwhile and the bundle
// is owned (not aliased), so a dropped future never leaves the task pointing at
// freed state. Same one-thread-at-a-time contract as the element's `impl Send`.
#[cfg(feature = "offload")]
unsafe impl Send for OffloadDecode {}

/// Feed one access unit to the decoder and drain whatever it is ready to
/// release. libavcodec buffers for B-frame reordering, so early inputs commonly
/// yield zero outputs. Free fn (not a method) so the offload path can move the
/// decoder + pts map into a blocking-pool closure; `feed_access_unit` delegates.
/// Returns how many units and pictures libavcodec rejected as invalid data (a
/// slice before its parameter sets), which are dropped as the ffmpeg CLI does.
fn feed_access_unit_into(
    state: &mut DecodeState<'_>,
    cfg: &DecodeConfig,
    mut packet: Packet,
    pts_ns: u64,
    input: InputStamp,
    decoded: &mut Vec<DecodedPicture>,
) -> Result<u64, G2gError> {
    // libavcodec takes an empty packet as the end of the stream
    if packet.size() == 0 {
        return drain_frames_into(state, cfg, decoded);
    }
    // libavcodec uses the packet's PTS verbatim; the unit is opaque to
    // the codec layer and is echoed back on the decoded frame. We feed
    // nanoseconds straight through.
    let pts = (pts_ns != FrameTiming::PTS_NONE).then_some(pts_ns as i64);
    packet.set_pts(pts);
    packet.set_dts(pts);
    state.pts_to_input.insert(pts_ns, input);

    let rejected = match state.decoder.send_packet(&packet) {
        Ok(()) => 0,
        // zlib-based decoders such as tscc report a corrupt packet as an unknown error
        Err(FfError::InvalidData | FfError::Unknown) => 1,
        Err(_) => return Err(G2gError::Hardware(HardwareError::Other)),
    };
    Ok(rejected + drain_frames_into(state, cfg, decoded)?)
}

fn drain_frames_into(
    state: &mut DecodeState<'_>,
    cfg: &DecodeConfig,
    decoded: &mut Vec<DecodedPicture>,
) -> Result<u64, G2gError> {
    let mut undecodable = 0;
    let format = cfg.output_format;
    let outputs_cuda = matches!(cfg.backend, Backend::NvdecCuda);
    let transfers_from_hw = matches!(cfg.backend, Backend::Vaapi);
    let cuda_context = cfg.cuda_context;
    let cuda_device_id = cfg.cuda_device_id;
    loop {
        // Fresh frame per iteration: the CUDA path moves the whole
        // `AVFrame` into the emitted buffer's keep-alive, so it cannot be
        // a reused scratch frame. The system path copies out and drops it.
        let mut frame = FfVideo::empty();
        match state.decoder.receive_frame(&mut frame) {
            Ok(()) => {
                // Apply the H.264/H.265 conformance cropping window to the
                // display size. libavcodec leaves an alignment-breaking left/
                // top crop unapplied by default, so a cropped stream (e.g.
                // coded 352x288 -> display 300x168) would otherwise be emitted
                // at the wrong geometry. `UNALIGNED` forces the exact crop.
                // Software path only: the GPU backends keep opaque surfaces
                // whose crop is resolved when downloaded / mapped.
                if !outputs_cuda && !transfers_from_hw {
                    // SAFETY: `frame` is a valid decoded AVFrame; the call only
                    // reads its `crop_*` fields and offsets the data pointers.
                    unsafe {
                        ffmpeg::ffi::av_frame_apply_cropping(
                            frame.as_mut_ptr(),
                            ffmpeg::ffi::AV_FRAME_CROP_UNALIGNED as i32,
                        );
                    }
                }
                // libavcodec returns the PTS we fed in, or none when the
                // packet carried none or it could not propagate one.
                let pts_ns = match frame.pts() {
                    Some(p) if p >= 0 => p as u64,
                    _ => FrameTiming::PTS_NONE,
                };
                let width = frame.width();
                let height = frame.height();
                // Read before the CUDA path moves the frame into its keep-alive.
                let interlaced = frame.is_interlaced();
                let top_field_first = frame.is_top_first();
                // `Auto` resolves to each frame's native chroma (a fixed
                // request passes through), so the packed payload and the
                // emitted caps agree. Resolved per backend against the real
                // source pixel format (the CUDA path is always NV12; VAAPI
                // resolves against the downloaded system frame).
                #[cfg(feature = "ffmpeg-long-tail")]
                let has_chroma = crate::ffmpegtagged::has_chroma(frame.format());
                #[cfg(not(feature = "ffmpeg-long-tail"))]
                let has_chroma = true;
                let mut scaled = false;
                let (payload, resolved) = if outputs_cuda {
                    // SAFETY: the NvdecCuda backend decodes into
                    // `AV_PIX_FMT_CUDA` frames; `cuda_context` is the
                    // `CUcontext` its hwdevice was created with. The
                    // helper reads the device pointers and moves the
                    // frame into the buffer's keep-alive.
                    let buf =
                        unsafe { cuda_buffer_from_frame(frame, cuda_context, cuda_device_id)? };
                    (DecodedPayload::Cuda(buf), OutputFormat::Nv12)
                } else if transfers_from_hw {
                    // VAAPI: the decoded frame is a GPU surface
                    // (AV_PIX_FMT_VAAPI). Download it into a system-memory
                    // frame (NV12 on radeonsi / Intel), then pack like the
                    // software path.
                    let sw = transfer_hw_to_sw(&frame)?;
                    let resolved = resolve_output_format(format, sw.format())?;
                    (
                        DecodedPayload::System(copy_yuv(&sw, resolved, state.pack_pool)?),
                        resolved,
                    )
                } else {
                    #[cfg(feature = "ffmpeg-long-tail")]
                    let converted = match conversion_target(format, frame.format()) {
                        Some(target) => Some(state.converter.convert(&mut frame, target)?),
                        None => None,
                    };
                    #[cfg(not(feature = "ffmpeg-long-tail"))]
                    let converted: Option<FfVideo> = None;
                    scaled = converted.is_some();
                    let source = converted.as_ref().unwrap_or(&frame);
                    let resolved = resolve_output_format(format, source.format())?;
                    (
                        DecodedPayload::System(copy_yuv(source, resolved, state.pack_pool)?),
                        resolved,
                    )
                };
                let input = state.pts_to_input.take(pts_ns);
                decoded.push(DecodedPicture {
                    payload,
                    width,
                    height,
                    format: resolved,
                    pts_ns,
                    input,
                    interlaced,
                    top_field_first,
                    scaled_to_bt601_limited: scaled
                        && !has_chroma
                        && resolved.packed_rgb().is_none(),
                });
            }
            Err(FfError::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                // Need more input.
                return Ok(undecodable);
            }
            Err(FfError::Eof) => return Ok(undecodable),
            // A picture that failed to decode: the next one may still come out.
            Err(FfError::InvalidData | FfError::Unknown) => undecodable += 1,
            Err(_) => return Err(G2gError::Hardware(HardwareError::Other)),
        }
    }
}

impl FfmpegVideoDec {
    #[cfg(feature = "ffmpeg-long-tail")]
    fn open_tagged_decoder(
        &mut self,
        tag: g2g_core::CodecTag,
        header: &[u8],
    ) -> Result<(), G2gError> {
        let mut video = crate::ffmpegtagged::tagged_video(tag, header)?;
        // a Matroska `V_QUICKTIME` header may leave the geometry to the track, which the caps carry
        if let Some(Caps::CompressedVideo {
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            ..
        }) = &self.input_caps
        {
            if video.fields.width == 0 || video.fields.height == 0 {
                video.fields.width = i32::try_from(*width).map_err(|_| G2gError::CapsMismatch)?;
                video.fields.height = i32::try_from(*height).map_err(|_| G2gError::CapsMismatch)?;
            }
        }
        let extradata = Some(video.extradata.as_slice()).filter(|data| !data.is_empty());
        self.open_decoder(
            DecoderCodec::Tagged(video.id, video.fields),
            extradata,
            None,
        )?;
        if let Some(palette) = video.palette {
            self.palette = palette;
            self.palette_changed = true;
        }
        self.tagged_header = Some(header.to_vec());
        Ok(())
    }

    fn access_unit_packet(&mut self, au: &[u8], frame: &Frame) -> Result<Packet, G2gError> {
        let mut packet = Packet::copy(au);
        // libavformat flags a keyframe packet, which a tagged inter-frame codec such as ZeroCodec keys its reference on
        if frame.timing.keyframe && matches!(self.codec_kind, Some(VideoCodec::Tagged(_))) {
            packet.set_flags(ffmpeg::packet::Flags::KEY);
        }
        #[cfg(feature = "ffmpeg-long-tail")]
        {
            if let Some(change) = frame.meta.get::<g2g_core::meta::PaletteChange>() {
                crate::ffmpegtagged::apply_palette_change(&mut self.palette, change);
                self.palette_changed = true;
            }
            if core::mem::take(&mut self.palette_changed) {
                crate::ffmpegtagged::attach_palette(&mut packet, &self.palette)?;
            }
        }
        Ok(packet)
    }

    fn drain_eos(&mut self, decoded: &mut Vec<DecodedPicture>) -> Result<u64, G2gError> {
        // the decoder opens on the first access unit, so a stream without one has nothing to drain
        let Some(d) = self.decoder.as_mut() else {
            return Ok(0);
        };
        d.send_eof()
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        self.drain_frames(decoded)
    }

    /// Open the libavcodec decoder, optionally seeding it with `extradata`
    /// (Annex-B parameter sets from the first access unit, or the dimension
    /// byte leading a VP6 unit). libavcodec parses
    /// extradata at open and derives the reorder depth (`has_b_frames`) from the
    /// SPS, so the decoder buffers the opening GOP's leading pictures instead of
    /// emitting the first IDR early and discarding them. Called lazily on the
    /// first frame, since g2g carries parameter sets in-band (Annex-B, not a
    /// codec_data side channel), the way ffmpeg / gstreamer seed their decoders.
    fn open_decoder(
        &mut self,
        target: DecoderCodec,
        extradata: Option<&[u8]>,
        reorder_frames: Option<u8>,
    ) -> Result<(), G2gError> {
        let codec = match (self.backend, &target) {
            // The `*_cuvid` decoders are standalone codec entries, not hwaccel
            // hooks, so they're found by name rather than by AVCodecID. If absent,
            // the codec has no cuvid decoder, the libavcodec build wasn't compiled
            // with `--enable-cuvid` or libnvcuvid isn't loadable at runtime; either
            // way the right answer is to fail loud so the caller picks Software
            // explicitly.
            (Backend::NvdecCuvid, DecoderCodec::Typed(kind)) => {
                cuvid_name(*kind).and_then(codec::decoder::find_by_name)
            }
            // The generic decoder hosts the CUDA / VAAPI hwaccel, NvdecCuda and
            // Vaapi attach a device + get_format hook to it below.
            (_, DecoderCodec::Typed(kind)) => codec::decoder::find(codec_id(*kind)),
            #[cfg(feature = "ffmpeg-long-tail")]
            (_, DecoderCodec::Tagged(id, _)) => codec::decoder::find(*id),
        }
        .ok_or(G2gError::Hardware(HardwareError::Other))?;

        let mut decoder_ctx = codec::decoder::new();
        #[cfg(feature = "ffmpeg-long-tail")]
        if let DecoderCodec::Tagged(_, fields) = target {
            // SAFETY: `decoder_ctx` is freshly allocated and not yet opened.
            unsafe { fields.set_on(decoder_ctx.as_mut_ptr()) };
        }
        // Threading. libavcodec defaults to one thread, so without this the
        // software decoder runs on a single core. Which method is allowed is
        // `thread-type`; the default resolves against the path's liveness, to
        // slice threading (no pictures held back) on a live one (see
        // `ThreadType`).
        // SAFETY: `decoder_ctx` is freshly allocated and not yet opened;
        // `thread_count`, `thread_type` and `lowres` are plain int fields
        // libavcodec reads at open. `codec` is a registered, static `AVCodec`.
        unsafe {
            let raw = decoder_ctx.as_mut_ptr();
            (*raw).thread_count = self.max_threads as i32;
            (*raw).thread_type = self.thread_type.ff_bits(self.live);
            // avcodec_open2 logs a warning for a lowres above the decoder's max_lowres, zero for most decoders
            (*raw).lowres = self.lowres.level().min((*codec.as_ptr()).max_lowres).into();
        }
        if let DecoderCodec::Typed(VideoCodec::ProRes { variant }) = target {
            // SAFETY: freshly allocated, not-yet-opened context; the ProRes
            // decoder reads `codec_tag` at open to pick its sample depth.
            unsafe {
                (*decoder_ctx.as_mut_ptr()).codec_tag = u32::from_le_bytes(variant.fourcc());
            }
        }
        if self.low_delay {
            // `AV_CODEC_FLAG_LOW_DELAY` tells the codec to release each
            // picture as soon as it's decoded rather than holding it for
            // reorder. Essential on cuvid (otherwise the internal pipeline
            // depth dominates p50); set explicitly here so the policy is
            // visible alongside the surface count.
            decoder_ctx.set_flags(Flags::LOW_DELAY);
        }
        // Seed the decoder with the stream's parameter sets before open, so it
        // derives the reorder depth from the SPS up front (see this method's
        // doc). libavcodec owns the buffer (frees it on close) and requires the
        // `AV_INPUT_BUFFER_PADDING_SIZE` trailing zero bytes.
        if let Some(extradata) = extradata {
            set_extradata(&mut decoder_ctx, extradata)?;
        }
        // Tell the decoder its output-reorder depth up front (from the SPS), so it
        // buffers the opening GOP's leading pictures instead of emitting the first
        // IDR early and dropping them. Skipped on the low-delay path, which
        // deliberately releases each picture as soon as decoded.
        if let (false, Some(n)) = (self.low_delay, reorder_frames) {
            // SAFETY: `decoder_ctx` is freshly allocated and not yet opened;
            // `has_b_frames` is a plain int field read by the decoder at open.
            unsafe {
                (*decoder_ctx.as_mut_ptr()).has_b_frames = n as i32;
            }
        }
        // System-memory path: turn off libavcodec's built-in cropping so each
        // frame arrives at coded size with its crop window intact, then apply the
        // exact (possibly unaligned) crop in `drain_frames`. The built-in crop
        // preserves alignment and leaves an unaligned left/top crop unapplied,
        // emitting the wrong display geometry (e.g. coded 352 shown at 326, not
        // 300). The GPU backends keep their own crop handling.
        if !self.outputs_cuda() && !matches!(self.backend, Backend::Vaapi) {
            // SAFETY: freshly allocated, not-yet-opened context; `apply_cropping`
            // is a plain int field consulted by the decode path.
            unsafe {
                (*decoder_ctx.as_mut_ptr()).apply_cropping = 0;
            }
        }
        // cuvid's tunables live as AVOptions on the codec's private data,
        // applied at `avcodec_open2` via an `AVDictionary`. The `surfaces`
        // option is the dominant latency knob — default 25 ~= 25 frames
        // of in-decoder buffering. The software backend ignores cuvid
        // options, so it's harmless to leave the dictionary empty there.
        let mut opts = Dictionary::new();
        if self.backend == Backend::NvdecCuvid {
            if let Some(n) = self.cuvid_surfaces {
                let v = alloc::format!("{n}");
                opts.set("surfaces", &v);
            }
            // cuvid's `gpu` option names a CUDA device by its ordinal in decimal.
            opts.set("gpu", &alloc::format!("{}", self.cuda_device_id));
        }

        // NvdecCuda: create a CUDA hwdevice, hand the generic h264 decoder a
        // reference to it plus a get_format hook that selects AV_PIX_FMT_CUDA,
        // so decoded NV12 stays in device memory. Done on the raw
        // AVCodecContext before open, the canonical `hw_decode.c` setup.
        if self.backend == Backend::NvdecCuda {
            // ffmpeg names a CUDA device by its ordinal in decimal (null would
            // also mean 0, but then the ordinal could not be pinned).
            let device = open_hw_device(
                ffmpeg::ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA,
                Some(&alloc::format!("{}", self.cuda_device_id)),
            )?;
            // SAFETY: standard ffmpeg hwaccel init on a freshly-allocated,
            // not-yet-opened context. We read the CUcontext out of the
            // device's hwctx, hand the codec its own ref and install the
            // get_format callback; `device` drops ours at the end of the
            // block. A successful create guarantees the device `data` and
            // CUDA `hwctx` are non-null.
            unsafe {
                // Walk the device buffer to its AVCUDADeviceContext and read
                // the CUcontext. The device stays alive for the decoder's
                // lifetime via the codec's own ref taken below, so this
                // pointer remains valid for every frame we emit.
                let dev_ctx = (*device.as_ptr()).data as *const ffmpeg::ffi::AVHWDeviceContext;
                let cuda_dev = (*dev_ctx).hwctx as *const AVCUDADeviceContextHead;
                self.cuda_context = (*cuda_dev).cuda_ctx as u64;

                let raw = decoder_ctx.as_mut_ptr();
                (*raw).hw_device_ctx = device.new_reference()?;
                (*raw).get_format = Some(get_cuda_format);
                // Pool headroom: the decoder must keep enough surfaces for the
                // frames we hold downstream (link capacity) plus its own
                // reorder/reference set. Without this the pool can starve once
                // a few frames are in flight to the sink. The downstream
                // consumer's M12 proposal (now recorded before this open, via
                // the allocation-query reorder) carries its hold count in
                // `min_buffers`; size the pool to that plus a reorder margin,
                // falling back to 8 when no consumer proposed.
                const REORDER_MARGIN: usize = 4;
                let headroom = self
                    .requested_alloc
                    .as_ref()
                    .map(|p| (p.min_buffers + REORDER_MARGIN) as i32)
                    .unwrap_or(8);
                (*raw).extra_hw_frames = headroom;
            }
        }

        // Vaapi: create a VAAPI hwdevice (optionally pinned to a render node)
        // and hand the generic decoder a reference plus a get_format hook
        // selecting AV_PIX_FMT_VAAPI, so decode runs on the GPU. The decoded
        // surface is downloaded to system memory per frame in `drain_frames`;
        // we keep no device handle on the element (unlike NvdecCuda's
        // CUcontext), the decoder's own ref keeps the device alive.
        if self.backend == Backend::Vaapi {
            let device = open_hw_device(
                ffmpeg::ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VAAPI,
                self.vaapi_device.as_deref(),
            )?;
            // SAFETY: standard ffmpeg hwaccel init on a freshly-allocated,
            // not-yet-opened context, mirroring the NvdecCuda path above. The
            // codec gets its own ref; `device` drops ours.
            unsafe {
                let raw = decoder_ctx.as_mut_ptr();
                (*raw).hw_device_ctx = device.new_reference()?;
                (*raw).get_format = Some(get_vaapi_format);
            }
        }

        let mut decoder = decoder_ctx
            .open_as_with(codec, opts)
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?
            .video()
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        // What the codec settled on: with frame threading it holds
        // `thread_count - 1` pictures, and the latency query has to say so.
        // SAFETY: an opened `AVCodecContext`; `delay` is a plain int field
        // libavcodec fills in at open.
        self.thread_delay_frames = unsafe { (*decoder.as_mut_ptr()).delay.max(0) as u32 };
        self.decoder = Some(decoder);
        Ok(())
    }
}

impl LogSource for FfmpegVideoDec {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

impl PadTemplates for FfmpegVideoDec {
    /// Static superset for auto-plug: any supported codec in (any geometry), raw
    /// NV12 / I420 / I422 / I444 out. A constructed instance narrows the source
    /// pad to its configured `OutputFormat` via `caps_constraint_as_transform`
    /// (`Auto` keeps all chromas so negotiation picks the one a downstream pins);
    /// the template lists every format the type can emit so the registry search
    /// can route any of them, and every codec it can decode so `decodebin`
    /// autoplugs it for H.265 / VP8 / VP9 / AV1 too, not just H.264.
    fn pad_templates() -> Vec<PadTemplate> {
        let any_geometry = |format| Caps::RawVideo {
            format,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let any_codec = |codec| Caps::CompressedVideo {
            codec,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        Vec::from([
            PadTemplate::sink(CapsSet::from_alternatives(
                SUPPORTED_CODECS.into_iter().map(any_codec).collect(),
            )),
            PadTemplate::source(CapsSet::from_alternatives(Vec::from([
                // first so a downstream taking any raw format gets an `Auto` decoder
                any_geometry(RawVideoFormat::I420),
                any_geometry(RawVideoFormat::Nv12),
                // 4:2:2 / 4:4:4 chroma preserved (software backend, M685); listed
                // so a downstream that pins one auto-plugs, and `Auto` narrows to
                // it during negotiation.
                any_geometry(RawVideoFormat::I422),
                any_geometry(RawVideoFormat::I444),
                // High bit depth (M887): a High 10 / Main10 stream's native
                // planar output, plus the semi-planar P010 a 10-bit sampler pins.
                any_geometry(RawVideoFormat::I420p10),
                any_geometry(RawVideoFormat::I420p12),
                any_geometry(RawVideoFormat::I422p10),
                any_geometry(RawVideoFormat::I422p12),
                any_geometry(RawVideoFormat::I444p10),
                any_geometry(RawVideoFormat::I444p12),
                any_geometry(RawVideoFormat::P010),
                any_geometry(RawVideoFormat::A420),
                any_geometry(RawVideoFormat::A444p12),
            ]))),
        ])
    }
}

impl AsyncElement for FfmpegVideoDec {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn gpu_device(&self) -> Option<g2g_core::memory::GpuDevice> {
        let ordinal = match self.backend {
            Backend::NvdecCuda | Backend::NvdecCuvid => self.cuda_device_id,
            Backend::Software | Backend::Vaapi => return None,
        };
        Some(crate::cudadeviceid::cuda_gpu_device(ordinal))
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if let Caps::CompressedVideo {
            codec: codec @ VideoCodec::Tagged(_),
            ..
        } = upstream_caps
        {
            return if decodes(*codec) {
                Ok(upstream_caps.clone())
            } else {
                Err(G2gError::CapsMismatch)
            };
        }
        for codec in SUPPORTED_CODECS {
            let candidate = Caps::CompressedVideo {
                codec,
                width: Dim::Any,
                height: Dim::Any,
                framerate: Rate::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            };
            if let Ok(narrowed) = upstream_caps.intersect(&candidate) {
                return Ok(narrowed);
            }
        }
        Err(G2gError::CapsMismatch)
    }

    /// Native `DerivedOutput`: accepts H.264 with any
    /// geometry and produces NV12 or I420 (chosen at construction) at
    /// the same dims and framerate. The closure validates the input
    /// format and returns an empty set on mismatch, so the solver
    /// rejects non-H.264 upstream at negotiation time instead of via
    /// the dynamic `intercept_caps` callback. Mixed chains containing
    /// this decoder now get real per-link caps from the solver: H.264
    /// to the decoder, NV12/I420 to the sink. Coupled with 5j (NV12
    /// sinks tolerate mid-stream dim changes), the production
    /// `rtsp → ffmpegdec → wayland/kms` chain switches from the
    /// legacy single-fixated cascade to the per-link path without
    /// regression.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let out_fmt = self.output_format();
        CapsConstraint::DerivedOutput(alloc::boxed::Box::new(move |input: &Caps| {
            derive_output_caps(input, out_fmt)
        }))
    }

    /// Record the downstream consumer's allocation proposal.
    /// A `MemoryDomainKind::Cuda` request (from `CudaGlSink`) is honoured by
    /// construction on the `NvdecCuda` backend, which already emits
    /// device-resident frames; the other backends emit system memory, so a
    /// Cuda request there is simply unsatisfiable and stays recorded for
    /// diagnostics rather than silently changing the output domain.
    fn configure_allocation(&mut self, params: &AllocationParams) {
        self.requested_alloc = Some(params.clone());
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let codec_kind = match absolute_caps {
            Caps::CompressedVideo { codec, .. } if decodes(*codec) => *codec,
            _ => return Err(G2gError::CapsMismatch),
        };
        // a tagged codec opens a libavcodec software decoder, whatever its hardware backends
        if matches!(codec_kind, VideoCodec::Tagged(_)) && self.backend != Backend::Software {
            return Err(G2gError::CapsMismatch);
        }

        // ffmpeg::init() registers codecs once per process; calling it
        // repeatedly is safe and cheap.
        ffmpeg::init().map_err(|_| G2gError::Hardware(HardwareError::Other))?;

        // NvdecCuda needs NV12 out (the device frame's native layout); reject
        // an I420 request loud rather than silently emit mismatched caps.
        if self.backend == Backend::NvdecCuda && self.output_format() != OutputFormat::Nv12 {
            return Err(G2gError::CapsMismatch);
        }

        // A mid-stream refinement (the parser recovering the real geometry and
        // framerate from the SPS) only reaches this element here: the runner
        // steers it and hands `process` our own output caps instead. The first
        // call carries the solve's placeholder geometry rather than anything the
        // stream said, so it stays unrecorded.
        if self.configured {
            self.input_caps = Some(absolute_caps.clone());
        }

        // Defer the libavcodec open to the first access unit (see `open_decoder`),
        // so the stream's parameter sets can seed the decoder as `extradata` and
        // it learns the reorder depth before emitting its first picture.
        if self.codec_kind != Some(codec_kind) {
            self.picture_files = PictureFiles::of_codec(codec_kind);
        }
        self.codec_kind = Some(codec_kind);
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "FFmpeg video decoder",
            "Codec/Decoder/Video",
            "Decodes H.264 / H.265 / VP8 / VP9 / AV1 via libavcodec",
            crate::AARON_BOXER,
        )
    }

    /// The pictures frame threading and output reordering hold back, as time on
    /// the negotiated framerate, which a paced sink on a live path waits out.
    /// Zero until the decoder has opened.
    fn latency(&self) -> LatencyReport {
        let reorder_frames = self.decoder.as_ref().map_or(0, |decoder| {
            // SAFETY: an opened `AVCodecContext`; libavcodec raises `has_b_frames`
            // during decode when it finds a deeper reorder than the SPS stated.
            unsafe { (*decoder.as_ptr()).has_b_frames.max(0) as u32 }
        });
        let held = self.thread_delay_frames + reorder_frames;
        let framerate = self.input_caps.as_ref().map_or(Rate::Any, Caps::framerate);
        LatencyReport::held_pictures(held, held, framerate)
    }

    /// What `thread-type=auto` resolves against. The decoder opens on
    /// the first frame, so this still lands before the threading is chosen.
    fn configure_liveness(&mut self, live: bool) {
        self.live = live;
    }

    fn properties(&self) -> &'static [PropertySpec] {
        FFMPEGDEC_PROPS
    }

    /// With `qos` set the decoder sheds work on a report itself, so the runner
    /// hands it to `process` instead of relaying it to the source.
    fn handles_qos(&self) -> bool {
        self.qos
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "device" => {
                // VAAPI render node (only consulted by Backend::Vaapi). An empty
                // value clears the pin so libva picks its default device.
                let path = value.as_str().ok_or(PropError::Type)?;
                self.vaapi_device = if path.is_empty() {
                    None
                } else {
                    Some(path.into())
                };
                Ok(())
            }
            "output-format" => {
                // Case-insensitive, and the 10-/12-bit names come in both the
                // internal spelling `get_property` reports and the GStreamer one
                // (`I420_10LE` / `P010_10LE`) a gst-launch line would use.
                let name = value.as_str().ok_or(PropError::Type)?.to_ascii_lowercase();
                self.requested_output_format = Some(match name.as_str() {
                    "i420" => OutputFormat::I420,
                    "nv12" => OutputFormat::Nv12,
                    "i422" => OutputFormat::I422,
                    "i444" => OutputFormat::I444,
                    "auto" => OutputFormat::Auto,
                    "i420p10" | "i420_10le" => OutputFormat::I420p10,
                    "i420p12" | "i420_12le" => OutputFormat::I420p12,
                    "i422p10" | "i422_10le" => OutputFormat::I422p10,
                    "i422p12" | "i422_12le" => OutputFormat::I422p12,
                    "i444p10" | "y444_10le" => OutputFormat::I444p10,
                    "i444p12" | "y444_12le" => OutputFormat::I444p12,
                    "p010" | "p010_10le" => OutputFormat::P010,
                    "a420" => OutputFormat::A420,
                    "a444p12" | "a444_12le" => OutputFormat::A444p12,
                    "rgba" => OutputFormat::Rgba,
                    "rgb" => OutputFormat::Rgb,
                    _ => return Err(PropError::Value),
                });
                Ok(())
            }
            "backend" => {
                let backend = match value.as_str().ok_or(PropError::Type)? {
                    "software" => Backend::Software,
                    "nvdec-cuvid" | "cuvid" | "h264_cuvid" => Backend::NvdecCuvid,
                    "nvdec-cuda" | "cuda" => Backend::NvdecCuda,
                    "vaapi" => Backend::Vaapi,
                    _ => return Err(PropError::Value),
                };
                self.apply_backend(backend);
                Ok(())
            }
            "cuda-device-id" => crate::cudadeviceid::set_cuda_device_id(
                &mut self.cuda_device_id,
                self.decoder.is_some(),
                &value,
            ),
            "cuvid-surfaces" => {
                let n = value.as_uint().ok_or(PropError::Type)?;
                if n > 64 {
                    return Err(PropError::Value);
                }
                self.cuvid_surfaces = (n != 0).then_some(n as u32);
                Ok(())
            }
            "low-delay" => {
                self.low_delay = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "max-threads" => {
                let n = value.as_uint().ok_or(PropError::Type)?;
                if n > MAX_DECODE_THREADS as u64 {
                    return Err(PropError::Value);
                }
                self.max_threads = n as u32;
                Ok(())
            }
            "thread-type" => {
                let nick = value.as_str().ok_or(PropError::Type)?;
                self.thread_type = ThreadType::from_nick(nick).ok_or(PropError::Value)?;
                Ok(())
            }
            "lowres" => {
                let nick = value.as_str().ok_or(PropError::Type)?;
                self.lowres = Lowres::from_nick(nick).ok_or(PropError::Value)?;
                Ok(())
            }
            "qos" => {
                self.qos = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "max-skip-frames" => {
                self.max_skip_frames = value.as_uint().ok_or(PropError::Type)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            // Empty string when unpinned (= libva default), like other
            // always-present string properties (see filesrc `location`).
            "device" => Some(PropValue::Str(
                self.vaapi_device.clone().unwrap_or_default(),
            )),
            "output-format" => Some(PropValue::Str(
                match self.output_format() {
                    OutputFormat::I420 => "i420",
                    OutputFormat::Nv12 => "nv12",
                    OutputFormat::I422 => "i422",
                    OutputFormat::I444 => "i444",
                    OutputFormat::Auto => "auto",
                    OutputFormat::I420p10 => "i420p10",
                    OutputFormat::I420p12 => "i420p12",
                    OutputFormat::I422p10 => "i422p10",
                    OutputFormat::I422p12 => "i422p12",
                    OutputFormat::I444p10 => "i444p10",
                    OutputFormat::I444p12 => "i444p12",
                    OutputFormat::P010 => "p010",
                    OutputFormat::A420 => "a420",
                    OutputFormat::A444p12 => "a444p12",
                    OutputFormat::Rgba => "rgba",
                    OutputFormat::Rgb => "rgb",
                }
                .into(),
            )),
            "backend" => Some(PropValue::Str(
                match self.backend {
                    Backend::Software => "software",
                    Backend::NvdecCuvid => "nvdec-cuvid",
                    Backend::NvdecCuda => "nvdec-cuda",
                    Backend::Vaapi => "vaapi",
                }
                .into(),
            )),
            "cuda-device-id" => Some(crate::cudadeviceid::get_cuda_device_id(self.cuda_device_id)),
            "cuvid-surfaces" => Some(PropValue::Uint(self.cuvid_surfaces.unwrap_or(0) as u64)),
            "low-delay" => Some(PropValue::Bool(self.low_delay)),
            "max-threads" => Some(PropValue::Uint(self.max_threads as u64)),
            "thread-type" => Some(PropValue::Str(self.thread_type.nick().into())),
            "lowres" => Some(PropValue::Str(self.lowres.nick().into())),
            "qos" => Some(PropValue::Bool(self.qos)),
            "max-skip-frames" => Some(PropValue::Uint(self.max_skip_frames)),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        if self.picture_files.is_none() {
            return self.decode_packet(packet, out);
        }
        Box::pin(async move {
            let picture_files = self.picture_files.as_mut();
            let picture_files = picture_files.ok_or(G2gError::NotConfigured)?;
            let files: Vec<_> = match &packet {
                PipelinePacket::DataFrame(frame) => {
                    let bytes = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    picture_files.push(bytes, frame.timing)?
                }
                PipelinePacket::Eos => picture_files.finish().into_iter().collect(),
                PipelinePacket::Flush => {
                    picture_files.reset();
                    Vec::new()
                }
                _ => Vec::new(),
            };
            let mut meta = match &packet {
                PipelinePacket::DataFrame(frame) => frame.meta.clone(),
                _ => Default::default(),
            };
            for (file, timing) in files {
                let mut frame = Frame::from_system_bytes(file, timing, 0);
                frame.meta = core::mem::take(&mut meta);
                self.decode_packet(PipelinePacket::DataFrame(frame), out)
                    .await?;
            }
            if matches!(packet, PipelinePacket::DataFrame(_)) {
                return Ok(());
            }
            self.decode_packet(packet, out).await
        })
    }
}

impl FfmpegVideoDec {
    fn decode_packet<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> <Self as AsyncElement>::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let mut decoded = Vec::new();
            let ends_stream = matches!(packet, PipelinePacket::Eos);
            let mut undecodable = 0;
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    let codec_kind = self.codec_kind.ok_or(G2gError::NotConfigured)?;
                    // a tagged stream leads with its container header, which opens the decoder
                    #[cfg(feature = "ffmpeg-long-tail")]
                    if let VideoCodec::Tagged(tag) = codec_kind {
                        if self.decoder.is_none() {
                            self.open_tagged_decoder(tag, slice)?;
                            return Ok(());
                        }
                        // a demuxer sends it again after a flush
                        if self.tagged_header.as_deref() == Some(slice) {
                            return Ok(());
                        }
                    }
                    if codec_kind == VideoCodec::Theora && crate::ogg::is_theora_header(slice) {
                        // the headers a demuxer re-sends after a flush reach an open decoder
                        if self.decoder.is_none() {
                            self.theora_headers.push(slice.to_vec());
                            if self.theora_headers.len() == THEORA_HEADERS {
                                let headers: Vec<&[u8]> =
                                    self.theora_headers.iter().map(Vec::as_slice).collect();
                                let extradata = crate::matroska::xiph_codec_private(&headers);
                                self.open_decoder(
                                    DecoderCodec::Typed(codec_kind),
                                    Some(&extradata),
                                    None,
                                )?;
                            }
                        }
                        return Ok(());
                    }
                    let (dimension_byte, au) =
                        slice.split_at(vp6_dimension_byte_len(codec_kind).min(slice.len()));
                    // Open the decoder on the first access unit, seeding it with
                    // the unit's parameter sets (extradata) and its output-reorder
                    // depth so libavcodec keeps the opening GOP's leading pictures
                    // instead of dropping them (see `open_decoder`).
                    if self.decoder.is_none() {
                        let extradata = if dimension_byte.is_empty() {
                            annexb_extradata(codec_kind, au)
                        } else {
                            Some(dimension_byte.to_vec())
                        };
                        let reorder = match codec_kind {
                            VideoCodec::H264 => crate::h264parse::sps_reorder_frames(au),
                            _ => None,
                        };
                        self.open_decoder(
                            DecoderCodec::Typed(codec_kind),
                            extradata.as_deref(),
                            reorder,
                        )?;
                    }
                    // M997: shed this picture if a QoS report left budget, and
                    // spend one unit of it. Before the feed, since libavcodec
                    // takes `skip_frame` from the context per packet.
                    self.apply_nonref_skip();
                    // M760: offload the per-frame decode onto tokio's blocking
                    // pool so the cooperative runner keeps servicing sibling arms
                    // (the sink renders) while decode runs. Move the decoder + pts
                    // map into the closure by value and hand them back, so a
                    // dropped arm future never leaves the blocking task aliasing
                    // freed state (the `!Send` context travels via `OffloadDecode`,
                    // upholding the element's one-thread-at-a-time contract).
                    #[cfg(feature = "offload")]
                    {
                        let cfg = self.decode_config();
                        let packet = self.access_unit_packet(au, &frame)?;
                        let pts_ns = frame.timing.pts_ns;
                        let input = InputStamp::of(&frame);
                        let mut bundle = OffloadDecode {
                            decoder: self.decoder.take(),
                            pts_to_input: core::mem::take(&mut self.pts_to_input),
                            pack_pool: core::mem::take(&mut self.pack_pool),
                            #[cfg(feature = "ffmpeg-long-tail")]
                            converter: core::mem::take(&mut self.converter),
                            decoded: Vec::new(),
                            result: Ok(0),
                        };
                        bundle = g2g_core::offload::run_blocking(move || {
                            let mut b = bundle;
                            b.result = match b.decoder.as_mut() {
                                Some(decoder) => {
                                    let mut state = DecodeState {
                                        decoder,
                                        pts_to_input: &mut b.pts_to_input,
                                        pack_pool: &mut b.pack_pool,
                                        #[cfg(feature = "ffmpeg-long-tail")]
                                        converter: &mut b.converter,
                                    };
                                    feed_access_unit_into(
                                        &mut state,
                                        &cfg,
                                        packet,
                                        pts_ns,
                                        input,
                                        &mut b.decoded,
                                    )
                                }
                                None => Err(G2gError::NotConfigured),
                            };
                            b
                        })
                        .await;
                        self.decoder = bundle.decoder.take();
                        self.pts_to_input = core::mem::take(&mut bundle.pts_to_input);
                        self.pack_pool = core::mem::take(&mut bundle.pack_pool);
                        #[cfg(feature = "ffmpeg-long-tail")]
                        {
                            self.converter = core::mem::take(&mut bundle.converter);
                        }
                        undecodable = bundle.result?;
                        decoded = bundle.decoded;
                    }
                    #[cfg(not(feature = "offload"))]
                    {
                        let packet = self.access_unit_packet(au, &frame)?;
                        undecodable = self.feed_access_unit(
                            packet,
                            frame.timing.pts_ns,
                            InputStamp::of(&frame),
                            &mut decoded,
                        )?;
                    }
                }
                PipelinePacket::CapsChanged(c) => {
                    // Two callers:
                    //   1) An H.264 input CapsChanged from upstream: record
                    //      it (M16 workaround #3 Phase A validates the
                    //      format; ordering invariant §3 lets us emit our
                    //      own output `CapsChanged` later from decoded-frame
                    //      geometry, not eagerly here).
                    //   2) The runner's transform arm pre-fixed forward
                    //      output caps for a strict-NV12 downstream sink
                    //      (runner.rs:1281). Those carry our output
                    //      `RawVideoFormat` and must be forwarded so the
                    //      sink sees its expected caps before the first
                    //      decoded frame; suppress re-emission from the
                    //      decode loop by recording `last_caps`.
                    match &c {
                        Caps::CompressedVideo { codec, .. } if decodes(*codec) => {
                            self.input_caps = Some(c);
                        }
                        // A pre-fixed output CapsChanged from the runner: accept
                        // any format this decoder can emit. Under `Auto` that is
                        // any of the three chromas it advertised; otherwise the
                        // one configured format.
                        Caps::RawVideo { format, .. }
                            if accepts_output(self.output_format(), *format) =>
                        {
                            // a tagged codec converts to the packed RGB the solve picked, not the one `Auto` picks
                            if self.output_format() == OutputFormat::Auto
                                && matches!(self.codec_kind, Some(VideoCodec::Tagged(_)))
                            {
                                let packed_rgb = match format {
                                    RawVideoFormat::Rgba8 => Some(OutputFormat::Rgba),
                                    RawVideoFormat::Rgb8 => Some(OutputFormat::Rgb),
                                    _ => None,
                                };
                                if packed_rgb.is_some() {
                                    self.requested_output_format = packed_rgb;
                                }
                            }
                            self.push_downstream(out, PipelinePacket::CapsChanged(c.clone()))
                                .await?;
                            self.last_caps = Some(c);
                        }
                        _ => return Err(G2gError::CapsMismatch),
                    }
                }
                PipelinePacket::Flush => {
                    if let Some(d) = self.decoder.as_mut() {
                        d.flush();
                    }
                    self.last_caps = None;
                    let outcome = self.pts_to_input.flush(out).await?;
                    self.act_on_qos(&outcome);
                    return Ok(());
                }
                PipelinePacket::Eos => {
                    undecodable = self.drain_eos(&mut decoded)?;
                }
                PipelinePacket::Segment(seg) => {
                    let outcome = self.pts_to_input.add_segment(seg, out).await?;
                    self.act_on_qos(&outcome);
                }
                gap @ PipelinePacket::Gap { .. } => {
                    let outcome = self.pts_to_input.add_gap(gap, out).await?;
                    self.act_on_qos(&outcome);
                }
                other => {
                    self.push_downstream(out, other).await?;
                    return Ok(());
                }
            }

            if undecodable > 0 {
                g2g_warn!(
                    self,
                    "skipped {undecodable} access unit(s) libavcodec could not decode"
                );
            }
            // `Any` when the stream declared no rate, never a guess.
            let out_framerate = self.input_caps.as_ref().map_or(Rate::Any, Caps::framerate);
            // The bitstream's colour description rides through decode unchanged
            // (Unknown when the input caps carry none, never a guess here).
            let (stream_colorimetry, out_pixel_aspect) = match &self.input_caps {
                Some(Caps::CompressedVideo {
                    codec,
                    colorimetry,
                    pixel_aspect,
                    ..
                }) => (decoded_colorimetry(*codec, *colorimetry), *pixel_aspect),
                _ => (g2g_core::Colorimetry::UNKNOWN, g2g_core::PixelAspect::Any),
            };
            for d in decoded {
                if !d.input.segment_presents(d.pts_ns) {
                    g2g_core::g2g_log!(
                        self,
                        "dropping frame pts {} outside the segment",
                        g2g_core::log::ClockTime(d.pts_ns)
                    );
                    continue;
                }
                let outcome = self
                    .pts_to_input
                    .send_segments_before(&d.input, out)
                    .await?;
                self.act_on_qos(&outcome);
                // `Any` (not `Progressive`) until the latch trips: it equals the
                // runner's pre-fixed output caps, so a progressive stream causes
                // no spurious mid-stream CapsChanged. Interleaved is the one
                // positive signal `deinterlace mode=auto` needs.
                if d.interlaced {
                    self.latched_interlace = if d.top_field_first {
                        Interlace::Interleaved
                    } else {
                        Interlace::InterleavedBottomFieldFirst
                    };
                }
                let interlace = self.latched_interlace;
                // Use the picture's *resolved* format (native chroma under Auto),
                // so the emitted caps match the packed payload.
                let mut out_colorimetry = stream_colorimetry;
                if d.scaled_to_bt601_limited && stream_colorimetry != g2g_core::Colorimetry::UNKNOWN
                {
                    out_colorimetry.range = g2g_core::ColorRange::Limited;
                    out_colorimetry.matrix = g2g_core::MatrixCoefficients::Bt601;
                }
                let new_caps = yuv420_caps(
                    d.format,
                    d.width,
                    d.height,
                    out_framerate.clone(),
                    interlace,
                    out_colorimetry,
                    out_pixel_aspect,
                );
                if self.last_caps.as_ref() != Some(&new_caps) {
                    // M16 workaround #3 Phase A debug assertion: the
                    // decode-time output caps must be consistent with
                    // the declared `DerivedOutput` closure applied to
                    // the most recently recorded input caps. They need
                    // not be equal (decode-time leaves framerate `Any`,
                    // closure may carry a `Fixed`); they must overlap
                    // under `Caps::intersect`. Disagreement here means
                    // the closure is buggy or the upstream caps are
                    // stale.
                    #[cfg(debug_assertions)]
                    if let Some(input) = self.input_caps.as_ref() {
                        // Skip on a mid-stream geometry change: a resolution change
                        // decodes a picture that legitimately differs from the
                        // recorded input caps (emitted afresh as new caps above).
                        // This guard validates the output-*format* closure, so run
                        // it only while the decoded geometry still matches.
                        let geometry_matches = matches!(
                            input,
                            Caps::CompressedVideo { width, height, .. }
                                if *width == Dim::Fixed(d.width) && *height == Dim::Fixed(d.height)
                        );
                        if geometry_matches {
                            // without a parser upstream the caps do not have the matrix the bitstream has
                            let mut input = input.clone();
                            if let Caps::CompressedVideo { colorimetry, .. } = &mut input {
                                if d.scaled_to_bt601_limited {
                                    *colorimetry = out_colorimetry;
                                }
                                if d.format.packed_rgb().is_some()
                                    && colorimetry.matrix == g2g_core::MatrixCoefficients::Unknown
                                {
                                    colorimetry.matrix = g2g_core::MatrixCoefficients::Identity;
                                }
                            }
                            let expected = derive_output_caps(&input, self.output_format());
                            debug_assert!(
                                !expected
                                    .intersect(&CapsSet::one(new_caps.clone()))
                                    .is_empty(),
                                "ffmpegdec decode-time output {new_caps:?} inconsistent with derive_output_caps({input:?}) = {expected:?}"
                            );
                        }
                    }
                    self.push_downstream(out, PipelinePacket::CapsChanged(new_caps.clone()))
                        .await?;
                    self.last_caps = Some(new_caps.clone());
                }
                let domain = match d.payload {
                    DecodedPayload::System(packed) => {
                        MemoryDomain::System(packed.into_system_slice())
                    }
                    DecodedPayload::Cuda(buf) => MemoryDomain::Cuda(buf),
                };
                let frame = Frame {
                    domain,
                    timing: FrameTiming {
                        pts_ns: d.pts_ns,
                        dts_ns: d.pts_ns,
                        duration_ns: 0,
                        capture_ns: d.pts_ns,
                        arrival_ns: d.input.arrival_ns,
                        keyframe: true, // raw decoded frames are each independently presentable
                        ..FrameTiming::default()
                    },
                    sequence: self.emitted,
                    meta: d.input.meta,
                };
                self.emitted += 1;
                // M997: with `qos` on the runner leaves the report here instead
                // of relaying it upstream, so this is where it is acted on: the
                // next access units decode without their non-reference pictures
                // until the sink has caught up.
                self.push_downstream(out, PipelinePacket::DataFrame(frame))
                    .await?;
            }
            if ends_stream {
                self.pts_to_input.send_all_segments(out).await?;
            }
            Ok(())
        })
    }
}

/// Single source of truth for the decoder's output-side caps derivation.
/// Called by the `DerivedOutput` constraint closure (startup negotiation)
/// and the workaround-#3 Phase A debug assertion (mid-stream consistency
/// check between recorded input caps and decode-time output geometry).
///
/// Non-H.264 input yields an empty `CapsSet`: the solver treats that as a
/// negotiation failure; the runtime mid-stream check refuses
/// `CapsMismatch` before it ever reaches here.
/// The compressed codecs this element can open via libavcodec.
const SUPPORTED_CODECS: [VideoCodec; 25] = [
    VideoCodec::H264,
    VideoCodec::H265,
    // libavcodec decodes VVC natively since FFmpeg 7.0
    VideoCodec::H266,
    VideoCodec::Vp8,
    VideoCodec::Vp9,
    VideoCodec::Av1,
    VideoCodec::Mpeg4Part2,
    // MPEG-1 and MPEG-2 video both, the DVD / VCD / broadcast codec.
    VideoCodec::Mpeg2,
    // The legacy Flash codecs an FLV carries (M831), decoded in software.
    VideoCodec::SorensonH263,
    VideoCodec::Vp6 { alpha: false },
    VideoCodec::Vp6 { alpha: true },
    VideoCodec::Vp6Plain,
    VideoCodec::Theora,
    VideoCodec::DnxHd,
    VideoCodec::Jpeg2000,
    VideoCodec::Dpx,
    VideoCodec::Tiff,
    VideoCodec::Exr,
    VideoCodec::Bmp,
    VideoCodec::ProRes {
        variant: ProResVariant::Proxy,
    },
    VideoCodec::ProRes {
        variant: ProResVariant::Lt,
    },
    VideoCodec::ProRes {
        variant: ProResVariant::Standard,
    },
    VideoCodec::ProRes {
        variant: ProResVariant::Hq,
    },
    VideoCodec::ProRes {
        variant: ProResVariant::FourFourFourFour,
    },
    VideoCodec::ProRes {
        variant: ProResVariant::FourFourFourFourXq,
    },
];

/// `FfmpegVideoDec`'s settable properties: the VAAPI render node (for the
/// `Backend::Vaapi` / `ffmpegvaapidec` path), the CUDA ordinal (for
/// `Backend::NvdecCuda`) and the decoded output layout, so a `gst-launch` line
/// can pin the GPU and pick I420 / NV12 without the builder.
static FFMPEGDEC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "device",
        PropKind::Str,
        "VAAPI render node, e.g. /dev/dri/renderD128 (Backend::Vaapi only; empty = libva default)",
    ),
    PropertySpec::new(
        "output-format",
        PropKind::Str,
        "decoded pixel layout; auto matches the source chroma and depth",
    )
    .with_enum_values(
        "i420 | nv12 | i422 | i444 | auto | i420p10 | i420_10le | i420p12 | i420_12le | \
         i422p10 | i422_10le | i422p12 | i422_12le | i444p10 | y444_10le | i444p12 | \
         y444_12le | p010 | p010_10le | a420 | a444p12 | a444_12le | rgba | rgb",
    )
    .with_default("i420"),
    PropertySpec::new(
        "backend",
        PropKind::Str,
        "decode backend; resets cuvid-surfaces / low-delay to its defaults, so set it first",
    )
    .with_enum_values("software | nvdec-cuvid | cuvid | h264_cuvid | nvdec-cuda | cuda | vaapi")
    .with_default("software"),
    crate::cudadeviceid::CUDA_DEVICE_ID_PROP,
    PropertySpec::new(
        "cuvid-surfaces",
        PropKind::Uint,
        "h264_cuvid surfaces AVOption; more = throughput, fewer = latency (0 = cuvid default)",
    )
    .with_default("0")
    .with_range("0", "64"),
    PropertySpec::new(
        "low-delay",
        PropKind::Bool,
        "set AV_CODEC_FLAG_LOW_DELAY (release each picture as soon as decoded)",
    )
    .with_default("false"),
    PropertySpec::new(
        "max-threads",
        PropKind::Uint,
        "worker threads the software decoder may spawn (0 = one per core, libavcodec's choice)",
    )
    .with_default("0")
    .with_range("0", "256"),
    PropertySpec::new(
        "thread-type",
        PropKind::Str,
        "threading method: auto (slice off a live source, frame otherwise) | frame (fastest, \
         holds max-threads-1 pictures) | slice (holds none)",
    )
    .with_enum_values("auto | frame | slice")
    .with_default("auto"),
    PropertySpec::new(
        "lowres",
        PropKind::Str,
        "decode at a fraction of the picture size, only where the decoder implements it",
    )
    .with_enum_values("full | 1/2-size | 1/4-size")
    .with_default("full"),
    PropertySpec::new(
        "qos",
        PropKind::Bool,
        "act on downstream QoS reports by skipping non-reference pictures",
    )
    .with_default("false"),
    PropertySpec::new(
        "max-skip-frames",
        PropKind::Uint,
        "most non-reference pictures one QoS report can skip",
    )
    .with_default("30"),
];

// Hands a not yet opened codec context its extradata. libavcodec owns the buffer
// (frees it on close) and requires `AV_INPUT_BUFFER_PADDING_SIZE` trailing zero bytes.
pub(crate) fn set_extradata(
    context: &mut codec::Context,
    extradata: &[u8],
) -> Result<(), G2gError> {
    let size = i32::try_from(extradata.len()).map_err(|_| G2gError::CapsMismatch)?;
    // SAFETY: the context is not yet opened. `av_mallocz` returns a zeroed
    // buffer, so the padding is already zero. `extradata` is copied into it and
    // the context takes ownership through its `extradata` / `extradata_size`.
    unsafe {
        let total = extradata.len() + ffmpeg::ffi::AV_INPUT_BUFFER_PADDING_SIZE as usize;
        let buf = ffmpeg::ffi::av_mallocz(total) as *mut u8;
        if buf.is_null() {
            return Err(G2gError::Hardware(HardwareError::Other));
        }
        core::ptr::copy_nonoverlapping(extradata.as_ptr(), buf, extradata.len());
        let raw = context.as_mut_ptr();
        (*raw).extradata = buf;
        (*raw).extradata_size = size;
    }
    Ok(())
}

// What the decoder opens as: a typed codec, or the codec a container tag names
// with the context fields its header sets.
#[derive(Debug, Clone, Copy)]
enum DecoderCodec {
    Typed(VideoCodec),
    #[cfg(feature = "ffmpeg-long-tail")]
    Tagged(Id, crate::ffmpegtagged::VideoContextFields),
}

// a codec this element opens: a typed one, or with ffmpeg-long-tail one libavformat's tag tables name
#[derive(Debug)]
pub(crate) struct AvBufferRef(core::ptr::NonNull<ffmpeg::ffi::AVBufferRef>);

impl AvBufferRef {
    // takes over a reference returned by a libav allocator, null meaning it failed
    pub(crate) fn from_raw(reference: *mut ffmpeg::ffi::AVBufferRef) -> Result<Self, G2gError> {
        core::ptr::NonNull::new(reference)
            .map(Self)
            .ok_or(G2gError::Hardware(HardwareError::Other))
    }

    pub(crate) fn as_ptr(&self) -> *mut ffmpeg::ffi::AVBufferRef {
        self.0.as_ptr()
    }

    // for a libav field such as `hw_device_ctx`, which unrefs what it holds
    pub(crate) fn new_reference(&self) -> Result<*mut ffmpeg::ffi::AVBufferRef, G2gError> {
        // SAFETY: `self.0` is a live reference until drop.
        let reference = unsafe { ffmpeg::ffi::av_buffer_ref(self.0.as_ptr()) };
        if reference.is_null() {
            return Err(G2gError::Hardware(HardwareError::Other));
        }
        Ok(reference)
    }
}

impl Drop for AvBufferRef {
    fn drop(&mut self) {
        let mut reference = self.0.as_ptr();
        // SAFETY: this struct holds exactly one reference and releases it once.
        unsafe { ffmpeg::ffi::av_buffer_unref(&mut reference) };
    }
}

// a `None` device lets libav pick the default
pub(crate) fn open_hw_device(
    device_type: ffmpeg::ffi::AVHWDeviceType,
    device: Option<&str>,
) -> Result<AvBufferRef, G2gError> {
    let device = device
        .map(alloc::ffi::CString::new)
        .transpose()
        .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
    let device_name = device
        .as_ref()
        .map_or(core::ptr::null(), |name| name.as_ptr());
    let mut reference: *mut ffmpeg::ffi::AVBufferRef = core::ptr::null_mut();
    // SAFETY: `device_name` is null or points into `device`, which outlives the
    // call, and `reference` is a valid out-pointer.
    let ret = unsafe {
        ffmpeg::ffi::av_hwdevice_ctx_create(
            &mut reference,
            device_type,
            device_name,
            core::ptr::null_mut(),
            0,
        )
    };
    if ret < 0 {
        return Err(G2gError::Hardware(HardwareError::Other));
    }
    AvBufferRef::from_raw(reference)
}

fn decodes(codec: VideoCodec) -> bool {
    match codec {
        #[cfg(feature = "ffmpeg-long-tail")]
        VideoCodec::Tagged(tag) => crate::ffmpegtagged::video_codec_id(tag).is_some(),
        typed => SUPPORTED_CODECS.contains(&typed),
    }
}

/// The libavcodec `AVCodecID` for a g2g codec (generic + CUDA-hwaccel path).
const THEORA_HEADERS: usize = 3;

/// Build libavcodec `extradata` from an access unit's Annex-B parameter sets
/// (H.264 SPS+PPS, H.265 VPS+SPS+PPS, H.266 SPS+PPS), each prefixed with a 4-byte start code so
/// libavcodec parses them at open. `None` for codecs with no in-band parameter
/// sets (VP8/VP9/AV1) or a unit missing a complete set: the decoder then opens
/// without extradata (the prior behavior).
fn annexb_extradata(codec: VideoCodec, au: &[u8]) -> Option<Vec<u8>> {
    if !matches!(
        codec,
        VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H266
    ) {
        return None;
    }
    let nalus = crate::annexb::split_annexb(au);
    let sets = crate::annexb::parameter_sets(codec, &nalus).ok()?;
    let mut out = Vec::new();
    for ns in sets {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(ns);
    }
    Some(out)
}

// FLV leads each VP6 unit with one byte of width and height adjustment, which
// libavcodec reads from extradata rather than from the packet.
fn vp6_dimension_byte_len(codec: VideoCodec) -> usize {
    match codec {
        VideoCodec::Vp6 { .. } => 1,
        _ => 0,
    }
}

fn av1_decoder_runs_in_software(decoder_name: &str) -> bool {
    // libavcodec's decoder named av1 only drives a hardware accelerator, libdav1d and libaom are software
    decoder_name != "av1"
}

pub(crate) fn libavcodec_decodes_in_software(input: &Caps) -> bool {
    if !matches!(
        input,
        Caps::CompressedVideo {
            codec: VideoCodec::Av1,
            ..
        }
    ) {
        return true;
    }
    codec::decoder::find(codec_id(VideoCodec::Av1))
        .is_some_and(|decoder| av1_decoder_runs_in_software(decoder.name()))
}

#[cfg(target_os = "linux")]
pub(crate) fn libavcodec_has_vaapi(_input: &Caps) -> bool {
    use ffmpeg::ffi::AVHWDeviceType::{AV_HWDEVICE_TYPE_NONE, AV_HWDEVICE_TYPE_VAAPI};
    let mut device_type = AV_HWDEVICE_TYPE_NONE;
    loop {
        // av_hwdevice_find_type_by_name finds vaapi even in builds without VA-API, this list has only the built types
        // SAFETY: the call only reads libavutil's static table and takes the previous type by value.
        device_type = unsafe { ffmpeg::ffi::av_hwdevice_iterate_types(device_type) };
        if device_type == AV_HWDEVICE_TYPE_NONE {
            return false;
        }
        if device_type == AV_HWDEVICE_TYPE_VAAPI {
            return true;
        }
    }
}

fn codec_id(codec: VideoCodec) -> Id {
    match codec {
        VideoCodec::H264 => Id::H264,
        VideoCodec::H265 => Id::HEVC,
        VideoCodec::H266 => Id::VVC,
        VideoCodec::Vp8 => Id::VP8,
        VideoCodec::Vp9 => Id::VP9,
        VideoCodec::Av1 => Id::AV1,
        VideoCodec::Mjpeg => Id::MJPEG,
        VideoCodec::Mpeg4Part2 => Id::MPEG4,
        // The MPEG2VIDEO decoder plays MPEG-1 video too, which is why the two
        // share one `VideoCodec`.
        VideoCodec::Mpeg2 => Id::MPEG2VIDEO,
        // Sorenson Spark is libavcodec's `flv1`, and VP6 its Flash variants.
        VideoCodec::SorensonH263 => Id::FLV1,
        VideoCodec::Vp6 { alpha: false } => Id::VP6F,
        VideoCodec::Vp6 { alpha: true } => Id::VP6A,
        VideoCodec::Vp6Plain => Id::VP6,
        VideoCodec::Theora => Id::THEORA,
        VideoCodec::ProRes { .. } => Id::PRORES,
        VideoCodec::DnxHd => Id::DNXHD,
        VideoCodec::Jpeg2000 => Id::JPEG2000,
        VideoCodec::Dpx => Id::DPX,
        VideoCodec::Tiff => Id::TIFF,
        VideoCodec::Exr => Id::EXR,
        VideoCodec::Bmp => Id::BMP,
        _ => unreachable!("ffmpegdec negotiates only known VideoCodec variants"),
    }
}

/// The standalone `*_cuvid` decoder name for a codec (NvdecCuvid backend).
fn cuvid_name(codec: VideoCodec) -> Option<&'static str> {
    match codec {
        VideoCodec::H264 => Some("h264_cuvid"),
        VideoCodec::H265 => Some("hevc_cuvid"),
        VideoCodec::Vp8 => Some("vp8_cuvid"),
        VideoCodec::Vp9 => Some("vp9_cuvid"),
        VideoCodec::Av1 => Some("av1_cuvid"),
        VideoCodec::Mjpeg => Some("mjpeg_cuvid"),
        VideoCodec::Mpeg2 => Some("mpeg2_cuvid"),
        _ => None,
    }
}

// JFIF fixes the matrix of a JPEG, whatever the container of a motion JPEG track states
fn decoded_colorimetry(codec: VideoCodec, stated: g2g_core::Colorimetry) -> g2g_core::Colorimetry {
    if codec != VideoCodec::Mjpeg || stated.matrix == g2g_core::MatrixCoefficients::Unknown {
        return stated;
    }
    g2g_core::Colorimetry {
        matrix: g2g_core::MatrixCoefficients::Bt601,
        ..stated
    }
}

fn derive_output_caps(input: &Caps, out: OutputFormat) -> CapsSet {
    match input {
        Caps::CompressedVideo {
            codec,
            width,
            height,
            framerate,
            colorimetry,
            pixel_aspect,
            alignment: _,
        } if decodes(*codec) => {
            let mk = |f: RawVideoFormat| Caps::RawVideo {
                format: f,
                width: width.clone(),
                height: height.clone(),
                framerate: framerate.clone(),
                interlace: g2g_core::Interlace::Any,
                // Decode does not change how the samples map to colour, so the
                // bitstream's colorimetry rides through onto the raw output.
                colorimetry: decoded_colorimetry(*codec, *colorimetry),
                pixel_aspect: *pixel_aspect,
            };
            match out {
                // Auto emits whichever chroma / depth the stream carries;
                // advertise every preserve format so a flexible downstream links,
                // then the decoder fixes the concrete one via its own
                // `CapsChanged` after decode.
                OutputFormat::Auto => {
                    let mut formats = alloc::vec![
                        mk(RawVideoFormat::I420),
                        mk(RawVideoFormat::I422),
                        mk(RawVideoFormat::I444),
                        mk(RawVideoFormat::I420p10),
                        mk(RawVideoFormat::I420p12),
                        mk(RawVideoFormat::I422p10),
                        mk(RawVideoFormat::I422p12),
                        mk(RawVideoFormat::I444p10),
                        mk(RawVideoFormat::I444p12),
                        // A hardware 10-bit frame arrives semi-planar, so `Auto`
                        // resolves it to P010 (the Vaapi backend's 10-bit output).
                        mk(RawVideoFormat::P010),
                        mk(RawVideoFormat::A420),
                        mk(RawVideoFormat::A444p12),
                    ];
                    // jpeg 2000, still image and tagged codecs' RGB and palettized pictures convert to packed RGB,
                    // h264, h265, vp9 and av1 code GBR planes under the identity matrix
                    let codes_rgb = colorimetry.matrix == g2g_core::MatrixCoefficients::Identity;
                    if codes_rgb
                        || matches!(
                            codec,
                            VideoCodec::Tagged(_)
                                | VideoCodec::Jpeg2000
                                | VideoCodec::Dpx
                                | VideoCodec::Tiff
                                | VideoCodec::Exr
                                | VideoCodec::Bmp
                        )
                    {
                        formats.extend([mk(RawVideoFormat::Rgba8), mk(RawVideoFormat::Rgb8)]);
                    }
                    CapsSet::from_alternatives(formats)
                }
                other => CapsSet::one(mk(other.raw_format())),
            }
        }
        _ => CapsSet::from_alternatives(alloc::vec::Vec::new()),
    }
}

fn yuv420_caps(
    format: OutputFormat,
    w: u32,
    h: u32,
    framerate: Rate,
    interlace: Interlace,
    colorimetry: g2g_core::Colorimetry,
    pixel_aspect: g2g_core::PixelAspect,
) -> Caps {
    Caps::RawVideo {
        format: format.raw_format(),
        width: Dim::Fixed(w),
        height: Dim::Fixed(h),
        framerate,
        interlace,
        colorimetry,
        pixel_aspect,
    }
}

/// Copy 8-bit 4:2:0 YUV pixels out of a libavcodec frame into a packed
/// `width * height * 3 / 2` buffer in either I420 or NV12 layout.
///
/// - **I420**: Y (w*h), then U (cw*ch), then V (cw*ch).
/// - **NV12**: Y (w*h), then interleaved UV pairs (2*cw*ch).
///
/// where `cw = ceil(w/2)` and `ch = ceil(h/2)`. Source plane pitches may
/// exceed the visible width due to libavcodec's alignment, so rows are
/// copied individually.
///
/// Three 8-bit source layouts are accepted here: planar `YUV420P` (the software
/// decoder's native output), semi-planar `NV12` (h264_cuvid's native output),
/// and planar `YUV444P` (High 4:4:4 profile), whose full-resolution chroma is
/// box-averaged down to 4:2:0 (lossy). High-bit-depth planar sources are handled
/// first by the preserve path above (lossless 2-byte copy). Any other format is
/// rejected loud — those streams need a `ColorConvert` element upstream.
/// Chroma subsampling `(x, y)` of a high-bit-depth (10-/12-bit LE) planar source
/// pixel format, or `None` for anything else (8-bit, semi-planar, packed).
fn high_depth_source_shift(px: Pixel) -> Option<(u32, u32)> {
    match px {
        Pixel::YUV420P10LE | Pixel::YUV420P12LE => Some((1, 1)),
        Pixel::YUV422P10LE | Pixel::YUV422P12LE => Some((1, 0)),
        Pixel::YUV444P10LE | Pixel::YUV444P12LE | Pixel::YUVA444P12LE => Some((0, 0)),
        _ => None,
    }
}

/// Buffers in the decoder's pack pool: the frames downstream can hold in flight
/// plus the one being written. Undersizing costs a recycle, never correctness.
const PACK_POOL_BUFFERS: usize = 8;

/// The decoder's recycled destinations for packed pictures. Sized at the first
/// packed frame and rebuilt when the packed size changes (a mid-stream
/// resolution or format change); buffers outstanding at that point return to the
/// pool they came from and are freed with it.
#[derive(Debug, Default)]
struct PackPool {
    pool: Option<BufferPool<Box<[u8]>>>,
    buffer_bytes: usize,
}

impl PackPool {
    /// A destination of exactly `bytes`: a recycled buffer whose pages are
    /// already faulted in, or a fresh zeroed allocation when the pool is
    /// exhausted. Never blocks: downstream elements (gopreverse, a compositor)
    /// legitimately hold more frames than the pool has buffers.
    fn acquire(&mut self, bytes: usize) -> PackedBuffer {
        if self.pool.is_none() || self.buffer_bytes != bytes {
            self.pool = Some(BufferPool::new_byte_pool(PACK_POOL_BUFFERS, bytes));
            self.buffer_bytes = bytes;
        }
        match self.pool.as_ref().and_then(|p| p.try_acquire()) {
            Some(buffer) => PackedBuffer::Pooled { buffer, len: bytes },
            None => PackedBuffer::Owned(alloc::vec![0u8; bytes].into_boxed_slice()),
        }
    }
}

/// One packed picture's bytes.
#[derive(Debug)]
enum PackedBuffer {
    Pooled {
        buffer: PooledBuffer<Box<[u8]>>,
        len: usize,
    },
    Owned(Box<[u8]>),
}

impl PackedBuffer {
    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Pooled { buffer, len } => &mut buffer.as_mut()[..*len],
            Self::Owned(bytes) => bytes,
        }
    }

    fn into_system_slice(self) -> SystemSlice {
        match self {
            Self::Pooled { buffer, len } => SystemSlice::from_pool(buffer, len),
            Self::Owned(bytes) => SystemSlice::from_boxed(bytes),
        }
    }
}

impl core::ops::Deref for PackedBuffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Pooled { buffer, len } => &buffer.as_ref()[..*len],
            Self::Owned(bytes) => bytes,
        }
    }
}

/// Take a `total`-byte destination and fill it. `write` covers every byte, so a
/// recycled buffer never shows a previous picture's samples.
fn pack_into(pool: &mut PackPool, total: usize, write: impl FnOnce(&mut [u8])) -> PackedBuffer {
    let mut buffer = pool.acquire(total);
    write(buffer.as_mut_slice());
    buffer
}

/// Pack a high-bit-depth planar frame (Y, then U, then V) into a tightly-packed
/// buffer of LE 2-byte samples, honouring libavcodec's per-plane row stride.
fn pack_planar_16(dst: &mut [u8], frame: &FfVideo, (sx, sy): (u32, u32)) {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    let cw = w.div_ceil(1 << sx);
    let ch = h.div_ceil(1 << sy);
    let y_bytes = w * h * 2;
    let c_bytes = cw * ch * 2;
    debug_assert_eq!(dst.len(), y_bytes + 2 * c_bytes);
    let (y_dst, chroma_dst) = dst.split_at_mut(y_bytes);
    let (u_dst, v_dst) = chroma_dst.split_at_mut(c_bytes);
    copy_plane_rows(y_dst, frame.data(0), frame.stride(0), w * 2, h);
    copy_plane_rows(u_dst, frame.data(1), frame.stride(1), cw * 2, ch);
    copy_plane_rows(v_dst, frame.data(2), frame.stride(2), cw * 2, ch);
}

/// A planar 10-bit LE sample (value in the low bits) as a P010 word: the value
/// moved into the top 10 bits. The mask keeps a source word with junk above bit 9
/// from bleeding into the neighbouring sample's bits.
fn msb_align(sample: &[u8]) -> u16 {
    (u16::from_le_bytes([sample[0], sample[1]]) & 0x03ff) << 6
}

/// Pack a planar 10-bit 4:2:0 frame into P010: Y as 16-bit MSB-aligned words,
/// then U/V interleaved the same way. Honours libavcodec's per-plane row stride.
fn pack_p010_from_planar10(dst: &mut [u8], frame: &FfVideo) {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let y_bytes = w * h * 2;
    debug_assert_eq!(dst.len(), y_bytes + cw * ch * 4);
    let (y_dst, uv_dst) = dst.split_at_mut(y_bytes);
    let y_src = frame.data(0);
    let y_pitch = frame.stride(0);
    for row in 0..h {
        for col in 0..w {
            let s = row * y_pitch + col * 2;
            let d = (row * w + col) * 2;
            y_dst[d..d + 2].copy_from_slice(&msb_align(&y_src[s..]).to_le_bytes());
        }
    }
    let u_src = frame.data(1);
    let u_pitch = frame.stride(1);
    let v_src = frame.data(2);
    let v_pitch = frame.stride(2);
    for row in 0..ch {
        for col in 0..cw {
            let d = (row * cw + col) * 4;
            uv_dst[d..d + 2]
                .copy_from_slice(&msb_align(&u_src[row * u_pitch + col * 2..]).to_le_bytes());
            uv_dst[d + 2..d + 4]
                .copy_from_slice(&msb_align(&v_src[row * v_pitch + col * 2..]).to_le_bytes());
        }
    }
}

/// Pack a `P010LE` source frame (hardware download) into a tightly-packed P010
/// buffer: the layout already matches, so both planes are byte copies.
fn pack_p010_verbatim(dst: &mut [u8], frame: &FfVideo) {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let y_bytes = w * h * 2;
    debug_assert_eq!(dst.len(), y_bytes + cw * ch * 4);
    let (y_dst, uv_dst) = dst.split_at_mut(y_bytes);
    copy_plane_rows(y_dst, frame.data(0), frame.stride(0), w * 2, h);
    copy_plane_rows(uv_dst, frame.data(1), frame.stride(1), cw * 4, ch);
}

/// Unpack a `P010LE` source frame into planar 10-bit (`I420p10`): each word's
/// value shifted back into the low bits, the interleaved chroma split into U then
/// V planes.
fn unpack_p010_to_planar10(dst: &mut [u8], frame: &FfVideo) {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let y_bytes = w * h * 2;
    let c_bytes = cw * ch * 2;
    debug_assert_eq!(dst.len(), y_bytes + 2 * c_bytes);
    let low = |b: &[u8]| (u16::from_le_bytes([b[0], b[1]]) >> 6).to_le_bytes();
    let (y_dst, chroma_dst) = dst.split_at_mut(y_bytes);
    let y_src = frame.data(0);
    let y_pitch = frame.stride(0);
    for row in 0..h {
        for col in 0..w {
            let d = (row * w + col) * 2;
            y_dst[d..d + 2].copy_from_slice(&low(&y_src[row * y_pitch + col * 2..]));
        }
    }
    let uv_src = frame.data(1);
    let uv_pitch = frame.stride(1);
    let (u_dst, v_dst) = chroma_dst.split_at_mut(c_bytes);
    // The U word of each source pair, then the V word, into their own planes.
    for (word_in_pair, plane_dst) in [(0usize, u_dst), (2usize, v_dst)] {
        for row in 0..ch {
            for col in 0..cw {
                let s = row * uv_pitch + col * 4 + word_in_pair;
                let d = (row * cw + col) * 2;
                plane_dst[d..d + 2].copy_from_slice(&low(&uv_src[s..]));
            }
        }
    }
}

/// Write `rows` rows of `row_bytes` bytes from a strided source plane into `dst`,
/// packing the rows contiguously. Sample bytes are copied verbatim, so a 16-bit
/// destination keeps the source's little-endian layout.
pub(crate) fn copy_plane_rows(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    row_bytes: usize,
    rows: usize,
) {
    debug_assert_eq!(dst.len(), row_bytes * rows);
    for row in 0..rows {
        let s = row * stride;
        dst[row * row_bytes..(row + 1) * row_bytes].copy_from_slice(&src[s..s + row_bytes]);
    }
}

fn copy_yuv(
    frame: &FfVideo,
    format: OutputFormat,
    pool: &mut PackPool,
) -> Result<PackedBuffer, G2gError> {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    if let Some((pixel, pixel_bytes)) = format.packed_rgb() {
        if frame.format() != pixel {
            return Err(G2gError::CapsMismatch);
        }
        let row_bytes = w * pixel_bytes;
        return Ok(pack_into(pool, row_bytes * h, |dst| {
            copy_plane_rows(dst, frame.data(0), frame.stride(0), row_bytes, h)
        }));
    }
    // Semi-planar 10-bit output: from a planar 10-bit software decode (interleave
    // the chroma, shift each sample into the word's top bits) or verbatim from a
    // hardware `P010LE` frame, which is already in this layout. Any other source
    // depth / chroma would need a real conversion: reject loud.
    if format == OutputFormat::P010 {
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let total = w * h * 2 + cw * ch * 4;
        return match frame.format() {
            Pixel::YUV420P10LE => {
                if frame.planes() < 3 {
                    return Err(G2gError::Hardware(HardwareError::Other));
                }
                Ok(pack_into(pool, total, |dst| {
                    pack_p010_from_planar10(dst, frame)
                }))
            }
            Pixel::P010LE => {
                if frame.planes() < 2 {
                    return Err(G2gError::Hardware(HardwareError::Other));
                }
                Ok(pack_into(pool, total, |dst| pack_p010_verbatim(dst, frame)))
            }
            _ => Err(G2gError::CapsMismatch),
        };
    }
    // A hardware `P010LE` source feeding the planar 10-bit output: de-interleave
    // the chroma and shift each sample back into the word's low bits.
    if frame.format() == Pixel::P010LE {
        if format != OutputFormat::I420p10 {
            return Err(G2gError::CapsMismatch);
        }
        if frame.planes() < 2 {
            return Err(G2gError::Hardware(HardwareError::Other));
        }
        let total = w * h * 2 + 2 * w.div_ceil(2) * h.div_ceil(2) * 2;
        return Ok(pack_into(pool, total, |dst| {
            unpack_p010_to_planar10(dst, frame)
        }));
    }
    // High-bit-depth planar source (10/12-bit): a lossless 2-byte-per-sample
    // plane copy that preserves depth and chroma. The resolved output must match
    // the source chroma at 2 bytes/sample (Auto guarantees it); the plane bytes
    // are copied verbatim, so 10- vs 12-bit only differs in the emitted caps
    // label, not the packing.
    if let Some((sx, sy)) = high_depth_source_shift(frame.format()) {
        // an alpha source feeding a format without alpha drops its fourth plane
        let copies_alpha = format.raw_format().alpha_plane().is_some();
        let source_alpha = frame.format() == Pixel::YUVA444P12LE;
        if format.bytes_per_sample() != 2
            || format.chroma_shift() != (sx, sy)
            || (copies_alpha && !source_alpha)
        {
            return Err(G2gError::CapsMismatch);
        }
        let planes = if copies_alpha { 4 } else { 3 };
        if frame.planes() < planes {
            return Err(G2gError::Hardware(HardwareError::Other));
        }
        let colour_bytes = w * h * 2 + 2 * w.div_ceil(1 << sx) * h.div_ceil(1 << sy) * 2;
        let alpha_bytes = if copies_alpha { w * h * 2 } else { 0 };
        return Ok(pack_into(pool, colour_bytes + alpha_bytes, |dst| {
            let (colour, alpha) = dst.split_at_mut(colour_bytes);
            pack_planar_16(colour, frame, (sx, sy));
            if copies_alpha {
                copy_plane_rows(alpha, frame.data(3), frame.stride(3), w * 2, h);
            }
        }));
    }
    let src = match frame.format() {
        // YUVJ*P is the JPEG (full) range sibling; same plane layout, so accept
        // it (range fidelity is preserved in the pixel values).
        // YUVA420P's alpha is a fourth plane after the three read here.
        Pixel::YUV420P | Pixel::YUVJ420P | Pixel::YUVA420P => SourceLayout::Planar420,
        Pixel::NV12 => SourceLayout::SemiPlanar420,
        Pixel::YUV422P | Pixel::YUVJ422P => SourceLayout::Planar422,
        Pixel::YUV444P | Pixel::YUVJ444P => SourceLayout::Planar444,
        _ => return Err(G2gError::CapsMismatch),
    };
    let copies_alpha = format.raw_format().alpha_plane().is_some();
    if copies_alpha && frame.format() != Pixel::YUVA420P {
        return Err(G2gError::CapsMismatch);
    }
    let required_planes = match (src, copies_alpha) {
        (SourceLayout::SemiPlanar420, _) => 2,
        (_, false) => 3,
        (_, true) => 4,
    };
    if frame.planes() < required_planes {
        return Err(G2gError::Hardware(HardwareError::Other));
    }
    // Output chroma dims from the requested format's subsampling.
    let (osx, osy) = format.chroma_shift();
    let cw = w.div_ceil(1 << osx);
    let ch = h.div_ceil(1 << osy);
    let y_size = w * h;
    let c_size = cw * ch;
    let alpha_size = if copies_alpha { y_size } else { 0 };
    let total = y_size + 2 * c_size + alpha_size;

    // Resolved before the destination is taken, so an unsupported pairing is
    // rejected rather than leaving a half-written buffer. A mismatch we do not
    // resample (e.g. requesting I444 from a 4:2:0 source would upsample chroma,
    // or NV12 from a 4:2:2 source) is loud rather than a wrong-chroma buffer.
    // Put a `ColorConvert` upstream for a genuine chroma conversion.
    let chroma = match (src, format) {
        // --- Matching subsampling: a plane copy (I420 from 4:2:0, I422 from
        // 4:2:2, I444 from 4:4:4) ---
        (SourceLayout::Planar420, OutputFormat::I420 | OutputFormat::A420)
        | (SourceLayout::Planar422, OutputFormat::I422)
        | (SourceLayout::Planar444, OutputFormat::I444) => ChromaPack::PlanarCopy,
        (SourceLayout::Planar420, OutputFormat::Nv12) => ChromaPack::PlanarToInterleaved,
        (SourceLayout::SemiPlanar420, OutputFormat::Nv12) => ChromaPack::InterleavedCopy,
        (SourceLayout::SemiPlanar420, OutputFormat::I420) => ChromaPack::InterleavedToPlanar,
        // 4:4:4 downsampled to 4:2:0 (lossy) for an I420 / NV12 consumer.
        (SourceLayout::Planar444, OutputFormat::I420) => ChromaPack::DownsampledToPlanar,
        (SourceLayout::Planar444, OutputFormat::Nv12) => ChromaPack::DownsampledToInterleaved,
        _ => return Err(G2gError::CapsMismatch),
    };

    Ok(pack_into(pool, total, |dst| {
        let (y_dst, rest) = dst.split_at_mut(y_size);
        let (chroma_dst, alpha_dst) = rest.split_at_mut(2 * c_size);
        // Y plane (full resolution), honouring source pitch.
        copy_plane_rows(y_dst, frame.data(0), frame.stride(0), w, h);
        write_chroma(chroma_dst, chroma, frame, cw, ch);
        if copies_alpha {
            copy_plane_rows(alpha_dst, frame.data(3), frame.stride(3), w, h);
        }
    }))
}

/// How an 8-bit source's chroma becomes the output's chroma plane(s).
#[derive(Clone, Copy)]
enum ChromaPack {
    /// Source and output subsampling match: a lossless U then V plane copy.
    PlanarCopy,
    /// Planar U/V interleaved into an NV12 chroma plane.
    PlanarToInterleaved,
    /// An NV12 source's chroma plane copied verbatim.
    InterleavedCopy,
    /// An NV12 source's chroma split into separate U and V planes.
    InterleavedToPlanar,
    /// 4:4:4 chroma box-averaged to 4:2:0, as U then V planes.
    DownsampledToPlanar,
    /// 4:4:4 chroma box-averaged to 4:2:0, interleaved.
    DownsampledToInterleaved,
}

/// Write the output's `cw`x`ch` chroma, honouring source pitch. `dst` is the
/// packed buffer past the Y plane, and every byte of it is written.
fn write_chroma(dst: &mut [u8], pack: ChromaPack, frame: &FfVideo, cw: usize, ch: usize) {
    let c_size = cw * ch;
    debug_assert_eq!(dst.len(), 2 * c_size);
    match pack {
        ChromaPack::PlanarCopy => {
            let (u_dst, v_dst) = dst.split_at_mut(c_size);
            for (plane, plane_dst) in [(1usize, u_dst), (2usize, v_dst)] {
                let src = frame.data(plane);
                let pitch = frame.stride(plane);
                for row in 0..ch {
                    plane_dst[row * cw..(row + 1) * cw]
                        .copy_from_slice(&src[row * pitch..row * pitch + cw]);
                }
            }
        }
        ChromaPack::PlanarToInterleaved => {
            let u_src = frame.data(1);
            let u_pitch = frame.stride(1);
            let v_src = frame.data(2);
            let v_pitch = frame.stride(2);
            for row in 0..ch {
                let u_row = &u_src[row * u_pitch..row * u_pitch + cw];
                let v_row = &v_src[row * v_pitch..row * v_pitch + cw];
                let (pairs, _) = dst[2 * row * cw..2 * (row + 1) * cw].as_chunks_mut::<2>();
                for (col, pair) in pairs.iter_mut().enumerate() {
                    pair[0] = u_row[col];
                    pair[1] = v_row[col];
                }
            }
        }
        ChromaPack::InterleavedCopy => {
            let uv_src = frame.data(1);
            let uv_pitch = frame.stride(1);
            let uv_row_bytes = 2 * cw;
            for row in 0..ch {
                dst[row * uv_row_bytes..(row + 1) * uv_row_bytes]
                    .copy_from_slice(&uv_src[row * uv_pitch..row * uv_pitch + uv_row_bytes]);
            }
        }
        ChromaPack::InterleavedToPlanar => {
            let uv_src = frame.data(1);
            let uv_pitch = frame.stride(1);
            let (u_dst, v_dst) = dst.split_at_mut(c_size);
            for (byte_in_pair, plane_dst) in [(0usize, u_dst), (1usize, v_dst)] {
                for row in 0..ch {
                    let uv_row = &uv_src[row * uv_pitch..row * uv_pitch + 2 * cw];
                    for (col, out) in plane_dst[row * cw..(row + 1) * cw].iter_mut().enumerate() {
                        *out = uv_row[2 * col + byte_in_pair];
                    }
                }
            }
        }
        ChromaPack::DownsampledToPlanar => {
            let (u_ds, v_ds) = downsampled_chroma(frame);
            let (u_dst, v_dst) = dst.split_at_mut(c_size);
            u_dst.copy_from_slice(&u_ds);
            v_dst.copy_from_slice(&v_ds);
        }
        ChromaPack::DownsampledToInterleaved => {
            let (u_ds, v_ds) = downsampled_chroma(frame);
            let (pairs, _) = dst.as_chunks_mut::<2>();
            for (i, pair) in pairs.iter_mut().enumerate() {
                pair[0] = u_ds[i];
                pair[1] = v_ds[i];
            }
        }
    }
}

/// A 4:4:4 source's U and V planes box-averaged down to 4:2:0 (lossy).
fn downsampled_chroma(frame: &FfVideo) -> (Vec<u8>, Vec<u8>) {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    (
        downsample_chroma_420(frame.data(1), frame.stride(1), w, h),
        downsample_chroma_420(frame.data(2), frame.stride(2), w, h),
    )
}

#[derive(Clone, Copy)]
enum SourceLayout {
    Planar420,
    SemiPlanar420,
    /// Planar 4:2:2 (High 4:2:2 profile): half-width, full-height chroma.
    Planar422,
    /// Planar 4:4:4 (High 4:4:4 profile): full-resolution chroma.
    Planar444,
}

/// `get_format` hook for the `NvdecCuda` backend: pick `AV_PIX_FMT_CUDA` if the
/// decoder offers it (keeping frames in device memory), else `AV_PIX_FMT_NONE`
/// so libavcodec fails the format selection loud rather than silently falling
/// back to a software pixel format we don't expect.
///
/// # Safety
/// Called by libavcodec with a valid `*ctx` and a `formats` array terminated
/// by `AV_PIX_FMT_NONE`. We only read the array.
unsafe extern "C" fn get_cuda_format(
    _ctx: *mut ffmpeg::ffi::AVCodecContext,
    formats: *const ffmpeg::ffi::AVPixelFormat,
) -> ffmpeg::ffi::AVPixelFormat {
    // SAFETY: `formats` is null or an AV_PIX_FMT_NONE-terminated array per the
    // get_format contract; `pick_hw_format` only reads it.
    unsafe { pick_hw_format(formats, ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_CUDA) }
}

/// `get_format` hook for the `Vaapi` backend: pick `AV_PIX_FMT_VAAPI` so the
/// decoder produces GPU surfaces (downloaded to system memory after decode),
/// else `AV_PIX_FMT_NONE` to fail the selection loud rather than silently fall
/// back to software under a hwaccel backend.
///
/// # Safety
/// Called by libavcodec with a valid `*ctx` and an `AV_PIX_FMT_NONE`-terminated
/// `formats` array. We only read the array.
unsafe extern "C" fn get_vaapi_format(
    _ctx: *mut ffmpeg::ffi::AVCodecContext,
    formats: *const ffmpeg::ffi::AVPixelFormat,
) -> ffmpeg::ffi::AVPixelFormat {
    // SAFETY: see get_cuda_format.
    unsafe { pick_hw_format(formats, ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_VAAPI) }
}

/// Walk libavcodec's `AV_PIX_FMT_NONE`-terminated offered-format list and return
/// `wanted` if present, else `AV_PIX_FMT_NONE` so the codec fails the format
/// selection loud rather than silently picking a software fallback.
///
/// # Safety
/// `formats` must be null or a valid `AV_PIX_FMT_NONE`-terminated array.
unsafe fn pick_hw_format(
    mut formats: *const ffmpeg::ffi::AVPixelFormat,
    wanted: ffmpeg::ffi::AVPixelFormat,
) -> ffmpeg::ffi::AVPixelFormat {
    if formats.is_null() {
        return ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_NONE;
    }
    // SAFETY: the list is non-null and AV_PIX_FMT_NONE-terminated per the
    // get_format contract; we walk it without passing the terminator.
    unsafe {
        while *formats != ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_NONE {
            if *formats == wanted {
                return wanted;
            }
            formats = formats.add(1);
        }
    }
    ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_NONE
}

/// Download a decoded hardware surface (e.g. `AV_PIX_FMT_VAAPI`) into a freshly
/// allocated system-memory frame. The destination format is left unset so
/// libavcodec picks the surface's preferred transfer format (NV12 on radeonsi /
/// Intel VAAPI); [`copy_yuv`] then packs NV12 or planar into the element's
/// `OutputFormat`. Geometry and plane data come from the surface; the caller
/// reads pts / width / height off the source frame before this call.
fn transfer_hw_to_sw(hw: &FfVideo) -> Result<FfVideo, G2gError> {
    let mut sw = FfVideo::empty();
    // SAFETY: `hw` is a decoded hardware-surface frame from a VAAPI-configured
    // decoder; `sw` is a freshly allocated empty frame. av_hwframe_transfer_data
    // allocates sw's buffers and downloads the surface. A non-negative return
    // means sw holds valid system-memory planes read by `copy_yuv`.
    let ret = unsafe { ffmpeg::ffi::av_hwframe_transfer_data(sw.as_mut_ptr(), hw.as_ptr(), 0) };
    if ret < 0 {
        return Err(G2gError::Hardware(HardwareError::Other));
    }
    Ok(sw)
}

/// Read the NV12 plane device pointers out of a decoded `AV_PIX_FMT_CUDA`
/// frame and wrap them in an [`OwnedCudaBuffer`], moving the `AVFrame` into the
/// buffer's keep-alive so the device memory stays referenced until a
/// downstream consumer drops the frame.
///
/// # Safety
/// `frame` must be a decoded CUDA hwframe (`format == AV_PIX_FMT_CUDA`) from a
/// decoder whose hwdevice was created with `cuda_context`. The plane pointers
/// are valid for the lifetime of the owned frame.
unsafe fn cuda_buffer_from_frame(
    frame: FfVideo,
    cuda_context: u64,
    device_ordinal: i32,
) -> Result<OwnedCudaBuffer, G2gError> {
    // SAFETY: `as_ptr` yields the owned AVFrame pointer; reading these public
    // fields is sound while we hold the frame. The reads copy into locals, so
    // moving `frame` into the keep-alive afterwards leaves no dangling borrow.
    let (luma_ptr, chroma_ptr, luma_pitch, chroma_pitch, width, height) = unsafe {
        let f = frame.as_ptr();
        (
            (*f).data[0] as u64,
            (*f).data[1] as u64,
            (*f).linesize[0] as u32,
            (*f).linesize[1] as u32,
            (*f).width as u32,
            (*f).height as u32,
        )
    };
    if luma_ptr == 0 || chroma_ptr == 0 {
        // Not a device frame (would-be system fallback); fail loud rather than
        // hand a downstream CUDA consumer a host or null pointer.
        return Err(G2gError::Hardware(HardwareError::Other));
    }
    // SAFETY: reading a public field of the AVFrame we own.
    let frames_context_ref = unsafe { (*frame.as_ptr()).hw_frames_ctx };
    if frames_context_ref.is_null() {
        return Err(G2gError::Hardware(HardwareError::Other));
    }
    // SAFETY: a non-null `hw_frames_ctx` holds the `AVHWFramesContext` the frame
    // came from, kept alive by the frame's reference to it.
    let surface_format = unsafe {
        (*((*frames_context_ref).data as *const ffmpeg::ffi::AVHWFramesContext)).sw_format
    };
    // a 10-bit stream decodes to a P010 surface the NV12 buffer would misread
    if surface_format != ffmpeg::ffi::AVPixelFormat::AV_PIX_FMT_NV12 {
        return Err(G2gError::CapsMismatch);
    }
    // Arc, not Box: the keep-alive is shareable so a tee can fan the GPU frame
    // out to several consumers zero-copy (M213).
    let keep_alive = alloc::sync::Arc::new(CudaFrameOwner(frame));
    Ok(OwnedCudaBuffer::new(
        luma_ptr,
        chroma_ptr,
        luma_pitch,
        chroma_pitch,
        width,
        height,
        cuda_context,
        device_ordinal,
        keep_alive,
    ))
}

/// Owns a decoded CUDA `AVFrame` so its device pointers stay valid while the
/// frame travels downstream. Boxed as the [`CudaKeepAlive`] of an
/// [`OwnedCudaBuffer`]; dropping it `av_frame_free`s the frame, returning the
/// surface to the decoder's hwframe pool.
// The field is never read: it is a drop-guard, held only so the owned `FfVideo`
// (and thus the `AVFrame`) lives until this owner is dropped.
#[allow(dead_code)]
struct CudaFrameOwner(FfVideo);

// SAFETY: an `AVFrame` (like the decoder's `AVCodecContext`) is `!Send` by
// default. We uphold `Send` by construction: the runner moves the frame
// between worker tasks but never shares it, so the frame is owned and moved,
// never aliased, the same contract as the decoder itself.
unsafe impl Send for CudaFrameOwner {}

// SAFETY: `Sync` (M213) lets a tee share the keep-alive across branches that
// read the decoded surface concurrently. Sound because the owner is inert: it
// pins the `AVFrame` and exposes no interior mutability; the device memory is an
// immutable decoded surface safe for concurrent read, and the final drop is
// serialized by the `Arc` refcount. Same contract as `Send` above.
unsafe impl Sync for CudaFrameOwner {}

impl core::fmt::Debug for CudaFrameOwner {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CudaFrameOwner(<AVFrame>)")
    }
}

impl CudaKeepAlive for CudaFrameOwner {}

/// Leading fields of libavutil's `AVCUDADeviceContext` (from
/// `hwcontext_cuda.h`). We mirror only the head rather than depend on
/// ffmpeg-sys-next having bound the optional CUDA header at build time. The
/// field order (`cuda_ctx`, `stream`) is stable public ABI; we read just
/// `cuda_ctx`.
#[repr(C)]
#[derive(Debug)]
struct AVCUDADeviceContextHead {
    cuda_ctx: *mut core::ffi::c_void,
    stream: *mut core::ffi::c_void,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a planar YUV frame of `format` with each plane filled by `fill`
    /// (called with plane index + (x, y)), honouring libavcodec's row stride.
    fn planar_frame(
        pixfmt: Pixel,
        w: u32,
        h: u32,
        chroma: (u32, u32),
        fill: impl Fn(usize, usize, usize) -> u8,
    ) -> FfVideo {
        let mut frame = FfVideo::new(pixfmt, w, h);
        let dims = [
            (w as usize, h as usize),
            ((w >> chroma.0) as usize, (h >> chroma.1) as usize),
            ((w >> chroma.0) as usize, (h >> chroma.1) as usize),
        ];
        for (p, &(pw, ph)) in dims.iter().enumerate() {
            let stride = frame.stride(p);
            let data = frame.data_mut(p);
            for y in 0..ph {
                for x in 0..pw {
                    data[y * stride + x] = fill(p, x, y);
                }
            }
        }
        frame
    }

    #[test]
    fn i444_output_preserves_full_resolution_chroma() {
        let (w, h) = (4usize, 2usize);
        // Distinct per-plane, per-pixel values so any downsample would show.
        let val = |p: usize, x: usize, y: usize| (p * 40 + y * 4 + x) as u8;
        let frame = planar_frame(Pixel::YUV444P, w as u32, h as u32, (0, 0), val);
        let out =
            copy_yuv(&frame, OutputFormat::I444, &mut PackPool::default()).expect("444 -> I444");

        let ysz = w * h;
        assert_eq!(out.len(), ysz * 3, "I444 = 3 full-res planes");
        for y in 0..h {
            for x in 0..w {
                assert_eq!(out[y * w + x], val(0, x, y), "Y");
                assert_eq!(out[ysz + y * w + x], val(1, x, y), "U preserved full-res");
                assert_eq!(
                    out[2 * ysz + y * w + x],
                    val(2, x, y),
                    "V preserved full-res"
                );
            }
        }
    }

    #[test]
    fn i422_output_preserves_half_width_full_height_chroma() {
        let (w, h) = (4usize, 2usize);
        let val = |p: usize, x: usize, y: usize| (p * 50 + y * 4 + x) as u8;
        let frame = planar_frame(Pixel::YUV422P, w as u32, h as u32, (1, 0), val);
        let out =
            copy_yuv(&frame, OutputFormat::I422, &mut PackPool::default()).expect("422 -> I422");

        let ysz = w * h;
        let cw = w / 2; // half width
        let ch = h; // full height
        let csz = cw * ch;
        assert_eq!(out.len(), ysz + 2 * csz);
        for y in 0..ch {
            for x in 0..cw {
                assert_eq!(
                    out[ysz + y * cw + x],
                    val(1, x, y),
                    "U half-width full-height"
                );
                assert_eq!(
                    out[ysz + csz + y * cw + x],
                    val(2, x, y),
                    "V half-width full-height"
                );
            }
        }
    }

    #[test]
    fn auto_resolves_to_native_chroma() {
        use OutputFormat::*;
        // Auto -> the source's native chroma.
        assert_eq!(resolve_output_format(Auto, Pixel::YUV420P).unwrap(), I420);
        assert_eq!(resolve_output_format(Auto, Pixel::NV12).unwrap(), I420);
        assert_eq!(resolve_output_format(Auto, Pixel::YUV422P).unwrap(), I422);
        assert_eq!(resolve_output_format(Auto, Pixel::YUV444P).unwrap(), I444);
        assert_eq!(resolve_output_format(Auto, Pixel::YUVA420P).unwrap(), A420);
        assert!(
            resolve_output_format(Auto, Pixel::GBRP).is_err(),
            "unsupported src"
        );
        // A fixed request passes through regardless of the source.
        assert_eq!(resolve_output_format(I420, Pixel::YUV444P).unwrap(), I420);
        assert_eq!(resolve_output_format(Nv12, Pixel::YUV420P).unwrap(), Nv12);
    }

    /// Build an 8-bit `NV12` frame: a Y plane, then interleaved U/V bytes.
    /// `fill(plane, x, y)` gives the sample, plane 1 = U and plane 2 = V of the
    /// shared chroma plane.
    fn nv12_frame(w: u32, h: u32, fill: impl Fn(usize, usize, usize) -> u8) -> FfVideo {
        let mut frame = FfVideo::new(Pixel::NV12, w, h);
        let (cw, ch) = ((w / 2) as usize, (h / 2) as usize);
        let y_stride = frame.stride(0);
        let y_data = frame.data_mut(0);
        for y in 0..h as usize {
            for x in 0..w as usize {
                y_data[y * y_stride + x] = fill(0, x, y);
            }
        }
        let uv_stride = frame.stride(1);
        let uv_data = frame.data_mut(1);
        for y in 0..ch {
            for x in 0..cw {
                uv_data[y * uv_stride + 2 * x] = fill(1, x, y);
                uv_data[y * uv_stride + 2 * x + 1] = fill(2, x, y);
            }
        }
        frame
    }

    /// Every 8-bit 4:2:0 arm, planar and semi-planar source into planar and
    /// interleaved output: each writes the whole packed buffer, so no sample is
    /// left at whatever the allocation happened to hold.
    #[test]
    fn eight_bit_chroma_arms_pack_every_sample() {
        let (w, h) = (4usize, 2usize);
        let (cw, ch) = (w / 2, h / 2);
        let (ysz, csz) = (w * h, cw * ch);
        let val = |p: usize, x: usize, y: usize| (p * 60 + y * 4 + x + 1) as u8;
        let planar = planar_frame(Pixel::YUV420P, w as u32, h as u32, (1, 1), val);
        let semi = nv12_frame(w as u32, h as u32, val);

        for src in [&planar, &semi] {
            let i420 =
                copy_yuv(src, OutputFormat::I420, &mut PackPool::default()).expect("4:2:0 -> I420");
            let nv12 =
                copy_yuv(src, OutputFormat::Nv12, &mut PackPool::default()).expect("4:2:0 -> NV12");
            assert_eq!(i420.len(), ysz + 2 * csz);
            assert_eq!(nv12.len(), ysz + 2 * csz);
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(i420[y * w + x], val(0, x, y), "Y");
                    assert_eq!(nv12[y * w + x], val(0, x, y), "Y");
                }
            }
            for y in 0..ch {
                for x in 0..cw {
                    let c = y * cw + x;
                    assert_eq!(i420[ysz + c], val(1, x, y), "U plane");
                    assert_eq!(i420[ysz + csz + c], val(2, x, y), "V plane");
                    assert_eq!(nv12[ysz + 2 * c], val(1, x, y), "U interleaved");
                    assert_eq!(nv12[ysz + 2 * c + 1], val(2, x, y), "V interleaved");
                }
            }
        }
    }

    /// The 4:4:4 -> 4:2:0 downsample arms. Chroma is constant across each 2x2
    /// box, so the box average is that value whatever the rounding.
    #[test]
    fn downsampled_chroma_fills_both_four_two_zero_layouts() {
        let (w, h) = (4usize, 2usize);
        let (cw, ch) = (w / 2, h / 2);
        let (ysz, csz) = (w * h, cw * ch);
        let val = |p: usize, x: usize, y: usize| match p {
            0 => (y * w + x + 1) as u8,
            _ => (p * 60 + (y / 2) * 4 + x / 2 + 1) as u8,
        };
        let frame = planar_frame(Pixel::YUV444P, w as u32, h as u32, (0, 0), val);
        let i420 =
            copy_yuv(&frame, OutputFormat::I420, &mut PackPool::default()).expect("4:4:4 -> I420");
        let nv12 =
            copy_yuv(&frame, OutputFormat::Nv12, &mut PackPool::default()).expect("4:4:4 -> NV12");
        assert_eq!(i420.len(), ysz + 2 * csz);
        assert_eq!(nv12.len(), ysz + 2 * csz);
        for y in 0..ch {
            for x in 0..cw {
                let c = y * cw + x;
                let (u, v) = (val(1, 2 * x, 2 * y), val(2, 2 * x, 2 * y));
                assert_eq!(i420[ysz + c], u, "U plane");
                assert_eq!(i420[ysz + csz + c], v, "V plane");
                assert_eq!(nv12[ysz + 2 * c], u, "U interleaved");
                assert_eq!(nv12[ysz + 2 * c + 1], v, "V interleaved");
            }
        }
    }

    /// A released picture's buffer is handed back to the next pack, and a
    /// changed packed size rebuilds the pool at the new size.
    #[test]
    fn a_released_picture_returns_its_buffer_to_the_pool() {
        let val = |p: usize, x: usize, y: usize| (p * 60 + y * 4 + x + 1) as u8;
        let frame = planar_frame(Pixel::YUV420P, 4, 2, (1, 1), val);
        let mut pool = PackPool::default();

        let first = copy_yuv(&frame, OutputFormat::I420, &mut pool).expect("first");
        let recycled = first.as_ptr() as usize;
        drop(first);
        let second = copy_yuv(&frame, OutputFormat::I420, &mut pool).expect("second");
        assert!(matches!(second, PackedBuffer::Pooled { .. }));
        assert_eq!(
            second.as_ptr() as usize,
            recycled,
            "the second picture packs into the released buffer"
        );

        let wider = planar_frame(Pixel::YUV420P, 8, 2, (1, 1), val);
        let resized = copy_yuv(&wider, OutputFormat::I420, &mut pool).expect("resized");
        assert_eq!(resized.len(), 8 * 2 * 3 / 2, "pool rebuilt at the new size");
    }

    /// Holding every pooled buffer must not fail or block the next pack,
    /// and the fallback buffer carries the same pixels.
    #[test]
    fn an_exhausted_pool_packs_into_a_fresh_buffer() {
        let val = |p: usize, x: usize, y: usize| (p * 60 + y * 4 + x + 1) as u8;
        let frame = planar_frame(Pixel::YUV420P, 4, 2, (1, 1), val);
        let mut pool = PackPool::default();

        let held: Vec<PackedBuffer> = (0..PACK_POOL_BUFFERS)
            .map(|_| copy_yuv(&frame, OutputFormat::I420, &mut pool).expect("pooled"))
            .collect();
        let extra = copy_yuv(&frame, OutputFormat::I420, &mut pool).expect("fallback");
        assert!(matches!(extra, PackedBuffer::Owned(_)));
        assert_eq!(
            &extra[..],
            &held[0][..],
            "same pixels off the fallback path"
        );
    }

    /// Build a planar high-bit-depth (LE `u16`) frame; `fill` gives the sample.
    fn planar_frame_16(
        pixfmt: Pixel,
        w: u32,
        h: u32,
        chroma: (u32, u32),
        fill: impl Fn(usize, usize, usize) -> u16,
    ) -> FfVideo {
        let mut frame = FfVideo::new(pixfmt, w, h);
        let dims = [
            (w as usize, h as usize),
            ((w >> chroma.0) as usize, (h >> chroma.1) as usize),
            ((w >> chroma.0) as usize, (h >> chroma.1) as usize),
        ];
        for (p, &(pw, ph)) in dims.iter().enumerate() {
            let stride = frame.stride(p);
            let data = frame.data_mut(p);
            for y in 0..ph {
                for x in 0..pw {
                    let bytes = fill(p, x, y).to_le_bytes();
                    data[y * stride + 2 * x] = bytes[0];
                    data[y * stride + 2 * x + 1] = bytes[1];
                }
            }
        }
        frame
    }

    #[test]
    fn auto_resolves_and_packs_high_bit_depth() {
        use OutputFormat::*;
        assert_eq!(
            resolve_output_format(Auto, Pixel::YUV420P10LE).unwrap(),
            I420p10
        );
        assert_eq!(
            resolve_output_format(Auto, Pixel::YUV444P12LE).unwrap(),
            I444p12
        );

        // 10-bit 4:2:0 -> I420p10: a lossless LE 2-byte-per-sample plane copy.
        let (w, h) = (4usize, 2usize);
        // values above 8-bit range, so a truncation to 1 byte would show
        let val = |p: usize, x: usize, y: usize| (p * 300 + y * 4 + x) as u16;
        let frame = planar_frame_16(Pixel::YUV420P10LE, w as u32, h as u32, (1, 1), val);
        let out =
            copy_yuv(&frame, I420p10, &mut PackPool::default()).expect("10-bit 4:2:0 -> I420p10");
        let (cw, ch) = (w / 2, h / 2);
        let ysz = w * h * 2;
        let csz = cw * ch * 2;
        assert_eq!(out.len(), ysz + 2 * csz, "2 bytes per sample");
        for y in 0..h {
            for x in 0..w {
                let o = 2 * (y * w + x);
                assert_eq!(out[o..o + 2], val(0, x, y).to_le_bytes(), "Y sample LE");
            }
        }
        for y in 0..ch {
            for x in 0..cw {
                let u = ysz + 2 * (y * cw + x);
                assert_eq!(out[u..u + 2], val(1, x, y).to_le_bytes(), "U sample LE");
            }
        }
        // an 8-bit request from a 10-bit source is a loud mismatch, not a silent
        // truncation
        assert!(copy_yuv(&frame, I420, &mut PackPool::default()).is_err());
    }

    #[test]
    fn a_twelve_bit_alpha_source_packs_its_alpha_plane_last() {
        use OutputFormat::*;
        const ALPHA_PLANE: usize = 3;
        const OPAQUE_12_BIT: u16 = 0x0FFF;
        let (w, h) = (4usize, 2usize);
        let colour = |p: usize, x: usize, y: usize| (p * 300 + y * 4 + x) as u16;
        let mut frame = planar_frame_16(Pixel::YUVA444P12LE, w as u32, h as u32, (0, 0), colour);
        let stride = frame.stride(ALPHA_PLANE);
        for (y, row) in frame
            .data_mut(ALPHA_PLANE)
            .chunks_mut(stride)
            .take(h)
            .enumerate()
        {
            for x in 0..w {
                let alpha = OPAQUE_12_BIT - (y * w + x) as u16;
                row[2 * x..2 * x + 2].copy_from_slice(&alpha.to_le_bytes());
            }
        }
        assert_eq!(
            resolve_output_format(Auto, Pixel::YUVA444P12LE).unwrap(),
            A444p12
        );
        let plane_bytes = w * h * 2;
        let out = copy_yuv(&frame, A444p12, &mut PackPool::default()).expect("alpha kept");
        assert_eq!(out.len(), 4 * plane_bytes);
        let alpha: Vec<u16> = out[3 * plane_bytes..]
            .chunks(2)
            .map(|sample| u16::from_le_bytes([sample[0], sample[1]]))
            .collect();
        let expected: Vec<u16> = (0..w * h).map(|i| OPAQUE_12_BIT - i as u16).collect();
        assert_eq!(alpha, expected);
        assert_eq!(
            out[plane_bytes..plane_bytes + 2],
            colour(1, 0, 0).to_le_bytes(),
            "the colour planes lead"
        );
        let dropped = copy_yuv(&frame, I444p12, &mut PackPool::default()).expect("alpha dropped");
        assert_eq!(dropped.len(), 3 * plane_bytes);
    }

    /// Build a `P010LE` frame: Y plane of 16-bit words, then interleaved U/V words.
    /// `fill(plane, x, y)` supplies the *word* (already MSB-aligned by the caller),
    /// plane 1 = U, plane 2 = V of the shared chroma plane.
    fn p010_frame(w: u32, h: u32, fill: impl Fn(usize, usize, usize) -> u16) -> FfVideo {
        let mut frame = FfVideo::new(Pixel::P010LE, w, h);
        let (cw, ch) = ((w / 2) as usize, (h / 2) as usize);
        let y_stride = frame.stride(0);
        let y_data = frame.data_mut(0);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let bytes = fill(0, x, y).to_le_bytes();
                y_data[y * y_stride + 2 * x..y * y_stride + 2 * x + 2].copy_from_slice(&bytes);
            }
        }
        let uv_stride = frame.stride(1);
        let uv_data = frame.data_mut(1);
        for y in 0..ch {
            for x in 0..cw {
                let o = y * uv_stride + 4 * x;
                uv_data[o..o + 2].copy_from_slice(&fill(1, x, y).to_le_bytes());
                uv_data[o + 2..o + 4].copy_from_slice(&fill(2, x, y).to_le_bytes());
            }
        }
        frame
    }

    /// The semi-planar 10-bit output. A planar 10-bit decode packs into P010
    /// (chroma interleaved, samples moved into the word's top 10 bits), a hardware
    /// `P010LE` frame copies through verbatim and unpacks to `I420p10`, and any
    /// other source depth is a loud mismatch.
    #[test]
    fn p010_packs_from_planar10_and_from_p010_source() {
        use OutputFormat::*;
        let (w, h) = (4usize, 2usize);
        let (cw, ch) = (w / 2, h / 2);
        let ysz = w * h * 2;
        // 10-bit values spread over the whole range, so a dropped high bit or a
        // missing shift shows up.
        let val = |p: usize, x: usize, y: usize| (300 * p + 41 * y + 7 * x + 1) as u16;

        let planar = planar_frame_16(Pixel::YUV420P10LE, w as u32, h as u32, (1, 1), val);
        let out = copy_yuv(&planar, P010, &mut PackPool::default()).expect("planar 10-bit -> P010");
        assert_eq!(
            out.len(),
            ysz + cw * ch * 4,
            "P010 = Y + interleaved UV, 16-bit"
        );
        for y in 0..h {
            for x in 0..w {
                let o = 2 * (y * w + x);
                assert_eq!(
                    out[o..o + 2],
                    (val(0, x, y) << 6).to_le_bytes(),
                    "Y MSB-aligned"
                );
            }
        }
        for y in 0..ch {
            for x in 0..cw {
                let o = ysz + 4 * (y * cw + x);
                assert_eq!(out[o..o + 2], (val(1, x, y) << 6).to_le_bytes(), "U");
                assert_eq!(out[o + 2..o + 4], (val(2, x, y) << 6).to_le_bytes(), "V");
            }
        }
        // 12-bit planar into P010 would silently relabel the depth: rejected.
        let planar12 = planar_frame_16(Pixel::YUV420P12LE, w as u32, h as u32, (1, 1), val);
        assert!(copy_yuv(&planar12, P010, &mut PackPool::default()).is_err());

        // A hardware P010 frame: verbatim into P010, shifted back down into I420p10.
        let hw = p010_frame(w as u32, h as u32, |p, x, y| val(p, x, y) << 6);
        let verbatim = copy_yuv(&hw, P010, &mut PackPool::default()).expect("P010 source -> P010");
        let (verbatim_bytes, out_bytes): (&[u8], &[u8]) = (verbatim.as_ref(), out.as_ref());
        assert_eq!(verbatim_bytes, out_bytes, "same pixels, same layout");
        let planar_out =
            copy_yuv(&hw, I420p10, &mut PackPool::default()).expect("P010 source -> I420p10");
        assert_eq!(planar_out.len(), ysz + 2 * cw * ch * 2);
        for y in 0..h {
            for x in 0..w {
                let o = 2 * (y * w + x);
                assert_eq!(
                    planar_out[o..o + 2],
                    val(0, x, y).to_le_bytes(),
                    "Y low bits"
                );
            }
        }
        for y in 0..ch {
            for x in 0..cw {
                let u = ysz + 2 * (y * cw + x);
                let v = ysz + cw * ch * 2 + 2 * (y * cw + x);
                assert_eq!(
                    planar_out[u..u + 2],
                    val(1, x, y).to_le_bytes(),
                    "U low bits"
                );
                assert_eq!(
                    planar_out[v..v + 2],
                    val(2, x, y).to_le_bytes(),
                    "V low bits"
                );
            }
        }
        // A P010 source cannot serve an 8-bit or non-4:2:0 request.
        assert!(copy_yuv(&hw, I420, &mut PackPool::default()).is_err());
        assert!(copy_yuv(&hw, I422p10, &mut PackPool::default()).is_err());

        // Negotiation: a hardware 10-bit frame's native format under `Auto`, and a
        // format the decoder both advertises and accepts as a pre-fixed output.
        assert_eq!(resolve_output_format(Auto, Pixel::P010LE).unwrap(), P010);
        assert!(accepts_output(Auto, RawVideoFormat::P010));
        assert!(accepts_output(P010, RawVideoFormat::P010));
        assert!(!accepts_output(P010, RawVideoFormat::Nv12));
    }

    /// The 10-bit formats must be reachable from a launch line: `set_property`
    /// takes every name `get_property` reports plus the GStreamer spelling.
    #[test]
    fn output_format_property_takes_the_10_bit_names() {
        let mut dec = FfmpegVideoDec::new();
        for (name, expected) in [
            ("p010", OutputFormat::P010),
            ("P010_10LE", OutputFormat::P010),
            ("i420p10", OutputFormat::I420p10),
            ("I420_10LE", OutputFormat::I420p10),
            ("y444_12le", OutputFormat::I444p12),
        ] {
            dec.set_property("output-format", PropValue::Str(name.into()))
                .unwrap_or_else(|e| panic!("output-format={name}: {e:?}"));
            assert_eq!(dec.output_format(), expected);
        }
        assert_eq!(
            dec.get_property("output-format"),
            Some(PropValue::Str("i444p12".into()))
        );
        assert!(dec
            .set_property("output-format", PropValue::Str("p016".into()))
            .is_err());
    }

    #[test]
    fn auto_advertises_all_three_chromas() {
        let dec = FfmpegVideoDec::new().with_output_format(OutputFormat::Auto);
        let CapsConstraint::DerivedOutput(f) = dec.caps_constraint_as_transform() else {
            panic!("expected DerivedOutput");
        };
        let input = Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(16),
            height: Dim::Fixed(16),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        let set = f(&input);
        // I420, I422, I444 are all offered so a flexible downstream links; the
        // decoder then fixes the concrete chroma per frame.
        for fmt in [
            RawVideoFormat::I420,
            RawVideoFormat::I422,
            RawVideoFormat::I444,
        ] {
            let one = CapsSet::one(Caps::RawVideo {
                format: fmt,
                width: Dim::Fixed(16),
                height: Dim::Fixed(16),
                framerate: Rate::Fixed(30 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
            });
            assert!(!set.intersect(&one).is_empty(), "Auto advertises {fmt:?}");
        }
        assert!(accepts_output(OutputFormat::Auto, RawVideoFormat::I444));
        assert!(!accepts_output(OutputFormat::Auto, RawVideoFormat::Bgra8));
        assert!(accepts_output(OutputFormat::I420, RawVideoFormat::I420));
        assert!(!accepts_output(OutputFormat::I420, RawVideoFormat::I444));
    }

    #[test]
    fn upsampling_chroma_is_rejected() {
        // A 4:2:0 source cannot produce 4:4:4 / 4:2:2 output (no chroma upsample).
        let frame = planar_frame(Pixel::YUV420P, 4, 2, (1, 1), |_, _, _| 0);
        assert!(copy_yuv(&frame, OutputFormat::I444, &mut PackPool::default()).is_err());
        assert!(copy_yuv(&frame, OutputFormat::I422, &mut PackPool::default()).is_err());
        // ... but 4:2:0 -> I420 still works.
        assert!(copy_yuv(&frame, OutputFormat::I420, &mut PackPool::default()).is_ok());
    }

    #[test]
    fn a_motion_jpeg_keeps_the_jfif_matrix_under_another_container_colour() {
        let mjpeg = Caps::CompressedVideo {
            codec: VideoCodec::Mjpeg,
            width: Dim::Fixed(64),
            height: Dim::Fixed(48),
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::BT709,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        let decoded = derive_output_caps(&mjpeg, OutputFormat::I420);
        assert_eq!(
            decoded.alternatives()[0].colorimetry(),
            g2g_core::Colorimetry {
                matrix: g2g_core::MatrixCoefficients::Bt601,
                ..g2g_core::Colorimetry::BT709
            }
        );
    }

    #[test]
    fn caps_constraint_derives_output_for_supported_codecs() {
        // M16 step 5k: DerivedOutput closure validates a supported codec input
        // and emits the configured output format at the same dims/rate.
        let dec = FfmpegVideoDec::new().with_output_format(OutputFormat::Nv12);
        let c = dec.caps_constraint_as_transform();
        let CapsConstraint::DerivedOutput(f) = c else {
            panic!("expected DerivedOutput");
        };
        let h264 = Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(1920),
            height: Dim::Fixed(1080),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        let out = f(&h264);
        assert_eq!(
            out.alternatives(),
            &[Caps::RawVideo {
                format: RawVideoFormat::Nv12,
                width: Dim::Fixed(1920),
                height: Dim::Fixed(1080),
                framerate: Rate::Fixed(30 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }]
        );

        // VP9 (and the other supported codecs) now derive output too (M111).
        let vp9 = Caps::CompressedVideo {
            codec: VideoCodec::Vp9,
            width: Dim::Fixed(1920),
            height: Dim::Fixed(1080),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        assert_eq!(
            f(&vp9).alternatives(),
            &[Caps::RawVideo {
                format: RawVideoFormat::Nv12,
                width: Dim::Fixed(1920),
                height: Dim::Fixed(1080),
                framerate: Rate::Fixed(30 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }]
        );
        // A non-compressed input has no codec to decode → empty CapsSet.
        let raw = Caps::RawVideo {
            format: RawVideoFormat::I420,
            width: Dim::Fixed(64),
            height: Dim::Fixed(64),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert!(f(&raw).is_empty());
    }

    #[test]
    fn i420_caps_are_fixed() {
        assert_eq!(
            yuv420_caps(
                OutputFormat::I420,
                640,
                480,
                Rate::Fixed(30 << 16),
                Interlace::Progressive,
                g2g_core::Colorimetry::UNKNOWN,
                g2g_core::PixelAspect::Any
            ),
            Caps::RawVideo {
                format: RawVideoFormat::I420,
                width: Dim::Fixed(640),
                height: Dim::Fixed(480),
                framerate: Rate::Fixed(30 << 16),
                interlace: Interlace::Progressive,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }
        );
    }

    #[test]
    fn nv12_caps_advertise_nv12_format() {
        assert_eq!(
            yuv420_caps(
                OutputFormat::Nv12,
                1280,
                720,
                Rate::Fixed(30 << 16),
                Interlace::Progressive,
                g2g_core::Colorimetry::UNKNOWN,
                g2g_core::PixelAspect::Any
            ),
            Caps::RawVideo {
                format: RawVideoFormat::Nv12,
                width: Dim::Fixed(1280),
                height: Dim::Fixed(720),
                framerate: Rate::Fixed(30 << 16),
                interlace: Interlace::Progressive,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }
        );
    }

    #[test]
    fn default_output_format_is_i420() {
        assert_eq!(FfmpegVideoDec::new().output_format(), OutputFormat::I420);
    }

    #[test]
    fn with_output_format_overrides_default() {
        let dec = FfmpegVideoDec::new().with_output_format(OutputFormat::Nv12);
        assert_eq!(dec.output_format(), OutputFormat::Nv12);
    }

    #[test]
    fn intercept_accepts_supported_codecs_rejects_raw() {
        let dec = FfmpegVideoDec::new();
        // VP9 / AV1 / H.265 are accepted now (M111), each narrowed to itself.
        for codec in [
            VideoCodec::Vp9,
            VideoCodec::Av1,
            VideoCodec::H265,
            VideoCodec::Vp8,
        ] {
            let caps = Caps::CompressedVideo {
                codec,
                width: Dim::Any,
                height: Dim::Any,
                framerate: Rate::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any,
                alignment: g2g_core::BitstreamAlignment::Unspecified,
            };
            assert_eq!(dec.intercept_caps(&caps), Ok(caps));
        }
        // A raw input has no codec to decode and is rejected.
        let raw = Caps::RawVideo {
            format: RawVideoFormat::I420,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert_eq!(dec.intercept_caps(&raw), Err(G2gError::CapsMismatch));
    }

    #[test]
    fn intercept_narrows_h264_geometry() {
        let dec = FfmpegVideoDec::new();
        let proposal = Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(1280),
            height: Dim::Fixed(720),
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        assert_eq!(dec.intercept_caps(&proposal), Ok(proposal));
    }

    #[test]
    fn theora_headers_lace_into_the_extradata_libavcodec_splits() {
        const LONGER_THAN_ONE_LACE: usize = 300;
        let headers = alloc::vec![
            b"\x80theora".to_vec(),
            [b"\x81theora".as_slice(), &[7; LONGER_THAN_ONE_LACE]].concat(),
            b"\x82theora\x55".to_vec(),
        ];
        assert!(headers
            .iter()
            .all(|header| crate::ogg::is_theora_header(header)));
        assert!(!crate::ogg::is_theora_header(&[0x40, 0x11]));
        let refs: Vec<&[u8]> = headers.iter().map(Vec::as_slice).collect();
        let extradata = crate::matroska::xiph_codec_private(&refs);
        let split = crate::matroska::split_xiph_codec_private(&extradata).expect("laced");
        assert_eq!(split, headers.iter().map(Vec::as_slice).collect::<Vec<_>>());
    }

    #[test]
    fn the_hardware_only_av1_decoder_does_not_count_as_software() {
        assert!(!av1_decoder_runs_in_software("av1"));
        assert!(av1_decoder_runs_in_software("libdav1d"));
    }

    #[test]
    fn codec_maps_to_libavcodec_id_and_cuvid_name() {
        assert_eq!(codec_id(VideoCodec::H264), Id::H264);
        assert_eq!(codec_id(VideoCodec::H265), Id::HEVC);
        assert_eq!(codec_id(VideoCodec::Vp8), Id::VP8);
        assert_eq!(codec_id(VideoCodec::Vp9), Id::VP9);
        assert_eq!(codec_id(VideoCodec::Av1), Id::AV1);
        assert_eq!(cuvid_name(VideoCodec::H264), Some("h264_cuvid"));
        assert_eq!(cuvid_name(VideoCodec::Vp9), Some("vp9_cuvid"));
        assert_eq!(cuvid_name(VideoCodec::Av1), Some("av1_cuvid"));
        assert_eq!(cuvid_name(VideoCodec::Theora), None);
    }

    #[test]
    fn default_backend_is_software() {
        assert_eq!(FfmpegVideoDec::new().backend(), Backend::Software);
    }

    #[test]
    fn with_backend_overrides_default() {
        let dec = FfmpegVideoDec::new().with_backend(Backend::NvdecCuvid);
        assert_eq!(dec.backend(), Backend::NvdecCuvid);
    }

    #[test]
    fn nvdec_reports_the_device_selected_by_each_backend() {
        use g2g_core::{GpuDevice, GpuVendor};

        let mut dec = FfmpegVideoDec::new();
        dec.set_property("cuda-device-id", PropValue::Int(3))
            .unwrap();
        for (backend, ordinal) in [
            ("software", None),
            ("nvdec-cuda", Some(3)),
            ("nvdec-cuvid", Some(3)),
            ("vaapi", None),
        ] {
            dec.set_property("backend", PropValue::Str(backend.into()))
                .unwrap();
            assert_eq!(
                dec.gpu_device(),
                ordinal.map(|ordinal| GpuDevice {
                    vendor: GpuVendor::Nvidia,
                    ordinal,
                }),
                "{backend}"
            );
        }
    }

    #[test]
    fn vaapi_backend_selectable_and_keeps_output_format() {
        // Unlike NvdecCuda, the VAAPI path downloads to system memory and packs
        // via copy_yuv, so it honours either output layout.
        let dec = FfmpegVideoDec::new()
            .with_output_format(OutputFormat::I420)
            .with_backend(Backend::Vaapi);
        assert_eq!(dec.backend(), Backend::Vaapi);
        assert_eq!(dec.output_format(), OutputFormat::I420);
        assert_eq!(
            FfmpegVideoDec::new()
                .with_backend(Backend::Vaapi)
                .output_format(),
            OutputFormat::Nv12
        );
        // VAAPI has no cuvid-style deep pipeline, so low-delay stays off for
        // B-frame reorder correctness, and the cuvid surface knob is unset.
        assert!(!dec.low_delay());
        assert_eq!(dec.cuvid_surfaces(), None);
    }

    #[test]
    fn with_vaapi_device_stores_render_node() {
        let dec = FfmpegVideoDec::new()
            .with_backend(Backend::Vaapi)
            .with_vaapi_device(Some("/dev/dri/renderD128"));
        assert_eq!(dec.vaapi_device(), Some("/dev/dri/renderD128"));
        // Default is None (libva picks its default device).
        assert_eq!(FfmpegVideoDec::new().vaapi_device(), None);
    }

    #[test]
    fn device_property_sets_and_reads_vaapi_render_node() {
        let mut dec = FfmpegVideoDec::new().with_backend(Backend::Vaapi);
        // Unset reads back as the empty string (= libva default).
        assert_eq!(
            dec.get_property("device"),
            Some(PropValue::Str(String::new()))
        );
        dec.set_property("device", PropValue::Str("/dev/dri/renderD128".into()))
            .expect("device is a known property");
        assert_eq!(dec.vaapi_device(), Some("/dev/dri/renderD128"));
        assert_eq!(
            dec.get_property("device"),
            Some(PropValue::Str("/dev/dri/renderD128".into()))
        );
        // An empty value clears the pin back to the libva default.
        dec.set_property("device", PropValue::Str(String::new()))
            .unwrap();
        assert_eq!(dec.vaapi_device(), None);
    }

    #[test]
    fn output_format_property_round_trips_and_rejects_bad_value() {
        let mut dec = FfmpegVideoDec::new();
        assert_eq!(
            dec.get_property("output-format"),
            Some(PropValue::Str("i420".into()))
        );
        dec.set_property("output-format", PropValue::Str("nv12".into()))
            .unwrap();
        assert_eq!(dec.output_format(), OutputFormat::Nv12);
        assert_eq!(
            dec.set_property("output-format", PropValue::Str("bgra".into())),
            Err(PropError::Value)
        );
        // A type mismatch and an unknown name are distinct errors.
        assert_eq!(
            dec.set_property("device", PropValue::Int(7)),
            Err(PropError::Type)
        );
        assert_eq!(
            dec.set_property("nope", PropValue::Str("x".into())),
            Err(PropError::Unknown)
        );
    }

    #[test]
    fn declares_device_and_output_format_properties() {
        let names: Vec<&str> = FfmpegVideoDec::new()
            .properties()
            .iter()
            .map(|p| p.name)
            .collect();
        assert!(
            names.contains(&"device"),
            "device property declared: {names:?}"
        );
        assert!(
            names.contains(&"output-format"),
            "output-format declared: {names:?}"
        );
    }

    #[test]
    fn caps_constraint_independent_of_backend() {
        // The NVDEC backend changes the libavcodec codec used internally,
        // not the negotiation surface: input is still H.264, output is
        // still the configured OutputFormat at the same geometry. Solver
        // sees no difference, so chains compose identically.
        let sw = FfmpegVideoDec::new().with_output_format(OutputFormat::Nv12);
        let nv = FfmpegVideoDec::new()
            .with_output_format(OutputFormat::Nv12)
            .with_backend(Backend::NvdecCuvid);
        let h264 = Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(1920),
            height: Dim::Fixed(1080),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        let CapsConstraint::DerivedOutput(f_sw) = sw.caps_constraint_as_transform() else {
            panic!("expected DerivedOutput");
        };
        let CapsConstraint::DerivedOutput(f_nv) = nv.caps_constraint_as_transform() else {
            panic!("expected DerivedOutput");
        };
        assert_eq!(f_sw(&h264).alternatives(), f_nv(&h264).alternatives());
    }

    /// Open a software H.264 decoder with the given threading and hand back the
    /// element, so a test can read what libavcodec settled on: the thread count
    /// it will run, the pictures it holds back, and the latency that implies.
    fn opened_with_threading(threads: u32, thread_type: ThreadType) -> FfmpegVideoDec {
        opened_on_path(threads, thread_type, true)
    }

    /// As [`opened_with_threading`], with the runner's liveness delivered first,
    /// the way the latency fold delivers it before the first frame opens the
    /// decoder.
    fn opened_on_path(threads: u32, thread_type: ThreadType, live: bool) -> FfmpegVideoDec {
        let mut dec = FfmpegVideoDec::new()
            .with_max_threads(threads)
            .with_thread_type(thread_type);
        dec.configure_liveness(live);
        dec.open_decoder(DecoderCodec::Typed(VideoCodec::H264), None, None)
            .expect("the software H.264 decoder opens");
        dec
    }

    /// The opened context's `thread_count`: what libavcodec settled on, not what
    /// was asked for.
    fn opened_thread_count(dec: &mut FfmpegVideoDec) -> i32 {
        let decoder = dec.decoder.as_mut().expect("open_decoder stored it");
        // SAFETY: an opened `AVCodecContext`; `thread_count` is a plain int
        // field libavcodec fills in at open.
        unsafe { (*decoder.as_mut_ptr()).thread_count }
    }

    /// The property has to reach libavcodec, not just the struct. Reading
    /// `thread_count` back off the opened context is the only proof it applied.
    #[test]
    fn max_threads_reaches_the_codec_context() {
        let mut explicit = opened_with_threading(3, ThreadType::Auto);
        assert_eq!(
            opened_thread_count(&mut explicit),
            3,
            "an explicit count is honoured"
        );
        let mut auto = opened_with_threading(AUTO_MAX_THREADS, ThreadType::Auto);
        assert!(
            opened_thread_count(&mut auto) > 1,
            "auto spreads the decode over the cores"
        );
    }

    /// On a live path the default threading must not buy
    /// throughput with latency. libavcodec reports the pictures it will hold
    /// back in `delay`, and slice threading holds none at any count. This fails
    /// the moment `auto` starts resolving to frame threading off a live source.
    #[test]
    fn the_default_threading_holds_no_pictures_back_on_a_live_path() {
        for thread_type in [ThreadType::Auto, ThreadType::Slice] {
            for threads in [1, 2, 3, 8, AUTO_MAX_THREADS] {
                let dec = opened_on_path(threads, thread_type, true);
                assert_eq!(
                    dec.thread_delay_frames(),
                    0,
                    "no pictures held back at {thread_type:?} / max-threads={threads}"
                );
                assert_eq!(
                    dec.latency(),
                    LatencyReport::ZERO,
                    "so no latency to report"
                );
            }
        }
    }

    /// Nothing paces a file pipeline, so `auto` there takes the frame
    /// threading, and declares the pictures that holds.
    #[test]
    fn auto_frame_threads_off_a_non_live_path() {
        for threads in [2u32, 3, 8] {
            let mut dec = opened_on_path(threads, ThreadType::Auto, false);
            assert_eq!(
                opened_thread_count(&mut dec) as u32 - 1,
                dec.thread_delay_frames(),
                "frame threading engaged, holding one picture per thread bar the first"
            );
            let expected = dec.frame_period_ns() * u64::from(dec.thread_delay_frames());
            assert_eq!(
                dec.latency(),
                LatencyReport::buffered(expected, Some(expected)),
                "and reported so a paced sink anchors on it"
            );
        }
    }

    /// Only `auto` reads the liveness. `frame` and `slice` are
    /// instructions and hold whatever they hold on either kind of path.
    #[test]
    fn explicit_threading_ignores_liveness() {
        for live in [true, false] {
            let slice = opened_on_path(4, ThreadType::Slice, live);
            assert_eq!(
                slice.thread_delay_frames(),
                0,
                "slice holds no pictures back at live={live}"
            );
            let mut frame = opened_on_path(4, ThreadType::Frame, live);
            assert_eq!(
                opened_thread_count(&mut frame) as u32 - 1,
                frame.thread_delay_frames(),
                "frame holds one per thread bar the first at live={live}"
            );
        }
    }

    /// Opting into frame threading is opting into holding
    /// `thread_count - 1` pictures, and the element has to declare that, or a
    /// paced sink calls every frame late and drops it.
    #[test]
    fn frame_threading_declares_the_pictures_it_holds() {
        for threads in [2u32, 3, 8] {
            let mut dec = opened_with_threading(threads, ThreadType::Frame);
            assert_eq!(
                opened_thread_count(&mut dec) as u32 - 1,
                dec.thread_delay_frames(),
                "libavcodec holds one picture per thread bar the first"
            );
            let expected = dec.frame_period_ns() * u64::from(dec.thread_delay_frames());
            assert_eq!(
                dec.latency(),
                LatencyReport::buffered(expected, Some(expected)),
                "reported as time on the negotiated framerate"
            );
        }
    }

    #[test]
    fn latency_counts_the_reorder_depth_seeded_from_the_sps() {
        const FIXTURE: &[u8] = include_bytes!("../tests/fixtures/h264_64x48_bframes.h264");
        let mut dec = FfmpegVideoDec::new().with_thread_type(ThreadType::Slice);
        let packets = crate::testutil::decode_h264(&mut dec, FIXTURE);
        let framerate = crate::testutil::first_caps(&packets)
            .expect("decoded caps")
            .framerate();
        let reorder_frames = u32::from(
            crate::h264parse::sps_reorder_frames(FIXTURE).expect("the fixture has an SPS"),
        );
        assert_eq!(
            dec.latency(),
            LatencyReport::held_pictures(reorder_frames, reorder_frames, framerate)
        );
    }

    #[test]
    fn software_backend_does_not_set_cuvid_defaults() {
        // The latency tuning only makes sense for NVDEC; the software
        // path keeps libavcodec's defaults so existing behavior and
        // existing CHANGELOG entries are unchanged.
        let dec = FfmpegVideoDec::new();
        assert!(!dec.low_delay());
        assert_eq!(dec.cuvid_surfaces(), None);
    }

    #[test]
    fn nvdec_backend_defaults_to_low_latency_tuning() {
        // surfaces=4 (down from cuvid's 25) and AV_CODEC_FLAG_LOW_DELAY
        // are the two settings that recover the ~80 ms of in-decoder
        // buffering otherwise visible in glass-to-glass numbers. Locking
        // the defaults here so a refactor can't silently revert.
        let dec = FfmpegVideoDec::new().with_backend(Backend::NvdecCuvid);
        assert!(dec.low_delay());
        assert_eq!(dec.cuvid_surfaces(), Some(4));
    }

    #[test]
    fn switching_back_to_software_clears_nvdec_tuning() {
        let dec = FfmpegVideoDec::new()
            .with_backend(Backend::NvdecCuvid)
            .with_backend(Backend::Software);
        assert!(!dec.low_delay());
        assert_eq!(dec.cuvid_surfaces(), None);
    }

    #[test]
    fn cuvid_surfaces_override_survives_after_with_backend() {
        // Override order: with_backend first, then with_cuvid_surfaces
        // (so the override wins over the NVDEC default).
        let dec = FfmpegVideoDec::new()
            .with_backend(Backend::NvdecCuvid)
            .with_cuvid_surfaces(Some(2));
        assert_eq!(dec.cuvid_surfaces(), Some(2));
    }

    #[test]
    fn unconfigured_decoder_reports_zero_decoded() {
        let dec = FfmpegVideoDec::new();
        assert_eq!(dec.decoded_count(), 0);
    }

    #[test]
    fn nvdec_cuda_backend_defaults_to_nv12_and_low_delay() {
        // The CUDA device frame is NV12, so that is the backend's default
        // output, and it enables low-delay release. It does not use the
        // cuvid-private `surfaces` knob.
        let dec = FfmpegVideoDec::new().with_backend(Backend::NvdecCuda);
        assert_eq!(dec.backend(), Backend::NvdecCuda);
        assert_eq!(dec.output_format(), OutputFormat::Nv12);
        assert!(dec.low_delay());
        assert_eq!(dec.cuvid_surfaces(), None);
    }

    #[test]
    fn nvdec_cuda_backend_rejects_explicit_i420_in_either_order() {
        let h264 = Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(1920),
            height: Dim::Fixed(1080),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        let format_first = FfmpegVideoDec::new()
            .with_output_format(OutputFormat::I420)
            .with_backend(Backend::NvdecCuda);
        let backend_first = FfmpegVideoDec::new()
            .with_backend(Backend::NvdecCuda)
            .with_output_format(OutputFormat::I420);
        for mut dec in [format_first, backend_first] {
            assert_eq!(dec.output_format(), OutputFormat::I420);
            assert!(matches!(
                dec.configure_pipeline(&h264),
                Err(G2gError::CapsMismatch)
            ));
        }
        let mut auto = FfmpegVideoDec::new()
            .with_output_format(OutputFormat::Auto)
            .with_backend(Backend::NvdecCuda);
        assert_eq!(auto.output_format(), OutputFormat::Nv12);
        assert!(auto.configure_pipeline(&h264).is_ok());
    }

    #[test]
    fn nvdec_cuda_caps_constraint_is_nv12() {
        // Negotiation surface is unchanged from the other backends: H.264 in,
        // NV12 out at the same geometry. Only the memory domain of the emitted
        // frame differs, which caps do not encode.
        let dec = FfmpegVideoDec::new().with_backend(Backend::NvdecCuda);
        let CapsConstraint::DerivedOutput(f) = dec.caps_constraint_as_transform() else {
            panic!("expected DerivedOutput");
        };
        let h264 = Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(1920),
            height: Dim::Fixed(1080),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        assert_eq!(
            f(&h264).alternatives(),
            &[Caps::RawVideo {
                format: RawVideoFormat::Nv12,
                width: Dim::Fixed(1920),
                height: Dim::Fixed(1080),
                framerate: Rate::Fixed(30 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }]
        );
    }

    #[test]
    fn records_downstream_cuda_allocation_proposal() {
        // C3 step 3: a CudaGlSink proposes device-resident buffers; the runner
        // conveys that to the decoder's configure_allocation. The NvdecCuda
        // backend already emits Cuda frames, so the request is honoured by
        // construction; here we assert the proposal is recorded (the handshake
        // the GPU path's allocation query depends on).
        use g2g_core::MemoryDomainKind;
        let mut dec = FfmpegVideoDec::new().with_backend(Backend::NvdecCuda);
        assert_eq!(dec.requested_alloc(), None);
        let proposal = AllocationParams::cuda(1920 * 1080 * 3 / 2, 3, 256);
        AsyncElement::configure_allocation(&mut dec, &proposal);
        let recorded = dec.requested_alloc().expect("proposal recorded");
        assert_eq!(recorded.domain, MemoryDomainKind::Cuda);
        assert_eq!(recorded.min_buffers, 3);
        assert_eq!(recorded.align, 256);
    }

    // Minimal recording `OutputSink` for direct `process` probes. Push
    // results are collected into a `RefCell<Vec<_>>` we inspect after.
    struct RecSink<'a>(&'a core::cell::RefCell<Vec<PipelinePacket>>);
    impl<'a> OutputSink for RecSink<'a> {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");

            let log = self.0;
            core::task::Poll::Ready({
                log.borrow_mut().push(packet);
                Ok(g2g_core::PushOutcome::Accepted)
            })
        }
    }

    fn h264_caps(w: u32, h: u32) -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Fixed(30 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    /// A stream joined mid-GOP (an HLS segment, a TS cut) opens with slices whose
    /// parameter sets never arrived. libavcodec rejects those as invalid data and
    /// the ffmpeg CLI moves on to the next unit, so the decoder must too.
    #[tokio::test]
    async fn slices_before_their_parameter_sets_are_dropped_not_fatal() {
        const FIXTURE: &[u8] = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/h264_320x180.h264"
        ));
        const FRAME_PERIOD_NS: u64 = 33_333_333;
        let mut starts = crate::access_unit::access_unit_starts(
            FIXTURE,
            true,
            <crate::h264parse::H264Codec as crate::nalparse::NalCodec>::unit_role,
        );
        starts.push(FIXTURE.len());
        let access_units: Vec<&[u8]> = starts.windows(2).map(|w| &FIXTURE[w[0]..w[1]]).collect();
        let orphan_slice = *access_units.last().expect("the fixture has access units");
        assert!(
            !crate::annexb::starts_with_param_set(orphan_slice, VideoCodec::H264),
            "the last access unit carries no parameter sets"
        );

        let mut dec = FfmpegVideoDec::new().with_output_format(OutputFormat::I420);
        dec.configure_pipeline(&h264_caps(320, 180))
            .expect("configure H.264 input");
        let mut sink = crate::testutil::CollectSink::default();
        let stream = core::iter::once(orphan_slice).chain(access_units.iter().copied());
        for (sequence, unit) in stream.enumerate() {
            let mut frame = crate::testutil::frame_with_bytes(sequence as u64, unit.to_vec());
            frame.timing.pts_ns = sequence as u64 * FRAME_PERIOD_NS;
            dec.process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .unwrap_or_else(|e| panic!("access unit {sequence} decodes or is skipped: {e:?}"));
        }
        dec.process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("drains");
        let pictures = sink
            .packets
            .iter()
            .filter(|p| matches!(p, PipelinePacket::DataFrame(_)))
            .count();
        assert_eq!(
            pictures,
            access_units.len(),
            "every unit after the orphan decodes"
        );
    }

    async fn decoded_picture_size(
        codec: VideoCodec,
        lowres: Lowres,
        units: &[&[u8]],
    ) -> (u32, u32) {
        let mut dec = FfmpegVideoDec::new().with_output_format(OutputFormat::I420);
        dec.set_property("lowres", PropValue::Str(lowres.nick().into()))
            .expect("lowres takes its nick");
        let mut caps = h264_caps(0, 0);
        if let Caps::CompressedVideo {
            codec: caps_codec,
            width,
            height,
            ..
        } = &mut caps
        {
            *caps_codec = codec;
            *width = Dim::Any;
            *height = Dim::Any;
        }
        dec.configure_pipeline(&caps).expect("configure");
        let mut sink = crate::testutil::CollectSink::default();
        for (sequence, unit) in units.iter().enumerate() {
            let frame = crate::testutil::frame_with_bytes(sequence as u64, unit.to_vec());
            dec.process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .expect("decodes");
        }
        dec.process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("drains");
        sink.packets
            .iter()
            .rev()
            .find_map(|packet| match packet {
                PipelinePacket::CapsChanged(Caps::RawVideo {
                    width: Dim::Fixed(width),
                    height: Dim::Fixed(height),
                    ..
                }) => Some((*width, *height)),
                _ => None,
            })
            .expect("the decoder announces its picture size")
    }

    #[tokio::test]
    async fn half_lowres_halves_jpeg_2000_and_leaves_h264_whole() {
        const JPEG_2000: &[u8] = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/mxf_jpeg2000.mxf.v.data"
        ));
        const H264: &[u8] = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/h264_320x180.h264"
        ));

        let full = decoded_picture_size(VideoCodec::Jpeg2000, Lowres::Full, &[JPEG_2000]).await;
        let half = decoded_picture_size(VideoCodec::Jpeg2000, Lowres::Half, &[JPEG_2000]).await;
        assert_eq!(half, (full.0.div_ceil(2), full.1.div_ceil(2)));

        let mut starts = crate::access_unit::access_unit_starts(
            H264,
            true,
            <crate::h264parse::H264Codec as crate::nalparse::NalCodec>::unit_role,
        );
        starts.push(H264.len());
        let access_units: Vec<&[u8]> = starts.windows(2).map(|w| &H264[w[0]..w[1]]).collect();
        let full = decoded_picture_size(VideoCodec::H264, Lowres::Full, &access_units).await;
        let half = decoded_picture_size(VideoCodec::H264, Lowres::Half, &access_units).await;
        assert_eq!(half, full);
    }

    /// Regression: when a strict-NV12 downstream sink (e.g. `WaylandSink`)
    /// declares `Accepts(NV12, Any, ..)`, the solver pre-fixes the
    /// transform's forward output caps, and the runner's transform arm
    /// (runner.rs `run_source_transform_sink_inner`, the
    /// `Some(PipelinePacket::CapsChanged(new_caps))` branch) pushes
    /// `CapsChanged(forward_caps)` through `transform.process`. The
    /// decoder used to reject anything that wasn't H.264, killing the
    /// transform arm and surfacing as `G2gError::Shutdown` to the source
    /// (it caught the wayland_smoke harness). The decoder must instead
    /// forward such a packet downstream so the sink sees its expected
    /// caps before the first decoded frame.
    #[tokio::test]
    async fn process_caps_changed_with_output_format_forwards_to_downstream() {
        let mut dec = FfmpegVideoDec::new().with_output_format(OutputFormat::Nv12);
        dec.configure_pipeline(&h264_caps(1280, 720))
            .expect("configure H.264 input");

        let nv12 = Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(1280),
            height: Dim::Fixed(720),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let log = core::cell::RefCell::new(Vec::new());
        let mut rec = RecSink(&log);
        dec.process(PipelinePacket::CapsChanged(nv12.clone()), &mut rec)
            .await
            .expect("decoder must accept and forward its own output-format CapsChanged");

        let recorded = log.borrow();
        assert_eq!(recorded.len(), 1, "exactly one packet forwarded");
        match &recorded[0] {
            PipelinePacket::CapsChanged(c) => assert_eq!(c, &nv12),
            other => panic!("expected CapsChanged, got {other:?}"),
        }
    }

    /// H.264 input caps are still accepted but NOT forwarded (the decoder
    /// emits its own output `CapsChanged` from decoded-frame geometry later;
    /// pinning this stops a future "forward everything" refactor from
    /// breaking the ordering invariant §3).
    #[tokio::test]
    async fn process_caps_changed_with_h264_input_records_but_does_not_forward() {
        let mut dec = FfmpegVideoDec::new().with_output_format(OutputFormat::Nv12);
        dec.configure_pipeline(&h264_caps(640, 480))
            .expect("configure H.264 input");

        let log = core::cell::RefCell::new(Vec::new());
        let mut rec = RecSink(&log);
        dec.process(PipelinePacket::CapsChanged(h264_caps(640, 480)), &mut rec)
            .await
            .expect("H.264 input CapsChanged must be accepted");

        assert!(
            log.borrow().is_empty(),
            "H.264 input caps must not be forwarded"
        );
        assert!(dec.input_caps.is_some(), "input caps must be recorded");
    }

    /// Inverse: a raw format that does not match the decoder's configured
    /// output must still fail loud. The forward-caps acceptance is narrow:
    /// only the exact `OutputFormat` the decoder emits. Stops a regression
    /// where the decoder silently accepts any RawVideo caps.
    #[tokio::test]
    async fn process_caps_changed_with_wrong_raw_format_rejects() {
        let mut dec = FfmpegVideoDec::new().with_output_format(OutputFormat::Nv12);
        dec.configure_pipeline(&h264_caps(640, 480))
            .expect("configure H.264 input");

        let i420 = Caps::RawVideo {
            format: RawVideoFormat::I420,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let log = core::cell::RefCell::new(Vec::new());
        let mut rec = RecSink(&log);
        let err = dec
            .process(PipelinePacket::CapsChanged(i420), &mut rec)
            .await;
        assert_eq!(err, Err(G2gError::CapsMismatch));
        assert!(
            log.borrow().is_empty(),
            "rejected caps must not be forwarded"
        );
    }
}
