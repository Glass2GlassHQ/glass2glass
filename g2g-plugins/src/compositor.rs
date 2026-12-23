// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Software video compositor: overlays N raw RGBA8 input streams onto one
//! output canvas at configurable positions, z-order, and per-pad alpha, with
//! alpha blending. The `videomixer` / `compositor` analog (picture-in-picture,
//! multi-camera grids, sub-window UIs). Our `mux` is a fan-in *multiplexer*
//! (interleaving encoded tracks); this is a fan-in *mixer* (combining raw
//! pixels into one frame).
//!
//! CPU, `no_std` baseline like the other raw-video transforms
//! (videoconvert/videoscale/...); `WgpuCompositor` (the `wgpu-sink` feature) is
//! the RGBA8 GPU companion for HD / many-input scale.
//! The output format is chosen at construction ([`Compositor::with_format`]):
//! RGBA8 (default, packed source-over with per-pixel alpha) or 8-bit
//! NV12 / I420 / I422 / I444 (mixed plane-by-plane with the scalar per-pad alpha,
//! no RGBA round-trip). Every input must match that format (put a `VideoConvert`
//! upstream otherwise). Geometry per input is whatever each negotiates; the
//! output canvas size and framerate are fixed at construction. For a subsampled
//! YUV format, overlay positions and sizes are aligned down to even so the
//! chroma planes stay on sample boundaries.
//!
//! **Cadence:** input 0 is the timing driver (the background / main stream).
//! One composited output frame is emitted per input-0 frame, overlaying the
//! latest frame cached from every other input. Each overlay updates
//! independently as new frames land, so a live overlay animates at its own rate.
//! To emit at a different constant output rate, put a `VideoRate` downstream
//! (`compositor ! videorate`); the compositor stamps each output frame with
//! input 0's PTS, so videorate resamples the cadence without any compositor-side
//! frame-rate conversion. With
//! [`with_timed_output`](Compositor::with_timed_output) output no longer
//! stops when input 0 does: on a runner deadline tick the last frame it delivered
//! is re-composited with the current overlays (zero-order-hold), one per empty
//! frame period, so a live overlay keeps animating over a frozen background.
//!
//! **Startup:** inputs start asynchronously and an overlay branch (camera warm-up,
//! extra transforms) can lag the background, in the extreme starting only after a
//! short background has fully drained. So at startup the compositor buffers
//! input-0 frames (bounded by `PENDING_CAP`) until every overlay has delivered
//! its first frame, then flushes them composited with the overlays and runs live.
//! Two failure modes are avoided: it must not block the background forever on a
//! slow overlay (so on buffer overflow the oldest input-0 frame is emitted
//! *overlay-less* rather than held or dropped, keeping output flowing and losing
//! no frames), and once primed it must not keep reusing a single stale overlay
//! frame (so live frames composite the latest overlay, not a frozen one).
//!
//! **Loops:** overlay timestamps are compared with input 0's by running time, so an
//! overlay picture sent after a loop waits until input 0 has looped too. The first
//! input-0 frame after a loop waits, within the same bound, for the overlays to get
//! there.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use crate::jointflush::FlushLead;
use crate::padprop::split_pad_name;
use crate::paint::{blend_px, blend_u8, color_property, color_value, source_px};
use crate::pixel::{chroma_420_size, frame_byte_size, planar_planes, tight_plane};
use crate::videoscale::{axis_samples, bilerp, map_axis};
use crate::yuvmatrix::YuvRgbMatrix;
use g2g_core::caps::{
    framerate_q16_from_fraction, framerate_q16_period_ns, framerate_q16_to_fraction,
};
use g2g_core::frame::Frame;
use g2g_core::memory::SystemSlice;
use g2g_core::{
    Caps, CapsConstraint, CapsSet, Colorimetry, ConfigureOutcome, Dim, ElementMetadata,
    FrameTiming, G2gError, MemoryDomain, MultiInputElement, OpenedSegment, OutputSink,
    PipelinePacket, PropError, PropKind, PropValue, PropertySpec, Rate, RawVideoFormat, Segment,
};

/// Placement of one input stream on the output canvas.
#[derive(Debug, Clone, Copy)]
pub struct CompositorPad {
    /// Left edge on the canvas, in pixels. May be negative (clipped at the left).
    pub xpos: i32,
    /// Top edge on the canvas, in pixels. May be negative (clipped at the top).
    pub ypos: i32,
    /// Paint order: lower z-order is painted first (further back). Ties break by
    /// input index, so input 0 is the backmost among equal z-orders.
    pub zorder: u32,
    /// Per-pad alpha 0..=255, multiplied with each pixel's source alpha. 255 is
    /// fully opaque (modulo the source's own alpha channel).
    pub alpha: u8,
    /// On-canvas size `(width, height)` to scale this input to as it composites.
    /// `None` draws the input at its native geometry; `Some` resamples it
    /// (bilinear), so a downscaled camera needs no upstream `VideoScale`.
    pub size: Option<(u32, u32)>,
    pub operator: CompositorOperator,
    pub sizing_policy: SizingPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompositorOperator {
    Source,
    Over,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizingPolicy {
    Fill,
    KeepAspectRatio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CanvasRect {
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

impl CompositorPad {
    /// An opaque pad at `(xpos, ypos)`, z-order 0, drawn at native size.
    pub fn at(xpos: i32, ypos: i32) -> Self {
        Self {
            xpos,
            ypos,
            zorder: 0,
            alpha: 255,
            size: None,
            operator: CompositorOperator::Over,
            sizing_policy: SizingPolicy::Fill,
        }
    }

    /// Set the paint order (lower is painted first / further back).
    pub fn with_zorder(mut self, zorder: u32) -> Self {
        self.zorder = zorder;
        self
    }

    /// Set the per-pad alpha (0 transparent, 255 opaque).
    pub fn with_alpha(mut self, alpha: u8) -> Self {
        self.alpha = alpha;
        self
    }

    /// Scale this input to `width` x `height` on the canvas (bilinear), instead
    /// of compositing it at its native geometry.
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.size = Some((width, height));
        self
    }

    pub fn with_operator(mut self, operator: CompositorOperator) -> Self {
        self.operator = operator;
        self
    }

    pub fn with_sizing_policy(mut self, sizing_policy: SizingPolicy) -> Self {
        self.sizing_policy = sizing_policy;
        self
    }

    /// On-canvas size for an input whose native geometry is `sw` x `sh`: the
    /// requested size, with an unset (zero) dimension falling back to native, the
    /// way a `compositor` pad's `width` / `height` of 0 does.
    fn dest_size(&self, sw: u32, sh: u32) -> (u32, u32) {
        match self.size {
            None => (sw, sh),
            Some((w, h)) => (
                match w {
                    0 => sw,
                    w => w,
                },
                match h {
                    0 => sh,
                    h => h,
                },
            ),
        }
    }

    pub(crate) fn dest_rect(&self, sw: u32, sh: u32) -> CanvasRect {
        let (dw, dh) = self.dest_size(sw, sh);
        let fill = CanvasRect {
            x: self.xpos,
            y: self.ypos,
            width: dw,
            height: dh,
        };
        if self.sizing_policy == SizingPolicy::Fill || sw == 0 || sh == 0 {
            return fill;
        }
        // gst_video_center_rect: the source aspect ratio, centred, truncated to whole pixels
        let (source_wide, target_wide) =
            (u64::from(sw) * u64::from(dh), u64::from(dw) * u64::from(sh));
        let (width, height) = match source_wide.cmp(&target_wide) {
            core::cmp::Ordering::Greater => {
                (dw, (u64::from(dw) * u64::from(sh) / u64::from(sw)) as u32)
            }
            core::cmp::Ordering::Less => {
                ((u64::from(dh) * u64::from(sw) / u64::from(sh)) as u32, dh)
            }
            core::cmp::Ordering::Equal => return fill,
        };
        CanvasRect {
            x: self.xpos + ((dw - width) / 2) as i32,
            y: self.ypos + ((dh - height) / 2) as i32,
            width,
            height,
        }
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::compositor::{Compositor, CompositorPad};
///
/// let pads = vec![
///     CompositorPad::at(0, 0),
///     CompositorPad::at(960, 540).with_size(320, 180).with_zorder(1),
/// ];
/// let compositor = Compositor::new(1280, 720, pads).with_framerate(30);
/// ```
#[derive(Debug)]
pub struct Compositor {
    canvas: CompositorCanvas<Box<[u8]>>,
}

/// Max input-0 frames buffered during startup before output begins flowing
/// overlay-less (bounds startup memory and latency). Shared with the GPU
/// sibling so both compositors buffer the same startup depth.
pub(crate) const PENDING_CAP: usize = 8;

/// The output pixel format, CPU element only (the GPU one is RGBA8).
const FORMAT_PROP: PropertySpec = PropertySpec::new(
    "format",
    PropKind::Str,
    "output (and required input) pixel format",
)
.with_enum_values("rgba | RGBA | rgba8 | nv12 | NV12 | i420 | I420 | i422 | I422 | i444 | I444")
.with_default("rgba");

/// Every compositor's property table: the canvas knobs, the per-pad placement
/// flattened to `sinkN-*` for the pad indices given, and whatever the element
/// adds. One macro, so the tables cannot drift apart.
///
/// The pad indices are spelled out because
/// [`properties`](MultiInputElement::properties) is a `&'static` table: gst's
/// request-pad properties (`sink_1::xpos`) have no analog in this launch syntax.
/// Every table covers pads 0..=7; a graph with more pads places the rest through
/// [`CompositorPad`] at construction.
macro_rules! compositor_props {
    ([$($i:literal)*] $(, $extra:expr)*) => {
        &[
            PropertySpec::new("width", PropKind::Uint, "output canvas width in pixels")
                .with_default("320"),
            PropertySpec::new("height", PropKind::Uint, "output canvas height in pixels")
                .with_default("240"),
            PropertySpec::new(
                "framerate",
                PropKind::Fraction,
                "nominal output framerate, as labelled on the output caps",
            )
            .with_default("30/1"),
            // gst's `compositor` has no element-level geometry (its output caps
            // are negotiated) and spells its fill as a `background` enum
            // (checker / black / white / transparent), so these are g2g names.
            // The packing matches `textoverlay color`.
            PropertySpec::new(
                "background-color",
                PropKind::Uint,
                "canvas fill behind every input, 0xAARRGGBB (4278190080 = opaque black)",
            )
            .with_default("4278190080"),
            PropertySpec::new(
                "timed-output",
                PropKind::Bool,
                "keep emitting at the output framerate while input 0 stalls, holding its last frame",
            )
            .with_default("false"),
            $($extra,)*
            $(
                PropertySpec::new(
                    concat!("sink", $i, "-xpos"),
                    PropKind::Int,
                    concat!("pad ", $i, ": left edge on the canvas in pixels, may be negative"),
                )
                .with_default("0"),
                PropertySpec::new(
                    concat!("sink", $i, "-ypos"),
                    PropKind::Int,
                    concat!("pad ", $i, ": top edge on the canvas in pixels, may be negative"),
                )
                .with_default("0"),
                PropertySpec::new(
                    concat!("sink", $i, "-zorder"),
                    PropKind::Uint,
                    concat!("pad ", $i, ": paint order, lower is painted first"),
                )
                .with_default("0"),
                // gst's compositor pad alpha is a 0.0-1.0 double; this is the
                // 0..=255 byte the blend actually multiplies by.
                PropertySpec::new(
                    concat!("sink", $i, "-alpha"),
                    PropKind::Uint,
                    concat!("pad ", $i, ": per-pad alpha, 0 transparent to 255 opaque"),
                )
                .with_default("255")
                .with_range("0", "255"),
                PropertySpec::new(
                    concat!("sink", $i, "-width"),
                    PropKind::Uint,
                    concat!("pad ", $i, ": on-canvas width to scale to, 0 for native"),
                )
                .with_default("0"),
                PropertySpec::new(
                    concat!("sink", $i, "-height"),
                    PropKind::Uint,
                    concat!("pad ", $i, ": on-canvas height to scale to, 0 for native"),
                )
                .with_default("0"),
                PropertySpec::new(
                    concat!("sink", $i, "-operator"),
                    PropKind::Str,
                    concat!("pad ", $i, ": blending operator over the pads below it"),
                )
                .with_enum_values("source | over")
                .with_default("over"),
                PropertySpec::new(
                    concat!("sink", $i, "-sizing-policy"),
                    PropKind::Str,
                    concat!("pad ", $i, ": scale to fill the pad rectangle, or fit and centre keeping the aspect ratio"),
                )
                .with_enum_values("none | keep-aspect-ratio")
                .with_default("none"),
            )*
        ]
    };
}

static COMPOSITOR_PROPS: &[PropertySpec] = compositor_props!([0 1 2 3 4 5 6 7], FORMAT_PROP);

#[cfg(feature = "wgpu-sink")]
const GPU_OUTPUT_PROP: PropertySpec = PropertySpec::new(
    "gpu-output",
    PropKind::Bool,
    "hand the composite on as a wgpu texture instead of reading it back to system memory",
)
.with_default("false");

/// The same table without the CPU-only `format` (this element is RGBA8), plus
/// the GPU-only `gpu-output`.
#[cfg(feature = "wgpu-sink")]
pub(crate) static WGPU_COMPOSITOR_PROPS: &[PropertySpec] =
    compositor_props!([0 1 2 3 4 5 6 7], GPU_OUTPUT_PROP);

#[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
const HIP_FORMAT_PROP: PropertySpec = PropertySpec::new(
    "format",
    PropKind::Str,
    "output pixel format, any format hipconvertscale writes",
)
.with_default("RGBA");

#[cfg(all(any(target_os = "linux", windows), feature = "hip"))]
pub(crate) static HIP_COMPOSITOR_PROPS: &[PropertySpec] = compositor_props!(
    [0 1 2 3 4 5 6 7],
    HIP_FORMAT_PROP,
    crate::hipdeviceid::HIP_DEVICE_ID_PROP,
    crate::hipdeviceid::HIP_VENDOR_PROP
);

/// Apply a flattened per-pad property. `None` when `name` is not one; `Err` when
/// it names a pad this element does not have (silently ignoring it would leave a
/// launch line thinking its placement applied) or the value is out of range.
pub(crate) fn set_pad_property(
    pads: &mut [CompositorPad],
    name: &str,
    value: &PropValue,
) -> Option<Result<(), PropError>> {
    let (index, knob) = split_pad_name(name)?;
    Some(set_pad_knob(pads, index, knob, value))
}

fn set_pad_knob(
    pads: &mut [CompositorPad],
    index: usize,
    knob: &str,
    value: &PropValue,
) -> Result<(), PropError> {
    let pad = pads.get_mut(index).ok_or(PropError::Value)?;
    let as_pos =
        || i32::try_from(value.as_int().ok_or(PropError::Type)?).map_err(|_| PropError::Value);
    let as_dim =
        || u32::try_from(value.as_uint().ok_or(PropError::Type)?).map_err(|_| PropError::Value);
    match knob {
        "xpos" => pad.xpos = as_pos()?,
        "ypos" => pad.ypos = as_pos()?,
        "zorder" => pad.zorder = as_dim()?,
        "operator" => {
            pad.operator = match value.as_str().ok_or(PropError::Type)? {
                "source" => CompositorOperator::Source,
                "over" => CompositorOperator::Over,
                _ => return Err(PropError::Value),
            }
        }
        "sizing-policy" => {
            pad.sizing_policy = match value.as_str().ok_or(PropError::Type)? {
                "none" => SizingPolicy::Fill,
                "keep-aspect-ratio" => SizingPolicy::KeepAspectRatio,
                _ => return Err(PropError::Value),
            }
        }
        "alpha" => {
            pad.alpha = u8::try_from(value.as_uint().ok_or(PropError::Type)?)
                .map_err(|_| PropError::Value)?
        }
        // A zero dimension is "native", so the pair carries whichever of the two
        // the line set (see `CompositorPad::dest_rect`).
        "width" | "height" => {
            let (w, h) = pad.size.unwrap_or((0, 0));
            let v = as_dim()?;
            pad.size = Some(match knob {
                "width" => (v, h),
                _ => (w, v),
            });
        }
        _ => return Err(PropError::Unknown),
    }
    Ok(())
}

/// Read back a flattened per-pad property, `None` if `name` is not one (or names
/// a pad this element does not have).
pub(crate) fn pad_property(pads: &[CompositorPad], name: &str) -> Option<PropValue> {
    let (index, knob) = split_pad_name(name)?;
    let pad = pads.get(index)?;
    let (w, h) = pad.size.unwrap_or((0, 0));
    Some(match knob {
        "xpos" => PropValue::Int(pad.xpos as i64),
        "ypos" => PropValue::Int(pad.ypos as i64),
        "zorder" => PropValue::Uint(pad.zorder as u64),
        "alpha" => PropValue::Uint(pad.alpha as u64),
        "operator" => PropValue::Str(
            match pad.operator {
                CompositorOperator::Source => "source",
                CompositorOperator::Over => "over",
            }
            .into(),
        ),
        "sizing-policy" => PropValue::Str(
            match pad.sizing_policy {
                SizingPolicy::Fill => "none",
                SizingPolicy::KeepAspectRatio => "keep-aspect-ratio",
            }
            .into(),
        ),
        "width" => PropValue::Uint(w as u64),
        "height" => PropValue::Uint(h as u64),
        _ => return None,
    })
}

/// A canvas dimension property value.
pub(crate) fn dim_property(value: &PropValue) -> Result<u32, PropError> {
    u32::try_from(value.as_uint().ok_or(PropError::Type)?).map_err(|_| PropError::Value)
}

/// A `framerate` property (`fps` or `num/den`) as the Q16 fps both elements store.
pub(crate) fn framerate_property(value: &PropValue) -> Result<u32, PropError> {
    let (num, den) = value.as_fraction().ok_or(PropError::Type)?;
    if num <= 0 || den <= 0 {
        return Err(PropError::Value);
    }
    framerate_q16_from_fraction(num as u32, den as u32).ok_or(PropError::Value)
}

/// One output frame period in nanoseconds from a nominal framerate (Q16). Zero
/// for a zero framerate (nothing to pace to).
pub(crate) fn frame_period_ns(framerate_q16: u32) -> u64 {
    framerate_q16_period_ns(framerate_q16).unwrap_or(0)
}

/// Paint order: z-order ascending, ties by input index (input 0 backmost).
fn paint_order(pads: &[CompositorPad]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..pads.len()).collect();
    order.sort_by_key(|&i| (pads[i].zorder, i));
    order
}

/// Cap on one overlay input's queued canvases. The overlay branch is unpaced
/// (a subtitle track decodes far faster than the video it annotates), so it
/// races ahead of input 0 and its canvases must be held until they are due.
/// Backpressure alone cannot bound that: the element accepts every packet the
/// runner delivers, so the link never fills and never pushes back. The queue is
/// therefore bounded here. A subtitle stream delivers two canvases per cue (the
/// picture and its clear), so 64 is ~32 cues of lookahead, far beyond any real
/// interleave skew; past it the oldest is dropped, which loses a cue that was
/// already overtaken rather than growing without limit.
const OVERLAY_PENDING_CAP: usize = 64;

/// One overlay input's canvases: those not yet due, and the one in force.
///
/// Overlay inputs advance by *timestamp*, not arrival. An overlay canvas applies
/// from its own pts until a successor becomes due (zero-order hold), which is
/// what makes a cue land on the video frames it belongs to. Taking the
/// latest-arrived instead only looks right when nothing paces: live, the display
/// sink paces input 0 to real time while the subtitle branch runs flat out, so
/// every cue and its clear arrive within the first moments and the last one to
/// land (a clear) is what every visible frame composites with. That is the
/// no-subtitles-on-screen bug.
#[derive(Debug)]
struct OverlaySlot<P> {
    /// Oldest first.
    canvases: VecDeque<Picture<P>>,
    /// The canvas in force, held until a successor comes due. The ones after it
    /// are still ahead of the frame being composited.
    shown: Option<usize>,
    /// Against input 0's flushes.
    flush_lead: FlushLead,
    ended: bool,
}

impl<P> Default for OverlaySlot<P> {
    fn default() -> Self {
        Self {
            canvases: VecDeque::new(),
            shown: None,
            flush_lead: FlushLead::default(),
            ended: false,
        }
    }
}

impl<P> OverlaySlot<P> {
    /// Whether this overlay has delivered anything yet (priming asks this).
    fn ready(&self) -> bool {
        !self.canvases.is_empty() && !self.flush_lead.is_behind()
    }

    fn has_reached(&self, segment: &OpenedSegment) -> bool {
        let start_ns = i128::from(segment.start_ns());
        let newest = self.canvases.back();
        self.ended || newest.is_some_and(|canvas| canvas.pts_under(Some(segment)) >= start_ns)
    }

    fn latest(&self) -> Option<&Picture<P>> {
        self.canvases.get(self.shown?)
    }

    /// Promote every queued canvas due at or before `pts` under input 0's
    /// `segment`, newest wins.
    fn advance_to(&mut self, pts: u64, segment: Option<&OpenedSegment>) {
        let next = self.shown.map_or(0, |shown| shown + 1);
        let waiting = self.canvases.range(next..);
        let is_due = |canvas: &&Picture<P>| canvas.pts_under(segment) <= i128::from(pts);
        let due = waiting.take_while(is_due).count();
        self.shown = (next + due).checked_sub(1);
        // input 0 is still to flush, and then shows them again from the new position
        if self.flush_lead.is_ahead() {
            return;
        }
        if let Some(shown) = &mut self.shown {
            self.canvases.drain(..*shown);
            *shown = 0;
        }
    }

    fn push(&mut self, canvas: Picture<P>) {
        if self.canvases.len() > OVERLAY_PENDING_CAP {
            let oldest_not_shown = usize::from(self.shown == Some(0));
            self.canvases.remove(oldest_not_shown);
            self.shown = self.shown.map(|shown| shown.saturating_sub(1));
        }
        self.canvases.push_back(canvas);
    }

    fn clear(&mut self) {
        self.canvases.clear();
        self.shown = None;
    }

    fn input_0_flushed(&mut self) {
        // a finished overlay sends nothing after a seek, so its last canvas stays
        if self.ended {
            return;
        }
        self.flush_lead.other_flushed();
        if !self.flush_lead.is_behind() {
            self.shown = None;
        }
    }
}

/// One delivered frame, with the caps geometry and the segment it came under.
#[derive(Debug)]
pub(crate) struct Picture<P> {
    pub(crate) payload: P,
    pub(crate) size: (u32, u32),
    pub(crate) timing: FrameTiming,
    segment: Option<OpenedSegment>,
}

impl<P> Picture<P> {
    // on the timeline of input 0's `segment`
    fn pts_under(&self, segment: Option<&OpenedSegment>) -> i128 {
        let shift_ns = self
            .segment
            .zip(segment)
            .map_or(0, |(own, segment)| own.shift_onto(segment));
        i128::from(self.timing.pts_ns) + shift_ns
    }
}

/// What input 0 has queued, in arrival order.
#[derive(Debug)]
pub(crate) enum BaseItem<P> {
    Frame(Picture<P>),
    Segment(Segment),
}

/// The latest-wins input bookkeeping and emit cadence both compositors run:
/// per-input geometry, the cached frames, startup priming and the output
/// sequence counter. Only the pixel work differs between the CPU and the GPU
/// element. Generic over the cached payload `P`: the CPU element caches the
/// frame's bytes, the GPU one caches either bytes or a texture it binds in
/// place.
#[derive(Debug)]
pub(crate) struct CompositorState<P> {
    /// Input 0, the timing driver: one output frame is released per queued frame.
    /// The queue is empty once primed, and is the startup buffer until then
    /// (bounded to [`PENDING_CAP`]: on overflow the oldest is emitted
    /// overlay-less, so output keeps flowing and no frame is dropped).
    base: VecDeque<BaseItem<P>>,
    /// Per-input configured geometry `(width, height)`, set at negotiation.
    inputs: Vec<Option<(u32, u32)>>,
    /// Per input, the segment its next frame is under.
    segments: Vec<Option<OpenedSegment>>,
    /// Overlay inputs (1..), each advancing by timestamp against the input-0
    /// frame being composited. Index `i` is input `i + 1`.
    overlays: Vec<OverlaySlot<P>>,
    /// True once every overlay input has delivered at least one frame (or there
    /// are no overlays). Until then the compositor is in startup, buffering
    /// input-0 frames so a late-starting overlay still appears. Latches: an
    /// overlay whose cached frame is later invalidated does not re-open startup.
    primed: bool,
    /// Input 0 has begun a new segment, as a loop does, and its first frame waits
    /// for the overlays to get there too, in the bounds of the startup buffer.
    awaits_overlays_in_segment: bool,
    segment_has_base_frames: bool,
    input_0_ended: bool,
    /// Zero-order-hold output is on: retain each emitted input-0 frame so a
    /// deadline tick can re-composite it while that input stalls. Off by default,
    /// and then nothing is retained at all.
    hold: bool,
    /// The last input-0 frame emitted, with the timestamp it went out on. Dropped
    /// at a flush or a new geometry of input 0.
    held: Option<Picture<P>>,
    /// A real (input-driven) frame went out since the last tick, so the next tick
    /// holds off rather than duplicating it.
    emitted_since_tick: bool,
    emitted: u64,
}

impl<P> CompositorState<P> {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            base: VecDeque::new(),
            inputs: vec![None; n],
            segments: vec![None; n],
            overlays: (1..n).map(|_| OverlaySlot::default()).collect(),
            // No overlays (single input) means nothing to wait for: start live.
            primed: n == 1,
            awaits_overlays_in_segment: false,
            segment_has_base_frames: false,
            input_0_ended: false,
            hold: false,
            held: None,
            emitted_since_tick: false,
            emitted: 0,
        }
    }

    /// Retain emitted input-0 frames so a deadline tick can re-composite the last
    /// one (zero-order-hold). Turning it off drops what is retained.
    pub(crate) fn set_hold(&mut self, on: bool) {
        self.hold = on;
        if !on {
            self.held = None;
        }
    }

    /// Whether zero-order-hold output was enabled.
    pub(crate) fn hold_enabled(&self) -> bool {
        self.hold
    }

    /// Take a delivered frame: input 0 queues (each one releases an output),
    /// every other input caches it as its latest. Completes priming once every
    /// overlay has delivered.
    pub(crate) fn ingest(
        &mut self,
        input: usize,
        timing: FrameTiming,
        payload: P,
    ) -> Result<(), G2gError> {
        let picture = Picture {
            payload,
            size: self.inputs[input].ok_or(G2gError::NotConfigured)?,
            timing,
            segment: self.segments[input],
        };
        if input == 0 {
            self.base.push_back(BaseItem::Frame(picture));
            self.segment_has_base_frames = true;
            for slot in &mut self.overlays {
                slot.flush_lead.note_frame_of_other();
            }
        } else {
            // Overlay: queue by timestamp; it comes into force when an input-0
            // frame at or past its pts is composited.
            let slot = &mut self.overlays[input - 1];
            slot.flush_lead.note_frame();
            slot.push(picture);
        }
        if !self.primed && self.overlays.iter().all(OverlaySlot::ready) {
            self.primed = true;
        }
        Ok(())
    }

    /// Input 0's segments leave in their place among its frames.
    pub(crate) fn follow_segment(&mut self, input: usize, segment: Segment) {
        let only_lowered = self.segments[input]
            .as_mut()
            .is_some_and(|last| last.take_lowered(segment));
        if !only_lowered {
            self.segments[input] = Some(OpenedSegment::new(segment));
            if input == 0 {
                self.awaits_overlays_in_segment |=
                    core::mem::take(&mut self.segment_has_base_frames);
            }
        }
        if input == 0 {
            self.base.push_back(BaseItem::Segment(segment));
        }
    }

    /// The next input-0 frame to composite, or `None` while output waits. Once
    /// primed that is every queued frame (at the moment of priming this flushes
    /// the startup buffer, in arrival order); during startup it is the oldest
    /// frame once the buffer is over [`PENDING_CAP`], composited overlay-less
    /// rather than dropped so output keeps flowing behind a slow overlay. Call
    /// in a loop: while unprimed one take brings the buffer back to the cap.
    pub(crate) fn take_due(&mut self) -> Option<BaseItem<P>> {
        let BaseItem::Frame(next) = self.base.front()? else {
            return self.base.pop_front();
        };
        let is_frame = |item: &&BaseItem<P>| matches!(item, BaseItem::Frame(_));
        let is_over_the_cap = self.base.iter().filter(is_frame).count() > PENDING_CAP;
        let all_ended = self.input_0_ended && self.overlays.iter().all(|slot| slot.ended);
        if self.awaits_overlays_in_segment {
            let has_reached = |slot: &OverlaySlot<P>| {
                next.segment
                    .is_none_or(|segment| slot.has_reached(&segment))
            };
            if !(self.overlays.iter().all(has_reached) || is_over_the_cap || all_ended) {
                return None;
            }
            self.awaits_overlays_in_segment = false;
        }
        if !(self.primed || all_ended || is_over_the_cap) {
            return None;
        }
        let due = self.base.pop_front();
        // Bring the overlays up to this frame's timestamp before it composites,
        // so `latest` reads the canvas in force at that instant.
        if let Some(BaseItem::Frame(base)) = &due {
            advance_overlays(&mut self.overlays, base);
        }
        due
    }

    /// The canvas in force for an overlay input at the frame being composited: the
    /// newest one whose pts is at or before it, held until a successor comes due.
    fn latest(&self, input: usize) -> Option<&Picture<P>> {
        self.overlays[input - 1].latest()
    }

    /// Note that real output went out (the next tick holds off), and retain its
    /// input-0 frame so a tick can re-composite it.
    pub(crate) fn record_emitted(&mut self, base: Picture<P>) {
        self.retain(base);
        self.emitted_since_tick = true;
    }

    /// Keep an emitted input-0 frame for the next tick. With zero-order-hold off
    /// the payload is dropped here.
    pub(crate) fn retain(&mut self, base: Picture<P>) {
        if self.hold {
            self.held = Some(base);
        }
    }

    /// The zero-order-hold frame a deadline tick should emit: the retained
    /// input-0 frame, its clock advanced one `period_ns`. `None` when nothing is
    /// due, which is the whole decision: zero-order-hold off, nothing retained
    /// yet, or real output already went out since the last tick (a tick only says
    /// the period elapsed, so it may fire spuriously). The caller re-composites it
    /// with the overlays as they now stand and hands it back through
    /// [`retain`](Self::retain).
    pub(crate) fn take_tick_due(&mut self, period_ns: u64) -> Option<Picture<P>> {
        let emitted = core::mem::take(&mut self.emitted_since_tick);
        if !self.hold || emitted {
            return None;
        }
        let mut base = self.held.take()?;
        let timing = &mut base.timing;
        timing.pts_ns = timing.pts_ns.saturating_add(period_ns);
        timing.dts_ns = timing.dts_ns.saturating_add(period_ns);
        // A held frame re-composites at its advanced timestamp, so the overlays
        // move with it: a cue can appear or clear while input 0 stalls.
        advance_overlays(&mut self.overlays, &base);
        Some(base)
    }

    pub(crate) fn geometry(&self, input: usize) -> Option<(u32, u32)> {
        self.inputs[input]
    }

    /// Record `input`'s negotiated geometry. The frames it already delivered keep
    /// theirs. Those of input 0 in the startup buffer are dropped, and the held one
    /// is: a tick must not repeat a frame of the old size.
    pub(crate) fn set_geometry(&mut self, input: usize, w: u32, h: u32) {
        let changed = self.inputs[input].replace((w, h)) != Some((w, h));
        if input != 0 || !changed {
            return;
        }
        self.held = None;
        if !self.primed {
            self.base
                .retain(|item| matches!(item, BaseItem::Segment(_)));
        }
    }

    /// A flush drops `input`'s frames, and on an overlay re-arms startup so that
    /// overlay is waited for again instead of missing from the next output. The
    /// inputs of one seek flush one after another, so a flush on input 0 waits for
    /// those of the overlays too.
    pub(crate) fn flush(&mut self, input: usize) {
        self.segments[input] = None;
        if input != 0 {
            let slot = &mut self.overlays[input - 1];
            slot.clear();
            slot.flush_lead.flushed();
            self.primed = false;
            return;
        }
        self.base.clear();
        self.held = None;
        self.awaits_overlays_in_segment = false;
        self.segment_has_base_frames = false;
        for slot in &mut self.overlays {
            slot.input_0_flushed();
            self.primed &= !slot.flush_lead.is_behind();
        }
    }

    pub(crate) fn end(&mut self, input: usize) {
        match input {
            0 => self.input_0_ended = true,
            i => self.overlays[i - 1].ended = true,
        }
    }

    /// Composited frames emitted so far.
    pub(crate) fn emitted(&self) -> u64 {
        self.emitted
    }

    /// The sequence number for the frame being emitted, advancing the counter.
    pub(crate) fn next_sequence(&mut self) -> u64 {
        let seq = self.emitted;
        self.emitted += 1;
        seq
    }
}

/// Promote each overlay's canvases that are due at the input-0 frame `base`.
fn advance_overlays<P>(overlays: &mut [OverlaySlot<P>], base: &Picture<P>) {
    for slot in overlays {
        slot.advance_to(base.timing.pts_ns, base.segment.as_ref());
    }
}

#[derive(Debug)]
pub(crate) struct CompositorCanvas<P> {
    pub(crate) out_w: u32,
    pub(crate) out_h: u32,
    pub(crate) format: RawVideoFormat,
    pub(crate) framerate_q16: u32,
    pub(crate) pads: Vec<CompositorPad>,
    pub(crate) background: [u8; 4],
    pub(crate) state: CompositorState<P>,
    // input 0's colorimetry, which the inputs are mixed in and the output carries
    pub(crate) colorimetry: Colorimetry,
    announced_output: Option<Caps>,
    // output frames carry input 0's pts, so a paced sink needs input 0's segment
    last_segment: Option<Segment>,
}

impl<P> CompositorCanvas<P> {
    pub(crate) fn new(
        out_w: u32,
        out_h: u32,
        format: RawVideoFormat,
        pads: Vec<CompositorPad>,
    ) -> Self {
        assert!(!pads.is_empty(), "a compositor needs at least one input");
        let inputs = pads.len();
        Self {
            out_w,
            out_h,
            format,
            framerate_q16: 30 << 16,
            pads,
            background: [0, 0, 0, 255],
            state: CompositorState::new(inputs),
            colorimetry: Colorimetry::UNKNOWN,
            announced_output: None,
            last_segment: None,
        }
    }

    pub(crate) fn output(&self) -> Caps {
        Caps::RawVideo {
            format: self.format,
            width: Dim::Fixed(self.out_w),
            height: Dim::Fixed(self.out_h),
            framerate: Rate::Fixed(self.framerate_q16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: self.colorimetry,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    /// Every input with pixels for this output frame, in paint order: input 0 is
    /// `base`, the others contribute the canvas in force.
    pub(crate) fn layers<'a>(
        &'a self,
        base: &'a Picture<P>,
    ) -> impl Iterator<Item = (usize, &'a Picture<P>)> {
        paint_order(&self.pads)
            .into_iter()
            .filter_map(move |input| {
                let picture = match input {
                    0 => base,
                    _ => self.state.latest(input)?,
                };
                Some((input, picture))
            })
    }

    pub(crate) fn tick_interval_ns(&self) -> Option<u64> {
        match self.state.hold_enabled() {
            true => framerate_q16_period_ns(self.framerate_q16),
            false => None,
        }
    }

    // `None` when `name` is not a canvas or pad property
    pub(crate) fn set_property(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        if let Some(applied) = set_pad_property(&mut self.pads, name, value) {
            return Some(applied);
        }
        let applied = match name {
            "width" => dim_property(value).map(|width| self.out_w = width),
            "height" => dim_property(value).map(|height| self.out_h = height),
            "framerate" => framerate_property(value).map(|rate| self.framerate_q16 = rate),
            "background-color" => color_property(value).map(|color| self.background = color),
            "timed-output" => value
                .as_bool()
                .ok_or(PropError::Type)
                .map(|hold| self.state.set_hold(hold)),
            _ => return None,
        };
        Some(applied)
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some(value) = pad_property(&self.pads, name) {
            return Some(value);
        }
        Some(match name {
            "width" => PropValue::Uint(self.out_w as u64),
            "height" => PropValue::Uint(self.out_h as u64),
            "framerate" => {
                let (num, den) = framerate_q16_to_fraction(self.framerate_q16);
                PropValue::Fraction(num as i32, den as i32)
            }
            "background-color" => color_value(self.background),
            "timed-output" => PropValue::Bool(self.state.hold_enabled()),
            _ => return None,
        })
    }

    // negotiation runs before any input is configured, so downstream first saw unknown colorimetry
    async fn announce_output(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if self.colorimetry == Colorimetry::UNKNOWN {
            return Ok(());
        }
        let caps = self.output();
        if self.announced_output.as_ref() == Some(&caps) {
            return Ok(());
        }
        out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
        self.announced_output = Some(caps);
        Ok(())
    }
}

pub(crate) trait CompositorBackend {
    type Payload;

    fn canvas(&mut self) -> &mut CompositorCanvas<Self::Payload>;

    // the input geometry `caps` carries, an error when this compositor cannot take them
    fn accept_input(&mut self, input: usize, caps: &Caps) -> Result<(u32, u32), G2gError>;

    async fn payload(&mut self, input: usize, frame: Frame) -> Result<Self::Payload, G2gError>;

    fn compose_frame<'a>(
        &'a mut self,
        base: &'a Picture<Self::Payload>,
    ) -> Pin<Box<dyn Future<Output = Result<Frame, G2gError>> + 'a>>;
}

pub(crate) fn configure_compositor_input<B: CompositorBackend>(
    backend: &mut B,
    input: usize,
    caps: &Caps,
) -> Result<ConfigureOutcome, G2gError> {
    let (width, height) = backend.accept_input(input, caps)?;
    let canvas = backend.canvas();
    if let (0, Caps::RawVideo { colorimetry, .. }) = (input, caps) {
        canvas.colorimetry = *colorimetry;
    }
    canvas.state.set_geometry(input, width, height);
    Ok(ConfigureOutcome::Accepted)
}

async fn emit_due<B: CompositorBackend>(
    backend: &mut B,
    out: &mut dyn OutputSink,
) -> Result<(), G2gError> {
    while let Some(due) = backend.canvas().state.take_due() {
        let base = match due {
            BaseItem::Frame(base) => base,
            BaseItem::Segment(segment) => {
                out.push(PipelinePacket::Segment(segment)).await?;
                continue;
            }
        };
        let frame = backend.compose_frame(&base).await?;
        backend.canvas().state.record_emitted(base);
        out.push(PipelinePacket::DataFrame(frame)).await?;
    }
    Ok(())
}

pub(crate) async fn process_compositor_packet<B: CompositorBackend>(
    backend: &mut B,
    input: usize,
    packet: PipelinePacket,
    out: &mut dyn OutputSink,
) -> Result<(), G2gError> {
    match packet {
        PipelinePacket::DataFrame(frame) => {
            let timing = frame.timing;
            let payload = backend.payload(input, frame).await?;
            backend.canvas().state.ingest(input, timing, payload)?;
            backend.canvas().announce_output(out).await?;
            emit_due(backend, out).await?;
        }
        // input 0 delivered nothing for a whole output period, so its last frame goes out again over the current overlays
        PipelinePacket::Tick => {
            let period = frame_period_ns(backend.canvas().framerate_q16);
            if let Some(base) = backend.canvas().state.take_tick_due(period) {
                let frame = backend.compose_frame(&base).await?;
                backend.canvas().state.retain(base);
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }
        }
        PipelinePacket::CapsChanged(caps) => {
            configure_compositor_input(backend, input, &caps)?;
        }
        PipelinePacket::Flush => {
            let canvas = backend.canvas();
            if input == 0 {
                canvas.last_segment = None;
            }
            canvas.state.flush(input);
            // output frames carry input 0's timestamps
            if input == 0 {
                out.push(PipelinePacket::Flush).await?;
            }
        }
        PipelinePacket::Segment(segment) => {
            let canvas = backend.canvas();
            if input != 0 {
                canvas.state.follow_segment(input, segment);
            } else if canvas.last_segment.replace(segment) != Some(segment) {
                canvas.state.follow_segment(input, segment);
                emit_due(backend, out).await?;
            }
        }
        // the runner sends the merged Eos
        PipelinePacket::Eos => {
            backend.canvas().state.end(input);
            emit_due(backend, out).await?;
        }
        _ => {}
    }
    Ok(())
}

impl Compositor {
    /// A compositor producing an `out_w` x `out_h` RGBA8 canvas at 30 fps, with
    /// one `CompositorPad` per input (input 0 is the timing driver). Panics if
    /// `pads` is empty.
    pub fn new(out_w: u32, out_h: u32, pads: Vec<CompositorPad>) -> Self {
        Self {
            canvas: CompositorCanvas::new(out_w, out_h, RawVideoFormat::Rgba8, pads),
        }
    }

    /// Set the output framerate in nominal fps (stored Q16). This labels the
    /// output caps; the emit cadence follows input 0's frames. To resample the
    /// output to a different constant rate, put a `VideoRate` downstream
    /// (`compositor ! videorate`), which repeats / drops to the target rate off
    /// the per-frame PTS the compositor stamps.
    pub fn with_framerate(mut self, fps: u32) -> Self {
        self.canvas.framerate_q16 =
            framerate_q16_from_fraction(fps, 1).expect("fps fits the Q16 framerate range");
        self
    }

    /// Set the output (and required input) pixel format. Every input must arrive
    /// in this format (put a `VideoConvert` upstream otherwise), so a YUV mix
    /// composites planar without an RGBA round-trip. Supports RGBA8 (the default)
    /// and 8-bit NV12 / I420 / I422 / I444; panics on any other format.
    pub fn with_format(mut self, format: RawVideoFormat) -> Self {
        let ok = matches!(format, RawVideoFormat::Rgba8)
            || (format.bytes_per_sample() == 1
                && format.alpha_plane().is_none()
                && (matches!(format, RawVideoFormat::Nv12) || format.is_planar_yuv()));
        assert!(
            ok,
            "Compositor supports RGBA8 and 8-bit NV12/I420/I422/I444, got {format:?}"
        );
        self.canvas.format = format;
        self
    }

    /// Set the RGBA8 background the inputs composite over (default opaque black).
    /// Shows wherever no input covers the canvas.
    pub fn with_background(mut self, rgba: [u8; 4]) -> Self {
        self.canvas.background = rgba;
        self
    }

    /// Keep emitting at the output framerate while input 0 stalls: the last
    /// composited input-0 frame is held and re-emitted once per frame period
    /// (zero-order-hold), each time re-composited with the overlays as they stand,
    /// so a live overlay keeps animating over a frozen background. Off by default.
    ///
    /// Needs a pipeline clock that can sleep on a deadline (any
    /// [`AsyncClock`](g2g_core::AsyncClock), which is what the runner turns into the
    /// arm's timer): the element declares the period through
    /// [`tick_interval_ns`](MultiInputElement::tick_interval_ns) and emits on the
    /// [`PipelinePacket::Tick`] it gets back. Against a clock that only tells time
    /// it behaves exactly as it does without this.
    pub fn with_timed_output(mut self) -> Self {
        self.canvas.state.set_hold(true);
        self
    }

    /// Number of composited frames emitted so far (one per input-0 frame).
    pub fn emitted(&self) -> u64 {
        self.canvas.state.emitted()
    }

    /// The format the compositor accepts on every input, at any geometry.
    fn accepted(&self) -> Caps {
        Caps::RawVideo {
            format: self.canvas.format,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    /// Composite onto a fresh background-filled canvas in z-order. Input 0 uses
    /// `base0` (the frame currently driving output); every other input uses its
    /// latest cached frame. Dispatches to the packed (RGBA) or planar (YUV) path
    /// by the output format.
    fn compose(&self, base0: &Picture<Box<[u8]>>) -> Box<[u8]> {
        match self.canvas.format {
            RawVideoFormat::Rgba8 | RawVideoFormat::Bgra8 => self.compose_packed(base0),
            _ => self.compose_planar(base0),
        }
    }

    /// Packed RGBA compositing: source-over with per-pixel source alpha.
    fn compose_packed(&self, base0: &Picture<Box<[u8]>>) -> Box<[u8]> {
        let (cw, ch) = (self.canvas.out_w as usize, self.canvas.out_h as usize);
        let mut canvas = vec![0u8; cw * ch * 4];
        for px in canvas.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&self.canvas.background);
        }
        for (i, picture) in self.canvas.layers(base0) {
            let (w, h) = picture.size;
            let src = &picture.payload;
            let pad = self.canvas.pads[i];
            let (sw, sh) = (w as usize, h as usize);
            let rect = pad.dest_rect(w, h);
            let (dw, dh) = (rect.width as usize, rect.height as usize);
            let paint = match pad.operator {
                CompositorOperator::Source => source_px,
                CompositorOperator::Over => blend_px,
            };
            if (dw, dh) == (sw, sh) {
                blend_over(
                    &mut canvas,
                    cw,
                    ch,
                    src,
                    sw,
                    sh,
                    rect.x,
                    rect.y,
                    pad.alpha,
                    paint,
                );
            } else {
                blend_over_scaled(
                    &mut canvas,
                    cw,
                    ch,
                    src,
                    sw,
                    sh,
                    rect.x,
                    rect.y,
                    dw,
                    dh,
                    pad.alpha,
                    paint,
                );
            }
        }
        canvas.into_boxed_slice()
    }

    /// Planar / semi-planar YUV compositing: each plane (Y, then the two chroma
    /// planes at the format's subsampling) is blended independently with the
    /// scalar per-pad alpha, so a YUV mix needs no RGBA round-trip. Overlay
    /// positions and sizes are aligned to even for the subsampled chroma.
    fn compose_planar(&self, base0: &Picture<Box<[u8]>>) -> Box<[u8]> {
        let (w, h) = (self.canvas.out_w as usize, self.canvas.out_h as usize);
        let mut canvas =
            vec![0u8; frame_byte_size(self.canvas.format, self.canvas.out_w, self.canvas.out_h)];

        let dst_chans = channels(self.canvas.format, w, h);
        let bg = rgba_to_yuv(
            self.canvas.background,
            &YuvRgbMatrix::new(self.canvas.colorimetry),
        );
        for (chan, &val) in dst_chans.iter().zip(bg.iter()) {
            fill_channel(&mut canvas, chan, val);
        }

        for (i, picture) in self.canvas.layers(base0) {
            let (sw, sh) = picture.size;
            let src = &picture.payload;
            let pad = self.canvas.pads[i];
            let src_chans = channels(self.canvas.format, sw as usize, sh as usize);
            // even-align so a subsampled plane's placement stays on a chroma
            // sample (harmless for the full-res luma plane).
            let rect = pad.dest_rect(sw, sh);
            let (x0, y0) = (rect.x & !1, rect.y & !1);
            let scaled = pad
                .size
                .map(|_| ((rect.width & !1) as usize, (rect.height & !1) as usize));
            // gst's compositor copies planar YUV under the source operator, ignoring pad alpha
            let alpha = match pad.operator {
                CompositorOperator::Source => 255,
                CompositorOperator::Over => pad.alpha,
            };
            for (dc, sc) in dst_chans.iter().zip(src_chans.iter()) {
                let (cx, cy) = (x0 >> dc.hs, y0 >> dc.vs);
                match scaled {
                    None => blend_channel(&mut canvas, dc, src, sc, cx, cy, alpha),
                    Some((dw, dh)) => blend_channel_scaled(
                        &mut canvas,
                        dc,
                        src,
                        sc,
                        cx,
                        cy,
                        dw >> dc.hs,
                        dh >> dc.vs,
                        alpha,
                    ),
                }
            }
        }
        canvas.into_boxed_slice()
    }
}

/// Alpha-blend a `sw` x `sh` RGBA8 source onto a `cw` x `ch` RGBA8 canvas with
/// its top-left at `(x0, y0)` (may be negative), modulating source alpha by
/// `galpha`. Straight "source-over" compositing, integer math; pixels outside
/// the canvas are clipped. The arguments are the canvas + source geometry and
/// the placement: a flat parameter list keeps this inner loop allocation-free.
pub(crate) type PixelPaint = fn(&mut [u8], usize, [u8; 4], u8);

#[allow(clippy::too_many_arguments)]
fn blend_over(
    canvas: &mut [u8],
    cw: usize,
    ch: usize,
    src: &[u8],
    sw: usize,
    sh: usize,
    x0: i32,
    y0: i32,
    galpha: u8,
    paint: PixelPaint,
) {
    let columns = visible(x0, sw, cw);
    for sy in visible(y0, sh, ch) {
        let dy = (y0 + sy as i32) as usize;
        for sx in columns.clone() {
            let s = (sy * sw + sx) * 4;
            let d = (dy * cw + (x0 + sx as i32) as usize) * 4;
            let px = [src[s], src[s + 1], src[s + 2], src[s + 3]];
            paint(canvas, d, px, galpha);
        }
    }
}

/// The indices of a `extent`-long run placed at `origin` that land inside
/// `0..limit`, so a blit clips once instead of per pixel.
fn visible(origin: i32, extent: usize, limit: usize) -> core::ops::Range<usize> {
    let start = (-(origin as i64)).clamp(0, extent as i64) as usize;
    let end = (limit as i64 - origin as i64).clamp(0, extent as i64) as usize;
    start..end.max(start)
}

/// Alpha-blend a `sw` x `sh` RGBA8 source onto the canvas, resampled (bilinear)
/// to a `dw` x `dh` rectangle with its top-left at `(x0, y0)`. Same source-over
/// math as [`blend_over`], sampled as `videoscale` does. Pixels outside the
/// canvas are clipped.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blend_over_scaled(
    canvas: &mut [u8],
    cw: usize,
    ch: usize,
    src: &[u8],
    sw: usize,
    sh: usize,
    x0: i32,
    y0: i32,
    dw: usize,
    dh: usize,
    galpha: u8,
    paint: PixelPaint,
) {
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return;
    }
    let columns = visible(x0, dw, cw);
    let source_columns: Vec<_> = columns.clone().map(|x| map_axis(x, dw, sw)).collect();
    for ddy in visible(y0, dh, ch) {
        let (top, bottom, fy) = map_axis(ddy, dh, sh);
        let (top, bottom) = (top * sw, bottom * sw);
        let row = (i64::from(y0) + ddy as i64) as usize * cw;
        for (ddx, &(left, right, fx)) in columns.clone().zip(&source_columns) {
            let mut px = [0u8; 4];
            for (c, out) in px.iter_mut().enumerate() {
                let at = |x: usize, y: usize| src[(y + x) * 4 + c];
                *out = bilerp(
                    at(left, top),
                    at(right, top),
                    at(left, bottom),
                    at(right, bottom),
                    fx,
                    fy,
                );
            }
            let d = (row + (i64::from(x0) + ddx as i64) as usize) * 4;
            paint(canvas, d, px, galpha);
        }
    }
}

/// One output/source plane of a YUV frame, addressed uniformly across NV12
/// (interleaved chroma, `stride == 2`) and the fully-planar family (`stride == 1`).
/// `hs` / `vs` are this plane's subsampling shift relative to luma.
#[derive(Debug, Clone, Copy)]
struct Chan {
    /// Byte offset of the plane's first sample.
    base: usize,
    /// Plane dimensions in samples.
    w: usize,
    h: usize,
    /// Bytes between successive samples in a row (2 for NV12 chroma, else 1).
    stride: usize,
    /// Byte offset of this channel within an interleaved sample (V in NV12 = 1).
    off: usize,
    /// Subsampling shift relative to luma (1 = half-resolution, 0 = full).
    hs: u32,
    vs: u32,
}

/// The Y, U, V plane layout of `format` at `w x h`. Handles NV12's interleaved
/// chroma and the fully-planar formats through the shared `pixel` helpers.
fn channels(format: RawVideoFormat, w: usize, h: usize) -> [Chan; 3] {
    match format {
        RawVideoFormat::Nv12 => {
            let (base, _, ch) = tight_plane(format, 1, w, h).expect("negotiated NV12 geometry");
            let (cw, _) = chroma_420_size(w, h);
            [
                Chan {
                    base: 0,
                    w,
                    h,
                    stride: 1,
                    off: 0,
                    hs: 0,
                    vs: 0,
                },
                Chan {
                    base,
                    w: cw,
                    h: ch,
                    stride: 2,
                    off: 0,
                    hs: 1,
                    vs: 1,
                },
                Chan {
                    base,
                    w: cw,
                    h: ch,
                    stride: 2,
                    off: 1,
                    hs: 1,
                    vs: 1,
                },
            ]
        }
        _ => {
            let p = planar_planes(format, w, h);
            let (hs, vs) = format.chroma_shift().expect("planar YUV");
            [
                Chan {
                    base: p[0].0,
                    w: p[0].1,
                    h: p[0].2,
                    stride: 1,
                    off: 0,
                    hs: 0,
                    vs: 0,
                },
                Chan {
                    base: p[1].0,
                    w: p[1].1,
                    h: p[1].2,
                    stride: 1,
                    off: 0,
                    hs,
                    vs,
                },
                Chan {
                    base: p[2].0,
                    w: p[2].1,
                    h: p[2].2,
                    stride: 1,
                    off: 0,
                    hs,
                    vs,
                },
            ]
        }
    }
}

/// The RGBA background as `[Y, U, V]` in the output's colorimetry, so the fill
/// matches the samples the inputs carry.
fn rgba_to_yuv(rgba: [u8; 4], matrix: &YuvRgbMatrix) -> [u8; 3] {
    let (y, u, v) = matrix.rgb_to_yuv(rgba[0] as i32, rgba[1] as i32, rgba[2] as i32);
    [y as u8, u as u8, v as u8]
}

/// Fill one plane with a constant sample value.
fn fill_channel(buf: &mut [u8], c: &Chan, val: u8) {
    for y in 0..c.h {
        for x in 0..c.w {
            buf[c.base + (y * c.w + x) * c.stride + c.off] = val;
        }
    }
}

/// Alpha-blend a source plane onto a destination plane at channel-space
/// `(x0, y0)`, with the scalar per-pad `alpha`. Both planes are the same channel
/// of the same format; samples outside the destination are clipped.
#[allow(clippy::too_many_arguments)]
fn blend_channel(dst: &mut [u8], dc: &Chan, src: &[u8], sc: &Chan, x0: i32, y0: i32, alpha: u8) {
    let columns = visible(x0, sc.w, dc.w);
    for sy in visible(y0, sc.h, dc.h) {
        let dy = (y0 + sy as i32) as usize;
        for sx in columns.clone() {
            let s = sc.base + (sy * sc.w + sx) * sc.stride + sc.off;
            let d = dc.base + (dy * dc.w + (x0 + sx as i32) as usize) * dc.stride + dc.off;
            dst[d] = blend_u8(dst[d], src[s], alpha);
        }
    }
}

/// Alpha-blend a source plane onto a destination plane, bilinearly resampled to
/// `dw` x `dh` (channel-space) at `(x0, y0)`, sampled as the packed
/// [`blend_over_scaled`] is; clipped to the destination.
#[allow(clippy::too_many_arguments)]
fn blend_channel_scaled(
    dst: &mut [u8],
    dc: &Chan,
    src: &[u8],
    sc: &Chan,
    x0: i32,
    y0: i32,
    dw: usize,
    dh: usize,
    alpha: u8,
) {
    if sc.w == 0 || sc.h == 0 || dw == 0 || dh == 0 {
        return;
    }
    let source_columns = axis_samples(sc.w, dw, 0);
    let source_rows = axis_samples(sc.h, dh, 0);
    let sample = |x: usize, y: usize| src[sc.base + (y * sc.w + x) * sc.stride + sc.off];
    let columns = visible(x0, dw, dc.w);
    for ddy in visible(y0, dh, dc.h) {
        let (top, bottom, fy) = source_rows[ddy];
        let row = (y0 + ddy as i32) as usize * dc.w;
        for ddx in columns.clone() {
            let (left, right, fx) = source_columns[ddx];
            let v = bilerp(
                sample(left, top),
                sample(right, top),
                sample(left, bottom),
                sample(right, bottom),
                fx,
                fy,
            );
            let d = dc.base + (row + (x0 + ddx as i32) as usize) * dc.stride + dc.off;
            dst[d] = blend_u8(dst[d], v, alpha);
        }
    }
}

impl MultiInputElement for Compositor {
    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Video compositor",
            "Filter/Editing/Video",
            "Composites several video inputs onto one timed output canvas",
            crate::AARON_BOXER,
        )
    }
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Blits on the CPU, so every pad takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        self.canvas.pads.len()
    }

    /// Only with timed output on: the arm then ticks once per output frame period,
    /// which is when a zero-order-hold frame may be due.
    fn tick_interval_ns(&self) -> Option<u64> {
        self.canvas.tick_interval_ns()
    }

    fn properties(&self) -> &'static [PropertySpec] {
        COMPOSITOR_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(applied) = self.canvas.set_property(name, &value) {
            return applied;
        }
        if name != "format" {
            return Err(PropError::Unknown);
        }
        self.canvas.format = match value.as_str().ok_or(PropError::Type)? {
            "rgba" | "RGBA" | "rgba8" => RawVideoFormat::Rgba8,
            "nv12" | "NV12" => RawVideoFormat::Nv12,
            "i420" | "I420" => RawVideoFormat::I420,
            "i422" | "I422" => RawVideoFormat::I422,
            "i444" | "I444" => RawVideoFormat::I444,
            _ => return Err(PropError::Value),
        };
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some(value) = self.canvas.get_property(name) {
            return Some(value);
        }
        (name == "format").then(|| {
            PropValue::Str(
                match self.canvas.format {
                    RawVideoFormat::Nv12 => "nv12",
                    RawVideoFormat::I420 => "i420",
                    RawVideoFormat::I422 => "i422",
                    RawVideoFormat::I444 => "i444",
                    _ => "rgba",
                }
                .into(),
            )
        })
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        upstream_caps.intersect(&self.accepted())
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(self.accepted()))
    }

    fn caps_constraint_for_output(&self) -> Result<CapsConstraint<'_>, G2gError> {
        Ok(CapsConstraint::Produces(CapsSet::one(self.canvas.output())))
    }

    fn configure_pipeline(
        &mut self,
        input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        configure_compositor_input(self, input, absolute_caps)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(self.canvas.output())
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(process_compositor_packet(self, input, packet, out))
    }
}

impl CompositorBackend for Compositor {
    type Payload = Box<[u8]>;

    fn canvas(&mut self) -> &mut CompositorCanvas<Box<[u8]>> {
        &mut self.canvas
    }

    fn accept_input(&mut self, _input: usize, caps: &Caps) -> Result<(u32, u32), G2gError> {
        match caps {
            Caps::RawVideo {
                format,
                width: Dim::Fixed(width),
                height: Dim::Fixed(height),
                ..
            } if *format == self.canvas.format => Ok((*width, *height)),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    async fn payload(&mut self, input: usize, frame: Frame) -> Result<Box<[u8]>, G2gError> {
        let (w, h) = self
            .canvas
            .state
            .geometry(input)
            .ok_or(G2gError::NotConfigured)?;
        let source = frame
            .domain
            .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
        let need = frame_byte_size(self.canvas.format, w, h);
        source
            .get(..need)
            .map(Into::into)
            .ok_or(G2gError::CapsMismatch)
    }

    fn compose_frame<'a>(
        &'a mut self,
        base: &'a Picture<Box<[u8]>>,
    ) -> Pin<Box<dyn Future<Output = Result<Frame, G2gError>> + 'a>> {
        let canvas = self.compose(base);
        let frame = Frame {
            domain: MemoryDomain::System(SystemSlice::from_boxed(canvas)),
            timing: base.timing,
            sequence: self.canvas.state.next_sequence(),
            meta: Default::default(),
        };
        Box::pin(core::future::ready(Ok(frame)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::runtime::block_on;
    use g2g_core::PushOutcome;

    /// One output frame period at the default 30 fps.
    const PERIOD_NS: u64 = 1_000_000_000 * 65536 / (30 << 16);

    /// Captures what a compositor emits.
    #[derive(Default)]
    struct FrameSink {
        frames: Vec<Frame>,
    }

    impl OutputSink for FrameSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            core::task::Poll::Ready({
                if let PipelinePacket::DataFrame(frame) = packet {
                    self.frames.push(frame);
                }
                Ok(PushOutcome::Accepted)
            })
        }
    }

    fn rgba_caps(w: u32, h: u32) -> Caps {
        Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    fn data(bytes: Vec<u8>, pts_ns: u64) -> PipelinePacket {
        PipelinePacket::DataFrame(Frame::from_system_bytes(
            bytes,
            FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                ..Default::default()
            },
            0,
        ))
    }

    /// A timed-output 4x4 compositor with a 2x2 overlay pad on top, both inputs
    /// configured.
    fn timed_pair() -> Compositor {
        let mut comp = Compositor::new(
            4,
            4,
            Vec::from([
                CompositorPad::at(0, 0),
                CompositorPad::at(0, 0).with_zorder(1),
            ]),
        )
        .with_timed_output();
        comp.configure_pipeline(0, &rgba_caps(4, 4)).unwrap();
        comp.configure_pipeline(1, &rgba_caps(2, 2)).unwrap();
        comp
    }

    fn solid(w: usize, h: usize, rgba: [u8; 4]) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * 4);
        for _ in 0..w * h {
            v.extend_from_slice(&rgba);
        }
        v
    }

    /// Seed an overlay input's cached latest frame, as a delivered frame would.
    /// Deliver one frame on `input` and bring the overlays into force at pts 0,
    /// which is what `take_due` does for the frame it releases. These tests call
    /// `compose` directly, so they do that step themselves.
    fn seed(comp: &mut Compositor, input: usize, bytes: Vec<u8>) {
        let state = &mut comp.canvas.state;
        state
            .ingest(input, FrameTiming::default(), bytes.into())
            .unwrap();
        state.overlays[input - 1].advance_to(0, None);
    }

    fn composed(comp: &Compositor, base: &[u8]) -> Box<[u8]> {
        comp.compose(&Picture {
            payload: base.into(),
            size: comp.canvas.state.geometry(0).unwrap(),
            timing: FrameTiming::default(),
            segment: None,
        })
    }

    fn px(buf: &[u8], cw: usize, x: usize, y: usize) -> [u8; 4] {
        let i = (y * cw + x) * 4;
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    }

    #[test]
    fn opaque_overlay_replaces_destination() {
        // 4x4 red canvas-fill, then a 2x2 opaque blue square at (1,1).
        let mut canvas = solid(4, 4, [255, 0, 0, 255]);
        let blue = solid(2, 2, [0, 0, 255, 255]);
        blend_over(&mut canvas, 4, 4, &blue, 2, 2, 1, 1, 255, blend_px);
        assert_eq!(
            px(&canvas, 4, 0, 0),
            [255, 0, 0, 255],
            "outside the square stays red"
        );
        assert_eq!(
            px(&canvas, 4, 1, 1),
            [0, 0, 255, 255],
            "square is fully blue"
        );
        assert_eq!(px(&canvas, 4, 2, 2), [0, 0, 255, 255], "square corner blue");
        assert_eq!(
            px(&canvas, 4, 3, 3),
            [255, 0, 0, 255],
            "beyond the square stays red"
        );
    }

    #[test]
    fn half_alpha_blends_halfway() {
        // Blue over red at 50% alpha -> roughly (128, 0, 128).
        let mut canvas = solid(2, 2, [255, 0, 0, 255]);
        let blue = solid(2, 2, [0, 0, 255, 255]);
        blend_over(&mut canvas, 2, 2, &blue, 2, 2, 0, 0, 128, blend_px);
        let p = px(&canvas, 2, 0, 0);
        assert!((p[0] as i32 - 127).abs() <= 2, "red ~half: {}", p[0]);
        assert_eq!(p[1], 0);
        assert!((p[2] as i32 - 128).abs() <= 2, "blue ~half: {}", p[2]);
        assert_eq!(p[3], 255, "canvas stays opaque");
    }

    #[test]
    fn negative_offset_clips_to_canvas() {
        // A 4x4 green source placed at (-2,-2): only its bottom-right 2x2 lands.
        let mut canvas = solid(4, 4, [0, 0, 0, 255]);
        let green = solid(4, 4, [0, 255, 0, 255]);
        blend_over(&mut canvas, 4, 4, &green, 4, 4, -2, -2, 255, blend_px);
        assert_eq!(px(&canvas, 4, 0, 0), [0, 255, 0, 255], "top-left now green");
        assert_eq!(
            px(&canvas, 4, 1, 1),
            [0, 255, 0, 255],
            "still in the clipped region"
        );
        assert_eq!(
            px(&canvas, 4, 2, 2),
            [0, 0, 0, 255],
            "beyond the source stays black"
        );
    }

    #[test]
    fn scaled_blend_upsamples_a_solid_source() {
        // A 2x2 blue source scaled into a 4x4 region at (1,1) on a 6x6 red
        // canvas: the whole region is blue (uniform bilinear is exact), the
        // border stays red.
        let mut canvas = solid(6, 6, [255, 0, 0, 255]);
        let blue = solid(2, 2, [0, 0, 255, 255]);
        blend_over_scaled(&mut canvas, 6, 6, &blue, 2, 2, 1, 1, 4, 4, 255, blend_px);
        assert_eq!(px(&canvas, 6, 0, 0), [255, 0, 0, 255], "border stays red");
        assert_eq!(
            px(&canvas, 6, 1, 1),
            [0, 0, 255, 255],
            "region top-left blue"
        );
        assert_eq!(
            px(&canvas, 6, 4, 4),
            [0, 0, 255, 255],
            "region bottom-right blue"
        );
        assert_eq!(
            px(&canvas, 6, 5, 5),
            [255, 0, 0, 255],
            "beyond the region red"
        );
    }

    #[test]
    fn a_clipped_scaled_blend_matches_videoscale() {
        const SOURCE: (usize, usize) = (3, 2);
        const SCALED: (usize, usize) = (5, 4);
        const CANVAS: usize = 4;
        const ORIGIN: (i32, i32) = (-1, 1);
        let source: Vec<u8> = (0..SOURCE.0 * SOURCE.1)
            .flat_map(|i| [(i * 40) as u8, (200 - i * 30) as u8, (i * 7) as u8, u8::MAX])
            .collect();
        let scaled = crate::videoscale::scale(
            &source,
            RawVideoFormat::Rgba8,
            crate::videoscale::ScaleMethod::Bilinear,
            SOURCE.0,
            SOURCE.1,
            SCALED.0,
            SCALED.1,
        );
        let mut canvas = vec![0u8; CANVAS * CANVAS * 4];
        blend_over_scaled(
            &mut canvas,
            CANVAS,
            CANVAS,
            &source,
            SOURCE.0,
            SOURCE.1,
            ORIGIN.0,
            ORIGIN.1,
            SCALED.0,
            SCALED.1,
            u8::MAX,
            blend_px,
        );
        for y in 0..CANVAS {
            for x in 0..CANVAS {
                let (sx, sy) = (x as i32 - ORIGIN.0, y as i32 - ORIGIN.1);
                let inside =
                    (0..SCALED.0 as i32).contains(&sx) && (0..SCALED.1 as i32).contains(&sy);
                let expected = match inside {
                    true => px(&scaled, SCALED.0, sx as usize, sy as usize),
                    false => [0; 4],
                };
                assert_eq!(px(&canvas, CANVAS, x, y), expected, "({x}, {y})");
            }
        }
    }

    #[test]
    fn pad_with_size_downscales_overlay_into_the_inset() {
        // Background 8x8 red; a native 4x4 green overlay scaled down to a 2x2
        // inset at (2,2). The inset is green, everything else red.
        let mut comp = Compositor::new(
            8,
            8,
            Vec::from([
                CompositorPad::at(0, 0),
                CompositorPad::at(2, 2).with_zorder(1).with_size(2, 2),
            ]),
        );
        comp.canvas.state.set_geometry(0, 8, 8);
        comp.canvas.state.set_geometry(1, 4, 4); // native overlay geometry
        let red = solid(8, 8, [255, 0, 0, 255]);
        seed(&mut comp, 1, solid(4, 4, [0, 255, 0, 255]));
        let out = composed(&comp, &red);
        assert_eq!(px(&out, 8, 0, 0), [255, 0, 0, 255], "background red");
        assert_eq!(px(&out, 8, 2, 2), [0, 255, 0, 255], "inset top-left green");
        assert_eq!(
            px(&out, 8, 3, 3),
            [0, 255, 0, 255],
            "inset bottom-right green"
        );
        assert_eq!(
            px(&out, 8, 4, 4),
            [255, 0, 0, 255],
            "beyond the 2x2 inset red"
        );
    }

    #[test]
    fn background_shows_where_no_input_covers() {
        // A 4x4 canvas with a blue background; input 0 is a 2x2 green frame at
        // (0,0), so only the top-left quarter is green, the rest the background.
        let mut comp = Compositor::new(4, 4, Vec::from([CompositorPad::at(0, 0)]))
            .with_background([0, 0, 255, 255]);
        comp.canvas.state.set_geometry(0, 2, 2);
        let out = composed(&comp, &solid(2, 2, [0, 255, 0, 255]));
        assert_eq!(
            px(&out, 4, 0, 0),
            [0, 255, 0, 255],
            "input 0 paints its 2x2"
        );
        assert_eq!(
            px(&out, 4, 3, 3),
            [0, 0, 255, 255],
            "uncovered area is the background"
        );
        // The default background stays opaque black.
        let mut def = Compositor::new(4, 4, Vec::from([CompositorPad::at(0, 0)]));
        def.canvas.state.set_geometry(0, 2, 2);
        let out = composed(&def, &solid(2, 2, [0, 255, 0, 255]));
        assert_eq!(
            px(&out, 4, 3, 3),
            [0, 0, 0, 255],
            "default background opaque black"
        );
    }

    #[test]
    fn zorder_paints_higher_last() {
        // Two full-canvas pads at the same position; the higher z-order wins.
        let mut comp = Compositor::new(
            2,
            2,
            Vec::from([
                CompositorPad::at(0, 0).with_zorder(1),
                CompositorPad::at(0, 0).with_zorder(5),
            ]),
        );
        comp.canvas.state.set_geometry(0, 2, 2);
        comp.canvas.state.set_geometry(1, 2, 2);
        let red = solid(2, 2, [255, 0, 0, 255]);
        seed(&mut comp, 1, solid(2, 2, [0, 0, 255, 255]));
        // input 0 (red) is passed as the base; input 1 (blue) has higher z-order.
        let out = composed(&comp, &red);
        assert_eq!(
            px(&out, 2, 0, 0),
            [0, 0, 255, 255],
            "z=5 (blue) painted over z=1 (red)"
        );
    }

    /// A solid YUV frame of the given format at `w x h`, every plane filled flat.
    fn solid_yuv(format: RawVideoFormat, w: usize, h: usize, yuv: [u8; 3]) -> Vec<u8> {
        let mut buf = vec![0u8; frame_byte_size(format, w as u32, h as u32)];
        let chans = channels(format, w, h);
        for (c, &v) in chans.iter().zip(yuv.iter()) {
            fill_channel(&mut buf, c, v);
        }
        buf
    }

    /// Read the Y (c=0), U (c=1), or V (c=2) sample under luma pixel `(x, y)`.
    fn yuv_at(
        buf: &[u8],
        format: RawVideoFormat,
        w: usize,
        h: usize,
        c: usize,
        x: usize,
        y: usize,
    ) -> u8 {
        let ch = channels(format, w, h)[c];
        let (cx, cy) = (x >> ch.hs, y >> ch.vs);
        buf[ch.base + (cy * ch.w + cx) * ch.stride + ch.off]
    }

    #[test]
    fn nv12_opaque_overlay_replaces_all_planes() {
        // 8x8 NV12 base (Y50/U60/V70); a 4x4 opaque overlay (Y200/U100/V150) at
        // (2,2). Y and both chroma planes take the overlay inside, base outside.
        let mut comp = Compositor::new(
            8,
            8,
            Vec::from([
                CompositorPad::at(0, 0),
                CompositorPad::at(2, 2).with_zorder(1),
            ]),
        )
        .with_format(RawVideoFormat::Nv12);
        comp.canvas.state.set_geometry(0, 8, 8);
        comp.canvas.state.set_geometry(1, 4, 4);
        seed(
            &mut comp,
            1,
            solid_yuv(RawVideoFormat::Nv12, 4, 4, [200, 100, 150]),
        );
        let out = composed(&comp, &solid_yuv(RawVideoFormat::Nv12, 8, 8, [50, 60, 70]));

        let f = RawVideoFormat::Nv12;
        assert_eq!(
            yuv_at(&out, f, 8, 8, 0, 0, 0),
            50,
            "base luma outside overlay"
        );
        assert_eq!(yuv_at(&out, f, 8, 8, 0, 2, 2), 200, "overlay luma inside");
        assert_eq!(yuv_at(&out, f, 8, 8, 1, 2, 2), 100, "overlay U inside");
        assert_eq!(yuv_at(&out, f, 8, 8, 2, 2, 2), 150, "overlay V inside");
        assert_eq!(yuv_at(&out, f, 8, 8, 1, 0, 0), 60, "base U outside");
        assert_eq!(yuv_at(&out, f, 8, 8, 2, 6, 6), 70, "base V beyond overlay");
    }

    #[test]
    fn i420_opaque_overlay_replaces_all_planes() {
        // Same as the NV12 case for the fully-planar I420 layout (separate U/V).
        let mut comp = Compositor::new(
            8,
            8,
            Vec::from([
                CompositorPad::at(0, 0),
                CompositorPad::at(2, 2).with_zorder(1),
            ]),
        )
        .with_format(RawVideoFormat::I420);
        comp.canvas.state.set_geometry(0, 8, 8);
        comp.canvas.state.set_geometry(1, 4, 4);
        seed(
            &mut comp,
            1,
            solid_yuv(RawVideoFormat::I420, 4, 4, [200, 100, 150]),
        );
        let out = composed(&comp, &solid_yuv(RawVideoFormat::I420, 8, 8, [50, 60, 70]));

        let f = RawVideoFormat::I420;
        assert_eq!(yuv_at(&out, f, 8, 8, 0, 2, 2), 200, "overlay luma");
        assert_eq!(yuv_at(&out, f, 8, 8, 1, 2, 2), 100, "overlay U");
        assert_eq!(yuv_at(&out, f, 8, 8, 2, 2, 2), 150, "overlay V");
        assert_eq!(yuv_at(&out, f, 8, 8, 0, 0, 0), 50, "base luma outside");
        assert_eq!(yuv_at(&out, f, 8, 8, 2, 6, 6), 70, "base V beyond overlay");
    }

    #[test]
    fn nv12_half_alpha_blends_luma_halfway() {
        // Overlay Y200 over base Y50 at alpha 128 -> ~125.
        let mut comp = Compositor::new(
            4,
            4,
            Vec::from([
                CompositorPad::at(0, 0),
                CompositorPad::at(0, 0).with_zorder(1).with_alpha(128),
            ]),
        )
        .with_format(RawVideoFormat::Nv12);
        comp.canvas.state.set_geometry(0, 4, 4);
        comp.canvas.state.set_geometry(1, 4, 4);
        seed(
            &mut comp,
            1,
            solid_yuv(RawVideoFormat::Nv12, 4, 4, [200, 128, 128]),
        );
        let out = composed(
            &comp,
            &solid_yuv(RawVideoFormat::Nv12, 4, 4, [50, 128, 128]),
        );
        let y = yuv_at(&out, RawVideoFormat::Nv12, 4, 4, 0, 0, 0);
        assert!(
            (y as i32 - 125).abs() <= 2,
            "half-blended luma ~125, got {y}"
        );
    }

    #[test]
    fn the_source_operator_copies_the_overlay_instead_of_blending() {
        let mut comp = Compositor::new(
            2,
            2,
            Vec::from([
                CompositorPad::at(0, 0),
                CompositorPad::at(0, 0)
                    .with_zorder(1)
                    .with_alpha(128)
                    .with_operator(CompositorOperator::Source),
            ]),
        );
        comp.canvas.state.set_geometry(0, 2, 2);
        comp.canvas.state.set_geometry(1, 2, 2);
        seed(&mut comp, 1, solid(2, 2, [0, 0, 255, 200]));
        let out = composed(&comp, &solid(2, 2, [255, 0, 0, 255]));
        // 200 * 128 / 255, rounded
        assert_eq!(px(&out, 2, 0, 0), [0, 0, 255, 100]);
    }

    #[test]
    fn the_source_operator_copies_planar_yuv_whatever_the_pad_alpha() {
        let mut comp = Compositor::new(
            4,
            4,
            Vec::from([
                CompositorPad::at(0, 0),
                CompositorPad::at(0, 0)
                    .with_zorder(1)
                    .with_alpha(128)
                    .with_operator(CompositorOperator::Source),
            ]),
        )
        .with_format(RawVideoFormat::Nv12);
        comp.canvas.state.set_geometry(0, 4, 4);
        comp.canvas.state.set_geometry(1, 4, 4);
        seed(
            &mut comp,
            1,
            solid_yuv(RawVideoFormat::Nv12, 4, 4, [200, 128, 128]),
        );
        let out = composed(
            &comp,
            &solid_yuv(RawVideoFormat::Nv12, 4, 4, [50, 128, 128]),
        );
        assert_eq!(yuv_at(&out, RawVideoFormat::Nv12, 4, 4, 0, 0, 0), 200);
    }

    #[test]
    fn keep_aspect_ratio_fits_and_centres_the_input_in_the_pad_rectangle() {
        let pad = CompositorPad::at(10, 20)
            .with_size(100, 100)
            .with_sizing_policy(SizingPolicy::KeepAspectRatio);
        let rect = |x, y, width, height| CanvasRect {
            x,
            y,
            width,
            height,
        };
        assert_eq!(pad.dest_rect(200, 100), rect(10, 45, 100, 50));
        assert_eq!(pad.dest_rect(30, 60), rect(35, 20, 50, 100));
        // gst_video_center_rect truncates 100 / 1.5 to 66
        assert_eq!(pad.dest_rect(3, 2), rect(10, 37, 100, 66));
        assert_eq!(
            pad.with_sizing_policy(SizingPolicy::Fill)
                .dest_rect(200, 100),
            rect(10, 20, 100, 100)
        );
    }

    #[test]
    fn an_opaque_odd_size_semi_planar_input_composites_unchanged() {
        let (w, h) = crate::pixel::tests::GEOMETRIES[0];
        let format = RawVideoFormat::Nv12;
        let mut comp =
            Compositor::new(w, h, Vec::from([CompositorPad::at(0, 0)])).with_format(format);
        comp.canvas.state.set_geometry(0, w, h);
        let input: Vec<u8> = (0..format.unpadded_frame_bytes(w, h).unwrap())
            .map(|i| i as u8)
            .collect();
        assert_eq!(*composed(&comp, &input), *input);
    }

    /// The background fill is converted with the output's colorimetry, so an
    /// untagged mix gets limited-range black (Y16), the black the sinks decode
    /// as black, rather than the full-range Y0 that used to leak through as
    /// crushed shadows.
    #[test]
    fn planar_background_fills_uncovered_area() {
        let mut comp = Compositor::new(4, 4, Vec::from([CompositorPad::at(0, 0)]))
            .with_format(RawVideoFormat::Nv12);
        comp.canvas.state.set_geometry(0, 2, 2);
        let out = composed(&comp, &solid_yuv(RawVideoFormat::Nv12, 2, 2, [90, 40, 200]));
        let f = RawVideoFormat::Nv12;
        let black = YuvRgbMatrix::new(Colorimetry::UNKNOWN).rgb_to_yuv(0, 0, 0);
        assert_eq!(yuv_at(&out, f, 4, 4, 0, 0, 0), 90, "input paints its luma");
        assert_eq!(
            yuv_at(&out, f, 4, 4, 0, 3, 3),
            black.0 as u8,
            "uncovered luma is limited-range black"
        );
        assert_eq!(
            yuv_at(&out, f, 4, 4, 1, 3, 3),
            black.1 as u8,
            "uncovered U neutral"
        );
        assert_eq!(
            yuv_at(&out, f, 4, 4, 2, 3, 3),
            black.2 as u8,
            "uncovered V neutral"
        );
    }

    /// A tagged input drives the background convert and the output caps: BT.709
    /// full range moves the black point to 0 and the fill to that matrix, and the
    /// element declares what it produced.
    #[test]
    fn background_and_output_caps_follow_input_colorimetry() {
        let colorimetry = Colorimetry {
            range: g2g_core::ColorRange::Full,
            ..Colorimetry::BT709
        };
        let mut comp = Compositor::new(4, 4, Vec::from([CompositorPad::at(0, 0)]))
            .with_format(RawVideoFormat::Nv12)
            .with_background([255, 0, 0, 255]);
        comp.configure_pipeline(
            0,
            &Caps::RawVideo {
                format: RawVideoFormat::Nv12,
                width: Dim::Fixed(2),
                height: Dim::Fixed(2),
                framerate: Rate::Any,
                interlace: g2g_core::Interlace::Any,
                colorimetry,
                pixel_aspect: g2g_core::PixelAspect::Any,
            },
        )
        .unwrap();

        let Ok(Caps::RawVideo {
            colorimetry: declared,
            ..
        }) = comp.output_caps()
        else {
            panic!("expected raw-video output caps");
        };
        assert_eq!(declared, colorimetry, "the output declares what it mixed");

        let out = composed(&comp, &solid_yuv(RawVideoFormat::Nv12, 2, 2, [90, 40, 200]));
        let f = RawVideoFormat::Nv12;
        let red = YuvRgbMatrix::new(colorimetry).rgb_to_yuv(255, 0, 0);
        assert_eq!(yuv_at(&out, f, 4, 4, 0, 3, 3), red.0 as u8);
        assert_eq!(yuv_at(&out, f, 4, 4, 1, 3, 3), red.1 as u8);
        assert_eq!(yuv_at(&out, f, 4, 4, 2, 3, 3), red.2 as u8);
        assert_ne!(
            red,
            YuvRgbMatrix::new(Colorimetry::UNKNOWN).rgb_to_yuv(255, 0, 0),
            "BT.709 full range differs from the untagged default"
        );
    }

    #[test]
    fn planar_scaled_overlay_downsamples_into_inset() {
        // A native 4x4 solid overlay scaled to a 2x2 inset at (2,2) on an 8x8
        // NV12 base. Uniform source: the inset is exactly the overlay colour.
        let mut comp = Compositor::new(
            8,
            8,
            Vec::from([
                CompositorPad::at(0, 0),
                CompositorPad::at(2, 2).with_zorder(1).with_size(2, 2),
            ]),
        )
        .with_format(RawVideoFormat::Nv12);
        comp.canvas.state.set_geometry(0, 8, 8);
        comp.canvas.state.set_geometry(1, 4, 4);
        seed(
            &mut comp,
            1,
            solid_yuv(RawVideoFormat::Nv12, 4, 4, [200, 100, 150]),
        );
        let out = composed(&comp, &solid_yuv(RawVideoFormat::Nv12, 8, 8, [50, 60, 70]));
        let f = RawVideoFormat::Nv12;
        assert_eq!(
            yuv_at(&out, f, 8, 8, 0, 2, 2),
            200,
            "inset luma is the overlay"
        );
        assert_eq!(
            yuv_at(&out, f, 8, 8, 1, 2, 2),
            100,
            "inset U is the overlay"
        );
        assert_eq!(
            yuv_at(&out, f, 8, 8, 0, 5, 5),
            50,
            "beyond the 2x2 inset is base"
        );
    }

    #[test]
    fn with_format_negotiates_the_chosen_yuv_format() {
        let mut comp = Compositor::new(640, 480, Vec::from([CompositorPad::at(0, 0)]))
            .with_format(RawVideoFormat::Nv12);
        let nv12 = Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert!(
            comp.configure_pipeline(0, &nv12).is_ok(),
            "matching NV12 input accepted"
        );
        // The output caps carry the chosen format.
        assert!(matches!(
            comp.canvas.output(),
            Caps::RawVideo {
                format: RawVideoFormat::Nv12,
                ..
            }
        ));
        // A mismatched (RGBA) input is rejected.
        let rgba = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert!(matches!(
            comp.configure_pipeline(0, &rgba),
            Err(G2gError::CapsMismatch)
        ));
    }

    #[test]
    fn timed_output_declares_the_frame_period_only_when_enabled() {
        let plain = Compositor::new(4, 4, Vec::from([CompositorPad::at(0, 0)]));
        assert_eq!(plain.tick_interval_ns(), None, "off by default");
        let timed = Compositor::new(4, 4, Vec::from([CompositorPad::at(0, 0)])).with_timed_output();
        assert_eq!(timed.tick_interval_ns(), Some(PERIOD_NS), "30 fps period");
        let fast = Compositor::new(4, 4, Vec::from([CompositorPad::at(0, 0)]))
            .with_timed_output()
            .with_framerate(60);
        assert_eq!(
            fast.tick_interval_ns(),
            Some(1_000_000_000 * 65536 / (60 << 16)),
            "the period follows the output framerate"
        );
    }

    #[test]
    fn a_tick_holds_the_last_frame_and_walks_its_clock() {
        let mut comp = timed_pair();
        let mut sink = FrameSink::default();
        block_on(async {
            comp.process(1, data(solid(2, 2, [0, 255, 0, 255]), 0), &mut sink)
                .await
                .unwrap();
            comp.process(0, data(solid(4, 4, [255, 0, 0, 255]), 1_000), &mut sink)
                .await
                .unwrap();
            assert_eq!(sink.frames.len(), 1, "the real frame composited");
            // The first tick closes the period that frame arrived in.
            comp.process(0, PipelinePacket::Tick, &mut sink)
                .await
                .unwrap();
            assert_eq!(sink.frames.len(), 1, "a period with input needs no hold");
            // Two empty periods: one held frame each, the clock walking forward.
            comp.process(0, PipelinePacket::Tick, &mut sink)
                .await
                .unwrap();
            comp.process(0, PipelinePacket::Tick, &mut sink)
                .await
                .unwrap();
        });
        assert_eq!(sink.frames.len(), 3, "one held frame per empty period");
        let pts: Vec<u64> = sink.frames.iter().map(|f| f.timing.pts_ns).collect();
        assert_eq!(pts, [1_000, 1_000 + PERIOD_NS, 1_000 + 2 * PERIOD_NS]);
        assert_eq!(
            sink.frames[1].timing.dts_ns,
            1_000 + PERIOD_NS,
            "dts walks with pts"
        );
        let px = |f: &Frame| f.domain.as_system_slice().unwrap().to_vec();
        assert_eq!(
            px(&sink.frames[1]),
            px(&sink.frames[0]),
            "the held frame is the same composite"
        );
        assert_eq!(
            sink.frames[2].sequence, 2,
            "held frames keep the output sequence flowing"
        );
    }

    #[test]
    fn a_held_frame_picks_up_the_current_overlay() {
        // The payoff: the background is stalled, but a live overlay keeps moving.
        let mut comp = timed_pair();
        let mut sink = FrameSink::default();
        block_on(async {
            comp.process(1, data(solid(2, 2, [0, 255, 0, 255]), 0), &mut sink)
                .await
                .unwrap();
            comp.process(0, data(solid(4, 4, [255, 0, 0, 255]), 0), &mut sink)
                .await
                .unwrap();
            comp.process(1, data(solid(2, 2, [0, 0, 255, 255]), 0), &mut sink)
                .await
                .unwrap();
            for _ in 0..2 {
                comp.process(0, PipelinePacket::Tick, &mut sink)
                    .await
                    .unwrap();
            }
        });
        assert_eq!(sink.frames.len(), 2, "an overlay alone emits nothing");
        let at = |f: &Frame, x: usize, y: usize| {
            let b = f.domain.as_system_slice().unwrap().to_vec();
            px(&b, 4, x, y)
        };
        assert_eq!(at(&sink.frames[0], 0, 0), [0, 255, 0, 255], "first overlay");
        assert_eq!(
            at(&sink.frames[1], 0, 0),
            [0, 0, 255, 255],
            "the held frame composites the newer overlay"
        );
        assert_eq!(
            at(&sink.frames[1], 3, 3),
            [255, 0, 0, 255],
            "over the same held background"
        );
    }

    #[test]
    fn ticks_emit_nothing_without_a_frame_to_hold() {
        let mut comp = timed_pair();
        let mut sink = FrameSink::default();
        block_on(async {
            for _ in 0..3 {
                comp.process(0, PipelinePacket::Tick, &mut sink)
                    .await
                    .unwrap();
            }
            // An overlay is not a frame to hold: input 0 drives output.
            comp.process(1, data(solid(2, 2, [0, 255, 0, 255]), 0), &mut sink)
                .await
                .unwrap();
            comp.process(0, PipelinePacket::Tick, &mut sink)
                .await
                .unwrap();
        });
        assert!(sink.frames.is_empty(), "nothing emitted before input 0");
    }

    #[test]
    fn a_flush_on_input_0_drops_the_held_frame() {
        let mut comp = timed_pair();
        let mut sink = FrameSink::default();
        block_on(async {
            comp.process(1, data(solid(2, 2, [0, 255, 0, 255]), 0), &mut sink)
                .await
                .unwrap();
            comp.process(0, data(solid(4, 4, [255, 0, 0, 255]), 0), &mut sink)
                .await
                .unwrap();
            comp.process(0, PipelinePacket::Flush, &mut sink)
                .await
                .unwrap();
            for _ in 0..3 {
                comp.process(0, PipelinePacket::Tick, &mut sink)
                    .await
                    .unwrap();
            }
        });
        assert_eq!(
            sink.frames.len(),
            1,
            "the flushed frame is not held across the discontinuity"
        );
    }

    #[test]
    fn a_geometry_change_drops_the_held_frame() {
        // Holding across it would composite the old, smaller buffer at the new
        // dimensions and read out of bounds.
        let mut comp =
            Compositor::new(4, 4, Vec::from([CompositorPad::at(0, 0)])).with_timed_output();
        comp.configure_pipeline(0, &rgba_caps(2, 2)).unwrap();
        let mut sink = FrameSink::default();
        block_on(async {
            comp.process(0, data(solid(2, 2, [255, 0, 0, 255]), 0), &mut sink)
                .await
                .unwrap();
            comp.process(0, PipelinePacket::CapsChanged(rgba_caps(4, 4)), &mut sink)
                .await
                .unwrap();
            for _ in 0..3 {
                comp.process(0, PipelinePacket::Tick, &mut sink)
                    .await
                    .unwrap();
            }
        });
        assert_eq!(sink.frames.len(), 1, "only the frame at the old geometry");
    }

    #[test]
    fn input_every_period_never_holds() {
        let mut comp = timed_pair();
        let mut sink = FrameSink::default();
        block_on(async {
            comp.process(1, data(solid(2, 2, [0, 255, 0, 255]), 0), &mut sink)
                .await
                .unwrap();
            for i in 0..4u64 {
                comp.process(
                    0,
                    data(solid(4, 4, [255, 0, 0, 255]), i * PERIOD_NS),
                    &mut sink,
                )
                .await
                .unwrap();
                comp.process(0, PipelinePacket::Tick, &mut sink)
                    .await
                    .unwrap();
            }
        });
        assert_eq!(
            sink.frames.len(),
            4,
            "a frame in every period leaves nothing to hold"
        );
    }

    #[test]
    fn a_tick_is_ignored_without_timed_output() {
        let mut comp = Compositor::new(4, 4, Vec::from([CompositorPad::at(0, 0)]));
        comp.configure_pipeline(0, &rgba_caps(2, 2)).unwrap();
        let mut sink = FrameSink::default();
        block_on(async {
            comp.process(0, data(solid(2, 2, [255, 0, 0, 255]), 0), &mut sink)
                .await
                .unwrap();
            for _ in 0..3 {
                comp.process(0, PipelinePacket::Tick, &mut sink)
                    .await
                    .unwrap();
            }
        });
        assert_eq!(sink.frames.len(), 1, "no hold without timed output");
    }

    // the red of the canvas' top left pixel in every output frame, of a 4x4 base and a 2x2 overlay
    fn overlaid(packets: impl IntoIterator<Item = (usize, PipelinePacket)>) -> Vec<u8> {
        let mut comp = timed_pair();
        let mut sink = FrameSink::default();
        for (input, packet) in packets {
            block_on(comp.process(input, packet, &mut sink)).unwrap();
        }
        let red = |frame: &Frame| frame.domain.as_system_slice().unwrap()[0];
        sink.frames.iter().map(red).collect()
    }

    fn base_at(pts_ns: u64) -> (usize, PipelinePacket) {
        (0, data(solid(4, 4, [200, 0, 0, 255]), pts_ns))
    }

    fn overlay_at(pts_ns: u64, red: u8) -> (usize, PipelinePacket) {
        (1, data(solid(2, 2, [red, 0, 0, 255]), pts_ns))
    }

    fn looped_at(input: usize, base: u64) -> (usize, PipelinePacket) {
        let segment = Segment {
            base,
            ..Segment::new()
        };
        (input, PipelinePacket::Segment(segment))
    }

    const LOOP_NS: u64 = 1_000;

    #[test]
    fn an_overlay_that_loops_early_waits_for_its_turn() {
        let shown = overlaid([
            looped_at(0, 0),
            looped_at(1, 0),
            overlay_at(0, 1),
            overlay_at(500, 2),
            looped_at(1, LOOP_NS),
            overlay_at(0, 3),
            overlay_at(500, 4),
            base_at(0),
            base_at(500),
            looped_at(0, LOOP_NS),
            base_at(0),
            base_at(500),
        ]);
        assert_eq!(shown, [1, 2, 3, 4]);
    }

    #[test]
    fn a_base_that_loops_alone_keeps_the_overlay_moving() {
        let mut packets = Vec::from([looped_at(0, 0), looped_at(1, 0)]);
        let passes: u8 = 3;
        for pass in 0..passes {
            let start_ns = u64::from(pass) * LOOP_NS;
            packets.extend([
                looped_at(0, start_ns),
                overlay_at(start_ns, pass),
                base_at(0),
            ]);
            packets.extend([overlay_at(start_ns + 500, 100 + pass), base_at(500)]);
        }
        assert_eq!(overlaid(packets), [0, 100, 1, 101, 2, 102]);
    }

    #[test]
    fn a_base_that_loops_waits_for_a_quiet_overlay_as_long_as_at_the_start() {
        let shown_after_looping = |frames: usize| {
            let mut packets = Vec::from([looped_at(0, 0), looped_at(1, 0)]);
            packets.extend([overlay_at(0, 7), base_at(0), looped_at(0, LOOP_NS)]);
            packets.extend((0..frames as u64).map(base_at));
            overlaid(packets)
        };
        assert_eq!(shown_after_looping(PENDING_CAP), [7]);
        assert_eq!(shown_after_looping(PENDING_CAP + 1), [7; PENDING_CAP + 2]);
    }

    #[test]
    fn an_overlay_picture_is_drawn_at_the_size_it_came_in() {
        let shown = overlaid([
            overlay_at(0, 1),
            (1, PipelinePacket::CapsChanged(rgba_caps(3, 3))),
            (1, data(solid(3, 3, [2, 0, 0, 255]), 500)),
            base_at(0),
            base_at(500),
        ]);
        assert_eq!(shown, [1, 2]);
    }

    #[test]
    fn negotiation_narrows_to_rgba_and_fixes_output() {
        let comp =
            Compositor::new(1920, 1080, Vec::from([CompositorPad::at(0, 0)])).with_framerate(60);
        assert_eq!(comp.input_count(), 1);
        // Output is the fixed canvas at the construction framerate.
        let CapsConstraint::Produces(set) = comp.caps_constraint_for_output().unwrap() else {
            panic!("expected Produces");
        };
        assert_eq!(
            set.alternatives(),
            &[Caps::RawVideo {
                format: RawVideoFormat::Rgba8,
                width: Dim::Fixed(1920),
                height: Dim::Fixed(1080),
                framerate: Rate::Fixed(60 << 16),
                interlace: g2g_core::Interlace::Any,
                colorimetry: g2g_core::Colorimetry::UNKNOWN,
                pixel_aspect: g2g_core::PixelAspect::Any
            }]
        );
        // A non-RGBA input is rejected at configure.
        let nv12 = Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let mut comp = comp;
        assert!(matches!(
            comp.configure_pipeline(0, &nv12),
            Err(G2gError::CapsMismatch)
        ));
    }
}
