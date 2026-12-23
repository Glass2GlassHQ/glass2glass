// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Software temporal resampler (P1.2). Drops or duplicates whole frames to
//! hit a configured target framerate: `30 fps -> 10 fps` for ML inference,
//! `30 fps -> 60 fps` for delivery. Pairs with `VideoScale` (spatial) ahead
//! of `WgpuPreprocess` / `OrtInference`, which want a fixed input rate the
//! source rarely matches.
//!
//! Format-agnostic: it never touches pixels, only forwards, drops, or
//! repeats the frame in the memory it arrived in, so it preserves the pixel
//! format, geometry and memory domain and replaces only the framerate.
//! `no_std` baseline, no feature gate.
//!
//! The cadence follows GStreamer's `videorate`: hold the previous frame,
//! and on each new frame emit the held frame for every output slot whose
//! timestamp is at least as close to the held frame as to the new one
//! (nearest-neighbour in time). This duplicates on upscale and drops on
//! downscale with one frame of latency, and re-stamps output PTS onto the
//! exact target grid. The drop/duplicate decision is the pure `emit_slots`
//! helper so it is host-testable without the runner.
//!
//! With `drop-only`, as in GStreamer, no frame is held or repeated: a frame
//! that reaches the next slot of the output grid passes at once with its own
//! timestamps, and any other frame is dropped, so a live source gains no
//! latency.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use g2g_core::caps::{
    framerate_q16_from_fraction, framerate_q16_period_ns, framerate_q16_to_fraction,
};
use g2g_core::frame::Frame;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsTransform, ConfigureOutcome, Dim, ElementMetadata,
    FieldTransform, FrameTiming, G2gError, MemoryDomain, OutputSink, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, Rate, RawVideoFormat, RawVideoShape, Segment,
};

use crate::access_unit::lowers_start;

#[derive(Debug)]
struct HeldFrame {
    /// Made shareable once, so each repeat is a handle share.
    domain: MemoryDomain,
    pts_ns: u64,
    arrival_ns: u64,
    capture_ns: u64,
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::videorate::VideoRate;
///
/// let element = VideoRate::new(29.97);
/// ```
#[derive(Debug)]
pub struct VideoRate {
    /// Target framerate in Q16 fps and the matching output inter-frame
    /// interval in ns. Zero marks an invalid (non-positive) target, which
    /// fails loud at negotiation / configure.
    rate_q16: u32,
    dt_ns: u64,
    /// Caps-driven: take the target framerate from the negotiated output
    /// caps (a downstream capsfilter), the gst `videorate ! caps,framerate=N`
    /// idiom, instead of the `framerate` property. With no downstream pin it
    /// defaults to passthrough (the input rate, no retiming).
    auto: bool,
    input: Option<(RawVideoFormat, u32, u32)>,
    /// The most recent input frame, held one step so the next frame's PTS
    /// decides how many output slots it serves.
    prev: Option<HeldFrame>,
    /// PTS of the next output slot to fill.
    next_pts: Option<u64>,
    configured: bool,
    last_caps: Option<Caps>,
    emitted: u64,
    drop_only: bool,
    last_segment: Option<Segment>,
}

impl VideoRate {
    /// `target_fps` is nominal frames per second; fractional rates
    /// (29.97) are fine. A non-positive rate is rejected at configure.
    pub fn new(target_fps: f64) -> Self {
        let rate_q16 = if target_fps > 0.0 {
            (target_fps * 65536.0 + 0.5) as u32
        } else {
            0
        };
        let dt_ns = framerate_q16_period_ns(rate_q16).unwrap_or(0);
        Self {
            rate_q16,
            dt_ns,
            auto: false,
            input: None,
            prev: None,
            next_pts: None,
            configured: false,
            last_caps: None,
            emitted: 0,
            drop_only: false,
            last_segment: None,
        }
    }

    /// Caps-driven: take the target framerate from the negotiated output
    /// caps (a downstream capsfilter). With no downstream pin it passes the
    /// input rate through unchanged.
    pub fn auto() -> Self {
        Self {
            rate_q16: 0,
            dt_ns: 0,
            auto: true,
            input: None,
            prev: None,
            next_pts: None,
            configured: false,
            last_caps: None,
            emitted: 0,
            drop_only: false,
            last_segment: None,
        }
    }

    /// Set the effective target framerate (Q16 fps) and matching frame interval.
    fn set_rate_q16(&mut self, rate_q16: u32) {
        self.rate_q16 = rate_q16;
        self.dt_ns = framerate_q16_period_ns(rate_q16).unwrap_or(0);
    }

    fn accept_input(&self, caps: &Caps) -> Result<(RawVideoFormat, u32, u32), G2gError> {
        let Caps::RawVideo {
            format,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            ..
        } = caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if *w == 0 || *h == 0 {
            return Err(G2gError::CapsMismatch);
        }
        Ok((*format, *w, *h))
    }

    fn output_caps(&self, format: RawVideoFormat, w: u32, h: u32) -> Caps {
        Caps::RawVideo {
            format,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Fixed(self.rate_q16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    /// Return the output caps to push if they differ from the last emitted,
    /// recording them. Synchronous so it doesn't hold a borrow across an
    /// await.
    fn caps_to_emit(&mut self, format: RawVideoFormat, w: u32, h: u32) -> Option<Caps> {
        let caps = self.output_caps(format, w, h);
        if self.last_caps.as_ref() != Some(&caps) {
            self.last_caps = Some(caps.clone());
            Some(caps)
        } else {
            None
        }
    }

    // false for a slot the first frame of `segment` fills
    fn next_slot_is_ahead_of(&self, segment: &Segment) -> bool {
        self.prev.as_ref().is_some_and(|held| {
            let goes_back = held.pts_ns >= segment.start;
            goes_back || self.next_pts.is_none_or(|slot| slot < segment.start)
        })
    }

    // the held frame once, since only a later frame says how many slots it fills
    async fn finish_held(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let (Some((format, w, h)), Some(p)) = (self.input, self.prev.take()) else {
            return Ok(());
        };
        let slot = self.next_pts.unwrap_or(p.pts_ns);
        if let Some(caps) = self.caps_to_emit(format, w, h) {
            out.push(PipelinePacket::CapsChanged(caps)).await?;
        }
        self.emit_held(p.domain, p.arrival_ns, p.capture_ns, slot, out)
            .await
    }

    async fn emit_held(
        &mut self,
        domain: MemoryDomain,
        arrival_ns: u64,
        capture_ns: u64,
        slot_pts: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let frame = Frame {
            domain,
            timing: FrameTiming {
                pts_ns: slot_pts,
                dts_ns: slot_pts,
                duration_ns: self.dt_ns,
                capture_ns,
                arrival_ns,
                keyframe: false, // raw-video rate conversion; no keyframe semantics
                ..FrameTiming::default()
            },
            sequence: self.emitted,
            meta: Default::default(),
        };
        self.emitted += 1;
        out.push(PipelinePacket::DataFrame(frame)).await?;
        Ok(())
    }
}

/// Output slots the held frame fills before the new frame takes over, and
/// the advanced next-slot. A slot at `next` is served by the held frame
/// while `next` is at least as close to `prev_pts` as to `cur_pts`
/// (nearest-neighbour, ties to the held frame so an exact-grid input
/// duplicates rather than drops). `saturating_add` keeps a near-`u64::MAX`
/// PTS from overflowing.
fn emit_slots(prev_pts: u64, cur_pts: u64, next_pts: u64, dt_ns: u64) -> (Vec<u64>, u64) {
    let mut slots = Vec::new();
    let mut next = next_pts;
    while next <= cur_pts && dt_ns > 0 {
        if prev_pts.abs_diff(next) <= cur_pts.abs_diff(next) {
            slots.push(next);
            next = next.saturating_add(dt_ns);
        } else {
            break;
        }
    }
    (slots, next)
}

// capture jitter moves frames by less than a quarter of an output period
const DROP_ONLY_TOLERANCE_DIVISOR: u64 = 4;

// the next output slot after a frame at `pts_ns` passes, or None when it lands before `next_pts` and is dropped
fn drop_only_next_slot(pts_ns: u64, next_pts: u64, dt_ns: u64) -> Option<u64> {
    let reached = pts_ns.saturating_add(dt_ns / DROP_ONLY_TOLERANCE_DIVISOR);
    if reached < next_pts {
        return None;
    }
    let slots_passed = (reached - next_pts) / dt_ns + 1;
    Some(next_pts.saturating_add(slots_passed.saturating_mul(dt_ns)))
}

impl AsyncElement for VideoRate {
    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Video rate adjuster",
            "Filter/Effect/Video",
            "Drops or repeats frames to reach the negotiated framerate",
            crate::AARON_BOXER,
        )
    }
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn output_domain_follows_input(&self) -> bool {
        true
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        // input side: any raw video at the upstream geometry, unchanged.
        match upstream_caps {
            Caps::RawVideo { .. } => Ok(upstream_caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    /// Native `DerivedFields`: any raw input maps to the same format and
    /// geometry at the configured target framerate, so format + geometry are
    /// the coupled fields and a downstream geometry pin still couples back
    /// through this rate-only element. An invalid target (non-positive fps)
    /// declares no output shape at all, so the solve fails loud.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let shapes = if self.auto {
            // Caps-driven: default to passthrough (the input rate, no retiming),
            // but advertise "any rate" so a downstream capsfilter pins the
            // target. Passthrough is preferred (first).
            vec![
                RawVideoShape::PASSTHROUGH,
                RawVideoShape::PASSTHROUGH.with_framerate(FieldTransform::Fixed(Rate::Any)),
            ]
        } else if self.rate_q16 > 0 {
            // Property-driven: the fixed target framerate.
            vec![RawVideoShape::PASSTHROUGH
                .with_framerate(FieldTransform::Fixed(Rate::Fixed(self.rate_q16)))]
        } else {
            Vec::new()
        };
        CapsConstraint::DerivedFields(CapsTransform::RawVideo {
            // Every raw format retimes; the element never inspects pixels.
            accept: Vec::new(),
            produce: Vec::new(),
            shapes,
        })
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        // A non-auto instance needs a positive target; an auto instance gets its
        // rate from `configure_output` (the downstream pin), so 0 is fine here.
        if !self.auto && self.rate_q16 == 0 {
            return Err(G2gError::CapsMismatch);
        }
        let new_input = self.accept_input(absolute_caps)?;
        // g2g's runner reconfigures before it delivers the mid-stream CapsChanged,
        // so a held frame of the old geometry must be dropped here.
        if self.input.is_some_and(|input| input != new_input) {
            self.prev = None;
            self.next_pts = None;
            self.last_caps = None;
        }
        self.input = Some(new_input);
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    /// In auto mode, take the target framerate from the negotiated output
    /// caps (a downstream capsfilter). The framerate is fixated by the solver, so
    /// it is concrete here. No-op for the property-driven instance.
    fn configure_output(&mut self, output_caps: &Caps) -> Result<(), G2gError> {
        if !self.auto {
            return Ok(());
        }
        let Caps::RawVideo {
            framerate: Rate::Fixed(q),
            ..
        } = output_caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        if *q == 0 {
            return Err(G2gError::CapsMismatch);
        }
        self.set_rate_q16(*q);
        Ok(())
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    // An auto instance with no downstream framerate pin never
                    // resolved a target (dt_ns == 0); fail loud rather than hold
                    // every frame forever.
                    if self.rate_q16 == 0 {
                        return Err(G2gError::NotConfigured);
                    }
                    let (format, w, h) = self.input.ok_or(G2gError::NotConfigured)?;
                    let cur_pts = frame.timing.pts_ns;
                    if self.drop_only {
                        let next = self.next_pts.unwrap_or(cur_pts);
                        let Some(after) = drop_only_next_slot(cur_pts, next, self.dt_ns) else {
                            return Ok(());
                        };
                        self.next_pts = Some(after);
                        if let Some(caps) = self.caps_to_emit(format, w, h) {
                            out.push(PipelinePacket::CapsChanged(caps)).await?;
                        }
                        let sequence = self.emitted;
                        self.emitted += 1;
                        out.push(PipelinePacket::DataFrame(Frame { sequence, ..frame }))
                            .await?;
                        return Ok(());
                    }
                    let mut cur_domain = frame.domain;
                    cur_domain.make_shareable();

                    // fill the output slots the held frame still owns, then
                    // make the new frame the held one.
                    let (slots, new_next) = match &self.prev {
                        Some(p) => emit_slots(
                            p.pts_ns,
                            cur_pts,
                            self.next_pts.unwrap_or(cur_pts),
                            self.dt_ns,
                        ),
                        None => (Vec::new(), cur_pts),
                    };
                    if !slots.is_empty() {
                        let (held, arrival, capture) = {
                            let p = self.prev.as_ref().expect("slots imply a held frame");
                            (p.domain.share(), p.arrival_ns, p.capture_ns)
                        };
                        if let Some(caps) = self.caps_to_emit(format, w, h) {
                            out.push(PipelinePacket::CapsChanged(caps)).await?;
                        }
                        for slot in slots {
                            self.emit_held(held.share(), arrival, capture, slot, out)
                                .await?;
                        }
                    }
                    self.next_pts = Some(new_next);
                    self.prev = Some(HeldFrame {
                        domain: cur_domain,
                        pts_ns: cur_pts,
                        arrival_ns: frame.timing.arrival_ns,
                        capture_ns: frame.timing.capture_ns,
                    });
                }
                PipelinePacket::CapsChanged(c) => {
                    let new_input = self.accept_input(&c)?;
                    if self.input != Some(new_input) {
                        // geometry/format change: the held frame belongs to
                        // the old stream, so drop it and restart the grid.
                        self.input = Some(new_input);
                        self.prev = None;
                        self.next_pts = None;
                        self.last_caps = None;
                    }
                }
                PipelinePacket::Flush => {
                    self.prev = None;
                    self.next_pts = None;
                    self.last_caps = None;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(seg) => {
                    let same_timeline = self
                        .last_segment
                        .is_some_and(|last| lowers_start(&last, &seg));
                    // the held frame is timed by the segment before this one
                    if !same_timeline {
                        if self.next_slot_is_ahead_of(&seg) {
                            self.finish_held(out).await?;
                        }
                        self.prev = None;
                    }
                    self.last_segment = Some(seg);
                    out.push(PipelinePacket::Segment(seg)).await?;
                }
                // the transform arm forwards EOS; the element only flushes here.
                PipelinePacket::Eos => self.finish_held(out).await?,
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        VIDEORATE_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "framerate" => {
                let (n, d) = value.as_fraction().ok_or(PropError::Type)?;
                if n <= 0 || d <= 0 {
                    return Err(PropError::Value);
                }
                // An explicit framerate property overrides caps-driven mode.
                self.auto = false;
                let rate_q16 =
                    framerate_q16_from_fraction(n as u32, d as u32).ok_or(PropError::Value)?;
                self.set_rate_q16(rate_q16);
                Ok(())
            }
            "drop-only" => {
                self.drop_only = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            // Report the stored Q16 rate as a reduced fraction, not the floored
            // integer, so a fractional target (e.g. 30000/1001) round-trips.
            "framerate" => {
                let (num, den) = framerate_q16_to_fraction(self.rate_q16);
                Some(PropValue::Fraction(num as i32, den as i32))
            }
            "drop-only" => Some(PropValue::Bool(self.drop_only)),
            _ => None,
        }
    }
}

/// `VideoRate`'s settable properties.
static VIDEORATE_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "framerate",
        PropKind::Fraction,
        "target output frames per second (e.g. 10/1)",
    ),
    PropertySpec::new(
        "drop-only",
        PropKind::Bool,
        "Only drop frames, no duplicates are produced",
    )
    .with_default("false"),
];

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::PassthroughFields;

    // 30 fps grid (ns) and the target intervals used below.
    const STEP_30: u64 = 1_000_000_000 / 30;
    const DT_10: u64 = 1_000_000_000 / 10;
    const DT_60: u64 = 1_000_000_000 / 60;

    #[test]
    fn framerate_property_round_trips_a_fraction() {
        let mut vr = VideoRate::new(30.0);
        vr.set_property("framerate", PropValue::Fraction(30000, 1001))
            .unwrap();
        let Some(PropValue::Fraction(num, den)) = vr.get_property("framerate") else {
            panic!("framerate reads back as a fraction");
        };
        // Reads back at ~29.97 within Q16 precision, not floored to 29/1.
        let fps = num as f64 / den as f64;
        assert!(
            (fps - 30000.0 / 1001.0).abs() < 0.01,
            "got {num}/{den} = {fps}"
        );
    }

    #[test]
    fn downsample_keeps_one_in_three() {
        // walk a 30 fps stream against a 10 fps grid; each input frame is
        // one `emit_slots` call. Count emissions and check spacing.
        let mut next = 0u64;
        let mut prev = 0u64;
        let mut out = Vec::new();
        for k in 0..9u64 {
            let cur = k * STEP_30;
            if k > 0 {
                let (slots, nn) = emit_slots(prev, cur, next, DT_10);
                out.extend(slots);
                next = nn;
            }
            prev = cur;
        }
        // emitted slots land on the 10 fps grid, strictly increasing.
        assert!(out.windows(2).all(|w| w[1] == w[0] + DT_10));
        assert!(out.iter().all(|&t| t % DT_10 == 0));
        // ~1-in-3 of the 9 inputs (the final frame is flushed on EOS, not here).
        assert_eq!(out.len(), 3, "got {out:?}");
    }

    #[test]
    fn repeated_frames_share_one_buffer() {
        const SIDE: u32 = 2;
        let caps = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(SIDE),
            height: Dim::Fixed(SIDE),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let mut rate = VideoRate::new(60.0);
        rate.configure_pipeline(&caps).unwrap();
        let mut sink = crate::testutil::CollectSink::default();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        for k in 0..2u64 {
            let mut frame = crate::testutil::frame(vec![0u8; (SIDE * SIDE * 4) as usize]);
            frame.timing.pts_ns = k * STEP_30;
            runtime
                .block_on(rate.process(PipelinePacket::DataFrame(frame), &mut sink))
                .unwrap();
        }
        let repeats: Vec<*const u8> = sink
            .packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(frame) => {
                    Some(frame.domain.as_system_slice().unwrap().as_ptr())
                }
                _ => None,
            })
            .collect();
        assert_eq!(repeats.len(), 2, "the first input fills two 60 fps slots");
        assert_eq!(repeats[0], repeats[1], "the repeat is a deep copy");
    }

    #[test]
    fn drop_only_passes_each_frame_on_arrival_and_halves_60_fps() {
        let caps = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(1),
            height: Dim::Fixed(1),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let mut rate = VideoRate::new(30.0);
        rate.set_property("drop-only", PropValue::Bool(true))
            .unwrap();
        rate.configure_pipeline(&caps).unwrap();
        let mut sink = crate::testutil::CollectSink::default();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        // every third frame arrives a millisecond early
        let early_ns = 1_000_000;
        let mut passed_on_arrival = Vec::new();
        for k in 0..12u64 {
            let mut frame = crate::testutil::frame(vec![0u8; 4]);
            frame.timing.pts_ns = (k * DT_60).saturating_sub(if k % 3 == 2 { early_ns } else { 0 });
            let before = sink.packets.len();
            runtime
                .block_on(rate.process(PipelinePacket::DataFrame(frame), &mut sink))
                .unwrap();
            let arrived = sink.packets[before..]
                .iter()
                .any(|packet| matches!(packet, PipelinePacket::DataFrame(_)));
            if arrived {
                passed_on_arrival.push(k);
            }
        }
        assert_eq!(passed_on_arrival, [0, 2, 4, 6, 8, 10]);
    }

    #[test]
    fn a_cuda_frame_repeats_as_the_same_cuda_buffer() {
        #[derive(Debug)]
        struct DeviceMemory;
        impl g2g_core::memory::CudaKeepAlive for DeviceMemory {}
        const SIDE: u32 = 2;
        const LUMA_POINTER: u64 = 0x1000;
        let caps = Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(SIDE),
            height: Dim::Fixed(SIDE),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let mut rate = VideoRate::new(60.0);
        rate.configure_pipeline(&caps).unwrap();
        let mut sink = crate::testutil::CollectSink::default();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        for k in 0..2u64 {
            let buffer = g2g_core::memory::OwnedCudaBuffer::new(
                LUMA_POINTER * (k + 1),
                0,
                SIDE,
                SIDE,
                SIDE,
                SIDE,
                0,
                0,
                alloc::sync::Arc::new(DeviceMemory),
            );
            let frame = Frame {
                domain: MemoryDomain::Cuda(buffer),
                timing: FrameTiming {
                    pts_ns: k * STEP_30,
                    ..FrameTiming::default()
                },
                sequence: k,
                meta: Default::default(),
            };
            runtime
                .block_on(rate.process(PipelinePacket::DataFrame(frame), &mut sink))
                .unwrap();
        }
        let repeats: Vec<u64> = sink
            .packets
            .iter()
            .filter_map(|packet| match packet {
                PipelinePacket::DataFrame(Frame {
                    domain: MemoryDomain::Cuda(buffer),
                    ..
                }) => Some(buffer.luma_ptr),
                _ => None,
            })
            .collect();
        assert_eq!(repeats, [LUMA_POINTER, LUMA_POINTER]);
    }

    #[test]
    fn a_geometry_change_never_emits_an_old_frame_under_the_new_caps() {
        let rgba = |side: u32| Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(side),
            height: Dim::Fixed(side),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        let mut rate = VideoRate::new(10.0);
        let mut sink = crate::testutil::CollectSink::default();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let push = |rate: &mut VideoRate, sink: &mut crate::testutil::CollectSink, packet| {
            runtime.block_on(rate.process(packet, sink)).unwrap();
        };
        let frame_at = |side: u32, k: u64| {
            let mut frame = crate::testutil::frame(vec![0u8; (side * side * 4) as usize]);
            frame.timing.pts_ns = k * STEP_30;
            PipelinePacket::DataFrame(frame)
        };
        rate.configure_pipeline(&rgba(4)).unwrap();
        // the last old frame owns the 100 ms slot, so it is still held at the change
        for k in 0..4 {
            push(&mut rate, &mut sink, frame_at(4, k));
        }
        rate.configure_pipeline(&rgba(2)).unwrap();
        let output = rate.output_caps(RawVideoFormat::Rgba8, 2, 2);
        push(&mut rate, &mut sink, PipelinePacket::CapsChanged(output));
        for k in 4..14 {
            push(&mut rate, &mut sink, frame_at(2, k));
        }

        let mut expected_len = None;
        for packet in &sink.packets {
            match packet {
                PipelinePacket::CapsChanged(Caps::RawVideo {
                    width: Dim::Fixed(w),
                    height: Dim::Fixed(h),
                    ..
                }) => expected_len = Some((w * h * 4) as usize),
                PipelinePacket::DataFrame(frame) => {
                    let len = frame.domain.as_system_slice().unwrap().len();
                    assert_eq!(Some(len), expected_len, "pts {}", frame.timing.pts_ns);
                }
                _ => {}
            }
        }
    }

    #[test]
    fn upsample_duplicates_to_two() {
        let mut next = 0u64;
        let mut prev = 0u64;
        let mut out = Vec::new();
        for k in 0..4u64 {
            let cur = k * STEP_30;
            if k > 0 {
                let (slots, nn) = emit_slots(prev, cur, next, DT_60);
                out.extend(slots);
                next = nn;
            }
            prev = cur;
        }
        // monotonic on the 60 fps grid; roughly two outputs per input.
        assert!(out.windows(2).all(|w| w[1] == w[0] + DT_60));
        assert!(out.len() >= 5, "expected ~2x upsampling, got {out:?}");
    }

    #[test]
    fn near_max_pts_does_not_overflow() {
        // a slot near u64::MAX must saturate, not panic, on the dt advance.
        let prev = u64::MAX - 5;
        let cur = u64::MAX;
        let (slots, next) = emit_slots(prev, cur, u64::MAX - 5, DT_60);
        assert_eq!(next, u64::MAX);
        assert!(!slots.is_empty());
    }

    #[test]
    fn backward_pts_emits_nothing() {
        // a backward jump (next ahead of cur) yields no slots and leaves
        // the grid where it was.
        let (slots, next) = emit_slots(1_000, 100, 1_000, DT_60);
        assert!(slots.is_empty());
        assert_eq!(next, 1_000);
    }

    #[test]
    fn new_rounds_target_fps_to_q16() {
        let r = VideoRate::new(30.0);
        assert_eq!(r.rate_q16, 30 << 16);
        assert_eq!(r.dt_ns, 1_000_000_000 / 30);
        // 29.97 rounds to the nearest Q16 tick.
        let r = VideoRate::new(29.97);
        assert_eq!(r.rate_q16, (29.97 * 65536.0 + 0.5) as u32);
        // non-positive is invalid (rejected at configure).
        assert_eq!(VideoRate::new(0.0).rate_q16, 0);
    }

    #[test]
    fn configure_rejects_invalid_rate_and_caps() {
        let mut bad = VideoRate::new(0.0);
        let caps = Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(64),
            height: Dim::Fixed(32),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert_eq!(
            bad.configure_pipeline(&caps).expect_err("zero fps"),
            G2gError::CapsMismatch
        );
        // compressed input is rejected
        let mut r = VideoRate::new(10.0);
        let h264 = Caps::CompressedVideo {
            codec: g2g_core::VideoCodec::H264,
            width: Dim::Fixed(64),
            height: Dim::Fixed(32),
            framerate: Rate::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        };
        assert_eq!(
            r.configure_pipeline(&h264).expect_err("compressed"),
            G2gError::CapsMismatch
        );
        assert!(r.configure_pipeline(&caps).is_ok());
    }

    fn nv12_320x240(rate: Rate) -> Caps {
        Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(320),
            height: Dim::Fixed(240),
            framerate: rate,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    #[test]
    fn derived_output_replaces_framerate_only() {
        let r = VideoRate::new(10.0);
        let CapsConstraint::DerivedFields(t) = r.caps_constraint_as_transform() else {
            panic!("expected DerivedFields");
        };
        let derive = |c: &Caps| t.derive(c);
        // format + geometry pass through; framerate is the retargeted field.
        assert_eq!(
            t.passthrough(),
            PassthroughFields::NONE
                .with_format()
                .with_width()
                .with_height()
        );
        let out = derive(&nv12_320x240(Rate::Fixed(30 << 16)));
        assert_eq!(out.alternatives(), &[nv12_320x240(Rate::Fixed(10 << 16))]);
    }

    #[test]
    fn auto_advertises_passthrough_then_any_and_resolves_from_output() {
        // M290 caps-driven: with no property, the derive prefers the input rate
        // (passthrough) and also advertises `Rate::Any` so a downstream
        // framerate pin couples back.
        let mut r = VideoRate::auto();
        {
            let CapsConstraint::DerivedFields(t) = r.caps_constraint_as_transform() else {
                panic!("expected DerivedFields");
            };
            let derive = |c: &Caps| t.derive(c);
            let out = derive(&nv12_320x240(Rate::Fixed(30 << 16)));
            assert_eq!(
                out.alternatives(),
                &[nv12_320x240(Rate::Fixed(30 << 16)), nv12_320x240(Rate::Any)],
                "passthrough preferred, then any-rate for a downstream pin"
            );
        }
        // The solver fixates the output to the pinned 15 fps; configure_output
        // captures it as the effective target.
        r.configure_output(&nv12_320x240(Rate::Fixed(15 << 16)))
            .expect("fixed output rate");
        assert_eq!(r.rate_q16, 15 << 16);
        assert_eq!(r.dt_ns, (1_000_000_000u64 << 16) / (15 << 16) as u64);
        // An un-fixated (Any) output rate is rejected loud.
        let mut r2 = VideoRate::auto();
        assert_eq!(
            r2.configure_output(&nv12_320x240(Rate::Any))
                .expect_err("any rate"),
            G2gError::CapsMismatch
        );
    }
}
