// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! CUDA-GL display sink (C3 Phase 3, step 2): the zero-copy-ish payoff.
//!
//! Keeps `Backend::NvdecCuda` decoded NV12 resident on the GPU and presents it
//! without a PCIe round-trip or CPU colour convert. Per frame: CUDA copies the
//! two NV12 planes device->`cudaArray` into two registered GL textures
//! (`CudaGlInterop`), then a fragment shader converts NV12->RGB on the GPU and
//! presents via `eglSwapBuffers` (DESIGN-C3-cuda.md §3.2, Appendix A). Not
//! literally zero-copy (one device->device copy into the texture), but it
//! removes the device->host copy `CudaDownload` pays and the CPU convert
//! `WaylandSink` pays.
//!
//! ## Pipeline shape
//!
//! ```text
//! RtspSrc ─► H264Parse ─► FfmpegH264Dec(NvdecCuda) ─► CudaGlSink
//!                                                          │
//!                                                          └─► EGL/GL window
//! ```
//!
//! ## Threading
//!
//! GL and Wayland are both single-thread-affine, so (like [`WaylandSink`]) all
//! of it lives on a dedicated worker thread spun up at `configure_pipeline`.
//! The sink struct holds only `Send` handles (a `calloop` channel sender plus
//! shared atomics), so the runner can move it between executor tasks. The
//! decoded `OwnedCudaBuffer` is `Send` (its keep-alive owner is), so the frame
//! crosses to the worker and the device memory stays pinned until the worker
//! drops it after upload.
//!
//! ## Verification status
//!
//! `cuda-gl` + Linux + NVIDIA-gated. Validated on the RTX 3060 host:
//! compiles + lints clean, and the `cudagl_smoke` on-display e2e presents real
//! `NvdecCuda` frames through the CUDA-GL path (60 frames, glass-to-glass
//! p50 ~8 ms on a GNOME Wayland session). The off-host draft needed only two
//! adjustments at first compile, the `khronos-egl` 6 `get_display` now being
//! `unsafe`, and importing `alloc::string::ToString`; the crate-API spots that
//! were flagged `// VERIFY:` (the `wayland-client` 0.31 raw-pointer accessors,
//! glow 0.17's `tex_image_2d` pixel-source parameter, the `eglGetProcAddress`
//! cast) all held. On a hybrid iGPU+NVIDIA host the sink opens the EGL display on
//! the device that exposes `EGL_NV_device_cuda`, since `cuGraphicsGLRegisterImage`
//! fails on the iGPU's context. The `cudagl_vs_wayland` A/B benchmark
//! measured this device-resident path at **10.7x lower present latency**
//! than the `NvdecCuvid -> WaylandSink` baseline at 1080p (p50 ~8 ms vs ~90 ms):
//! the GPU NV12->RGB convert replaces the baseline's per-frame CPU convert +
//! `wl_shm` upload.
//!
//! ## Constraints (v1)
//!
//! - NV12 in CUDA device memory only (`MemoryDomain::Cuda`); a system-memory
//!   frame is rejected loud (use `CudaDownload` + `WaylandSink` for that).
//! - No scaling: the window opens at the video dimensions; the compositor
//!   letterboxes/clips if it resizes us.
//! - BT.601 limited range (Appendix A shader); BT.709 awaits colour metadata.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;

use g2g_core::element::{PresentationStats, QosMessage};
use g2g_core::memory::{GpuDevice, OwnedCudaBuffer};
use g2g_core::metrics::LatencySnapshot;
use g2g_core::{
    AllocationParams, AsyncElement, BusHandle, Caps, CapsConstraint, CapsSet, ClockCandidate,
    ClockPriority, ClockSync, ConfigureOutcome, Frame, G2gError, MemoryDomain, MonotonicClock,
    OutputSink, PipelinePacket, PropError, PropValue, PropertySpec, RawVideoFormat,
    MAX_LATENESS_PROPERTY, PROCESSING_DEADLINE_PROPERTY, QOS_INTERVAL_PROPERTY, SYNC_PROPERTY,
};

use crate::cuda::nv12_display_allocation;
use crate::cudadeviceid::{
    cuda_gpu_device, get_cuda_device_id, set_cuda_device_id, CUDA_DEVICE_ID_PROP,
    DEFAULT_CUDA_DEVICE_ID,
};
use crate::display_aspect::FORCE_ASPECT_RATIO_PROPERTY;
use crate::glnv12::{GlMode, GlState};
use crate::glwindow::{open_cuda_display, FramePresenter, GlVideo, GlWindow};
use crate::videofx::any_geometry;
use g2g_core::log::Target;

/// Worker thread name, also the prefix on the worker's error lines.
const WORKER_NAME: &str = "g2g-cudaglsink";

/// Sink-side handle set. Only `Send + Sync` state lives here so the
/// multi-thread runner can move the sink between tasks. The worker's frame
/// payload is the decoded CUDA buffer, still device-resident.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::cudaglsink::CudaGlSink;
///
/// let sink = CudaGlSink::new()
///     .with_title("g2g preview")
///     .with_max_lateness_ns(20_000_000);
/// ```
#[derive(Debug)]
pub struct CudaGlSink {
    window: GlWindow<OwnedCudaBuffer>,
    cuda_device_id: i32,
}

impl Default for CudaGlSink {
    fn default() -> Self {
        Self::new()
    }
}

impl CudaGlSink {
    pub fn new() -> Self {
        Self {
            window: GlWindow::new("io.glass2glass.CudaGlSink"),
            cuda_device_id: DEFAULT_CUDA_DEVICE_ID,
        }
    }

    pub fn with_title<S: Into<String>>(mut self, title: S) -> Self {
        self.window.title = title.into();
        self
    }

    pub fn with_app_id<S: Into<String>>(mut self, app_id: S) -> Self {
        self.window.app_id = app_id.into();
        self
    }

    /// QoS late-drop bound: once PTS pacing is engaged, a frame past its
    /// end by more than `ns` is dropped instead of presented late, so the
    /// sink catches up. The default is 5 ms, `u64::MAX` never drops.
    pub fn with_max_lateness_ns(mut self, ns: u64) -> Self {
        self.window.pacer.set_max_lateness_ns(ns);
        self
    }

    /// Post a running-stats `Qos` report every `ns` of clock time while frames
    /// present, on top of the per-drop reports. `0` (the default) reports only
    /// drops.
    pub fn with_qos_interval_ns(mut self, ns: u64) -> Self {
        self.window.pacer.set_report_interval_ns(ns);
        self
    }

    /// Attach the pipeline bus so QoS reports reach the application.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.window.pacer.set_bus(bus);
        self
    }

    /// Frames dropped by QoS late-drop (past their deadline beyond the bound).
    pub fn late_dropped(&self) -> u64 {
        self.window.pacer.late_dropped()
    }

    pub fn frames_presented(&self) -> u64 {
        self.window.frames_presented()
    }

    /// Glass-to-glass latency snapshot: source-side `arrival_ns` to the
    /// `eglSwapBuffers` that presents the frame. Untimed pipelines report
    /// `count = 0`.
    pub fn latency_snapshot(&self) -> LatencySnapshot {
        self.window.latency.snapshot()
    }
}

impl AsyncElement for CudaGlSink {
    fn latency(&self) -> g2g_core::LatencyReport {
        self.window.pacer.latency()
    }

    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn gpu_device(&self) -> Option<GpuDevice> {
        Some(cuda_gpu_device(self.cuda_device_id))
    }

    fn provide_clock(&self) -> Option<ClockCandidate> {
        Some(ClockCandidate::new(
            ClockPriority::Provider,
            alloc::sync::Arc::new(MonotonicClock),
        ))
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        // never consulted as a sink: negotiation reads caps_constraint_as_sink
        Ok(upstream_caps.clone())
    }

    /// Native NV12-only sink constraint (mirrors `KmsSink` / `WaylandSink`): the
    /// solver intersects this against the upstream decoder's NV12 `DerivedOutput`
    /// and lands fixed NV12 on the link, so an undecoded (non-NV12) chain fails
    /// loud in negotiation. Geometry stays open; the decoder fixates it. The
    /// CUDA-vs-system memory-domain check stays per-frame in `process`.
    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(any_geometry(RawVideoFormat::Nv12)))
    }

    /// Adopt the elected clock + base time so frames present at their PTS
    /// deadline rather than as fast as the EGL swap allows.
    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.window.pacer.set_clock_sync(sync);
    }

    /// Relay a late drop upstream: the runner forwards it onto the
    /// incoming link, where the producer can shed load.
    fn take_qos(&mut self) -> Option<QosMessage> {
        self.window.pacer.take_qos()
    }

    fn presentation_stats(&self) -> Option<PresentationStats> {
        Some(self.window.stats())
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[
            FORCE_ASPECT_RATIO_PROPERTY,
            MAX_LATENESS_PROPERTY,
            PROCESSING_DEADLINE_PROPERTY,
            QOS_INTERVAL_PROPERTY,
            SYNC_PROPERTY,
            CUDA_DEVICE_ID_PROP,
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name == "cuda-device-id" {
            return set_cuda_device_id(&mut self.cuda_device_id, self.window.is_open(), &value);
        }
        self.window.set_property(name, &value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if name == "cuda-device-id" {
            return Some(get_cuda_device_id(self.cuda_device_id));
        }
        self.window.get_property(name)
    }

    /// Presents from CUDA device memory only; declaring it lets the converter
    /// auto-plug splice a `CudaDownload`-free GPU path (or, behind a tee, a
    /// `CudaDownload` only on a sibling System branch).
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::Cuda)
    }

    /// Ask the producer to keep buffers in CUDA device memory
    /// so the `NvdecCuda` -> sink handoff stays on the GPU. The runner conveys
    /// this `MemoryDomainKind::Cuda` proposal to the decoder's
    /// `configure_allocation`. Returns `None` until the geometry is known (no
    /// proposal to make pre-`configure_pipeline`).
    fn propose_allocation(&self, caps: &Caps) -> Option<AllocationParams> {
        nv12_display_allocation(caps)
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.window.pacer.adopt_framerate(absolute_caps);
        let video = GlVideo::from_caps(absolute_caps)?;
        if video.mode != GlMode::Nv12 {
            return Err(G2gError::CapsMismatch);
        }
        let presenter = CudaPresenter {
            cuda_device_id: self.cuda_device_id,
        };
        self.window.open(video, WORKER_NAME, presenter)?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let Frame { domain, timing, .. } = match packet {
                PipelinePacket::DataFrame(frame) => frame,
                event => {
                    self.window.receive_event(event);
                    return Ok(());
                }
            };
            // This sink consumes CUDA device memory only; a system
            // frame means the chain forgot the NvdecCuda backend.
            let MemoryDomain::Cuda(buf) = domain else {
                return Err(G2gError::UnsupportedDomain);
            };
            if buf.device_ordinal != self.cuda_device_id {
                g2g_core::g2g_error!(
                    Target::category(WORKER_NAME),
                    "a frame on CUDA device {} reached a window on cuda-device-id {}",
                    buf.device_ordinal,
                    self.cuda_device_id
                );
                return Err(G2gError::UnsupportedDomain);
            }
            let element = g2g_core::log::short_type_name::<Self>();
            if !self.window.is_due(&timing, element).await? {
                return Ok(());
            }
            self.window.present(buf, timing.arrival_ns).await
        })
    }
}

// =================================================================
// Worker thread: the CUDA half of the shared Wayland + EGL worker
// =================================================================

/// The decoded planes are already in device memory, so this sink's "upload" is
/// the CUDA-GL interop copy into the NV12 textures; the window, the EGL context
/// and the present are the shared worker's ([`crate::glwindow`]).
struct CudaPresenter {
    cuda_device_id: i32,
}

impl FramePresenter for CudaPresenter {
    type Frame = OwnedCudaBuffer;

    fn upload(&mut self, gl: &mut GlState, frame: &OwnedCudaBuffer) -> Result<(), G2gError> {
        gl.upload_cuda(frame)
    }

    fn open_display(
        &self,
        egl: &crate::egl_library::Egl,
        native_display: khronos_egl::NativeDisplayType,
    ) -> Result<khronos_egl::Display, Box<dyn std::error::Error>> {
        open_cuda_display(egl, native_display, self.cuda_device_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::{DISPLAY_BUFFER_ALIGNMENT, DISPLAY_POOL_BUFFERS};
    use g2g_core::{Dim, Rate};
    use std::sync::Arc;

    fn nv12(w: u32, h: u32) -> Caps {
        Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(w),
            height: Dim::Fixed(h),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    #[test]
    fn configure_rejects_non_nv12() {
        let mut sink = CudaGlSink::new();
        let i420 = Caps::RawVideo {
            format: RawVideoFormat::I420,
            width: Dim::Fixed(640),
            height: Dim::Fixed(480),
            framerate: Rate::Any,
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        };
        assert_eq!(
            sink.configure_pipeline(&i420).err(),
            Some(G2gError::CapsMismatch)
        );
        assert!(!sink.window.is_open());
    }

    #[test]
    fn configure_rejects_odd_dims() {
        let mut sink = CudaGlSink::new();
        match sink.configure_pipeline(&nv12(641, 480)) {
            Err(G2gError::CapsMismatch) => {}
            other => panic!("expected CapsMismatch on odd dims, got {other:?}"),
        }
    }

    #[derive(Debug)]
    struct NoAllocation;
    impl g2g_core::memory::CudaKeepAlive for NoAllocation {}

    struct NullSink;
    impl OutputSink for NullSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<g2g_core::PushOutcome, G2gError>> {
            packet_slot.take();
            core::task::Poll::Ready(Ok(g2g_core::PushOutcome::Accepted))
        }
    }

    fn cuda_frame(device_ordinal: i32) -> PipelinePacket {
        let buffer = OwnedCudaBuffer::new(
            0,
            0,
            320,
            320,
            320,
            240,
            0,
            device_ordinal,
            Arc::new(NoAllocation),
        );
        PipelinePacket::DataFrame(Frame::new(
            MemoryDomain::Cuda(buffer),
            g2g_core::FrameTiming::default(),
            0,
        ))
    }

    #[tokio::test]
    async fn a_frame_from_another_cuda_device_is_refused() {
        let mut sink = CudaGlSink::new();
        sink.set_property("cuda-device-id", PropValue::Int(1))
            .expect("settable before the window opens");
        assert_eq!(sink.gpu_device().map(|device| device.ordinal), Some(1));
        assert_eq!(
            sink.process(cuda_frame(0), &mut NullSink).await.err(),
            Some(G2gError::UnsupportedDomain)
        );
        assert_eq!(
            sink.process(cuda_frame(1), &mut NullSink).await.err(),
            Some(G2gError::NotConfigured),
            "a frame on the window's device gets past the check"
        );
    }

    #[test]
    fn proposes_cuda_device_memory() {
        use g2g_core::MemoryDomainKind;
        let sink = CudaGlSink::new();
        let p = sink
            .propose_allocation(&nv12(1920, 1080))
            .expect("fixed-geometry NV12 yields a proposal");
        assert_eq!(p.domain, MemoryDomainKind::Cuda);
        assert_eq!(p.size_bytes, 1920 * 1080 * 3 / 2);
        assert_eq!(p.align, DISPLAY_BUFFER_ALIGNMENT);
        assert_eq!(p.min_buffers, DISPLAY_POOL_BUFFERS);
    }
}
