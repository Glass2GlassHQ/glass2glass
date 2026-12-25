// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! EGL + GL ES renderer for the GL display sinks, over the shared Wayland window
//! worker ([`crate::waylandwindow`]).
//!
//! Brings up an EGL display + GL ES 3 context on a `wl_egl_window` over the
//! worker's `wl_surface`, builds the [`GlState`] for the negotiated layout, and
//! presents each frame with `eglSwapBuffers`. The sink supplies a
//! [`FramePresenter`] for the one per-sink step (a CUDA device->texture copy for
//! [`crate::cudaglsink`], a `glTexSubImage2D` for [`crate::glsink`]).

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};

use khronos_egl as egl;
use smithay_client_toolkit::reexports::client::{protocol::wl_surface, Connection, Proxy};
use wayland_egl::WlEglSurface;

use crate::clock::wait_to_present;
use crate::display_aspect::{
    display_size, letterbox, picture_point_in, ViewportRectangle, FORCE_ASPECT_RATIO_NAME,
};
use crate::glnv12::{GlMode, GlState};
use crate::waylandwindow::run_window;
use crate::windowworker::{
    present_on_worker, WindowParams, WindowRenderer, WorkerChannels, WorkerCmd,
};
use crate::worker_ready::{admit_frame, Handshake};
use g2g_core::element::PresentationStats;
use g2g_core::metrics::LatencyHistogram;
use g2g_core::{
    Caps, Colorimetry, Dim, FrameTiming, G2gError, HardwareError, PipelinePacket, PixelAspect,
    PresentationPacer, PropError, PropValue, RawVideoFormat,
};
use smithay_client_toolkit::reexports::calloop::channel::{channel, Channel, Sender};

const EGL_PLATFORM_WAYLAND_KHR: egl::Enum = 0x31D8;

/// The per-sink half of the worker: which pixel layout to build the GL state
/// for, and how to get one frame's pixels into it. The draw itself (program,
/// textures, quad) and the present are shared.
pub(crate) trait FramePresenter: 'static {
    /// Payload the sink hands over the channel (a CUDA buffer, a byte vector).
    type Frame: Send + 'static;

    /// Upload `frame` into `gl`'s textures. The worker draws and presents them.
    fn upload(&mut self, gl: &mut GlState, frame: &Self::Frame) -> Result<(), G2gError>;

    fn open_display(
        &self,
        egl: &crate::egl_library::Egl,
        native_display: egl::NativeDisplayType,
    ) -> Result<egl::Display, Box<dyn std::error::Error>> {
        // Vivante's eglGetDisplay takes its platform from VIV_EGL_PLATFORM and fails on a wl_display
        // SAFETY: `native_display` is the live connection's libwayland `*mut wl_display`,
        // valid for the worker thread's lifetime (the `Connection` outlives the EGL
        // display via the caller's `conn`); `get_platform_display` only records the
        // handle, and the attribute list ends in ATTRIB_NONE.
        Ok(unsafe {
            egl.get_platform_display(
                EGL_PLATFORM_WAYLAND_KHR,
                native_display,
                &[egl::ATTRIB_NONE],
            )
        }?)
    }
}

/// The caps fields that determine the textures, convert shader and window geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GlVideo {
    pub width: u32,
    pub height: u32,
    pub mode: GlMode,
    pub colorimetry: Colorimetry,
    pub pixel_aspect: PixelAspect,
}

impl GlVideo {
    pub(crate) fn from_caps(caps: &Caps) -> Result<Self, G2gError> {
        let &Caps::RawVideo {
            format,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            colorimetry,
            pixel_aspect,
            ..
        } = caps
        else {
            return Err(G2gError::CapsMismatch);
        };
        let mode = match format {
            RawVideoFormat::Nv12 => GlMode::Nv12,
            RawVideoFormat::Rgba8 => GlMode::Rgba,
            _ => return Err(G2gError::CapsMismatch),
        };
        // NV12 chroma is subsampled: odd geometry has no well-defined plane.
        let odd_chroma = mode == GlMode::Nv12 && (width % 2 != 0 || height % 2 != 0);
        if width == 0 || height == 0 || odd_chroma {
            return Err(G2gError::CapsMismatch);
        }
        Ok(Self {
            width,
            height,
            mode,
            colorimetry,
            pixel_aspect,
        })
    }

    pub(crate) fn window_size(self, force_aspect: bool) -> (u32, u32) {
        if force_aspect {
            display_size(self.width, self.height, self.pixel_aspect)
        } else {
            (self.width, self.height)
        }
    }

    pub(crate) fn viewport(
        self,
        force_aspect: bool,
        (width, height): (u32, u32),
    ) -> ViewportRectangle {
        if force_aspect {
            letterbox(self.width, self.height, self.pixel_aspect, width, height)
        } else {
            ViewportRectangle::whole(width, height)
        }
    }
}

// CUDA registers only textures of a GL context on its own GPU, and a hybrid laptop's default EGL is the iGPU's
#[cfg(feature = "cuda-gl")]
pub(crate) fn open_cuda_display(
    egl: &crate::egl_library::Egl,
    native_display: egl::NativeDisplayType,
    cuda_device_id: i32,
) -> Result<egl::Display, Box<dyn std::error::Error>> {
    let device = crate::egldevice::cuda_egl_device(egl, cuda_device_id)?;
    // SAFETY: as for `get_platform_display` in `open_display`.
    let display = unsafe {
        egl.get_platform_display(
            EGL_PLATFORM_WAYLAND_KHR,
            native_display,
            &[
                crate::egldevice::EGL_DEVICE_EXT as egl::Attrib,
                device as egl::Attrib,
                egl::ATTRIB_NONE,
            ],
        )
    }?;
    Ok(display)
}

// The window, its worker thread and the pacing of a GL sink that hands over frames of type `F`.
pub(crate) struct GlWindow<F> {
    pub(crate) title: String,
    pub(crate) app_id: String,
    pub(crate) pacer: PresentationPacer,
    pub(crate) latency: Arc<LatencyHistogram>,
    cmd_tx: Option<Sender<WorkerCmd<F>>>,
    startup: Option<Arc<Handshake>>,
    worker: Option<JoinHandle<()>>,
    video: Option<GlVideo>,
    force_aspect: Arc<AtomicBool>,
    frames_presented: Arc<AtomicU64>,
    window_closed: Arc<AtomicBool>,
}

impl<F> core::fmt::Debug for GlWindow<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GlWindow")
            .field("title", &self.title)
            .field("video", &self.video)
            .field("frames_presented", &self.frames_presented())
            .finish()
    }
}

impl<F> Drop for GlWindow<F> {
    fn drop(&mut self) {
        self.close();
    }
}

impl<F> GlWindow<F> {
    pub(crate) fn new(app_id: &str) -> Self {
        Self {
            title: String::from("glass2glass"),
            app_id: String::from(app_id),
            pacer: PresentationPacer::for_video_sink(),
            latency: Arc::new(LatencyHistogram::new()),
            cmd_tx: None,
            startup: None,
            worker: None,
            video: None,
            force_aspect: Arc::new(AtomicBool::new(true)),
            frames_presented: Arc::default(),
            window_closed: Arc::default(),
        }
    }

    pub(crate) fn is_open(&self) -> bool {
        self.worker.is_some()
    }

    pub(crate) fn frames_presented(&self) -> u64 {
        self.frames_presented.load(Ordering::Relaxed)
    }

    pub(crate) fn stats(&self) -> PresentationStats {
        PresentationStats {
            presented: self.frames_presented(),
            dropped: 0,
            late_dropped: self.pacer.late_dropped(),
        }
    }

    pub(crate) fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        if name == FORCE_ASPECT_RATIO_NAME {
            let force = value.as_bool().ok_or(PropError::Type)?;
            self.force_aspect.store(force, Ordering::Relaxed);
            return Ok(());
        }
        self.pacer
            .set_property(name, value)
            .unwrap_or(Err(PropError::Unknown))
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        if name == FORCE_ASPECT_RATIO_NAME {
            return Some(PropValue::Bool(self.force_aspect.load(Ordering::Relaxed)));
        }
        self.pacer.get_property(name)
    }

    pub(crate) fn open<P: FramePresenter<Frame = F> + Send>(
        &mut self,
        video: GlVideo,
        worker_name: &'static str,
        presenter: P,
    ) -> Result<(), G2gError>
    where
        F: Send + 'static,
    {
        // The worker owns the textures, shader and window. Reopen it when their caps change.
        if self.is_open() {
            if self.video == Some(video) {
                return Ok(());
            }
            self.close();
        }

        let (tx, rx) = channel();
        let force_aspect = Arc::clone(&self.force_aspect);
        let (width, height) = video.window_size(force_aspect.load(Ordering::Relaxed));
        let params = WindowParams {
            width,
            height,
            title: self.title.clone(),
            app_id: self.app_id.clone(),
            fullscreen: false,
            log_tag: worker_name,
            keyboard_grab: false,
        };
        let startup = Arc::new(Handshake::new());
        let failed = Arc::clone(&startup);
        let channels = WorkerChannels {
            rx,
            presented: Arc::clone(&self.frames_presented),
            latency: Arc::clone(&self.latency),
            ready: Arc::clone(&startup),
            window_closed: Arc::clone(&self.window_closed),
            input: None,
            cursor_shapes: None,
            clipboard: None,
        };

        let worker = thread::Builder::new()
            .name(String::from(worker_name))
            .spawn(move || {
                if let Err(e) = run_gl_window(presenter, video, force_aspect, params, channels) {
                    std::eprintln!("{worker_name} worker error: {e:?}");
                    failed.fail(alloc::format!("{e:?}"));
                }
            })
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;

        self.startup = Some(startup);
        self.cmd_tx = Some(tx);
        self.worker = Some(worker);
        self.video = Some(video);
        Ok(())
    }

    // false for a frame that arrives while the window opens, too late or outside the segment
    pub(crate) async fn is_due(
        &mut self,
        timing: &FrameTiming,
        element: &'static str,
    ) -> Result<bool, G2gError> {
        if !admit_frame(&mut self.startup, &self.pacer, element)? {
            return Ok(false);
        }
        let presented = self.frames_presented();
        Ok(wait_to_present(self.pacer.judge(timing, presented)).await)
    }

    // returns once the worker has presented the frame
    pub(crate) async fn present(&self, frame: F, arrival_ns: u64) -> Result<(), G2gError> {
        let tx = self.cmd_tx.as_ref().ok_or(G2gError::NotConfigured)?;
        present_on_worker(tx, frame, arrival_ns, &self.window_closed).await
    }

    pub(crate) fn receive_event(&mut self, event: PipelinePacket) {
        match event {
            PipelinePacket::CapsChanged(caps) => self.pacer.adopt_framerate(&caps),
            PipelinePacket::Segment(segment) => self.pacer.set_segment(segment),
            PipelinePacket::Flush => self.pacer.flush(),
            PipelinePacket::Eos => self.close(),
            _ => {}
        }
    }

    fn close(&mut self) {
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(WorkerCmd::Shutdown);
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Open the GL window and run the shared present loop until the sink sends
/// `Shutdown` (or the compositor closes the window). Runs on the sink's worker
/// thread and returns when the loop exits.
fn run_gl_window<P: FramePresenter>(
    presenter: P,
    video: GlVideo,
    force_aspect: Arc<AtomicBool>,
    params: WindowParams,
    channels: WorkerChannels<Channel<WorkerCmd<P::Frame>>>,
) -> Result<(), Box<dyn std::error::Error>> {
    run_window(
        |conn, wl_surface, width, height| {
            let (egl, gl) = EglWindow::new(&presenter, conn, wl_surface, width, height)?;
            // SAFETY: `gl` wraps the GL ES 3 context `EglWindow::new` made
            // current on this thread.
            let state = unsafe {
                GlState::build(
                    gl,
                    video.width,
                    video.height,
                    video.mode,
                    video.colorimetry,
                    None,
                )
            }?;
            Ok(GlRenderer {
                gl: state,
                egl,
                presenter,
                video,
                force_aspect,
                target_size: (width, height),
            })
        },
        params,
        channels,
    )
}

/// The GL half of the worker: upload, draw into the viewport, then `eglSwapBuffers`.
/// `gl` is declared before `egl` so the GL state is dropped while its context is
/// still alive.
struct GlRenderer<P: FramePresenter> {
    gl: GlState,
    egl: EglWindow,
    presenter: P,
    video: GlVideo,
    force_aspect: Arc<AtomicBool>,
    target_size: (u32, u32),
}

impl<P: FramePresenter> GlRenderer<P> {
    fn viewport(&self) -> ViewportRectangle {
        self.video
            .viewport(self.force_aspect.load(Ordering::Relaxed), self.target_size)
    }
}

impl<P: FramePresenter> WindowRenderer for GlRenderer<P> {
    type Frame = P::Frame;

    fn present(&mut self, frame: &Self::Frame) -> Result<(), G2gError> {
        let viewport = self.viewport();
        self.presenter.upload(&mut self.gl, frame)?;
        self.gl.draw_in_window(viewport, self.target_size.1);
        self.egl.swap()
    }

    fn resize(&mut self, width: u32, height: u32) {
        if (width, height) != self.target_size {
            self.egl.wl_egl.resize(width as i32, height as i32, 0, 0);
            self.target_size = (width, height);
        }
    }

    fn picture_point(&self, surface_x: f64, surface_y: f64) -> Option<(u32, u32)> {
        picture_point_in(
            self.viewport(),
            self.video.width,
            self.video.height,
            surface_x,
            surface_y,
        )
    }
}

// =================================================================
// EGL on a Wayland surface
// =================================================================

/// EGL display + context + window surface over a `wl_surface`. Kept alive for
/// the worker's lifetime: the `WlEglSurface` must outlive the EGL surface, which
/// must outlive the `wl_surface`.
struct EglWindow {
    egl: crate::egl_library::Egl,
    display: egl::Display,
    surface: egl::Surface,
    context: egl::Context,
    wl_egl: WlEglSurface,
}

impl EglWindow {
    /// Bring up EGL on `wl_surface` at `width` x `height`, make the GL ES 3
    /// context current on this thread, and load the GL entry points.
    fn new<P: FramePresenter>(
        presenter: &P,
        conn: &Connection,
        wl_surface: &wl_surface::WlSurface,
        width: u32,
        height: u32,
    ) -> Result<(Self, glow::Context), Box<dyn std::error::Error>> {
        let egl = crate::egl_library::load()?;

        // The wl_display raw pointer on wayland-client 0.31. The display is a
        // special global; `backend().display_ptr()` returns the libwayland
        // `*mut wl_display` EGL wants as its native display handle.
        let display_ptr = conn.backend().display_ptr() as *mut c_void;
        let display = presenter.open_display(&egl, display_ptr)?;
        egl.initialize(display)?;
        egl.bind_api(egl::OPENGL_ES_API)?;

        let config_attribs = [
            egl::SURFACE_TYPE,
            egl::WINDOW_BIT,
            egl::RENDERABLE_TYPE,
            egl::OPENGL_ES3_BIT, // GLES 3 for R8/RG8 single/two-channel textures
            egl::RED_SIZE,
            8,
            egl::GREEN_SIZE,
            8,
            egl::BLUE_SIZE,
            8,
            egl::NONE,
        ];
        let config = egl
            .choose_first_config(display, &config_attribs)?
            .ok_or("no matching EGL config")?;

        let context_attribs = [egl::CONTEXT_MAJOR_VERSION, 3, egl::NONE];
        let context = egl.create_context(display, config, None, &context_attribs)?;

        // wl_egl_window from the SCTK surface; EGL window surface on top of it.
        let wl_egl = WlEglSurface::new(wl_surface.id(), width as i32, height as i32)?;
        // SAFETY: `wl_egl.ptr()` is a live `wl_egl_window` for this display/config;
        // `wl_egl` is moved into the returned struct, so it outlives the surface.
        let surface = unsafe {
            egl.create_window_surface(
                display,
                config,
                wl_egl.ptr() as *mut core::ffi::c_void,
                None,
            )
        }?;
        egl.make_current(display, Some(surface), Some(surface), Some(context))?;
        // mesa's swap waits for a frame callback at any interval above 0, and a hidden window gets none
        egl.swap_interval(display, 0)?;

        // glow loads GL ES entry points through eglGetProcAddress.
        // SAFETY: `egl.get_proc_address` resolves GL ES symbols against the context
        // just made current; glow only invokes the returned pointers as the GL
        // entry points whose names it passed.
        let gl = unsafe {
            glow::Context::from_loader_function(|s| match egl.get_proc_address(s) {
                Some(p) => p as *const core::ffi::c_void,
                None => core::ptr::null(),
            })
        };

        Ok((
            Self {
                egl,
                display,
                surface,
                context,
                wl_egl,
            },
            gl,
        ))
    }

    fn swap(&self) -> Result<(), G2gError> {
        self.egl
            .swap_buffers(self.display, self.surface)
            .map_err(|_| G2gError::Hardware(HardwareError::Other))
    }
}

impl Drop for EglWindow {
    fn drop(&mut self) {
        // Tear down the EGL display / context / surface the worker created. A
        // mid-stream resolution change respawns the worker, so without this each
        // resize leaks an EGL context + surface. Best-effort; the worker is
        // exiting. Releasing the current context first, then destroying the
        // surface here (this Drop runs before the `wl_egl` field drops its
        // backing `wl_egl_window`) keeps the required outlives ordering.
        let _ = self.egl.make_current(self.display, None, None, None);
        let _ = self.egl.destroy_surface(self.display, self.surface);
        let _ = self.egl.destroy_context(self.display, self.context);
        let _ = self.egl.terminate(self.display);
    }
}
