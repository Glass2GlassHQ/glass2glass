// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! On-screen live demo of the HDR swapchain present: a 10-bit HDR10 (PQ,
//! BT.2020) clip is decoded on the GPU via `VK_KHR_video_*` into an `Rgba16Float`
//! texture holding the stream's PQ-encoded R'G'B' (the decoder's passthrough
//! output), and presented by [`WgpuSink`] on a surface of the decode device
//! configured with the best HDR colour space it offers (BT.2100 PQ, falling back
//! to scRGB linear, then SDR) plus BT.2020 mastering metadata.
//!
//! Each texture goes into the sink as a `DataFrame` with a PTS, so the present
//! runs through the shared presentation pacer. This demo elects no clock, so the
//! pacer answers "present now" and the redraw loop's cadence still drives the
//! screen; in a graph with a clock the same element holds each frame to its PTS
//! and drops late ones.
//!
//! Window + event loop belong to the app, which is why this is an example, not a
//! self-checking test. Whether the picture is actually HDR on screen depends on
//! the display (an HDR monitor in HDR mode) and the compositor (Wayland
//! colour-management / Windows Advanced Color); the terminal prints the
//! negotiated colour space so you can see what was picked.
//!
//! Run (needs a Vulkan H.265 decode + present GPU, e.g. the RTX 3060, and a
//! display; ideally an HDR display in HDR mode):
//!
//! ```sh
//! cargo run --release -p g2g-plugins --features vulkan-video,hdr-present \
//!     --example vulkan_video_hdr_on_screen                 # bundled PQ clip
//! cargo run --release -p g2g-plugins --features vulkan-video,hdr-present \
//!     --example vulkan_video_hdr_on_screen -- my_hdr10.hevc
//! ```
//!
//! Close the window (or Esc) to quit.

use std::sync::Arc;
use std::time::{Duration, Instant};

use g2g_core::frame::Frame;
use g2g_core::memory::OwnedWgpuTexture;
use g2g_core::runtime::block_on;
use g2g_core::{
    AsyncElement, Caps, Dim, FrameTiming, G2gError, MemoryDomain, OutputSink, PipelinePacket,
    PushOutcome, Rate, RawVideoFormat, Segment,
};
use g2g_plugins::gpu::{GpuContext, WgpuTextureKeepAlive};
use g2g_plugins::vulkanvideo::{
    extract_h265_parameter_sets, open_h265_decode_device, to_std_h265_params, VulkanVideoError,
};
use g2g_plugins::wgpusink::{hdr_surface_format, WgpuSink};

use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

/// Bundled 640x480 HDR10 (PQ / BT.2020) clip so the demo runs with no arguments.
const BUNDLED_CLIP: &[u8] = include_bytes!("../tests/fixtures/h265_640x480_pq.hevc");
const W: u32 = 640;
const H: u32 = 480;

/// Playback pacing (~15 fps) so the loop is easy to follow.
const FRAME_INTERVAL: Duration = Duration::from_millis(66);

struct App {
    // The decode device must outlive the textures + sink.
    _device: g2g_plugins::vulkanvideo::VulkanVideoDevice,
    ctx: GpuContext,
    textures: Vec<wgpu::Texture>,
    window: Option<Arc<Window>>,
    sink: Option<WgpuSink>,
    idx: usize,
    last_advance: Instant,
}

impl App {
    fn ensure_sink(&mut self, width: u32, height: u32) {
        if self.sink.is_some() || width == 0 || height == 0 {
            return;
        }
        let window = self.window.as_ref().expect("window set before ensure_sink");
        let surface = self
            .ctx
            .instance
            .create_surface(window.clone())
            .expect("create surface");
        let Some(mut config) = surface.get_default_config(&self.ctx.adapter, width, height) else {
            eprintln!("the decode GPU cannot present to this window (on a PRIME laptop the display GPU differs, which HDR present does not bridge)");
            return;
        };
        match hdr_surface_format(&surface.get_capabilities(&self.ctx.adapter)) {
            Some((format, color_space)) => {
                config.format = format;
                config.color_space = color_space;
            }
            None => {
                eprintln!("the surface offers no HDR colour space; presenting PQ values as SDR")
            }
        }
        eprintln!(
            "HDR present: colour space = {:?}, format = {:?}",
            config.color_space, config.format
        );
        let mut sink = WgpuSink::with_surface(self.ctx.clone(), surface, config);
        sink.configure_pipeline(&Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(W),
            height: Dim::Fixed(H),
            framerate: Rate::Fixed(15 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        })
        .expect("sink configure");
        block_on(sink.process(PipelinePacket::Segment(Segment::new()), &mut NullSink))
            .expect("segment");
        self.sink = Some(sink);
    }

    fn present_current(&mut self) {
        let Some(sink) = self.sink.as_mut() else {
            return;
        };
        if self.textures.is_empty() {
            return;
        }
        // The current texture as a paced DataFrame; its PTS is where the clip's
        // 15 fps playback would put it, which is what a clocked graph paces to.
        let frame = Frame::new(
            MemoryDomain::WgpuTexture(OwnedWgpuTexture::new(
                W,
                H,
                Arc::new(WgpuTextureKeepAlive::new(
                    self.ctx.device.clone(),
                    self.ctx.queue.clone(),
                    self.textures[self.idx].clone(),
                )),
            )),
            FrameTiming {
                pts_ns: self.idx as u64 * FRAME_INTERVAL.as_nanos() as u64,
                ..FrameTiming::default()
            },
            self.idx as u64,
        );
        if let Err(e) = block_on(sink.process(PipelinePacket::DataFrame(frame), &mut NullSink)) {
            eprintln!("present error: {e:?}");
        }
        let n = sink.presented_count();
        if n % 120 == 0 && n > 0 {
            eprintln!(
                "  presented {n} frames (looping {} textures)",
                self.textures.len()
            );
        }
        if self.last_advance.elapsed() >= FRAME_INTERVAL {
            self.idx = (self.idx + 1) % self.textures.len();
            self.last_advance = Instant::now();
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("g2g: Vulkan Video HDR10 present")
            .with_inner_size(winit::dpi::PhysicalSize::new(W, H));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let size = window.inner_size();
        self.window = Some(window);
        self.ensure_sink(size.width, size.height);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested
            | WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: Key::Named(NamedKey::Escape),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => event_loop.exit(),
            WindowEvent::Resized(new) => {
                if self.sink.is_none() {
                    self.ensure_sink(new.width, new.height);
                } else if let Some(sink) = self.sink.as_mut() {
                    sink.resize(new.width, new.height);
                }
            }
            WindowEvent::RedrawRequested => {
                self.present_current();
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    let clip: Vec<u8> = match std::env::args().nth(1) {
        Some(path) => std::fs::read(&path).expect("read clip"),
        None => BUNDLED_CLIP.to_vec(),
    };

    let device = match block_on(open_h265_decode_device()) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("no Vulkan H.265 decode device: {e:?}");
            return;
        }
    };
    let ps = extract_h265_parameter_sets(&clip).expect("vps/sps/pps");
    let std_ps = to_std_h265_params(&ps);
    let session = device.create_h265_session(&std_ps, W, H).expect("session");
    // Passthrough GPU decode: the Rgba16Float texture keeps the stream's PQ
    // encoding, which a PQ surface presents directly.
    let mut dec = match device.create_h265_dpb_decoder_gpu(&session, &ps) {
        Ok(d) => d,
        Err(VulkanVideoError::NoComputeQueue) => {
            eprintln!("no distinct compute queue for the GPU-texture path");
            return;
        }
        Err(e) => {
            eprintln!("build GPU decoder: {e:?}");
            return;
        }
    };
    let textures = dec
        .decode_all_to_textures(&clip)
        .expect("decode to textures");
    drop(dec);
    drop(session);
    eprintln!("decoded {} HDR textures; opening window", textures.len());

    let event_loop = EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        ctx: device.gpu_context(),
        _device: device,
        textures,
        window: None,
        sink: None,
        idx: 0,
        last_advance: Instant::now(),
    };
    event_loop.run_app(&mut app).expect("run app");
}

/// A discarding sink for the terminal present element (it forwards nothing).
struct NullSink;
impl OutputSink for NullSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        packet_slot.take();
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}
