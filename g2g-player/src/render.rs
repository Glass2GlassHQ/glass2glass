// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::ffi::c_void;
use std::sync::Arc;

#[cfg(feature = "vulkan-video")]
use g2g_core::memory::SystemSlice;
use g2g_core::meta::HdrStaticMeta;
#[cfg(feature = "vulkan-video")]
use g2g_core::MemoryDomain;
use g2g_core::{Caps, Frame, G2gError};
use g2g_plugins::assrender::AssTarget;
use g2g_plugins::glnv12::{GlTarget, GlVideoRenderer};
use g2g_plugins::pngenc::png_of_rgba;
use g2g_plugins::software_render::{SoftwareTarget, SoftwareVideoRenderer};
#[cfg(feature = "vulkan-video")]
use g2g_plugins::vulkandownload::read_vulkan_texture;
use g2g_plugins::{display_size, FilledRectangle, OverlayImage, ViewportRectangle};

use crate::picture_filters::video_size_of;
use crate::subtitles::ShowingCues;
use crate::videosink::DueFrame;
use crate::{OsdDimensions, Player, Shared};

#[derive(Debug)]
struct FrameFeed {
    shared: Arc<Shared>,
    current: Option<DueFrame>,
    configured_caps: Option<Caps>,
    subtitle_image: Option<SubtitleImage>,
    subtitle_images_drawn: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Screenshot {
    pub width: u32,
    pub height: u32,
    // tightly packed, top row first
    pub rgba: Vec<u8>,
}

impl Screenshot {
    pub fn to_png(&self) -> Vec<u8> {
        png_of_rgba(&self.rgba, (self.width, self.height))
            .expect("the pixels fill the picture, and memory takes every write")
    }
}

#[derive(Debug)]
struct SubtitleImage {
    showing: ShowingCues,
    image: OverlayImage,
}

impl FrameFeed {
    fn new(player: &Player) -> Self {
        Self {
            shared: player.shared.clone(),
            current: None,
            configured_caps: None,
            subtitle_image: None,
            subtitle_images_drawn: 0,
        }
    }

    fn advance(&mut self) -> Option<&DueFrame> {
        let pending = self.shared.frames.take_for_render();
        if self
            .shared
            .hide_video
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            self.current = None;
            return None;
        }
        if let Some(frame) = pending {
            self.current = Some(frame);
        }
        self.current.as_ref()
    }

    fn latest(&mut self) -> Option<(&DueFrame, Option<&Caps>)> {
        self.advance()?;
        let current = self.current.as_ref()?;
        if self.configured_caps.as_ref() == Some(&current.caps) {
            return Some((current, None));
        }
        self.configured_caps = Some(current.caps.clone());
        Some((current, Some(&current.caps)))
    }

    fn screenshot(
        &mut self,
        draw: impl FnOnce(&mut Self, &Caps, (u32, u32)) -> Result<Vec<u8>, G2gError>,
    ) -> Result<Option<Screenshot>, G2gError> {
        let Some(frame) = self.advance() else {
            return Ok(None);
        };
        let caps = frame.caps.clone();
        let stored = video_size_of(&caps).expect("playervideosink caps have a fixed size");
        let Caps::RawVideo { pixel_aspect, .. } = &caps else {
            return Err(G2gError::CapsMismatch);
        };
        let (width, height) = display_size(stored.width, stored.height, *pixel_aspect);
        let rgba = draw(self, &caps, (width, height));
        // the host has not drawn the frame this took
        self.shared.frames.request_redraw();
        Ok(Some(Screenshot {
            width,
            height,
            rgba: rgba?,
        }))
    }

    fn draw_in_software(
        &mut self,
        renderer: &mut SoftwareVideoRenderer,
        target: &mut SoftwareTarget<'_>,
    ) -> Result<ViewportRectangle, G2gError> {
        let frame = &self.current.as_ref().ok_or(G2gError::NotConfigured)?.frame;
        renderer.set_stream_peak_nits(stream_peak_nits(frame));
        renderer.set_scale_method(self.shared.scaling.method());
        #[cfg(feature = "vulkan-video")]
        let read_back = match &frame.domain {
            MemoryDomain::VulkanTexture(texture) => {
                let bytes = read_vulkan_texture(texture)?.into_boxed_slice();
                Some(MemoryDomain::System(SystemSlice::from_boxed(bytes)))
            }
            _ => None,
        };
        #[cfg(not(feature = "vulkan-video"))]
        let read_back = None;
        let picture = renderer.draw(read_back.as_ref().unwrap_or(&frame.domain), target)?;
        SoftwareVideoRenderer::draw_rectangles(&self.overlay_in_target(picture), target);
        if let Some(subtitles) = self.subtitles_in_target(picture) {
            SoftwareVideoRenderer::draw_image(subtitles, target);
        }
        Ok(picture)
    }

    fn software_screenshot(&mut self) -> Result<Option<Screenshot>, G2gError> {
        self.screenshot(|feed, caps, (width, height)| {
            let mut rgba = vec![0; width as usize * height as usize * 4];
            let mut renderer = SoftwareVideoRenderer::new();
            renderer.configure(caps)?;
            let mut target = SoftwareTarget::new(&mut rgba, width, height);
            feed.draw_in_software(&mut renderer, &mut target)?;
            Ok(rgba)
        })
    }

    fn overlay_in_target(&self, picture: ViewportRectangle) -> Vec<FilledRectangle> {
        let overlay = self.shared.overlay.lock().expect("overlay lock");
        if overlay.is_empty() {
            return Vec::new();
        }
        let drawn = self.current.as_ref().expect("a frame was drawn");
        let size = video_size_of(&drawn.caps).expect("playervideosink caps have a fixed size");
        let scale_x = picture.width as f32 / size.width as f32;
        let scale_y = picture.height as f32 / size.height as f32;
        overlay
            .iter()
            .map(|rectangle| {
                let [red, green, blue] = rectangle.colour;
                FilledRectangle {
                    x: picture.x as f32 + rectangle.x as f32 * scale_x,
                    y: picture.y as f32 + rectangle.y as f32 * scale_y,
                    width: rectangle.width as f32 * scale_x,
                    height: rectangle.height as f32 * scale_y,
                    rgba: [red, green, blue, rectangle.alpha],
                }
            })
            .collect()
    }

    fn subtitles_in_target(&mut self, picture: ViewportRectangle) -> Option<&OverlayImage> {
        let current = self.current.as_ref()?;
        let pts_ns = current.frame.timing.pts_ns;
        let video = video_size_of(&current.caps).expect("playervideosink caps have a fixed size");
        let mut subtitles = self.shared.subtitles.lock().expect("subtitles lock");
        let showing = subtitles.showing_at(pts_ns);
        let size = (picture.width, picture.height);
        if showing.is_empty() || picture.width == 0 || picture.height == 0 {
            self.subtitle_image = None;
            return None;
        }
        let cached = self.subtitle_image.take().filter(|cached| {
            cached.showing == showing && (cached.image.width, cached.image.height) == size
        });
        let mut drawn = match cached {
            Some(cached) => cached,
            None => {
                let mut rgba = vec![0; picture.width as usize * picture.height as usize * 4];
                let target = AssTarget {
                    width: picture.width,
                    height: picture.height,
                    video_height: video.height,
                };
                subtitles.render(&mut rgba, target, pts_ns);
                self.subtitle_images_drawn += 1;
                SubtitleImage {
                    showing,
                    image: OverlayImage {
                        placement: picture,
                        width: picture.width,
                        height: picture.height,
                        rgba: rgba.into(),
                        generation: self.subtitle_images_drawn,
                    },
                }
            }
        };
        drawn.image.placement = picture;
        Some(&self.subtitle_image.insert(drawn).image)
    }

    fn report_drawn(&self, picture: ViewportRectangle, (width, height): (u32, u32)) {
        self.shared.set_osd_dimensions(OsdDimensions {
            width,
            height,
            margin_left: picture.x,
            margin_top: picture.y,
            margin_right: width - picture.x - picture.width,
            margin_bottom: height - picture.y - picture.height,
        });
    }
}

fn stream_peak_nits(frame: &Frame) -> Option<f32> {
    let meta = frame.meta.get::<HdrStaticMeta>()?;
    let mastering_peak = meta.mastering.map(|mastering| mastering.max_luminance);
    let brightest_pixel = meta.max_content_light_level.map(f32::from);
    // CTA-861.3 writes an unknown light level as 0
    [mastering_peak, brightest_pixel]
        .into_iter()
        .flatten()
        .find(|&nits| nits > 0.0)
}

#[derive(Debug)]
pub struct GlRenderContext {
    feed: FrameFeed,
    renderer: GlVideoRenderer,
}

impl GlRenderContext {
    pub fn new(
        player: &Player,
        get_proc_address: impl Fn(&str) -> *const c_void + 'static,
    ) -> Self {
        Self {
            feed: FrameFeed::new(player),
            renderer: GlVideoRenderer::new(get_proc_address),
        }
    }

    /// # Safety
    /// The GL context `get_proc_address` resolves entry points for must be
    /// current, with `target.framebuffer` a framebuffer of it.
    pub unsafe fn render(&mut self, target: GlTarget) -> Result<(), G2gError> {
        self.renderer
            .set_scale_method(self.feed.shared.scaling.method());
        let Some((frame, new_caps)) = self.feed.latest() else {
            // SAFETY: forwarded from the caller.
            unsafe { self.renderer.clear(target) };
            return Ok(());
        };
        if let Some(caps) = new_caps {
            self.renderer.configure(caps)?;
        }
        self.renderer
            .set_stream_peak_nits(stream_peak_nits(&frame.frame));
        // SAFETY: forwarded from the caller.
        let picture = unsafe { self.renderer.draw(&frame.frame.domain, target) }?;
        let overlay = self.feed.overlay_in_target(picture);
        if !overlay.is_empty() {
            // SAFETY: forwarded from the caller.
            unsafe { self.renderer.draw_rectangles(&overlay, target) }?;
        }
        if let Some(subtitles) = self.feed.subtitles_in_target(picture) {
            // SAFETY: forwarded from the caller.
            unsafe { self.renderer.draw_image(subtitles, target) }?;
        }
        self.feed
            .report_drawn(picture, (target.width, target.height));
        Ok(())
    }

    pub fn screenshot(&mut self) -> Result<Option<Screenshot>, G2gError> {
        self.feed.software_screenshot()
    }

    /// # Safety
    /// The GL context `get_proc_address` resolves entry points for must be current.
    pub unsafe fn destroy(self) {
        // SAFETY: forwarded from the caller.
        unsafe { self.renderer.destroy() }
    }
}

#[derive(Debug)]
pub struct SoftwareRenderContext {
    feed: FrameFeed,
    renderer: SoftwareVideoRenderer,
}

impl SoftwareRenderContext {
    pub fn new(player: &Player) -> Self {
        Self {
            feed: FrameFeed::new(player),
            renderer: SoftwareVideoRenderer::new(),
        }
    }

    pub fn render(&mut self, mut target: SoftwareTarget<'_>) -> Result<(), G2gError> {
        let Some((_, new_caps)) = self.feed.latest() else {
            SoftwareVideoRenderer::clear(&mut target);
            return Ok(());
        };
        if let Some(caps) = new_caps {
            self.renderer.configure(caps)?;
        }
        let picture = self
            .feed
            .draw_in_software(&mut self.renderer, &mut target)?;
        self.feed
            .report_drawn(picture, (target.width(), target.height()));
        Ok(())
    }

    pub fn screenshot(&mut self) -> Result<Option<Screenshot>, G2gError> {
        self.feed.software_screenshot()
    }
}

#[cfg(feature = "wgpu")]
pub use wgpu_target::WgpuRenderContext;

#[cfg(feature = "wgpu")]
mod wgpu_target {
    use g2g_core::G2gError;
    use g2g_plugins::gpu::{read_texture_plane, whole_texture, GpuContext};
    use g2g_plugins::wgpusink::VideoRenderer;
    use g2g_plugins::ViewportRectangle;

    use super::{stream_peak_nits, FrameFeed, Screenshot};
    use crate::Player;

    fn dither_bits(format: wgpu::TextureFormat) -> Option<u32> {
        match format {
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm => Some(8),
            wgpu::TextureFormat::Rgb10a2Unorm => Some(10),
            // srgb targets encode the shader's output afterwards, and float targets have no fixed step
            _ => None,
        }
    }

    #[derive(Debug)]
    pub struct WgpuRenderContext {
        feed: FrameFeed,
        context: GpuContext,
        renderer: Option<VideoRenderer>,
    }

    fn sdr_renderer(context: &GpuContext, format: wgpu::TextureFormat) -> VideoRenderer {
        let mut renderer = VideoRenderer::new(context.clone(), format, dither_bits(format));
        // wgpu texture formats have no colour space, so every target is drawn as SDR
        renderer.set_tone_map_to_sdr(true);
        renderer
    }

    fn draw_frame(
        feed: &mut FrameFeed,
        renderer: &mut VideoRenderer,
        target: &wgpu::Texture,
    ) -> Result<ViewportRectangle, G2gError> {
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let target_size = (target.width(), target.height());
        let frame = &feed.current.as_ref().ok_or(G2gError::NotConfigured)?.frame;
        renderer.set_stream_peak_nits(stream_peak_nits(frame));
        renderer.set_scale_method(feed.shared.scaling.method());
        let picture = renderer.draw(&frame.domain, &view, target_size)?;
        renderer.draw_rectangles(&feed.overlay_in_target(picture), &view, target_size);
        if let Some(subtitles) = feed.subtitles_in_target(picture) {
            renderer.draw_image(subtitles, &view)?;
        }
        Ok(picture)
    }

    impl WgpuRenderContext {
        pub fn new(player: &Player, context: GpuContext) -> Self {
            Self {
                feed: FrameFeed::new(player),
                context,
                renderer: None,
            }
        }

        pub fn render(&mut self, target: &wgpu::Texture) -> Result<(), G2gError> {
            let format = target.format();
            if self
                .renderer
                .as_ref()
                .is_none_or(|renderer| renderer.target_format() != format)
            {
                self.renderer = Some(sdr_renderer(&self.context, format));
                self.feed.configured_caps = None;
            }
            let renderer = self.renderer.as_mut().expect("built above");
            let Some((_, new_caps)) = self.feed.latest() else {
                renderer.clear(&target.create_view(&wgpu::TextureViewDescriptor::default()));
                return Ok(());
            };
            if let Some(caps) = new_caps {
                renderer.configure(caps)?;
            }
            let picture = draw_frame(&mut self.feed, renderer, target)?;
            self.feed
                .report_drawn(picture, (target.width(), target.height()));
            Ok(())
        }

        pub fn screenshot(&mut self) -> Result<Option<Screenshot>, G2gError> {
            const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
            let context = self.context.clone();
            self.feed.screenshot(|feed, caps, (width, height)| {
                let texture = context.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("g2g-player screenshot"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let mut renderer = sdr_renderer(&context, FORMAT);
                renderer.configure(caps)?;
                draw_frame(feed, &mut renderer, &texture)?;
                read_texture_plane(
                    &context.device,
                    &context.queue,
                    &texture,
                    wgpu::TextureAspect::All,
                    whole_texture(width, height),
                    4,
                )
            })
        }
    }

    #[cfg(all(test, feature = "vulkan-video"))]
    mod tests {
        use std::time::{Duration, Instant};

        use g2g_core::memory::MemoryDomainKind;

        use super::WgpuRenderContext;
        use crate::picture_filters::video_size_of;
        use crate::{LoadOptions, Media, Player, VideoSize};

        const CLIP: &str = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../g2g-plugins/tests/fixtures/h264_64x48_25fps_gop10.mp4"
        );
        const CLIP_SIZE: VideoSize = VideoSize {
            width: 64,
            height: 48,
        };
        const CROP: &str = "crop=48:36:8:6";
        const CROPPED_SIZE: VideoSize = VideoSize {
            width: 48,
            height: 36,
        };
        const FRAME_TIMEOUT: Duration = Duration::from_secs(10);

        fn render_until(
            render: &mut WgpuRenderContext,
            target: &wgpu::Texture,
            memory: MemoryDomainKind,
            size: VideoSize,
        ) {
            let deadline = Instant::now() + FRAME_TIMEOUT;
            loop {
                render.render(target).unwrap();
                let drawn = render
                    .feed
                    .current
                    .as_ref()
                    .map(|due| (due.frame.domain.kind(), video_size_of(&due.caps)));
                if drawn == Some((memory, Some(size))) {
                    return;
                }
                assert!(
                    Instant::now() < deadline,
                    "no {memory:?} frame of {size:?} within {FRAME_TIMEOUT:?}, last drew {drawn:?}"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        #[test]
        fn decoded_textures_reach_the_renderer_and_filters_read_them_back() {
            let Ok((player, context)) = Player::with_gpu_decode() else {
                return;
            };
            let mut render = WgpuRenderContext::new(&player, context.clone());
            let target = context.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("gpu-decode-target"),
                size: wgpu::Extent3d {
                    width: CLIP_SIZE.width,
                    height: CLIP_SIZE.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            player
                .load(
                    Media::Uri(&format!("file://{CLIP}")),
                    LoadOptions::default(),
                )
                .unwrap();
            render_until(
                &mut render,
                &target,
                MemoryDomainKind::WgpuTexture,
                CLIP_SIZE,
            );
            player.set_video_filters(&[CROP]).unwrap();
            render_until(&mut render, &target, MemoryDomainKind::System, CROPPED_SIZE);
            player.set_video_filters(&[]).unwrap();
            render_until(
                &mut render,
                &target,
                MemoryDomainKind::WgpuTexture,
                CLIP_SIZE,
            );
            player.stop();
        }
    }
}

#[cfg(all(
    test,
    target_os = "linux",
    feature = "openh264",
    feature = "vulkan-video"
))]
mod gl_decode_tests;

#[cfg(test)]
mod tests {
    use g2g_core::meta::{Chromaticity, HdrStaticMeta, MasteringDisplay};
    use g2g_core::{Frame, FrameTiming};

    use super::stream_peak_nits;

    fn peak_of(mastering_peak: Option<f32>, max_content_light_level: Option<u16>) -> Option<f32> {
        let mut frame = Frame::from_system_bytes(Vec::new(), FrameTiming::default(), 0);
        let unset = Chromaticity { x: 0.0, y: 0.0 };
        frame.meta.attach(HdrStaticMeta {
            mastering: mastering_peak.map(|max_luminance| MasteringDisplay {
                display_primaries: [unset; 3],
                white_point: unset,
                max_luminance,
                min_luminance: 0.0,
            }),
            max_content_light_level,
            max_frame_average_light_level: None,
        });
        stream_peak_nits(&frame)
    }

    #[test]
    fn the_mastering_peak_comes_before_the_brightest_pixel_and_zero_is_unknown() {
        assert_eq!(peak_of(Some(4000.0), Some(1200)), Some(4000.0));
        assert_eq!(peak_of(None, Some(1200)), Some(1200.0));
        assert_eq!(peak_of(Some(0.0), Some(1200)), Some(1200.0));
        assert_eq!(peak_of(Some(0.0), Some(0)), None);
        assert_eq!(peak_of(None, None), None);
    }
}
