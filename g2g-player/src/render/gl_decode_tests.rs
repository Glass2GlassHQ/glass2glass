// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::ffi::c_void;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use g2g_core::memory::MemoryDomainKind;
use g2g_core::runtime::is_raw_video;
use g2g_core::{
    BitstreamAlignment, Caps, CapsSet, Colorimetry, Dim, PixelAspect, Rate, RawVideoFormat,
    VideoCodec,
};
use g2g_plugins::uridecodebin::PLAYBIN_MAX_DEPTH;
use glow::HasContext;

use super::GlRenderContext;
use crate::headlessgl::{headless_context, Headless, HeadlessApi};
use crate::picture_filters::video_size_of;
use crate::{
    registry_with_gl_decoder, GlTarget, LoadOptions, Media, Player, Property, PropertyChange,
    VideoSize,
};

// EGL displays are process-wide: a test terminating one breaks another test's GL context mid-use
static EGL_LOCK: Mutex<()> = Mutex::new(());

const H264: Clip = Clip {
    file: "h264_64x48_25fps_gop10.mp4",
    size: VideoSize {
        width: 64,
        height: 48,
    },
    format: RawVideoFormat::Nv12,
};
const H265_10_BIT: Clip = Clip {
    file: "h265_320x240_pq_4000_nits.hevc",
    size: VideoSize {
        width: 320,
        height: 240,
    },
    format: RawVideoFormat::P010,
};
const AV1: Clip = Clip {
    file: "av1_321x181_24fps.mp4",
    size: VideoSize {
        width: 321,
        height: 181,
    },
    format: RawVideoFormat::Nv12,
};
const FRAME_TIMEOUT: Duration = Duration::from_secs(20);
const RENDER_INTERVAL: Duration = Duration::from_millis(5);

#[derive(Clone, Copy)]
struct Clip {
    file: &'static str,
    size: VideoSize,
    format: RawVideoFormat,
}

#[derive(Debug, PartialEq)]
struct Drawn {
    memory: MemoryDomainKind,
    size: VideoSize,
    format: RawVideoFormat,
}

impl Clip {
    fn load(&self, player: &Player, pause: bool) {
        let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/../g2g-plugins/tests/fixtures");
        let options = LoadOptions {
            pause: Some(pause),
            ..LoadOptions::default()
        };
        let uri = format!("file://{fixtures}/{}", self.file);
        player.load(Media::Uri(&uri), options).unwrap();
    }

    fn drawn_from(&self, memory: MemoryDomainKind) -> Drawn {
        Drawn {
            memory,
            size: self.size,
            format: self.format,
        }
    }
}

fn loader() -> impl Fn(&str) -> *const c_void {
    let egl = crate::egl_library::load().expect("loaded once already");
    move |entry: &str| {
        egl.get_proc_address(entry)
            .map_or(std::ptr::null(), |entry| entry as *const c_void)
    }
}

struct Screen {
    gl: glow::Context,
    render: GlRenderContext,
    target: GlTarget,
}

impl Screen {
    fn new(egl: &Headless, player: &Player, size: VideoSize) -> Self {
        let gl = egl.gl();
        // SAFETY: the test made the context current on this thread.
        let framebuffer = unsafe {
            let color = gl.create_texture().unwrap();
            gl.bind_texture(glow::TEXTURE_2D, Some(color));
            let (width, height) = (size.width as i32, size.height as i32);
            gl.tex_storage_2d(glow::TEXTURE_2D, 1, glow::RGBA8, width, height);
            let framebuffer = gl.create_framebuffer().unwrap();
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
            gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(color),
                0,
            );
            framebuffer.0.get()
        };
        Self {
            gl,
            render: GlRenderContext::new(player, loader()),
            target: GlTarget {
                framebuffer,
                width: size.width,
                height: size.height,
                flip_y: false,
                bits_per_channel: 8,
            },
        }
    }

    fn draw(&mut self) -> Option<Drawn> {
        // SAFETY: the context is current and the framebuffer is one of it.
        unsafe { self.render.render(self.target) }.unwrap();
        let due = self.render.feed.current.as_ref()?;
        let Caps::RawVideo { format, .. } = &due.caps else {
            panic!("the sink takes raw video");
        };
        Some(Drawn {
            memory: due.frame.domain.kind(),
            size: video_size_of(&due.caps).unwrap(),
            format: *format,
        })
    }

    fn draw_until(&mut self, wanted: &Drawn) {
        let deadline = Instant::now() + FRAME_TIMEOUT;
        loop {
            let drawn = self.draw();
            if drawn.as_ref() == Some(wanted) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "no {wanted:?} within {FRAME_TIMEOUT:?}, last drew {drawn:?}"
            );
            std::thread::sleep(RENDER_INTERVAL);
        }
    }

    fn pixels(&self) -> Vec<u8> {
        let (width, height) = (self.target.width, self.target.height);
        let mut pixels = vec![0; (width * height * 4) as usize];
        // SAFETY: the context is current and `pixels` has room for the whole framebuffer.
        unsafe {
            let framebuffer = std::num::NonZeroU32::new(self.target.framebuffer).unwrap();
            self.gl.bind_framebuffer(
                glow::FRAMEBUFFER,
                Some(glow::NativeFramebuffer(framebuffer)),
            );
            self.gl.read_pixels(
                0,
                0,
                width as i32,
                height as i32,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(&mut pixels)),
            );
            assert_eq!(self.gl.get_error(), glow::NO_ERROR);
        }
        pixels
    }

    fn destroy(self) {
        // SAFETY: the context is still current.
        unsafe { self.render.destroy() };
    }
}

fn on_gl_decode(test: impl Fn(&Headless, Player)) {
    let _egl = EGL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for api in [HeadlessApi::GlEs3, HeadlessApi::DesktopCore32] {
        let (egl, _) = match headless_context(api) {
            Ok(context) => context,
            Err(reason) => {
                eprintln!("skipping {api:?}: {reason}");
                continue;
            }
        };
        // SAFETY: the headless context is current on this thread.
        let player = unsafe { Player::with_gl_decode(loader()) };
        if player.decode_device.is_none() {
            eprintln!("skipping {api:?}: no decoder for {}", egl.how);
            continue;
        }
        test(&egl, player);
        eprintln!("compared {api:?} on {}", egl.how);
    }
}

#[test]
fn every_codec_reaches_opengl_without_system_memory() {
    on_gl_decode(|egl, player| {
        for clip in [H264, H265_10_BIT, AV1] {
            let expected = clip.drawn_from(MemoryDomainKind::VulkanTexture);
            let mut screen = Screen::new(egl, &player, clip.size);
            clip.load(&player, false);
            screen.draw_until(&expected);
            let deadline = Instant::now() + FRAME_TIMEOUT;
            while player.property(Property::EofReached) != PropertyChange::EofReached(true) {
                assert_eq!(screen.draw().as_ref(), Some(&expected), "{}", clip.file);
                assert!(Instant::now() < deadline, "{} did not end", clip.file);
                std::thread::sleep(RENDER_INTERVAL);
            }
            player.stop();
            screen.destroy();
        }
    });
}

#[test]
fn pictures_and_screenshots_equal_those_of_the_cpu_decoder() {
    on_gl_decode(|egl, player| {
        let on_cpu = Player::new();
        let cases = [
            (&player, H264.drawn_from(MemoryDomainKind::VulkanTexture)),
            (&on_cpu, H264.drawn_from(MemoryDomainKind::System)),
        ];
        let [from_gpu, from_cpu] = cases.map(|(player, expected)| {
            let mut screen = Screen::new(egl, player, H264.size);
            H264.load(player, true);
            screen.draw_until(&expected);
            let drawn = screen.pixels();
            let screenshot = screen.render.screenshot().unwrap().expect("a picture");
            player.stop();
            screen.destroy();
            (drawn, screenshot.rgba)
        });
        assert!(from_cpu.0.chunks(4).any(|pixel| pixel != [0, 0, 0, 255]));
        assert!(from_gpu.0 == from_cpu.0, "the drawn pictures differ");
        assert!(from_gpu.1 == from_cpu.1, "the screenshots differ");
    });
}

#[test]
fn picture_filters_read_the_decoded_pictures_back() {
    const CROP: &str = "crop=48:36:8:6";
    const CROPPED: VideoSize = VideoSize {
        width: 48,
        height: 36,
    };
    on_gl_decode(|egl, player| {
        let on_gpu = H264.drawn_from(MemoryDomainKind::VulkanTexture);
        let cropped = Drawn {
            size: CROPPED,
            ..H264.drawn_from(MemoryDomainKind::System)
        };
        let mut screen = Screen::new(egl, &player, H264.size);
        H264.load(&player, false);
        screen.draw_until(&on_gpu);
        player.set_video_filters(&[CROP]).unwrap();
        screen.draw_until(&cropped);
        player.set_video_filters(&[]).unwrap();
        screen.draw_until(&on_gpu);
        player.stop();
        screen.destroy();
    });
}

fn compressed(codec: VideoCodec) -> Caps {
    Caps::CompressedVideo {
        codec,
        width: Dim::Fixed(1920),
        height: Dim::Fixed(1080),
        framerate: Rate::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
        alignment: BitstreamAlignment::Unspecified,
    }
}

#[test]
fn a_codec_the_gpu_does_not_decode_goes_to_the_cpu() {
    let registry = registry_with_gl_decoder(CapsSet::one(compressed(VideoCodec::H265)));
    let decoder_of = |codec| {
        let chain = registry.autoplug_names_preferring(
            &compressed(codec),
            &is_raw_video,
            PLAYBIN_MAX_DEPTH,
            MemoryDomainKind::VulkanTexture,
        );
        *chain.expect("a decoder").last().expect("a decoder")
    };
    assert_eq!(decoder_of(VideoCodec::H265), "vulkanvideodec");
    assert_ne!(decoder_of(VideoCodec::H264), "vulkanvideodec");
}
