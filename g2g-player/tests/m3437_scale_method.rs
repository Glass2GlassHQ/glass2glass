// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use g2g_player::{
    Event, LoadOptions, Media, Player, Property, PropertyChange, ScaleMethod, Screenshot,
    SoftwareRenderContext, SoftwareTarget,
};

#[path = "../../g2g-plugins/tests/common/lanczos_reference.rs"]
mod lanczos_reference;

use lanczos_reference::{
    detailed_codes, lanczos, largest_error, opaque_rgba, ScaleCase,
    DOWNSCALE_BETWEEN_BARS_ABOVE_AND_BELOW, UPSCALE_BETWEEN_SIDE_BARS,
};

const RGBA_BYTES: usize = 4;
const FRAME_TIMEOUT: Duration = Duration::from_secs(20);
const TOLERANCE: f64 = 1.5;
const BILINEAR_IS_AT_LEAST_OFF: f64 = 10.0;

fn raw_frame(name: &str, case: ScaleCase) -> PathBuf {
    let path = std::env::temp_dir().join(format!("m3437-{name}-{}.rgba", std::process::id()));
    std::fs::write(&path, opaque_rgba(&detailed_codes(case.source))).unwrap();
    path
}

fn detailed_source(case: ScaleCase) -> Vec<[f64; 3]> {
    let codes = detailed_codes(case.source).into_iter();
    codes.map(|code| code.map(f64::from)).collect()
}

fn load_paused(player: &Player, path: &Path, case: ScaleCase) {
    load_paused_through(player, path, case, "");
}

fn load_paused_through(player: &Player, path: &Path, case: ScaleCase, elements: &str) {
    let (width, height) = case.source;
    player
        .load(
            Media::LaunchLine(&format!(
                "filesrc location={} ! rawvideoparse format=rgba width={width} height={height} \
                 ! {elements} playervideosink",
                path.display()
            )),
            LoadOptions {
                pause: Some(true),
                ..LoadOptions::default()
            },
        )
        .unwrap();
}

fn first_picture(player: &Player, draw: &mut impl FnMut() -> Vec<u8>) -> Vec<u8> {
    let deadline = Instant::now() + FRAME_TIMEOUT;
    loop {
        let pixels = draw();
        let is_black = |pixel: &[u8]| pixel[..3] == [0; 3];
        if !pixels.chunks(RGBA_BYTES).all(is_black) {
            assert_eq!(
                player.property(Property::Pause),
                PropertyChange::Pause(true)
            );
            return pixels;
        }
        assert!(
            Instant::now() < deadline,
            "no picture within {FRAME_TIMEOUT:?}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn scale_method_events(player: &Player) -> Vec<ScaleMethod> {
    std::iter::from_fn(|| player.wait_event(Duration::ZERO))
        .filter_map(|event| match event {
            Event::PropertyChange(PropertyChange::ScaleMethod(method)) => Some(method),
            _ => None,
        })
        .collect()
}

fn assert_method_changes_while_paused(
    name: &str,
    case: ScaleCase,
    player: &Player,
    mut draw: impl FnMut() -> Vec<u8>,
) {
    let expected = lanczos(&detailed_source(case), case);
    let path = raw_frame(name, case);
    player.observe(Property::ScaleMethod);
    assert_eq!(scale_method_events(player), [ScaleMethod::Lanczos]);

    load_paused(player, &path, case);
    let shown = first_picture(player, &mut draw);
    let error = largest_error(&shown, case, &expected);
    assert!(error <= TOLERANCE, "{name} is {error:.2} codes off");

    assert!(!player.wants_redraw());
    player.set_scale_method(ScaleMethod::Bilinear);
    assert!(player.wants_redraw());
    assert!(largest_error(&draw(), case, &expected) > BILINEAR_IS_AT_LEAST_OFF);
    assert_eq!(scale_method_events(player), [ScaleMethod::Bilinear]);

    load_paused(player, &path, case);
    let shown = first_picture(player, &mut draw);
    assert!(largest_error(&shown, case, &expected) > BILINEAR_IS_AT_LEAST_OFF);
    assert_eq!(
        player.property(Property::ScaleMethod),
        PropertyChange::ScaleMethod(ScaleMethod::Bilinear)
    );

    player.set_scale_method(ScaleMethod::Lanczos);
    assert!(player.wants_redraw());
    assert!(largest_error(&draw(), case, &expected) <= TOLERANCE);
    player.stop();
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_software_target_follows_the_scale_method_of_a_paused_picture() {
    for case in [
        UPSCALE_BETWEEN_SIDE_BARS,
        DOWNSCALE_BETWEEN_BARS_ABOVE_AND_BELOW,
    ] {
        let player = Player::new();
        let mut render = SoftwareRenderContext::new(&player);
        let (width, height) = case.target;
        assert_method_changes_while_paused("software", case, &player, || {
            let mut pixels = vec![0; (width * height) as usize * RGBA_BYTES];
            render
                .render(SoftwareTarget::new(&mut pixels, width, height))
                .unwrap();
            pixels
        });
    }
}

// pixels twice as wide as high, so the picture is drawn at twice its stored width
const WIDE_PIXELS: ScaleCase = ScaleCase {
    source: (24, 16),
    target: (48, 16),
    picture: (0, 0, 48, 16),
};

fn assert_screenshots_follow_the_method(
    name: &str,
    player: &Player,
    mut screenshot_and_picture: impl FnMut() -> Option<(Screenshot, Vec<u8>)>,
) {
    let expected = lanczos(&detailed_source(WIDE_PIXELS), WIDE_PIXELS);
    let path = raw_frame(name, WIDE_PIXELS);
    load_paused_through(
        player,
        &path,
        WIDE_PIXELS,
        "capssetter caps=\"video/x-raw,pixel-aspect-ratio=2/1\" !",
    );
    let deadline = Instant::now() + FRAME_TIMEOUT;
    let [lanczos_error, bilinear_error] =
        [ScaleMethod::Lanczos, ScaleMethod::Bilinear].map(|method| {
            player.set_scale_method(method);
            loop {
                if let Some((screenshot, picture)) = screenshot_and_picture() {
                    assert_eq!((screenshot.width, screenshot.height), WIDE_PIXELS.target);
                    assert_eq!(screenshot.rgba, picture);
                    return largest_error(&screenshot.rgba, WIDE_PIXELS, &expected);
                }
                assert!(
                    Instant::now() < deadline,
                    "no picture within {FRAME_TIMEOUT:?}"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        });
    assert!(lanczos_error <= TOLERANCE, "{lanczos_error:.2} codes off");
    assert!(
        bilinear_error > BILINEAR_IS_AT_LEAST_OFF,
        "only {bilinear_error:.2} codes off"
    );
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_software_screenshot_follows_the_scale_method() {
    let player = Player::new();
    let mut render = SoftwareRenderContext::new(&player);
    let (width, height) = WIDE_PIXELS.target;
    assert_screenshots_follow_the_method("software-screenshot", &player, || {
        let screenshot = render.screenshot().unwrap()?;
        let mut pixels = vec![0; (width * height) as usize * RGBA_BYTES];
        render
            .render(SoftwareTarget::new(&mut pixels, width, height))
            .unwrap();
        Some((screenshot, pixels))
    });
}

#[cfg(feature = "wgpu")]
mod wgpu_target {
    use super::*;
    use g2g_player::WgpuRenderContext;
    use g2g_plugins::gpu::{read_texture_plane, whole_texture, GpuContext};

    fn target_texture(context: &GpuContext, (width, height): (u32, u32)) -> wgpu::Texture {
        context.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("m3437-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    fn draw(
        render: &mut WgpuRenderContext,
        context: &GpuContext,
        target: &wgpu::Texture,
    ) -> Vec<u8> {
        render.render(target).unwrap();
        read_texture_plane(
            &context.device,
            &context.queue,
            target,
            wgpu::TextureAspect::All,
            whole_texture(target.width(), target.height()),
            RGBA_BYTES as u32,
        )
        .unwrap()
    }

    #[test]
    fn a_wgpu_target_follows_the_scale_method_of_a_paused_picture() {
        let Ok(context) = pollster::block_on(GpuContext::headless()) else {
            eprintln!("no wgpu adapter; skipping the scaled wgpu target test");
            return;
        };
        for case in [
            UPSCALE_BETWEEN_SIDE_BARS,
            DOWNSCALE_BETWEEN_BARS_ABOVE_AND_BELOW,
        ] {
            let player = Player::new();
            let mut render = WgpuRenderContext::new(&player, context.clone());
            let target = target_texture(&context, case.target);
            assert_method_changes_while_paused("wgpu", case, &player, || {
                draw(&mut render, &context, &target)
            });
        }
    }

    #[test]
    fn a_wgpu_screenshot_follows_the_scale_method() {
        let Ok(context) = pollster::block_on(GpuContext::headless()) else {
            eprintln!("no wgpu adapter; skipping the scaled wgpu screenshot test");
            return;
        };
        let player = Player::new();
        let mut render = WgpuRenderContext::new(&player, context.clone());
        let target = target_texture(&context, WIDE_PIXELS.target);
        assert_screenshots_follow_the_method("wgpu-screenshot", &player, || {
            let screenshot = render.screenshot().unwrap()?;
            Some((screenshot, draw(&mut render, &context, &target)))
        });
    }

    #[cfg(feature = "vulkan-video")]
    #[test]
    fn a_decoded_texture_is_scaled_as_its_unscaled_picture() {
        const CLIP: &str = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../g2g-plugins/tests/fixtures/h264_64x48_25fps_gop10.mp4"
        );
        const CASE: ScaleCase = ScaleCase {
            source: (64, 48),
            target: (200, 120),
            picture: (20, 0, 160, 120),
        };
        // the reference is scaled from a picture read back with a code of dither in it
        const DITHERED_REFERENCE_TOLERANCE: f64 = 3.0;
        let (player, context) = match Player::with_gpu_decode() {
            Ok(opened) => opened,
            Err(error) => {
                eprintln!("no Vulkan Video device ({error:?}); skipping the scaled texture test");
                return;
            }
        };
        let mut render = WgpuRenderContext::new(&player, context.clone());
        player
            .load(
                Media::Uri(&format!("file://{CLIP}")),
                LoadOptions {
                    pause: Some(true),
                    ..LoadOptions::default()
                },
            )
            .unwrap();
        let unscaled_target = target_texture(&context, CASE.source);
        let unscaled = first_picture(&player, &mut || {
            draw(&mut render, &context, &unscaled_target)
        });
        let codes: Vec<[f64; 3]> = unscaled
            .as_chunks::<RGBA_BYTES>()
            .0
            .iter()
            .map(|&[red, green, blue, _]| [red, green, blue].map(f64::from))
            .collect();
        let expected = lanczos(&codes, CASE);
        let scaled_target = target_texture(&context, CASE.target);
        let lanczos_drawn = draw(&mut render, &context, &scaled_target);
        assert!(largest_error(&lanczos_drawn, CASE, &expected) <= DITHERED_REFERENCE_TOLERANCE);
        player.set_scale_method(ScaleMethod::Bilinear);
        let bilinear_drawn = draw(&mut render, &context, &scaled_target);
        assert!(largest_error(&bilinear_drawn, CASE, &expected) > BILINEAR_IS_AT_LEAST_OFF);
        player.stop();
    }
}
