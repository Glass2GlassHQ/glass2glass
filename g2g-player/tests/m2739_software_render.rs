// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "openh264")]

use std::time::{Duration, Instant};

use g2g_player::{
    Event, LoadOptions, Media, OverlayRectangle, Player, SoftwareRenderContext, SoftwareTarget,
};

const CLIP: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../g2g-plugins/tests/fixtures/h264_64x48_25fps_gop10.mp4"
);
const CLIP_WIDTH: u32 = 64;
const CLIP_HEIGHT: u32 = 48;
const TARGET_WIDTH: u32 = 2 * CLIP_WIDTH;
const BAR_WIDTH: u32 = (TARGET_WIDTH - CLIP_WIDTH) / 2;
const BYTES_PER_PIXEL: usize = 4;
const EVENT_TIMEOUT: Duration = Duration::from_secs(10);
const OPAQUE_BLACK: [u8; 4] = [0, 0, 0, 255];

fn pixel(pixels: &[u8], x: u32, y: u32) -> [u8; 4] {
    let start = ((y * TARGET_WIDTH + x) as usize) * BYTES_PER_PIXEL;
    pixels[start..start + BYTES_PER_PIXEL].try_into().unwrap()
}

fn render(render: &mut SoftwareRenderContext) -> Vec<u8> {
    let mut pixels = vec![7; TARGET_WIDTH as usize * CLIP_HEIGHT as usize * BYTES_PER_PIXEL];
    render
        .render(SoftwareTarget::new(&mut pixels, TARGET_WIDTH, CLIP_HEIGHT))
        .unwrap();
    pixels
}

fn wait_for(player: &Player, wanted: &Event) {
    loop {
        let event = player
            .wait_event(EVENT_TIMEOUT)
            .unwrap_or_else(|| panic!("no {wanted:?} within {EVENT_TIMEOUT:?}"));
        if &event == wanted {
            return;
        }
    }
}

#[test]
fn a_render_before_the_first_frame_clears_the_target_to_black() {
    let player = Player::new();
    let pixels = render(&mut SoftwareRenderContext::new(&player));
    assert!(pixels
        .chunks(BYTES_PER_PIXEL)
        .all(|drawn| drawn == OPAQUE_BLACK));
}

#[test]
fn a_clip_renders_letterboxed_with_its_overlay_in_target_pixels() {
    let player = Player::new();
    let mut context = SoftwareRenderContext::new(&player);
    player.set_overlay(vec![OverlayRectangle {
        x: 0,
        y: 0,
        width: 8,
        height: 8,
        colour: [255, 0, 0],
        alpha: 255,
    }]);
    player
        .load(
            Media::Uri(&format!("file://{CLIP}")),
            LoadOptions::default(),
        )
        .unwrap();
    wait_for(&player, &Event::FileLoaded);
    let deadline = Instant::now() + EVENT_TIMEOUT;
    let pixels = loop {
        let pixels = render(&mut context);
        if pixel(&pixels, BAR_WIDTH, 0) != OPAQUE_BLACK {
            break pixels;
        }
        assert!(
            Instant::now() < deadline,
            "no frame drawn within {EVENT_TIMEOUT:?}"
        );
        std::thread::sleep(Duration::from_millis(10));
    };

    for y in 0..CLIP_HEIGHT {
        assert_eq!(pixel(&pixels, 0, y), OPAQUE_BLACK, "left bar at row {y}");
        assert_eq!(
            pixel(&pixels, TARGET_WIDTH - 1, y),
            OPAQUE_BLACK,
            "right bar at row {y}"
        );
    }
    assert_eq!(pixel(&pixels, BAR_WIDTH, 0), [255, 0, 0, 255]);
    assert_eq!(pixel(&pixels, BAR_WIDTH + 7, 7), [255, 0, 0, 255]);
    assert!(
        (BAR_WIDTH + 8..TARGET_WIDTH - BAR_WIDTH)
            .flat_map(|x| (8..CLIP_HEIGHT).map(move |y| (x, y)))
            .any(|(x, y)| pixel(&pixels, x, y)[..3] != [0, 0, 0]),
        "the picture between the bars is black"
    );
    player.stop();
}
