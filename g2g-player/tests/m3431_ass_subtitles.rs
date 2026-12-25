// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "openh264")]

use std::time::{Duration, Instant};

use g2g_player::{LoadOptions, Media, Player, SoftwareRenderContext, SoftwareTarget, SubtitleSlot};
use g2g_plugins::textshape::TextShaper;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../g2g-plugins/tests/fixtures");
const CLIP: &str = "h264_64x48_25fps_gop10.mp4";
// CLIP with a red "HHH" across the top, alignment 8, from an ffmpeg stream copy of an .ass file
const STYLED_CLIP: &str = "h264_64x48_styled_ass.mkv";
const CLIP_WIDTH: u32 = 64;
const CLIP_HEIGHT: u32 = 48;
const SCALE: u32 = 4;
const TARGET: (u32, u32) = (SCALE * CLIP_WIDTH, SCALE * CLIP_HEIGHT);
const START: Duration = Duration::from_secs(1);
const FRAME_TIMEOUT: Duration = Duration::from_secs(10);
const OPAQUE_BLACK: [u8; 4] = [0, 0, 0, 255];

fn has_font() -> bool {
    let has_font = TextShaper::new(&[]).default_face().is_some();
    if !has_font {
        eprintln!("no system font; skipping");
    }
    has_font
}

fn rendered(context: &mut SoftwareRenderContext) -> Vec<[u8; 4]> {
    let mut pixels = vec![0; (TARGET.0 * TARGET.1 * 4) as usize];
    context
        .render(SoftwareTarget::new(&mut pixels, TARGET.0, TARGET.1))
        .unwrap();
    pixels.as_chunks::<4>().0.to_vec()
}

fn paused_picture(
    player: &Player,
    context: &mut SoftwareRenderContext,
    clip: &str,
) -> Vec<[u8; 4]> {
    let options = LoadOptions {
        start: Some(START),
        pause: Some(true),
    };
    player
        .load(Media::Uri(&format!("file://{FIXTURES}/{clip}")), options)
        .unwrap();
    let deadline = Instant::now() + FRAME_TIMEOUT;
    loop {
        let picture = rendered(context);
        if picture.iter().any(|pixel| *pixel != OPAQUE_BLACK) {
            return picture;
        }
        assert!(Instant::now() < deadline, "no frame in {FRAME_TIMEOUT:?}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn changed_pixels(before: &[[u8; 4]], after: &[[u8; 4]]) -> Vec<(u32, [u8; 4])> {
    let pairs = before.iter().zip(after).zip(0..);
    pairs
        .filter(|((before, after), _)| before != after)
        .map(|((_, after), at)| (at / TARGET.0, *after))
        .collect()
}

#[test]
fn a_subtitle_file_draws_its_styling_only_in_the_first_slot() {
    if !has_font() {
        return;
    }
    let script = format!(
        "[Script Info]\nPlayResX: {CLIP_WIDTH}\nPlayResY: {CLIP_HEIGHT}\n\n[Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
         Dialogue: 0,0:00:00.80,0:00:01.20,Default,,0,0,0,,\
         {{\\an7\\pos(0,0)\\fs20\\bord0\\shad0\\c&H00FF00&}}HHH\n"
    );
    let file = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("m3431_styled.ass");
    std::fs::write(&file, script).unwrap();
    let player = Player::new();
    let mut context = SoftwareRenderContext::new(&player);
    let plain = paused_picture(&player, &mut context, CLIP);

    player
        .set_subtitle_file(SubtitleSlot::Subtitle, Some(&file))
        .unwrap();
    let text = changed_pixels(&plain, &rendered(&mut context));
    assert!(text.iter().all(|(row, _)| *row < 20 * SCALE));
    assert!(text.iter().any(|(_, pixel)| *pixel == [0, 255, 0, 255]));

    player
        .set_subtitle_file(SubtitleSlot::Subtitle, None)
        .unwrap();
    assert_eq!(rendered(&mut context), plain);
    player
        .set_subtitle_file(SubtitleSlot::Caption, Some(&file))
        .unwrap();
    let text = changed_pixels(&plain, &rendered(&mut context));
    assert!(text.iter().any(|(_, pixel)| *pixel == [255, 255, 255, 255]));
    player.stop();
}

#[test]
fn an_embedded_track_draws_its_styling() {
    if !has_font() {
        return;
    }
    let player = Player::new();
    let mut context = SoftwareRenderContext::new(&player);
    let plain = paused_picture(&player, &mut context, CLIP);
    player.stop();
    let player = Player::new();
    let mut context = SoftwareRenderContext::new(&player);
    let styled = paused_picture(&player, &mut context, STYLED_CLIP);
    // the two paths convert the picture to RGBA differently, by less than this
    const CONVERSION_DIFFERENCE: u8 = 60;
    let text: Vec<_> = plain
        .iter()
        .zip(&styled)
        .zip(0..)
        .filter(|((plain, styled), _)| {
            let [red, green, blue, _] = **styled;
            let is_red = red > 200 && green < 50 && blue < 50;
            is_red && plain[1].abs_diff(green).max(plain[2].abs_diff(blue)) > CONVERSION_DIFFERENCE
        })
        .map(|(_, at)| at / TARGET.0)
        .collect();
    assert!(!text.is_empty());
    assert!(text.iter().all(|row| *row < 20 * SCALE), "{text:?}");
    player.stop();
}
