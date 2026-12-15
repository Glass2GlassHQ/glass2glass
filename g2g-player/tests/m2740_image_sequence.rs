// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "ffmpeg")]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use g2g_player::{
    ImageSequence, LoadOptions, Media, Player, Property, PropertyChange, SoftwareRenderContext,
    SoftwareTarget, SoundOutput,
};
use g2g_plugins::launched::LaunchedPipeline;

// see tools/image-sequence-fixtures.sh
const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../g2g-plugins/tests/fixtures/image_sequence"
);
const FORMATS: [&str; 4] = ["dpx", "tif", "exr", "bmp"];
const FRAME_COUNT: usize = 3;
const FRAME_WIDTH: u32 = 32;
const FRAME_HEIGHT: u32 = 16;
const FRAMES_PER_SECOND: (u32, u32) = (24, 1);
const RGBA_BYTES: usize = 4;
const RGB_BYTES: usize = 3;
const WAIT: Duration = Duration::from_secs(10);
const SOUND_SECONDS: u32 = 1;

fn frames(format: &str) -> Vec<PathBuf> {
    (0..FRAME_COUNT)
        .map(|frame| Path::new(FIXTURES).join(format!("frame_{frame}.{format}")))
        .collect()
}

fn ffmpeg_decode(frame: &Path) -> Vec<u8> {
    std::fs::read(format!("{}.rgb", frame.display())).unwrap()
}

fn shown_rgb(context: &mut SoftwareRenderContext) -> Vec<u8> {
    let mut pixels = vec![0; FRAME_WIDTH as usize * FRAME_HEIGHT as usize * RGBA_BYTES];
    context
        .render(SoftwareTarget::new(&mut pixels, FRAME_WIDTH, FRAME_HEIGHT))
        .unwrap();
    pixels
        .chunks(RGBA_BYTES)
        .flat_map(|pixel| pixel[..RGB_BYTES].to_vec())
        .collect()
}

fn wait_until_shown(context: &mut SoftwareRenderContext, expected: &[u8], what: &str) {
    let deadline = Instant::now() + WAIT;
    loop {
        let shown = shown_rgb(context);
        if shown == expected {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{what}: shown {:?}, ffmpeg decodes {:?}",
            &shown[..RGB_BYTES],
            &expected[..RGB_BYTES]
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn load(player: &Player, frames: &[PathBuf], sound: Option<&Path>, paused: bool) {
    player
        .load(
            Media::ImageSequence(ImageSequence {
                frames,
                frames_per_second: FRAMES_PER_SECOND,
                sound,
            }),
            LoadOptions {
                start: None,
                pause: Some(paused),
            },
        )
        .unwrap();
}

fn write_sound(seconds: u32) -> PathBuf {
    const SAMPLES_PER_BUFFER: u32 = 1024;
    const SAMPLE_RATE: u32 = 48_000;
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("m2740-sound.wav");
    let line = format!(
        "audiotestsrc wave=silence samplerate={SAMPLE_RATE} channels=2 samplesperbuffer={SAMPLES_PER_BUFFER} num-buffers={} ! wavenc ! filesink location={}",
        seconds * SAMPLE_RATE / SAMPLES_PER_BUFFER,
        path.display()
    );
    LaunchedPipeline::launch(&line, "m2740-sound")
        .unwrap()
        .wait()
        .unwrap();
    path
}

#[test]
fn each_still_format_shows_the_pixels_ffmpeg_decodes() {
    for format in FORMATS {
        let player = Player::new();
        let mut context = SoftwareRenderContext::new(&player);
        let frames = frames(format);
        load(&player, &frames, None, true);
        wait_until_shown(&mut context, &ffmpeg_decode(&frames[0]), format);
        player.stop();
    }
}

#[test]
fn a_seek_shows_the_frame_at_its_time_and_the_duration_counts_the_frames() {
    let player = Player::new();
    let mut context = SoftwareRenderContext::new(&player);
    let frames = frames("dpx");
    load(&player, &frames, None, true);
    wait_until_shown(&mut context, &ffmpeg_decode(&frames[0]), "first frame");
    let (numerator, denominator) = FRAMES_PER_SECOND;
    let frame_period = Duration::from_secs(u64::from(denominator)) / numerator;
    assert_eq!(
        player.property(Property::Duration),
        PropertyChange::Duration(Some(frame_period * FRAME_COUNT as u32))
    );

    player.seek(frame_period * 2).unwrap();
    wait_until_shown(&mut context, &ffmpeg_decode(&frames[2]), "after the seek");
    player.stop();
}

#[test]
fn a_sound_longer_than_the_frames_ends_with_the_last_frame() {
    let sound = write_sound(SOUND_SECONDS);
    let player = Player::new();
    player.set_sound_output(SoundOutput::Discard);
    let mut context = SoftwareRenderContext::new(&player);
    let frames = frames("bmp");
    load(&player, &frames, Some(&sound), false);
    let deadline = Instant::now() + WAIT;
    while player.property(Property::EofReached) != PropertyChange::EofReached(true) {
        shown_rgb(&mut context);
        assert!(Instant::now() < deadline, "no eof within {WAIT:?}");
        std::thread::sleep(Duration::from_millis(10));
    }
    let PropertyChange::TimePos(Some(position)) = player.property(Property::TimePos) else {
        panic!("no position at eof");
    };
    assert!(
        position < Duration::from_secs(u64::from(SOUND_SECONDS)) / 2,
        "playback ran on to {position:?} with the sound"
    );
    player.stop();
}
