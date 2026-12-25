// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "openh264")]

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use g2g_player::{
    AudioOutputEvent, LoadOptions, Media, OverlayRectangle, Player, Property, PropertyChange,
    Screenshot, SeekError, SoftwareRenderContext, SoftwareTarget, SubtitleSlot,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../g2g-plugins/tests/fixtures");
const CLIP: &str = "h264_64x48_25fps_gop10.mp4";
// CLIP with a red "HHH" across the top from an embedded ASS track
const SUBTITLED_CLIP: &str = "h264_64x48_styled_ass.mkv";
const CLIP_SIZE: (u32, u32) = (64, 48);
const TIMEOUT: Duration = Duration::from_secs(10);
const DELAY_NS: i64 = 300_000_000;
const DELAY_SECONDS: f64 = 0.3;
// wakeups of a loaded test machine
const TIMING_TOLERANCE_SECONDS: f64 = 0.08;
const SOUND_SECONDS: f64 = 2.0;
const SAMPLE_RATE: u32 = 48_000;
const PAUSED: LoadOptions = LoadOptions {
    start: None,
    pause: Some(true),
};

fn temporary(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn write_tone(name: &str) -> String {
    let path = temporary(name);
    // audiotestsrc emits ten millisecond buffers
    let buffers = (SOUND_SECONDS * 100.0) as u32;
    let line = format!(
        "audiotestsrc samplerate={SAMPLE_RATE} channels=1 num-buffers={buffers} ! wavenc ! filesink location={}",
        path.display()
    );
    g2g_plugins::launched::LaunchedPipeline::launch(&line, "m3436-tone")
        .unwrap()
        .wait()
        .unwrap();
    format!("file://{}", path.display())
}

#[derive(Debug)]
struct Buffer {
    arrived: Instant,
    pts_seconds: f64,
    samples: usize,
}

fn listen(player: &Player) -> mpsc::Receiver<Option<Buffer>> {
    let (send, receive) = mpsc::channel();
    player.set_audio_callback(move |event| {
        let heard = match event {
            AudioOutputEvent::Samples(buffer) => Some(Buffer {
                arrived: Instant::now(),
                pts_seconds: buffer.timing.pts_ns as f64 / 1e9,
                samples: buffer.bytes.len() / 2 / usize::from(buffer.params.channel_count),
            }),
            AudioOutputEvent::Flush => return,
            AudioOutputEvent::EndOfStream => None,
        };
        let _ = send.send(heard);
    });
    receive
}

struct Played {
    // from play() to when the sample of time 0 is due, below zero when it is skipped
    zero_after_play: f64,
    first_pts: f64,
    seconds: f64,
}

fn play_with_delay(uri: &str, delay_ns: i64) -> Played {
    let player = Player::new();
    let sound = listen(&player);
    player.set_audio_delay_ns(delay_ns).unwrap();
    player.load(Media::Uri(uri), PAUSED).unwrap();
    // the run prerolls
    std::thread::sleep(Duration::from_millis(300));
    let play = Instant::now();
    player.play();
    let mut buffers = Vec::new();
    while let Some(buffer) = sound.recv_timeout(TIMEOUT).expect("sound to the end") {
        buffers.push(buffer);
    }
    Played {
        zero_after_play: buffers
            .iter()
            .map(|buffer| (buffer.arrived - play).as_secs_f64() - buffer.pts_seconds)
            .fold(f64::INFINITY, f64::min),
        first_pts: buffers[0].pts_seconds,
        seconds: buffers.iter().map(|buffer| buffer.samples).sum::<usize>() as f64
            / f64::from(SAMPLE_RATE),
    }
}

#[test]
fn a_later_sound_is_complete_and_an_earlier_one_loses_its_start() {
    let uri = write_tone("m3436_delay.wav");
    let ([undelayed, later, earlier], uri) = std::thread::scope(|scope| {
        let runs = [0, DELAY_NS, -DELAY_NS].map(|delay_ns| {
            scope.spawn({
                let uri = &uri;
                move || play_with_delay(uri, delay_ns)
            })
        });
        (runs.map(|run| run.join().unwrap()), &uri)
    });
    let near = |value: f64, expected: f64| {
        assert!(
            (value - expected).abs() < TIMING_TOLERANCE_SECONDS,
            "{value} is not near {expected} for {uri}"
        );
    };
    near(undelayed.zero_after_play, 0.0);
    near(later.zero_after_play, DELAY_SECONDS);
    near(earlier.zero_after_play, -DELAY_SECONDS);
    assert_eq!(
        (undelayed.first_pts, undelayed.seconds),
        (0.0, SOUND_SECONDS)
    );
    assert_eq!((later.first_pts, later.seconds), (0.0, SOUND_SECONDS));
    assert_eq!(earlier.first_pts, DELAY_SECONDS);
    assert_eq!(earlier.seconds, SOUND_SECONDS - DELAY_SECONDS);
}

#[test]
fn a_delay_set_while_playing_keeps_the_position() {
    let uri = write_tone("m3436_live_delay.wav");
    let player = Player::new();
    let sound = listen(&player);
    player
        .load(Media::Uri(&uri), LoadOptions::default())
        .unwrap();
    // the position of a sound moves on with each buffer
    let _first_buffer = sound.recv_timeout(TIMEOUT).unwrap();
    let second_buffer = sound.recv_timeout(TIMEOUT).unwrap().unwrap();
    std::thread::sleep(Duration::from_millis(100));
    let changed = Instant::now();
    player.set_audio_delay_ns(DELAY_NS).unwrap();
    assert_eq!(
        player.property(Property::AudioDelayNs),
        PropertyChange::AudioDelayNs(DELAY_NS)
    );
    let mut after = sound.recv_timeout(TIMEOUT).unwrap().unwrap();
    while after.arrived < changed {
        after = sound.recv_timeout(TIMEOUT).unwrap().unwrap();
    }
    assert!(second_buffer.pts_seconds > 0.0);
    assert!(
        (after.pts_seconds - second_buffer.pts_seconds).abs() < 0.001,
        "{after:?} after {second_buffer:?}"
    );
    let waited = (after.arrived - changed).as_secs_f64();
    assert!(
        (waited - DELAY_SECONDS).abs() < TIMING_TOLERANCE_SECONDS,
        "the sound went on after {waited} s"
    );
}

#[test]
fn media_that_cannot_seek_refuses_a_delay_while_it_plays() {
    let player = Player::new();
    let _sound = listen(&player);
    let line = "audiotestsrc is-live=true ! playeraudiosink";
    player.load(Media::LaunchLine(line), PAUSED).unwrap();
    assert_eq!(
        player.set_audio_delay_ns(DELAY_NS),
        Err(SeekError::NotSeekable)
    );
    assert_eq!(
        player.property(Property::AudioDelayNs),
        PropertyChange::AudioDelayNs(0)
    );
}

fn rendered(context: &mut SoftwareRenderContext, (width, height): (u32, u32)) -> Vec<u8> {
    let mut pixels = vec![0; (width * height * 4) as usize];
    context
        .render(SoftwareTarget::new(&mut pixels, width, height))
        .unwrap();
    pixels
}

fn is_black(rgba: &[u8]) -> bool {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .all(|pixel| pixel[..3] == [0; 3])
}

fn wait_for_picture<T>(mut take: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        if let Some(picture) = take() {
            return picture;
        }
        assert!(Instant::now() < deadline, "no picture within {TIMEOUT:?}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn paused_picture(player: &Player, context: &mut SoftwareRenderContext, clip: &str) -> Vec<u8> {
    let options = LoadOptions {
        start: Some(Duration::from_secs(1)),
        ..PAUSED
    };
    player
        .load(Media::Uri(&format!("file://{FIXTURES}/{clip}")), options)
        .unwrap();
    wait_for_picture(|| {
        let pixels = rendered(context, CLIP_SIZE);
        (!is_black(&pixels)).then_some(pixels)
    })
}

#[test]
fn a_subtitle_file_shows_later_or_earlier_by_its_delay() {
    const SECOND_NS: i64 = 1_000_000_000;
    let player = Player::new();
    let mut context = SoftwareRenderContext::new(&player);
    let plain = paused_picture(&player, &mut context, CLIP);
    let mut is_shown_at_one_second = |name: &str, times: &str, delay_ns: i64| {
        let file = temporary(name);
        std::fs::write(&file, format!("1\n{times}\nHHH\n\n")).unwrap();
        player.set_subtitle_delay_ns(SubtitleSlot::Subtitle, delay_ns);
        player
            .set_subtitle_file(SubtitleSlot::Subtitle, Some(&file))
            .unwrap();
        rendered(&mut context, CLIP_SIZE) != plain
    };
    let now = "00:00:00,800 --> 00:00:01,200";
    assert!(is_shown_at_one_second("m3436_now.srt", now, 0));
    assert!(!is_shown_at_one_second("m3436_now.srt", now, SECOND_NS));
    assert!(!is_shown_at_one_second("m3436_now.srt", now, -SECOND_NS));
    let later = "00:00:01,800 --> 00:00:02,200";
    assert!(is_shown_at_one_second("m3436_later.srt", later, -SECOND_NS));
    let from_the_start = "00:00:00,000 --> 00:00:05,000";
    assert!(!is_shown_at_one_second(
        "m3436_start.srt",
        from_the_start,
        2 * SECOND_NS
    ));
}

#[test]
fn an_embedded_track_follows_the_subtitle_delay() {
    let red_pixels = |delay_ns| {
        let player = Player::new();
        let mut context = SoftwareRenderContext::new(&player);
        player.set_subtitle_delay_ns(SubtitleSlot::Subtitle, delay_ns);
        let pixels = paused_picture(&player, &mut context, SUBTITLED_CLIP);
        let (pixels, _) = pixels.as_chunks::<4>();
        let is_red = |pixel: &&[u8; 4]| pixel[0] > 200 && pixel[1] < 50 && pixel[2] < 50;
        pixels.iter().filter(is_red).count()
    };
    let undelayed = red_pixels(0);
    let after_the_clip = red_pixels(60_000_000_000);
    assert!(
        undelayed > after_the_clip,
        "{undelayed} red pixels, {after_the_clip} with the delay"
    );
}

fn assert_is_the_rendered_picture(screenshot: &Screenshot, rendered: &[u8]) {
    assert_eq!((screenshot.width, screenshot.height), CLIP_SIZE);
    assert_eq!(screenshot.rgba, rendered);
    let png = screenshot.to_png();
    let png_signature = b"\x89PNG\r\n\x1a\n";
    assert!(png.starts_with(png_signature));
    let header = png_signature.len() + b"\0\0\0\rIHDR".len();
    assert_eq!(png[header..header + 4], CLIP_SIZE.0.to_be_bytes());
    assert_eq!(png[header + 4..header + 8], CLIP_SIZE.1.to_be_bytes());
}

fn cover_top_left(player: &Player) {
    player.set_overlay(vec![OverlayRectangle {
        x: 0,
        y: 0,
        width: 8,
        height: 8,
        colour: [255, 0, 255],
        alpha: 255,
    }]);
}

#[test]
fn a_software_screenshot_is_the_rendered_picture_and_asks_for_a_redraw() {
    let player = Player::new();
    let mut context = SoftwareRenderContext::new(&player);
    assert_eq!(context.screenshot().unwrap(), None);
    let uri = format!("file://{FIXTURES}/{CLIP}");
    player.load(Media::Uri(&uri), PAUSED).unwrap();
    cover_top_left(&player);
    let screenshot = wait_for_picture(|| context.screenshot().unwrap());
    // the screenshot took the frame before the host rendered it
    assert!(player.wants_redraw());
    assert_eq!(screenshot.rgba[..4], [255, 0, 255, 255]);
    assert_is_the_rendered_picture(&screenshot, &rendered(&mut context, CLIP_SIZE));
}

#[test]
fn a_screenshot_of_wide_pixels_has_the_display_size() {
    let player = Player::new();
    let mut context = SoftwareRenderContext::new(&player);
    let line = "videotestsrc num-buffers=1 width=32 height=16 \
                ! capssetter caps=\"video/x-raw,pixel-aspect-ratio=2/1\" ! playervideosink";
    player.load(Media::LaunchLine(line), PAUSED).unwrap();
    let screenshot = wait_for_picture(|| context.screenshot().unwrap());
    assert_eq!((screenshot.width, screenshot.height), (64, 16));
}

#[cfg(feature = "wgpu")]
#[test]
fn a_wgpu_screenshot_is_the_rendered_picture() {
    use g2g_player::WgpuRenderContext;
    use g2g_plugins::gpu::{read_texture_plane, whole_texture, GpuContext};
    let Ok(gpu) = pollster::block_on(GpuContext::headless()) else {
        eprintln!("no wgpu adapter; skipping the wgpu screenshot test");
        return;
    };
    let player = Player::new();
    let mut context = WgpuRenderContext::new(&player, gpu.clone());
    let uri = format!("file://{FIXTURES}/{CLIP}");
    player.load(Media::Uri(&uri), PAUSED).unwrap();
    cover_top_left(&player);
    let screenshot = wait_for_picture(|| context.screenshot().unwrap());
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("m3436-target"),
        size: wgpu::Extent3d {
            width: CLIP_SIZE.0,
            height: CLIP_SIZE.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    context.render(&texture).unwrap();
    let rendered = read_texture_plane(
        &gpu.device,
        &gpu.queue,
        &texture,
        wgpu::TextureAspect::All,
        whole_texture(CLIP_SIZE.0, CLIP_SIZE.1),
        4,
    )
    .unwrap();
    assert!(!is_black(&screenshot.rgba));
    assert_is_the_rendered_picture(&screenshot, &rendered);
}
