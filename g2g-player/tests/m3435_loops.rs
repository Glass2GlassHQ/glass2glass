// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::sync::mpsc;
use std::time::{Duration, Instant};

use g2g_player::{
    AbLoopError, AudioOutputEvent, EndFile, Event, LoadOptions, Media, Player, Property,
    PropertyChange, SeekError,
};

const TIMEOUT: Duration = Duration::from_secs(20);
// an unoptimized scaletempo takes most of it
const LONGEST_SEEK: Duration = Duration::from_millis(150);
const TONE_LENGTH: Duration = Duration::from_secs(2);

fn write_tone(name: &str) -> String {
    let file_name = format!("m3435_{name}.wav");
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(file_name);
    // audiotestsrc emits ten millisecond buffers
    let buffers = TONE_LENGTH.as_millis() / 10;
    let line = format!(
        "audiotestsrc wave=sine samplerate=48000 channels=1 num-buffers={buffers} ! wavenc ! filesink location={}",
        path.display()
    );
    g2g_plugins::launched::LaunchedPipeline::launch(&line, "m3435-tone")
        .unwrap()
        .wait()
        .unwrap();
    format!("file://{}", path.display())
}

#[derive(Debug, Clone, Copy)]
enum Heard {
    Samples { at: Instant, pts: Duration },
    Flush(Instant),
}

fn listen(player: &Player) -> mpsc::Receiver<Heard> {
    let (send, receive) = mpsc::channel();
    player.set_audio_callback(move |event| {
        let at = Instant::now();
        let heard = match event {
            AudioOutputEvent::Samples(buffer) => Heard::Samples {
                at,
                pts: Duration::from_nanos(buffer.timing.pts_ns),
            },
            AudioOutputEvent::Flush => Heard::Flush(at),
            AudioOutputEvent::EndOfStream => return,
        };
        let _ = send.send(heard);
    });
    receive
}

// when each jump back flushed the sound, and the first sample after it
fn jumps(heard: &mpsc::Receiver<Heard>, count: usize) -> Vec<(Instant, Instant, Duration)> {
    let mut jumps = Vec::new();
    while jumps.len() < count {
        let Heard::Flush(flushed) = heard.recv_timeout(TIMEOUT).unwrap() else {
            continue;
        };
        let Heard::Samples { at, pts } = heard.recv_timeout(TIMEOUT).unwrap() else {
            panic!("two flushes for one jump");
        };
        jumps.push((flushed, at, pts));
    }
    jumps
}

fn wait_for(player: &Player, wanted: &Event, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while let Some(event) = player.wait_event(deadline.saturating_duration_since(Instant::now())) {
        if &event == wanted {
            return true;
        }
    }
    false
}

const PARKED_AT_END: Event = Event::PropertyChange(PropertyChange::EofReached(true));

#[test]
fn an_ab_loop_repeats_its_range_at_every_speed() {
    let uri = write_tone("ab");
    let (a, b) = (Duration::from_millis(500), Duration::from_millis(900));
    for speed in [1.0, 2.0] {
        let player = Player::new();
        let heard = listen(&player);
        player.set_speed(speed).unwrap();
        let options = LoadOptions {
            start: Some(Duration::from_millis(300)),
            pause: None,
        };
        player.load(Media::Uri(&uri), options).unwrap();
        player.set_ab_loop(Some((a, b))).unwrap();
        // the start position flushes once
        let jumps = jumps(&heard, 4);
        let round = (b - a).div_f64(speed);
        for pair in jumps[1..].windows(2) {
            let (flushed, _, first) = pair[0];
            assert_eq!(first, a);
            let took = pair[1].0 - flushed;
            assert!(
                took >= round && took < round + LONGEST_SEEK,
                "a round at speed {speed} took {took:?}, not {round:?}"
            );
        }
        player.observe(Property::EofReached);
        player.set_ab_loop(None).unwrap();
        assert!(wait_for(&player, &PARKED_AT_END, TIMEOUT));
    }
}

#[test]
fn a_seek_past_the_range_plays_to_the_end_of_the_file_and_returns() {
    let uri = write_tone("past_range");
    let player = Player::new();
    let heard = listen(&player);
    player
        .load(Media::Uri(&uri), LoadOptions::default())
        .unwrap();
    let a = Duration::from_millis(200);
    player
        .set_ab_loop(Some((a, Duration::from_millis(400))))
        .unwrap();
    let seeked = Instant::now();
    player.seek(Duration::from_millis(1_500)).unwrap();
    let jumps = jumps(&heard, 2);
    assert_eq!(jumps[0].2, Duration::from_millis(1_500));
    assert_eq!(jumps[1].2, a);
    let left = Duration::from_millis(500);
    assert!((jumps[1].0 - seeked).abs_diff(left) < Duration::from_millis(100));
}

#[test]
fn a_looped_file_starts_over_until_the_loop_is_switched_off() {
    let uri = write_tone("file");
    let player = Player::new();
    let heard = listen(&player);
    player.observe(Property::EofReached);
    player.set_loop_file(true);
    player
        .load(Media::Uri(&uri), LoadOptions::default())
        .unwrap();
    // a second entry waits until the loop is switched off
    let next = player.playlist_append(Media::Uri(&uri));
    let jumps = jumps(&heard, 2);
    assert!(jumps.iter().all(|(_, _, first)| first.is_zero()));
    let round = jumps[1].0 - jumps[0].1;
    assert!(
        round.abs_diff(TONE_LENGTH) < Duration::from_millis(30),
        "{round:?}"
    );
    player.set_loop_file(false);
    assert!(wait_for(&player, &Event::EndFile(EndFile::Eof), TIMEOUT));
    assert!(wait_for(&player, &Event::EntryStarted(next), TIMEOUT));
    assert!(wait_for(&player, &PARKED_AT_END, TIMEOUT));
}

#[test]
fn a_range_that_starts_after_the_file_ends_once_nothing_is_left_to_play() {
    let uri = write_tone("outside");
    let player = Player::new();
    player.set_audio_callback(|_| {});
    player.observe(Property::EofReached);
    player
        .load(Media::Uri(&uri), LoadOptions::default())
        .unwrap();
    player
        .set_ab_loop(Some((TONE_LENGTH * 2, TONE_LENGTH * 3)))
        .unwrap();
    assert!(wait_for(&player, &PARKED_AT_END, TIMEOUT));
}

#[test]
fn ranges_belong_to_the_entry_and_need_a_seekable_one() {
    let uri = write_tone("entry");
    let range = Some((Duration::ZERO, Duration::from_millis(100)));
    let player = Player::new();
    player.set_audio_callback(|_| {});
    assert_eq!(
        player.set_ab_loop(range),
        Err(AbLoopError::Seek(SeekError::NoMedia))
    );
    let line = "audiotestsrc ! playeraudiosink";
    player
        .load(Media::LaunchLine(line), LoadOptions::default())
        .unwrap();
    assert_eq!(
        player.set_ab_loop(range),
        Err(AbLoopError::Seek(SeekError::NotSeekable))
    );
    player
        .load(Media::Uri(&uri), LoadOptions::default())
        .unwrap();
    let backwards = Some((Duration::from_millis(100), Duration::from_millis(100)));
    assert_eq!(
        player.set_ab_loop(backwards),
        Err(AbLoopError::EndNotAfterStart)
    );
    player.set_ab_loop(range).unwrap();
    assert_eq!(
        player.property(Property::AbLoop),
        PropertyChange::AbLoop(range)
    );
    player
        .load(Media::Uri(&uri), LoadOptions::default())
        .unwrap();
    assert_eq!(
        player.property(Property::AbLoop),
        PropertyChange::AbLoop(None)
    );
}

#[cfg(feature = "openh264")]
#[test]
fn a_looped_clip_seeks_back_after_its_last_picture() {
    const CLIP: &str = concat!(
        "file://",
        env!("CARGO_MANIFEST_DIR"),
        "/../g2g-plugins/tests/fixtures/h264_128x96_bframes.mp4"
    );
    // ffprobe's duration
    const CLIP_LENGTH: Duration = Duration::from_millis(1_200);
    let player = Player::new();
    player.set_loop_file(true);
    player
        .load(Media::Uri(CLIP), LoadOptions::default())
        .unwrap();
    assert!(wait_for(&player, &Event::Seek, TIMEOUT));
    let first = Instant::now();
    assert!(wait_for(&player, &Event::Seek, TIMEOUT));
    let round = first.elapsed();
    assert!(
        round >= CLIP_LENGTH && round < CLIP_LENGTH + LONGEST_SEEK,
        "{round:?}"
    );
}
