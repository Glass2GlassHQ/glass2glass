// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::sync::mpsc;
use std::time::{Duration, Instant};

use g2g_player::{
    AudioOutputEvent, Event, InvalidVolume, LoadOptions, Media, Player, Property, PropertyChange,
    SeekError, SpeedError,
};

const TIMEOUT: Duration = Duration::from_secs(10);
const SOUND_LENGTH: Duration = Duration::from_secs(2);
const TONE_HZ: f64 = 440.0;
const DOUBLE_SPEED: f64 = 2.0;

fn write_tone(file_name: &str) -> String {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(file_name);
    // audiotestsrc emits ten millisecond buffers
    let buffers = SOUND_LENGTH.as_millis() / 10;
    let line = format!(
        "audiotestsrc wave=sine freq={TONE_HZ} samplerate=48000 channels=1 num-buffers={buffers} ! wavenc ! filesink location={}",
        path.display()
    );
    g2g_plugins::launched::LaunchedPipeline::launch(&line, "m3428-tone")
        .unwrap()
        .wait()
        .unwrap();
    format!("file://{}", path.display())
}

#[derive(Debug, Default)]
struct Heard {
    samples: Vec<i16>,
    channel_count: usize,
    sample_rate: u32,
}

impl Heard {
    fn seconds(&self) -> f64 {
        (self.samples.len() / self.channel_count) as f64 / f64::from(self.sample_rate)
    }

    fn peak(&self) -> u16 {
        self.samples
            .iter()
            .map(|sample| sample.unsigned_abs())
            .max()
            .unwrap()
    }

    fn tone_hz(&self) -> f64 {
        let first_channel: Vec<i16> = self
            .samples
            .iter()
            .step_by(self.channel_count)
            .copied()
            .collect();
        let rising = first_channel
            .windows(2)
            .filter(|pair| pair[0] < 0 && pair[1] >= 0)
            .count();
        rising as f64 / self.seconds()
    }
}

fn play_through(player: &Player, uri: &str) -> Heard {
    let (send, receive) = mpsc::channel();
    player.set_audio_callback(move |event| {
        let sent = match event {
            AudioOutputEvent::Samples(buffer) => Some((buffer.bytes.to_vec(), buffer.params)),
            AudioOutputEvent::Flush => return,
            AudioOutputEvent::EndOfStream => None,
        };
        let _ = send.send(sent);
    });
    player
        .load(Media::Uri(uri), LoadOptions::default())
        .unwrap();
    let mut heard = Heard::default();
    while let Some((bytes, params)) = receive.recv_timeout(TIMEOUT).expect("sound to the end") {
        heard.channel_count = params.channel_count.into();
        heard.sample_rate = params.sample_rate;
        let (samples, _) = bytes.as_chunks::<2>();
        heard
            .samples
            .extend(samples.iter().map(|&bytes| i16::from_le_bytes(bytes)));
    }
    heard
}

fn time_pos(player: &Player) -> Option<Duration> {
    match player.property(Property::TimePos) {
        PropertyChange::TimePos(position) => position,
        other => panic!("{other:?}"),
    }
}

fn wait_for(player: &Player, wanted: &Event) {
    let deadline = Instant::now() + TIMEOUT;
    while let Some(event) = player.wait_event(deadline.saturating_duration_since(Instant::now())) {
        if &event == wanted {
            return;
        }
    }
    panic!("no {wanted:?} within {TIMEOUT:?}");
}

#[test]
fn double_speed_halves_the_sound_at_the_same_pitch() {
    let uri = write_tone("m3428_double_speed.wav");
    let player = Player::new();
    player.set_speed(DOUBLE_SPEED).unwrap();
    let started = Instant::now();
    let heard = play_through(&player, &uri);
    let expected = SOUND_LENGTH.as_secs_f64() / DOUBLE_SPEED;
    assert!(
        (heard.seconds() - expected).abs() < 0.1,
        "{}",
        heard.seconds()
    );
    assert!(
        (heard.tone_hz() - TONE_HZ).abs() < TONE_HZ * 0.05,
        "{}",
        heard.tone_hz()
    );
    // wavparse reads buffers of about a third of a second, and the last one is handed over at its start
    let took = started.elapsed().as_secs_f64();
    assert!(
        took > expected * 0.5 && took < SOUND_LENGTH.as_secs_f64() * 0.8,
        "{took}"
    );
}

#[test]
fn a_speed_change_while_playing_keeps_the_position() {
    let uri = write_tone("m3428_speed_change.wav");
    let player = Player::new();
    player.observe(Property::Speed);
    let (send, positions) = mpsc::channel();
    player.set_audio_callback(move |event| {
        if matches!(event, AudioOutputEvent::Samples(_)) {
            let _ = send.send(());
        }
    });
    player
        .load(Media::Uri(&uri), LoadOptions::default())
        .unwrap();
    positions.recv_timeout(TIMEOUT).unwrap();
    while time_pos(&player).is_none_or(|position| position < Duration::from_millis(500)) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let changed = Instant::now();
    let before = time_pos(&player).unwrap();
    player.set_speed(DOUBLE_SPEED).unwrap();
    wait_for(
        &player,
        &Event::PropertyChange(PropertyChange::Speed(DOUBLE_SPEED)),
    );
    wait_for(&player, &Event::PlaybackRestart);
    let after = time_pos(&player).unwrap();
    assert!(
        after >= before && after < before + Duration::from_millis(400),
        "{before:?} then {after:?}"
    );
    player.observe(Property::EofReached);
    wait_for(
        &player,
        &Event::PropertyChange(PropertyChange::EofReached(true)),
    );
    let left_at_normal_speed = SOUND_LENGTH - before;
    assert!(
        changed.elapsed() < left_at_normal_speed,
        "{:?}",
        changed.elapsed()
    );
}

#[test]
fn volume_scales_the_sound_and_mute_silences_it() {
    let uri = write_tone("m3428_volume.wav");
    let player = Player::new();
    let full = play_through(&player, &uri).peak();
    player.set_volume(0.5).unwrap();
    let half = play_through(&player, &uri).peak();
    assert!(
        (i32::from(full) / 2 - i32::from(half)).abs() <= 2,
        "{full} then {half}"
    );
    player.set_mute(true);
    assert_eq!(play_through(&player, &uri).peak(), 0);
    assert_eq!(
        player.property(Property::Volume),
        PropertyChange::Volume(0.5)
    );
}

#[test]
fn values_that_cannot_be_played_are_refused() {
    let player = Player::new();
    assert_eq!(player.set_speed(0.0), Err(SpeedError::NotPositive(0.0)));
    assert_eq!(player.set_speed(-1.0), Err(SpeedError::NotPositive(-1.0)));
    assert_eq!(player.set_volume(-0.1), Err(InvalidVolume(-0.1)));
    player.set_audio_callback(|_| {});
    player
        .load(
            Media::LaunchLine("audiotestsrc ! playeraudiosink"),
            LoadOptions::default(),
        )
        .unwrap();
    assert_eq!(
        player.set_speed(DOUBLE_SPEED),
        Err(SpeedError::Seek(SeekError::NotSeekable))
    );
    assert_eq!(player.property(Property::Speed), PropertyChange::Speed(1.0));
}
