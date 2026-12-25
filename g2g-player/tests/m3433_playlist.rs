// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::sync::mpsc;
use std::time::{Duration, Instant};

use g2g_player::{
    AudioOutputEvent, EndFile, EntryId, Event, LoadOptions, Media, Player, PlaylistError, Property,
    PropertyChange,
};

const TIMEOUT: Duration = Duration::from_secs(20);
const SAMPLE_RATE: u32 = 48_000;
const TONE_BUFFER: Duration = Duration::from_millis(10);
// the player's own buffers arrive this far from their deadlines on a loaded machine
const LARGEST_ARRIVAL_GAP: Duration = Duration::from_millis(8);

fn write_tone(name: &str, hertz: u32, length: Duration) -> String {
    let file_name = format!("m3433_{name}.wav");
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(file_name);
    let buffers = length.as_millis() / TONE_BUFFER.as_millis();
    let line = format!(
        "audiotestsrc wave=sine freq={hertz} samplerate={SAMPLE_RATE} channels=1 num-buffers={buffers} ! wavenc ! filesink location={}",
        path.display()
    );
    g2g_plugins::launched::LaunchedPipeline::launch(&line, "m3433-tone")
        .unwrap()
        .wait()
        .unwrap();
    format!("file://{}", path.display())
}

#[derive(Debug, Clone)]
struct Heard {
    at: Instant,
    pts: Duration,
    length: Duration,
    peak: u16,
    sample_count: usize,
}

fn listen(player: &Player) -> mpsc::Receiver<Heard> {
    let (send, receive) = mpsc::channel();
    player.set_audio_callback(move |event| {
        let AudioOutputEvent::Samples(buffer) = event else {
            return;
        };
        let (samples, _) = buffer.bytes.as_chunks::<2>();
        let peak = samples
            .iter()
            .map(|&bytes| i16::from_le_bytes(bytes).unsigned_abs());
        let sample_count = samples.len() / usize::from(buffer.params.channel_count);
        let _ = send.send(Heard {
            at: Instant::now(),
            pts: Duration::from_nanos(buffer.timing.pts_ns),
            length: Duration::from_secs_f64(
                sample_count as f64 / f64::from(buffer.params.sample_rate),
            ),
            peak: peak.max().unwrap_or_default(),
            sample_count,
        });
    });
    receive
}

fn events_until(player: &Player, last: impl Fn(&Event) -> bool) -> Vec<Event> {
    let deadline = Instant::now() + TIMEOUT;
    let mut seen = Vec::new();
    while let Some(event) = player.wait_event(deadline.saturating_duration_since(Instant::now())) {
        let is_last = last(&event);
        seen.push(event);
        if is_last {
            return seen;
        }
    }
    panic!("the expected event is missing from {seen:?}");
}

fn is_parked_at_end(event: &Event) -> bool {
    event == &Event::PropertyChange(PropertyChange::EofReached(true))
}

// started and ended entries, in order
fn entry_events(events: &[Event]) -> Vec<Event> {
    events
        .iter()
        .filter(|event| matches!(event, Event::EntryStarted(_) | Event::EntryEnded { .. }))
        .cloned()
        .collect()
}

fn ended(entry: EntryId, end: EndFile) -> Event {
    Event::EntryEnded { entry, end }
}

fn position(player: &Player) -> Option<usize> {
    match player.property(Property::PlaylistPos) {
        PropertyChange::PlaylistPos(position) => position,
        other => panic!("{other:?}"),
    }
}

fn entry_ids(player: &Player) -> Vec<EntryId> {
    match player.property(Property::Playlist) {
        PropertyChange::Playlist(entries) => entries.iter().map(|entry| entry.id).collect(),
        other => panic!("{other:?}"),
    }
}

// how far each buffer arrived from the end of the one before it
fn arrival_errors(heard: &[Heard]) -> Vec<i128> {
    heard
        .windows(2)
        .map(|pair| {
            let expected = pair[0].at + pair[0].length;
            let late = pair[1].at.saturating_duration_since(expected).as_nanos() as i128;
            let early = expected.saturating_duration_since(pair[1].at).as_nanos() as i128;
            late - early
        })
        .collect()
}

#[test]
fn sound_goes_on_without_a_gap_or_a_lost_sample() {
    let lengths = [1_010, 730, 1_270].map(Duration::from_millis);
    let uris = [440, 550, 660]
        .into_iter()
        .zip(lengths)
        .map(|(hertz, length)| write_tone(&format!("gapless_{hertz}"), hertz, length))
        .collect::<Vec<_>>();
    let player = Player::new();
    let heard = listen(&player);
    player.observe(Property::EofReached);
    for uri in &uris {
        player.playlist_append(Media::Uri(uri));
    }
    player.playlist_jump(0).unwrap();
    events_until(&player, is_parked_at_end);
    let heard: Vec<Heard> = heard.try_iter().collect();

    let played: usize = heard.iter().map(|buffer| buffer.sample_count).sum();
    let expected =
        lengths.iter().sum::<Duration>().as_millis() as usize * SAMPLE_RATE as usize / 1_000;
    assert_eq!(played, expected);
    let starts: Vec<usize> = (0..heard.len())
        .filter(|&index| heard[index].pts.is_zero())
        .collect();
    assert_eq!(
        starts.len(),
        lengths.len(),
        "each entry times itself from 0"
    );
    let errors = arrival_errors(&heard);
    for &start in &starts[1..] {
        let gap = errors[start - 1];
        assert!(
            gap.unsigned_abs() < LARGEST_ARRIVAL_GAP.as_nanos(),
            "{gap} ns between entries, buffers arrived {errors:?} ns off"
        );
    }
}

#[test]
fn each_entry_reports_its_events_position_and_duration() {
    let lengths = [600, 900].map(Duration::from_millis);
    let first = write_tone("events_first", 440, lengths[0]);
    let second = write_tone("events_second", 440, lengths[1]);
    let player = Player::new();
    player.set_audio_callback(|_| {});
    player.observe(Property::EofReached);
    player.observe(Property::PlaylistPos);
    player
        .load(Media::Uri(&first), LoadOptions::default())
        .unwrap();
    let appended = player.playlist_append(Media::Uri(&second));
    let ids = entry_ids(&player);
    assert_eq!(ids[1], appended);

    let mut events = events_until(&player, |event| event == &Event::EntryStarted(ids[1]));
    assert_eq!(position(&player), Some(1));
    events.extend(events_until(&player, is_parked_at_end));
    assert_eq!(
        entry_events(&events),
        [
            Event::EntryStarted(ids[0]),
            ended(ids[0], EndFile::Eof),
            Event::EntryStarted(ids[1]),
        ]
    );
    let positions: Vec<Option<usize>> = events
        .iter()
        .filter_map(|event| match event {
            Event::PropertyChange(PropertyChange::PlaylistPos(position)) => Some(*position),
            _ => None,
        })
        .collect();
    assert_eq!(positions, [None, Some(0), Some(1)]);
    let parked = events
        .iter()
        .filter(|event| is_parked_at_end(event))
        .count();
    assert_eq!(parked, 1, "only the last entry stays open");
    player.stop();
    let stopped = events_until(&player, |event| event == &Event::EndFile(EndFile::Stop));
    assert_eq!(entry_events(&stopped), [ended(ids[1], EndFile::Stop)]);
    assert!(entry_ids(&player).is_empty());
}

#[test]
fn entries_that_do_not_open_post_their_error_and_are_passed_over() {
    let good = write_tone("passed_over", 440, Duration::from_millis(400));
    let damaged_path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("m3433_damaged.wav");
    std::fs::write(&damaged_path, b"RIFF\x04\x00\x00\x00WAVE").unwrap();
    let damaged = format!("file://{}", damaged_path.display());
    let player = Player::new();
    player.set_audio_callback(|_| {});
    player.observe(Property::EofReached);
    let uris = [&good, "file:///m3433/missing.wav", &damaged, &good];
    let ids = uris.map(|uri| player.playlist_append(Media::Uri(uri)));
    player.playlist_jump(0).unwrap();
    let events = entry_events(&events_until(&player, is_parked_at_end));
    let failed: Vec<EntryId> = events
        .iter()
        .filter_map(|event| match event {
            Event::EntryEnded {
                entry,
                end: EndFile::Error(_),
            } => Some(*entry),
            _ => None,
        })
        .collect();
    assert_eq!(failed, [ids[1], ids[2]], "{events:?}");
    assert_eq!(events.last(), Some(&Event::EntryStarted(ids[3])));
    assert_eq!(position(&player), Some(3));
}

#[test]
fn a_looping_list_of_broken_entries_ends() {
    let player = Player::new();
    player.set_audio_callback(|_| {});
    player.set_loop_playlist(true);
    for index in 0..3 {
        let uri = format!("file:///m3433/missing_{index}.wav");
        player.playlist_append(Media::Uri(&uri));
    }
    player.playlist_jump(1).unwrap();
    let mut events = Vec::new();
    while let Some(event) = player.wait_event(Duration::from_millis(500)) {
        events.push(event);
    }
    let failures = events
        .iter()
        .filter(|event| matches!(event, Event::EndFile(EndFile::Error(_))))
        .count();
    assert_eq!(failures, 3, "{events:?}");
    assert_eq!(position(&player), None);
}

#[test]
fn a_looping_list_starts_over_until_the_loop_is_switched_off() {
    let first = write_tone("loop_first", 440, Duration::from_millis(300));
    let second = write_tone("loop_second", 440, Duration::from_millis(300));
    let player = Player::new();
    let heard = listen(&player);
    player.observe(Property::EofReached);
    player.set_loop_playlist(true);
    let ids = [&first, &second].map(|uri| player.playlist_append(Media::Uri(uri)));
    player.playlist_jump(0).unwrap();
    for round_start in [ids[0], ids[0]] {
        events_until(&player, |event| event == &Event::EntryStarted(round_start));
    }
    events_until(&player, |event| event == &Event::EntryStarted(ids[1]));
    player.set_loop_playlist(false);
    events_until(&player, is_parked_at_end);
    assert_eq!(position(&player), Some(1));
    let starts = heard
        .try_iter()
        .filter(|buffer| buffer.pts.is_zero())
        .count();
    assert_eq!(starts, 4);
}

#[test]
fn a_single_looping_entry_repeats_without_a_gap() {
    let uri = write_tone("single_loop", 440, Duration::from_millis(500));
    let player = Player::new();
    let heard = listen(&player);
    player.set_loop_playlist(true);
    player
        .load(Media::Uri(&uri), LoadOptions::default())
        .unwrap();
    let mut buffers = Vec::new();
    while buffers
        .iter()
        .filter(|buffer: &&Heard| buffer.pts.is_zero())
        .count()
        < 4
    {
        buffers.push(heard.recv_timeout(TIMEOUT).unwrap());
    }
    let errors = arrival_errors(&buffers);
    assert!(
        errors
            .iter()
            .all(|error| error.unsigned_abs() < LARGEST_ARRIVAL_GAP.as_nanos()),
        "{errors:?}"
    );
}

#[test]
fn edits_keep_the_position_on_the_entry_that_plays() {
    let long = write_tone("edits", 440, Duration::from_secs(8));
    let player = Player::new();
    player.set_audio_callback(|_| {});
    let [a, b, c] = [0, 1, 2].map(|_| player.playlist_append(Media::Uri(&long)));
    assert_eq!(position(&player), None);
    player.playlist_jump(1).unwrap();
    assert_eq!(position(&player), Some(1));

    let d = player.playlist_insert(1, Media::Uri(&long)).unwrap();
    assert_eq!(entry_ids(&player), [a, d, b, c]);
    assert_eq!(position(&player), Some(2));
    player.playlist_move(2, 0).unwrap();
    assert_eq!(entry_ids(&player), [b, a, d, c]);
    assert_eq!(position(&player), Some(0));
    player.playlist_move(3, 1).unwrap();
    assert_eq!(entry_ids(&player), [b, c, a, d]);
    player.playlist_remove(3).unwrap();
    assert_eq!(position(&player), Some(0));
    assert_eq!(
        player.playlist_previous(),
        Err(PlaylistError::NoPreviousEntry)
    );
    assert_eq!(
        player.playlist_remove(3),
        Err(PlaylistError::NoSuchIndex(3))
    );

    // removing the entry that plays starts the one after it
    player.playlist_remove(0).unwrap();
    assert_eq!(entry_ids(&player), [c, a]);
    assert_eq!(position(&player), Some(0));
    player.playlist_next().unwrap();
    assert_eq!(position(&player), Some(1));
    assert_eq!(player.playlist_next(), Err(PlaylistError::NoNextEntry));
    let events: Vec<Event> =
        std::iter::from_fn(|| player.wait_event(Duration::from_millis(50))).collect();
    let stop = EndFile::Stop;
    assert_eq!(
        entry_events(&events),
        [
            Event::EntryStarted(b),
            ended(b, stop.clone()),
            Event::EntryStarted(c),
            ended(c, stop),
            Event::EntryStarted(a),
        ]
    );
    player.playlist_clear();
    assert_eq!(entry_ids(&player), [a]);
    assert_eq!(position(&player), Some(0));
}

#[test]
fn speed_and_volume_set_near_the_end_hold_for_the_next_entry() {
    let length = Duration::from_millis(1_200);
    let first = write_tone("settings_first", 440, length);
    let second = write_tone("settings_second", 440, length);
    let player = Player::new();
    let heard = listen(&player);
    player.observe(Property::EofReached);
    for uri in [&first, &second] {
        player.playlist_append(Media::Uri(uri));
    }
    player.playlist_jump(0).unwrap();
    let full = heard.recv_timeout(TIMEOUT).unwrap().peak;
    // the second entry is open by now
    std::thread::sleep(Duration::from_millis(300));
    player.set_speed(2.0).unwrap();
    player.set_volume(0.25).unwrap();
    let ids = entry_ids(&player);
    events_until(&player, |event| event == &Event::EntryStarted(ids[1]));
    let started = Instant::now();
    events_until(&player, is_parked_at_end);
    let took = started.elapsed();
    assert!(took < length * 3 / 4, "{took:?}");
    let heard: Vec<Heard> = heard.try_iter().collect();
    let second_start = heard
        .iter()
        .rposition(|buffer| buffer.pts.is_zero())
        .unwrap();
    let quiet = heard[second_start..].iter().map(|buffer| buffer.peak);
    let quiet = quiet.max().unwrap();
    assert!(
        (i32::from(full) / 4 - i32::from(quiet)).abs() <= 2,
        "{full} then {quiet}"
    );
}

#[test]
fn a_pause_and_a_seek_back_near_the_end_keep_the_entry() {
    let length = Duration::from_millis(1_000);
    let first = write_tone("held_first", 440, length);
    let second = write_tone("held_second", 440, length);
    let player = Player::new();
    let _heard = listen(&player);
    let ids = [&first, &second].map(|uri| player.playlist_append(Media::Uri(uri)));
    player.playlist_jump(0).unwrap();
    std::thread::sleep(Duration::from_millis(850));
    player.pause();
    std::thread::sleep(Duration::from_millis(600));
    assert_eq!(position(&player), Some(0));
    player.seek(Duration::from_millis(500)).unwrap();
    player.play();
    let resumed = Instant::now();
    events_until(&player, |event| event == &Event::EntryStarted(ids[1]));
    let took = resumed.elapsed();
    assert!(
        took > Duration::from_millis(400) && took < Duration::from_millis(700),
        "{took:?}"
    );
}

#[test]
fn sources_that_cannot_seek_follow_each_other_without_a_gap() {
    const BUFFERS: usize = 40;
    let line = format!(
        "audiotestsrc samplerate={SAMPLE_RATE} channels=1 num-buffers={BUFFERS} ! playeraudiosink"
    );
    let player = Player::new();
    let heard = listen(&player);
    player.observe(Property::EofReached);
    for _ in 0..3 {
        player.playlist_append(Media::LaunchLine(&line));
    }
    player.playlist_jump(0).unwrap();
    let events = events_until(&player, is_parked_at_end);
    let ended = events
        .iter()
        .filter(|event| **event == Event::EndFile(EndFile::Eof));
    assert_eq!(ended.count(), 2);
    let heard: Vec<Heard> = heard.try_iter().collect();
    assert_eq!(heard.len(), 3 * BUFFERS);
    let errors = arrival_errors(&heard);
    for gap in [errors[BUFFERS - 1], errors[2 * BUFFERS - 1]] {
        assert!(
            gap.unsigned_abs() < LARGEST_ARRIVAL_GAP.as_nanos(),
            "{gap} ns between entries, buffers arrived {errors:?} ns off"
        );
    }
}

#[cfg(feature = "openh264")]
mod video {
    use g2g_player::{SoftwareRenderContext, SoftwareTarget, VideoSize};

    use super::*;

    const FIXTURES: &str = concat!(
        "file://",
        env!("CARGO_MANIFEST_DIR"),
        "/../g2g-plugins/tests/fixtures/"
    );
    // ffprobe's durations, both at 25 frames a second
    const CLIPS: [(&str, Duration); 2] = [
        ("h264_128x96_bframes.mp4", Duration::from_millis(1_200)),
        ("h264_64x48_25fps_gop10.mp4", Duration::from_secs(3)),
    ];
    const FRAME_PERIOD: Duration = Duration::from_millis(40);
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 48;

    fn time_pos(player: &Player) -> Option<Duration> {
        match player.property(Property::TimePos) {
            PropertyChange::TimePos(position) => position,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn picture_filters_hold_for_the_next_clip() {
        let cropped = VideoSize {
            width: 48,
            height: 36,
        };
        let player = Player::new();
        player.observe(Property::EofReached);
        player.observe(Property::VideoOutParams);
        player.set_video_filters(&["crop=48:36:8:6"]).unwrap();
        let ids =
            CLIPS.map(|(name, _)| player.playlist_append(Media::Uri(&format!("{FIXTURES}{name}"))));
        player.playlist_jump(0).unwrap();
        let started = Instant::now();
        events_until(&player, |event| event == &Event::EntryStarted(ids[1]));
        assert!(started.elapsed() < CLIPS[0].1 + 10 * FRAME_PERIOD);
        let started = Instant::now();
        events_until(&player, |event| {
            event == &Event::PropertyChange(PropertyChange::VideoOutParams(Some(cropped)))
        });
        assert!(started.elapsed() < FRAME_PERIOD);
        let rest = events_until(&player, is_parked_at_end);
        assert!(
            !rest.iter().any(|event| matches!(
                event,
                Event::PropertyChange(PropertyChange::VideoOutParams(_))
            )),
            "{rest:?}"
        );
    }

    fn is_black(pixels: &[u8]) -> bool {
        pixels.chunks(4).all(|pixel| pixel[..3] == [0, 0, 0])
    }

    #[test]
    fn pictures_go_on_at_the_frame_rate_with_no_black_one_between_clips() {
        let player = Player::new();
        player.observe(Property::Duration);
        player.observe(Property::EofReached);
        let mut render = SoftwareRenderContext::new(&player);
        for (name, _) in CLIPS {
            player.playlist_append(Media::Uri(&format!("{FIXTURES}{name}")));
        }
        player.playlist_jump(0).unwrap();
        let mut shown: Vec<(Instant, Option<usize>, Vec<u8>)> = Vec::new();
        let until = Instant::now() + CLIPS[0].1 + Duration::from_secs(1);
        while Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
            if !player.wants_redraw() {
                continue;
            }
            let mut pixels = vec![0; (WIDTH * HEIGHT * 4) as usize];
            render
                .render(SoftwareTarget::new(&mut pixels, WIDTH, HEIGHT))
                .unwrap();
            if shown.is_empty() && is_black(&pixels) {
                continue;
            }
            assert!(!is_black(&pixels), "black after {} pictures", shown.len());
            if shown.last().is_none_or(|(_, _, last)| *last != pixels) {
                shown.push((Instant::now(), position(&player), pixels));
            }
        }
        assert!(time_pos(&player).unwrap() < Duration::from_millis(1_200));
        let boundary = shown.iter().position(|shown| shown.1 == Some(1)).unwrap();
        // the clip's 30 pictures
        assert_eq!(boundary, 30);
        let between = shown[boundary].0 - shown[boundary - 1].0;
        assert!(
            between.abs_diff(FRAME_PERIOD) < FRAME_PERIOD / 2,
            "{between:?} between the clips"
        );
        let durations: Vec<Duration> = events_until(&player, is_parked_at_end)
            .into_iter()
            .filter_map(|event| match event {
                Event::PropertyChange(PropertyChange::Duration(duration)) => duration,
                _ => None,
            })
            .collect();
        assert_eq!(durations, CLIPS.map(|(_, duration)| duration));
    }
}
