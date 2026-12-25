// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(feature = "openh264")]

use std::time::{Duration, Instant};

use g2g_player::{
    Chapter, ChapterError, Event, LoadOptions, Media, Player, Property, PropertyChange,
};

// eight seconds at 10 frames a second, written by ffmpeg with the same chapters
const WITH_CHAPTERS: [&str; 2] = ["h264_64x48_chapters.mkv", "h264_64x48_chapters.mp4"];
const WITHOUT_CHAPTERS: &str = "h264_64x48_25fps_gop10.mp4";
const TIMEOUT: Duration = Duration::from_secs(10);

fn fixture(name: &str) -> String {
    format!(
        "{}/../g2g-plugins/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    )
}

// ffprobe's `-show_entries chapter=start_time:chapter_tags=title -of csv=p=0`
fn ffprobe_chapters(name: &str) -> Vec<Chapter> {
    std::fs::read_to_string(fixture(&format!("{name}.ffprobe")))
        .unwrap()
        .lines()
        .map(|line| {
            let (start, title) = line.split_once(',').unwrap();
            Chapter {
                title: title.to_string(),
                start: Duration::from_secs_f64(start.parse().unwrap()),
            }
        })
        .collect()
}

fn chapter(player: &Player) -> Option<usize> {
    match player.property(Property::Chapter) {
        PropertyChange::Chapter(chapter) => chapter,
        other => panic!("{other:?}"),
    }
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

fn load_paused(player: &Player, name: &str) {
    let options = LoadOptions {
        start: None,
        pause: Some(true),
    };
    let uri = format!("file://{}", fixture(name));
    player.load(Media::Uri(&uri), options).unwrap();
}

#[test]
fn chapters_match_ffprobe_and_take_seeks() {
    for name in WITH_CHAPTERS {
        let expected = ffprobe_chapters(name);
        assert_eq!(expected.len(), 3);
        let player = Player::new();
        player.observe(Property::ChapterList);
        load_paused(&player, name);
        wait_for(
            &player,
            &Event::PropertyChange(PropertyChange::ChapterList(expected.clone().into())),
        );
        let deadline = Instant::now() + TIMEOUT;
        while time_pos(&player).is_none() {
            assert!(Instant::now() < deadline, "no picture of {name}");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(chapter(&player), Some(0));
        assert_eq!(player.previous_chapter(), Err(ChapterError::NoSuchChapter));

        player.next_chapter().unwrap();
        wait_for(&player, &Event::PlaybackRestart);
        assert_eq!(chapter(&player), Some(1), "{name}");
        assert_eq!(time_pos(&player), Some(expected[1].start), "{name}");
        player.seek_to_chapter(2).unwrap();
        wait_for(&player, &Event::PlaybackRestart);
        assert_eq!(chapter(&player), Some(2));
        assert_eq!(player.next_chapter(), Err(ChapterError::NoSuchChapter));
        assert_eq!(player.seek_to_chapter(3), Err(ChapterError::NoSuchChapter));
        player.previous_chapter().unwrap();
        wait_for(&player, &Event::PlaybackRestart);
        assert_eq!(chapter(&player), Some(1));

        load_paused(&player, WITHOUT_CHAPTERS);
        wait_for(
            &player,
            &Event::PropertyChange(PropertyChange::ChapterList([].into())),
        );
        assert_eq!(chapter(&player), None);
    }
}

#[test]
fn the_current_chapter_follows_playback() {
    let name = WITH_CHAPTERS[0];
    let player = Player::new();
    player.observe(Property::Chapter);
    let options = LoadOptions {
        start: Some(Duration::from_millis(1_000)),
        pause: None,
    };
    let uri = format!("file://{}", fixture(name));
    player.load(Media::Uri(&uri), options).unwrap();
    let chapter_event = |chapter| Event::PropertyChange(PropertyChange::Chapter(Some(chapter)));
    wait_for(&player, &chapter_event(0));
    wait_for(&player, &chapter_event(1));
    let boundary = ffprobe_chapters(name)[1].start;
    let late = time_pos(&player).unwrap() - boundary;
    assert!(late < Duration::from_millis(200), "{late:?}");
}

#[test]
fn going_back_from_deep_in_a_chapter_restarts_it() {
    let name = WITH_CHAPTERS[0];
    let chapters = ffprobe_chapters(name);
    let start = chapters[1].start;
    let player = Player::new();
    player.observe(Property::ChapterList);
    load_paused(&player, name);
    wait_for(
        &player,
        &Event::PropertyChange(PropertyChange::ChapterList(chapters.into())),
    );
    // more and less than mpv's chapter-seek-threshold of five seconds
    for (played, goes_to) in [(5_500, 1), (4_500, 0)] {
        player.seek(start + Duration::from_millis(played)).unwrap();
        wait_for(&player, &Event::PlaybackRestart);
        assert_eq!(chapter(&player), Some(1));
        player.previous_chapter().unwrap();
        wait_for(&player, &Event::PlaybackRestart);
        assert_eq!(chapter(&player), Some(goes_to));
    }
}
