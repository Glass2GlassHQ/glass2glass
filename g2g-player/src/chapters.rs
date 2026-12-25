// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use crate::{Player, PropertyChange, SeekError, Shared};

// mpv's default chapter-seek-threshold
const RESTARTS_CHAPTER_AFTER: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chapter {
    // empty when the file names none
    pub title: String,
    pub start: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChapterError {
    NoSuchChapter,
    Seek(SeekError),
}

impl fmt::Display for ChapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSuchChapter => f.write_str("the file has no such chapter"),
            Self::Seek(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ChapterError {}

fn chapter_at(chapters: &[Chapter], position: Duration) -> Option<usize> {
    chapters
        .partition_point(|chapter| chapter.start <= position)
        .checked_sub(1)
}

impl Shared {
    pub(crate) fn set_chapters(&self, declared: &[g2g_core::Chapter]) {
        let mut chapters: Vec<Chapter> = declared
            .iter()
            .map(|chapter| Chapter {
                title: chapter.title.clone(),
                start: Duration::from_nanos(chapter.start_ns),
            })
            .collect();
        chapters.sort_by_key(|chapter| chapter.start);
        let chapters: Arc<[Chapter]> = chapters.into();
        *self.chapters.lock().expect("chapter list lock") = chapters.clone();
        self.report(PropertyChange::ChapterList(chapters));
    }

    pub(crate) fn chapters(&self) -> Arc<[Chapter]> {
        self.chapters.lock().expect("chapter list lock").clone()
    }

    pub(crate) fn chapter_at(&self, position: Option<Duration>) -> Option<usize> {
        chapter_at(&self.chapters(), position?)
    }
}

impl Player {
    pub fn seek_to_chapter(&self, index: usize) -> Result<(), ChapterError> {
        let chapters = self.shared.chapters();
        let chapter = chapters.get(index).ok_or(ChapterError::NoSuchChapter)?;
        self.seek(chapter.start).map_err(ChapterError::Seek)
    }

    fn chapter_and_position(&self) -> Result<(Option<usize>, Duration), ChapterError> {
        let playback = self.playback.lock().expect("playback lock");
        let playing = playback
            .as_ref()
            .ok_or(ChapterError::Seek(SeekError::NoMedia))?;
        let position = self
            .shared
            .time_pos(Some(&playing.progress))
            .ok_or(ChapterError::Seek(SeekError::NoPosition))?;
        Ok((self.shared.chapter_at(Some(position)), position))
    }

    pub fn next_chapter(&self) -> Result<(), ChapterError> {
        let (current, _) = self.chapter_and_position()?;
        self.seek_to_chapter(current.map_or(0, |current| current + 1))
    }

    // seeks to the start of the current chapter once five seconds of it have played, as mpv does
    pub fn previous_chapter(&self) -> Result<(), ChapterError> {
        let (current, position) = self.chapter_and_position()?;
        let current = current.ok_or(ChapterError::NoSuchChapter)?;
        let played = position.saturating_sub(self.shared.chapters()[current].start);
        if played > RESTARTS_CHAPTER_AFTER {
            return self.seek_to_chapter(current);
        }
        let previous = current.checked_sub(1).ok_or(ChapterError::NoSuchChapter)?;
        self.seek_to_chapter(previous)
    }
}
