// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::{Player, PropertyChange, SeekError, Shared};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbLoopError {
    EndNotAfterStart,
    Seek(SeekError),
}

impl fmt::Display for AbLoopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EndNotAfterStart => f.write_str("the loop has to end after its start"),
            Self::Seek(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for AbLoopError {}

#[derive(Debug, Default)]
pub(crate) struct Loops {
    file: AtomicBool,
    ab: Mutex<Option<(Duration, Duration)>>,
}

// where the stream time of the frames since the last seek counts from
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlayedSpan {
    pub(crate) start: Duration,
    pub(crate) running_time: Duration,
    pub(crate) speed: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LoopJump {
    pub(crate) at: Instant,
    pub(crate) to: Duration,
}

impl Loops {
    pub(crate) fn file(&self) -> bool {
        self.file.load(Ordering::SeqCst)
    }

    pub(crate) fn ab(&self) -> Option<(Duration, Duration)> {
        *self.ab.lock().expect("a-b loop lock")
    }

    pub(crate) fn restart_at_end(&self) -> Option<Duration> {
        self.ab()
            .map(|(start, _)| start)
            .or_else(|| self.file().then_some(Duration::ZERO))
    }

    // `restart` is when the stream ends and where to go on from there
    pub(crate) fn next_jump(
        &self,
        played: Option<PlayedSpan>,
        restart: Option<(Instant, Duration)>,
    ) -> Option<LoopJump> {
        let at_end = restart.map(|(at, to)| LoopJump { at, to });
        let in_range = played.and_then(|played| self.jump_in_range(played, Instant::now()));
        in_range
            .into_iter()
            .chain(at_end)
            .min_by_key(|jump| jump.at)
    }

    // a seek past the end of the a-b range leaves the loop, as in mpv
    fn jump_in_range(&self, played: PlayedSpan, now: Instant) -> Option<LoopJump> {
        let (start, end) = self.ab()?;
        let span = end
            .checked_sub(played.start)
            .filter(|span| !span.is_zero())?;
        let running = Duration::try_from_secs_f64(span.as_secs_f64() / played.speed).ok()?;
        Some(LoopJump {
            at: now + running.saturating_sub(played.running_time),
            to: start,
        })
    }
}

impl Shared {
    pub(crate) fn set_ab_loop(&self, range: Option<(Duration, Duration)>) {
        *self.loops.ab.lock().expect("a-b loop lock") = range;
        self.report(PropertyChange::AbLoop(range));
    }
}

impl Player {
    // the range is on the timeline of the current entry and is cleared with it
    pub fn set_ab_loop(&self, range: Option<(Duration, Duration)>) -> Result<(), AbLoopError> {
        if range.is_some_and(|(start, end)| start >= end) {
            return Err(AbLoopError::EndNotAfterStart);
        }
        let playback = self.playback.lock().expect("playback lock");
        let seekable = playback.as_ref().map(|playback| playback.seek.is_some());
        drop(playback);
        match seekable {
            None => Err(AbLoopError::Seek(SeekError::NoMedia)),
            Some(false) => Err(AbLoopError::Seek(SeekError::NotSeekable)),
            Some(true) => {
                self.shared.set_ab_loop(range);
                Ok(())
            }
        }
    }

    // stays set for later entries
    pub fn set_loop_file(&self, loops: bool) {
        self.shared.loops.file.store(loops, Ordering::SeqCst);
        self.shared.report(PropertyChange::LoopFile(loops));
    }
}
