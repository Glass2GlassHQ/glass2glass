// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use g2g_core::runtime::SeekController;
use g2g_core::state::PipelineState;

use crate::{
    EndFile, Event, ImageSequence, LoadError, LoadOptions, Media, OpenedMedia, PlaybackStop,
    Player, PlayerCore, PreparedRun, PropertyChange,
};

// a local file prerolls in well under a second, a slow disk or an HTTP server takes longer
const OPEN_AHEAD: Duration = Duration::from_secs(5);
// the next entry's clock starts this much before the current one ends
const CLOCK_LEAD: Duration = Duration::from_millis(20);
const END_JITTER: Duration = Duration::from_millis(1);
// an audio device plays its last buffer out after the clock has reached the end
const DEVICE_DRAIN: Duration = Duration::from_millis(500);

// mpv's playlist_entry_id, never used twice by one player
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EntryId(u64);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EntryMedia {
    Uri(String),
    LaunchLine(String),
    ImageSequence {
        frames: Vec<PathBuf>,
        frames_per_second: (u32, u32),
        sound: Option<PathBuf>,
    },
}

impl From<Media<'_>> for EntryMedia {
    fn from(media: Media<'_>) -> Self {
        match media {
            Media::Uri(uri) => Self::Uri(uri.to_string()),
            Media::LaunchLine(line) => Self::LaunchLine(line.to_string()),
            Media::ImageSequence(sequence) => Self::ImageSequence {
                frames: sequence.frames.to_vec(),
                frames_per_second: sequence.frames_per_second,
                sound: sequence.sound.map(PathBuf::from),
            },
        }
    }
}

impl EntryMedia {
    fn as_media(&self) -> Media<'_> {
        match self {
            Self::Uri(uri) => Media::Uri(uri),
            Self::LaunchLine(line) => Media::LaunchLine(line),
            Self::ImageSequence {
                frames,
                frames_per_second,
                sound,
            } => Media::ImageSequence(ImageSequence {
                frames,
                frames_per_second: *frames_per_second,
                sound: sound.as_deref(),
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaylistEntry {
    pub id: EntryId,
    pub media: EntryMedia,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaylistError {
    NoSuchIndex(usize),
    NoNextEntry,
    NoPreviousEntry,
}

impl fmt::Display for PlaylistError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSuchIndex(index) => write!(f, "the playlist has no index {index}"),
            Self::NoNextEntry => f.write_str("no entry follows in the playlist"),
            Self::NoPreviousEntry => f.write_str("no entry comes before in the playlist"),
        }
    }
}

impl std::error::Error for PlaylistError {}

#[derive(Debug, Default)]
pub(crate) struct Playlist {
    entries: Vec<PlaylistEntry>,
    position: Option<usize>,
    last_id: u64,
    loops: bool,
    ahead: Option<OpenedAhead>,
    // entries after the current one whose graph could not be built, in playing order
    failed_ahead: Vec<(EntryId, String)>,
    // an entry whose run failed while it was opened ahead, opened again at its turn
    retry_at_turn: Option<EntryId>,
    // since the last entry that played to its end
    failures: usize,
}

#[derive(Debug)]
struct OpenedAhead {
    run: PreparedRun,
    settings_generation: u64,
    clock_started: bool,
}

impl Playlist {
    fn new_entry(&mut self, media: Media<'_>) -> PlaylistEntry {
        self.last_id += 1;
        PlaylistEntry {
            id: EntryId(self.last_id),
            media: media.into(),
        }
    }

    fn index_after(&self, index: usize) -> Option<usize> {
        if index + 1 < self.entries.len() {
            Some(index + 1)
        } else {
            self.loops.then_some(0)
        }
    }

    // the indices playback goes on with, each once, at most as many as failures leave
    fn following(&self, first: Option<usize>) -> Vec<usize> {
        std::iter::successors(first, |&index| self.index_after(index))
            .take(self.entries.len().saturating_sub(self.failures))
            .collect()
    }

    fn next_index(&self) -> Option<usize> {
        self.position
            .and_then(|position| self.index_after(position))
    }

    fn next_to_open(&self) -> Option<&PlaylistEntry> {
        self.following(self.next_index())
            .into_iter()
            .map(|index| &self.entries[index])
            .find(|entry| {
                !self
                    .failed_ahead
                    .iter()
                    .any(|(failed, _)| *failed == entry.id)
            })
    }

    fn index_of(&self, id: EntryId) -> Option<usize> {
        self.entries.iter().position(|entry| entry.id == id)
    }
}

#[derive(Debug, Default, Clone)]
struct RunEnd {
    is_near: bool,
    at: Option<Instant>,
    // set once the run has exited
    reached: Option<EndFile>,
}

#[derive(Debug)]
pub(crate) struct RunStatus {
    pub(crate) entry: EntryId,
    end: Mutex<RunEnd>,
    end_reported: Mutex<bool>,
    wake: Sender<Wake>,
}

impl RunStatus {
    pub(crate) fn new(entry: EntryId, wake: Sender<Wake>) -> Self {
        Self {
            entry,
            end: Mutex::default(),
            end_reported: Mutex::new(false),
            wake,
        }
    }

    // true for the first caller only
    pub(crate) fn take_end_report(&self) -> bool {
        !core::mem::replace(
            &mut *self.end_reported.lock().expect("end report lock"),
            true,
        )
    }

    fn end(&self) -> RunEnd {
        self.end.lock().expect("run end lock").clone()
    }

    fn check(&self) {
        // the player is dropped before its last run reports
        let _ = self.wake.send(Wake::Check);
    }

    pub(crate) fn expect_end(&self, at: Option<Instant>) {
        let mut end = self.end.lock().expect("run end lock");
        let moved = match (end.at, at) {
            (Some(last), Some(at)) => last.max(at).duration_since(last.min(at)) > END_JITTER,
            (last, at) => last.is_some() != at.is_some(),
        };
        if moved {
            end.at = at;
            end.is_near |= at.is_some();
            drop(end);
            self.check();
        }
    }

    pub(crate) fn expect_remaining(&self, remaining: Option<Duration>) {
        let mut end = self.end.lock().expect("run end lock");
        // a file that declares no duration can end at any time
        if !end.is_near && remaining.is_none_or(|remaining| remaining <= OPEN_AHEAD) {
            end.is_near = true;
            drop(end);
            self.check();
        }
    }

    pub(crate) fn ended(&self, reached: EndFile) {
        self.end.lock().expect("run end lock").reached = Some(reached);
        self.check();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wake {
    Check,
    Quit,
}

#[derive(Debug)]
pub(crate) struct PlaylistWorker(JoinHandle<()>);

impl PlaylistWorker {
    pub(crate) fn spawn(core: Arc<PlayerCore>, wakes: Receiver<Wake>) -> Self {
        let run = move || {
            let mut next_check: Option<Instant> = None;
            loop {
                let wake = match next_check {
                    Some(at) => wakes.recv_timeout(at.saturating_duration_since(Instant::now())),
                    None => wakes.recv().map_err(|_| RecvTimeoutError::Disconnected),
                };
                match wake {
                    Ok(Wake::Check) | Err(RecvTimeoutError::Timeout) => {}
                    Ok(Wake::Quit) | Err(RecvTimeoutError::Disconnected) => return,
                }
                next_check = core.follow_playlist();
            }
        };
        let thread = std::thread::Builder::new()
            .name("g2g-playlist".into())
            .spawn(run)
            .expect("spawn the playlist thread");
        Self(thread)
    }

    pub(crate) fn join(self) {
        self.0.join().expect("the playlist thread does not panic");
    }
}

enum Step {
    Wait(Option<Instant>),
    OpenAhead(PlaylistEntry),
}

impl PlayerCore {
    pub(crate) fn wake_playlist(&self, wake: Wake) {
        self.wake_playlist
            .send(wake)
            .expect("the playlist thread runs until the player is dropped");
    }

    pub(crate) fn playlist(&self) -> Arc<[PlaylistEntry]> {
        self.edit_playlist(|playlist| playlist.entries.as_slice().into())
    }

    pub(crate) fn playlist_position(&self) -> Option<usize> {
        self.edit_playlist(|playlist| playlist.position)
    }

    pub(crate) fn loops_playlist(&self) -> bool {
        self.edit_playlist(|playlist| playlist.loops)
    }

    fn edit_playlist<T>(&self, edit: impl FnOnce(&mut Playlist) -> T) -> T {
        edit(&mut self.playlist.lock().expect("playlist lock"))
    }

    pub(crate) fn playlist_changed(&self) {
        let (follows, position) = self.edit_playlist(|playlist| {
            let follows = !playlist.following(playlist.next_index()).is_empty();
            (follows, playlist.position)
        });
        self.shared.entry_follows.store(follows, Ordering::SeqCst);
        self.shared
            .report(PropertyChange::Playlist(self.playlist()));
        self.shared.report(PropertyChange::PlaylistPos(position));
        self.wake_playlist(Wake::Check);
    }

    pub(crate) fn hold_single_entry(&self, media: Media<'_>) -> EntryId {
        self.edit_playlist(|playlist| {
            let entry = playlist.new_entry(media);
            let id = entry.id;
            playlist.entries = vec![entry];
            playlist.position = Some(0);
            id
        })
    }

    pub(crate) fn forget_entries(&self) {
        self.edit_playlist(|playlist| {
            playlist.entries.clear();
            playlist.position = None;
        });
    }

    pub(crate) fn clear_and_stop(&self) {
        self.stop_entries();
        self.forget_entries();
    }

    fn stop_entries(&self) {
        self.close_ahead();
        self.edit_playlist(|playlist| {
            playlist.failed_ahead.clear();
            playlist.failures = 0;
        });
        self.stop_playback();
    }

    fn close_ahead(&self) {
        let ahead = self.edit_playlist(|playlist| {
            playlist.retry_at_turn = None;
            playlist.ahead.take()
        });
        if let Some(ahead) = ahead {
            ahead.run.playback.reports.close();
            ahead.run.playback.end(PlaybackStop::Replace);
        }
    }

    // the first entry that opens, with the errors of the ones before it posted
    fn open_first(&self, candidates: &[usize]) -> Option<(PlaylistEntry, OpenedMedia)> {
        for &index in candidates {
            let entry = self.edit_playlist(|playlist| playlist.entries[index].clone());
            match self.open_media(entry.media.as_media()) {
                Ok(opened) => return Some((entry, opened)),
                Err(error) => self.post_failure(entry.id, error.to_string()),
            }
        }
        None
    }

    fn post_failure(&self, entry: EntryId, message: String) {
        self.edit_playlist(|playlist| playlist.failures += 1);
        let end = EndFile::Error(message);
        self.shared.events.push(Event::EntryStarted(entry));
        self.shared.events.push(Event::EntryEnded {
            entry,
            end: end.clone(),
        });
        self.shared.events.push(Event::EndFile(end));
    }

    // plays `index`, or the first entry after it that opens
    fn play_from(&self, index: usize) {
        self.stop_entries();
        self.play_first_of(Some(index));
        self.playlist_changed();
    }

    fn play_first_of(&self, first: Option<usize>) {
        let mut first = first;
        loop {
            let candidates = self.edit_playlist(|playlist| playlist.following(first));
            let Some((entry, opened)) = self.open_first(&candidates) else {
                self.edit_playlist(|playlist| playlist.position = None);
                return;
            };
            let position = self.edit_playlist(|playlist| {
                playlist.position = playlist.index_of(entry.id);
                playlist.position
            });
            match self.start_entry(opened, entry.id, LoadOptions::default()) {
                Ok(()) => return,
                Err(error) => self.post_failure(entry.id, error.to_string()),
            }
            first = self.edit_playlist(|playlist| {
                position.and_then(|position| playlist.index_after(position))
            });
        }
    }

    // runs on the playlist thread, returns when to look again
    fn follow_playlist(&self) -> Option<Instant> {
        loop {
            let entry = {
                let _changing = self.changing.lock().expect("playlist change lock");
                match self.next_step() {
                    Step::Wait(until) => return until,
                    Step::OpenAhead(entry) => entry,
                }
            };
            // a slow source must not hold up the player's controls
            let settings_generation = self.settings_generation.load(Ordering::SeqCst);
            let run = self
                .open_media(entry.media.as_media())
                .and_then(|opened| self.prepare_run(opened, entry.id, None, None));
            let _changing = self.changing.lock().expect("playlist change lock");
            self.keep_ahead(entry.id, run, settings_generation);
        }
    }

    fn keep_ahead(
        &self,
        entry: EntryId,
        run: Result<PreparedRun, LoadError>,
        settings_generation: u64,
    ) {
        self.close_ahead();
        self.edit_playlist(|playlist| {
            let is_next = playlist.next_to_open().is_some_and(|next| next.id == entry);
            match run {
                // dropping the run ends its thread, which still waits to be released
                _ if !is_next => {}
                Ok(run) => {
                    run.release
                        .send(())
                        .expect("new playback worker waits for start");
                    playlist.ahead = Some(OpenedAhead {
                        run,
                        settings_generation,
                        clock_started: false,
                    });
                }
                Err(error) => playlist.failed_ahead.push((entry, error.to_string())),
            }
        });
    }

    fn next_step(&self) -> Step {
        let current = {
            let playback = self.playback.lock().expect("playback lock");
            playback.as_ref().map(|playback| playback.status.clone())
        };
        let Some(current) = current else {
            self.close_ahead();
            return Step::Wait(None);
        };
        let mut end = current.end();
        if self.shared.paused.load(Ordering::SeqCst) {
            end.at = None;
            end.reached = None;
        } else if end.reached.is_some() {
            // a run can exit while the last frames it handed out still play
            let is_error = matches!(end.reached, Some(EndFile::Error(_)));
            end.at = end.at.filter(|_| !is_error).or(Some(Instant::now()));
        }
        self.close_stale_ahead(end.at);
        let follows =
            self.edit_playlist(|playlist| !playlist.following(playlist.next_index()).is_empty());
        if !follows {
            return Step::Wait(None);
        }
        let now = Instant::now();
        if end.at.is_some_and(|at| at <= now) {
            self.go_on(end.reached);
            return Step::Wait(Some(Instant::now()));
        }
        let (has_ahead, to_open) = self.edit_playlist(|playlist| {
            let entry = playlist
                .next_to_open()
                .filter(|entry| playlist.retry_at_turn != Some(entry.id))
                .cloned();
            (playlist.ahead.is_some(), entry)
        });
        if !has_ahead {
            return match to_open {
                Some(entry) if end.is_near => Step::OpenAhead(entry),
                _ => Step::Wait(end.at),
            };
        }
        let Some(at) = end.at else {
            return Step::Wait(None);
        };
        if now + CLOCK_LEAD < at {
            return Step::Wait(Some(at - CLOCK_LEAD));
        }
        self.edit_playlist(|playlist| {
            let ahead = playlist.ahead.as_mut().expect("checked above");
            let state = &ahead.run.playback.state;
            if !ahead.clock_started && state.is_prerolled() {
                let left = at.saturating_duration_since(Instant::now());
                ahead.clock_started = state.play_after(crate::nanoseconds(left));
            }
        });
        Step::Wait(Some(at))
    }

    // closes the entry opened ahead when it is no longer the one to go on with
    fn close_stale_ahead(&self, end_at: Option<Instant>) {
        let settings_generation = self.settings_generation.load(Ordering::SeqCst);
        let (is_stale, failed) = self.edit_playlist(|playlist| {
            let next = playlist.next_to_open().map(|entry| entry.id);
            let Some(ahead) = &playlist.ahead else {
                return (false, None);
            };
            let status = &ahead.run.playback.status;
            let failed = status.end().reached.is_some().then_some(status.entry);
            let is_stale = failed.is_some()
                || next != Some(status.entry)
                || ahead.settings_generation != settings_generation
                || (ahead.clock_started && end_at.is_none());
            (is_stale, failed)
        });
        if is_stale {
            self.close_ahead();
            // the current entry can hold the device this one failed to open
            self.edit_playlist(|playlist| playlist.retry_at_turn = failed);
        }
    }

    // replaces an entry that is over with the next one that plays
    fn go_on(&self, reached: Option<EndFile>) {
        let (ahead, mut failed, first) = self.edit_playlist(|playlist| {
            match reached {
                Some(EndFile::Error(_)) => playlist.failures += 1,
                _ => playlist.failures = 0,
            }
            playlist.retry_at_turn = None;
            let failed = core::mem::take(&mut playlist.failed_ahead);
            let last_tried = match failed.last() {
                Some((entry, _)) => playlist.index_of(*entry),
                None => playlist.position,
            };
            let first = last_tried.and_then(|index| playlist.index_after(index));
            (playlist.ahead.take(), failed, first)
        });
        let was_ahead = ahead.is_some();
        let next = match ahead {
            Some(ahead) => Some(ahead.run),
            None => self.open_next(first, &mut failed),
        };
        let Some(next) = next else {
            for (entry, message) in failed {
                self.post_failure(entry, message);
            }
            self.edit_playlist(|playlist| playlist.failures = playlist.entries.len());
            self.shared.entry_follows.store(false, Ordering::SeqCst);
            if !matches!(reached, Some(EndFile::Error(_))) {
                let playback = self.playback.lock().expect("playback lock");
                let state = playback.as_ref().map(|playback| playback.state.clone());
                drop(playback);
                self.shared
                    .reach_end(&state.expect("held by the playlist change lock"));
            }
            return;
        };
        let last = self.playback.lock().expect("playback lock").take();
        let last = last.expect("held by the playlist change lock");
        last.reports.close();
        self.shared.post_end(&last.status, EndFile::Eof);
        // two runs share an audio device only when it mixes them
        let last = if was_ahead {
            Some(last)
        } else {
            last.end(PlaybackStop::Replace);
            None
        };
        self.forget_playback_state();
        self.forget_file();
        for (entry, message) in failed {
            self.post_failure(entry, message);
        }
        self.edit_playlist(|playlist| {
            playlist.position = playlist.index_of(next.playback.status.entry);
        });
        self.install_entry(next, None);
        self.hold_if_paused();
        self.playlist_changed();
        if let Some(last) = last {
            if let Some(seek) = &last.seek {
                wait_for_drain(seek);
            }
            last.end(PlaybackStop::Replace);
        }
    }

    fn open_next(
        &self,
        first: Option<usize>,
        failed: &mut Vec<(EntryId, String)>,
    ) -> Option<PreparedRun> {
        let candidates: Vec<PlaylistEntry> = self.edit_playlist(|playlist| {
            let indices = playlist.following(first);
            let untried = indices.into_iter().map(|index| &playlist.entries[index]);
            untried
                .filter(|entry| !failed.iter().any(|(tried, _)| *tried == entry.id))
                .cloned()
                .collect()
        });
        candidates.into_iter().find_map(|entry| {
            let run = self
                .open_media(entry.media.as_media())
                .and_then(|opened| self.prepare_run(opened, entry.id, None, None));
            match run {
                Ok(run) => Some(run),
                Err(error) => {
                    failed.push((entry.id, error.to_string()));
                    None
                }
            }
        })
    }

    // a pause that arrives between two entries finds no playback to stop
    fn hold_if_paused(&self) {
        let playback = self.playback.lock().expect("playback lock");
        if let Some(playback) = playback.as_ref() {
            if self.shared.paused.load(Ordering::SeqCst) {
                playback.state.set_state(PipelineState::Paused);
            }
        }
    }
}

fn wait_for_drain(seek: &SeekController) {
    let drained_by = Instant::now() + DEVICE_DRAIN;
    while !seek.stream_ended() && Instant::now() < drained_by {
        std::thread::sleep(END_JITTER);
    }
}

impl Player {
    // edits the list without a change of the entry that plays
    fn change_playlist<T>(
        &self,
        change: impl FnOnce(&mut Playlist) -> Result<T, PlaylistError>,
    ) -> Result<T, PlaylistError> {
        let _changing = self.changing.lock().expect("playlist change lock");
        let changed = self.edit_playlist(|playlist| {
            // an entry that failed gets another try
            playlist.failures = 0;
            playlist.failed_ahead.clear();
            change(playlist)
        })?;
        self.playlist_changed();
        Ok(changed)
    }

    // adds to the end without starting playback, as mpv's loadfile append does
    pub fn playlist_append(&self, media: Media<'_>) -> EntryId {
        self.change_playlist(|playlist| {
            let entry = playlist.new_entry(media);
            let id = entry.id;
            playlist.entries.push(entry);
            Ok(id)
        })
        .expect("appending needs no index")
    }

    pub fn playlist_insert(
        &self,
        index: usize,
        media: Media<'_>,
    ) -> Result<EntryId, PlaylistError> {
        self.change_playlist(|playlist| {
            if index > playlist.entries.len() {
                return Err(PlaylistError::NoSuchIndex(index));
            }
            let entry = playlist.new_entry(media);
            let id = entry.id;
            playlist.entries.insert(index, entry);
            if let Some(position) = &mut playlist.position {
                *position += usize::from(index <= *position);
            }
            Ok(id)
        })
    }

    // removing the entry that plays goes on with the one after it, as in mpv
    pub fn playlist_remove(&self, index: usize) -> Result<(), PlaylistError> {
        let _changing = self.changing.lock().expect("playlist change lock");
        let was_playing = self.edit_playlist(|playlist| {
            if index >= playlist.entries.len() {
                return Err(PlaylistError::NoSuchIndex(index));
            }
            playlist.entries.remove(index);
            playlist.failures = 0;
            playlist.failed_ahead.clear();
            let was_playing = playlist.position == Some(index);
            if let Some(position) = &mut playlist.position {
                *position -= usize::from(index < *position);
            }
            Ok(was_playing)
        })?;
        if was_playing {
            self.stop_entries();
            let after = self.edit_playlist(|playlist| {
                playlist.position = None;
                match index < playlist.entries.len() {
                    true => Some(index),
                    false => (playlist.loops && !playlist.entries.is_empty()).then_some(0),
                }
            });
            self.play_first_of(after);
        }
        self.playlist_changed();
        Ok(())
    }

    // removes every entry but the one that plays, as mpv's playlist-clear does
    pub fn playlist_clear(&self) {
        self.change_playlist(|playlist| {
            let playing = playlist
                .position
                .map(|position| playlist.entries.swap_remove(position));
            playlist.entries = playing.into_iter().collect();
            playlist.position = playlist.position.map(|_| 0);
            Ok(())
        })
        .expect("clearing needs no index");
    }

    // `to` is the entry's index after the move
    pub fn playlist_move(&self, from: usize, to: usize) -> Result<(), PlaylistError> {
        self.change_playlist(|playlist| {
            let count = playlist.entries.len();
            if let Some(missing) = [from, to].into_iter().find(|&index| index >= count) {
                return Err(PlaylistError::NoSuchIndex(missing));
            }
            let playing = playlist
                .position
                .map(|position| playlist.entries[position].id);
            let entry = playlist.entries.remove(from);
            playlist.entries.insert(to, entry);
            playlist.position = playing.and_then(|id| playlist.index_of(id));
            Ok(())
        })
    }

    // an entry that does not open posts its error, and the one after it is played
    pub fn playlist_jump(&self, index: usize) -> Result<(), PlaylistError> {
        let _changing = self.changing.lock().expect("playlist change lock");
        if index >= self.edit_playlist(|playlist| playlist.entries.len()) {
            return Err(PlaylistError::NoSuchIndex(index));
        }
        self.play_from(index);
        Ok(())
    }

    pub fn playlist_next(&self) -> Result<(), PlaylistError> {
        let _changing = self.changing.lock().expect("playlist change lock");
        let next = self
            .edit_playlist(|playlist| playlist.next_index())
            .ok_or(PlaylistError::NoNextEntry)?;
        self.play_from(next);
        Ok(())
    }

    pub fn playlist_previous(&self) -> Result<(), PlaylistError> {
        let _changing = self.changing.lock().expect("playlist change lock");
        let previous = self
            .edit_playlist(|playlist| match playlist.position? {
                0 => playlist.loops.then(|| playlist.entries.len() - 1),
                position => Some(position - 1),
            })
            .ok_or(PlaylistError::NoPreviousEntry)?;
        self.play_from(previous);
        Ok(())
    }

    pub fn set_loop_playlist(&self, loops: bool) {
        self.change_playlist(|playlist| {
            playlist.loops = loops;
            Ok(())
        })
        .expect("looping needs no index");
        self.shared.report(PropertyChange::LoopPlaylist(loops));
    }
}
