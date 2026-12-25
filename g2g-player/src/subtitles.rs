// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::path::Path;

use g2g_core::TextFormat;
use g2g_plugins::ass::AssPose;
use g2g_plugins::assrender::{AssTarget, AssTrack};
use g2g_plugins::subparse::{parse_cues, Cue};
use g2g_plugins::textoverlay::{cue_file_format, TextOverlay};

// mpv's two subtitle tracks, sid drawn at the bottom and secondary-sid at the top
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitleSlot {
    Subtitle,
    Caption,
}

const SLOTS: [SubtitleSlot; 2] = [SubtitleSlot::Subtitle, SubtitleSlot::Caption];
const TOP_LINE_PERCENT: u8 = 0;

impl SubtitleSlot {
    fn index(self) -> usize {
        match self {
            SubtitleSlot::Subtitle => 0,
            SubtitleSlot::Caption => 1,
        }
    }

    fn place(self, mut cues: Vec<Cue>) -> Vec<Cue> {
        if self == SubtitleSlot::Caption {
            for cue in cues.iter_mut().filter(|cue| cue.settings.line.is_none()) {
                cue.settings.line = Some(TOP_LINE_PERCENT);
            }
        }
        cues
    }
}

#[derive(Debug)]
enum Track {
    Cues(Box<TextOverlay>),
    Ass(Box<AssTrack>),
}

#[derive(Debug, Default)]
pub(crate) struct Subtitles {
    tracks: [Option<Track>; 2],
    hidden: [bool; 2],
    delays_ns: [i64; 2],
    // changes with every file or visibility change, so render contexts draw the cues again
    generation: u64,
}

// the cues each slot shows at one time, with the subtitle settings they were picked under
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ShowingCues {
    generation: u64,
    cues: [SlotCues; 2],
}

#[derive(Debug, Clone, PartialEq)]
enum SlotCues {
    Cues(Vec<usize>),
    Ass(Vec<(usize, AssPose)>),
}

impl SlotCues {
    fn is_empty(&self) -> bool {
        match self {
            SlotCues::Cues(cues) => cues.is_empty(),
            SlotCues::Ass(cues) => cues.is_empty(),
        }
    }
}

impl ShowingCues {
    pub(crate) fn is_empty(&self) -> bool {
        self.cues.iter().all(SlotCues::is_empty)
    }
}

impl Subtitles {
    pub(crate) fn load(&mut self, slot: SubtitleSlot, path: Option<&Path>) -> std::io::Result<()> {
        let track = match path {
            Some(path) => {
                let text = std::fs::read_to_string(path)?;
                let format = cue_file_format(&path.to_string_lossy(), &text);
                // mpv strips the styling of its secondary track too
                Some(
                    if format == TextFormat::Ssa && slot == SubtitleSlot::Subtitle {
                        Track::Ass(Box::new(AssTrack::parse(&text)))
                    } else {
                        let cues = slot.place(parse_cues(&text, format));
                        Track::Cues(Box::new(TextOverlay::new().with_cues(cues)))
                    },
                )
            }
            None => None,
        };
        self.tracks[slot.index()] = track;
        self.generation += 1;
        Ok(())
    }

    pub(crate) fn drop_files(&mut self) {
        self.tracks = Default::default();
        self.generation += 1;
    }

    pub(crate) fn set_visible(&mut self, slot: SubtitleSlot, visible: bool) {
        self.hidden[slot.index()] = !visible;
        self.generation += 1;
    }

    pub(crate) fn set_delay_ns(&mut self, slot: SubtitleSlot, delay_ns: i64) {
        self.delays_ns[slot.index()] = delay_ns;
        self.generation += 1;
    }

    fn slot_time(&self, slot: SubtitleSlot, pts_ns: u64) -> Option<u64> {
        pts_ns.checked_add_signed(self.delays_ns[slot.index()].saturating_neg())
    }

    fn shown_track(&mut self, slot: SubtitleSlot) -> Option<&mut Track> {
        if self.hidden[slot.index()] {
            return None;
        }
        self.tracks[slot.index()].as_mut()
    }

    pub(crate) fn showing_at(&mut self, pts_ns: u64) -> ShowingCues {
        let cues = SLOTS.map(|slot| {
            let time_ns = self.slot_time(slot, pts_ns);
            match self.shown_track(slot).zip(time_ns) {
                Some((Track::Cues(track), ns)) => SlotCues::Cues(track.showing_at(ns)),
                Some((Track::Ass(track), ns)) => SlotCues::Ass(track.poses_at(ns)),
                None => SlotCues::Cues(Vec::new()),
            }
        });
        ShowingCues {
            generation: self.generation,
            cues,
        }
    }

    pub(crate) fn render(&mut self, rgba: &mut [u8], target: AssTarget, pts_ns: u64) {
        for slot in SLOTS {
            let time_ns = self.slot_time(slot, pts_ns);
            match self.shown_track(slot).zip(time_ns) {
                Some((Track::Cues(track), ns)) => {
                    track.render_onto(rgba, (target.width, target.height), ns);
                }
                Some((Track::Ass(track), ns)) => track.render_onto(rgba, target, ns),
                None => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NS_PER_MS: u64 = 1_000_000;

    #[test]
    fn a_fade_is_redrawn_only_while_the_opacity_changes() {
        let script = "[Events]\n\
            Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
            Dialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,{\\fad(400,400)}text\n";
        let mut subtitles = Subtitles {
            tracks: [Some(Track::Ass(Box::new(AssTrack::parse(script)))), None],
            ..Subtitles::default()
        };
        let mut showing_at = |ms| subtitles.showing_at(ms * NS_PER_MS);
        assert_ne!(showing_at(40), showing_at(80));
        assert_eq!(showing_at(500), showing_at(540));
        assert_ne!(showing_at(1700), showing_at(1740));
        assert!(showing_at(2000).is_empty());
    }
}
