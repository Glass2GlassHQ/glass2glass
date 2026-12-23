// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;

#[derive(Debug, Clone, Copy)]
pub(crate) enum On {
    // every stream the element was checked with
    Every,
    Only(&'static [&'static str]),
}

// why an element fails a scenario
#[derive(Debug, Clone, Copy)]
pub(crate) enum Reason {
    // a bug
    NewBug,
    Deliberate(Difference),
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Difference {
    // the output is one file, which the second pass is added to
    WritesOneFile,
    // the output is made from the whole stream, at Eos
    WaitsForEos,
    RefusesNewCaps,
    // a filter's memory, a counter or a turn that a new position does not reset
    KeepsHistory,
    FillsTheGap,
    // the delay of a picture is only known once the next one arrives
    WaitsForNextPicture,
    // the timestamps count the samples sent
    CountsTimestamps,
    // the first output after a Gap has the timestamp of the first input, not the next multiple of the output's duration
    RestartsAfterTheGap,
    // the timestamps include the coding delay, which the element's Segment skips
    IncludesCodingDelay,
    // events are in the bytes
    WritesEvents,
    RandomSizes,
    // the caption on screen at a Flush or a loop is erased first, so the new ones come later
    ErasesOldCaption,
    // a parser sends the last whole frame it holds at the Segment, and the same frames in all
    SendsHeldFrameEarly,
    // the timestamps go on after a restart, so there is no Flush to send
    ContinuesTimeline,
    // a mixer makes the timeline of its output
    OwnTimeline,
    // each input's events go out, and its frames between them
    ForwardsEveryInput,
    PlaysInputsInTurn,
    // the last output has a newer overlay picture when that arrives before the main one
    ShowsNewestOverlay,
    // a new encoder starts after the Gap, and codes the same pictures in another order
    ReordersAfterTheGap,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Known<S> {
    element: &'static str,
    scenario: S,
    on: On,
    reason: Reason,
}

pub(crate) const fn known<S>(
    element: &'static str,
    scenario: S,
    on: On,
    reason: Reason,
) -> Known<S> {
    Known {
        element,
        scenario,
        on,
        reason,
    }
}

#[derive(Debug)]
pub(crate) struct Verdicts<S> {
    // by element and scenario, what each stream gave
    checked: BTreeMap<(String, S), BTreeMap<String, Result<(), String>>>,
}

impl<S> Default for Verdicts<S> {
    fn default() -> Self {
        Self {
            checked: BTreeMap::new(),
        }
    }
}

impl<S: Copy + Ord + Debug> Verdicts<S> {
    pub(crate) fn add(
        &mut self,
        element: &str,
        scenario: S,
        stream: &str,
        outcome: Result<(), String>,
    ) {
        self.checked
            .entry((element.into(), scenario))
            .or_default()
            .insert(stream.into(), outcome);
    }

    pub(crate) fn merge(&mut self, other: Self) {
        for ((element, scenario), streams) in other.checked {
            for (stream, outcome) in streams {
                self.add(&element, scenario, &stream, outcome);
            }
        }
    }

    pub(crate) fn elements(&self) -> BTreeSet<&str> {
        self.checked.keys().map(|(name, _)| name.as_str()).collect()
    }

    // fails on a failure the table does not list, and on an entry that passes now or was not checked
    pub(crate) fn assert_only_known_failures(&self, known: &[Known<S>]) {
        let mut problems = Vec::new();
        for ((element, scenario), streams) in &self.checked {
            let entry = known
                .iter()
                .find(|entry| entry.element == element && entry.scenario == *scenario);
            for (stream, outcome) in streams {
                let is_known = entry.is_some_and(|entry| match entry.on {
                    On::Every => true,
                    On::Only(listed) => listed.contains(&stream.as_str()),
                });
                match outcome {
                    Err(error) if !is_known => {
                        problems.push(format!("{element} {scenario:?} on {stream}: {error}"));
                    }
                    Ok(()) if is_known => problems.push(format!(
                        "{element} {scenario:?} on {stream} passes now, take it out of the table{}",
                        entry.map_or(String::new(), |entry| format!(" ({:?})", entry.reason))
                    )),
                    _ => {}
                }
            }
        }
        let elements = self.elements();
        for entry in known {
            // elements of other features are not registered in this build
            if !elements.contains(entry.element) {
                continue;
            }
            let checked = self.checked.get(&(entry.element.into(), entry.scenario));
            let is_checked = checked.is_some_and(|streams| match entry.on {
                On::Every => true,
                On::Only(listed) => listed.iter().all(|stream| streams.contains_key(*stream)),
            });
            if !is_checked {
                problems.push(format!(
                    "{} {:?} is in the table and was not checked",
                    entry.element, entry.scenario
                ));
            }
        }
        assert!(
            problems.is_empty(),
            "{} differences from the table of known failures:\n{}",
            problems.len(),
            problems.join("\n")
        );
    }
}
