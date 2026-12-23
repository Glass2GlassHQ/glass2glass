// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::ops::Range;

use g2g_core::{Caps, Dim, Segment};

use super::media::{frame_end_ns, Carriage, Media, Unit};
use super::run::{Event, PortEvents, SentFrame, Step};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Scenario {
    // the stream's caps sent ahead of its first frame, as a demuxer or a parser does
    AnnouncedCaps,
    // the same caps again between two frames
    RepeatedCaps,
    CapsChange,
    FlushingSeek,
    SegmentBack,
    PlayAgainAfterEos,
    Gap,
    LoweredSegment,
    // a byte source that starts its file again: a Gap, then a Flush, as `fallbacksrc` sends for `Caps::ByteStream` alone
    RestartedFile,
}

pub(crate) const SCENARIOS: [Scenario; 9] = [
    Scenario::AnnouncedCaps,
    Scenario::RepeatedCaps,
    Scenario::CapsChange,
    Scenario::FlushingSeek,
    Scenario::SegmentBack,
    Scenario::PlayAgainAfterEos,
    Scenario::Gap,
    Scenario::LoweredSegment,
    Scenario::RestartedFile,
];

// what elements that take any stream are checked with
pub(crate) const ANY_STREAM: &[&str] = &["rgba", "s16", "h264-bframes", "text", "mpegts-file"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Compare {
    Everything,
    // the bytes differ from run to run
    Timing,
}

pub(crate) const GAP_NS: u64 = 2_000_000_000;
pub(crate) const LATE_START_NS: u64 = 1_000_000_000;
pub(crate) const LOWERED_START_NS: u64 = 900_000_000;

pub(crate) fn opening() -> Step {
    Step::Segment(Segment::new())
}

pub(crate) fn starting_at(start: u64) -> Step {
    Step::Segment(Segment {
        start,
        ..Segment::new()
    })
}

fn units(units: &[Unit]) -> impl Iterator<Item = Step> + '_ {
    units.iter().cloned().map(Step::Unit)
}

pub(crate) fn later(units: &[Unit], shift_ns: u64) -> Vec<Unit> {
    units.iter().map(|unit| unit.later_by(shift_ns)).collect()
}

// the runner opens the stream with a Segment
pub(crate) fn whole(media: &Media) -> Vec<Step> {
    units(&media.units).chain([Step::Eos]).collect()
}

pub(crate) fn frames<'e>(events: impl IntoIterator<Item = &'e Event>) -> Vec<&'e SentFrame> {
    events
        .into_iter()
        .filter_map(|event| match event {
            Event::Frame(frame) => Some(frame),
            _ => None,
        })
        .collect()
}

pub(crate) fn port_frames(port: &PortEvents) -> Vec<&SentFrame> {
    frames(port.iter().flatten())
}

pub(crate) fn describe(frame: &SentFrame) -> String {
    let timing = &frame.timing;
    let ms = |ns: u64| ns as f64 / 1e6;
    let bytes = frame.bytes.as_ref().map_or(0, Vec::len);
    let keyframe = if timing.keyframe { " key" } else { "" };
    format!(
        "{:.3} ms for {:.3} ms, {bytes} bytes{keyframe}",
        ms(timing.pts_ns),
        ms(timing.duration_ns)
    )
}

pub(crate) fn same_frames(
    part: &str,
    expected: &[&SentFrame],
    actual: &[&SentFrame],
    compare: Compare,
) -> Result<(), String> {
    let same = |expected: &SentFrame, actual: &SentFrame| {
        let (e, a) = (&expected.timing, &actual.timing);
        e.pts_ns == a.pts_ns
            && e.dts() == a.dts()
            && e.duration_ns == a.duration_ns
            && e.keyframe == a.keyframe
            && (compare == Compare::Timing || expected.bytes == actual.bytes)
    };
    let differing = expected
        .iter()
        .zip(actual)
        .position(|(expected, actual)| !same(expected, actual));
    if let Some(index) = differing {
        let (wanted, sent) = (expected[index], actual[index]);
        let differing_byte = wanted
            .bytes
            .iter()
            .flatten()
            .zip(sent.bytes.iter().flatten())
            .position(|(wanted, sent)| wanted != sent)
            .map_or(String::new(), |offset| {
                format!(" differing at byte {offset}")
            });
        let differing_count = expected
            .iter()
            .zip(actual)
            .filter(|(expected, actual)| !same(expected, actual))
            .count();
        return Err(format!(
            "{part}: {differing_count} frames differ, frame {index} of {} is [{}], expected [{}] of {}{differing_byte}",
            actual.len(),
            describe(sent),
            describe(wanted),
            expected.len()
        ));
    }
    if expected.len() != actual.len() {
        return Err(format!(
            "{part}: {} frames, expected {}",
            actual.len(),
            expected.len()
        ));
    }
    Ok(())
}

pub(crate) fn after_last(
    port: &PortEvents,
    is_marker: impl Fn(&Event) -> bool,
) -> Option<(Vec<&Event>, Vec<&Event>)> {
    let events: Vec<&Event> = port.iter().flatten().collect();
    let marker = events.iter().rposition(|event| is_marker(event))?;
    Some((events[..marker].to_vec(), events[marker + 1..].to_vec()))
}

pub(crate) fn both_passes(
    plain: &PortEvents,
    sent: &PortEvents,
    is_marker: impl Fn(&Event) -> bool,
    marker_name: &str,
    compare: Compare,
) -> Result<(), String> {
    let (first, second) =
        after_last(sent, is_marker).ok_or_else(|| format!("no {marker_name} came out"))?;
    let plain = port_frames(plain);
    same_frames("first pass", &plain, &frames(first), compare)?;
    same_frames("second pass", &plain, &frames(second), compare)
}

// where no later unit is presented before an earlier one
pub(crate) fn gap_position(played: &[Unit]) -> Option<usize> {
    let middle = played.len() / 2;
    (middle.max(1)..played.len()).find(|&index| {
        let (before, after) = played.split_at(index);
        before
            .iter()
            .all(|unit| unit.timing.pts_ns < start_ns(after))
    })
}

pub(crate) fn start_ns(units: &[Unit]) -> u64 {
    units
        .iter()
        .map(|unit| unit.timing.pts_ns)
        .min()
        .unwrap_or(0)
}

// a stream of bytes has no timestamps
pub(crate) fn is_timed(frames: &[&SentFrame]) -> bool {
    frames
        .iter()
        .any(|frame| frame.timing.pts().is_some_and(|pts_ns| pts_ns > 0))
}

fn end_of(frames: &[&SentFrame]) -> u64 {
    frames
        .iter()
        .filter(|frame| frame.timing.pts().is_some())
        .map(|frame| frame_end_ns(&frame.timing))
        .max()
        .unwrap_or(0)
}

pub(crate) fn longest_ns(frames: &[&SentFrame]) -> u64 {
    frames
        .iter()
        .map(|frame| frame.timing.duration_ns)
        .max()
        .unwrap_or(0)
}

pub(crate) fn check_gap(
    plain: &PortEvents,
    sent: &PortEvents,
    unit_count: usize,
    unit_ns: u64,
    gap_start_ns: u64,
) -> Result<(), String> {
    let (before, after) =
        after_last(sent, |event| *event == Event::Gap).ok_or("no Gap came out")?;
    let gap_start_ms = gap_start_ns / 1_000_000;
    let gap_end_ns = gap_start_ns + GAP_NS;
    let plain = port_frames(plain);
    if !is_timed(&plain) {
        return Ok(());
    }
    let slack_ns = longest_ns(&plain) + unit_ns;
    check_end_after_gap(&plain, &port_frames(sent), slack_ns)?;
    if let Some(late) = frames(after)
        .into_iter()
        .find(|frame| frame.timing.pts_ns + slack_ns < gap_end_ns)
    {
        let from = if late.timing.pts_ns < gap_start_ns {
            "from before the Gap came out after it"
        } else {
            "after the Gap has a timestamp inside it"
        };
        return Err(format!(
            "the frame at [{}] {from}, the Gap starts at {gap_start_ms} ms",
            describe(late)
        ));
    }
    if let Some(early) = frames(before)
        .into_iter()
        .find(|frame| frame.timing.pts_ns > gap_start_ns)
    {
        return Err(format!(
            "the frame at [{}] came out ahead of the Gap at {gap_start_ms} ms",
            describe(early)
        ));
    }
    let sent = port_frames(sent);
    let shifted = |pts_ns: u64| {
        if pts_ns < gap_start_ns {
            pts_ns
        } else {
            pts_ns + GAP_NS
        }
    };
    if plain.len() == unit_count {
        let timestamps = |frames: &[&SentFrame], shift: &dyn Fn(u64) -> u64| -> Vec<u64> {
            frames
                .iter()
                .map(|frame| shift(frame.timing.pts_ns))
                .collect()
        };
        let expected = timestamps(&plain, &shifted);
        let actual = timestamps(&sent, &|pts_ns| pts_ns);
        return (expected == actual)
            .then_some(())
            .ok_or_else(|| format!("timestamps {actual:?}, expected {expected:?}"));
    }
    Ok(())
}

pub(crate) fn check_end_after_gap(
    plain: &[&SentFrame],
    sent: &[&SentFrame],
    slack_ns: u64,
) -> Result<(), String> {
    let (expected, actual) = (end_of(plain) + GAP_NS, end_of(sent));
    (expected.abs_diff(actual) <= slack_ns)
        .then_some(())
        .ok_or_else(|| {
            format!(
                "the stream ends at {} ms, expected {} ms",
                actual / 1_000_000,
                expected / 1_000_000
            )
        })
}

#[derive(Debug, Clone, PartialEq)]
enum Shape {
    Picture(Dim, Dim),
    Sound { channels: u8, sample_rate: u32 },
    Other(Caps),
}

// that of the last caps sent ahead of each frame
fn shapes_of_frames(port: &PortEvents) -> Vec<Option<Shape>> {
    let mut shape = None;
    let mut of_frames = Vec::new();
    for event in port.iter().flatten() {
        match event {
            Event::Caps(
                Caps::RawVideo { width, height, .. } | Caps::CompressedVideo { width, height, .. },
            ) => shape = Some(Shape::Picture(width.clone(), height.clone())),
            Event::Caps(Caps::Audio {
                channels,
                sample_rate,
                ..
            }) => {
                shape = Some(Shape::Sound {
                    channels: *channels,
                    sample_rate: *sample_rate,
                });
            }
            Event::Caps(other) => shape = Some(Shape::Other(other.clone())),
            Event::Frame(_) => of_frames.push(shape.clone()),
            _ => {}
        }
    }
    of_frames
}

pub(crate) fn check_caps_change(
    plain: &PortEvents,
    alone: &PortEvents,
    sent: &PortEvents,
    unit_ns: u64,
    compare: Compare,
) -> Result<(), String> {
    let expected = port_frames(plain);
    let all = port_frames(sent);
    let (first, second) = all.split_at(expected.len().min(all.len()));
    same_frames("before the change", &expected, first, compare)?;
    let expected_shapes = shapes_of_frames(plain);
    let wrong_shape = shapes_of_frames(sent)
        .into_iter()
        .zip(expected_shapes)
        .position(|(sent, expected)| sent != expected);
    if let Some(index) = wrong_shape {
        return Err(format!(
            "frame {index} of the {} before the change came out under the new caps",
            expected.len()
        ));
    }
    let alone = port_frames(alone);
    if alone.is_empty() {
        return Ok(());
    }
    if second.is_empty() {
        return Err("nothing came out after the change".into());
    }
    let start_ns = second.iter().filter_map(|frame| frame.timing.pts()).min();
    let (true, Some(actual_ns)) = (is_timed(&expected), start_ns) else {
        return Ok(());
    };
    let expected_ns = end_of(&expected);
    let slack_ns = longest_ns(&expected) + longest_ns(&alone) + unit_ns;
    (expected_ns.abs_diff(actual_ns) <= slack_ns)
        .then_some(())
        .ok_or_else(|| {
            format!(
                "the first frame after the change is at {} ms, the one before it ends at {} ms",
                actual_ns / 1_000_000,
                expected_ns / 1_000_000
            )
        })
}

pub(crate) fn check_lowered(
    undisturbed: &PortEvents,
    sent: &PortEvents,
    lowered_steps: Range<usize>,
    compare: Compare,
) -> Result<(), String> {
    let segments = |port: &PortEvents| {
        let is_segment = |event: &&Event| matches!(event, Event::Segment(_));
        port.iter().flatten().filter(is_segment).count()
    };
    if segments(sent) == segments(undisturbed) {
        return Err("no lowered Segment came out".into());
    }
    let expected = port_frames(undisturbed);
    same_frames("whole stream", &expected, &port_frames(sent), compare)?;
    let drained = frames(sent[lowered_steps].iter().flatten()).len();
    if drained > 0 {
        return Err(format!("the Segment drained {drained} frames"));
    }
    Ok(())
}

// `None` where the scenario does not apply to the stream or the element
pub(crate) async fn check(
    scenario: Scenario,
    media: &Media,
    plain: &[PortEvents],
    compare: Compare,
    run: impl AsyncFn(&Caps, &[Step]) -> Result<Vec<PortEvents>, String>,
) -> Option<Result<(), String>> {
    let applies = match scenario {
        // the caps of an elementary stream are only known to its parser
        Scenario::AnnouncedCaps | Scenario::RepeatedCaps => {
            media.carriage != Carriage::ElementaryFile
        }
        Scenario::FlushingSeek | Scenario::PlayAgainAfterEos => true,
        Scenario::RestartedFile => media.carriage == Carriage::ContainerFile,
        Scenario::CapsChange | Scenario::SegmentBack | Scenario::Gap | Scenario::LoweredSegment => {
            media.carriage == Carriage::Frames
        }
    };
    if !applies {
        return None;
    }
    let every_port = |check: &dyn Fn(usize) -> Result<(), String>| {
        (0..plain.len()).try_for_each(|port| {
            check(port).map_err(|error| match plain.len() {
                1 => error,
                _ => format!("port {port}: {error}"),
            })
        })
    };
    let outcome = async {
        match scenario {
            Scenario::AnnouncedCaps | Scenario::RepeatedCaps => {
                let mut steps = whole(media);
                let position = match scenario {
                    Scenario::AnnouncedCaps => 0,
                    _ => media.units.len() / 2,
                };
                steps.insert(position, Step::Caps(media.caps.clone()));
                let sent = run(&media.caps, &steps).await?;
                every_port(&|port| {
                    let expected = port_frames(&plain[port]);
                    same_frames(
                        "whole stream",
                        &expected,
                        &port_frames(&sent[port]),
                        compare,
                    )
                })?;
            }
            Scenario::CapsChange => {
                let Some((changed_caps, changed_units)) = &media.changed else {
                    return Ok(None);
                };
                let changed_units = later(changed_units, media.end_ns());
                let alone_steps: Vec<Step> = units(&changed_units).chain([Step::Eos]).collect();
                let Ok(alone) = run(changed_caps, &alone_steps).await else {
                    return Ok(None);
                };
                let mut steps: Vec<Step> = units(&media.units).collect();
                steps.push(Step::Caps(changed_caps.clone()));
                steps.extend(units(&changed_units));
                steps.push(Step::Eos);
                let sent = run(&media.caps, &steps).await?;
                every_port(&|port| {
                    check_caps_change(
                        &plain[port],
                        &alone[port],
                        &sent[port],
                        // an element with several outputs may send each of them one unit in turn
                        media.unit_duration_ns() * plain.len() as u64,
                        compare,
                    )
                })?;
            }
            Scenario::FlushingSeek => {
                let played = &media.units[..media.units.len() * 2 / 3];
                let mut steps: Vec<Step> = units(played).collect();
                steps.extend([Step::Flush, opening()]);
                steps.extend(whole(media));
                let sent = run(&media.caps, &steps).await?;
                every_port(&|port| {
                    let (_, after) = after_last(&sent[port], |event| *event == Event::Flush)
                        .ok_or("no Flush came out")?;
                    let expected = port_frames(&plain[port]);
                    same_frames("after the Flush", &expected, &frames(after), compare)
                })?;
            }
            Scenario::SegmentBack => {
                let mut steps: Vec<Step> = units(&media.units).collect();
                steps.push(Step::Segment(Segment {
                    base: media.end_ns(),
                    ..Segment::new()
                }));
                steps.extend(whole(media));
                let sent = run(&media.caps, &steps).await?;
                every_port(&|port| {
                    let is_second = |event: &Event| matches!(event, Event::Segment(segment) if segment.base == media.end_ns());
                    both_passes(
                        &plain[port],
                        &sent[port],
                        is_second,
                        "second Segment",
                        compare,
                    )
                })?;
            }
            Scenario::PlayAgainAfterEos => {
                let mut steps = whole(media);
                steps.extend([Step::Flush, opening()]);
                steps.extend(whole(media));
                let sent = run(&media.caps, &steps).await?;
                every_port(&|port| {
                    let is_flush = |event: &Event| *event == Event::Flush;
                    both_passes(&plain[port], &sent[port], is_flush, "Flush", compare)
                })?;
            }
            Scenario::Gap => {
                let Some(position) = gap_position(&media.units) else {
                    return Ok(None);
                };
                let (before, after) = media.units.split_at(position);
                let gap_start_ns = start_ns(after);
                let mut steps: Vec<Step> = units(before).collect();
                steps.push(Step::Gap {
                    pts_ns: gap_start_ns,
                    duration_ns: GAP_NS,
                });
                steps.extend(units(&later(after, GAP_NS)));
                steps.push(Step::Eos);
                let sent = run(&media.caps, &steps).await?;
                every_port(&|port| {
                    check_gap(
                        &plain[port],
                        &sent[port],
                        media.units.len(),
                        media.unit_duration_ns(),
                        gap_start_ns,
                    )
                })?;
            }
            Scenario::LoweredSegment => {
                let shifted = later(&media.units, LATE_START_NS);
                let mut steps = vec![starting_at(LATE_START_NS)];
                steps.extend(units(&shifted));
                steps.push(Step::Eos);
                let undisturbed = run(&media.caps, &steps).await?;
                let lowered_step = 1 + shifted.len() / 2;
                steps.insert(lowered_step, starting_at(LOWERED_START_NS));
                let sent = run(&media.caps, &steps).await?;
                every_port(&|port| {
                    check_lowered(
                        &undisturbed[port],
                        &sent[port],
                        lowered_step..lowered_step + 1,
                        compare,
                    )
                })?;
            }
            Scenario::RestartedFile => {
                let mut steps: Vec<Step> = units(&media.units).collect();
                steps.push(Step::Gap {
                    pts_ns: 0,
                    duration_ns: GAP_NS,
                });
                steps.push(Step::Flush);
                steps.extend(units(&media.units));
                steps.push(Step::Eos);
                let sent = run(&media.caps, &steps).await?;
                every_port(&|port| {
                    let is_flush = |event: &Event| *event == Event::Flush;
                    both_passes(&plain[port], &sent[port], is_flush, "Flush", compare)
                })?;
            }
        }
        Ok(Some(()))
    };
    outcome.await.transpose()
}
