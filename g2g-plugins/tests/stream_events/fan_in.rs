// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::{Caps, Segment};

use super::media::{Media, Unit};
use super::run::{Event, PortEvents, Step};
use super::scenario::{
    after_last, both_passes, check_caps_change, check_end_after_gap, check_lowered, describe,
    frames, gap_position, is_timed, later, longest_ns, opening, port_frames, same_frames, start_ns,
    starting_at, Compare, Scenario, GAP_NS, LATE_START_NS, LOWERED_START_NS,
};

pub(crate) type Script = Vec<(usize, Step)>;

type Queues = [Vec<Unit>; 2];

fn decode_time_ns(unit: &Unit) -> u64 {
    unit.timing.dts().unwrap_or(unit.timing.pts_ns)
}

// the units of both inputs in time order
fn interleaved(queues: Queues) -> Script {
    let mut units: Vec<(usize, Unit)> = queues
        .into_iter()
        .enumerate()
        .flat_map(|(pad, units)| units.into_iter().map(move |unit| (pad, unit)))
        .collect();
    units.sort_by_key(|(_, unit)| decode_time_ns(unit));
    units
        .into_iter()
        .map(|(pad, unit)| (pad, Step::Unit(unit)))
        .collect()
}

fn ends(order: [usize; 2]) -> Script {
    order.map(|pad| (pad, Step::Eos)).to_vec()
}

fn unit_queues(media: &[Media; 2]) -> Queues {
    [media[0].units.clone(), media[1].units.clone()]
}

pub(crate) fn whole(media: &[Media; 2]) -> Script {
    let mut script = interleaved(unit_queues(media));
    script.extend(ends([0, 1]));
    script
}

// `event` reaches the leading input and then one of its new units, while the other still has an old one to deliver
fn overlapped(
    script: &mut Script,
    order: [usize; 2],
    old_unit: Option<Unit>,
    event: impl Fn(usize) -> Vec<Step>,
    mut new: Queues,
) {
    let [leading, trailing] = order;
    let on = |pad: usize, steps: Vec<Step>| steps.into_iter().map(move |step| (pad, step));
    script.extend(on(leading, event(leading)));
    script.push((leading, Step::Unit(new[leading].remove(0))));
    script.extend(old_unit.map(|unit| (trailing, Step::Unit(unit))));
    script.extend(on(trailing, event(trailing)));
    script.extend(interleaved(new));
    script.extend(ends(order));
}

// a fan-in holds what one input sent until the others have caught up, so its output is in no fixed order with the Gaps
fn check_gap_on_both(
    plain: &PortEvents,
    sent: &PortEvents,
    unit_ns: u64,
    gap_starts_ns: [u64; 2],
    writes_file: bool,
) -> Result<(), String> {
    if !writes_file && !sent.iter().flatten().any(|event| *event == Event::Gap) {
        return Err("no Gap came out".into());
    }
    let (plain, sent) = (port_frames(plain), port_frames(sent));
    if !is_timed(&plain) {
        return Ok(());
    }
    let slack_ns = longest_ns(&plain) + unit_ns;
    let [first, second] = gap_starts_ns;
    let inside = first.max(second) + slack_ns..first.min(second) + GAP_NS - slack_ns;
    if let Some(frame) = sent
        .iter()
        .find(|frame| inside.contains(&frame.timing.pts_ns))
    {
        return Err(format!(
            "the frame at [{}] is inside the Gap, which starts at {} ms",
            describe(frame),
            first.max(second) / 1_000_000
        ));
    }
    check_end_after_gap(&plain, &sent, slack_ns)
}

// `None` where the scenario does not apply to the streams or the element
pub(crate) async fn check_fan_in(
    scenario: Scenario,
    // the input an event arrives on first, the other one gets it after more frames
    leading: usize,
    media: &[Media; 2],
    plain: &PortEvents,
    // a muxer that writes a file has the times of its inputs in the bytes, and sends no Segment of theirs
    writes_file: bool,
    compare: Compare,
    run: impl AsyncFn(&[Caps], Script) -> Result<PortEvents, String>,
) -> Option<Result<(), String>> {
    let trailing = 1 - leading;
    let order = [leading, trailing];
    let caps = [media[0].caps.clone(), media[1].caps.clone()];
    let end = media[0].end_ns().max(media[1].end_ns());
    let unit_ns: u64 = media.iter().map(Media::unit_duration_ns).sum();
    // every unit but the last one of the trailing input, and that one
    let nearly_all = || {
        let mut queues = unit_queues(media);
        let old_unit = queues[trailing].pop();
        (interleaved(queues), old_unit)
    };
    let outcome = async {
        match scenario {
            Scenario::CapsChange => {
                let [Some((first_caps, first)), Some((second_caps, second))] =
                    [&media[0].changed, &media[1].changed]
                else {
                    return Ok(None);
                };
                let changed_caps = [first_caps.clone(), second_caps.clone()];
                let changed = [later(first, end), later(second, end)];
                let mut alone_script = interleaved(changed.clone());
                alone_script.extend(ends(order));
                let Ok(alone) = run(&changed_caps, alone_script).await else {
                    return Ok(None);
                };
                let (mut script, old_unit) = nearly_all();
                overlapped(
                    &mut script,
                    order,
                    old_unit,
                    |pad| vec![Step::Caps(changed_caps[pad].clone())],
                    changed,
                );
                let sent = run(&caps, script).await?;
                check_caps_change(plain, &alone, &sent, unit_ns, compare)?;
            }
            Scenario::FlushingSeek => {
                let units = interleaved(unit_queues(media));
                let mut script = units[..units.len() * 2 / 3].to_vec();
                let old_unit = script
                    .iter()
                    .rposition(|(pad, _)| *pad == trailing)
                    .map(|index| script.remove(index))
                    .and_then(|(_, step)| match step {
                        Step::Unit(unit) => Some(unit),
                        _ => None,
                    });
                overlapped(
                    &mut script,
                    order,
                    old_unit,
                    |_| vec![Step::Flush, opening()],
                    unit_queues(media),
                );
                let sent = run(&caps, script).await?;
                let (_, after) =
                    after_last(&sent, |event| *event == Event::Flush).ok_or("no Flush came out")?;
                same_frames(
                    "after the Flush",
                    &port_frames(plain),
                    &frames(after),
                    compare,
                )?;
            }
            Scenario::SegmentBack if writes_file => return Ok(None),
            Scenario::SegmentBack => {
                let (mut script, old_unit) = nearly_all();
                let back = Segment {
                    base: end,
                    ..Segment::new()
                };
                overlapped(
                    &mut script,
                    order,
                    old_unit,
                    |_| vec![Step::Segment(back)],
                    unit_queues(media),
                );
                let sent = run(&caps, script).await?;
                let is_second =
                    |event: &Event| matches!(event, Event::Segment(segment) if segment.base == end);
                both_passes(plain, &sent, is_second, "second Segment", compare)?;
            }
            Scenario::Gap => {
                let positions = [0, 1].map(|pad| gap_position(&media[pad].units));
                let [Some(first), Some(second)] = positions else {
                    return Ok(None);
                };
                let positions = [first, second];
                let before = [0, 1].map(|pad| media[pad].units[..positions[pad]].to_vec());
                let after = [0, 1].map(|pad| later(&media[pad].units[positions[pad]..], GAP_NS));
                let starts = [0, 1].map(|pad| start_ns(&media[pad].units[positions[pad]..]));
                let mut script = interleaved(before);
                script.extend(order.map(|pad| {
                    let gap = Step::Gap {
                        pts_ns: starts[pad],
                        duration_ns: GAP_NS,
                    };
                    (pad, gap)
                }));
                script.extend(interleaved(after));
                script.extend(ends(order));
                let sent = run(&caps, script).await?;
                check_gap_on_both(plain, &sent, unit_ns, starts, writes_file)?;
            }
            Scenario::LoweredSegment => {
                let shifted = [0, 1].map(|pad| later(&media[pad].units, LATE_START_NS));
                let mut script: Script =
                    order.map(|pad| (pad, starting_at(LATE_START_NS))).to_vec();
                script.extend(interleaved(shifted));
                script.extend(ends(order));
                let undisturbed = run(&caps, script.clone()).await?;
                let lowered_step = script.len() / 2;
                let lowered = order.map(|pad| (pad, starting_at(LOWERED_START_NS)));
                script.splice(lowered_step..lowered_step, lowered);
                let sent = run(&caps, script).await?;
                if writes_file {
                    let expected = port_frames(&undisturbed);
                    same_frames("whole stream", &expected, &port_frames(&sent), compare)?;
                    return Ok(Some(()));
                }
                let lowered_steps = lowered_step..lowered_step + order.len();
                check_lowered(&undisturbed, &sent, lowered_steps, compare)?;
            }
            // a graph with a muxer ends at Eos, and no file of bytes goes into a fan-in
            Scenario::PlayAgainAfterEos | Scenario::RestartedFile => return Ok(None),
            Scenario::AnnouncedCaps | Scenario::RepeatedCaps => {
                let mut script = whole(media);
                let position = match scenario {
                    Scenario::AnnouncedCaps => 0,
                    _ => script.len() / 2,
                };
                let same_caps = order.map(|pad| (pad, Step::Caps(caps[pad].clone())));
                script.splice(position..position, same_caps);
                let sent = run(&caps, script).await?;
                let expected = port_frames(plain);
                same_frames("whole stream", &expected, &port_frames(&sent), compare)?;
            }
        }
        Ok(Some(()))
    };
    outcome.await.transpose()
}
