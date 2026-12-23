// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::short_type_name;
use g2g_core::memory::SystemSlice;
use g2g_core::time::{ns_to_ticks, ticks_to_ns};
use g2g_core::{G2gError, MemoryDomain, PipelinePacket, Segment};

use crate::access_unit::lowers_start;
use crate::bereader::{take_be_u16, take_be_u32};
use crate::mpegcrc::{crc32_mpeg2, PSI_SECTION_CRC_INIT};
use crate::mpegts::PES_CLOCK_HZ;

pub const TABLE_ID_SPLICE_INFO: u8 = 0xFC;
// the registration descriptor SCTE 35 puts in the PMT program_info loop
pub(crate) const CUEI_REGISTRATION: &[u8] = &[0x05, 4, b'C', b'U', b'E', b'I'];
// `section_length` is twelve bits
pub(crate) const MAX_SPLICE_INFO_SECTION_BYTES: usize = 3 + 0xFFF;

const SECTION_HEADER_LEN: usize = 3;
const CRC_LEN: usize = 4;
// protocol_version through descriptor_loop_length with an empty command, then the CRC
const MIN_SECTION_LENGTH: usize = 1 + 5 + 1 + 3 + 1 + 2 + CRC_LEN;
// the byte whose low bit is pts_adjustment's top bit, the next four hold the rest
const PTS_ADJUSTMENT_AT: usize = 4;
const PTS_ADJUSTMENT_TOP_BIT: u8 = 0x01;
const PTS_MODULUS: i128 = 1 << 33;
const SPLICE_NULL_COMMAND: u8 = 0x00;
const SPLICE_INSERT_COMMAND: u8 = 0x05;
const TIME_SIGNAL_COMMAND: u8 = 0x06;
const SEGMENTATION_DESCRIPTOR_TAG: u8 = 0x02;
// section_syntax_indicator 0, private_indicator 0, sap_type 3 (not specified)
const SAP_TYPE_UNSPECIFIED_FLAGS: u8 = 0x30;
// cw_index 0xFF, tier 0xFFF, splice_command_length 0
const UNENCRYPTED_UNTIERED_EMPTY_COMMAND: [u8; 4] = [0xFF, 0xFF, 0xF0, 0x00];

// `section` cut to its declared length with `ticks` added to its pts_adjustment, `None` unless it is a splice_info_section whose CRC checks out
pub fn shift_pts_adjustment(section: &[u8], ticks: i64) -> Option<Vec<u8>> {
    if section.first() != Some(&TABLE_ID_SPLICE_INFO) {
        return None;
    }
    let length_bytes = section.get(1..SECTION_HEADER_LEN)?;
    let section_length = usize::from(u16::from_be_bytes([
        length_bytes[0] & 0x0F,
        length_bytes[1],
    ]));
    if section_length < MIN_SECTION_LENGTH {
        return None;
    }
    let mut out = section.get(..SECTION_HEADER_LEN + section_length)?.to_vec();
    // a section followed by its own CRC sums to zero
    if crc32_mpeg2(PSI_SECTION_CRC_INIT, &out) != 0 {
        return None;
    }
    let field = &mut out[PTS_ADJUSTMENT_AT..PTS_ADJUSTMENT_AT + 5];
    let adjustment = (u64::from(field[0] & PTS_ADJUSTMENT_TOP_BIT) << 32)
        | u64::from(u32::from_be_bytes([field[1], field[2], field[3], field[4]]));
    let shifted = (i128::from(adjustment) + i128::from(ticks)).rem_euclid(PTS_MODULUS) as u64;
    field[0] = (field[0] & !PTS_ADJUSTMENT_TOP_BIT) | (shifted >> 32) as u8;
    field[1..].copy_from_slice(&(shifted as u32).to_be_bytes());
    let body_end = out.len() - CRC_LEN;
    let crc = crc32_mpeg2(PSI_SECTION_CRC_INIT, &out[..body_end]);
    out[body_end..].copy_from_slice(&crc.to_be_bytes());
    Some(out)
}

pub fn shift_splice_info(cue: &mut Frame, shift_ns: i128) -> Result<(), G2gError> {
    let ticks = i64::try_from(shift_ns)
        .map(|ns| ns.signum() * ns_to_ticks(ns.unsigned_abs(), PES_CLOCK_HZ) as i64)
        .map_err(|_| G2gError::CapsMismatch)?;
    let section = cue.domain.require_system_slice("scte35")?;
    let shifted = shift_pts_adjustment(section, ticks).ok_or(G2gError::CapsMismatch)?;
    cue.domain = MemoryDomain::System(SystemSlice::from_boxed(shifted.into_boxed_slice()));
    if let Some(pts_ns) = cue.timing.pts() {
        cue.timing.pts_ns = (i128::from(pts_ns) + shift_ns).max(0) as u64;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BreakDuration {
    pub ticks: u64,
    // the break ends by itself, with no second cue
    pub auto_return: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpliceCommand {
    Cancel {
        event_id: u32,
    },
    Splice {
        // a time_signal has none
        event_id: Option<u32>,
        // 90 kHz with pts_adjustment added, `None` for an immediate splice
        pts: Option<u64>,
        break_duration: Option<BreakDuration>,
    },
}

// 33 bits, the top one in the low bit of the first byte
fn take_33_bits(data: &[u8], at: &mut usize) -> Option<u64> {
    let top = u64::from(*data.get(*at)? & 0x01);
    *at += 1;
    Some((top << 32) | u64::from(take_be_u32(data, at)?))
}

// the outer `None` is a truncated section, the inner one a splice_time without a time
fn take_splice_time(data: &[u8], at: &mut usize) -> Option<Option<u64>> {
    const TIME_SPECIFIED: u8 = 0x80;
    if data.get(*at)? & TIME_SPECIFIED == 0 {
        *at += 1;
        return Some(None);
    }
    take_33_bits(data, at).map(Some)
}

// one time_signal can open several nested segments, each with a descriptor, and `loop_field` starts at descriptor_loop_length
fn longest_segmentation_ticks(loop_field: &[u8]) -> Option<u64> {
    let mut at = 0usize;
    let loop_length = usize::from(take_be_u16(loop_field, &mut at)?);
    let mut descriptors = loop_field.get(at..at + loop_length)?;
    let mut longest = None;
    while let [tag, length, rest @ ..] = descriptors {
        let (body, after) = rest.split_at_checked(usize::from(*length))?;
        if *tag == SEGMENTATION_DESCRIPTOR_TAG {
            longest = longest.max(segmentation_ticks(body));
        }
        descriptors = after;
    }
    longest
}

// `None` for a cancelled segment, and for one that states no duration
fn segmentation_ticks(body: &[u8]) -> Option<u64> {
    const EVENT_CANCELLED: u8 = 0x80;
    const PROGRAM_SEGMENTATION: u8 = 0x80;
    const HAS_DURATION: u8 = 0x40;
    // component_tag, then seven reserved bits and a 33-bit pts_offset
    const COMPONENT_LEN: usize = 6;

    // segmentation_event_id
    let after_event_id = body.strip_prefix(b"CUEI")?.get(4..)?;
    let [cancel, flags, rest @ ..] = after_event_id else {
        return None;
    };
    if cancel & EVENT_CANCELLED != 0 || flags & HAS_DURATION == 0 {
        return None;
    }
    let duration_at = match flags & PROGRAM_SEGMENTATION {
        0 => 1 + usize::from(*rest.first()?) * COMPONENT_LEN,
        _ => 0,
    };
    let [top, low @ ..] = rest.get(duration_at..duration_at + 5)? else {
        return None;
    };
    Some((u64::from(*top) << 32) | u64::from(take_be_u32(low, &mut 0)?))
}

// `None` for a malformed or encrypted section and for a command that splices nothing
pub fn splice_command(section: &[u8]) -> Option<SpliceCommand> {
    const ENCRYPTED_PACKET: u8 = 0x80;
    const COMMAND_TYPE_AT: usize = 13;
    const EVENT_CANCELLED: u8 = 0x80;
    const PROGRAM_SPLICE: u8 = 0x40;
    const HAS_BREAK_DURATION: u8 = 0x20;
    const IMMEDIATE: u8 = 0x10;
    const AUTO_RETURN: u8 = 0x80;

    let section = shift_pts_adjustment(section, 0)?;
    if section[PTS_ADJUSTMENT_AT] & ENCRYPTED_PACKET != 0 {
        return None;
    }
    let pts_adjustment = take_33_bits(&section, &mut { PTS_ADJUSTMENT_AT })?;
    let adjusted = |pts: u64| (pts + pts_adjustment) % PTS_MODULUS as u64;
    let command = &section[COMMAND_TYPE_AT + 1..section.len() - CRC_LEN];
    let mut at = 0usize;
    match section[COMMAND_TYPE_AT] {
        TIME_SIGNAL_COMMAND => {
            let pts = take_splice_time(command, &mut at)?;
            let duration = longest_segmentation_ticks(&command[at..]);
            Some(SpliceCommand::Splice {
                event_id: None,
                pts: pts.map(adjusted),
                break_duration: duration.map(|ticks| BreakDuration {
                    ticks,
                    auto_return: false,
                }),
            })
        }
        SPLICE_INSERT_COMMAND => {
            let event_id = take_be_u32(command, &mut at)?;
            if command.get(at)? & EVENT_CANCELLED != 0 {
                return Some(SpliceCommand::Cancel { event_id });
            }
            let flags = *command.get(at + 1)?;
            at += 2;
            let immediate = flags & IMMEDIATE != 0;
            let mut pts = None;
            if flags & PROGRAM_SPLICE != 0 {
                if !immediate {
                    pts = take_splice_time(command, &mut at)?;
                }
            } else {
                let component_count = *command.get(at)?;
                at += 1;
                for _ in 0..component_count {
                    // component_tag
                    at += 1;
                    if !immediate {
                        let component_pts = take_splice_time(command, &mut at)?;
                        pts = pts.or(component_pts);
                    }
                }
            }
            let break_duration = if flags & HAS_BREAK_DURATION != 0 {
                let auto_return = command.get(at)? & AUTO_RETURN != 0;
                Some(BreakDuration {
                    ticks: take_33_bits(command, &mut at)?,
                    auto_return,
                })
            } else {
                None
            };
            Some(SpliceCommand::Splice {
                event_id: Some(event_id),
                pts: pts.map(adjusted),
                break_duration,
            })
        }
        _ => None,
    }
}

// the 33-bit `pts` as the pipeline time nearest `reference_ns`
pub fn splice_time_ns(pts: u64, reference_ns: u64) -> u64 {
    let modulus = PTS_MODULUS as i64;
    let reference = ns_to_ticks(reference_ns, PES_CLOCK_HZ);
    let ahead = (pts as i64 - (reference % modulus as u64) as i64).rem_euclid(modulus);
    let distance = if ahead > modulus / 2 {
        ahead - modulus
    } else {
        ahead
    };
    ticks_to_ns(reference.saturating_add_signed(distance), PES_CLOCK_HZ)
}

// a splice_null section, the heartbeat a muxer sends while no cue is due
pub fn splice_null() -> Vec<u8> {
    let mut section = Vec::with_capacity(SECTION_HEADER_LEN + MIN_SECTION_LENGTH);
    section.push(TABLE_ID_SPLICE_INFO);
    section.push(SAP_TYPE_UNSPECIFIED_FLAGS);
    section.push(MIN_SECTION_LENGTH as u8);
    // protocol_version 0, unencrypted, pts_adjustment 0
    section.extend_from_slice(&[0; 6]);
    section.extend_from_slice(&UNENCRYPTED_UNTIERED_EMPTY_COMMAND);
    section.push(SPLICE_NULL_COMMAND);
    // descriptor_loop_length
    section.extend_from_slice(&[0, 0]);
    let crc = crc32_mpeg2(PSI_SECTION_CRC_INIT, &section);
    section.extend_from_slice(&crc.to_be_bytes());
    section
}

// a frame stamped by a coarser clock than the cue starts a few ticks to either side of its splice time
pub(crate) const SPLICE_TOLERANCE_NS: u64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SplicePoint {
    // `None` for a time_signal
    event_id: Option<u32>,
    at_ns: u64,
}

// the splices still ahead, soonest first
#[derive(Debug, Default)]
pub(crate) struct SplicePoints(Vec<SplicePoint>);

impl SplicePoints {
    // a later cue for the same event moves its splices
    pub(crate) fn add(
        &mut self,
        event_id: Option<u32>,
        splice_ns: u64,
        break_duration: Option<BreakDuration>,
    ) {
        if let Some(event_id) = event_id {
            self.cancel(event_id);
        }
        let break_end_ns = break_duration
            .filter(|splice_break| splice_break.auto_return)
            .map(|ended| splice_ns.saturating_add(ticks_to_ns(ended.ticks, PES_CLOCK_HZ)));
        self.0.extend(
            core::iter::once(splice_ns)
                .chain(break_end_ns)
                .map(|at_ns| SplicePoint { event_id, at_ns }),
        );
        self.0.sort_by_key(|point| point.at_ns);
    }

    pub(crate) fn cancel(&mut self, event_id: u32) {
        self.0.retain(|point| point.event_id != Some(event_id));
    }

    pub(crate) fn drop_up_to(&mut self, ns: u64) {
        self.0.retain(|point| point.at_ns > ns);
    }

    pub(crate) fn next_ns(&self) -> Option<u64> {
        self.0.first().map(|point| point.at_ns)
    }

    #[cfg(feature = "dash")]
    pub(crate) fn contains(&self, ns: u64) -> bool {
        self.0.iter().any(|point| point.at_ns == ns)
    }

    #[cfg(feature = "dash")]
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
}

// tells a video encoder which frames open at a splice or start a new timeline, from the packets arriving with them
#[derive(Debug, Default)]
pub struct SpliceKeyframes {
    points: SplicePoints,
    last_splice_ns: Option<u64>,
    segment: Option<Segment>,
    timeline_starts: bool,
}

impl SpliceKeyframes {
    // whether `packet` is a frame that has to be a keyframe: the first at or after a splice time, a Flush or a new timeline
    pub fn starts_at(&mut self, packet: &PipelinePacket) -> Result<bool, G2gError> {
        match packet {
            PipelinePacket::SpliceInfo(cue) => {
                let section = cue.domain.require_system_slice(short_type_name::<Self>())?;
                self.note_cue(section, cue.timing.pts_ns);
                Ok(false)
            }
            PipelinePacket::DataFrame(frame) => Ok(frame.timing.pts().is_some_and(|pts_ns| {
                let reached_ns = pts_ns.saturating_add(SPLICE_TOLERANCE_NS);
                let due = self.points.next_ns().is_some_and(|ns| ns <= reached_ns);
                if due {
                    self.points.drop_up_to(reached_ns);
                    self.last_splice_ns = Some(reached_ns);
                }
                due
            }) | core::mem::take(&mut self.timeline_starts)),
            PipelinePacket::Flush => {
                *self = Self {
                    timeline_starts: true,
                    ..Self::default()
                };
                Ok(false)
            }
            PipelinePacket::Segment(segment) => {
                let last = self.segment.replace(*segment);
                self.timeline_starts |= last.is_some_and(|last| !lowers_start(&last, segment));
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    fn note_cue(&mut self, section: &[u8], cue_pts_ns: u64) {
        match splice_command(section) {
            Some(SpliceCommand::Splice {
                event_id,
                pts,
                break_duration,
            }) => {
                let splice_ns = pts.map_or(cue_pts_ns, |pts| splice_time_ns(pts, cue_pts_ns));
                self.points.add(event_id, splice_ns, break_duration);
                // a cue can be repeated after its splice
                if let Some(last_splice_ns) = self.last_splice_ns {
                    self.points.drop_up_to(last_splice_ns);
                }
            }
            Some(SpliceCommand::Cancel { event_id }) => self.points.cancel(event_id),
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2g_core::FrameTiming;

    #[test]
    fn a_new_timeline_opens_on_a_keyframe() {
        const FRAME_NS: u64 = 40_000_000;
        let segment = |start, base| {
            PipelinePacket::Segment(Segment {
                start,
                base,
                ..Segment::new()
            })
        };
        let mut keyframes = SpliceKeyframes::default();
        for (event, opens) in [
            (segment(FRAME_NS, 0), false),
            // only lowers the start
            (segment(0, 0), false),
            (segment(0, FRAME_NS), true),
            (PipelinePacket::Flush, true),
        ] {
            keyframes.starts_at(&event).unwrap();
            let starts = [0, 1].map(|index| {
                let timing = FrameTiming {
                    pts_ns: index * FRAME_NS,
                    ..FrameTiming::default()
                };
                let frame = Frame::from_system_bytes(Vec::new(), timing, index);
                keyframes
                    .starts_at(&PipelinePacket::DataFrame(frame))
                    .unwrap()
            });
            assert_eq!(starts, [opens, false], "{event:?}");
        }
    }

    // splice_insert for event 1 at pts 0x1_0000_0000
    fn splice_insert(pts_adjustment: u64) -> Vec<u8> {
        let mut body = Vec::from([0x00, (pts_adjustment >> 32) as u8]);
        body.extend_from_slice(&(pts_adjustment as u32).to_be_bytes());
        // cw_index, tier 0xFFF, splice_command_length 20
        body.extend_from_slice(&[0xFF, 0xFF, 0xF0, 0x14]);
        // splice_insert: event id 1, not cancelled, out of network, program splice, a duration, immediate 0, splice_time pts 0x1_0000_0000
        body.extend_from_slice(&[0x05, 0, 0, 0, 1, 0x7F, 0xEF, 0xFF, 0x00, 0x00, 0x00, 0x00]);
        // break_duration without auto_return
        body.extend_from_slice(&[0x00, 0x01, 0x00, 0x00, 0x00]);
        // unique_program_id, avail_num, avails_expected
        body.extend_from_slice(&[0, 0, 0, 0]);
        body.extend_from_slice(&[0, 0]);
        let section_length = body.len() + CRC_LEN;
        let mut section = Vec::from([
            TABLE_ID_SPLICE_INFO,
            SAP_TYPE_UNSPECIFIED_FLAGS | (section_length >> 8) as u8,
            section_length as u8,
        ]);
        section.extend_from_slice(&body);
        let crc = crc32_mpeg2(PSI_SECTION_CRC_INIT, &section);
        section.extend_from_slice(&crc.to_be_bytes());
        section
    }

    #[test]
    fn a_shift_wraps_pts_adjustment_and_keeps_the_crc_valid() {
        let shifted = shift_pts_adjustment(&splice_insert(0x1_FFFF_FFF0), 0x20).expect("valid");
        assert_eq!(shifted, splice_insert(0x10));
        let back = shift_pts_adjustment(&shifted, -0x20).expect("valid");
        assert_eq!(back, splice_insert(0x1_FFFF_FFF0));
    }

    #[test]
    fn a_bad_crc_or_a_short_section_is_refused() {
        let mut corrupt = splice_insert(0);
        corrupt[14] ^= 0x01;
        assert!(shift_pts_adjustment(&corrupt, 0).is_none());
        let whole = splice_insert(0);
        assert!(shift_pts_adjustment(&whole[..whole.len() - 1], 0).is_none());
    }

    #[test]
    fn a_splice_insert_command_gives_its_adjusted_time() {
        assert_eq!(
            splice_command(&splice_insert(0x20)),
            Some(SpliceCommand::Splice {
                event_id: Some(1),
                pts: Some(0x1_0000_0020),
                break_duration: Some(BreakDuration {
                    ticks: 0x0100_0000,
                    auto_return: false,
                }),
            })
        );
        assert_eq!(splice_command(&splice_null()), None);
    }

    #[test]
    fn a_splice_time_lands_beside_its_cue_across_the_33_bit_wrap() {
        const WRAP: u64 = 1 << 33;
        let before_wrap_ns = ticks_to_ns(WRAP - 90_000, 90_000);
        assert_eq!(
            splice_time_ns(90_000, before_wrap_ns),
            ticks_to_ns(WRAP + 90_000, 90_000)
        );
        let after_wrap_ns = ticks_to_ns(WRAP + 90_000, 90_000);
        assert_eq!(
            splice_time_ns(WRAP - 90_000, after_wrap_ns),
            ticks_to_ns(WRAP - 90_000, 90_000)
        );
    }

    #[test]
    fn splice_null_is_a_valid_section() {
        let null = splice_null();
        assert_eq!(shift_pts_adjustment(&null, 0), Some(null.clone()));
        assert_eq!(null[13], SPLICE_NULL_COMMAND);
    }
}
