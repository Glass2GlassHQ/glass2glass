// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};

const TICKS_PER_SECOND: f64 = 90_000.0;

#[derive(Clone, Copy)]
pub(crate) struct Break {
    pub(crate) secs: f64,
    pub(crate) auto_return: bool,
}

fn crc32_mpeg2(data: &[u8]) -> u32 {
    data.iter().fold(u32::MAX, |crc, &byte| {
        (0..8).fold(crc ^ (u32::from(byte) << 24), |crc, _| {
            (crc << 1) ^ if crc >> 31 == 1 { 0x04C1_1DB7 } else { 0 }
        })
    })
}

fn with_33_bits(flags: u8, secs: f64) -> [u8; 5] {
    let ticks = (secs * TICKS_PER_SECOND).round() as u64;
    let low = (ticks as u32).to_be_bytes();
    [flags | (ticks >> 32) as u8, low[0], low[1], low[2], low[3]]
}

fn section(command_type: u8, command: &[u8], descriptors: &[u8]) -> Vec<u8> {
    // unencrypted, pts_adjustment 0, cw_index 0xFF, tier 0xFFF
    let mut body = vec![0, 0, 0, 0, 0, 0, 0xFF, 0xFF];
    body.push(0xF0 | (command.len() >> 8) as u8);
    body.push(command.len() as u8);
    body.push(command_type);
    body.extend_from_slice(command);
    body.extend_from_slice(&(descriptors.len() as u16).to_be_bytes());
    body.extend_from_slice(descriptors);
    let section_length = body.len() + 4;
    let mut section = vec![
        0xFC,
        0x30 | (section_length >> 8) as u8,
        section_length as u8,
    ];
    section.extend_from_slice(&body);
    let crc = crc32_mpeg2(&section);
    section.extend_from_slice(&crc.to_be_bytes());
    section
}

pub(crate) fn splice_insert(event_id: u32, at_secs: f64, splice_break: Option<Break>) -> Vec<u8> {
    let mut command = event_id.to_be_bytes().to_vec();
    // not cancelled, then out of network, program splice, a duration or not, not immediate
    command.push(0x7F);
    command.push(if splice_break.is_some() { 0xEF } else { 0xCF });
    command.extend_from_slice(&with_33_bits(0xFE, at_secs));
    if let Some(splice_break) = splice_break {
        let flags = if splice_break.auto_return { 0xFE } else { 0x7E };
        command.extend_from_slice(&with_33_bits(flags, splice_break.secs));
    }
    // unique_program_id, avail_num, avails_expected
    command.extend_from_slice(&[0, 1, 0, 0]);
    section(0x05, &command, &[])
}

pub(crate) fn splice_cancel(event_id: u32) -> Vec<u8> {
    let mut command = event_id.to_be_bytes().to_vec();
    command.push(0xFF);
    section(0x05, &command, &[])
}

pub(crate) fn time_signal(at_secs: f64) -> Vec<u8> {
    section(0x06, &with_33_bits(0xFE, at_secs), &[])
}

pub(crate) fn time_signal_with(at_secs: f64, descriptors: &[Vec<u8>]) -> Vec<u8> {
    section(0x06, &with_33_bits(0xFE, at_secs), &descriptors.concat())
}

// a provider placement opportunity start, with component entries when `components` is not 0
pub(crate) fn segmentation_descriptor(duration_secs: Option<f64>, components: u8) -> Vec<u8> {
    let mut body = b"CUEI".to_vec();
    // segmentation_event_id 77, not cancelled
    body.extend_from_slice(&[0, 0, 0, 77, 0x7F]);
    let program_segmentation = if components == 0 { 0x80 } else { 0 };
    let has_duration = if duration_secs.is_some() { 0x40 } else { 0 };
    body.push(program_segmentation | has_duration | 0x3F);
    if components > 0 {
        body.push(components);
        body.extend((0..components).flat_map(|tag| [tag, 0xFE, 0, 0, 0, 0]));
    }
    if let Some(duration_secs) = duration_secs {
        let ticks = (duration_secs * TICKS_PER_SECOND).round() as u64;
        body.extend_from_slice(&ticks.to_be_bytes()[3..]);
    }
    // no upid, segmentation_type_id 0x34, segment 1 of 1
    body.extend_from_slice(&[0, 0, 0x34, 1, 1]);
    let mut descriptor = vec![0x02, body.len() as u8];
    descriptor.extend_from_slice(&body);
    descriptor
}

pub(crate) fn splice_packet(section: Vec<u8>, pts_ns: u64) -> PipelinePacket {
    PipelinePacket::SpliceInfo(Frame::from_system_bytes(
        section,
        FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        },
        0,
    ))
}

// the splice_time of an adjusted time_signal or splice_insert, in 90 kHz ticks
pub(crate) fn splice_ticks(section: &[u8]) -> u64 {
    const SPLICE_INSERT: u8 = 0x05;
    let field_33_bits = |at: usize| {
        let low = u32::from_be_bytes(section[at + 1..at + 5].try_into().unwrap());
        (u64::from(section[at] & 1) << 32) | u64::from(low)
    };
    assert_eq!(crc32_mpeg2(section), 0, "the CRC covers the section");
    // a splice_insert has its event id and two flag bytes ahead of the time
    let time_at = 14 + if section[13] == SPLICE_INSERT { 6 } else { 0 };
    (field_33_bits(4) + field_33_bits(time_at)) % (1 << 33)
}

// its splice_time specifies no time
pub(crate) fn immediate_time_signal() -> Vec<u8> {
    section(0x06, &[0x7F], &[])
}
