// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::String;
use alloc::vec::Vec;

use crate::atsctime::{StationTime, TimeZone};
use crate::mpegts::{mpeg_crc32, PSI_CRC_LEN, PSI_CURRENT_NEXT_RESERVED, PSI_SECTION_HEADER_LEN};

pub(crate) const PID_PSIP: u16 = 0x1FFB;
const TABLE_ID_MASTER_GUIDE: u8 = 0xC7;
const TABLE_ID_TERRESTRIAL_CHANNELS: u8 = 0xC8;
const TABLE_ID_SYSTEM_TIME: u8 = 0xCD;
const TABLE_TYPE_TERRESTRIAL_CHANNELS: u16 = 0;
const DESC_TAG_SERVICE_LOCATION: u8 = 0xA1;
const MODULATION_8VSB: u8 = 0x04;
const SERVICE_TYPE_TELEVISION: u8 = 0x02;
const SERVICE_TYPE_AUDIO: u8 = 0x03;
const MAX_SECTION_BYTES: usize = 1024;
// UTF-16 code units
pub(crate) const MAX_SHORT_NAME_UNITS: usize = 7;
pub(crate) const MAX_MAJOR_CHANNEL: u16 = 99;
pub(crate) const MAX_MINOR_CHANNEL: u16 = 999;

// IERS Bulletin C 72: 37 seconds from 2017 until further notice
pub(crate) const TAI_MINUS_UTC_SECONDS: i16 = 37;
const TAI_MINUS_GPS_SECONDS: i16 = 19;
const GPS_MINUS_UTC_SECONDS: u8 = (TAI_MINUS_UTC_SECONDS - TAI_MINUS_GPS_SECONDS) as u8;
// 1980-01-06T00:00:00Z
const GPS_EPOCH_UNIX_SECONDS: u64 = 315_964_800;

#[derive(Debug, Clone)]
pub(crate) struct AtscSettings {
    // of the first program, each later program gets the next minor number
    pub(crate) major_channel: u16,
    pub(crate) minor_channel: u16,
    // of a program without a service name in its tags
    pub(crate) short_name: String,
    pub(crate) time_zone: TimeZone,
}

impl Default for AtscSettings {
    fn default() -> Self {
        Self {
            major_channel: 1,
            minor_channel: 1,
            short_name: String::from("g2g"),
            time_zone: TimeZone::default(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct ChannelElement {
    pub(crate) stream_type: u8,
    pub(crate) pid: u16,
    pub(crate) language: Option<[u8; 3]>,
}

#[derive(Debug)]
pub(crate) struct VirtualChannel<'a> {
    pub(crate) name: &'a str,
    pub(crate) major: u16,
    pub(crate) minor: u16,
    pub(crate) program_number: u16,
    pub(crate) pcr_pid: u16,
    pub(crate) has_video: bool,
    pub(crate) elements: Vec<ChannelElement>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TableIdentity {
    pub(crate) transport_stream_id: u16,
    pub(crate) version: u8,
}

// `None` when the channels exceed one section
pub(crate) fn channel_tables(
    channels: &[VirtualChannel<'_>],
    identity: TableIdentity,
) -> Option<[Vec<u8>; 2]> {
    let mut body = alloc::vec![0, u8::try_from(channels.len()).ok()?];
    for (index, channel) in channels.iter().enumerate() {
        let mut units = channel.name.encode_utf16();
        for _ in 0..MAX_SHORT_NAME_UNITS {
            body.extend_from_slice(&units.next().unwrap_or(0).to_be_bytes());
        }
        let numbers = 0xF0_0000 | u32::from(channel.major) << 10 | u32::from(channel.minor);
        body.extend_from_slice(&numbers.to_be_bytes()[1..]);
        body.push(MODULATION_8VSB);
        // A/65 deprecates carrier_frequency and sets it to 0
        body.extend_from_slice(&[0; 4]);
        body.extend_from_slice(&identity.transport_stream_id.to_be_bytes());
        body.extend_from_slice(&channel.program_number.to_be_bytes());
        let service_type = if channel.has_video {
            SERVICE_TYPE_TELEVISION
        } else {
            SERVICE_TYPE_AUDIO
        };
        // no extended text, no access control, shown in the guide
        body.extend_from_slice(&(0x0DC0 | u16::from(service_type)).to_be_bytes());
        let source_id = index as u16 + 1;
        body.extend_from_slice(&source_id.to_be_bytes());
        let location = service_location_descriptor(channel)?;
        body.extend_from_slice(&(0xFC00 | location.len() as u16).to_be_bytes());
        body.extend(location);
    }
    // no additional descriptors
    body.extend_from_slice(&0xFC00u16.to_be_bytes());
    let channel_table = section(
        TABLE_ID_TERRESTRIAL_CHANNELS,
        identity.transport_stream_id,
        identity.version,
        &body,
    );
    if channel_table.len() > MAX_SECTION_BYTES {
        return None;
    }

    let mut body = alloc::vec![0, 0, 1];
    body.extend_from_slice(&TABLE_TYPE_TERRESTRIAL_CHANNELS.to_be_bytes());
    body.extend_from_slice(&(0xE000 | PID_PSIP).to_be_bytes());
    body.push(0xE0 | identity.version);
    body.extend_from_slice(&(channel_table.len() as u32).to_be_bytes());
    // no descriptors for the table, and none for the guide
    body.extend_from_slice(&[0xF0, 0, 0xF0, 0]);
    let master_guide = section(TABLE_ID_MASTER_GUIDE, 0, identity.version, &body);
    Some([master_guide, channel_table])
}

pub(crate) fn system_time_table(unix_seconds: u64, station: StationTime) -> Vec<u8> {
    let gps_seconds =
        unix_seconds.saturating_sub(GPS_EPOCH_UNIX_SECONDS) + u64::from(GPS_MINUS_UTC_SECONDS);
    let mut body = alloc::vec![0];
    body.extend_from_slice(&(gps_seconds as u32).to_be_bytes());
    body.push(GPS_MINUS_UTC_SECONDS);
    let (day_of_month, hour) = station
        .next_change
        .map_or((0, 0), |change| (change.day_of_month, change.hour));
    let status = u8::from(station.daylight_saving) << 7;
    body.extend_from_slice(&[status | 0x60 | day_of_month, hour]);
    section(TABLE_ID_SYSTEM_TIME, 0, 0, &body)
}

fn service_location_descriptor(channel: &VirtualChannel<'_>) -> Option<Vec<u8>> {
    let mut body = Vec::from((0xE000 | channel.pcr_pid).to_be_bytes());
    body.push(u8::try_from(channel.elements.len()).ok()?);
    for element in &channel.elements {
        body.push(element.stream_type);
        body.extend_from_slice(&(0xE000 | element.pid).to_be_bytes());
        body.extend_from_slice(&element.language.unwrap_or_default());
    }
    let mut descriptor = alloc::vec![DESC_TAG_SERVICE_LOCATION, u8::try_from(body.len()).ok()?];
    descriptor.extend(body);
    Some(descriptor)
}

// A/65 sets the private_indicator that MPEG's own tables leave at 0
fn section(table_id: u8, table_id_extension: u16, version: u8, body: &[u8]) -> Vec<u8> {
    const EXTENDED_HEADER_LEN: usize = 5;
    let length = EXTENDED_HEADER_LEN + body.len() + PSI_CRC_LEN;
    let mut section = Vec::with_capacity(PSI_SECTION_HEADER_LEN + length);
    section.push(table_id);
    section.extend_from_slice(&(0xF000 | length as u16).to_be_bytes());
    section.extend_from_slice(&table_id_extension.to_be_bytes());
    section.extend_from_slice(&[PSI_CURRENT_NEXT_RESERVED | version << 1, 0, 0]);
    section.extend_from_slice(body);
    let crc = mpeg_crc32(&section);
    section.extend_from_slice(&crc.to_be_bytes());
    section
}

// `None` in a build with no wall clock
#[cfg(feature = "std")]
pub(crate) fn unix_seconds() -> Option<u64> {
    use g2g_core::PipelineClock;
    Some(crate::clock::UnixEpochClock.now_ns() / 1_000_000_000)
}

#[cfg(not(feature = "std"))]
pub(crate) fn unix_seconds() -> Option<u64> {
    None
}
