// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::net::{IpAddr, SocketAddr};

use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::log::Target;
use g2g_core::{g2g_error, G2gError, PropError, PropKind, PropValue, PropertySpec};

use crate::atsclls::{AtscService, ChannelNumber, StationTime, MAX_SHORT_SERVICE_NAME_LEN};
use crate::routesender::RouteDestination;
use crate::udpsocket::comma_list;

// the port GPAC's routeout sends a ROUTE session to when its URL names none
pub(crate) const DEFAULT_PORT: u16 = 6000;
pub(crate) const ROUTE_PROTOCOL: &str = "route";
const DVB_MABR_PROTOCOL: &str = "dvb-mabr";
const DEFAULT_MABR_SERVICE_ID: &str = "g2g:dvb-mabr:service:1";
// the ATSC broadcast stream id of GPAC's routeout
const DEFAULT_BROADCAST_STREAM_ID: u16 = 800;
// A/331 table 6.4: linear audio and video, linear audio alone, and app-based
const MEDIA_SERVICE_CATEGORIES: core::ops::RangeInclusive<u8> = 1..=3;
const MAX_CHANNEL_NUMBER: u16 = 999;
const UTC_OFFSET_MINUTES: core::ops::RangeInclusive<i16> = -14 * 60..=14 * 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionProtocol {
    Route,
    DvbMabr,
}

impl SessionProtocol {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Route => ROUTE_PROTOCOL,
            Self::DvbMabr => DVB_MABR_PROTOCOL,
        }
    }

    pub(crate) fn from_property(value: &PropValue) -> Result<Self, PropError> {
        match value.as_str().ok_or(PropError::Type)? {
            ROUTE_PROTOCOL => Ok(Self::Route),
            DVB_MABR_PROTOCOL => Ok(Self::DvbMabr),
            _ => Err(PropError::Value),
        }
    }
}

// `dashsink`'s route-* and atsc-* properties
#[derive(Debug)]
pub(crate) struct RouteSettings {
    // empty sends no ROUTE session
    address: String,
    port: u16,
    protocol: SessionProtocol,
    pub(crate) low_latency: bool,
    multicast_ttl: u8,
    multicast_ifaces: Vec<String>,
    // `None` sends the default one
    mabr_service_id: Option<String>,
    mabr_repair_urls: Vec<String>,
    // 0 announces no service
    atsc_service_id: u16,
    atsc_service_name: String,
    atsc_broadcast_stream_id: u16,
    // empty makes one of the broadcast stream and service ids
    atsc_global_service_id: String,
    atsc_service_category: u8,
    // 0 announces no channel number
    atsc_major_channel: u16,
    atsc_minor_channel: u16,
    atsc_utc_offset_minutes: i16,
    atsc_daylight_saving: bool,
}

impl Default for RouteSettings {
    fn default() -> Self {
        Self {
            address: String::new(),
            port: DEFAULT_PORT,
            protocol: SessionProtocol::Route,
            low_latency: false,
            multicast_ttl: 1,
            multicast_ifaces: Vec::new(),
            mabr_service_id: None,
            mabr_repair_urls: Vec::new(),
            atsc_service_id: 0,
            atsc_service_name: String::from("g2g"),
            atsc_broadcast_stream_id: DEFAULT_BROADCAST_STREAM_ID,
            atsc_global_service_id: String::new(),
            atsc_service_category: *MEDIA_SERVICE_CATEGORIES.start(),
            atsc_major_channel: 0,
            atsc_minor_channel: 0,
            atsc_utc_offset_minutes: 0,
            atsc_daylight_saving: false,
        }
    }
}

fn narrow<T: TryFrom<u64>>(value: &PropValue) -> Result<T, PropError> {
    T::try_from(value.as_uint().ok_or(PropError::Type)?).map_err(|_| PropError::Value)
}

fn channel_number(value: &PropValue) -> Result<u16, PropError> {
    let number = narrow(value)?;
    if number > MAX_CHANNEL_NUMBER {
        return Err(PropError::Value);
    }
    Ok(number)
}

fn text(value: &PropValue) -> Result<&str, PropError> {
    value.as_str().ok_or(PropError::Type)
}

impl RouteSettings {
    pub(crate) fn enabled(&self) -> bool {
        !self.address.is_empty()
    }

    pub(crate) fn sends_mabr(&self) -> bool {
        self.protocol == SessionProtocol::DvbMabr
    }

    fn mabr_service_id(&self) -> &str {
        self.mabr_service_id
            .as_deref()
            .unwrap_or(DEFAULT_MABR_SERVICE_ID)
    }

    fn global_service_id(&self) -> String {
        if self.atsc_global_service_id.is_empty() {
            return alloc::format!(
                "g2g:atsc3:service:{}:{}",
                self.atsc_broadcast_stream_id,
                self.atsc_service_id
            );
        }
        self.atsc_global_service_id.clone()
    }

    fn channel(&self) -> Result<Option<ChannelNumber>, G2gError> {
        match (self.atsc_major_channel, self.atsc_minor_channel) {
            (0, 0) => Ok(None),
            (0, _) | (_, 0) => {
                g2g_error!(
                    Target::category("dashsink"),
                    "atsc-major-channel and atsc-minor-channel are two parts of one number, set both"
                );
                Err(G2gError::CapsMismatch)
            }
            (major, minor) => Ok(Some(ChannelNumber { major, minor })),
        }
    }

    pub(crate) fn destination(&self, manifest_name: &str) -> Result<RouteDestination, G2gError> {
        let address: IpAddr = self.address.parse().map_err(|_| {
            g2g_error!(
                Target::category("dashsink"),
                "route-address {:?} is not an IP address",
                self.address
            );
            G2gError::CapsMismatch
        })?;
        if self.sends_mabr() && self.atsc_service_id != 0 {
            g2g_error!(
                Target::category("dashsink"),
                "atsc-service-id announces a ROUTE session, not a dvb-mabr one"
            );
            return Err(G2gError::CapsMismatch);
        }
        let has_mabr_settings = self.mabr_service_id.is_some() || !self.mabr_repair_urls.is_empty();
        if has_mabr_settings && !self.sends_mabr() {
            g2g_error!(
                Target::category("dashsink"),
                "mabr-service-id and mabr-repair-urls are for a dvb-mabr session, route-protocol={}",
                self.protocol.name()
            );
            return Err(G2gError::CapsMismatch);
        }
        let channel = self.channel()?;
        Ok(RouteDestination {
            protocol: self.protocol,
            manifest_name: manifest_name.into(),
            chunked: self.low_latency,
            mabr_service_id: self.mabr_service_id().into(),
            mabr_repair_urls: self.mabr_repair_urls.clone(),
            session: SocketAddr::new(address, self.port),
            multicast_ttl: self.multicast_ttl,
            multicast_ifaces: self.multicast_ifaces.clone(),
            service: (self.atsc_service_id != 0).then(|| AtscService {
                id: self.atsc_service_id,
                short_name: self.atsc_service_name.clone(),
                broadcast_stream_id: self.atsc_broadcast_stream_id,
                global_id: self.global_service_id(),
                category: self.atsc_service_category,
                channel,
            }),
            station_time: StationTime {
                utc_offset_minutes: self.atsc_utc_offset_minutes,
                daylight_saving: self.atsc_daylight_saving,
            },
        })
    }

    pub(crate) fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        match name {
            "route-protocol" => self.protocol = SessionProtocol::from_property(value)?,
            "route-address" => self.address = text(value)?.into(),
            "route-port" => self.port = narrow(value)?,
            "route-low-latency" => self.low_latency = value.as_bool().ok_or(PropError::Type)?,
            "route-ttl-mc" => self.multicast_ttl = narrow(value)?,
            "route-multicast-iface" => self.multicast_ifaces = comma_list(text(value)?),
            "mabr-service-id" => {
                let id = text(value)?;
                if id.is_empty() {
                    return Err(PropError::Value);
                }
                self.mabr_service_id = Some(id.into());
            }
            "mabr-repair-urls" => self.mabr_repair_urls = comma_list(text(value)?),
            "atsc-service-id" => self.atsc_service_id = narrow(value)?,
            "atsc-service-name" => {
                let name = text(value)?;
                if name.chars().count() > MAX_SHORT_SERVICE_NAME_LEN {
                    return Err(PropError::Value);
                }
                self.atsc_service_name = name.into();
            }
            "atsc-bsid" => self.atsc_broadcast_stream_id = narrow(value)?,
            "atsc-global-service-id" => self.atsc_global_service_id = text(value)?.into(),
            "atsc-service-category" => {
                let category = narrow(value)?;
                if !MEDIA_SERVICE_CATEGORIES.contains(&category) {
                    return Err(PropError::Value);
                }
                self.atsc_service_category = category;
            }
            "atsc-major-channel" => self.atsc_major_channel = channel_number(value)?,
            "atsc-minor-channel" => self.atsc_minor_channel = channel_number(value)?,
            "atsc-utc-offset" => {
                let minutes = value.as_int().ok_or(PropError::Type)?;
                self.atsc_utc_offset_minutes = i16::try_from(minutes)
                    .ok()
                    .filter(|minutes| UTC_OFFSET_MINUTES.contains(minutes))
                    .ok_or(PropError::Value)?;
            }
            "atsc-daylight-saving" => {
                self.atsc_daylight_saving = value.as_bool().ok_or(PropError::Type)?;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "route-protocol" => PropValue::Str(self.protocol.name().into()),
            "route-address" => PropValue::Str(self.address.clone()),
            "route-port" => PropValue::Uint(u64::from(self.port)),
            "route-low-latency" => PropValue::Bool(self.low_latency),
            "route-ttl-mc" => PropValue::Uint(u64::from(self.multicast_ttl)),
            "route-multicast-iface" => PropValue::Str(self.multicast_ifaces.join(",")),
            "mabr-service-id" => PropValue::Str(self.mabr_service_id().into()),
            "mabr-repair-urls" => PropValue::Str(self.mabr_repair_urls.join(",")),
            "atsc-service-id" => PropValue::Uint(u64::from(self.atsc_service_id)),
            "atsc-service-name" => PropValue::Str(self.atsc_service_name.clone()),
            "atsc-bsid" => PropValue::Uint(u64::from(self.atsc_broadcast_stream_id)),
            "atsc-global-service-id" => PropValue::Str(self.atsc_global_service_id.clone()),
            "atsc-service-category" => PropValue::Uint(u64::from(self.atsc_service_category)),
            "atsc-major-channel" => PropValue::Uint(u64::from(self.atsc_major_channel)),
            "atsc-minor-channel" => PropValue::Uint(u64::from(self.atsc_minor_channel)),
            "atsc-utc-offset" => PropValue::Int(i64::from(self.atsc_utc_offset_minutes)),
            "atsc-daylight-saving" => PropValue::Bool(self.atsc_daylight_saving),
            _ => return None,
        })
    }
}

pub(crate) const PROTOCOL_PROPERTY: PropertySpec = PropertySpec::new(
    "route-protocol",
    PropKind::Str,
    "what the session is sent as, route: ATSC 3.0 ROUTE; dvb-mabr: DVB-MABR FLUTE with a multicast gateway configuration",
)
.with_default(ROUTE_PROTOCOL);
pub(crate) const ADDRESS_PROPERTY: PropertySpec = PropertySpec::new(
    "route-address",
    PropKind::Str,
    "also send the MPD and segments as a multicast session to this group or unicast address (empty = none)",
);
pub(crate) const PORT_PROPERTY: PropertySpec = PropertySpec::new(
    "route-port",
    PropKind::Uint,
    "UDP port of the ROUTE session",
)
.with_default("6000")
.with_range("1", "65535");
pub(crate) const LOW_LATENCY_PROPERTY: PropertySpec = PropertySpec::new(
    "route-low-latency",
    PropKind::Bool,
    "send each fragment of a segment over ROUTE as it is muxed, before the segment is complete",
)
.with_default("false");
pub(crate) const TTL_PROPERTY: PropertySpec = PropertySpec::new(
    "route-ttl-mc",
    PropKind::Uint,
    "time to live of the ROUTE session's multicast packets (0 = this host only)",
)
.with_default("1")
.with_range("0", "255");
pub(crate) const MULTICAST_IFACE_PROPERTY: PropertySpec = PropertySpec::new(
    "route-multicast-iface",
    PropKind::Str,
    "network interface the ROUTE session's multicast packets leave from (empty = the system picks)",
);
pub(crate) const MABR_SERVICE_ID_PROPERTY: PropertySpec = PropertySpec::new(
    "mabr-service-id",
    PropKind::Str,
    "URI that identifies the service in the gateway configuration of route-protocol=dvb-mabr",
)
.with_default(DEFAULT_MABR_SERVICE_ID);
pub(crate) const MABR_REPAIR_URLS_PROPERTY: PropertySpec = PropertySpec::new(
    "mabr-repair-urls",
    PropKind::Str,
    "comma-separated HTTP directories, each ending in a slash, with the files dashsink writes, for the receivers of route-protocol=dvb-mabr to fetch lost bytes from (empty = none)",
);
pub(crate) const ATSC_SERVICE_ID_PROPERTY: PropertySpec = PropertySpec::new(
    "atsc-service-id",
    PropKind::Uint,
    "announce the ROUTE session as this ATSC 3.0 service in a service list table on 224.0.23.60:4937 (0 = not announced)",
)
.with_default("0")
.with_range("0", "65535");
pub(crate) const ATSC_SERVICE_NAME_PROPERTY: PropertySpec = PropertySpec::new(
    "atsc-service-name",
    PropKind::Str,
    "short name of the announced ATSC 3.0 service, up to 7 characters",
)
.with_default("g2g");
pub(crate) const ATSC_BSID_PROPERTY: PropertySpec = PropertySpec::new(
    "atsc-bsid",
    PropKind::Uint,
    "broadcast stream id in the ATSC 3.0 service list table",
)
.with_default("800")
.with_range("0", "65535");
pub(crate) const ATSC_GLOBAL_SERVICE_ID_PROPERTY: PropertySpec = PropertySpec::new(
    "atsc-global-service-id",
    PropKind::Str,
    "globally unique URI of the announced ATSC 3.0 service (empty = g2g:atsc3:service:<atsc-bsid>:<atsc-service-id>)",
);
pub(crate) const ATSC_SERVICE_CATEGORY_PROPERTY: PropertySpec = PropertySpec::new(
    "atsc-service-category",
    PropKind::Uint,
    "category of the announced ATSC 3.0 service: 1 linear audio and video, 2 linear audio only, 3 app-based",
)
.with_default("1")
.with_range("1", "3");
pub(crate) const ATSC_MAJOR_CHANNEL_PROPERTY: PropertySpec = PropertySpec::new(
    "atsc-major-channel",
    PropKind::Uint,
    "major channel number of the announced ATSC 3.0 service, set with atsc-minor-channel (0 = none)",
)
.with_default("0")
.with_range("0", "999");
pub(crate) const ATSC_MINOR_CHANNEL_PROPERTY: PropertySpec = PropertySpec::new(
    "atsc-minor-channel",
    PropKind::Uint,
    "minor channel number of the announced ATSC 3.0 service, set with atsc-major-channel (0 = none)",
)
.with_default("0")
.with_range("0", "999");
pub(crate) const ATSC_UTC_OFFSET_PROPERTY: PropertySpec = PropertySpec::new(
    "atsc-utc-offset",
    PropKind::Int,
    "minutes the station's time zone is ahead of UTC, for the ATSC 3.0 system time table",
)
.with_default("0")
.with_range("-840", "840");
pub(crate) const ATSC_DAYLIGHT_SAVING_PROPERTY: PropertySpec = PropertySpec::new(
    "atsc-daylight-saving",
    PropKind::Bool,
    "whether daylight saving time is in effect at the station, for the ATSC 3.0 system time table",
)
.with_default("false");
