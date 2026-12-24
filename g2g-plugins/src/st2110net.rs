// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! The UDP side the ST 2110 elements share: where a sink sends its RTP, the
//! ST 2110-21 paced output of the two video sinks, and the address a source
//! binds.

use alloc::string::String;
use alloc::vec::Vec;

use std::net::UdpSocket;

use g2g_core::caps::framerate_q16_period_ns;
use g2g_core::{
    Caps, ClockSync, FrameTiming, G2gError, PropError, PropKind, PropValue, PropertySpec, Rate,
    Segment,
};

use crate::filesink::io_err;
use crate::mux::FirstSegmentTimeline;
use crate::st2110pacing::{PacedSender, Pacer, PacingProfile};
use crate::st2110sdp::{St2110Essence, St2110Sdp};

pub(crate) const HOST_PROPERTY: PropertySpec =
    PropertySpec::new("host", PropKind::Str, "Destination host / multicast group")
        .with_default("127.0.0.1");
pub(crate) const SSRC_PROPERTY: PropertySpec =
    PropertySpec::new("ssrc", PropKind::Uint, "RTP SSRC");
pub(crate) const MAX_PACKET_PROPERTY: PropertySpec = PropertySpec::new(
    "max-packet",
    PropKind::Uint,
    "Max RTP packet size in octets",
)
.with_default("1460");
pub(crate) const PACING_PROPERTY: PropertySpec = PropertySpec::new(
    "pacing",
    PropKind::Str,
    "ST 2110-21 sender pacing: off / linear / gapped",
)
.with_default("off");

pub(crate) const fn port_property(default: &'static str) -> PropertySpec {
    PropertySpec::new("port", PropKind::Uint, "Destination UDP port").with_default(default)
}

pub(crate) const fn payload_type_property(default: &'static str) -> PropertySpec {
    PropertySpec::new("payload-type", PropKind::Uint, "Dynamic RTP payload type")
        .with_default(default)
}

fn port_value(value: &PropValue) -> Result<u16, PropError> {
    u16::try_from(value.as_uint().ok_or(PropError::Type)?).map_err(|_| PropError::Value)
}

// places a sink's frames on the PTP timeline, from 0 without an elected clock
#[derive(Debug, Default)]
pub(crate) struct SamplingInstants {
    pub(crate) clock_sync: Option<ClockSync>,
    timeline: FirstSegmentTimeline,
}

impl SamplingInstants {
    pub(crate) fn note_segment(&mut self, segment: Segment) {
        self.timeline.note_segment(segment);
    }

    pub(crate) fn tai_ns(&mut self, mut timing: FrameTiming) -> u64 {
        self.timeline.move_to_first_segment(&mut timing);
        let base = self.clock_sync.as_ref().map_or(0, ClockSync::base_time);
        base.saturating_add(timing.pts_ns)
    }
}

/// Where a sink sends its RTP stream, and how the stream is identified.
#[derive(Debug)]
pub(crate) struct RtpDestination {
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) payload_type: u8,
    pub(crate) ssrc: u32,
}

impl RtpDestination {
    pub(crate) fn new(port: u16, payload_type: u8, ssrc: u32) -> Self {
        Self {
            host: String::from("127.0.0.1"),
            port,
            payload_type,
            ssrc,
        }
    }

    pub(crate) fn connect(&self) -> Result<UdpSocket, G2gError> {
        let socket = UdpSocket::bind(("0.0.0.0", 0)).map_err(io_err)?;
        socket
            .connect((self.host.as_str(), self.port))
            .map_err(io_err)?;
        Ok(socket)
    }

    pub(crate) fn sdp(&self, essence: St2110Essence) -> St2110Sdp {
        St2110Sdp {
            essence,
            payload_type: self.payload_type,
            address: self.host.clone(),
            port: self.port,
            ptp: None,
        }
    }

    pub(crate) fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        let number = || value.as_uint().ok_or(PropError::Type);
        match name {
            "host" => self.host = value.as_str().ok_or(PropError::Type)?.into(),
            "port" => self.port = port_value(value)?,
            "payload-type" => self.payload_type = (number()? as u8) & 0x7f,
            "ssrc" => self.ssrc = number()? as u32,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "host" => PropValue::Str(self.host.clone()),
            "port" => PropValue::Uint(u64::from(self.port)),
            "payload-type" => PropValue::Uint(u64::from(self.payload_type)),
            "ssrc" => PropValue::Uint(u64::from(self.ssrc)),
            _ => return None,
        })
    }
}

/// The output of a video sink: a frame's packets, spread over the frame period
/// when `pacing` is on.
#[derive(Debug)]
pub(crate) struct PacedRtpOutput {
    pub(crate) destination: RtpDestination,
    pub(crate) max_packet: usize,
    /// ST 2110-21 sender pacing profile (None = burst all packets, the default).
    pub(crate) pacing: Option<PacingProfile>,
    /// From the negotiated framerate, 0 when it is not fixed.
    pub(crate) frame_period_ns: u64,
    sender: Option<PacedSender>,
}

impl PacedRtpOutput {
    pub(crate) fn new(destination: RtpDestination) -> Self {
        Self {
            destination,
            max_packet: 1460,
            pacing: None,
            frame_period_ns: 0,
            sender: None,
        }
    }

    pub(crate) fn set_frame_period(&mut self, caps: &Caps) {
        self.frame_period_ns = match caps.framerate() {
            Rate::Fixed(q16) => framerate_q16_period_ns(q16).unwrap_or(0),
            _ => 0,
        };
    }

    pub(crate) fn connect(&mut self) -> Result<(), G2gError> {
        self.sender = Some(PacedSender::spawn(self.destination.connect()?).map_err(io_err)?);
        Ok(())
    }

    pub(crate) async fn send(&self, packets: Vec<Vec<u8>>) -> Result<(), G2gError> {
        let sender = self.sender.as_ref().ok_or(G2gError::NotConfigured)?;
        // ST 2110-21 pacing, a burst when it is off or the period unknown
        let pacer = self
            .pacing
            .filter(|_| self.frame_period_ns > 0)
            .map(|profile| Pacer::new(profile, packets.len(), self.frame_period_ns));
        sender.send(packets, pacer).await.map_err(io_err)
    }

    pub(crate) fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        match name {
            "max-packet" => self.max_packet = value.as_uint().ok_or(PropError::Type)? as usize,
            "pacing" => {
                self.pacing = match value.as_str().ok_or(PropError::Type)? {
                    "off" => None,
                    "linear" => Some(PacingProfile::Linear),
                    "gapped" => Some(PacingProfile::Gapped),
                    _ => return Err(PropError::Value),
                }
            }
            _ => return self.destination.set_property(name, value),
        }
        Ok(())
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "max-packet" => Some(PropValue::Uint(self.max_packet as u64)),
            "pacing" => Some(PropValue::Str(
                match self.pacing {
                    None => "off",
                    Some(PacingProfile::Linear) => "linear",
                    Some(PacingProfile::Gapped) => "gapped",
                }
                .into(),
            )),
            _ => self.destination.get_property(name),
        }
    }
}

/// The local address a source binds, and its socket once bound.
#[derive(Debug)]
pub(crate) struct RtpBinding {
    pub(crate) address: String,
    pub(crate) port: u16,
    socket: Option<UdpSocket>,
}

impl RtpBinding {
    pub(crate) fn new(port: u16) -> Self {
        Self {
            address: String::from("0.0.0.0"),
            port,
            socket: None,
        }
    }

    pub(crate) fn bind(&mut self) -> Result<(), G2gError> {
        let socket = UdpSocket::bind((self.address.as_str(), self.port)).map_err(io_err)?;
        self.socket = Some(socket);
        Ok(())
    }

    #[cfg(unix)]
    pub(crate) fn unbind(&mut self) {
        self.socket = None;
    }

    /// A second handle to the bound socket, for the receive thread.
    pub(crate) fn socket(&self) -> Result<UdpSocket, G2gError> {
        let socket = self.socket.as_ref().ok_or(G2gError::NotConfigured)?;
        socket.try_clone().map_err(io_err)
    }

    pub(crate) fn local_port(&self) -> Option<u16> {
        self.socket
            .as_ref()
            .and_then(|s| s.local_addr().ok())
            .map(|a| a.port())
    }

    pub(crate) fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        match name {
            "address" => self.address = value.as_str().ok_or(PropError::Type)?.into(),
            "port" => self.port = port_value(value)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "address" => Some(PropValue::Str(self.address.clone())),
            "port" => Some(PropValue::Uint(u64::from(self.port))),
            _ => None,
        }
    }
}
