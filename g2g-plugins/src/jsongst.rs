// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;

use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, G2gError, HardwareError, OutputSink, PadTemplate, PadTemplates,
    PipelinePacket,
};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::filesrc::PLAIN_TEXT_CAPS;

const MAX_LINE_BYTES: usize = 64 * 1024 * 1024;

// the line format of gst's `jsongstenc`, times in nanoseconds
#[derive(Debug, Serialize, Deserialize)]
enum Line<'a> {
    Header {
        format: String,
    },
    Buffer {
        pts: Option<u64>,
        duration: Option<u64>,
        #[serde(borrow)]
        data: &'a RawValue,
    },
}

const JSON_LINES: Caps = Caps::Json { format: None };

fn refused(error: impl core::fmt::Display) -> G2gError {
    g2g_core::g2g_error!(
        g2g_core::log::Target::category("json"),
        "not a JSON value or line: {error}"
    );
    G2gError::Hardware(HardwareError::Other)
}

/// Writes each JSON buffer as a line that states its time, the `jsongstenc` analog.
#[derive(Debug, Default)]
pub struct JsonGstEnc {
    configured: bool,
    format: Option<String>,
    header_waits: bool,
    caps_sent: bool,
    sequence: u64,
}

impl JsonGstEnc {
    pub fn new() -> Self {
        Self::default()
    }

    async fn push_line(
        &mut self,
        out: &mut dyn OutputSink,
        line: &Line<'_>,
        timing: FrameTiming,
    ) -> Result<(), G2gError> {
        // JSON strings have no raw line breaks, so these are white space between tokens
        let mut text = serde_json::to_string(line)
            .map_err(refused)?
            .replace(['\n', '\r'], " ");
        text.push('\n');
        let frame = Frame::from_system_bytes(text.into_bytes(), timing, self.sequence);
        self.sequence += 1;
        out.push(PipelinePacket::DataFrame(frame)).await.map(|_| ())
    }

    async fn encode(&mut self, frame: Frame, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let bytes = frame
            .domain
            .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
        let data: &RawValue = serde_json::from_slice(bytes).map_err(refused)?;
        if !core::mem::replace(&mut self.caps_sent, true) {
            out.push(PipelinePacket::CapsChanged(JSON_LINES)).await?;
        }
        if core::mem::take(&mut self.header_waits) {
            if let Some(format) = self.format.clone() {
                let timing = FrameTiming {
                    pts_ns: frame.timing.pts_ns,
                    ..FrameTiming::default()
                };
                self.push_line(out, &Line::Header { format }, timing)
                    .await?;
            }
        }
        let line = Line::Buffer {
            pts: Some(frame.timing.pts_ns),
            duration: Some(frame.timing.duration_ns).filter(|duration| *duration != 0),
            data,
        };
        self.push_line(out, &line, frame.timing).await
    }
}

impl AsyncElement for JsonGstEnc {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        match upstream_caps {
            Caps::Json { .. } => Ok(upstream_caps.clone()),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Mapping(Vec::from([(
            CapsSet::one(JSON_LINES),
            CapsSet::one(JSON_LINES),
        )]))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let Caps::Json { format } = absolute_caps else {
            return Err(G2gError::CapsMismatch);
        };
        if self.format != *format {
            self.format.clone_from(format);
            self.header_waits = true;
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Timed JSON writer",
            "Encoder/JSON",
            "Writes each JSON buffer as one line with its timestamp and duration",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => self.encode(frame, out).await,
                PipelinePacket::CapsChanged(_) | PipelinePacket::Eos => Ok(()),
                other => out.push(other).await.map(|_| ()),
            }
        })
    }
}

impl PadTemplates for JsonGstEnc {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(JSON_LINES)),
            PadTemplate::source(CapsSet::one(JSON_LINES)),
        ])
    }
}

/// Reads the lines `jsongstenc` writes back into timed JSON buffers, the
/// `jsongstparse` analog.
#[derive(Debug, Default)]
pub struct JsonGstParse {
    configured: bool,
    unread: Vec<u8>,
    // how much of `unread` has no line break
    searched: usize,
    format: Option<String>,
    caps_sent: bool,
    position_ns: Option<u64>,
    sequence: u64,
}

impl JsonGstParse {
    pub fn new() -> Self {
        Self::default()
    }

    fn input_alternatives() -> CapsSet {
        CapsSet::from_alternatives(Vec::from([
            JSON_LINES,
            PLAIN_TEXT_CAPS,
            Caps::ByteStream {
                encoding: ByteStreamEncoding::Raw,
            },
        ]))
    }

    fn take_line(&mut self) -> Result<Option<Vec<u8>>, G2gError> {
        let line_break = self.unread[self.searched..]
            .iter()
            .position(|byte| *byte == b'\n');
        let Some(at) = line_break else {
            self.searched = self.unread.len();
            if self.searched > MAX_LINE_BYTES {
                return Err(refused("the line is too long"));
            }
            return Ok(None);
        };
        let rest = self.unread.split_off(self.searched + at + 1);
        self.searched = 0;
        Ok(Some(core::mem::replace(&mut self.unread, rest)))
    }

    async fn parse_line(&mut self, line: &[u8], out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if line.trim_ascii().is_empty() {
            return Ok(());
        }
        let (pts, duration, data) = match serde_json::from_slice(line).map_err(refused)? {
            Line::Header { format } => {
                // gst keeps the first format too
                self.format.get_or_insert(format);
                return Ok(());
            }
            Line::Buffer {
                pts,
                duration,
                data,
            } => (pts, duration, data),
        };
        if !core::mem::replace(&mut self.caps_sent, true) {
            let format = self.format.clone();
            out.push(PipelinePacket::CapsChanged(Caps::Json { format }))
                .await?;
        }
        let pts_ns = pts.or(self.position_ns).unwrap_or(0);
        let duration_ns = duration.unwrap_or(0);
        if let Some(position_ns) = self.position_ns.filter(|position| *position < pts_ns) {
            out.push(PipelinePacket::Gap {
                pts_ns: position_ns,
                duration_ns: pts_ns - position_ns,
            })
            .await?;
        }
        self.position_ns = Some(pts_ns.saturating_add(duration_ns));
        let timing = FrameTiming {
            pts_ns,
            duration_ns,
            ..FrameTiming::default()
        };
        let frame = Frame::from_system_bytes(data.get().into(), timing, self.sequence);
        self.sequence += 1;
        out.push(PipelinePacket::DataFrame(frame)).await.map(|_| ())
    }
}

impl AsyncElement for JsonGstParse {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if !Self::input_alternatives().accepts(upstream_caps) {
            return Err(G2gError::CapsMismatch);
        }
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Mapping(Vec::from([(
            Self::input_alternatives(),
            CapsSet::one(JSON_LINES),
        )]))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.intercept_caps(absolute_caps)?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Timed JSON reader",
            "Parser/JSON",
            "Reads lines of JSON with a timestamp and duration into timed JSON buffers",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let bytes = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    self.unread.extend_from_slice(bytes);
                    while let Some(line) = self.take_line()? {
                        self.parse_line(&line, out).await?;
                    }
                    Ok(())
                }
                PipelinePacket::Eos => {
                    let last = core::mem::take(&mut self.unread);
                    self.parse_line(&last, out).await
                }
                PipelinePacket::CapsChanged(_) => Ok(()),
                PipelinePacket::Flush => {
                    self.unread.clear();
                    self.searched = 0;
                    self.position_ns = None;
                    out.push(PipelinePacket::Flush).await.map(|_| ())
                }
                other => out.push(other).await.map(|_| ()),
            }
        })
    }
}

impl PadTemplates for JsonGstParse {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(Self::input_alternatives()),
            PadTemplate::source(CapsSet::one(JSON_LINES)),
        ])
    }
}
