// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use std::fs;
use std::path::Path;

use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::{
    g2g_error, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, G2gError, MultiInputElement, OutputSink, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec,
};

use crate::filesink::path_io_err;
use crate::fmp4segment::{Fmp4Segment, Fmp4Segmenter};
use crate::mp4box::{boxes, find_box, find_path, sample_entry_info, SampleEntryInfo};
use crate::mpd::{
    write_mpd, Mpd, Period, Representation, SegmentSource, SegmentTemplate, TimelineEntry,
    TimelineRepeat,
};

const INIT_TEMPLATE: &str = "$RepresentationID$_init.mp4";
const MEDIA_TEMPLATE: &str = "$RepresentationID$_$Number%05d$.m4s";
const FIRST_SEGMENT_NUMBER: u64 = 1;

#[derive(Debug)]
struct RepresentationTrack {
    id: String,
    entry: SampleEntryInfo,
    timescale: u32,
}

#[derive(Debug, Default)]
struct RepresentationState {
    segmenter: Fmp4Segmenter,
    // set once the pad's init segment has passed the CMAF check and been written
    track: Option<RepresentationTrack>,
    timeline: Vec<TimelineEntry>,
    next_number: u64,
    duration_ticks: u64,
    peak_bits_per_second: u64,
    ended: bool,
}

#[derive(Debug)]
pub struct DashSink {
    mpd_root_path: String,
    mpd_filename: String,
    // empty writes no BaseURL
    mpd_baseurl: String,
    target_duration_secs: u64,
    min_buffer_time_ms: u64,
    representations: Vec<RepresentationState>,
    log_name: LogName,
}

impl DashSink {
    pub fn new(inputs: usize) -> Self {
        Self {
            mpd_root_path: String::from("."),
            mpd_filename: String::from("dash.mpd"),
            mpd_baseurl: String::new(),
            target_duration_secs: 15,
            min_buffer_time_ms: 2000,
            representations: (0..inputs)
                .map(|_| RepresentationState {
                    next_number: FIRST_SEGMENT_NUMBER,
                    ..RepresentationState::default()
                })
                .collect(),
            log_name: LogName::default(),
        }
    }

    fn path(&self, name: &str) -> String {
        Path::new(&self.mpd_root_path)
            .join(name)
            .to_string_lossy()
            .into_owned()
    }

    fn write_file(&self, name: &str, bytes: &[u8]) -> Result<(), G2gError> {
        let path = self.path(name);
        fs::write(&path, bytes)
            .map_err(|e| path_io_err(short_type_name::<Self>(), "write", &path, e))
    }

    // CMAF track files only: mp4mux without cmaf=true can mux several tracks into one
    // file and start fragments on non-sync samples, which DASH players cannot switch on
    fn check_cmaf_init(&self, input: usize, init: &[u8]) -> Result<SampleEntryInfo, G2gError> {
        let ftyp = find_box(init, b"ftyp").ok_or(G2gError::CapsMismatch)?;
        // ftyp: major brand, minor version, then the compatible brands
        let is_cmaf = ftyp
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .any(|(index, brand)| index != 1 && brand == b"cmfc");
        let moov = find_box(init, b"moov").ok_or(G2gError::CapsMismatch)?;
        let track_count = boxes(moov).filter(|(kind, _)| *kind == b"trak").count();
        if !is_cmaf || track_count != 1 {
            g2g_error!(
                self,
                "input {input} is not a CMAF track file: set cmaf=true on the mp4mux feeding it"
            );
            return Err(G2gError::CapsMismatch);
        }
        let stsd = find_path(moov, &[b"trak", b"mdia", b"minf", b"stbl", b"stsd"])
            .ok_or(G2gError::CapsMismatch)?;
        let entries = stsd.get(8..).ok_or(G2gError::CapsMismatch)?;
        sample_entry_info(entries).inspect_err(|_| {
            g2g_error!(
                self,
                "input {input}: the track's codec has no DASH codecs string"
            );
        })
    }

    fn start_representation(&mut self, input: usize) -> Result<(), G2gError> {
        let state = &self.representations[input];
        let Some(timescale) = state.segmenter.timescales().first().map(|t| t.timescale) else {
            return Ok(());
        };
        let init = state.segmenter.init().to_vec();
        let entry = self.check_cmaf_init(input, &init)?;
        let kind = match entry {
            SampleEntryInfo::Video { .. } => "video",
            SampleEntryInfo::Audio { .. } => "audio",
        };
        let id = alloc::format!("{kind}_{input}");
        self.write_file(&alloc::format!("{id}_init.mp4"), &init)?;
        self.representations[input].track = Some(RepresentationTrack {
            id,
            entry,
            timescale,
        });
        Ok(())
    }

    fn close_segment(&mut self, input: usize, segment: Fmp4Segment) -> Result<(), G2gError> {
        let state = &self.representations[input];
        let track = state.track.as_ref().ok_or(G2gError::NotConfigured)?;
        let start = segment.start_ticks.ok_or_else(|| {
            g2g_error!(self, "input {input}: a fragment carries no tfdt");
            G2gError::CapsMismatch
        })?;
        let name = alloc::format!("{}_{:05}.m4s", track.id, state.next_number);
        self.write_file(&name, &segment.bytes)?;

        let state = &mut self.representations[input];
        state.next_number += 1;
        state.duration_ticks = state.duration_ticks.saturating_add(segment.duration_ticks);
        if segment.duration_ns > 0 {
            let bits = segment.bytes.len() as u128 * 8 * 1_000_000_000;
            let bits_per_second = (bits / u128::from(segment.duration_ns)) as u64;
            state.peak_bits_per_second = state.peak_bits_per_second.max(bits_per_second);
        }
        append_to_timeline(&mut state.timeline, start, segment.duration_ticks);
        Ok(())
    }

    fn manifest(&self) -> Result<Mpd, G2gError> {
        let mut representations = Vec::new();
        let mut duration_secs = 0.0f64;
        for state in &self.representations {
            let track = state.track.as_ref().ok_or(G2gError::NotConfigured)?;
            duration_secs =
                duration_secs.max(state.duration_ticks as f64 / f64::from(track.timescale));
            let (codecs, width, height, mime_type) = match &track.entry {
                SampleEntryInfo::Video {
                    codecs,
                    width,
                    height,
                } => (
                    codecs,
                    Some(u32::from(*width)),
                    Some(u32::from(*height)),
                    "video/mp4",
                ),
                SampleEntryInfo::Audio { codecs, .. } => (codecs, None, None, "audio/mp4"),
            };
            representations.push(Representation {
                id: track.id.clone(),
                bandwidth: state.peak_bits_per_second,
                width,
                height,
                codecs: Some(codecs.clone()),
                mime_type: Some(String::from(mime_type)),
                source: SegmentSource::Template(SegmentTemplate {
                    initialization: Some(String::from(INIT_TEMPLATE)),
                    media: String::from(MEDIA_TEMPLATE),
                    start_number: FIRST_SEGMENT_NUMBER,
                    duration: 0,
                    timescale: track.timescale,
                    presentation_time_offset: 0,
                    availability_time_offset: None,
                    timeline: state.timeline.clone(),
                }),
            });
        }
        Ok(Mpd {
            base_url: (!self.mpd_baseurl.is_empty()).then(|| self.mpd_baseurl.clone()),
            duration_secs,
            dynamic: false,
            minimum_update_period_secs: None,
            min_buffer_time_secs: Some(self.min_buffer_time_ms as f64 / 1000.0),
            availability_start_unix: None,
            time_shift_buffer_depth_secs: None,
            suggested_presentation_delay_secs: None,
            max_segment_duration_secs: None,
            periods: Vec::from([Period {
                id: Some(String::from("0")),
                start_secs: 0.0,
                duration_secs: None,
                base_url: None,
                representations,
            }]),
            utc_timings: Vec::new(),
        })
    }

    fn write_manifest(&self) -> Result<(), G2gError> {
        let xml = write_mpd(&self.manifest()?).map_err(|_| G2gError::CapsMismatch)?;
        // a client polling the MPD never sees it half written, rename replaces it whole
        let path = self.path(&self.mpd_filename);
        let staging = alloc::format!("{path}.tmp");
        fs::write(&staging, xml)
            .map_err(|e| path_io_err(short_type_name::<Self>(), "write", &staging, e))?;
        fs::rename(&staging, &path)
            .map_err(|e| path_io_err(short_type_name::<Self>(), "rename", &path, e))
    }

    fn push(&mut self, input: usize, bytes: &[u8]) -> Result<(), G2gError> {
        let target_ns = self.target_duration_secs.saturating_mul(1_000_000_000);
        let closed = self.representations[input]
            .segmenter
            .push(bytes, target_ns)?;
        if self.representations[input].track.is_none() {
            self.start_representation(input)?;
        }
        for segment in closed {
            self.close_segment(input, segment)?;
        }
        Ok(())
    }

    fn end(&mut self, input: usize) -> Result<(), G2gError> {
        if let Some(segment) = self.representations[input].segmenter.finish() {
            self.close_segment(input, segment)?;
        }
        self.representations[input].ended = true;
        if self.representations.iter().all(|state| state.ended) {
            self.write_manifest()?;
        }
        Ok(())
    }
}

// equal back-to-back durations fold into the previous entry's repeat count
fn append_to_timeline(timeline: &mut Vec<TimelineEntry>, start: u64, duration: u64) {
    if let Some(last) = timeline.last_mut() {
        if let (Some(t), TimelineRepeat::Times(repeats)) = (last.t, last.r) {
            let next_start = t.saturating_add(last.d.saturating_mul(repeats + 1));
            if last.d == duration && next_start == start {
                last.r = TimelineRepeat::Times(repeats + 1);
                return;
            }
        }
    }
    timeline.push(TimelineEntry {
        t: Some(start),
        d: duration,
        r: TimelineRepeat::Times(0),
    });
}

fn accepted_caps() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::IsoBmff,
    }
}

impl MultiInputElement for DashSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn input_count(&self) -> usize {
        self.representations.len()
    }

    fn intercept_caps(&self, _input: usize, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if *upstream_caps != accepted_caps() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_input(&self, _input: usize) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(accepted_caps()))
    }

    fn configure_pipeline(
        &mut self,
        _input: usize,
        absolute_caps: &Caps,
    ) -> Result<ConfigureOutcome, G2gError> {
        if *absolute_caps != accepted_caps() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_caps(&self) -> Result<Caps, G2gError> {
        Ok(accepted_caps())
    }

    fn is_terminal(&self) -> bool {
        true
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "DASH sink",
            "Sink/File",
            "Segments CMAF track files and writes a DASH MPD",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        input: usize,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    self.push(input, slice)
                }
                PipelinePacket::Eos => self.end(input),
                PipelinePacket::CapsChanged(caps) if caps != accepted_caps() => {
                    Err(G2gError::CapsMismatch)
                }
                _ => Ok(()),
            }
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        DASHSINK_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "mpd-root-path" => self.mpd_root_path = value.as_str().ok_or(PropError::Type)?.into(),
            "mpd-filename" => self.mpd_filename = value.as_str().ok_or(PropError::Type)?.into(),
            "mpd-baseurl" => self.mpd_baseurl = value.as_str().ok_or(PropError::Type)?.into(),
            "target-duration" => {
                self.target_duration_secs = value.as_uint().ok_or(PropError::Type)?
            }
            "min-buffer-time" => {
                self.min_buffer_time_ms = value.as_uint().ok_or(PropError::Type)?
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "mpd-root-path" => Some(PropValue::Str(self.mpd_root_path.clone())),
            "mpd-filename" => Some(PropValue::Str(self.mpd_filename.clone())),
            "mpd-baseurl" => Some(PropValue::Str(self.mpd_baseurl.clone())),
            "target-duration" => Some(PropValue::Uint(self.target_duration_secs)),
            "min-buffer-time" => Some(PropValue::Uint(self.min_buffer_time_ms)),
            _ => None,
        }
    }
}

impl LogSource for DashSink {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

static DASHSINK_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "mpd-root-path",
        PropKind::Str,
        "directory the MPD, init segments and media segments are written to",
    )
    .with_default("."),
    PropertySpec::new("mpd-filename", PropKind::Str, "file name of the MPD")
        .with_default("dash.mpd"),
    PropertySpec::new(
        "mpd-baseurl",
        PropKind::Str,
        "BaseURL written into the MPD (empty = none)",
    ),
    PropertySpec::new(
        "target-duration",
        PropKind::Uint,
        "target segment duration in seconds (0 = cut at every sync fragment)",
    )
    .with_default("15"),
    PropertySpec::new(
        "min-buffer-time",
        PropKind::Uint,
        "MPD minBufferTime, milliseconds",
    )
    .with_default("2000"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_contiguous_segments_fold_into_one_timeline_entry() {
        let mut timeline = Vec::new();
        append_to_timeline(&mut timeline, 0, 100);
        append_to_timeline(&mut timeline, 100, 100);
        append_to_timeline(&mut timeline, 200, 100);
        append_to_timeline(&mut timeline, 300, 60);
        append_to_timeline(&mut timeline, 400, 60);
        assert_eq!(
            timeline,
            Vec::from([
                TimelineEntry {
                    t: Some(0),
                    d: 100,
                    r: TimelineRepeat::Times(2),
                },
                TimelineEntry {
                    t: Some(300),
                    d: 60,
                    r: TimelineRepeat::Times(0),
                },
                TimelineEntry {
                    t: Some(400),
                    d: 60,
                    r: TimelineRepeat::Times(0),
                },
            ])
        );
    }
}
