// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::short_type_name;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ClockSync, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, LatencyReport, MultiOutputElement, MultiOutputSink,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, PushOutcome, Segment,
};

use crate::mpegts::{
    is_random_access_point, null_packet, packet_pcr, packet_pid, starts_unit, PcrSample, TsDemuxer,
    TsPacketReader, TsPacketSplitter, CONTINUITY_COUNTER_MODULUS, M2TS_PACKET_STRIDE,
    M2TS_TIMESTAMP_PREFIX_LEN, PID_PAT, TS_PACKET_LEN,
};
use crate::pcrtimeline::{unwrap_pcr, PcrTimeline};

const NANOS_PER_MICROSECOND: u64 = 1_000;
const MAX_PID: u16 = 0x1FFF;
const MAX_ALIGNMENT: u32 = 65_535;
// ISO/IEC 13818-1 2.7.2 allows this long between two PCRs
const MAX_PCR_INTERVAL_NS: u64 = 100_000_000;
// 0.6 s of a 200 Mbit/s multiplex
const MAX_HELD_BYTES: usize = 16 * 1024 * 1024;

fn ts_caps() -> Caps {
    Caps::ByteStream {
        encoding: ByteStreamEncoding::MpegTs,
    }
}

#[derive(Debug)]
struct TsPacket {
    // with its M2TS timestamp in front or its DVB parity behind, empty for another program's packet
    bytes: Vec<u8>,
    input_len: usize,
    random_access: bool,
    // `None` off the PCR PID
    pcr: Option<PcrSample>,
}

// whole packets out of the splitter, each one with the bytes its stride adds to it
#[derive(Debug, Default)]
struct PacketCollector {
    packets: Vec<TsPacket>,
    pcr_pid: Option<u16>,
    // the last bytes ahead of the next sync byte, an M2TS packet's timestamp
    timestamp_prefix: [u8; M2TS_TIMESTAMP_PREFIX_LEN],
    timestamp_follows: bool,
    program: Option<ProgramFilter>,
}

impl PacketCollector {
    // the output bytes of a packet, `None` for one outside the selected program
    fn output_bytes(&mut self, stride_bytes: &[u8], is_m2ts: bool) -> Option<Vec<u8>> {
        let (packet, trailer) = stride_bytes.split_first_chunk::<TS_PACKET_LEN>()?;
        let replacement = match &mut self.program {
            Some(program) => program.select(packet)?,
            None => Selected::Unchanged,
        };
        let packet = match &replacement {
            Selected::Unchanged => packet.as_slice(),
            Selected::Rewritten(rewritten) => rewritten,
        };
        Some(if is_m2ts {
            [self.timestamp_prefix.as_slice(), packet].concat()
        } else {
            [packet, trailer].concat()
        })
    }

    // the PCR this packet times the stream with
    fn pcr(&mut self, packet: &[u8; TS_PACKET_LEN]) -> Option<PcrSample> {
        let sample = packet_pcr(packet)?;
        let pid = packet_pid(packet);
        let timed_by_program = self
            .program
            .as_ref()
            .filter(|_| self.pcr_pid.is_none())
            .map(|program| program.tables.is_active_pcr_pid(pid));
        timed_by_program
            .unwrap_or_else(|| *self.pcr_pid.get_or_insert(pid) == pid)
            .then_some(sample)
    }

    fn keep_prefix(&mut self, bytes: &[u8]) {
        for &byte in &bytes[bytes.len().saturating_sub(M2TS_TIMESTAMP_PREFIX_LEN)..] {
            self.timestamp_prefix.rotate_left(1);
            self.timestamp_prefix[M2TS_TIMESTAMP_PREFIX_LEN - 1] = byte;
        }
    }
}

impl TsPacketReader for PacketCollector {
    fn skipped(&mut self, bytes: &[u8]) {
        self.keep_prefix(bytes);
    }

    fn packet(&mut self, stride_bytes: &[u8]) {
        let Some((packet, trailer)) = stride_bytes.split_first_chunk::<TS_PACKET_LEN>() else {
            return;
        };
        // the last M2TS packet of a stream has no next timestamp behind it
        let is_m2ts = core::mem::replace(
            &mut self.timestamp_follows,
            stride_bytes.len() == M2TS_PACKET_STRIDE,
        ) || self.timestamp_follows;
        let bytes = self.output_bytes(stride_bytes, is_m2ts).unwrap_or_default();
        self.keep_prefix(trailer);
        let pcr = self.pcr(packet);
        self.packets.push(TsPacket {
            bytes,
            input_len: stride_bytes.len(),
            random_access: is_random_access_point(packet),
            pcr,
        });
    }
}

#[derive(Debug)]
enum Selected {
    Unchanged,
    Rewritten(Vec<u8>),
}

// one program's packets, with a PAT that lists no other program
#[derive(Debug)]
struct ProgramFilter {
    tables: TsDemuxer,
    pat_continuity_counter: u8,
    pat_sent: bool,
}

impl ProgramFilter {
    fn new(program_number: u16) -> Self {
        let mut tables = TsDemuxer::pcr_reader();
        tables.set_program_number(Some(program_number));
        Self {
            tables,
            pat_continuity_counter: 0,
            pat_sent: false,
        }
    }

    fn select(&mut self, packet: &[u8; TS_PACKET_LEN]) -> Option<Selected> {
        self.tables.push_packet(packet);
        let pid = packet_pid(packet);
        if pid != PID_PAT {
            return self
                .tables
                .active_program_carries(pid)
                .then_some(Selected::Unchanged);
        }
        // a PAT over several packets becomes one packet
        if self.pat_sent && !starts_unit(packet) {
            return None;
        }
        let pat = self
            .tables
            .single_program_pat(self.pat_continuity_counter)?;
        self.pat_continuity_counter =
            (self.pat_continuity_counter + 1) % CONTINUITY_COUNTER_MODULUS;
        self.pat_sent = true;
        Some(Selected::Rewritten(pat))
    }
}

// packets waiting for the PCR behind them, which times them by their byte position between the two
#[derive(Debug, Default)]
struct PcrPacer {
    held: Vec<TsPacket>,
    held_bytes: usize,
    timeline: Option<PcrTimeline>,
    // the time of the first held byte
    held_from_ns: u64,
    // the duration and the length of the last interval between two PCRs
    last_interval: Option<(u64, usize)>,
}

impl PcrPacer {
    fn hold(&mut self, packet: TsPacket) {
        self.held_bytes += packet.input_len;
        self.held.push(packet);
    }

    // the held packets with the times that spread them from `held_from_ns` to `end_ns`
    fn release(&mut self, end_ns: u64) -> Vec<(TsPacket, u64)> {
        let start_ns = self.held_from_ns;
        let span_ns = u128::from(end_ns.saturating_sub(start_ns));
        let total = self.held_bytes as u128;
        let mut position = 0u128;
        let released = self
            .held
            .drain(..)
            .map(|packet| {
                let offset_ns = (span_ns * position / total.max(1)) as u64;
                position += packet.input_len as u128;
                (packet, start_ns + offset_ns)
            })
            .collect();
        self.held_bytes = 0;
        self.held_from_ns = end_ns.max(start_ns);
        released
    }

    // where the held bytes end at the byte rate of the last PCR interval
    fn projected_end_ns(&self) -> u64 {
        let Some((duration_ns, bytes)) = self.last_interval else {
            return self.held_from_ns;
        };
        let held_ns = u128::from(duration_ns) * self.held_bytes as u128 / bytes.max(1) as u128;
        self.held_from_ns
            .saturating_add(u64::try_from(held_ns).unwrap_or(u64::MAX))
    }

    // the output time of a PCR that goes on from the last one
    fn continued(&self, sample: PcrSample) -> Option<(PcrTimeline, u64)> {
        let timeline = self.timeline.filter(|_| !sample.discontinuity)?;
        let pcr = unwrap_pcr(sample.pcr_27mhz, timeline.last_pcr)
            .filter(|&pcr| pcr >= timeline.last_pcr)?;
        let time_ns = u64::try_from(timeline.clock_ns(pcr)).ok()?;
        let advanced = PcrTimeline {
            last_pcr: pcr,
            ..timeline
        };
        Some((advanced, time_ns))
    }

    fn push(
        &mut self,
        packet: TsPacket,
        smoothing_ns: u64,
        opening_ns: impl FnOnce() -> u64,
    ) -> Vec<(TsPacket, u64)> {
        let Some(sample) = packet.pcr else {
            self.hold(packet);
            if self.held_bytes <= MAX_HELD_BYTES {
                return Vec::new();
            }
            return self.release(self.projected_end_ns());
        };
        if let Some((timeline, time_ns)) = self.continued(sample) {
            self.timeline = Some(timeline);
            let interval_ns = time_ns.saturating_sub(self.held_from_ns);
            if interval_ns < smoothing_ns && self.held_bytes <= MAX_HELD_BYTES {
                self.hold(packet);
                return Vec::new();
            }
            self.last_interval = Some((interval_ns, self.held_bytes));
            let released = self.release(time_ns);
            self.hold(packet);
            return released;
        }
        let opening_ns = opening_ns();
        if self.timeline.is_none() {
            self.held_from_ns = opening_ns;
        }
        let released = self.release(self.projected_end_ns());
        self.held_from_ns = self.held_from_ns.max(opening_ns);
        self.timeline = Some(PcrTimeline {
            anchor_pcr: sample.pcr_27mhz,
            anchor_clock_ns: self.held_from_ns,
            last_pcr: sample.pcr_27mhz,
        });
        self.hold(packet);
        released
    }
}

// packets that leave in one buffer
#[derive(Debug, Default)]
struct PacketGroup {
    bytes: Vec<u8>,
    packets: u32,
    opens_on_random_access: bool,
    timing: FrameTiming,
}

/// Cuts an MPEG-TS byte stream into buffers of whole packets, and can stamp
/// them from the stream's PCRs.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::tsparse::TsParse;
///
/// // seven packets fill a UDP datagram
/// let element = TsParse::new().with_alignment(7).with_set_timestamps(true);
/// ```
#[derive(Debug, Default)]
pub struct TsParse {
    alignment: u32,
    set_timestamps: bool,
    smoothing_latency_us: u32,
    pcr_pid: Option<u16>,
    split_on_rai: bool,

    splitter: TsPacketSplitter,
    collector: PacketCollector,
    pacer: PcrPacer,
    group: PacketGroup,
    ready: Vec<Frame>,
    segment: Segment,
    sync: Option<ClockSync>,
    // of the newest input buffer
    input_timing: FrameTiming,
    emitted: u64,
}

impl TsParse {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the packets per output buffer. 0, the default, sends the whole
    /// packets of each input buffer. Values above 65535 clamp to it.
    pub fn with_alignment(mut self, packets: u32) -> Self {
        self.alignment = packets.min(MAX_ALIGNMENT);
        self
    }

    /// Stamp the output from the PCRs instead of keeping the input's timestamps.
    pub fn with_set_timestamps(mut self, enabled: bool) -> Self {
        self.set_timestamps = enabled;
        self
    }

    // the segment time that presents now on a live path, and otherwise the input's own time
    fn opening_ns(segment: &Segment, sync: Option<&ClockSync>, input_pts_ns: u64) -> u64 {
        let live = sync.filter(|sync| sync.path_live());
        let Some(sync) = live else {
            return input_pts_ns.max(segment.start);
        };
        let running_ns = sync.now_ns().saturating_sub(sync.base_time());
        segment.start + running_ns.saturating_sub(segment.base)
    }

    fn parse(&mut self, bytes: &[u8], timing: FrameTiming) {
        self.input_timing = timing;
        self.splitter.push(bytes, &mut self.collector);
        self.take_packets();
        if self.alignment == 0 {
            self.finish_group();
        }
    }

    fn take_packets(&mut self) {
        for packet in core::mem::take(&mut self.collector.packets) {
            if !self.set_timestamps {
                self.group_packet(packet, self.input_timing);
                continue;
            }
            let (segment, sync) = (&self.segment, self.sync.as_ref());
            let input_pts_ns = self.input_timing.pts_ns;
            let released = self.pacer.push(
                packet,
                u64::from(self.smoothing_latency_us) * NANOS_PER_MICROSECOND,
                || Self::opening_ns(segment, sync, input_pts_ns),
            );
            self.group_timed(released);
        }
    }

    fn group_timed(&mut self, packets: Vec<(TsPacket, u64)>) {
        for (packet, pts_ns) in packets {
            let timing = FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                ..self.input_timing
            };
            self.group_packet(packet, timing);
        }
    }

    fn group_packet(&mut self, packet: TsPacket, timing: FrameTiming) {
        if packet.bytes.is_empty() {
            return;
        }
        if self.split_on_rai && packet.random_access {
            self.finish_group();
        }
        if self.group.packets == 0 {
            self.group.opens_on_random_access = packet.random_access;
        }
        self.group.bytes.extend_from_slice(&packet.bytes);
        self.group.packets += 1;
        // gst stamps a buffer with the time of its last packet
        self.group.timing = timing;
        if self.group.packets == self.alignment {
            self.finish_group();
        }
    }

    fn finish_group(&mut self) {
        let group = core::mem::take(&mut self.group);
        if group.packets == 0 {
            return;
        }
        let timing = FrameTiming {
            keyframe: group.timing.keyframe || (self.split_on_rai && group.opens_on_random_access),
            ..group.timing
        };
        self.ready
            .push(Frame::from_system_bytes(group.bytes, timing, self.emitted));
        self.emitted += 1;
    }

    // gst fills the last buffer up to `alignment`
    fn pad_group(&mut self) {
        let Some(packet_len) = self
            .group
            .bytes
            .len()
            .checked_div(self.group.packets as usize)
        else {
            return;
        };
        let prefix_len = if packet_len == M2TS_PACKET_STRIDE {
            M2TS_TIMESTAMP_PREFIX_LEN
        } else {
            0
        };
        let mut timestamp = u32::from_be_bytes(self.collector.timestamp_prefix);
        for _ in self.group.packets..self.alignment {
            let packet_end = self.group.bytes.len() + packet_len;
            if prefix_len > 0 {
                timestamp = timestamp.wrapping_add(1);
                self.group.bytes.extend_from_slice(&timestamp.to_be_bytes());
            }
            null_packet(&mut self.group.bytes);
            self.group.bytes.resize(packet_end, 0);
        }
    }

    fn release_held(&mut self) {
        let released = self.pacer.release(self.pacer.projected_end_ns());
        self.group_timed(released);
    }

    fn reset(&mut self) {
        self.splitter.clear();
        self.collector = PacketCollector {
            pcr_pid: self.pcr_pid,
            program: self.collector.program.take(),
            ..PacketCollector::default()
        };
        self.pacer = PcrPacer::default();
        self.group = PacketGroup::default();
    }

    async fn push_ready(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        for frame in core::mem::take(&mut self.ready) {
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

static TS_PARSE_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "alignment",
        PropKind::Uint,
        "packets per buffer, the last one filled with null packets (0 = the whole packets of each input buffer)",
    )
    .with_default("0")
    .with_range("0", "65535"),
    PropertySpec::new(
        "set-timestamps",
        PropKind::Bool,
        "stamp the output from the stream's PCRs, spread evenly over the bytes between two of them",
    )
    .with_default("false"),
    PropertySpec::new(
        "smoothing-latency",
        PropKind::Uint,
        "least microseconds between the PCRs that timestamps are spread over, which delays live output by as much",
    )
    .with_default("0")
    .with_range("0", "4294967295"),
    PropertySpec::new(
        "pcr-pid",
        PropKind::Int,
        "PID whose PCRs set the timestamps (-1 = the first PID that has one)",
    )
    .with_default("-1")
    .with_range("-1", "8191"),
    PropertySpec::new(
        "split-on-rai",
        PropKind::Bool,
        "start a new buffer at each random access point, before the buffer in progress is full",
    )
    .with_default("false"),
];

impl AsyncElement for TsParse {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "MPEG-TS parser",
            "Codec/Parser",
            "Aligns MPEG-TS packets to buffers and stamps them from the PCR",
            crate::AARON_BOXER,
        )
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        if *upstream_caps != ts_caps() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(ts_caps())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(CapsSet::one(ts_caps()))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.sync = Some(sync);
    }

    fn latency(&self) -> LatencyReport {
        if !self.set_timestamps {
            return LatencyReport::ZERO;
        }
        // packets wait for the PCR behind them
        let held_ns =
            MAX_PCR_INTERVAL_NS + u64::from(self.smoothing_latency_us) * NANOS_PER_MICROSECOND;
        LatencyReport {
            live: false,
            min_ns: held_ns,
            max_ns: Some(held_ns),
        }
    }

    fn properties(&self) -> &'static [PropertySpec] {
        TS_PARSE_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "alignment" => {
                let packets = value.as_uint().ok_or(PropError::Type)?;
                self.alignment = u32::try_from(packets)
                    .ok()
                    .filter(|&packets| packets <= MAX_ALIGNMENT)
                    .ok_or(PropError::Value)?;
            }
            "set-timestamps" => self.set_timestamps = value.as_bool().ok_or(PropError::Type)?,
            "smoothing-latency" => {
                let microseconds = value.as_uint().ok_or(PropError::Type)?;
                self.smoothing_latency_us =
                    u32::try_from(microseconds).map_err(|_| PropError::Value)?;
            }
            "pcr-pid" => {
                self.pcr_pid = match value.as_int().ok_or(PropError::Type)? {
                    -1 => None,
                    pid => Some(
                        u16::try_from(pid)
                            .ok()
                            .filter(|&pid| pid <= MAX_PID)
                            .ok_or(PropError::Value)?,
                    ),
                };
                self.collector.pcr_pid = self.pcr_pid;
            }
            "split-on-rai" => self.split_on_rai = value.as_bool().ok_or(PropError::Type)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "alignment" => PropValue::Uint(u64::from(self.alignment)),
            "set-timestamps" => PropValue::Bool(self.set_timestamps),
            "smoothing-latency" => PropValue::Uint(u64::from(self.smoothing_latency_us)),
            "pcr-pid" => PropValue::Int(self.pcr_pid.map_or(-1, i64::from)),
            "split-on-rai" => PropValue::Bool(self.split_on_rai),
            _ => return None,
        })
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let bytes = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    self.parse(bytes, frame.timing);
                    self.push_ready(out).await
                }
                PipelinePacket::Eos => {
                    self.splitter.finish(&mut self.collector);
                    self.take_packets();
                    self.release_held();
                    self.pad_group();
                    self.finish_group();
                    self.push_ready(out).await
                }
                PipelinePacket::Flush => {
                    self.reset();
                    out.push(PipelinePacket::Flush).await?;
                    Ok(())
                }
                PipelinePacket::Segment(segment) => {
                    if self.set_timestamps {
                        // the held packets' times are in the segment before this one
                        self.release_held();
                        self.finish_group();
                        self.push_ready(out).await?;
                        self.pacer = PcrPacer::default();
                    }
                    self.segment = segment;
                    out.push(PipelinePacket::Segment(segment)).await?;
                    Ok(())
                }
                other => {
                    out.push(other).await?;
                    Ok(())
                }
            }
        })
    }
}

impl PadTemplates for TsParse {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([
            PadTemplate::sink(CapsSet::one(ts_caps())),
            PadTemplate::source(CapsSet::one(ts_caps())),
        ])
    }
}

const WHOLE_STREAM_PAD: &str = "src";
const PROGRAM_PAD_PREFIX: &str = "program_";

/// `tsparse` with one output per linked pad: `src` for the whole stream and
/// `program_%u` for one program of it.
#[derive(Debug)]
pub struct TsParseN {
    ports: Vec<TsParse>,
}

impl TsParseN {
    pub fn new(ports: usize) -> Self {
        Self {
            ports: (0..ports).map(|_| TsParse::new()).collect(),
        }
    }
}

struct PortSink<'a> {
    port: usize,
    out: &'a mut dyn MultiOutputSink,
}

impl OutputSink for PortSink<'_> {
    fn begin_push(&mut self) {
        self.out.begin_push_to(self.port);
    }

    fn poll_push(
        &mut self,
        cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.out.poll_push_to(cx, self.port, packet)
    }
}

impl MultiOutputElement for TsParseN {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        AsyncElement::metadata(&TsParse::new())
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        AsyncElement::intercept_caps(&TsParse::new(), upstream_caps)
    }

    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::one(ts_caps()))
    }

    fn port_output_caps(&self, port: usize) -> Option<Caps> {
        (port < self.ports.len()).then(ts_caps)
    }

    fn name_output_ports(&mut self, pad_names: &[&str]) -> Result<(), usize> {
        for (index, (port, name)) in self.ports.iter_mut().zip(pad_names).enumerate() {
            port.collector.program = match *name {
                "" | WHOLE_STREAM_PAD => None,
                _ => {
                    let number = name
                        .strip_prefix(PROGRAM_PAD_PREFIX)
                        .and_then(|number| number.parse().ok())
                        .ok_or(index)?;
                    Some(ProgramFilter::new(number))
                }
            };
        }
        Ok(())
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        for port in &mut self.ports {
            port.set_clock_sync(sync.clone());
        }
    }

    fn latency(&self) -> LatencyReport {
        self.ports
            .first()
            .map_or(LatencyReport::ZERO, AsyncElement::latency)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        TS_PARSE_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        self.ports
            .iter_mut()
            .try_for_each(|port| port.set_property(name, value.clone()))
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        self.ports.first()?.get_property(name)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            for (port, parser) in self.ports.iter_mut().enumerate() {
                let mut sink = PortSink {
                    port,
                    out: &mut *out,
                };
                let packet = match &packet {
                    PipelinePacket::DataFrame(frame) => {
                        let bytes = frame
                            .domain
                            .require_system_slice(short_type_name::<Self>())?;
                        parser.parse(bytes, frame.timing);
                        parser.push_ready(&mut sink).await?;
                        continue;
                    }
                    PipelinePacket::CapsChanged(caps) => PipelinePacket::CapsChanged(caps.clone()),
                    PipelinePacket::Segment(segment) => PipelinePacket::Segment(*segment),
                    PipelinePacket::Flush => PipelinePacket::Flush,
                    PipelinePacket::Eos => PipelinePacket::Eos,
                    &PipelinePacket::Gap {
                        pts_ns,
                        duration_ns,
                    } => PipelinePacket::Gap {
                        pts_ns,
                        duration_ns,
                    },
                    _ => continue,
                };
                parser.process(packet, &mut sink).await?;
            }
            Ok(())
        })
    }
}
