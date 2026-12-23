// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::sync::atomic::AtomicU64;
use std::sync::Arc;

use alloc::string::String;

use g2g_core::bus::{BusHandle, BusMessage};
use g2g_core::frame::Frame;
use g2g_core::{
    Caps, ClockSync, G2gError, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
};

use crate::audioskew::PlayoutClock;
use crate::audioworker::CommandReceiver;
#[cfg(target_os = "linux")]
use crate::dmabufmap::require_readable_domain;

pub(crate) use device_worker::{
    DeviceCmd, DeviceStep, PausableDevice, PcmGeometry, PlayEnd, PlayoutGate, PlayoutLink,
};

pub(crate) const CONTINUE_ON_ERROR_PROPERTY: PropertySpec = PropertySpec::new(
    "continue-on-error",
    PropKind::Bool,
    "Post a warning and keep consuming buffers in real time when the device fails to open, fails a write or is removed",
)
.with_default("false");

// The device-name property of one sink, switched in order with the samples while it plays.
#[derive(Debug)]
pub(crate) struct OutputDevice {
    property: &'static str,
    name: String,
    switch_pending: bool,
    continue_on_error: bool,
    bus: Option<BusHandle>,
}

impl OutputDevice {
    pub(crate) fn new(property: &'static str, name: impl Into<String>) -> Self {
        Self {
            property,
            name: name.into(),
            switch_pending: false,
            continue_on_error: false,
            bus: None,
        }
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    pub(crate) fn set_property(
        &mut self,
        name: &str,
        value: &PropValue,
        playing: bool,
    ) -> Option<Result<(), PropError>> {
        if name == self.property {
            let Some(device) = value.as_str() else {
                return Some(Err(PropError::Type));
            };
            if device != self.name {
                self.name = device.into();
                self.switch_pending = playing;
            }
            return Some(Ok(()));
        }
        if name == CONTINUE_ON_ERROR_PROPERTY.name {
            return Some(
                value
                    .as_bool()
                    .map(|on| self.continue_on_error = on)
                    .ok_or(PropError::Type),
            );
        }
        None
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        if name == self.property {
            return Some(PropValue::Str(self.name.clone()));
        }
        (name == CONTINUE_ON_ERROR_PROPERTY.name).then_some(PropValue::Bool(self.continue_on_error))
    }

    // the stream that just started plays the current name, so nothing is left to switch
    pub(crate) fn opened(&mut self) {
        self.switch_pending = false;
    }

    pub(crate) fn take_switch(&mut self) -> Option<String> {
        core::mem::take(&mut self.switch_pending).then(|| self.name.clone())
    }
}

#[cfg(not(target_os = "linux"))]
fn require_readable_domain(frame: &Frame, element: &'static str) -> Result<(), G2gError> {
    frame.domain.require_system_slice(element).map(|_| ())
}

#[cfg(target_os = "linux")]
fn payload_len(frame: &Frame) -> Option<usize> {
    crate::dmabufmap::frame_bytes(frame, "audio output")
        .ok()
        .map(|bytes| bytes.as_slice().len())
}

#[cfg(not(target_os = "linux"))]
fn payload_len(frame: &Frame) -> Option<usize> {
    frame.domain.as_system_slice().map(<[u8]>::len)
}

#[derive(Debug)]
pub(crate) struct DevicePlayback {
    pub(crate) output: OutputDevice,
    // the executor is cooperative, so blocking on the device stalls the whole pipeline
    pub(crate) link: PlayoutLink,
    pub(crate) playout: PlayoutClock,
    // sample frames or bytes, whichever the sink counts
    pub(crate) rendered: Arc<AtomicU64>,
    caps: Option<Caps>,
}

impl DevicePlayback {
    pub(crate) fn new(output: OutputDevice, worker_error: G2gError) -> Self {
        Self {
            output,
            link: PlayoutLink::new(worker_error),
            playout: PlayoutClock::default(),
            rendered: Arc::default(),
            caps: None,
        }
    }

    pub(crate) fn is_playing(&self, caps: &Caps) -> bool {
        self.link.is_running() && self.caps.as_ref() == Some(caps)
    }

    pub(crate) fn open<Device, Open, Play>(
        &mut self,
        thread_name: &str,
        caps: &Caps,
        bytes_per_rendered_unit: usize,
        open: Open,
        play: Play,
    ) -> Result<(), G2gError>
    where
        Open: FnMut(&str) -> Result<Device, G2gError> + Clone + Send + 'static,
        Play: FnMut(Device, &CommandReceiver<DeviceCmd>, &mut PlayoutGate) -> PlayEnd
            + Clone
            + Send
            + 'static,
    {
        self.playout.configure(caps)?;
        let fallback = self.output.fallback(
            PcmGeometry::of(caps)?.bytes_per_second(),
            Arc::clone(&self.rendered),
            bytes_per_rendered_unit as u64,
        );
        self.link
            .open(thread_name, caps, &mut self.output, fallback, open, play)?;
        self.caps = Some(caps.clone());
        Ok(())
    }

    pub(crate) fn set_clock_sync(&mut self, sync: ClockSync) {
        self.link.set_clock_sync(sync.clone());
        self.playout.set_clock_sync(sync);
    }

    pub(crate) fn set_property(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        self.playout
            .set_property(name, value)
            .or_else(|| self.link.set_property(name, value))
            .or_else(|| {
                self.output
                    .set_property(name, value, self.link.is_running())
            })
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        self.link
            .get_property(name)
            .or_else(|| self.playout.get_property(name))
            .or_else(|| self.output.get_property(name))
    }

    pub(crate) async fn process(
        &mut self,
        packet: PipelinePacket,
        element: &'static str,
    ) -> Result<(), G2gError> {
        match packet {
            PipelinePacket::DataFrame(frame) => {
                require_readable_domain(&frame, element)?;
                let frame = self.playout.correct_frame(frame, element)?;
                self.link.send(frame, &mut self.output).await
            }
            PipelinePacket::Flush => self.link.flush().await,
            PipelinePacket::Segment(segment) => {
                self.link.set_segment(segment);
                Ok(())
            }
            PipelinePacket::Eos => self.link.finish().await,
            _ => Ok(()),
        }
    }
}

fn report_on(bus: Option<&BusHandle>, error: G2gError) {
    if let Some(bus) = bus {
        bus.try_post(BusMessage::Warning(error));
    }
}

mod device_worker {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc::{self, RecvError, RecvTimeoutError, SyncSender};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    use alloc::boxed::Box;
    use alloc::string::String;
    use alloc::vec::Vec;

    use g2g_core::bus::BusHandle;
    use g2g_core::frame::{Frame, FrameTiming};
    use g2g_core::memory::{MemoryDomain, SystemSlice};
    use g2g_core::progress::SinkPosition;
    use g2g_core::{
        AudioFormat, Caps, ClockSync, G2gError, LatencyReport, PresentationPacer, PropError,
        PropValue, Segment, BASE_SINK_PROCESSING_DEADLINE_NS, PROCESSING_DEADLINE_PROPERTY,
    };

    use super::{payload_len, report_on, OutputDevice};
    use crate::audioconvert::{ns_to_samples, samples_to_ns, silence_byte};
    use crate::audioworker::{CommandReceiver, WorkerLink};

    pub(crate) enum DeviceCmd {
        Samples(Frame),
        StartAt(StartAt),
        // the samples after this do not follow on from the ones before
        Retime(Retime),
        // the device drops what it buffered, and nothing queued before this plays
        Flush,
        SwitchDevice(String),
        Shutdown,
    }

    pub(crate) enum DeviceStep {
        Samples(Frame),
        Flush,
        SwitchDevice(String),
        Shutdown,
    }

    pub(crate) struct StartAt {
        deadline_ns: u64,
        paused_total_ns: u64,
        sync: ClockSync,
        segment: Option<Segment>,
        geometry: PcmGeometry,
    }

    impl StartAt {
        // a pause before the start moves the start back by its length
        fn deadline_after_pauses_ns(&self) -> u64 {
            self.deadline_ns
                + self
                    .sync
                    .paused_total_ns()
                    .saturating_sub(self.paused_total_ns)
        }
    }

    pub(crate) struct Retime {
        start: StartAt,
        // negative where the stream repeats time it already covered
        gap_ns: i128,
    }

    #[derive(Debug, Clone, Copy)]
    pub(crate) struct PcmGeometry {
        pub(crate) bytes_per_frame: usize,
        rate: u32,
        silence: u8,
    }

    impl PcmGeometry {
        pub(crate) fn of(caps: &Caps) -> Result<Self, G2gError> {
            let Caps::Audio {
                format,
                channels,
                sample_rate,
                ..
            } = caps
            else {
                return Err(G2gError::CapsMismatch);
            };
            Self::new(*format, u32::from(*channels), *sample_rate)
        }

        pub(crate) fn new(format: AudioFormat, channels: u32, rate: u32) -> Result<Self, G2gError> {
            let bytes_per_sample = format.bytes_per_sample().ok_or(G2gError::CapsMismatch)?;
            let bytes_per_frame = bytes_per_sample * channels as usize;
            if bytes_per_frame == 0 || rate == 0 {
                return Err(G2gError::CapsMismatch);
            }
            Ok(Self {
                bytes_per_frame,
                rate,
                silence: silence_byte(format),
            })
        }

        pub(super) fn bytes_per_second(self) -> u64 {
            self.bytes_per_frame as u64 * u64::from(self.rate)
        }

        pub(crate) fn bytes_to_ns(self, bytes: usize) -> u64 {
            samples_to_ns((bytes / self.bytes_per_frame) as u64, self.rate)
        }

        #[cfg(not(target_os = "windows"))]
        fn pause_check_slices<'a>(self, bytes: &'a [u8]) -> core::slice::Chunks<'a, u8> {
            let frames = (self.rate / PAUSE_CHECKS_PER_SECOND).max(1) as usize;
            bytes.chunks(frames * self.bytes_per_frame)
        }

        fn duration_ns(self, frame: &Frame) -> u64 {
            self.bytes_to_ns(frame.domain.as_system_slice().map_or(0, <[u8]>::len))
        }

        fn clip_to_start(self, frame: Frame, start_ns: u64) -> Option<Frame> {
            let before_start_ns = start_ns.saturating_sub(frame.timing.pts_ns);
            if before_start_ns == 0 {
                return Some(frame);
            }
            let mut rest = self.trim_front(frame, before_start_ns)?;
            // gstreamer's audio clipping stamps the first kept sample at the segment start, a part sample before it rounds away
            rest.timing.pts_ns = start_ns;
            Some(rest)
        }

        fn silence_frame(self, pts_ns: u64, ns: u64) -> Frame {
            let samples = ns_to_samples(ns, self.rate) as usize;
            let bytes = alloc::vec![self.silence; samples * self.bytes_per_frame];
            let timing = FrameTiming {
                pts_ns,
                ..FrameTiming::default()
            };
            Frame::from_system_bytes(bytes, timing, 0)
        }

        fn prepend_silence(self, frame: Frame, ns: u64) -> Option<Frame> {
            let samples = ns_to_samples(ns, self.rate);
            let bytes = frame.domain.as_system_slice()?;
            let mut padded = alloc::vec![self.silence; samples as usize * self.bytes_per_frame];
            padded.extend_from_slice(bytes);
            let mut timing = frame.timing;
            timing.pts_ns = timing
                .pts_ns
                .saturating_sub(samples_to_ns(samples, self.rate));
            Some(Frame {
                domain: MemoryDomain::System(SystemSlice::from_boxed(padded.into_boxed_slice())),
                timing,
                ..frame
            })
        }

        fn trim_front(self, frame: Frame, ns: u64) -> Option<Frame> {
            let samples = ns_to_samples(ns, self.rate);
            if samples == 0 {
                return Some(frame);
            }
            let bytes = frame.domain.as_system_slice()?;
            let cut = (samples as usize).saturating_mul(self.bytes_per_frame);
            if cut >= bytes.len() {
                return None;
            }
            let rest = bytes[cut..].to_vec().into_boxed_slice();
            let mut timing = frame.timing;
            timing.pts_ns = timing
                .pts_ns
                .saturating_add(samples_to_ns(samples, self.rate));
            Some(Frame {
                domain: MemoryDomain::System(SystemSlice::from_boxed(rest)),
                timing,
                ..frame
            })
        }
    }

    // a pause stops the device within one slice, however long the buffers upstream are
    #[cfg(not(target_os = "windows"))]
    const PAUSE_CHECKS_PER_SECOND: u32 = 50;

    // gst audiobasesink alignment-threshold default
    const ALIGNMENT_THRESHOLD_NS: i128 = 40_000_000;

    #[derive(Debug, Clone, Copy)]
    struct StreamEnd {
        running_time_ns: u64,
        segment: Option<Segment>,
    }

    #[derive(Debug)]
    pub(crate) struct PlayoutStart {
        pacer: PresentationPacer,
        started: bool,
        stream_end: Option<StreamEnd>,
        held: Vec<Frame>,
    }

    impl Default for PlayoutStart {
        fn default() -> Self {
            Self {
                pacer: PresentationPacer::with_processing_deadline_ns(
                    BASE_SINK_PROCESSING_DEADLINE_NS,
                ),
                started: false,
                stream_end: None,
                held: Vec::new(),
            }
        }
    }

    impl PlayoutStart {
        pub(crate) fn set_clock_sync(&mut self, sync: ClockSync) {
            self.pacer.set_clock_sync(sync);
        }

        pub(crate) fn set_segment(&mut self, segment: Segment) {
            self.pacer.set_segment(segment);
        }

        pub(crate) async fn send(
            &mut self,
            link: &WorkerLink<DeviceCmd>,
            frame: Frame,
            geometry: PcmGeometry,
            err: G2gError,
        ) -> Result<(), G2gError> {
            for cmd in self.admit(frame, geometry) {
                link.send(cmd, err.clone()).await?;
            }
            Ok(())
        }

        pub(crate) async fn flush(
            &mut self,
            link: &WorkerLink<DeviceCmd>,
            pending_flushes: &PendingFlushes,
            err: G2gError,
        ) -> Result<(), G2gError> {
            self.reset();
            pending_flushes.send(link, err).await
        }

        fn reset(&mut self) {
            self.pacer.flush();
            self.started = false;
            self.stream_end = None;
            self.held.clear();
        }

        pub(crate) async fn send_held(
            &mut self,
            link: &WorkerLink<DeviceCmd>,
            err: G2gError,
        ) -> Result<(), G2gError> {
            for cmd in self.take_held() {
                link.send(cmd, err.clone()).await?;
            }
            Ok(())
        }

        fn admit(&mut self, frame: Frame, geometry: PcmGeometry) -> Vec<DeviceCmd> {
            if self.started {
                let retime = self.retime(&frame, geometry).map(DeviceCmd::Retime);
                return retime
                    .into_iter()
                    .chain([DeviceCmd::Samples(frame)])
                    .collect();
            }
            self.held.push(frame);
            let Some(sync) = self.pacer.clock_sync() else {
                return self.take_held();
            };
            if sync.awaits_play_edge() {
                return Vec::new();
            }
            let sync = sync.clone();
            // samples before the segment start are not played, as gstreamer's audio sink clips them
            let segment_start = self.pacer.segment().map_or(0, |segment| segment.start);
            while !self.held.is_empty() {
                let first = self.held.remove(0);
                if let Some(rest) = geometry.clip_to_start(first, segment_start) {
                    self.held.insert(0, rest);
                    break;
                }
            }
            let Some(first_pts) = self.held.first().map(|first| first.timing.pts_ns) else {
                return Vec::new();
            };
            let Some(start) = self.start_at(&sync, first_pts, geometry) else {
                return self.take_held();
            };
            self.started = true;
            let mut cmds = Vec::from([DeviceCmd::StartAt(start)]);
            for frame in core::mem::take(&mut self.held) {
                cmds.extend(self.admit(frame, geometry));
            }
            cmds
        }

        fn start_at(
            &mut self,
            sync: &ClockSync,
            pts_ns: u64,
            geometry: PcmGeometry,
        ) -> Option<StartAt> {
            Some(StartAt {
                deadline_ns: self.pacer.deadline_ns(pts_ns)?,
                paused_total_ns: sync.paused_total_ns(),
                sync: sync.clone(),
                segment: self.pacer.segment(),
                geometry,
            })
        }

        fn retime(&mut self, frame: &Frame, geometry: PcmGeometry) -> Option<Retime> {
            let sync = self.pacer.clock_sync()?.clone();
            let last = self.stream_end.take();
            let segment = self.pacer.segment();
            if segment.is_some_and(|segment| segment.rate != 1.0) {
                return None;
            }
            let bytes = frame.domain.as_system_slice()?.len();
            // correct_frame leaves the length the samples had before skew slaving added or dropped any
            let duration_ns = match frame.timing.duration_ns {
                0 => geometry.bytes_to_ns(bytes),
                uncorrected_ns => uncorrected_ns,
            };
            let pts_ns = frame.timing.pts()?;
            let running_time_ns = self.pacer.running_time(pts_ns)?;
            let end_after = |start_ns: u64| StreamEnd {
                running_time_ns: start_ns.saturating_add(duration_ns),
                segment,
            };
            self.stream_end = Some(end_after(running_time_ns));
            let last = last?;
            let gap_ns = i128::from(running_time_ns) - i128::from(last.running_time_ns);
            let discontinuous = gap_ns.abs() > ALIGNMENT_THRESHOLD_NS;
            if !discontinuous && last.segment == segment {
                self.stream_end = Some(end_after(last.running_time_ns));
                return None;
            }
            Some(Retime {
                start: self.start_at(&sync, pts_ns, geometry)?,
                gap_ns: if discontinuous { gap_ns } else { 0 },
            })
        }

        fn take_held(&mut self) -> Vec<DeviceCmd> {
            self.started = true;
            self.held.drain(..).map(DeviceCmd::Samples).collect()
        }
    }

    // the stream time of the sample the device plays now, once the sink has adopted the pipeline's position handle
    #[derive(Debug, Clone, Default)]
    pub(crate) struct PlayedPosition(Arc<Mutex<Option<SinkPosition>>>);

    impl PlayedPosition {
        fn adopt(&self, position: SinkPosition) {
            *self.0.lock().expect("played position lock") = Some(position);
        }

        fn set_at_pts(&self, segment: Option<&Segment>, pts_ns: u64) {
            if let Some(position) = &*self.0.lock().expect("played position lock") {
                position.set_at_pts(segment, pts_ns);
            }
        }

        fn forget(&self) {
            if let Some(position) = &*self.0.lock().expect("played position lock") {
                position.forget();
            }
        }
    }

    #[derive(Debug, Clone, Default)]
    pub(crate) struct PendingFlushes(Arc<AtomicU64>);

    impl PendingFlushes {
        async fn send(&self, link: &WorkerLink<DeviceCmd>, err: G2gError) -> Result<(), G2gError> {
            self.0.fetch_add(1, Ordering::AcqRel);
            link.send(DeviceCmd::Flush, err).await
        }

        fn pending(&self) -> bool {
            self.0.load(Ordering::Acquire) > 0
        }
    }

    const DEVICE_OPEN_TIMEOUT: Duration = Duration::from_secs(5);

    struct RunningWorker {
        link: WorkerLink<DeviceCmd>,
        geometry: PcmGeometry,
    }

    type SpawnWorker = Box<
        dyn FnMut(
                String,
                PlayoutGate,
                SyncSender<Result<(), G2gError>>,
            ) -> Result<WorkerLink<DeviceCmd>, G2gError>
            + Send,
    >;

    struct WorkerSpawn {
        geometry: PcmGeometry,
        spawn: SpawnWorker,
    }

    // a worker still playing the samples of caps that have changed since
    struct ReplacedWorker {
        worker: RunningWorker,
        held: Vec<DeviceCmd>,
    }

    pub(crate) struct PlayoutLink {
        worker: Option<RunningWorker>,
        replaced: Option<ReplacedWorker>,
        // what opens the device again for a seek after the end of the stream shut it
        worker_spawn: Option<WorkerSpawn>,
        pending_flushes: PendingFlushes,
        played_position: PlayedPosition,
        start: PlayoutStart,
        worker_error: G2gError,
    }

    impl core::fmt::Debug for PlayoutLink {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("PlayoutLink")
                .field("running", &self.is_running())
                .finish_non_exhaustive()
        }
    }

    impl PlayoutLink {
        pub(crate) fn new(worker_error: G2gError) -> Self {
            Self {
                worker: None,
                replaced: None,
                worker_spawn: None,
                pending_flushes: PendingFlushes::default(),
                played_position: PlayedPosition::default(),
                start: PlayoutStart::default(),
                worker_error,
            }
        }

        pub(crate) fn is_running(&self) -> bool {
            self.worker
                .as_ref()
                .is_some_and(|worker| worker.link.is_running())
        }

        pub(crate) fn set_clock_sync(&mut self, sync: ClockSync) {
            self.start.set_clock_sync(sync);
        }

        pub(crate) fn set_segment(&mut self, segment: Segment) {
            self.start.set_segment(segment);
        }

        pub(crate) fn latency(&self) -> LatencyReport {
            self.start.pacer.latency()
        }

        pub(crate) fn set_property(
            &mut self,
            name: &str,
            value: &PropValue,
        ) -> Option<Result<(), PropError>> {
            if name != PROCESSING_DEADLINE_PROPERTY.name {
                return None;
            }
            self.start.pacer.set_property(name, value)
        }

        pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
            if name != PROCESSING_DEADLINE_PROPERTY.name {
                return None;
            }
            self.start.pacer.get_property(name)
        }

        // without a clock the worker never learns when a sample plays
        pub(crate) fn adopt_position(&mut self, position: SinkPosition) -> Option<SinkPosition> {
            if !self.start.pacer.is_paced() {
                return Some(position);
            }
            self.played_position.adopt(position);
            None
        }

        pub(crate) fn open<Device, Open, Play>(
            &mut self,
            thread_name: &str,
            caps: &Caps,
            output: &mut OutputDevice,
            fallback: DeviceFallback,
            open: Open,
            play: Play,
        ) -> Result<(), G2gError>
        where
            Open: FnMut(&str) -> Result<Device, G2gError> + Clone + Send + 'static,
            Play: FnMut(Device, &CommandReceiver<DeviceCmd>, &mut PlayoutGate) -> PlayEnd
                + Clone
                + Send
                + 'static,
        {
            let geometry = PcmGeometry::of(caps)?;
            self.replace_worker();
            let thread_name = String::from(thread_name);
            let spawn = move |device: String, gate: PlayoutGate, ready: SyncSender<_>| {
                let (fallback, open, play) = (fallback.clone(), open.clone(), play.clone());
                WorkerLink::spawn(&thread_name, move |rx| {
                    run_device_worker(device, rx, gate, fallback, ready, open, play);
                })
            };
            self.worker_spawn = Some(WorkerSpawn {
                geometry,
                spawn: Box::new(spawn),
            });
            // the next buffer opens the device once the replaced worker has played out
            if self.replaced.is_some() {
                return Ok(());
            }
            self.start_worker(output)
        }

        fn replace_worker(&mut self) {
            let Some(worker) = self.worker.take() else {
                return;
            };
            if !self.start.started && self.start.held.is_empty() {
                return;
            }
            let held = self.start.take_held();
            self.start.started = false;
            self.start.stream_end = None;
            self.replaced = Some(ReplacedWorker { worker, held });
        }

        async fn finish_replaced(&mut self) -> Result<(), G2gError> {
            let Some(ReplacedWorker { mut worker, held }) = self.replaced.take() else {
                return Ok(());
            };
            for cmd in held {
                worker.link.send(cmd, self.worker_error.clone()).await?;
            }
            let error = self.worker_error.clone();
            worker.link.finish(DeviceCmd::Shutdown, error).await
        }

        fn start_worker(&mut self, output: &mut OutputDevice) -> Result<(), G2gError> {
            self.pending_flushes = PendingFlushes::default();
            let gate = PlayoutGate::new(self.pending_flushes.clone(), self.played_position.clone());
            let worker_spawn = self.worker_spawn.as_mut().ok_or(G2gError::NotConfigured)?;
            let (ready_tx, ready_rx) = mpsc::sync_channel(1);
            let link = (worker_spawn.spawn)(String::from(output.name()), gate, ready_tx)?;
            let geometry = worker_spawn.geometry;
            // a host with no audio device fails here instead of dropping audio
            match ready_rx.recv_timeout(DEVICE_OPEN_TIMEOUT) {
                Ok(Ok(())) => {}
                Ok(Err(error)) => return Err(error),
                Err(_) => return Err(self.worker_error.clone()),
            }
            output.opened();
            self.worker = Some(RunningWorker { link, geometry });
            Ok(())
        }

        pub(crate) async fn send(
            &mut self,
            frame: Frame,
            output: &mut OutputDevice,
        ) -> Result<(), G2gError> {
            self.finish_replaced().await?;
            if self.worker.is_none() {
                self.start_worker(output)?;
            }
            let worker = self.worker.as_ref().expect("started above");
            if let Some(device) = output.take_switch() {
                let switch = DeviceCmd::SwitchDevice(device);
                worker.link.send(switch, self.worker_error.clone()).await?;
            }
            let error = self.worker_error.clone();
            self.start
                .send(&worker.link, frame, worker.geometry, error)
                .await
        }

        pub(crate) async fn flush(&mut self) -> Result<(), G2gError> {
            self.played_position.forget();
            if let Some(replaced) = self.replaced.take() {
                let error = self.worker_error.clone();
                self.pending_flushes
                    .send(&replaced.worker.link, error)
                    .await?;
            }
            let Some(worker) = self.worker.as_ref() else {
                self.worker_spawn.as_ref().ok_or(G2gError::NotConfigured)?;
                self.start.reset();
                return Ok(());
            };
            let error = self.worker_error.clone();
            self.start
                .flush(&worker.link, &self.pending_flushes, error)
                .await
        }

        pub(crate) async fn finish(&mut self) -> Result<(), G2gError> {
            self.finish_replaced().await?;
            let Some(mut worker) = self.worker.take() else {
                return Ok(());
            };
            let error = self.worker_error.clone();
            self.start.send_held(&worker.link, error.clone()).await?;
            worker.link.finish(DeviceCmd::Shutdown, error).await
        }
    }

    const COMMAND_CHECK_INTERVAL: Duration = Duration::from_millis(10);

    // thread::sleep wakes up to a scheduler tick late
    const START_LATENESS_KEPT_NS: u64 = 5_000_000;

    // pipewire-alsa's delay jumps by a quantum and stalls for a few milliseconds after an unpause
    const RESYNC_SETTLE_NS: u64 = 100_000_000;
    // alsa delay readings through pipewire jitter by about nine milliseconds
    const RESYNC_TOLERANCE_NS: i128 = 10_000_000;

    // a long gap plays as several buffers of silence
    const SILENCE_BUFFER_NS: u64 = 1_000_000_000;

    #[derive(Debug, Clone, Copy)]
    struct Resync {
        at_ns: u64,
        tolerance_ns: i128,
    }

    impl Resync {
        fn once_settled(sync: &ClockSync, tolerance_ns: i128) -> Self {
            Self {
                at_ns: sync.now_ns() + RESYNC_SETTLE_NS,
                tolerance_ns,
            }
        }
    }

    pub(crate) trait PausableDevice {
        fn pause(&mut self) -> Result<(), G2gError>;
        fn resume(&mut self) -> Result<(), G2gError>;
        fn still_playing_after_pause_ns(&self) -> Result<u64, G2gError>;
        fn delay_ns(&self) -> Result<u64, G2gError>;
    }

    #[derive(Debug, Clone, Copy)]
    struct Timeline {
        // clock time minus pts of audio that plays on time
        offset_ns: i128,
        paused_total_ns: u64,
        segment: Option<Segment>,
        geometry: PcmGeometry,
    }

    impl Timeline {
        fn from_start(start: &StartAt, pts_ns: u64) -> Self {
            Self {
                offset_ns: i128::from(start.deadline_ns) - i128::from(pts_ns),
                paused_total_ns: start.paused_total_ns,
                segment: start.segment,
                geometry: start.geometry,
            }
        }

        fn offset_now_ns(&self, sync: &ClockSync) -> i128 {
            self.offset_ns + i128::from(sync.paused_total_ns().saturating_sub(self.paused_total_ns))
        }
    }

    pub(crate) struct PlayoutGate {
        pending_flushes: PendingFlushes,
        played_position: PlayedPosition,
        start: Option<StartAt>,
        sync: Option<ClockSync>,
        timeline: Option<Timeline>,
        retime: Option<Retime>,
        handed_out_end_pts_ns: i128,
        resync: Option<Resync>,
        // positive drops that much audio from the next buffer, negative plays that much silence first
        correction_ns: i128,
        // commands received while waiting on a start or a pause, played back in order
        backlog: VecDeque<DeviceCmd>,
        disconnected: bool,
    }

    impl PlayoutGate {
        pub(crate) fn new(
            pending_flushes: PendingFlushes,
            played_position: PlayedPosition,
        ) -> Self {
            Self {
                pending_flushes,
                played_position,
                start: None,
                sync: None,
                timeline: None,
                retime: None,
                handed_out_end_pts_ns: 0,
                resync: None,
                correction_ns: 0,
                backlog: VecDeque::new(),
                disconnected: false,
            }
        }

        pub(crate) fn recv(
            &mut self,
            rx: &CommandReceiver<DeviceCmd>,
        ) -> Result<Option<DeviceStep>, RecvError> {
            if self.disconnected {
                return Err(RecvError);
            }
            let cmd = match self.backlog.pop_front() {
                Some(cmd) => cmd,
                None => rx.recv()?,
            };
            Ok(self.admit(cmd, rx))
        }

        #[cfg(all(target_os = "windows", feature = "wasapi-sink"))]
        pub(crate) fn recv_timeout(
            &mut self,
            rx: &CommandReceiver<DeviceCmd>,
            timeout: Duration,
        ) -> Result<Option<DeviceStep>, RecvTimeoutError> {
            if self.disconnected {
                return Err(RecvTimeoutError::Disconnected);
            }
            let cmd = match self.backlog.pop_front() {
                Some(cmd) => cmd,
                None => rx.recv_timeout(timeout)?,
            };
            Ok(self.admit(cmd, rx))
        }

        #[cfg(not(target_os = "windows"))]
        pub(crate) fn play_in_slices<Device: PausableDevice>(
            &mut self,
            rx: &CommandReceiver<DeviceCmd>,
            pcm: &[u8],
            geometry: PcmGeometry,
            device: &mut Device,
            mut write: impl FnMut(&mut Device, &[u8]) -> Result<(), G2gError>,
        ) -> Result<(), G2gError> {
            self.resync_if_dry(device)?;
            let mut unwritten = pcm.len();
            for slice in geometry.pause_check_slices(pcm) {
                let unwritten_ns = geometry.bytes_to_ns(unwritten);
                self.publish_played_position(device, unwritten_ns)?;
                self.pause_or_resync(rx, device, unwritten_ns)?;
                if self.discards_queued_audio() {
                    break;
                }
                write(device, slice)?;
                unwritten -= slice.len();
            }
            Ok(())
        }

        // a device that played out everything before more samples came plays those late
        pub(crate) fn resync_if_dry(
            &mut self,
            device: &impl PausableDevice,
        ) -> Result<(), G2gError> {
            let Some(sync) = &self.sync else {
                return Ok(());
            };
            if self.resync.is_none() && device.delay_ns()? == 0 {
                self.resync = Some(Resync::once_settled(sync, ALIGNMENT_THRESHOLD_NS));
            }
            Ok(())
        }

        // returns whether the device was paused
        pub(crate) fn pause_or_resync(
            &mut self,
            rx: &CommandReceiver<DeviceCmd>,
            device: &mut impl PausableDevice,
            unwritten_ns: u64,
        ) -> Result<bool, G2gError> {
            let Some(sync) = self.sync.clone() else {
                return Ok(false);
            };
            if self.discards_queued_audio() {
                return Ok(false);
            }
            if sync.is_playing() {
                self.resync(&sync, device, unwritten_ns)?;
                return Ok(false);
            }
            let paused_total_ns = sync.paused_total_ns();
            device.pause()?;
            let stopped_at_ns = sync.now_ns() + device.still_playing_after_pause_ns()?;
            while !sync.is_playing() && !self.discards_queued_audio() {
                self.wait_for_command(rx, COMMAND_CHECK_INTERVAL);
            }
            if sync.is_stopped() {
                return Ok(true);
            }
            // the audio played after the pipeline paused is made up by staying stopped that much longer
            let resume_at_ns =
                stopped_at_ns + sync.paused_total_ns().saturating_sub(paused_total_ns);
            while !self.discards_queued_audio() {
                let now_ns = sync.now_ns();
                if now_ns >= resume_at_ns {
                    break;
                }
                let wait = Duration::from_nanos(resume_at_ns - now_ns);
                self.wait_for_command(rx, wait.min(COMMAND_CHECK_INTERVAL));
            }
            device.resume()?;
            self.resync = Some(Resync::once_settled(&sync, RESYNC_TOLERANCE_NS));
            Ok(true)
        }

        fn resync(
            &mut self,
            sync: &ClockSync,
            device: &impl PausableDevice,
            unwritten_ns: u64,
        ) -> Result<(), G2gError> {
            let (Some(resync), Some(timeline)) = (self.resync, self.timeline) else {
                return Ok(());
            };
            let now_ns = sync.now_ns();
            if now_ns < resync.at_ns {
                return Ok(());
            }
            self.resync = None;
            let playing_pts_ns = self.playing_pts_ns(device, unwritten_ns)?;
            let late_ns = i128::from(now_ns) - playing_pts_ns - timeline.offset_now_ns(sync);
            if late_ns.abs() > resync.tolerance_ns {
                self.correction_ns = late_ns;
            }
            Ok(())
        }

        fn playing_pts_ns(
            &self,
            device: &impl PausableDevice,
            unwritten_ns: u64,
        ) -> Result<i128, G2gError> {
            let not_yet_played_ns = unwritten_ns + device.delay_ns()?;
            Ok(self.handed_out_end_pts_ns - i128::from(not_yet_played_ns))
        }

        pub(crate) fn publish_played_position(
            &self,
            device: &impl PausableDevice,
            unwritten_ns: u64,
        ) -> Result<(), G2gError> {
            let Some(timeline) = self.timeline else {
                return Ok(());
            };
            if self.discards_queued_audio() {
                return Ok(());
            }
            let Ok(playing_pts_ns) = u64::try_from(self.playing_pts_ns(device, unwritten_ns)?)
            else {
                return Ok(());
            };
            self.played_position
                .set_at_pts(timeline.segment.as_ref(), playing_pts_ns);
            Ok(())
        }

        // a pending flush, a closed queue or a stopped pipeline means the rest of the buffer being played must not play
        pub(crate) fn discards_queued_audio(&self) -> bool {
            self.pending_flushes.pending()
                || self.disconnected
                || self.sync.as_ref().is_some_and(ClockSync::is_stopped)
        }

        fn wait_for_command(&mut self, rx: &CommandReceiver<DeviceCmd>, timeout: Duration) {
            match rx.recv_timeout(timeout) {
                Ok(cmd) => self.backlog.push_back(cmd),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => self.disconnected = true,
            }
        }

        fn admit(&mut self, cmd: DeviceCmd, rx: &CommandReceiver<DeviceCmd>) -> Option<DeviceStep> {
            match cmd {
                // samples queued ahead of a flush belong to the position before a seek
                DeviceCmd::Samples(_) | DeviceCmd::StartAt(_) | DeviceCmd::Retime(_)
                    if self.pending_flushes.pending() =>
                {
                    None
                }
                DeviceCmd::Flush => {
                    self.pending_flushes.0.fetch_sub(1, Ordering::AcqRel);
                    self.start = None;
                    self.retime = None;
                    self.timeline = None;
                    self.resync = None;
                    self.correction_ns = 0;
                    Some(DeviceStep::Flush)
                }
                DeviceCmd::StartAt(start) => {
                    self.sync = Some(start.sync.clone());
                    self.start = Some(start);
                    None
                }
                // nothing has played yet, so the samples after this start the stream
                DeviceCmd::Retime(retime) if self.start.is_some() => {
                    self.start = Some(retime.start);
                    None
                }
                DeviceCmd::Retime(retime) => {
                    self.retime = Some(retime);
                    None
                }
                DeviceCmd::Samples(frame) => {
                    let frame = self.start_playing(frame, rx)?;
                    self.apply_retime(frame.timing.pts_ns);
                    if let Some(silence) = self.long_silence_before(&frame) {
                        self.backlog.push_front(DeviceCmd::Samples(frame));
                        return Some(DeviceStep::Samples(silence));
                    }
                    if let Some(timeline) = self.timeline {
                        self.handed_out_end_pts_ns = i128::from(frame.timing.pts_ns)
                            + i128::from(timeline.geometry.duration_ns(&frame));
                    }
                    self.correct(frame).map(DeviceStep::Samples)
                }
                DeviceCmd::SwitchDevice(device) => Some(DeviceStep::SwitchDevice(device)),
                DeviceCmd::Shutdown => Some(DeviceStep::Shutdown),
            }
        }

        fn apply_retime(&mut self, pts_ns: u64) {
            let Some(Retime { start, gap_ns }) = self.retime.take() else {
                return;
            };
            self.timeline = Some(Timeline::from_start(&start, pts_ns));
            if gap_ns == 0 {
                return;
            }
            // a device that ran dry in the gap has already been silent for part of it
            let until_due_ns = start
                .deadline_after_pauses_ns()
                .saturating_sub(start.sync.now_ns());
            self.correction_ns -= gap_ns.min(i128::from(until_due_ns));
            self.resync = Some(Resync::once_settled(&start.sync, ALIGNMENT_THRESHOLD_NS));
        }

        fn long_silence_before(&mut self, frame: &Frame) -> Option<Frame> {
            let timeline = self.timeline?;
            let step_ns = i128::from(SILENCE_BUFFER_NS);
            if self.correction_ns >= -step_ns {
                return None;
            }
            let silence_start_ns = i128::from(frame.timing.pts_ns) + self.correction_ns;
            self.correction_ns += step_ns;
            self.handed_out_end_pts_ns = silence_start_ns + step_ns;
            let pts_ns = u64::try_from(silence_start_ns).unwrap_or(0);
            Some(timeline.geometry.silence_frame(pts_ns, SILENCE_BUFFER_NS))
        }

        fn start_playing(
            &mut self,
            frame: Frame,
            rx: &CommandReceiver<DeviceCmd>,
        ) -> Option<Frame> {
            let Some(start) = self.start.take() else {
                return Some(frame);
            };
            loop {
                if self.discards_queued_audio() {
                    return None;
                }
                let now_ns = start.sync.now_ns();
                let left =
                    Duration::from_nanos(start.deadline_after_pauses_ns().saturating_sub(now_ns));
                if left.is_zero() && start.sync.is_playing() {
                    break;
                }
                let wait = match left.is_zero() {
                    true => COMMAND_CHECK_INTERVAL,
                    false => left.min(COMMAND_CHECK_INTERVAL),
                };
                self.wait_for_command(rx, wait);
            }
            let deadline_ns = start.deadline_after_pauses_ns();
            let now_ns = start.sync.now_ns();
            self.timeline = Some(Timeline::from_start(&start, frame.timing.pts_ns));
            self.resync = Some(Resync::once_settled(&start.sync, RESYNC_TOLERANCE_NS));
            let late_ns = now_ns.saturating_sub(deadline_ns);
            if late_ns < START_LATENESS_KEPT_NS {
                return Some(frame);
            }
            let duration_ns = start.geometry.duration_ns(&frame);
            let trimmed = start.geometry.trim_front(frame, late_ns);
            if trimmed.is_none() {
                // the next buffer starts where this one ended
                self.start = Some(StartAt {
                    deadline_ns: start.deadline_ns + duration_ns,
                    ..start
                });
            }
            trimmed
        }

        fn correct(&mut self, frame: Frame) -> Option<Frame> {
            let Some(timeline) = self.timeline else {
                return Some(frame);
            };
            let correction_ns = self.correction_ns;
            if correction_ns < 0 {
                self.correction_ns = 0;
                return timeline
                    .geometry
                    .prepend_silence(frame, correction_ns.unsigned_abs() as u64);
            }
            let duration_ns = timeline.geometry.duration_ns(&frame);
            let trimmed = timeline.geometry.trim_front(frame, correction_ns as u64);
            self.correction_ns = match trimmed {
                Some(_) => 0,
                None => correction_ns - i128::from(duration_ns),
            };
            trimmed
        }
    }

    struct NoDevice;

    impl PausableDevice for NoDevice {
        fn pause(&mut self) -> Result<(), G2gError> {
            Ok(())
        }

        fn resume(&mut self) -> Result<(), G2gError> {
            Ok(())
        }

        fn still_playing_after_pause_ns(&self) -> Result<u64, G2gError> {
            Ok(0)
        }

        fn delay_ns(&self) -> Result<u64, G2gError> {
            Ok(0)
        }
    }

    pub(crate) enum PlayEnd {
        Shutdown,
        SwitchDevice(String),
        Failed(G2gError),
    }

    #[derive(Debug, Clone)]
    pub(crate) struct DeviceFallback {
        continue_on_error: bool,
        bus: Option<BusHandle>,
        bytes_per_second: u64,
        // the sink's own playout counter, advanced in the sink's unit while no device plays
        rendered: Arc<AtomicU64>,
        bytes_per_rendered_unit: u64,
    }

    impl OutputDevice {
        pub(crate) fn fallback(
            &self,
            bytes_per_second: u64,
            rendered: Arc<AtomicU64>,
            bytes_per_rendered_unit: u64,
        ) -> DeviceFallback {
            DeviceFallback {
                continue_on_error: self.continue_on_error,
                bus: self.bus.clone(),
                bytes_per_second,
                rendered,
                bytes_per_rendered_unit,
            }
        }
    }

    pub(crate) fn run_device_worker<Device>(
        first_device: String,
        rx: CommandReceiver<DeviceCmd>,
        mut gate: PlayoutGate,
        fallback: DeviceFallback,
        ready: SyncSender<Result<(), G2gError>>,
        mut open: impl FnMut(&str) -> Result<Device, G2gError>,
        mut play: impl FnMut(Device, &CommandReceiver<DeviceCmd>, &mut PlayoutGate) -> PlayEnd,
    ) {
        let mut ready = Some(ready);
        let mut device = first_device;
        loop {
            let end = match open(&device) {
                Ok(opened) => {
                    if let Some(ready) = ready.take() {
                        let _ = ready.send(Ok(()));
                    }
                    play(opened, &rx, &mut gate)
                }
                Err(error) => PlayEnd::Failed(error),
            };
            let error = match end {
                PlayEnd::Shutdown => return,
                PlayEnd::SwitchDevice(next) => {
                    device = next;
                    continue;
                }
                PlayEnd::Failed(error) => error,
            };
            if !fallback.continue_on_error {
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Err(error));
                }
                return;
            }
            report_on(fallback.bus.as_ref(), error);
            if let Some(ready) = ready.take() {
                let _ = ready.send(Ok(()));
            }
            match play_without_device(&rx, &mut gate, &fallback) {
                Some(next) => device = next,
                None => return,
            }
        }
    }

    fn play_without_device(
        rx: &CommandReceiver<DeviceCmd>,
        gate: &mut PlayoutGate,
        fallback: &DeviceFallback,
    ) -> Option<String> {
        let mut first_sample_at: Option<Instant> = None;
        let mut consumed_bytes = 0u64;
        loop {
            match gate.recv(rx) {
                Ok(None | Some(DeviceStep::Flush)) => {}
                Ok(Some(DeviceStep::Samples(frame))) => {
                    gate.resync_if_dry(&NoDevice).ok()?;
                    let bytes = payload_len(&frame)? as u64;
                    let unconsumed_ns = (u128::from(bytes) * 1_000_000_000
                        / u128::from(fallback.bytes_per_second))
                        as u64;
                    gate.publish_played_position(&NoDevice, unconsumed_ns)
                        .ok()?;
                    if gate
                        .pause_or_resync(rx, &mut NoDevice, unconsumed_ns)
                        .ok()?
                    {
                        first_sample_at = None;
                        consumed_bytes = 0;
                    }
                    if gate.discards_queued_audio() {
                        continue;
                    }
                    let started = *first_sample_at.get_or_insert_with(Instant::now);
                    consumed_bytes += bytes;
                    fallback
                        .rendered
                        .fetch_add(bytes / fallback.bytes_per_rendered_unit, Ordering::Relaxed);
                    let due_ns = u128::from(consumed_bytes) * 1_000_000_000
                        / u128::from(fallback.bytes_per_second);
                    let due = started + Duration::from_nanos(due_ns as u64);
                    if let Some(wait) = due.checked_duration_since(Instant::now()) {
                        thread::sleep(wait);
                    }
                }
                Ok(Some(DeviceStep::SwitchDevice(next))) => return Some(next),
                Ok(Some(DeviceStep::Shutdown)) | Err(_) => return None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::device_worker::*;
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc::{sync_channel, Receiver};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use crate::audioworker::{command_queue, WorkerLink};
    use alloc::vec::Vec;
    use g2g_core::bus::Bus;
    use g2g_core::frame::Frame;

    const BYTES_PER_SECOND: u64 = 48_000 * 4;

    fn samples(bytes: usize) -> DeviceCmd {
        DeviceCmd::Samples(Frame::from_system_bytes(
            alloc::vec![0u8; bytes],
            Default::default(),
            0,
        ))
    }

    // the device boundary: records which device each buffer reached, and refuses names starting with "missing"
    fn spawn_worker(
        output: &OutputDevice,
        rendered: Arc<AtomicU64>,
        played: Arc<Mutex<Vec<String>>>,
    ) -> (
        std::sync::mpsc::SyncSender<DeviceCmd>,
        Receiver<Result<(), G2gError>>,
        std::thread::JoinHandle<()>,
    ) {
        let (tx, rx) = command_queue();
        let (ready_tx, ready_rx) = sync_channel(1);
        let fallback = output.fallback(BYTES_PER_SECOND, rendered, 1);
        let first = String::from(output.name());
        let worker = std::thread::spawn(move || {
            run_device_worker(
                first,
                rx,
                PlayoutGate::new(PendingFlushes::default(), PlayedPosition::default()),
                fallback,
                ready_tx,
                |device| match device.starts_with("missing") {
                    true => Err(G2gError::Hardware(g2g_core::HardwareError::Alsa(-2))),
                    false => Ok(String::from(device)),
                },
                |device, rx, gate| loop {
                    match gate.recv(rx) {
                        Ok(None | Some(DeviceStep::Flush)) => {}
                        Ok(Some(DeviceStep::Samples(_))) => {
                            played.lock().unwrap().push(device.clone())
                        }
                        Ok(Some(DeviceStep::SwitchDevice(next))) => {
                            return PlayEnd::SwitchDevice(next)
                        }
                        Ok(Some(DeviceStep::Shutdown)) | Err(_) => return PlayEnd::Shutdown,
                    }
                },
            );
        });
        (tx, ready_rx, worker)
    }

    #[test]
    fn setting_the_device_while_playing_switches_once_in_order() {
        let mut output = OutputDevice::new("device", "first");
        let rendered = Arc::new(AtomicU64::new(0));
        let played = Arc::new(Mutex::new(Vec::new()));
        let (tx, ready, worker) = spawn_worker(&output, rendered, Arc::clone(&played));
        assert_eq!(ready.recv().unwrap(), Ok(()));
        output.opened();

        tx.send(samples(4)).unwrap();
        let same = PropValue::Str("first".into());
        assert_eq!(output.set_property("device", &same, true), Some(Ok(())));
        assert_eq!(output.take_switch(), None);
        let second = PropValue::Str("second".into());
        assert_eq!(output.set_property("device", &second, true), Some(Ok(())));
        let switch = output.take_switch().expect("a changed device switches");
        assert_eq!(output.take_switch(), None);
        tx.send(DeviceCmd::SwitchDevice(switch)).unwrap();
        tx.send(samples(4)).unwrap();
        tx.send(DeviceCmd::Shutdown).unwrap();
        worker.join().unwrap();

        assert_eq!(*played.lock().unwrap(), ["first", "second"]);
    }

    #[derive(Debug, PartialEq)]
    enum DeviceEvent {
        Samples { pts_ns: u64, len: usize },
        Flush,
    }

    type DeviceLog = Arc<Mutex<Vec<(DeviceEvent, Instant)>>>;

    fn spawn_recording_worker(
        pending_flushes: PendingFlushes,
        open: Receiver<()>,
    ) -> (WorkerLink<DeviceCmd>, DeviceLog) {
        let output = OutputDevice::new("device", "first");
        let fallback = output.fallback(BYTES_PER_SECOND, Arc::new(AtomicU64::new(0)), 1);
        let log = DeviceLog::default();
        let device_log = Arc::clone(&log);
        let (ready_tx, _ready_rx) = sync_channel(1);
        let link = WorkerLink::spawn("test-audio", move |rx| {
            run_device_worker(
                String::from("first"),
                rx,
                PlayoutGate::new(pending_flushes, PlayedPosition::default()),
                fallback,
                ready_tx,
                |device| {
                    open.recv().unwrap();
                    Ok(String::from(device))
                },
                |_, rx, gate| loop {
                    let event = match gate.recv(rx) {
                        Ok(None) => continue,
                        Ok(Some(DeviceStep::Samples(frame))) => DeviceEvent::Samples {
                            pts_ns: frame.timing.pts_ns,
                            len: frame.domain.as_system_slice().unwrap().len(),
                        },
                        Ok(Some(DeviceStep::Flush)) => DeviceEvent::Flush,
                        Ok(Some(DeviceStep::SwitchDevice(next))) => {
                            return PlayEnd::SwitchDevice(next)
                        }
                        Ok(Some(DeviceStep::Shutdown)) | Err(_) => return PlayEnd::Shutdown,
                    };
                    device_log.lock().unwrap().push((event, Instant::now()));
                },
            );
        })
        .unwrap();
        (link, log)
    }

    fn pcm_frame(pts_ns: u64, bytes: usize) -> Frame {
        let DeviceCmd::Samples(mut frame) = samples(bytes) else {
            unreachable!("samples builds a Samples command")
        };
        frame.timing.pts_ns = pts_ns;
        frame
    }

    const STEREO_S16_RATE: u32 = 48_000;
    const STEREO_S16_BYTES_PER_FRAME: usize = 4;

    fn stereo_s16_caps() -> g2g_core::Caps {
        g2g_core::Caps::Audio {
            format: g2g_core::AudioFormat::PcmS16Le,
            channels: 2,
            sample_rate: STEREO_S16_RATE,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    fn stereo_s16() -> PcmGeometry {
        PcmGeometry::of(&stereo_s16_caps()).unwrap()
    }

    fn err() -> G2gError {
        G2gError::Hardware(g2g_core::HardwareError::Alsa(-1))
    }

    fn events(log: &DeviceLog) -> Vec<DeviceEvent> {
        log.lock()
            .unwrap()
            .drain(..)
            .map(|(event, _)| event)
            .collect()
    }

    #[test]
    fn samples_queued_before_a_flush_never_play() {
        const BEFORE_FLUSH: usize = 4;
        const AFTER_FLUSH: usize = 8;
        let pending_flushes = PendingFlushes::default();
        // the device opens only once the samples and the flush are queued behind it
        let (open_tx, open_rx) = sync_channel::<()>(1);
        let (mut link, log) = spawn_recording_worker(pending_flushes.clone(), open_rx);
        let mut start = PlayoutStart::default();
        g2g_core::runtime::block_on(async {
            for _ in 0..2 {
                let frame = pcm_frame(0, BEFORE_FLUSH);
                start.send(&link, frame, stereo_s16(), err()).await.unwrap();
            }
            start.flush(&link, &pending_flushes, err()).await.unwrap();
            let frame = pcm_frame(0, AFTER_FLUSH);
            start.send(&link, frame, stereo_s16(), err()).await.unwrap();
            open_tx.send(()).unwrap();
            link.finish(DeviceCmd::Shutdown, err()).await.unwrap();
        });

        assert_eq!(
            events(&log),
            [
                DeviceEvent::Flush,
                DeviceEvent::Samples {
                    pts_ns: 0,
                    len: AFTER_FLUSH
                }
            ]
        );
    }

    #[test]
    fn a_preroll_buffer_waits_for_the_play_edge_then_its_deadline() {
        const BUFFER_BYTES: usize = 4_800;
        const START_DELAY_NS: u64 = 50_000_000;
        let clock: Arc<dyn g2g_core::PipelineClock + Send + Sync> =
            Arc::new(g2g_core::MonotonicClock);
        let anchor = g2g_core::clock::PlayAnchor::new();
        let mut start = PlayoutStart::default();
        start.set_clock_sync(g2g_core::ClockSync::with_play_anchor(
            Arc::clone(&clock),
            0,
            anchor.clone(),
        ));
        start.set_segment(g2g_core::Segment::new());
        let (open_tx, open_rx) = sync_channel::<()>(1);
        open_tx.send(()).unwrap();
        let (mut link, log) = spawn_recording_worker(PendingFlushes::default(), open_rx);
        let geometry = stereo_s16();
        let preroll = pcm_frame(0, BUFFER_BYTES);
        let next_pts = crate::audioconvert::samples_to_ns(
            (BUFFER_BYTES / STEREO_S16_BYTES_PER_FRAME) as u64,
            STEREO_S16_RATE,
        );
        let stamped_at = g2g_core::runtime::block_on(async {
            start.send(&link, preroll, geometry, err()).await.unwrap();
            std::thread::sleep(Duration::from_nanos(START_DELAY_NS));
            assert!(
                events(&log).is_empty(),
                "a preroll buffer played before Playing"
            );

            let stamped_at = Instant::now();
            anchor.stamp(clock.now_ns() + START_DELAY_NS);
            let next = pcm_frame(next_pts, BUFFER_BYTES);
            start.send(&link, next, geometry, err()).await.unwrap();
            link.finish(DeviceCmd::Shutdown, err()).await.unwrap();
            stamped_at
        });

        let log = log.lock().unwrap();
        let played: Vec<&DeviceEvent> = log.iter().map(|(event, _)| event).collect();
        assert_eq!(
            played,
            [
                &DeviceEvent::Samples {
                    pts_ns: 0,
                    len: BUFFER_BYTES
                },
                &DeviceEvent::Samples {
                    pts_ns: next_pts,
                    len: BUFFER_BYTES
                }
            ]
        );
        assert!(log[0].1 >= stamped_at + Duration::from_nanos(START_DELAY_NS));
    }

    #[test]
    fn a_buffer_starting_part_of_a_sample_before_the_segment_waits_for_its_deadline() {
        // a seek target between two samples at 48 kHz
        const SEGMENT_START_NS: u64 = 1_000_010_000;
        const BUFFER_BYTES: usize = 4_800;
        const NOW_NS: u64 = 5_000_000_000;
        let manual = crate::testutil::ManualClock::default();
        manual.set(NOW_NS);
        let anchor = g2g_core::clock::PlayAnchor::new();
        let mut start = PlayoutStart::default();
        start.set_clock_sync(g2g_core::ClockSync::with_play_anchor(
            Arc::new(manual),
            0,
            anchor.clone(),
        ));
        start.set_segment(g2g_core::Segment::for_flush_seek(
            &g2g_core::Seek::flush_to(SEGMENT_START_NS),
            None,
        ));
        let (open_tx, open_rx) = sync_channel::<()>(1);
        open_tx.send(()).unwrap();
        let (mut link, log) = spawn_recording_worker(PendingFlushes::default(), open_rx);
        let one_sample_ns = buffer_ns(STEREO_S16_BYTES_PER_FRAME);
        let frame = pcm_frame(SEGMENT_START_NS - one_sample_ns / 2, BUFFER_BYTES);
        g2g_core::runtime::block_on(async {
            start.send(&link, frame, stereo_s16(), err()).await.unwrap();
            anchor.stamp(NOW_NS);
            let next = pcm_frame(SEGMENT_START_NS + buffer_ns(BUFFER_BYTES), BUFFER_BYTES);
            start.send(&link, next, stereo_s16(), err()).await.unwrap();
            link.finish(DeviceCmd::Shutdown, err()).await.unwrap();
        });

        assert_eq!(
            events(&log)[0],
            DeviceEvent::Samples {
                pts_ns: SEGMENT_START_NS,
                len: BUFFER_BYTES
            },
            "the buffer played without a deadline"
        );
    }

    #[test]
    fn samples_past_their_start_are_dropped_from_the_front() {
        const BASE_NS: u64 = 1_000_000_000;
        const LATE_NS: u64 = 10_000_000;
        const BUFFER_BYTES: usize = 19_200;
        let manual = crate::testutil::ManualClock::default();
        manual.set(BASE_NS + LATE_NS);
        let anchor = g2g_core::clock::PlayAnchor::new();
        anchor.stamp(BASE_NS);
        let mut start = PlayoutStart::default();
        start.set_clock_sync(g2g_core::ClockSync::with_play_anchor(
            Arc::new(manual),
            0,
            anchor,
        ));
        start.set_segment(g2g_core::Segment::new());
        let (open_tx, open_rx) = sync_channel::<()>(1);
        open_tx.send(()).unwrap();
        let (mut link, log) = spawn_recording_worker(PendingFlushes::default(), open_rx);
        let geometry = stereo_s16();
        g2g_core::runtime::block_on(async {
            let frame = pcm_frame(0, BUFFER_BYTES);
            start.send(&link, frame, geometry, err()).await.unwrap();
            link.finish(DeviceCmd::Shutdown, err()).await.unwrap();
        });

        let late_bytes = crate::audioconvert::ns_to_samples(LATE_NS, STEREO_S16_RATE) as usize
            * STEREO_S16_BYTES_PER_FRAME;
        assert_eq!(
            events(&log),
            [DeviceEvent::Samples {
                pts_ns: LATE_NS,
                len: BUFFER_BYTES - late_bytes
            }]
        );
    }

    #[derive(Debug, PartialEq)]
    enum PauseEvent {
        Samples { pts_ns: u64, len: usize },
        Pause,
        Resume { at_ns: u64 },
    }

    // the device boundary: logs pauses, resumes and buffers, and reports the amounts the test sets
    struct RecordingDevice {
        log: Arc<Mutex<Vec<PauseEvent>>>,
        clock: crate::testutil::ManualClock,
        left_to_play_ns: u64,
        delay_ns: Arc<AtomicU64>,
    }

    impl PausableDevice for RecordingDevice {
        fn pause(&mut self) -> Result<(), G2gError> {
            self.log.lock().unwrap().push(PauseEvent::Pause);
            Ok(())
        }

        fn resume(&mut self) -> Result<(), G2gError> {
            let at_ns = g2g_core::PipelineClock::now_ns(&self.clock);
            self.log.lock().unwrap().push(PauseEvent::Resume { at_ns });
            Ok(())
        }

        fn still_playing_after_pause_ns(&self) -> Result<u64, G2gError> {
            Ok(self.left_to_play_ns)
        }

        fn delay_ns(&self) -> Result<u64, G2gError> {
            Ok(self.delay_ns.load(Ordering::SeqCst))
        }
    }

    fn spawn_pausing_worker(
        mut device: RecordingDevice,
        pending_flushes: PendingFlushes,
    ) -> WorkerLink<DeviceCmd> {
        let output = OutputDevice::new("device", "first");
        let fallback = output.fallback(BYTES_PER_SECOND, Arc::new(AtomicU64::new(0)), 1);
        let (ready_tx, _ready_rx) = sync_channel(1);
        WorkerLink::spawn("test-audio", move |rx| {
            run_device_worker(
                String::from("first"),
                rx,
                PlayoutGate::new(pending_flushes, PlayedPosition::default()),
                fallback,
                ready_tx,
                |_| Ok(()),
                |(), rx, gate| loop {
                    match gate.recv(rx) {
                        Ok(Some(DeviceStep::Samples(frame))) => {
                            gate.resync_if_dry(&device).unwrap();
                            gate.pause_or_resync(rx, &mut device, 0).unwrap();
                            let pts_ns = frame.timing.pts_ns;
                            let len = frame.domain.as_system_slice().unwrap().len();
                            let event = PauseEvent::Samples { pts_ns, len };
                            device.log.lock().unwrap().push(event);
                        }
                        Ok(None | Some(DeviceStep::Flush)) => {}
                        Ok(Some(DeviceStep::SwitchDevice(next))) => {
                            return PlayEnd::SwitchDevice(next)
                        }
                        Ok(Some(DeviceStep::Shutdown)) | Err(_) => return PlayEnd::Shutdown,
                    }
                },
            );
        })
        .unwrap()
    }

    fn playing_start(
        manual: &crate::testutil::ManualClock,
        anchor: &g2g_core::clock::PlayAnchor,
    ) -> PlayoutStart {
        let mut start = PlayoutStart::default();
        start.set_clock_sync(g2g_core::ClockSync::with_play_anchor(
            Arc::new(crate::testutil::ManualClock(Arc::clone(&manual.0))),
            0,
            anchor.clone(),
        ));
        start.set_segment(g2g_core::Segment::new());
        start
    }

    fn wait_for(log: &Mutex<Vec<PauseEvent>>, len: usize) {
        let started = Instant::now();
        while log.lock().unwrap().len() < len {
            assert!(started.elapsed() < Duration::from_secs(5), "{log:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn buffer_ns(bytes: usize) -> u64 {
        crate::audioconvert::samples_to_ns(
            (bytes / STEREO_S16_BYTES_PER_FRAME) as u64,
            STEREO_S16_RATE,
        )
    }

    #[test]
    fn a_pause_stops_the_device_until_play_plus_the_audio_it_played_past_the_pause() {
        const BASE_NS: u64 = 1_000_000_000;
        const PAUSED_AT_NS: u64 = BASE_NS + 100_000_000;
        const PAUSE_NS: u64 = 2_000_000_000;
        const LEFT_TO_PLAY_NS: u64 = 30_000_000;
        const BUFFER_BYTES: usize = 4_800;
        let manual = crate::testutil::ManualClock::default();
        manual.set(BASE_NS);
        let anchor = g2g_core::clock::PlayAnchor::new();
        anchor.stamp(BASE_NS);
        let mut start = playing_start(&manual, &anchor);
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut link = spawn_pausing_worker(
            RecordingDevice {
                log: Arc::clone(&log),
                clock: crate::testutil::ManualClock(Arc::clone(&manual.0)),
                left_to_play_ns: LEFT_TO_PLAY_NS,
                delay_ns: Arc::default(),
            },
            PendingFlushes::default(),
        );
        let geometry = stereo_s16();
        let next_pts = buffer_ns(BUFFER_BYTES);
        g2g_core::runtime::block_on(async {
            let first = pcm_frame(0, BUFFER_BYTES);
            start.send(&link, first, geometry, err()).await.unwrap();
            wait_for(&log, 1);

            manual.set(PAUSED_AT_NS);
            anchor.pause(PAUSED_AT_NS);
            let next = pcm_frame(next_pts, BUFFER_BYTES);
            start.send(&link, next, geometry, err()).await.unwrap();
            wait_for(&log, 2);

            let played_at_ns = PAUSED_AT_NS + PAUSE_NS;
            manual.set(played_at_ns);
            anchor.resume(played_at_ns);
            std::thread::sleep(Duration::from_millis(50));
            assert_eq!(
                log.lock().unwrap().len(),
                2,
                "resumed before the audio played past the pause was made up"
            );
            manual.set(played_at_ns + LEFT_TO_PLAY_NS);
            link.finish(DeviceCmd::Shutdown, err()).await.unwrap();
        });

        assert_eq!(
            *log.lock().unwrap(),
            [
                PauseEvent::Samples {
                    pts_ns: 0,
                    len: BUFFER_BYTES
                },
                PauseEvent::Pause,
                PauseEvent::Resume {
                    at_ns: PAUSED_AT_NS + PAUSE_NS + LEFT_TO_PLAY_NS
                },
                PauseEvent::Samples {
                    pts_ns: next_pts,
                    len: BUFFER_BYTES
                },
            ]
        );
    }

    #[test]
    fn audio_measured_late_against_the_clock_is_dropped_from_the_next_buffer() {
        const BASE_NS: u64 = 1_000_000_000;
        const BUFFER_BYTES: usize = 96_000;
        const LATE_NS: u64 = 30_000_000;
        const MEASURED_AFTER_NS: u64 = 150_000_000;
        let manual = crate::testutil::ManualClock::default();
        manual.set(BASE_NS);
        let anchor = g2g_core::clock::PlayAnchor::new();
        anchor.stamp(BASE_NS);
        let mut start = playing_start(&manual, &anchor);
        let log = Arc::new(Mutex::new(Vec::new()));
        let delay_ns = Arc::new(AtomicU64::new(0));
        let mut link = spawn_pausing_worker(
            RecordingDevice {
                log: Arc::clone(&log),
                clock: crate::testutil::ManualClock(Arc::clone(&manual.0)),
                left_to_play_ns: 0,
                delay_ns: Arc::clone(&delay_ns),
            },
            PendingFlushes::default(),
        );
        let geometry = stereo_s16();
        let buffer = buffer_ns(BUFFER_BYTES);
        g2g_core::runtime::block_on(async {
            start
                .send(&link, pcm_frame(0, BUFFER_BYTES), geometry, err())
                .await
                .unwrap();
            wait_for(&log, 1);

            // two buffers handed out, and the device still has to play everything after the late position
            manual.set(BASE_NS + MEASURED_AFTER_NS);
            let playing_pts = MEASURED_AFTER_NS - LATE_NS;
            delay_ns.store(2 * buffer - playing_pts, Ordering::SeqCst);
            start
                .send(&link, pcm_frame(buffer, BUFFER_BYTES), geometry, err())
                .await
                .unwrap();
            start
                .send(&link, pcm_frame(2 * buffer, BUFFER_BYTES), geometry, err())
                .await
                .unwrap();
            link.finish(DeviceCmd::Shutdown, err()).await.unwrap();
        });

        let late_bytes = crate::audioconvert::ns_to_samples(LATE_NS, STEREO_S16_RATE) as usize
            * STEREO_S16_BYTES_PER_FRAME;
        assert_eq!(
            log.lock().unwrap()[2],
            PauseEvent::Samples {
                pts_ns: 2 * buffer + LATE_NS,
                len: BUFFER_BYTES - late_bytes
            }
        );
    }

    // the device boundary: reports a fixed amount still to play and plays nothing
    #[cfg(not(target_os = "windows"))]
    struct DelayedDevice {
        delay_ns: u64,
    }

    #[cfg(not(target_os = "windows"))]
    impl PausableDevice for DelayedDevice {
        fn pause(&mut self) -> Result<(), G2gError> {
            Ok(())
        }

        fn resume(&mut self) -> Result<(), G2gError> {
            Ok(())
        }

        fn still_playing_after_pause_ns(&self) -> Result<u64, G2gError> {
            Ok(0)
        }

        fn delay_ns(&self) -> Result<u64, G2gError> {
            Ok(self.delay_ns)
        }
    }

    #[test]
    fn an_audio_sink_reports_its_processing_deadline_and_no_other_pacing_property() {
        let mut link = PlayoutLink::new(err());
        assert_eq!(
            link.latency().min_ns,
            g2g_core::BASE_SINK_PROCESSING_DEADLINE_NS
        );

        let deadline = PropValue::Uint(5_000_000);
        assert_eq!(
            link.set_property("processing-deadline", &deadline),
            Some(Ok(()))
        );
        assert_eq!(link.latency().min_ns, 5_000_000);
        assert_eq!(link.get_property("processing-deadline"), Some(deadline));
        assert_eq!(link.set_property("sync", &PropValue::Bool(false)), None);
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn an_adopted_position_is_the_sample_the_device_plays_now() {
        const BASE_NS: u64 = 1_000_000_000;
        // ten milliseconds, inside one of the slices a pause is checked between
        const BUFFER_BYTES: usize = 1_920;
        const DEVICE_DELAY_NS: u64 = 4_000_000;
        let manual = crate::testutil::ManualClock::default();
        manual.set(BASE_NS);
        let anchor = g2g_core::clock::PlayAnchor::new();
        anchor.stamp(BASE_NS);
        let mut link = PlayoutLink::new(err());
        link.set_clock_sync(g2g_core::ClockSync::with_play_anchor(
            Arc::new(crate::testutil::ManualClock(Arc::clone(&manual.0))),
            0,
            anchor.clone(),
        ));
        link.set_segment(g2g_core::Segment::new());
        let progress = g2g_core::progress::PipelineProgress::new();
        assert!(link.adopt_position(progress.sink_position()).is_none());
        let mut output = OutputDevice::new("device", "first");
        let fallback = output.fallback(BYTES_PER_SECOND, Arc::default(), 1);
        let geometry = stereo_s16();
        link.open(
            "test-audio",
            &stereo_s16_caps(),
            &mut output,
            fallback,
            |_| {
                Ok(DelayedDevice {
                    delay_ns: DEVICE_DELAY_NS,
                })
            },
            move |mut device, rx, gate| loop {
                match gate.recv(rx) {
                    Ok(Some(DeviceStep::Samples(frame))) => {
                        let pcm = frame.domain.as_system_slice().unwrap().to_vec();
                        gate.play_in_slices(rx, &pcm, geometry, &mut device, |_, _| Ok(()))
                            .unwrap();
                    }
                    Ok(None | Some(DeviceStep::Flush)) => {}
                    Ok(Some(DeviceStep::SwitchDevice(next))) => return PlayEnd::SwitchDevice(next),
                    Ok(Some(DeviceStep::Shutdown)) | Err(_) => return PlayEnd::Shutdown,
                }
            },
        )
        .unwrap();
        let buffer = buffer_ns(BUFFER_BYTES);
        g2g_core::runtime::block_on(async {
            for pts_ns in [0, buffer] {
                let frame = pcm_frame(pts_ns, BUFFER_BYTES);
                link.send(frame, &mut output).await.unwrap();
            }
            link.finish().await.unwrap();
        });

        // before the second buffer is written, the device holds the delay and the second buffer is still to come
        assert_eq!(progress.position(), Some(buffer - DEVICE_DELAY_NS));
    }

    #[test]
    fn a_flush_after_the_end_of_the_stream_plays_on_a_device_opened_again() {
        const BUFFER_BYTES: usize = 1_920;
        let opens = Arc::new(AtomicU64::new(0));
        let played = Arc::new(Mutex::new(Vec::new()));
        let mut link = PlayoutLink::new(err());
        let mut output = OutputDevice::new("device", "first");
        let fallback = output.fallback(BYTES_PER_SECOND, Arc::default(), 1);
        let opened = Arc::clone(&opens);
        let log = Arc::clone(&played);
        link.open(
            "test-audio",
            &stereo_s16_caps(),
            &mut output,
            fallback,
            move |_| {
                opened.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            move |(), rx, gate| loop {
                match gate.recv(rx) {
                    Ok(Some(DeviceStep::Samples(frame))) => {
                        log.lock().unwrap().push(frame.timing.pts_ns)
                    }
                    Ok(None | Some(DeviceStep::Flush)) => {}
                    Ok(Some(DeviceStep::SwitchDevice(next))) => return PlayEnd::SwitchDevice(next),
                    Ok(Some(DeviceStep::Shutdown)) | Err(_) => return PlayEnd::Shutdown,
                }
            },
        )
        .unwrap();
        let seek_target = buffer_ns(BUFFER_BYTES);
        g2g_core::runtime::block_on(async {
            link.send(pcm_frame(0, BUFFER_BYTES), &mut output)
                .await
                .unwrap();
            link.finish().await.unwrap();
            link.flush().await.unwrap();
            link.send(pcm_frame(seek_target, BUFFER_BYTES), &mut output)
                .await
                .unwrap();
            link.finish().await.unwrap();
        });

        assert_eq!(*played.lock().unwrap(), [0, seek_target]);
        assert_eq!(opens.load(Ordering::SeqCst), 2);
    }

    fn total_bytes(events: &[DeviceEvent]) -> usize {
        events
            .iter()
            .map(|event| match event {
                DeviceEvent::Samples { len, .. } => *len,
                _ => 0,
            })
            .sum()
    }

    // what a device was handed for `frames`, with a clock that stands at the first one's deadline
    fn handed_out(frames: Vec<(g2g_core::Segment, Frame)>) -> Vec<DeviceEvent> {
        const BASE_NS: u64 = 1_000_000_000;
        let manual = crate::testutil::ManualClock::default();
        manual.set(BASE_NS);
        let anchor = g2g_core::clock::PlayAnchor::new();
        anchor.stamp(BASE_NS);
        let mut start = playing_start(&manual, &anchor);
        let (open_tx, open_rx) = sync_channel::<()>(1);
        open_tx.send(()).unwrap();
        let (mut link, log) = spawn_recording_worker(PendingFlushes::default(), open_rx);
        g2g_core::runtime::block_on(async {
            for (segment, frame) in frames {
                start.set_segment(segment);
                start.send(&link, frame, stereo_s16(), err()).await.unwrap();
            }
            link.finish(DeviceCmd::Shutdown, err()).await.unwrap();
        });
        events(&log)
    }

    #[test]
    fn a_gap_in_the_timestamps_plays_as_silence() {
        const BUFFER_BYTES: usize = 4_800;
        // the second buffer opens after 2.5 seconds
        const GAP_END_NS: u64 = 2_500_000_000;
        const GAP_END_BYTES: usize = 120_000 * STEREO_S16_BYTES_PER_FRAME;
        let segment = g2g_core::Segment::new();
        let handed_out = handed_out(Vec::from([
            (segment, pcm_frame(0, BUFFER_BYTES)),
            (segment, pcm_frame(GAP_END_NS, BUFFER_BYTES)),
        ]));
        assert_eq!(total_bytes(&handed_out), GAP_END_BYTES + BUFFER_BYTES);
    }

    #[test]
    fn timestamps_that_go_back_drop_the_repeated_samples() {
        const BUFFER_BYTES: usize = 48_000;
        const REPEATED_BYTES: usize = 9_600;
        let segment = g2g_core::Segment::new();
        let second_pts = buffer_ns(BUFFER_BYTES - REPEATED_BYTES);
        let handed_out = handed_out(Vec::from([
            (segment, pcm_frame(0, BUFFER_BYTES)),
            (segment, pcm_frame(second_pts, BUFFER_BYTES)),
        ]));
        assert_eq!(total_bytes(&handed_out), 2 * BUFFER_BYTES - REPEATED_BYTES);
    }

    #[test]
    fn timestamps_rounded_to_a_millisecond_move_no_samples() {
        const BUFFER_BYTES: usize = 1_024 * STEREO_S16_BYTES_PER_FRAME;
        const NS_PER_MS: u64 = 1_000_000;
        const BUFFERS: u64 = 500;
        let segment = g2g_core::Segment::new();
        let frames = (0..BUFFERS)
            .map(|index| {
                let exact_ns = buffer_ns(BUFFER_BYTES) * index;
                let rounded_ns = exact_ns / NS_PER_MS * NS_PER_MS;
                (segment, pcm_frame(rounded_ns, BUFFER_BYTES))
            })
            .collect();
        let handed_out = handed_out(frames);
        assert_eq!(handed_out.len() as u64, BUFFERS);
        assert_eq!(total_bytes(&handed_out), BUFFERS as usize * BUFFER_BYTES);
    }

    #[test]
    fn a_loop_back_to_the_start_drops_nothing() {
        const BUFFER_BYTES: usize = 48_000;
        let first = g2g_core::Segment::new();
        let again = g2g_core::Segment {
            base: buffer_ns(BUFFER_BYTES),
            ..first
        };
        let handed_out = handed_out(Vec::from([
            (first, pcm_frame(0, BUFFER_BYTES)),
            (again, pcm_frame(0, BUFFER_BYTES)),
        ]));
        assert_eq!(total_bytes(&handed_out), 2 * BUFFER_BYTES);
    }

    #[test]
    fn audio_that_arrives_after_the_device_ran_dry_is_dropped_up_to_the_clock() {
        const BASE_NS: u64 = 1_000_000_000;
        const STALL_NS: u64 = 500_000_000;
        const SETTLED_NS: u64 = 150_000_000;
        const BUFFER_BYTES: usize = 96_000;
        let manual = crate::testutil::ManualClock::default();
        manual.set(BASE_NS);
        let anchor = g2g_core::clock::PlayAnchor::new();
        anchor.stamp(BASE_NS);
        let mut start = playing_start(&manual, &anchor);
        let log = Arc::new(Mutex::new(Vec::new()));
        let delay_ns = Arc::new(AtomicU64::new(0));
        let mut link = spawn_pausing_worker(
            RecordingDevice {
                log: Arc::clone(&log),
                clock: crate::testutil::ManualClock(Arc::clone(&manual.0)),
                left_to_play_ns: 0,
                delay_ns: Arc::clone(&delay_ns),
            },
            PendingFlushes::default(),
        );
        let geometry = stereo_s16();
        let buffer = buffer_ns(BUFFER_BYTES);
        let send = async |start: &mut PlayoutStart, link: &WorkerLink<DeviceCmd>, index: u64| {
            let frame = pcm_frame(index * buffer, BUFFER_BYTES);
            start.send(link, frame, geometry, err()).await.unwrap();
        };
        g2g_core::runtime::block_on(async {
            send(&mut start, &link, 0).await;
            wait_for(&log, 1);
            // the start's resync finds the second buffer on time
            manual.set(BASE_NS + buffer);
            delay_ns.store(buffer, Ordering::SeqCst);
            send(&mut start, &link, 1).await;
            wait_for(&log, 2);

            // the third buffer comes after the device played the second and then nothing
            let arrives_at_ns = BASE_NS + 2 * buffer + STALL_NS;
            manual.set(arrives_at_ns);
            delay_ns.store(0, Ordering::SeqCst);
            send(&mut start, &link, 2).await;
            wait_for(&log, 3);
            manual.set(arrives_at_ns + SETTLED_NS);
            delay_ns.store(2 * buffer - SETTLED_NS, Ordering::SeqCst);
            send(&mut start, &link, 3).await;
            wait_for(&log, 4);
            send(&mut start, &link, 4).await;
            send(&mut start, &link, 5).await;
            link.finish(DeviceCmd::Shutdown, err()).await.unwrap();
        });

        let stall_bytes = STALL_NS as usize / 1_000_000 * BYTES_PER_SECOND as usize / 1_000;
        let last_two: usize = log.lock().unwrap()[4..]
            .iter()
            .map(|event| match event {
                PauseEvent::Samples { len, .. } => *len,
                _ => 0,
            })
            .sum();
        assert_eq!(last_two, 2 * BUFFER_BYTES - stall_bytes);
    }

    #[test]
    fn new_caps_wait_for_the_queued_samples_off_the_executor_and_keep_pausing() {
        const BASE_NS: u64 = 1_000_000_000;
        const BUFFER_BYTES: usize = 4_800;
        const WRITE_TIME: Duration = Duration::from_millis(50);
        const QUEUED: u64 = 6;
        let manual = crate::testutil::ManualClock::default();
        manual.set(BASE_NS);
        let anchor = g2g_core::clock::PlayAnchor::new();
        anchor.stamp(BASE_NS);
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut link = PlayoutLink::new(err());
        link.set_clock_sync(g2g_core::ClockSync::with_play_anchor(
            Arc::new(crate::testutil::ManualClock(Arc::clone(&manual.0))),
            0,
            anchor.clone(),
        ));
        link.set_segment(g2g_core::Segment::new());
        let mut output = OutputDevice::new("device", "first");
        let mono = g2g_core::Caps::Audio {
            format: g2g_core::AudioFormat::PcmS16Le,
            channels: 1,
            sample_rate: STEREO_S16_RATE,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        let mut open = |link: &mut PlayoutLink, caps: &g2g_core::Caps| {
            let fallback = output.fallback(BYTES_PER_SECOND, Arc::default(), 1);
            let (log, clock) = (Arc::clone(&log), Arc::clone(&manual.0));
            link.open(
                "test-audio",
                caps,
                &mut output,
                fallback,
                |_| Ok(()),
                move |(), rx, gate| {
                    let mut device = RecordingDevice {
                        log: Arc::clone(&log),
                        clock: crate::testutil::ManualClock(Arc::clone(&clock)),
                        left_to_play_ns: 0,
                        delay_ns: Arc::default(),
                    };
                    loop {
                        match gate.recv(rx) {
                            Ok(Some(DeviceStep::Samples(frame))) => {
                                gate.pause_or_resync(rx, &mut device, 0).unwrap();
                                std::thread::sleep(WRITE_TIME);
                                let pts_ns = frame.timing.pts_ns;
                                let len = frame.domain.as_system_slice().unwrap().len();
                                let event = PauseEvent::Samples { pts_ns, len };
                                device.log.lock().unwrap().push(event);
                            }
                            Ok(None | Some(DeviceStep::Flush | DeviceStep::SwitchDevice(_))) => {}
                            Ok(Some(DeviceStep::Shutdown)) | Err(_) => return PlayEnd::Shutdown,
                        }
                    }
                },
            )
            .unwrap();
        };
        open(&mut link, &stereo_s16_caps());
        let mut unused = OutputDevice::new("device", "first");
        g2g_core::runtime::block_on(async {
            for index in 0..QUEUED {
                let frame = pcm_frame(index * buffer_ns(BUFFER_BYTES), BUFFER_BYTES);
                link.send(frame, &mut unused).await.unwrap();
            }
            let changed_at = Instant::now();
            open(&mut link, &mono);
            assert!(
                changed_at.elapsed() < WRITE_TIME,
                "the executor was blocked"
            );
            wait_for(&log, QUEUED as usize);

            let pts_ns = QUEUED * buffer_ns(BUFFER_BYTES);
            manual.set(BASE_NS + pts_ns);
            link.send(pcm_frame(pts_ns, BUFFER_BYTES), &mut unused)
                .await
                .unwrap();
            wait_for(&log, QUEUED as usize + 1);
            anchor.pause(BASE_NS + pts_ns);
            link.send(pcm_frame(2 * pts_ns, BUFFER_BYTES), &mut unused)
                .await
                .unwrap();
            wait_for(&log, QUEUED as usize + 2);
            anchor.clear();
        });
        assert_eq!(log.lock().unwrap()[QUEUED as usize + 1], PauseEvent::Pause);
    }

    #[test]
    fn a_pipeline_stopped_while_paused_ends_playout() {
        const BASE_NS: u64 = 1_000_000_000;
        const PAUSED_AT_NS: u64 = BASE_NS + 100_000_000;
        const BUFFER_BYTES: usize = 4_800;
        const FINISH_TIMEOUT: Duration = Duration::from_secs(5);
        let manual = crate::testutil::ManualClock::default();
        manual.set(BASE_NS);
        let anchor = g2g_core::clock::PlayAnchor::new();
        anchor.stamp(BASE_NS);
        let mut start = playing_start(&manual, &anchor);
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut link = spawn_pausing_worker(
            RecordingDevice {
                log: Arc::clone(&log),
                clock: crate::testutil::ManualClock(Arc::clone(&manual.0)),
                left_to_play_ns: 0,
                delay_ns: Arc::default(),
            },
            PendingFlushes::default(),
        );
        let geometry = stereo_s16();
        g2g_core::runtime::block_on(async {
            start
                .send(&link, pcm_frame(0, BUFFER_BYTES), geometry, err())
                .await
                .unwrap();
            wait_for(&log, 1);
            manual.set(PAUSED_AT_NS);
            anchor.pause(PAUSED_AT_NS);
            let next = pcm_frame(buffer_ns(BUFFER_BYTES), BUFFER_BYTES);
            start.send(&link, next, geometry, err()).await.unwrap();
            wait_for(&log, 2);
        });
        anchor.clear();
        let (finished_tx, finished_rx) = sync_channel(1);
        std::thread::spawn(move || {
            g2g_core::runtime::block_on(link.finish(DeviceCmd::Shutdown, err())).unwrap();
            finished_tx.send(()).unwrap();
        });

        finished_rx
            .recv_timeout(FINISH_TIMEOUT)
            .expect("playout ended once the pipeline stopped");
        assert!(!log
            .lock()
            .unwrap()
            .iter()
            .any(|event| matches!(event, PauseEvent::Resume { .. })));
    }

    #[test]
    fn a_seek_while_paused_plays_on_at_the_next_play() {
        const BASE_NS: u64 = 1_000_000_000;
        const PAUSED_AT_NS: u64 = BASE_NS + 100_000_000;
        const PLAYED_AT_NS: u64 = PAUSED_AT_NS + 1_000_000_000;
        const BUFFER_BYTES: usize = 4_800;
        let manual = crate::testutil::ManualClock::default();
        manual.set(BASE_NS);
        let anchor = g2g_core::clock::PlayAnchor::new();
        anchor.stamp(BASE_NS);
        let mut start = playing_start(&manual, &anchor);
        let log = Arc::new(Mutex::new(Vec::new()));
        let pending_flushes = PendingFlushes::default();
        let mut link = spawn_pausing_worker(
            RecordingDevice {
                log: Arc::clone(&log),
                clock: crate::testutil::ManualClock(Arc::clone(&manual.0)),
                left_to_play_ns: 0,
                delay_ns: Arc::default(),
            },
            pending_flushes.clone(),
        );
        let geometry = stereo_s16();
        let second_pts = buffer_ns(BUFFER_BYTES);
        g2g_core::runtime::block_on(async {
            start
                .send(&link, pcm_frame(0, BUFFER_BYTES), geometry, err())
                .await
                .unwrap();
            wait_for(&log, 1);
            manual.set(PAUSED_AT_NS);
            anchor.pause(PAUSED_AT_NS);
            start
                .send(&link, pcm_frame(second_pts, BUFFER_BYTES), geometry, err())
                .await
                .unwrap();
            wait_for(&log, 2);

            anchor.restart();
            // the seek reaches the sink after the paused worker has seen the anchor restart
            std::thread::sleep(Duration::from_millis(50));
            start.flush(&link, &pending_flushes, err()).await.unwrap();
            start
                .send(&link, pcm_frame(0, BUFFER_BYTES), geometry, err())
                .await
                .unwrap();
            manual.set(PLAYED_AT_NS);
            anchor.stamp(PLAYED_AT_NS);
            start
                .send(&link, pcm_frame(second_pts, BUFFER_BYTES), geometry, err())
                .await
                .unwrap();
            link.finish(DeviceCmd::Shutdown, err()).await.unwrap();
        });

        let log = log.lock().unwrap();
        let after_the_seek = &log[log.len().saturating_sub(2)..];
        assert_eq!(
            after_the_seek,
            [
                PauseEvent::Samples {
                    pts_ns: 0,
                    len: BUFFER_BYTES
                },
                PauseEvent::Samples {
                    pts_ns: second_pts,
                    len: BUFFER_BYTES
                },
            ],
            "{log:?}"
        );
    }

    #[test]
    fn a_device_set_before_playing_needs_no_switch() {
        let mut output = OutputDevice::new("device", "first");
        let second = PropValue::Str("second".into());
        assert_eq!(output.set_property("device", &second, false), Some(Ok(())));
        assert_eq!(output.take_switch(), None);
        assert_eq!(output.name(), "second");
    }

    #[test]
    fn a_failed_open_errors_without_continue_on_error() {
        let output = OutputDevice::new("device", "missing");
        let (_tx, ready, worker) = spawn_worker(
            &output,
            Arc::new(AtomicU64::new(0)),
            Arc::new(Mutex::new(Vec::new())),
        );
        assert_eq!(
            ready.recv().unwrap(),
            Err(G2gError::Hardware(g2g_core::HardwareError::Alsa(-2)))
        );
        worker.join().unwrap();
    }

    #[test]
    fn continue_on_error_warns_then_consumes_in_real_time_until_a_device_opens() {
        let (bus, handle) = Bus::new(8);
        let mut output = OutputDevice::new("device", "missing");
        output.set_bus(handle);
        let on = PropValue::Bool(true);
        assert_eq!(
            output.set_property("continue-on-error", &on, false),
            Some(Ok(()))
        );
        let rendered = Arc::new(AtomicU64::new(0));
        let played = Arc::new(Mutex::new(Vec::new()));
        let (tx, ready, worker) = spawn_worker(&output, Arc::clone(&rendered), Arc::clone(&played));
        assert_eq!(ready.recv().unwrap(), Ok(()));
        assert!(matches!(
            bus.try_recv(),
            Some(BusMessage::Warning(G2gError::Hardware(
                g2g_core::HardwareError::Alsa(-2)
            )))
        ));

        // a tenth of a second of audio with no device still takes a tenth of a second
        let tenth_of_a_second = (BYTES_PER_SECOND / 10) as usize;
        let started = Instant::now();
        tx.send(samples(tenth_of_a_second)).unwrap();
        tx.send(DeviceCmd::SwitchDevice(String::from("back")))
            .unwrap();
        tx.send(samples(4)).unwrap();
        tx.send(DeviceCmd::Shutdown).unwrap();
        worker.join().unwrap();

        assert!(started.elapsed() >= Duration::from_millis(100));
        assert_eq!(rendered.load(Ordering::Relaxed), tenth_of_a_second as u64);
        assert_eq!(*played.lock().unwrap(), ["back"]);
    }
}
