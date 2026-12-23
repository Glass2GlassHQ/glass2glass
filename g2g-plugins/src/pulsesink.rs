// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Linux PulseAudio render sink. Plays interleaved PCM (`PcmU8` / `PcmS16Le` /
//! `PcmS24Le` / `PcmS32Le` / `PcmF32Le`) on the default PulseAudio (or
//! PipeWire-pulse) server, the higher-level sibling of
//! [`AlsaSink`](crate::alsasink::AlsaSink) and the Linux analog of the
//! Windows-only [`WasapiSink`](crate::wasapisink::WasapiSink).
//!
//! ## Channel order
//!
//! The stream carries an explicit channel map built from our interleave order
//! (see `pulsepcm`), so the server routes a 5.1 / 7.1 stream by speaker instead
//! of falling back to its own positional guess.
//!
//! ## Threading and pacing
//!
//! A `pa_stream` runs on a dedicated worker spun up at `configure_pipeline`,
//! exactly as in `AlsaSink` / `WasapiSink`. The worker iterates the libpulse
//! mainloop itself, so every libpulse call is on that one thread. A write waits
//! until the server-side buffer has room, and that wait *is* the pacing, which
//! is why the stream asks for a bounded buffer instead of pulse's multi-second
//! default (see [`buffer_attr`]). A pause corks the stream. On `Eos` the worker
//! drains the buffer so the tail is not cut off.
//!
//! ## Clock
//!
//! Like `AlsaSink`, this sink offers a playout-disciplined [`DriftClock`] at
//! [`ClockPriority::AudioProvider`](g2g_core::ClockPriority::AudioProvider) (the `provide-clock` property, default on),
//! so audio is the A/V sync master. The worker feeds it one observation per
//! write, taking the playout position from `pa_stream_get_time` right after a
//! timing update from the server. The stream has no `INTERPOLATE_TIMING`:
//! libpulse's interpolated position falls up to 109 ms behind on PipeWire.

use core::cell::{Cell, RefCell};
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicU64, Ordering};

use std::rc::Rc;
use std::sync::Arc;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use libpulse_binding::channelmap::Map;
use libpulse_binding::context::{Context, FlagSet as ContextFlagSet, State as ContextState};
use libpulse_binding::def::BufferAttr;
use libpulse_binding::error::Code;
use libpulse_binding::mainloop::standard::Mainloop;
use libpulse_binding::operation::{Operation, State as OperationState};
use libpulse_binding::sample::Spec;
use libpulse_binding::stream::{
    FlagSet as StreamFlagSet, Latency, SeekMode, State as StreamState, Stream,
};
use libpulse_binding::time::MicroSeconds;

use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ClockCandidate, ClockSync, ConfigureOutcome,
    DeviceClockOffset, DriftClock, ElementMetadata, G2gError, HardwareError, OutputSink,
    PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
};

use crate::audiooutput::{
    DeviceCmd, DeviceStep, OutputDevice, PausableDevice, PcmGeometry, PlayEnd, PlayoutGate,
    PlayoutLink,
};
use crate::audioworker::CommandReceiver;
use crate::pulsepcm::{pulse_map, pulse_spec, FORMATS};
use g2g_core::pcm_caps_any_rate_and_channels;

/// Default server-side buffer (`buffer-time`), in playout time. Bounds it the way `AlsaSink`
/// bounds its ALSA ring: pulse's default target is a couple of seconds, so a
/// source that runs faster than real time queues the whole stream without
/// a write ever waiting, which both defeats the pacing this sink
/// relies on and pins the reported latency at the full backlog, leaving the
/// playout clock with no frames played to observe.
const DEFAULT_BUFFER_US: u32 = 200_000;
/// Smallest chunk the server asks for, so it refills in 20 ms steps rather than
/// one 200 ms gulp.
const MIN_REQUEST: MicroSeconds = MicroSeconds(20_000);

/// Buffering attributes for the playback stream. `u32::MAX` is pulse's "server
/// default" sentinel; `fragsize` is record-only, so it stays default.
fn buffer_attr(spec: &Spec, buffer_us: u32) -> BufferAttr {
    let bytes = |t| u32::try_from(spec.usec_to_bytes(t)).unwrap_or(u32::MAX);
    BufferAttr {
        maxlength: u32::MAX,
        tlength: bytes(MicroSeconds(u64::from(buffer_us))),
        prebuf: u32::MAX,
        minreq: bytes(MIN_REQUEST),
        fragsize: u32::MAX,
    }
}

const ELEMENT_NAME: &str = "PulseSink";

/// # Example
///
/// ```no_run
/// use g2g_plugins::pulsesink::PulseSink;
///
/// let sink = PulseSink::with_app_name("my-player");
/// ```
pub struct PulseSink {
    app_name: String,
    buffer_us: u32,
    output: OutputDevice,
    /// Bounded, non-blocking link to the device thread. The executor is
    /// cooperative, so neither the hand-off nor the end-of-stream drain may
    /// block it (see [`crate::audioworker`]).
    link: PlayoutLink,
    caps: Option<Caps>,
    bytes_written: Arc<AtomicU64>,
    playout: crate::audioskew::PlayoutClock,
}

impl core::fmt::Debug for PulseSink {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PulseSink")
            .field("app_name", &self.app_name)
            .field("buffer_us", &self.buffer_us)
            .field("output", &self.output)
            .field("caps", &self.caps)
            .field("bytes_written", &self.bytes_written.load(Ordering::Relaxed))
            .finish()
    }
}

impl Default for PulseSink {
    fn default() -> Self {
        Self::new()
    }
}

impl PulseSink {
    /// Render under the default application name `glass2glass`.
    pub fn new() -> Self {
        Self::with_app_name("glass2glass")
    }

    /// Render under a custom application name (shown in the PulseAudio mixer).
    pub fn with_app_name(name: impl Into<String>) -> Self {
        Self {
            app_name: name.into(),
            buffer_us: DEFAULT_BUFFER_US,
            output: OutputDevice::new("device", ""),
            link: PlayoutLink::new(G2gError::Hardware(HardwareError::PulseAudio(-1))),
            caps: None,
            bytes_written: Arc::new(AtomicU64::new(0)),
            playout: crate::audioskew::PlayoutClock::default(),
        }
    }

    /// Total PCM bytes written to the server. Useful in tests.
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written.load(Ordering::Relaxed)
    }

    /// The playout-disciplined clock this sink offers to election. Exposed for
    /// tests / introspection; its `now_ns()` tracks real playout once the worker
    /// has observed the server.
    pub fn clock(&self) -> Arc<DriftClock> {
        self.playout.clock()
    }
}

impl AsyncElement for PulseSink {
    fn latency(&self) -> g2g_core::LatencyReport {
        self.link.latency()
    }

    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Feeds the device a host pointer, so it reads a system buffer or maps a
    /// dma-buf in place. A producer in any other domain downloads through the
    /// allocation cascade.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        crate::dmabufmap::audio_input_domains()
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        pulse_spec(upstream_caps)?;
        Ok(upstream_caps.clone())
    }

    // channel and rate bounds are left to `pulse_spec` in configure
    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(accepted_pcm_caps())
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let spec = pulse_spec(absolute_caps)?;
        let map = pulse_map(absolute_caps);

        if self.link.is_running() && self.caps.as_ref() == Some(absolute_caps) {
            return Ok(ConfigureOutcome::Accepted);
        }

        let written = Arc::clone(&self.bytes_written);
        let app_name = self.app_name.clone();
        let buffer_us = self.buffer_us;
        // disciplined even when not offered, skew slaving reads it
        let clock = self.playout.clock();
        self.playout.configure(absolute_caps)?;
        let fallback = self.output.fallback(
            spec.bytes_per_second() as u64,
            Arc::clone(&self.bytes_written),
            1,
            |frame| {
                crate::dmabufmap::frame_bytes(frame, ELEMENT_NAME)
                    .ok()
                    .map(|bytes| bytes.as_slice().len())
            },
        );

        self.link.open(
            "g2g-pulsesink",
            absolute_caps,
            &mut self.output,
            fallback,
            move |device| PlaybackStream::open(&app_name, device, &spec, map.as_ref(), buffer_us),
            move |stream, rx, gate| play(stream, &spec, rx, gate, &written, &clock),
        )?;
        self.caps = Some(absolute_caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    /// Offer the playout-disciplined [`clock`](Self::clock) as an
    /// [`AudioProvider`](g2g_core::ClockPriority::AudioProvider) so audio becomes the
    /// pipeline master (video slaves to it), unless `provide-clock` is off.
    fn provide_clock(&self) -> Option<ClockCandidate> {
        self.playout.candidate()
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.link.set_clock_sync(sync.clone());
        self.playout.set_clock_sync(sync);
    }

    fn adopt_position(
        &mut self,
        position: g2g_core::progress::SinkPosition,
    ) -> Option<g2g_core::progress::SinkPosition> {
        self.link.adopt_position(position)
    }

    fn set_bus(&mut self, bus: g2g_core::bus::BusHandle) {
        self.output.set_bus(bus);
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "PulseAudio audio sink",
            "Sink/Audio",
            "Plays interleaved PCM via PulseAudio",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[
            PropertySpec::new(
                "client-name",
                PropKind::Str,
                "Application name shown in the PulseAudio mixer",
            )
            .with_default("glass2glass"),
            PropertySpec::new(
                "device",
                PropKind::Str,
                "PulseAudio sink to play to (empty = the server default)",
            )
            .with_default(""),
            PropertySpec::new(
                "buffer-time",
                PropKind::Uint,
                "server-side buffer span in microseconds, which playback fills before it starts",
            )
            .with_default("200000"),
            crate::audioskew::PROVIDE_CLOCK_PROPERTY,
            crate::audioskew::SLAVE_METHOD_PROPERTY,
            crate::audioskew::DRIFT_TOLERANCE_PROPERTY,
            crate::audiooutput::CONTINUE_ON_ERROR_PROPERTY,
            g2g_core::PROCESSING_DEADLINE_PROPERTY,
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(result) = self.playout.set_property(name, &value) {
            return result;
        }
        if let Some(result) = self.link.set_property(name, &value) {
            return result;
        }
        if let Some(result) = self
            .output
            .set_property(name, &value, self.link.is_running())
        {
            return result;
        }
        match name {
            "client-name" => {
                self.app_name = value.as_str().ok_or(PropError::Type)?.into();
                Ok(())
            }
            "buffer-time" => {
                let microseconds = value.as_uint().ok_or(PropError::Type)?;
                self.buffer_us = u32::try_from(microseconds).map_err(|_| PropError::Value)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some(value) = self.link.get_property(name) {
            return Some(value);
        }
        if let Some(value) = self.playout.get_property(name) {
            return Some(value);
        }
        if let Some(value) = self.output.get_property(name) {
            return Some(value);
        }
        match name {
            "client-name" => Some(PropValue::Str(self.app_name.clone())),
            "buffer-time" => Some(PropValue::Uint(u64::from(self.buffer_us))),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    crate::dmabufmap::require_readable_domain(&frame, ELEMENT_NAME)?;
                    let frame = self.playout.correct_frame(frame, ELEMENT_NAME)?;
                    self.link.send(frame, &mut self.output).await
                }
                // A mid-stream format change can't be honoured on an open
                // stream; only a caps identical to the configured one passes.
                PipelinePacket::CapsChanged(c) => {
                    pulse_spec(&c)?;
                    Ok(())
                }
                PipelinePacket::Flush => self.link.flush().await,
                PipelinePacket::Segment(segment) => {
                    self.link.set_segment(segment);
                    Ok(())
                }
                PipelinePacket::Eos => self.link.finish().await,
                // future PipelinePacket variants: no-op (terminal sink).
                _ => Ok(()),
            }
        })
    }
}

fn accepted_pcm_caps() -> CapsSet {
    pcm_caps_any_rate_and_channels(|format| FORMATS.iter().any(|(opened, _)| *opened == format))
}

impl PadTemplates for PulseSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink(accepted_pcm_caps())])
    }
}

// =================================================================
// Worker thread: a libpulse stream on the worker's mainloop
// =================================================================

fn pulse_error(code: i32) -> G2gError {
    G2gError::Hardware(HardwareError::PulseAudio(code))
}

fn last_error(context: &Context) -> G2gError {
    pulse_error(context.errno().0)
}

fn wait_for_event(mainloop: &mut Mainloop, context: &Context) -> Result<(), G2gError> {
    if mainloop.iterate(true).is_success() && context.get_state().is_good() {
        return Ok(());
    }
    Err(last_error(context))
}

type StreamOperation = fn(&mut Stream, Option<Box<dyn FnMut(bool)>>) -> Operation<dyn FnMut(bool)>;

// fields drop in this order, and libpulse needs the mainloop until the other two are freed
struct PlaybackStream {
    stream: RefCell<Stream>,
    context: Context,
    mainloop: RefCell<Mainloop>,
    bytes_per_frame: usize,
}

impl Drop for PlaybackStream {
    fn drop(&mut self) {
        self.context.disconnect();
    }
}

impl PlaybackStream {
    fn open(
        app_name: &str,
        device: &str,
        spec: &Spec,
        map: Option<&Map>,
        buffer_us: u32,
    ) -> Result<Self, G2gError> {
        let mut mainloop = Mainloop::new().ok_or(pulse_error(Code::Internal as i32))?;
        let mut context =
            Context::new(&mainloop, app_name).ok_or(pulse_error(Code::Internal as i32))?;
        context
            .connect(None, ContextFlagSet::NOFLAGS, None)
            .map_err(|_| last_error(&context))?;
        while context.get_state() != ContextState::Ready {
            wait_for_event(&mut mainloop, &context)?;
        }
        let mut stream =
            Stream::new(&mut context, "playback", spec, map).ok_or_else(|| last_error(&context))?;
        stream
            .connect_playback(
                (!device.is_empty()).then_some(device),
                Some(&buffer_attr(spec, buffer_us)),
                StreamFlagSet::ADJUST_LATENCY,
                None,
                None,
            )
            .map_err(|_| last_error(&context))?;
        let playback = Self {
            stream: RefCell::new(stream),
            context,
            mainloop: RefCell::new(mainloop),
            bytes_per_frame: spec.frame_size(),
        };
        while playback.stream.borrow().get_state() != StreamState::Ready {
            playback.wait()?;
        }
        Ok(playback)
    }

    fn last_error(&self) -> G2gError {
        last_error(&self.context)
    }

    fn check_connected(&self) -> Result<(), G2gError> {
        if self.stream.borrow().get_state().is_good() {
            return Ok(());
        }
        Err(self.last_error())
    }

    fn wait(&self) -> Result<(), G2gError> {
        wait_for_event(&mut self.mainloop.borrow_mut(), &self.context)?;
        self.check_connected()
    }

    fn complete(&self, start: StreamOperation) -> Result<(), G2gError> {
        // the libpulse binding panics when an operation starts on a stream that failed
        self.check_connected()?;
        let succeeded = Rc::new(Cell::new(false));
        let on_done = Rc::clone(&succeeded);
        let operation = start(
            &mut self.stream.borrow_mut(),
            Some(Box::new(move |success| on_done.set(success))),
        );
        while operation.get_state() == OperationState::Running {
            self.wait()?;
        }
        if succeeded.get() {
            return Ok(());
        }
        Err(self.last_error())
    }

    fn is_corked(&self) -> Result<bool, G2gError> {
        self.stream
            .borrow()
            .is_corked()
            .map_err(|_| self.last_error())
    }

    fn write(&mut self, pcm: &[u8]) -> Result<(), G2gError> {
        // the libpulse binding asserts on a write of part of a sample frame
        if !pcm.len().is_multiple_of(self.bytes_per_frame) {
            return Err(pulse_error(Code::Invalid as i32));
        }
        // a pipeline stopped out of a pause never resumes the device
        if self.is_corked()? {
            self.flush()?;
            self.resume()?;
        }
        let mut unwritten = pcm;
        while !unwritten.is_empty() {
            let room = self
                .stream
                .borrow()
                .writable_size()
                .ok_or_else(|| self.last_error())?;
            let whole_frames = room - room % self.bytes_per_frame;
            if whole_frames == 0 {
                self.wait()?;
                continue;
            }
            let (chunk, rest) = unwritten.split_at(whole_frames.min(unwritten.len()));
            self.stream
                .borrow_mut()
                .write(chunk, None, 0, SeekMode::Relative)
                .map_err(|_| self.last_error())?;
            unwritten = rest;
        }
        Ok(())
    }

    fn flush(&self) -> Result<(), G2gError> {
        self.complete(Stream::flush)
    }

    fn drain(&self) -> Result<(), G2gError> {
        // pulse never finishes draining a corked stream
        if self.is_corked()? {
            return Ok(());
        }
        self.complete(Stream::drain)
    }

    // without INTERPOLATE_TIMING libpulse's time and latency are the ones of the last timing update
    fn update_timing(&self) -> Result<(), G2gError> {
        self.complete(Stream::update_timing_info)
    }
}

impl PausableDevice for PlaybackStream {
    fn pause(&mut self) -> Result<(), G2gError> {
        self.complete(Stream::cork)
    }

    fn resume(&mut self) -> Result<(), G2gError> {
        self.complete(Stream::uncork)
    }

    fn still_playing_after_pause_ns(&self) -> Result<u64, G2gError> {
        Ok(0)
    }

    fn delay_ns(&self) -> Result<u64, G2gError> {
        self.update_timing()?;
        let latency = self
            .stream
            .borrow()
            .get_latency()
            .map_err(|_| self.last_error())?;
        Ok(match latency {
            Latency::Positive(latency) => latency.0.saturating_mul(1_000),
            Latency::Negative(_) | Latency::None => 0,
        })
    }
}

fn play(
    mut stream: PlaybackStream,
    spec: &Spec,
    rx: &CommandReceiver<DeviceCmd>,
    gate: &mut PlayoutGate,
    written: &AtomicU64,
    clock: &DriftClock,
) -> PlayEnd {
    let Some((format, _)) = FORMATS.iter().find(|(_, pulse)| *pulse == spec.format) else {
        return PlayEnd::Failed(G2gError::CapsMismatch);
    };
    let geometry = match PcmGeometry::new(*format, u32::from(spec.channels), spec.rate) {
        Ok(geometry) => geometry,
        Err(error) => return PlayEnd::Failed(error),
    };
    let mut clock_offset = DeviceClockOffset::default();
    let mut observed_read_index = 0;
    let end = loop {
        match gate.recv(rx) {
            Ok(None) => {}
            Ok(Some(DeviceStep::Samples(frame))) => {
                let payload = match crate::dmabufmap::frame_bytes(&frame, ELEMENT_NAME) {
                    Ok(payload) => payload,
                    Err(error) => break PlayEnd::Failed(error),
                };
                let played = gate.play_in_slices(
                    rx,
                    payload.as_slice(),
                    geometry,
                    &mut stream,
                    |stream, slice| {
                        stream.write(slice)?;
                        written.fetch_add(slice.len() as u64, Ordering::Relaxed);
                        discipline_clock(stream, clock, &mut clock_offset, &mut observed_read_index)
                    },
                );
                if let Err(error) = played {
                    return PlayEnd::Failed(error);
                }
            }
            Ok(Some(DeviceStep::Flush)) => {
                if let Err(error) = stream.flush() {
                    return PlayEnd::Failed(error);
                }
            }
            Ok(Some(DeviceStep::SwitchDevice(device))) => break PlayEnd::SwitchDevice(device),
            Ok(Some(DeviceStep::Shutdown)) | Err(_) => break PlayEnd::Shutdown,
        }
    };
    // Play out whatever is still buffered, then stop.
    let _ = stream.drain();
    end
}

fn discipline_clock(
    stream: &PlaybackStream,
    clock: &DriftClock,
    clock_offset: &mut DeviceClockOffset,
    observed_read_index: &mut i64,
) -> Result<(), G2gError> {
    stream.update_timing()?;
    let local_ns = clock.reference_now();
    let mut pulse = stream.stream.borrow_mut();
    let Some(read_index) = pulse.get_timing_info().map(|timing| timing.read_index) else {
        return Ok(());
    };
    // PipeWire repeats a position for a whole quantum, 43 ms on a null sink, while the first writes take under 1 ms
    if read_index == *observed_read_index {
        return Ok(());
    }
    let played = pulse.get_time().map_err(|_| stream.last_error())?;
    // pulse reports zero until the audio has passed the device's own buffer
    let Some(played) = played.filter(|played| played.0 > 0) else {
        return Ok(());
    };
    *observed_read_index = read_index;
    let master_ns = clock_offset.master_ns(clock, local_ns, played.0.saturating_mul(1_000));
    clock.observe(local_ns, master_ns);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use g2g_core::AudioFormat;

    #[test]
    fn intercept_accepts_pcm_rejects_compressed() {
        let sink = PulseSink::new();
        let pcm = Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        assert_eq!(sink.intercept_caps(&pcm), Ok(pcm));
        let opus = Caps::Audio {
            format: AudioFormat::Opus,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        assert_eq!(sink.intercept_caps(&opus), Err(G2gError::CapsMismatch));
    }

    #[test]
    fn buffer_attr_bounds_the_server_buffer_to_the_target_time() {
        use libpulse_binding::sample::Format as PaFormat;
        let spec = Spec {
            format: PaFormat::S16le,
            channels: 2,
            rate: 48_000,
        };
        let attr = buffer_attr(&spec, DEFAULT_BUFFER_US);
        // 200 ms of 48 kHz stereo s16 = 9600 frames * 4 bytes, and 20 ms of it
        // per request: the default (~2 s) would never block the writer.
        assert_eq!(attr.tlength, 200 * 48 * 4);
        assert_eq!(buffer_attr(&spec, 40_000).tlength, 40 * 48 * 4);
        assert_eq!(attr.minreq, 20 * 48 * 4);
        // server defaults for the rest (fragsize is record-only).
        assert_eq!(
            (attr.maxlength, attr.prebuf, attr.fragsize),
            (u32::MAX, u32::MAX, u32::MAX)
        );
    }

    #[test]
    fn provides_an_audio_master_clock_by_default() {
        let sink = PulseSink::new();
        let cand = sink.provide_clock().expect("audio sink offers a clock");
        // AudioProvider so audio outranks a video sink's plain Provider.
        assert_eq!(cand.priority, g2g_core::ClockPriority::AudioProvider);
    }

    #[test]
    fn provide_clock_property_toggles_the_candidate() {
        let mut sink = PulseSink::new();
        assert_eq!(
            sink.get_property("provide-clock"),
            Some(PropValue::Bool(true))
        );

        sink.set_property("provide-clock", PropValue::Bool(false))
            .unwrap();
        assert_eq!(
            sink.get_property("provide-clock"),
            Some(PropValue::Bool(false))
        );
        assert!(
            sink.provide_clock().is_none(),
            "disabled sink offers no clock"
        );

        // Wrong value type is rejected, not silently accepted.
        assert_eq!(
            sink.set_property("provide-clock", PropValue::Str("yes".into())),
            Err(PropError::Type)
        );
    }

    #[test]
    fn client_name_property_sets_the_application_name() {
        let mut sink = PulseSink::new();
        assert_eq!(
            sink.get_property("client-name"),
            Some(PropValue::Str("glass2glass".into()))
        );
        sink.set_property("client-name", PropValue::Str("g2g-test".into()))
            .unwrap();
        assert_eq!(sink.app_name, "g2g-test");
    }

    #[test]
    fn pad_template_is_pcm_sink_only() {
        use g2g_core::{PadDirection, PadTemplates};
        let sink = PulseSink::pad_template(PadDirection::Sink).expect("has sink pad");
        let pcm = Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: 2,
            sample_rate: 48_000,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        assert!(matches!(sink.caps, g2g_core::PadCaps::Fixed(ref s) if s.accepts(&pcm)));
        assert!(PulseSink::pad_template(PadDirection::Source).is_none());
    }
}
