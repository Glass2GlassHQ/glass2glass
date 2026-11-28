// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // not every test file uses every helper here

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use g2g_core::frame::Frame;
use g2g_core::{
    AudioFormat, Caps, ChannelLayout, Colorimetry, Dim, FrameTiming, G2gError, Interlace,
    OutputSink, PipelineClock, PipelinePacket, PushOutcome, Rate, RawVideoFormat,
};
use g2g_plugins::decklink::{
    display_mode, AudioConnection, CapturedVideoFrame, DeckLinkInput, DeckLinkInputOpener,
    DeckLinkOpener, DeckLinkOutput, DisplayMode, InputEvent, InputEventSink, ScheduledVideoFrame,
    TimecodeFormat, VideoConnection, PREROLL_NS, SCHEDULE_LEAD_NS,
};
use g2g_plugins::decklinkvideosink::DeckLinkVideoSink;
use g2g_plugins::st291::AncPacket;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ScheduledPicture {
    pub(crate) display_time_ns: u64,
    pub(crate) duration_ns: u64,
    pub(crate) row_bytes: u32,
    pub(crate) ancillary: Vec<AncPacket>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScheduledSamples {
    pub(crate) stream_time_ns: u64,
    pub(crate) sample_frames: u32,
}

#[derive(Debug, Default)]
pub(crate) struct BoardLog {
    pub(crate) video_mode: Option<&'static str>,
    pub(crate) video_vanc: bool,
    pub(crate) audio: Option<(AudioFormat, u8)>,
    pub(crate) pictures: Vec<ScheduledPicture>,
    pub(crate) samples: Vec<ScheduledSamples>,
    pub(crate) audio_prerolls: usize,
    pub(crate) playback_starts: Vec<u64>,
    pub(crate) playback_stops: Vec<u64>,
    // most sample frames one call takes, None takes all
    pub(crate) audio_frames_per_call: Option<u32>,
}

pub(crate) type SharedLog = Arc<Mutex<BoardLog>>;

pub(crate) type BoardTime = Arc<dyn Fn() -> u64 + Send + Sync>;

struct MockBoard {
    log: SharedLog,
    time: BoardTime,
}

impl MockBoard {
    fn log(&self) -> std::sync::MutexGuard<'_, BoardLog> {
        self.log.lock().expect("board log lock")
    }
}

impl DeckLinkOutput for MockBoard {
    fn enable_video(&mut self, mode: &'static DisplayMode, vanc: bool) -> Result<(), G2gError> {
        let mut log = self.log();
        log.video_mode = Some(mode.name);
        log.video_vanc = vanc;
        Ok(())
    }

    fn schedule_video(&mut self, frame: &ScheduledVideoFrame<'_>) -> Result<(), G2gError> {
        self.log().pictures.push(ScheduledPicture {
            display_time_ns: frame.display_time_ns,
            duration_ns: frame.duration_ns,
            row_bytes: frame.row_bytes,
            ancillary: frame.ancillary.to_vec(),
        });
        Ok(())
    }

    fn enable_audio(&mut self, format: AudioFormat, channels: u8) -> Result<(), G2gError> {
        self.log().audio = Some((format, channels));
        Ok(())
    }

    fn begin_audio_preroll(&mut self) -> Result<(), G2gError> {
        self.log().audio_prerolls += 1;
        Ok(())
    }

    fn schedule_audio(
        &mut self,
        _samples: &[u8],
        sample_frames: u32,
        stream_time_ns: u64,
    ) -> Result<u32, G2gError> {
        let mut log = self.log();
        let taken = log
            .audio_frames_per_call
            .map_or(sample_frames, |most| most.min(sample_frames));
        log.samples.push(ScheduledSamples {
            stream_time_ns,
            sample_frames: taken,
        });
        Ok(taken)
    }

    fn start_playback(&mut self, start_time_ns: u64) -> Result<(), G2gError> {
        self.log().playback_starts.push(start_time_ns);
        Ok(())
    }

    fn stop_playback(&mut self, stop_time_ns: u64) -> Result<(), G2gError> {
        self.log().playback_stops.push(stop_time_ns);
        Ok(())
    }

    fn hardware_time_ns(&mut self) -> Result<u64, G2gError> {
        Ok((self.time)())
    }
}

const MILLISECOND: u64 = 1_000_000;
// a whole number of 25 fps frames
pub(crate) const BOARD_START_NS: u64 = 1_000_000 * MILLISECOND;
pub(crate) const ELECTED_START_NS: u64 = 5_000 * MILLISECOND;

pub(crate) fn mode(name: &str) -> &'static DisplayMode {
    display_mode(name).expect("a GStreamer mode name")
}

// the first buffer arrives at the clocks' start and fixes when running time zero is due, later
// ones arrive at the moment the sink hands them over, so only the first waits
pub(crate) fn arrival_ns(index: u64, pts_ns: u64) -> u64 {
    match index {
        0 => 0,
        _ => PREROLL_NS - SCHEDULE_LEAD_NS + pts_ns,
    }
}

pub(crate) fn sink_on_mock(device_number: u32, time: BoardTime) -> (DeckLinkVideoSink, SharedLog) {
    let log: SharedLog = Arc::new(Mutex::new(BoardLog::default()));
    let sink = DeckLinkVideoSink::with_opener(device_number, mock_opener(Arc::clone(&log), time));
    (sink, log)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EnabledInput {
    pub(crate) mode: &'static str,
    pub(crate) format: RawVideoFormat,
    pub(crate) format_detection: bool,
}

#[derive(Default)]
pub(crate) struct InputLog {
    pub(crate) connection: Option<&'static str>,
    pub(crate) enabled: Vec<EnabledInput>,
    pub(crate) restarts: Vec<(&'static str, RawVideoFormat)>,
    pub(crate) timecode_format: Option<TimecodeFormat>,
    pub(crate) audio: Vec<EnabledAudio>,
    pub(crate) audio_disables: usize,
    pub(crate) opens: usize,
    pub(crate) starts: usize,
    pub(crate) closes: usize,
    events: Option<InputEventSink>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EnabledAudio {
    pub(crate) format: AudioFormat,
    pub(crate) channels: u8,
    pub(crate) connection: Option<AudioConnection>,
    pub(crate) after_start: bool,
}

pub(crate) type SharedInputLog = Arc<Mutex<InputLog>>;

struct MockInput {
    log: SharedInputLog,
    time: BoardTime,
}

impl MockInput {
    fn log(&self) -> std::sync::MutexGuard<'_, InputLog> {
        self.log.lock().expect("input log lock")
    }
}

impl Drop for MockInput {
    fn drop(&mut self) {
        let mut log = self.log();
        log.events = None;
        log.closes += 1;
    }
}

impl DeckLinkInput for MockInput {
    fn set_connection(&mut self, connection: &'static VideoConnection) -> Result<(), G2gError> {
        self.log().connection = Some(connection.name);
        Ok(())
    }

    fn enable_video(
        &mut self,
        mode: &'static DisplayMode,
        format: RawVideoFormat,
        format_detection: bool,
    ) -> Result<(), G2gError> {
        self.log().enabled.push(EnabledInput {
            mode: mode.name,
            format,
            format_detection,
        });
        Ok(())
    }

    fn enable_audio(
        &mut self,
        format: AudioFormat,
        channels: u8,
        connection: Option<AudioConnection>,
    ) -> Result<(), G2gError> {
        let mut log = self.log();
        let after_start = log.events.is_some();
        log.audio.push(EnabledAudio {
            format,
            channels,
            connection,
            after_start,
        });
        Ok(())
    }

    fn disable_audio(&mut self) -> Result<(), G2gError> {
        self.log().audio_disables += 1;
        Ok(())
    }

    fn start(
        &mut self,
        timecode_format: TimecodeFormat,
        events: InputEventSink,
    ) -> Result<(), G2gError> {
        let mut log = self.log();
        log.timecode_format = Some(timecode_format);
        log.events = Some(events);
        log.starts += 1;
        Ok(())
    }

    fn restart_video(
        &mut self,
        mode: &'static DisplayMode,
        format: RawVideoFormat,
    ) -> Result<(), G2gError> {
        self.log().restarts.push((mode.name, format));
        Ok(())
    }

    fn hardware_time_ns(&mut self) -> Result<u64, G2gError> {
        Ok((self.time)())
    }
}

pub(crate) fn mock_input_opener(log: SharedInputLog, time: BoardTime) -> DeckLinkInputOpener {
    Arc::new(move |_device_number| {
        log.lock().expect("input log lock").opens += 1;
        Ok(Box::new(MockInput {
            log: Arc::clone(&log),
            time: Arc::clone(&time),
        }) as Box<dyn DeckLinkInput>)
    })
}

// waits for the source to start the board, then delivers each event from the board's side
pub(crate) async fn send_from_board(log: &SharedInputLog, events: Vec<InputEvent>) {
    while log.lock().expect("input log lock").events.is_none() {
        tokio::task::yield_now().await;
    }
    let log = log.lock().expect("input log lock");
    let deliver = log.events.as_ref().expect("the board started");
    for event in events {
        deliver(event);
    }
}

pub(crate) fn captured(
    mode: &DisplayMode,
    format: RawVideoFormat,
    hardware_time_ns: u64,
    no_signal: bool,
) -> InputEvent {
    let row_bytes = format.row_stride(mode.width).expect("packed format");
    InputEvent::Frame(CapturedVideoFrame {
        pixels: picture_bytes(format, mode),
        format,
        width: mode.width,
        height: mode.height,
        row_bytes,
        hardware_time_ns,
        no_signal,
        ancillary: Vec::new(),
        timecode: None,
    })
}

pub(crate) fn mock_opener(log: SharedLog, time: BoardTime) -> DeckLinkOpener {
    Arc::new(move |_device_number| {
        Ok(Box::new(MockBoard {
            log: Arc::clone(&log),
            time: Arc::clone(&time),
        }) as Box<dyn DeckLinkOutput>)
    })
}

#[derive(Debug, Default)]
pub(crate) struct ManualClock(AtomicU64);

impl ManualClock {
    pub(crate) fn set(&self, ns: u64) {
        self.0.store(ns, Ordering::Relaxed);
    }
}

impl PipelineClock for ManualClock {
    fn now_ns(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

pub(crate) fn manual_board_time(clock: &Arc<ManualClock>) -> BoardTime {
    let clock = Arc::clone(clock);
    Arc::new(move || clock.now_ns())
}

pub(crate) struct NullOutput;

impl OutputSink for NullOutput {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        packet_slot.take();
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

pub(crate) fn buffer(bytes: Vec<u8>, pts_ns: u64) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        bytes,
        FrameTiming {
            pts_ns,
            ..Default::default()
        },
        0,
    ))
}

pub(crate) fn video_caps(format: RawVideoFormat, mode: &DisplayMode, interlace: Interlace) -> Caps {
    let framerate = g2g_core::caps::framerate_q16_from_fraction(
        mode.framerate_numerator,
        mode.framerate_denominator,
    )
    .expect("mode framerate fits Q16");
    Caps::RawVideo {
        format,
        width: Dim::Fixed(mode.width),
        height: Dim::Fixed(mode.height),
        framerate: Rate::Fixed(framerate),
        interlace,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

pub(crate) fn picture_bytes(format: RawVideoFormat, mode: &DisplayMode) -> Vec<u8> {
    let stride = format.row_stride(mode.width).expect("packed format");
    vec![0; stride as usize * mode.height as usize]
}

pub(crate) fn pcm_caps(format: AudioFormat, channels: u8) -> Caps {
    Caps::Audio {
        format,
        channels,
        sample_rate: 48_000,
        channel_layout: ChannelLayout::UNSPECIFIED,
    }
}

// where the Desktop Video installers put the driver library
const DRIVER_DIRECTORIES: [&str; 4] = [
    "/usr/lib",
    "/usr/lib64",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/local/lib",
];

pub(crate) fn driver_installed() -> bool {
    DRIVER_DIRECTORIES
        .iter()
        .any(|directory| Path::new(directory).join("libDeckLinkAPI.so").exists())
}
