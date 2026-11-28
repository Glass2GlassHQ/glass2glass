// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use g2g_core::runtime::{bounded, Receiver, Sender};
use g2g_core::{
    g2g_error, CaptureAnchor, ClockSync, DeviceClockOffset, DriftClock, G2gError, HardwareError,
    RawVideoFormat,
};

use crate::decklink::{
    log_target, AudioConnection, DeckLinkInput, DeckLinkInputOpener, DisplayMode, InputEvent,
    SoundLayout, TimecodeFormat, VideoConnection,
};
use crate::inter::deliver_dropping_oldest;

// GStreamer's buffer-size default, in frames or packets.
pub(crate) const DEFAULT_BUFFER_SIZE: usize = 5;
pub(crate) const DEFAULT_BUFFER_SIZE_TEXT: &str = "5";

#[derive(Debug, Clone, Copy)]
pub(crate) struct VideoSettings {
    pub(crate) connection: Option<&'static VideoConnection>,
    pub(crate) mode: &'static DisplayMode,
    pub(crate) format: RawVideoFormat,
    pub(crate) format_detection: bool,
    pub(crate) timecode_format: TimecodeFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AudioSettings {
    layout: SoundLayout,
    connection: Option<AudioConnection>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stream {
    Video,
    Audio,
}

#[derive(Default)]
struct Dispatch {
    video: Option<Sender<InputEvent>>,
    audio: Option<Sender<InputEvent>>,
    drop_no_signal: bool,
}

impl Dispatch {
    fn sender(&mut self, stream: Stream) -> &mut Option<Sender<InputEvent>> {
        match stream {
            Stream::Video => &mut self.video,
            Stream::Audio => &mut self.audio,
        }
    }

    fn send(sender: &Option<Sender<InputEvent>>, event: InputEvent) {
        if let Some(sender) = sender {
            deliver_dropping_oldest(sender, event, |queued| {
                matches!(queued, InputEvent::Frame(_) | InputEvent::Audio(_))
            });
        }
    }

    fn deliver(&self, event: InputEvent) {
        match event {
            InputEvent::Audio(ref packet) => {
                if !self.drop_no_signal || !packet.no_signal {
                    Self::send(&self.audio, event);
                }
            }
            InputEvent::AudioFailed(_) => Self::send(&self.audio, event),
            InputEvent::Failed(ref error) => {
                Self::send(&self.audio, InputEvent::Failed(error.clone()));
                Self::send(&self.video, event);
            }
            _ => Self::send(&self.video, event),
        }
    }
}

#[derive(Default)]
struct InputState {
    board: Option<Box<dyn DeckLinkInput>>,
    requested_audio: Option<AudioSettings>,
    enabled_audio: Option<AudioSettings>,
    detected_mode: Option<&'static DisplayMode>,
    first_hardware_ns: Option<u64>,
    anchor: CaptureAnchor,
    clock_offset: DeviceClockOffset,
}

impl InputState {
    fn request_audio(&mut self, audio: AudioSettings) -> Result<(), G2gError> {
        if self.enabled_audio.is_some_and(|enabled| enabled != audio) {
            return Err(G2gError::CapsMismatch);
        }
        self.requested_audio = Some(audio);
        Ok(())
    }
}

pub(crate) struct SharedInput {
    device_number: u32,
    opener: DeckLinkInputOpener,
    video: VideoSettings,
    clock: Arc<DriftClock>,
    // The callback only locks dispatch. SDK methods can wait for a callback to clear.
    state: Mutex<InputState>,
    dispatch: Arc<Mutex<Dispatch>>,
}

impl core::fmt::Debug for SharedInput {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SharedInput")
            .field("device_number", &self.device_number)
            .finish_non_exhaustive()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

static INPUTS: Mutex<BTreeMap<u32, Weak<SharedInput>>> = Mutex::new(BTreeMap::new());

pub(crate) fn find_input(device_number: u32) -> Option<Arc<SharedInput>> {
    lock(&INPUTS).get(&device_number).and_then(Weak::upgrade)
}

impl SharedInput {
    pub(crate) fn claim(
        device_number: u32,
        opener: DeckLinkInputOpener,
        video: VideoSettings,
        clock: Arc<DriftClock>,
    ) -> Result<Arc<Self>, G2gError> {
        let mut inputs = lock(&INPUTS);
        if inputs.get(&device_number).and_then(Weak::upgrade).is_some() {
            g2g_error!(
                log_target(),
                "device-number {device_number} already has a video source"
            );
            return Err(G2gError::Hardware(HardwareError::Other));
        }
        let input = Arc::new(Self {
            device_number,
            opener,
            video,
            clock,
            state: Mutex::default(),
            dispatch: Arc::default(),
        });
        inputs.retain(|_, session| session.strong_count() > 0);
        inputs.insert(device_number, Arc::downgrade(&input));
        Ok(input)
    }

    pub(crate) fn clock(&self) -> Arc<DriftClock> {
        Arc::clone(&self.clock)
    }

    pub(crate) fn frame_period_ns(&self) -> u64 {
        let detected_mode = lock(&self.state).detected_mode;
        detected_mode.unwrap_or(self.video.mode).frame_duration_ns()
    }

    pub(crate) fn set_drop_no_signal(&self, drop_no_signal: bool) {
        lock(&self.dispatch).drop_no_signal = drop_no_signal;
    }

    pub(crate) fn subscribe_video(
        self: &Arc<Self>,
        buffer_size: usize,
        drop_no_signal: bool,
    ) -> InputSubscription {
        let (sender, receiver) = bounded(buffer_size);
        let _state = lock(&self.state);
        let mut dispatch = lock(&self.dispatch);
        dispatch.drop_no_signal = drop_no_signal;
        dispatch.video = Some(sender);
        InputSubscription {
            input: Arc::clone(self),
            stream: Stream::Video,
            receiver,
        }
    }

    pub(crate) fn subscribe_audio(
        self: &Arc<Self>,
        layout: SoundLayout,
        connection: Option<AudioConnection>,
        buffer_size: usize,
    ) -> Result<InputSubscription, G2gError> {
        let mut state = lock(&self.state);
        if state.requested_audio.is_some() {
            g2g_error!(
                log_target(),
                "device-number {} already has an audio source",
                self.device_number
            );
            return Err(G2gError::Hardware(HardwareError::Other));
        }
        let audio = AudioSettings {
            layout,
            connection: connection
                .or_else(|| self.video.connection.map(AudioConnection::for_video)),
        };
        state.request_audio(audio)?;
        let (sender, receiver) = bounded(buffer_size);
        lock(&self.dispatch).audio = Some(sender);
        Ok(InputSubscription {
            input: Arc::clone(self),
            stream: Stream::Audio,
            receiver,
        })
    }

    fn start(&self, with_audio: bool) -> Result<(), G2gError> {
        let mut state = lock(&self.state);
        let requested_audio = state.requested_audio.filter(|_| with_audio);
        let enable_audio = requested_audio.filter(|_| state.enabled_audio.is_none());
        if let Some(board) = state.board.as_mut() {
            if let Some(audio) = enable_audio {
                board.enable_audio(audio.layout.format, audio.layout.channels, audio.connection)?;
                state.enabled_audio = Some(audio);
            }
            return Ok(());
        }
        let mut board = (self.opener)(self.device_number)?;
        let video = self.video;
        if let Some(connection) = video.connection {
            board.set_connection(connection)?;
        }
        board.enable_video(video.mode, video.format, video.format_detection)?;
        if let Some(audio) = requested_audio {
            board.enable_audio(audio.layout.format, audio.layout.channels, audio.connection)?;
        }
        let dispatch = Arc::clone(&self.dispatch);
        board.start(
            video.timecode_format,
            Box::new(move |event| lock(&dispatch).deliver(event)),
        )?;
        state.enabled_audio = requested_audio;
        state.board = Some(board);
        Ok(())
    }

    fn release(&self, stream: Stream) {
        let mut state = lock(&self.state);
        let idle = {
            let mut dispatch = lock(&self.dispatch);
            *dispatch.sender(stream) = None;
            dispatch.video.is_none() && dispatch.audio.is_none()
        };
        if idle {
            // SDK teardown stops the callback. The dispatch lock must be free.
            *state = InputState::default();
            return;
        }
        if stream == Stream::Video {
            return;
        }
        state.requested_audio = None;
        if state.enabled_audio.is_none() {
            return;
        }
        let Some(board) = state.board.as_mut() else {
            return;
        };
        if let Err(error) = board.disable_audio() {
            g2g_error!(
                log_target(),
                "device-number {} kept audio on after its audio source ended: {error:?}",
                self.device_number
            );
            return;
        }
        state.enabled_audio = None;
    }

    fn stamp(
        &self,
        sync: Option<&ClockSync>,
        hardware_ns: u64,
        lead_ns: u64,
    ) -> Result<u64, G2gError> {
        let mut state = lock(&self.state);
        let local_ns = self.clock.reference_now();
        let board_ns = state
            .board
            .as_mut()
            .ok_or(G2gError::NotConfigured)?
            .hardware_time_ns()?;
        let master_ns = state
            .clock_offset
            .master_ns(&self.clock, local_ns, board_ns);
        self.clock.observe(local_ns, master_ns);

        let first_ns = *state.first_hardware_ns.get_or_insert(hardware_ns);
        let running_zero = sync.map_or(0, |sync| state.anchor.stamp(sync, 0, lead_ns));
        // The two queues may deliver an earlier packet after the other branch anchored.
        let pts = i128::from(running_zero) + i128::from(hardware_ns) - i128::from(first_ns);
        Ok(u64::try_from(pts.max(0)).unwrap_or(u64::MAX))
    }
}

#[derive(Debug)]
pub(crate) struct InputSubscription {
    pub(crate) input: Arc<SharedInput>,
    stream: Stream,
    pub(crate) receiver: Receiver<InputEvent>,
}

impl InputSubscription {
    pub(crate) fn start(&self) -> Result<(), G2gError> {
        self.input.start(true)
    }

    pub(crate) fn start_video_probe(&self) -> Result<(), G2gError> {
        self.input.start(false)
    }

    pub(crate) fn reconfigure_audio(&self, layout: SoundLayout) -> Result<(), G2gError> {
        let mut state = lock(&self.input.state);
        let audio = state.requested_audio.ok_or(G2gError::NotConfigured)?;
        state.request_audio(AudioSettings { layout, ..audio })
    }

    pub(crate) fn restart_video(
        &self,
        mode: &'static DisplayMode,
        format: RawVideoFormat,
    ) -> Result<(), G2gError> {
        let mut state = lock(&self.input.state);
        state
            .board
            .as_mut()
            .ok_or(G2gError::NotConfigured)?
            .restart_video(mode, format)?;
        state.detected_mode = Some(mode);
        Ok(())
    }

    pub(crate) fn stamp(
        &self,
        sync: Option<&ClockSync>,
        hardware_ns: u64,
        lead_ns: u64,
    ) -> Result<u64, G2gError> {
        self.input.stamp(sync, hardware_ns, lead_ns)
    }
}

impl Drop for InputSubscription {
    fn drop(&mut self) {
        self.input.release(self.stream);
    }
}
