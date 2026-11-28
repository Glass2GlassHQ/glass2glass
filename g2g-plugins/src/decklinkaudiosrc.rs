// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::future::{ready, Future, Ready};
use core::pin::Pin;

use g2g_core::runtime::SourceLoop;
use g2g_core::{
    g2g_error, AudioFormat, Caps, CapsConstraint, CapsSet, ClockCandidate, ClockPriority,
    ClockSync, ConfigureOutcome, ElementMetadata, Frame, FrameTiming, G2gError, LatencyReport,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec,
};

use crate::decklink::{
    audio_caps, device_number_from_property, log_target, pcm_caps, AudioConnection, InputEvent,
    SoundLayout, AUDIO_CHANNEL_COUNTS, AUDIO_SAMPLE_RATE, AUTO_MODE,
};
use crate::decklinkinput::{
    find_input, InputSubscription, DEFAULT_BUFFER_SIZE, DEFAULT_BUFFER_SIZE_TEXT,
};

pub(crate) const DEFAULT_AUDIO_FORMAT: AudioFormat = AudioFormat::PcmS32Le;
pub(crate) const DEFAULT_CHANNELS: u8 = 2;

#[derive(Debug)]
pub struct DeckLinkAudioSrc {
    device_number: u32,
    channels: u8,
    connection: Option<AudioConnection>,
    buffer_size: usize,
    num_buffers: u64,
    layout: Option<SoundLayout>,
    capture: Option<InputSubscription>,
    clock_sync: Option<ClockSync>,
}

impl Default for DeckLinkAudioSrc {
    fn default() -> Self {
        Self::new()
    }
}

impl DeckLinkAudioSrc {
    pub fn new() -> Self {
        Self {
            device_number: 0,
            channels: DEFAULT_CHANNELS,
            connection: None,
            buffer_size: DEFAULT_BUFFER_SIZE,
            num_buffers: u64::MAX,
            layout: None,
            capture: None,
            clock_sync: None,
        }
    }

    fn subscribe(&self, layout: SoundLayout) -> Result<InputSubscription, G2gError> {
        let input = find_input(self.device_number).ok_or_else(|| {
            g2g_error!(
                log_target(),
                "decklinkaudiosrc needs a decklinkvideosrc on device-number {}",
                self.device_number
            );
            G2gError::NotConfigured
        })?;
        input.subscribe_audio(layout, self.connection, self.buffer_size)
    }

    async fn stream(&mut self, out: &mut dyn OutputSink) -> Result<u64, G2gError> {
        let layout = self.layout.ok_or(G2gError::NotConfigured)?;
        if self.num_buffers == 0 {
            self.capture = None;
            crate::numbuffers::finished_at_zero_limit(self.num_buffers, out).await?;
            return Ok(0);
        }
        let capture = match self.capture.take() {
            Some(capture) => capture,
            None => self.subscribe(layout)?,
        };
        capture.start()?;

        let mut sequence = 0;
        while sequence < self.num_buffers {
            let Some(event) = capture.receiver.recv().await else {
                break;
            };
            let packet = match event {
                InputEvent::Audio(packet) => packet,
                InputEvent::Failed(error) | InputEvent::AudioFailed(error) => return Err(error),
                _ => continue,
            };
            let frames = packet.sample_frames as usize;
            if frames.checked_mul(layout.bytes_per_sample_frame) != Some(packet.samples.len()) {
                return Err(G2gError::CapsMismatch);
            }
            let duration_ns = crate::audioconvert::samples_to_ns(
                u64::from(packet.sample_frames),
                AUDIO_SAMPLE_RATE,
            );
            let pts_ns = capture.stamp(
                self.clock_sync.as_ref(),
                packet.hardware_time_ns,
                duration_ns,
            )?;
            let frame = Frame::from_system_bytes(
                packet.samples,
                FrameTiming {
                    pts_ns,
                    dts_ns: pts_ns,
                    duration_ns,
                    capture_ns: pts_ns,
                    arrival_ns: g2g_core::metrics::monotonic_ns(),
                    keyframe: true,
                    ..FrameTiming::default()
                },
                sequence,
            );
            if out.push(PipelinePacket::DataFrame(frame)).await.is_err() {
                return Ok(sequence);
            }
            sequence += 1;
        }
        out.push(PipelinePacket::Eos).await?;
        Ok(sequence)
    }
}

impl SourceLoop for DeckLinkAudioSrc {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(pcm_caps(DEFAULT_AUDIO_FORMAT, self.channels)))
    }

    fn caps_constraint(
        &mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'_>, G2gError>> + '_ {
        ready(Ok(CapsConstraint::Produces(CapsSet::from_alternatives(
            Vec::from([
                pcm_caps(DEFAULT_AUDIO_FORMAT, self.channels),
                pcm_caps(AudioFormat::PcmS16Le, self.channels),
            ]),
        ))))
    }

    fn configure_pipeline(&mut self, caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let layout = SoundLayout::from_caps(caps)?;
        if layout.channels != self.channels {
            return Err(G2gError::CapsMismatch);
        }
        match &self.capture {
            Some(capture) => capture.reconfigure_audio(layout)?,
            None => self.capture = Some(self.subscribe(layout)?),
        }
        self.layout = Some(layout);
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "SDI audio source",
            "Source/Audio/Hardware",
            "Captures PCM audio from a shared input for Blackmagic Design DeckLink",
            crate::AARON_BOXER,
        )
    }

    fn latency(&self) -> LatencyReport {
        let period = self
            .capture
            .as_ref()
            .map_or(0, |capture| capture.input.frame_period_ns());
        LatencyReport::live(period, None)
    }

    fn provide_clock(&self) -> Option<ClockCandidate> {
        let clock = self.capture.as_ref()?.input.clock();
        Some(ClockCandidate::new(ClockPriority::LiveSource, clock))
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[
            PropertySpec::new(
                "device-number",
                PropKind::Int,
                "Input device index shared with decklinkvideosrc",
            )
            .with_default("0")
            .with_range("0", "2147483647"),
            PropertySpec::new(
                "connection",
                PropKind::Str,
                "Audio input connection, auto follows the video connection or the board setting",
            )
            .with_default(AUTO_MODE)
            .with_enum_values(AudioConnection::VALUES),
            PropertySpec::new(
                "channels",
                PropKind::Uint,
                "Number of interleaved audio channels (2, 8 or 16)",
            )
            .with_default("2")
            .with_range("2", "16"),
            PropertySpec::new(
                "buffer-size",
                PropKind::Uint,
                "Captured audio packets held for downstream before the oldest is dropped",
            )
            .with_default(DEFAULT_BUFFER_SIZE_TEXT)
            .with_range("1", "2147483647"),
            crate::numbuffers::num_buffers_property(
                "audio packets to capture then EOS (-1 = forever)",
            ),
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if name == "num-buffers" {
            return crate::numbuffers::set_num_buffers(&mut self.num_buffers, &value);
        }
        if self.layout.is_some() && self.get_property(name).is_some() {
            return Err(PropError::ReadOnly);
        }
        match name {
            "device-number" => self.device_number = device_number_from_property(&value)?,
            "connection" => {
                self.connection = match value.as_str().ok_or(PropError::Type)? {
                    AUTO_MODE => None,
                    name => Some(AudioConnection::from_name(name).ok_or(PropError::Value)?),
                };
            }
            "channels" => {
                let count = value.as_uint().ok_or(PropError::Type)?;
                self.channels = AUDIO_CHANNEL_COUNTS
                    .into_iter()
                    .find(|&channels| u64::from(channels) == count)
                    .ok_or(PropError::Value)?;
            }
            "buffer-size" => {
                let size = value.as_uint().ok_or(PropError::Type)?;
                if !(1..=i32::MAX as u64).contains(&size) {
                    return Err(PropError::Value);
                }
                self.buffer_size = size as usize;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "device-number" => Some(PropValue::Int(i64::from(self.device_number))),
            "connection" => Some(PropValue::Str(
                self.connection
                    .map_or(AUTO_MODE, AudioConnection::name)
                    .into(),
            )),
            "channels" => Some(PropValue::Uint(u64::from(self.channels))),
            "buffer-size" => Some(PropValue::Uint(self.buffer_size as u64)),
            "num-buffers" => Some(crate::numbuffers::get_num_buffers(self.num_buffers)),
            _ => None,
        }
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(self.stream(out))
    }
}

impl PadTemplates for DeckLinkAudioSrc {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::source(audio_caps())])
    }
}
