// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use std::sync::Mutex;

use g2g_core::log::{short_type_name, LogName};
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    AsyncElement, AudioFormat, BusHandle, BusMessage, Caps, CapsConstraint, ConfigureOutcome,
    ElementMetadata, Frame, G2gError, OutputSink, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, Segment,
};

use crate::audioconvert::{decode, RAW_AUDIO_FORMATS};
use crate::level::IntervalSums;
use crate::linkedstreams::NamedGroups;

#[derive(Debug, Clone, Copy)]
struct PcmShape {
    format: AudioFormat,
    channels: usize,
    sample_rate: u32,
}

#[derive(Debug)]
struct PendingAudio {
    start_ns: u64,
    shape: PcmShape,
    samples: Vec<f32>,
    measured_frames: usize,
}

impl PendingAudio {
    fn next_frame_time_ns(&self) -> Option<u64> {
        let frames = self.samples.len() / self.shape.channels;
        (self.measured_frames < frames).then(|| {
            let elapsed_ns = ticks_to_ns(self.measured_frames as u64, self.shape.sample_rate);
            self.start_ns.saturating_add(elapsed_ns)
        })
    }

    fn take_frame(&mut self) -> &[f32] {
        let first = self.measured_frames * self.shape.channels;
        self.measured_frames += 1;
        &self.samples[first..first + self.shape.channels]
    }
}

#[derive(Debug)]
struct FrameLevel {
    video_frame_ns: u64,
    peak_db: Vec<f64>,
    rms_db: Vec<f64>,
}

#[derive(Debug, Default)]
struct LevelState {
    has_video: bool,
    // of each video frame whose audio is not measured yet
    video_starts_ns: VecDeque<u64>,
    video_end_ns: u64,
    video_ended: bool,
    audio_shape: Option<PcmShape>,
    audio: VecDeque<PendingAudio>,
    audio_ended: bool,
    sums: IntervalSums,
}

impl LevelState {
    fn completed_levels(&mut self) -> Vec<FrameLevel> {
        let mut levels = Vec::new();
        let Some(shape) = self.audio_shape else {
            return levels;
        };
        while let Some(&start_ns) = self.video_starts_ns.front() {
            let end_ns = match self.video_starts_ns.get(1) {
                Some(&next_start_ns) => next_start_ns,
                None if self.video_ended => self.video_end_ns,
                None => return levels,
            };
            if !self.measure_until(start_ns, end_ns) {
                return levels;
            }
            let sums = core::mem::replace(&mut self.sums, IntervalSums::new(shape.channels));
            levels.push(FrameLevel {
                video_frame_ns: start_ns,
                peak_db: sums.peak_db(),
                rms_db: sums.rms_db(),
            });
            self.video_starts_ns.pop_front();
        }
        if self.video_ended {
            self.audio.clear();
        }
        levels
    }

    // whether all the audio before `end_ns` has arrived
    fn measure_until(&mut self, start_ns: u64, end_ns: u64) -> bool {
        while let Some(pending) = self.audio.front_mut() {
            while let Some(at_ns) = pending.next_frame_time_ns() {
                if at_ns >= end_ns {
                    return true;
                }
                let frame = pending.take_frame();
                if at_ns >= start_ns {
                    self.sums.add(frame);
                }
            }
            self.audio.pop_front();
        }
        self.audio_ended
    }
}

/// What the video and the audio `videoframe-audiolevel` of one pair share.
#[derive(Debug, Default)]
pub struct LevelGroup {
    state: Mutex<LevelState>,
}

static LEVEL_GROUPS: NamedGroups<LevelGroup> = NamedGroups::new();

impl LevelGroup {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::videoframeaudiolevel::{LevelGroup, VideoFrameAudioLevel};
///
/// let group = LevelGroup::new();
/// let video = VideoFrameAudioLevel::new(group.clone());
/// let audio = VideoFrameAudioLevel::new(group);
/// ```
#[derive(Debug)]
pub struct VideoFrameAudioLevel {
    group: Arc<LevelGroup>,
    group_name: String,
    // set by the caps, `None` in the element of the video
    audio: Option<PcmShape>,
    segment: Segment,
    bus: Option<BusHandle>,
    log_name: LogName,
}

impl VideoFrameAudioLevel {
    pub fn new(group: Arc<LevelGroup>) -> Self {
        Self {
            group,
            group_name: String::new(),
            audio: None,
            segment: Segment::new(),
            bus: None,
            log_name: LogName::new(),
        }
    }

    // posts under the lock, so the levels of the two arms leave in order
    fn update(&self, change: impl FnOnce(&mut LevelState)) {
        let mut state = self.group.state.lock().unwrap();
        change(&mut state);
        let levels = state.completed_levels();
        let Some(bus) = &self.bus else {
            return;
        };
        let element = match self.group_name.as_str() {
            "" => self
                .log_name
                .instance()
                .unwrap_or(short_type_name::<Self>()),
            group_name => group_name,
        };
        for level in levels {
            bus.try_post(BusMessage::Level {
                element: element.into(),
                pts_ns: level.video_frame_ns,
                peak_db: level.peak_db,
                rms_db: level.rms_db,
            });
        }
    }

    fn take_frame(&self, frame: &Frame) -> Result<(), G2gError> {
        let Some(start_ns) = self.segment.to_running_time(frame.timing.pts_ns) else {
            return Ok(());
        };
        let Some(shape) = self.audio else {
            let end_ns = start_ns.saturating_add(frame.timing.duration_ns);
            self.update(|state| {
                if state.audio_shape.is_some() {
                    state.video_starts_ns.push_back(start_ns);
                    state.video_end_ns = end_ns;
                }
            });
            return Ok(());
        };
        let bytes = frame
            .domain
            .require_system_slice(short_type_name::<Self>())?;
        let samples = decode(bytes, shape.format);
        self.update(|state| {
            if state.has_video {
                state.audio.push_back(PendingAudio {
                    start_ns,
                    shape,
                    samples,
                    measured_frames: 0,
                });
            }
        });
        Ok(())
    }

    fn end_stream(&self) {
        let is_audio = self.audio.is_some();
        self.update(|state| match is_audio {
            true => state.audio_ended = true,
            false => state.video_ended = true,
        });
    }

    fn flush(&mut self) {
        let shape = self.audio;
        self.update(|state| match shape {
            Some(shape) => {
                state.audio.clear();
                state.audio_ended = false;
                state.sums = IntervalSums::new(shape.channels);
            }
            None => {
                state.video_starts_ns.clear();
                state.video_ended = false;
            }
        });
        self.segment = Segment::new();
    }
}

impl AsyncElement for VideoFrameAudioLevel {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Video-frame audio level",
            "Filter/Analyzer/Audio",
            "Posts each channel's peak and RMS level in dB on the bus once per video frame",
            crate::AARON_BOXER,
        )
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::IdentityAny
    }

    fn output_domain_follows_input(&self) -> bool {
        true
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.audio = match absolute_caps {
            Caps::RawVideo { .. } => None,
            Caps::Audio {
                format,
                channels: channels @ 1..,
                sample_rate: sample_rate @ 1..,
                ..
            } if RAW_AUDIO_FORMATS.contains(format) => Some(PcmShape {
                format: *format,
                channels: usize::from(*channels),
                sample_rate: *sample_rate,
            }),
            _ => return Err(G2gError::CapsMismatch),
        };
        let shape = self.audio;
        self.update(|state| match shape {
            None => state.has_video = true,
            Some(shape) => {
                let channels = state.audio_shape.map(|before| before.channels);
                if channels != Some(shape.channels) {
                    state.audio.clear();
                    state.sums = IntervalSums::new(shape.channels);
                }
                state.audio_shape = Some(shape);
            }
        });
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match &packet {
                PipelinePacket::DataFrame(frame) => self.take_frame(frame)?,
                PipelinePacket::Flush => self.flush(),
                PipelinePacket::Segment(segment) => self.segment = *segment,
                PipelinePacket::Eos => {
                    self.end_stream();
                    return Ok(());
                }
                _ => {}
            }
            out.push(packet).await?;
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        VIDEOFRAME_AUDIOLEVEL_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "group" => {
                let group_name = value.as_str().ok_or(PropError::Type)?;
                self.group = LEVEL_GROUPS.join(group_name, LevelGroup::new);
                self.group_name = group_name.to_string();
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "group" => Some(PropValue::Str(self.group_name.clone())),
            _ => None,
        }
    }
}

static VIDEOFRAME_AUDIOLEVEL_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "group",
    PropKind::Str,
    "name shared by the element of the video and the one of the audio",
)];
