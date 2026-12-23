// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    g2g_error, g2g_warn, AsyncElement, BusHandle, BusMessage, Caps, CapsConstraint,
    ConfigureOutcome, ElementMetadata, Frame, G2gError, OutputSink, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, Segment, TimecodeMeta,
};

use crate::audioconvert::RAW_AUDIO_FORMATS;
use crate::linkedstreams::{NamedGroups, SharedState};
use crate::pcmclip::clip_pcm_frame;
use crate::timeoverlay::format_timecode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AvWaitMode {
    Timecode,
    RunningTime,
    VideoFirst,
}

const MODES: [(&str, AvWaitMode); 3] = [
    ("timecode", AvWaitMode::Timecode),
    ("running-time", AvWaitMode::RunningTime),
    ("video-first", AvWaitMode::VideoFirst),
];

const NO_TIME: u64 = u64::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PassedSpan {
    start_ns: u64,
    stop_ns: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GateChange {
    dropping: bool,
    running_time_ns: u64,
}

#[derive(Debug, Clone, PartialEq)]
struct WaitSettings {
    mode: AvWaitMode,
    target_timecode: TimecodeMeta,
    end_timecode: Option<TimecodeMeta>,
    target_running_time_ns: Option<u64>,
    end_running_time_ns: Option<u64>,
    recording: bool,
}

#[derive(Debug, Default)]
struct WaitState {
    settings: WaitSettings,
    target_reached: bool,
    end_reached: bool,
    passed: Vec<PassedSpan>,
    video_known_to_ns: Option<u64>,
    video_ended: bool,
    has_audio: bool,
    first_audio_ns: Option<u64>,
    audio_ended: bool,
    // seeks flush both streams, and the two flushes arrive at different times
    video_flushes: u64,
    audio_flushes: u64,
    // counted above although no flush had arrived, so a late one is not counted again
    assumed_video_flushes: u64,
    assumed_audio_flushes: u64,
    // of the stream with fewer flushes, since the other one flushed
    frames_since_other_flushed: u32,
}

// links hold a few frames each, unless a `queue max-size-buffers` is set to more
const MOST_FRAMES_BEFORE_OWN_FLUSH: u32 = 64;

#[derive(Debug)]
enum Step<T> {
    Go(T),
    // the other stream has ended, and only a flush can continue it
    OtherEnded,
}

fn count_order(timecode: &TimecodeMeta) -> (u8, u8, u8, u16) {
    (
        timecode.hours,
        timecode.minutes,
        timecode.seconds,
        timecode.frames,
    )
}

fn parse_timecode(text: &str) -> Option<TimecodeMeta> {
    let mut fields = text.split([':', ';']);
    let timecode = TimecodeMeta {
        hours: fields.next()?.parse().ok()?,
        minutes: fields.next()?.parse().ok()?,
        seconds: fields.next()?.parse().ok()?,
        frames: fields.next()?.parse().ok()?,
        drop_frame: text.contains(';'),
        framerate_q16: None,
    };
    let in_range = timecode.hours < 24 && timecode.minutes < 60 && timecode.seconds < 60;
    (in_range && fields.next().is_none()).then_some(timecode)
}

impl Default for WaitSettings {
    fn default() -> Self {
        Self {
            mode: AvWaitMode::Timecode,
            target_timecode: TimecodeMeta::default(),
            end_timecode: None,
            target_running_time_ns: None,
            end_running_time_ns: None,
            recording: true,
        }
    }
}

impl WaitSettings {
    fn end_follows_target(&self) -> bool {
        match self.mode {
            AvWaitMode::Timecode => self
                .end_timecode
                .is_none_or(|end| count_order(&end) > count_order(&self.target_timecode)),
            AvWaitMode::RunningTime => self
                .end_running_time_ns
                .is_none_or(|end| end > self.target_running_time_ns.unwrap_or(0)),
            AvWaitMode::VideoFirst => true,
        }
    }
}

impl WaitState {
    fn is_passing(&self) -> bool {
        self.passed
            .last()
            .is_some_and(|span| span.stop_ns.is_none())
    }

    fn stop_passing(&mut self, running_time_ns: u64) -> Option<GateChange> {
        let open = self
            .passed
            .last_mut()
            .filter(|span| span.stop_ns.is_none())?;
        open.stop_ns = Some(running_time_ns);
        Some(GateChange {
            dropping: true,
            running_time_ns,
        })
    }

    fn take_video(
        &mut self,
        start_ns: u64,
        duration_ns: u64,
        timecode: Option<TimecodeMeta>,
    ) -> Option<GateChange> {
        let at_or_after = |limit: TimecodeMeta| {
            timecode.is_some_and(|timecode| count_order(&timecode) >= count_order(&limit))
        };
        self.target_reached |= match self.settings.mode {
            AvWaitMode::Timecode => at_or_after(self.settings.target_timecode),
            AvWaitMode::RunningTime => self
                .settings
                .target_running_time_ns
                .is_none_or(|target| start_ns >= target),
            AvWaitMode::VideoFirst => self.first_audio_ns.is_none_or(|first| start_ns >= first),
        };
        self.end_reached |= self.target_reached
            && match self.settings.mode {
                AvWaitMode::Timecode => self.settings.end_timecode.is_some_and(at_or_after),
                AvWaitMode::RunningTime => self
                    .settings
                    .end_running_time_ns
                    .is_some_and(|end| start_ns >= end),
                AvWaitMode::VideoFirst => false,
            };
        let end_ns = start_ns.saturating_add(duration_ns);
        self.video_known_to_ns = self.video_known_to_ns.max(Some(end_ns));

        let passes = self.settings.recording && self.target_reached && !self.end_reached;
        match (self.is_passing(), passes) {
            (false, true) => {
                self.passed.push(PassedSpan {
                    start_ns,
                    stop_ns: None,
                });
                Some(GateChange {
                    dropping: false,
                    running_time_ns: start_ns,
                })
            }
            (true, false) => self.stop_passing(start_ns),
            _ => None,
        }
    }

    fn end_video(&mut self) -> Option<GateChange> {
        self.video_ended = true;
        self.stop_passing(self.video_known_to_ns?)
    }

    fn flush_video(&mut self) -> Option<GateChange> {
        let change = self
            .video_known_to_ns
            .and_then(|known_to_ns| self.stop_passing(known_to_ns));
        self.target_reached = false;
        self.end_reached = false;
        self.passed.clear();
        self.video_known_to_ns = None;
        self.video_ended = false;
        self.assumed_audio_flushes = 0;
        if self.assumed_video_flushes > 0 {
            self.assumed_video_flushes -= 1;
        } else {
            self.video_flushes += 1;
        }
        self.frames_since_other_flushed = 0;
        if self.audio_flushes < self.video_flushes {
            self.first_audio_ns = None;
        }
        change
    }

    fn flush_audio(&mut self) {
        self.first_audio_ns = None;
        self.audio_ended = false;
        self.assumed_video_flushes = 0;
        if self.assumed_audio_flushes > 0 {
            self.assumed_audio_flushes -= 1;
        } else {
            self.audio_flushes += 1;
        }
        self.frames_since_other_flushed = 0;
    }

    fn take_flush_as_one_sided(&mut self) {
        let flushes = self.video_flushes.max(self.audio_flushes);
        self.assumed_video_flushes += flushes - self.video_flushes;
        self.assumed_audio_flushes += flushes - self.audio_flushes;
        self.video_flushes = flushes;
        self.audio_flushes = flushes;
        self.frames_since_other_flushed = 0;
    }

    fn other_was_not_flushed(&self) -> bool {
        self.frames_since_other_flushed > MOST_FRAMES_BEFORE_OWN_FLUSH
    }

    fn arrive_video(&mut self) {
        if self.video_flushes < self.audio_flushes {
            self.frames_since_other_flushed += 1;
        }
    }

    fn arrive_audio(&mut self, start_ns: u64) {
        let before_own_flush = self.audio_flushes < self.video_flushes;
        if before_own_flush {
            self.frames_since_other_flushed += 1;
        }
        if !before_own_flush || self.other_was_not_flushed() {
            self.first_audio_ns.get_or_insert(start_ns);
        }
    }

    // `None` while the video has to wait for the first audio buffer
    fn video_step(&self) -> Option<Step<()>> {
        let waits = self.settings.mode == AvWaitMode::VideoFirst
            && self.has_audio
            && self.first_audio_ns.is_none()
            && self.video_flushes >= self.audio_flushes;
        match (waits, self.audio_ended) {
            (false, _) => Some(Step::Go(())),
            (true, true) if self.video_flushes == self.audio_flushes => Some(Step::Go(())),
            (true, true) => Some(Step::OtherEnded),
            (true, false) => None,
        }
    }

    // the spans that decide an audio buffer, none for one from before a seek, `None` while it has to wait
    fn audio_step(&mut self, end_ns: u64) -> Option<Step<Vec<PassedSpan>>> {
        if self.audio_flushes > self.video_flushes {
            if self.video_ended {
                return Some(Step::OtherEnded);
            }
            if !self.other_was_not_flushed() {
                return None;
            }
            self.take_flush_as_one_sided();
        }
        let covered = self.video_known_to_ns.is_some_and(|known| known >= end_ns);
        if self.audio_flushes < self.video_flushes {
            if !covered {
                return Some(Step::Go(Vec::new()));
            }
            if self.other_was_not_flushed() {
                self.take_flush_as_one_sided();
            }
        }
        (covered || self.video_ended).then(|| Step::Go(self.passed.clone()))
    }
}

/// The decision the video and the audio `avwait` of one pair share.
#[derive(Debug)]
pub struct WaitGroup {
    shared: SharedState<WaitState>,
}

static WAIT_GROUPS: NamedGroups<WaitGroup> = NamedGroups::new();

impl WaitGroup {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            shared: SharedState::new(WaitState::default()),
        })
    }

    /// The group a launch line's `avwait name=` built, so an application can
    /// change `recording` while the pipeline runs.
    pub fn named(name: &str) -> Arc<Self> {
        WAIT_GROUPS.join(name, Self::new)
    }

    pub fn set_recording(&self, recording: bool) {
        self.shared.lock().settings.recording = recording;
    }

    async fn wait_for_step<T>(&self, mut step: impl FnMut(&mut WaitState) -> Option<Step<T>>) -> T {
        let mut yields = 0;
        loop {
            match self.shared.wait_for(&mut step).await {
                Step::Go(decision) => return decision,
                Step::OtherEnded if yields < MOST_FRAMES_BEFORE_OWN_FLUSH => {
                    yields += 1;
                    tokio::task::yield_now().await;
                }
                Step::OtherEnded => self.shared.update(WaitState::take_flush_as_one_sided),
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum StreamRole {
    Video,
    Audio {
        sample_rate: u32,
        bytes_per_sample_frame: usize,
    },
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::avwait::{AvWait, WaitGroup};
///
/// let group = WaitGroup::new();
/// let video = AvWait::new(group.clone());
/// let audio = AvWait::new(group);
/// ```
#[derive(Debug)]
pub struct AvWait {
    group: Arc<WaitGroup>,
    group_name: String,
    role: Option<StreamRole>,
    segment: Segment,
    warned_of_missing_timecode: bool,
    bus: Option<BusHandle>,
    log_name: LogName,
}

impl AvWait {
    pub fn new(group: Arc<WaitGroup>) -> Self {
        Self {
            group,
            group_name: String::new(),
            role: None,
            segment: Segment::new(),
            warned_of_missing_timecode: false,
            bus: None,
            log_name: LogName::new(),
        }
    }

    fn role_in(caps: &Caps) -> Result<StreamRole, G2gError> {
        match caps {
            Caps::RawVideo { .. } => Ok(StreamRole::Video),
            Caps::Audio {
                format,
                channels: channels @ 1..,
                sample_rate: sample_rate @ 1..,
                ..
            } if RAW_AUDIO_FORMATS.contains(format) => Ok(StreamRole::Audio {
                sample_rate: *sample_rate,
                bytes_per_sample_frame: format.bytes_per_sample().ok_or(G2gError::CapsMismatch)?
                    * usize::from(*channels),
            }),
            _ => Err(G2gError::CapsMismatch),
        }
    }

    fn report(&self, change: Option<GateChange>) {
        let (Some(change), Some(bus)) = (change, &self.bus) else {
            return;
        };
        let instance = self.log_name.instance();
        bus.try_post(BusMessage::AvWaitStatus {
            element: match self.group_name.as_str() {
                "" => instance.unwrap_or(short_type_name::<Self>()).into(),
                group_name => group_name.into(),
            },
            dropping: change.dropping,
            running_time_ns: change.running_time_ns,
        });
    }

    async fn gate_video(&mut self, frame: Frame, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        self.group.shared.update(WaitState::arrive_video);
        let Some(start_ns) = self.segment.to_running_time(frame.timing.pts_ns) else {
            return Ok(());
        };
        let timecode = frame.meta.get::<TimecodeMeta>().copied();
        let shared = &self.group.shared;
        self.group.wait_for_step(|state| state.video_step()).await;
        let duration_ns = frame.timing.duration_ns;
        let (change, passing, waits_for_timecode) = shared.update(|state| {
            let change = state.take_video(start_ns, duration_ns, timecode);
            let waits = state.settings.mode == AvWaitMode::Timecode && !state.target_reached;
            (change, state.is_passing(), waits)
        });
        if waits_for_timecode && timecode.is_none() && !self.warned_of_missing_timecode {
            g2g_warn!(
                self,
                "mode=timecode drops everything until a frame with a timecode arrives, `timecodestamper` adds them"
            );
            self.warned_of_missing_timecode = true;
        }
        self.report(change);
        if passing {
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }

    async fn gate_audio(
        &mut self,
        frame: Frame,
        sample_rate: u32,
        bytes_per_sample_frame: usize,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let pts_ns = frame.timing.pts_ns;
        let Some(start_ns) = self.segment.to_running_time(pts_ns) else {
            return Ok(());
        };
        let byte_count = frame
            .domain
            .require_system_slice(short_type_name::<Self>())?
            .len();
        let samples = (byte_count / bytes_per_sample_frame) as u64;
        let end_ns = start_ns.saturating_add(ticks_to_ns(samples, sample_rate));

        self.group
            .shared
            .update(|state| state.arrive_audio(start_ns));
        let passed = self
            .group
            .wait_for_step(|state| state.audio_step(end_ns))
            .await;
        let overlapping: Vec<PassedSpan> = passed
            .into_iter()
            .filter(|span| {
                span.start_ns < end_ns && span.stop_ns.is_none_or(|stop_ns| stop_ns > start_ns)
            })
            .collect();
        let to_pts = |running_ns: u64| running_ns.saturating_add(pts_ns).saturating_sub(start_ns);
        let whole = overlapping.iter().any(|span| {
            span.start_ns <= start_ns && span.stop_ns.is_none_or(|stop_ns| stop_ns >= end_ns)
        });
        if whole {
            out.push(PipelinePacket::DataFrame(frame)).await?;
            return Ok(());
        }
        for span in overlapping {
            let edges = Segment {
                start: to_pts(span.start_ns),
                stop: span.stop_ns.map(to_pts),
                ..Segment::new()
            };
            if let Some(clipped) =
                clip_pcm_frame(&frame, &edges, bytes_per_sample_frame, sample_rate)?
            {
                out.push(PipelinePacket::DataFrame(clipped)).await?;
            }
        }
        Ok(())
    }
}

impl AsyncElement for AvWait {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Timecode wait",
            "Filter/Audio/Video",
            "Drops all audio and video until a timecode or a running time is reached",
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
        let role = Self::role_in(absolute_caps)?;
        let mut state = self.group.shared.lock();
        if matches!(role, StreamRole::Audio { .. }) {
            state.has_audio = true;
        }
        if !state.settings.end_follows_target() {
            g2g_error!(self, "the end must be later than the target");
            return Err(G2gError::CapsMismatch);
        }
        drop(state);
        self.role = Some(role);
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let role = self.role.ok_or(G2gError::NotConfigured)?;
            let shared = &self.group.shared;
            match (role, packet) {
                (StreamRole::Video, PipelinePacket::DataFrame(frame)) => {
                    self.gate_video(frame, out).await?;
                }
                (
                    StreamRole::Audio {
                        sample_rate,
                        bytes_per_sample_frame,
                    },
                    PipelinePacket::DataFrame(frame),
                ) => {
                    self.gate_audio(frame, sample_rate, bytes_per_sample_frame, out)
                        .await?;
                }
                (StreamRole::Video, PipelinePacket::Eos) => {
                    self.report(shared.update(WaitState::end_video));
                }
                (StreamRole::Audio { .. }, PipelinePacket::Eos) => {
                    shared.update(|state| state.audio_ended = true);
                }
                (role, PipelinePacket::Flush) => {
                    match role {
                        StreamRole::Video => self.report(shared.update(WaitState::flush_video)),
                        StreamRole::Audio { .. } => shared.update(WaitState::flush_audio),
                    }
                    self.segment = Segment::new();
                    out.push(PipelinePacket::Flush).await?;
                }
                (_, PipelinePacket::Segment(segment)) => {
                    self.segment = segment;
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                (_, other) => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        AVWAIT_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let timecode = || {
            let text = value.as_str().ok_or(PropError::Type)?;
            parse_timecode(text).ok_or(PropError::Value)
        };
        let optional_time = || {
            let time_ns = value.as_uint().ok_or(PropError::Type)?;
            Ok(Some(time_ns).filter(|&time_ns| time_ns != NO_TIME))
        };
        if name == "group" {
            let group_name = value.as_str().ok_or(PropError::Type)?;
            let joined = WaitGroup::named(group_name);
            let settings = self.group.shared.lock().settings.clone();
            if settings != WaitSettings::default() {
                joined.shared.lock().settings = settings;
            }
            self.group = joined;
            self.group_name = group_name.to_string();
            return Ok(());
        }
        let settings = &mut self.group.shared.lock().settings;
        match name {
            "mode" => {
                let mode = value.as_str().ok_or(PropError::Type)?;
                settings.mode = MODES
                    .into_iter()
                    .find(|(name, _)| *name == mode)
                    .map(|(_, mode)| mode)
                    .ok_or(PropError::Value)?;
            }
            "target-timecode" | "target-timecode-string" => settings.target_timecode = timecode()?,
            "end-timecode" => settings.end_timecode = Some(timecode()?),
            "target-running-time" => settings.target_running_time_ns = optional_time()?,
            "end-running-time" => settings.end_running_time_ns = optional_time()?,
            "recording" => settings.recording = value.as_bool().ok_or(PropError::Type)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let settings = &self.group.shared.lock().settings;
        let time = |time_ns: Option<u64>| Some(PropValue::Uint(time_ns.unwrap_or(NO_TIME)));
        match name {
            "group" => Some(PropValue::Str(self.group_name.clone())),
            "mode" => MODES
                .into_iter()
                .find(|(_, mode)| *mode == settings.mode)
                .map(|(name, _)| PropValue::Str(name.into())),
            "target-timecode" | "target-timecode-string" => {
                Some(PropValue::Str(format_timecode(&settings.target_timecode)))
            }
            "end-timecode" => settings
                .end_timecode
                .as_ref()
                .map(|end| PropValue::Str(format_timecode(end))),
            "target-running-time" => time(settings.target_running_time_ns),
            "end-running-time" => time(settings.end_running_time_ns),
            "recording" => Some(PropValue::Bool(settings.recording)),
            _ => None,
        }
    }
}

impl LogSource for AvWait {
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

static AVWAIT_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "mode",
        PropKind::Str,
        "what to wait for: a video timecode, a running time, or the first video frame",
    )
    .with_enum_values("timecode | running-time | video-first")
    .with_default("timecode"),
    PropertySpec::new(
        "target-timecode",
        PropKind::Str,
        "mode=timecode: the video timecode both streams start at, HH:MM:SS:FF",
    )
    .with_default("00:00:00:00"),
    PropertySpec::new(
        "target-timecode-string",
        PropKind::Str,
        "gst's string form of `target-timecode`",
    )
    .with_default("00:00:00:00"),
    PropertySpec::new(
        "end-timecode",
        PropKind::Str,
        "mode=timecode: the video timecode both streams stop before, HH:MM:SS:FF",
    ),
    PropertySpec::new(
        "target-running-time",
        PropKind::Uint,
        "mode=running-time: nanoseconds both streams start at",
    )
    .with_default("18446744073709551615"),
    PropertySpec::new(
        "end-running-time",
        PropKind::Uint,
        "mode=running-time: nanoseconds both streams stop at",
    )
    .with_default("18446744073709551615"),
    PropertySpec::new(
        "recording",
        PropKind::Bool,
        "false drops everything, whatever the other properties are",
    )
    .with_default("true"),
    PropertySpec::new(
        "group",
        PropKind::Str,
        "name shared by the `avwait` of the video and the one of the audio",
    ),
];
