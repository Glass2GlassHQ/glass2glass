// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Keyframe-aligned start/stop recording across several streams (`togglerecord`).
//!
//! gst's `togglerecord` is one element with a main `sink`/`src` pair plus
//! `sink_%u`/`src_%u` request pads, N in and N out. g2g's graph has no N-in N-out
//! node kind, so the port is one [`ToggleRecord`] per stream, all sharing a
//! [`RecordGroup`]: the `group` property (or `RecordGroup::new()` from Rust) is
//! what a gst request pad is here. A `group=` name joins only the elements of
//! the same `parse_launch` call, so two pipelines picking one name stay apart,
//! and [`RecordGroup::named`] from outside a parse reaches the group a line
//! built, which is how an application toggles a text pipeline while it plays.
//!
//! The main stream decides. `record=true` moves the group to `Starting`, and the
//! main forwards nothing until its next keyframe, which opens a recorded span at
//! that frame's running time. `record=false` moves it to `Stopping`, and the main
//! keeps forwarding until its next keyframe, which closes the span just before
//! that frame. A secondary forwards a frame only when its running time falls inside a
//! recorded span, and it may only ask once the main stream has passed the end of
//! that frame, so it never decides ahead of the main.
//!
//! Two differences from gst. gst blocks a non-live upstream while paused; g2g
//! drops, because a g2g source keeps producing. And gst rejects any delta frame on
//! a secondary pad, which in g2g would reject every raw stream (raw frames carry
//! `keyframe: false`), so the check applies only to a secondary whose negotiated
//! caps are compressed video, where cutting mid-GOP really is undecodable.
//!
//! A flush of the main stream ends its open span, and the recording goes on at the
//! next keyframe where the recorded time had got to. A seek flushes every stream,
//! each at its own place, so a secondary counts its flushes against the main's.
//!
//! Each stream is its own arm, and a secondary parks until the main advances, so
//! every branch needs enough link capacity to hold the frames in flight, the same
//! reason gst asks for a `queue` per pad.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::linkedstreams::{
    FlushPair, FollowingFrame, LinkedStream, NamedGroups, SharedState, Step,
};

use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::{
    g2g_error, AsyncElement, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, G2gError,
    OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec, Segment,
};

/// The stop time of the span the group is still recording into.
const SPAN_OPEN: u64 = u64::MAX;

/// Where the group is in the keyframe handshake, gst's `RecordingState`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum RecordState {
    #[default]
    Stopped,
    Starting,
    Recording,
    Stopping,
}

#[derive(Debug, Default)]
struct GroupState {
    record: bool,
    state: RecordState,
    /// Running time at the end of the newest main-stream frame, forwarded or
    /// dropped. A secondary can decide any frame ending at or before this.
    main_position_ns: Option<u64>,
    main_ended: bool,
    /// The keyframe-aligned spans the main stream decided, in order. The last
    /// stop is [`SPAN_OPEN`] while recording.
    spans: Vec<RecordedSpan>,
    /// The recorded time of all spans before the main stream's last flush.
    recorded_before_flush_ns: u64,
    main_claimed: bool,
    secondaries: BTreeMap<u64, FlushPair>,
    next_secondary: u64,
}

#[derive(Debug)]
struct RecordedSpan {
    start_ns: u64,
    stop_ns: u64,
    /// How far its first frame lies before the start of the input segment.
    before_segment_ns: u64,
}

/// A frame in running time, moved to the edge of its segment when outside.
#[derive(Debug, Clone, Copy)]
struct RunningFrame {
    start_ns: u64,
    end_ns: u64,
    before_segment_ns: u64,
    after_segment_ns: u64,
}

impl RunningFrame {
    fn new(pts_ns: u64, duration_ns: u64, segment: &Segment) -> Option<Self> {
        let inside = |at_ns: u64| {
            at_ns
                .max(segment.start)
                .min(segment.stop.unwrap_or(u64::MAX))
        };
        let start_ns = inside(pts_ns);
        let end_ns = inside(pts_ns.saturating_add(duration_ns));
        Some(Self {
            start_ns: segment.to_running_time(start_ns)?,
            end_ns: segment.to_running_time(end_ns)?,
            before_segment_ns: start_ns.saturating_sub(pts_ns),
            after_segment_ns: pts_ns.saturating_sub(start_ns),
        })
    }
}

#[derive(Debug, PartialEq)]
struct RecordedPlace {
    /// `None` when the frame lies before the start of the output.
    pts_ns: Option<u64>,
    segment: Segment,
}

/// The shared record decision one or more [`ToggleRecord`] elements act on.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::togglerecord::{RecordGroup, ToggleRecord};
///
/// // gst-launch equivalent: togglerecord group=take main=true / main=false
/// let group = RecordGroup::new();
/// let video = ToggleRecord::main(group.clone());
/// let audio = ToggleRecord::secondary(group.clone());
/// group.set_record(true);
/// ```
#[derive(Debug)]
pub struct RecordGroup {
    shared: SharedState<GroupState>,
}

impl RecordGroup {
    /// The group of that name in the parse running on this thread, or, called
    /// from outside every parse as an application is, the one the earliest
    /// parse still holding that name built. Created on first ask.
    ///
    /// A running arm owns its element, so this is how an application starts and
    /// stops a recording its launch line set up. Ask after parsing the line:
    /// before that nothing holds the name and this makes a group of its own.
    pub fn named(name: &str) -> Arc<Self> {
        RECORD_GROUPS.join(name, RecordGroup::new)
    }

    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            shared: SharedState::new(GroupState::default()),
        })
    }

    /// Start or stop recording. Takes effect on the main stream's next keyframe.
    pub fn set_record(&self, record: bool) {
        self.shared.lock().record = record;
    }

    pub fn record(&self) -> bool {
        self.shared.lock().record
    }

    /// Whether frames are still going into a recording. `Stopping` counts: the
    /// span stays open until the main stream's next keyframe closes it.
    pub fn recording(&self) -> bool {
        matches!(
            self.shared.lock().state,
            RecordState::Recording | RecordState::Stopping
        )
    }

    fn claim_main(&self) -> Result<(), PropError> {
        let mut state = self.shared.lock();
        if state.main_claimed {
            return Err(PropError::Value);
        }
        state.main_claimed = true;
        Ok(())
    }

    fn release_main(&self) {
        self.shared.lock().main_claimed = false;
    }

    fn add_secondary(&self) -> u64 {
        let mut state = self.shared.lock();
        let secondary = state.next_secondary;
        state.next_secondary += 1;
        state.secondaries.insert(secondary, FlushPair::default());
        secondary
    }

    fn remove_secondary(&self, secondary: u64) {
        self.shared.lock().secondaries.remove(&secondary);
    }

    /// Park until the main stream has passed the end of a secondary's frame, then
    /// decide it. `None` drops it.
    async fn secondary_frame(
        &self,
        secondary: u64,
        frame: RunningFrame,
        upstream: &Segment,
    ) -> Option<RecordedPlace> {
        self.shared.update(|state| {
            state.flushes_of(secondary).arrive(LinkedStream::Following);
        });
        self.shared
            .wait_for_step(
                |state| state.flushes_of(secondary),
                |state| state.secondary_step(secondary, frame, upstream),
            )
            .await
    }
}

impl GroupState {
    /// Run the main stream's state machine over one frame. `None` drops it.
    fn main_frame(
        &mut self,
        frame: RunningFrame,
        keyframe: bool,
        upstream: &Segment,
    ) -> Option<RecordedPlace> {
        for flushes in self.secondaries.values_mut() {
            flushes.arrive(LinkedStream::Deciding);
        }
        match (self.state, self.record) {
            (RecordState::Stopped, true) => self.state = RecordState::Starting,
            (RecordState::Recording, false) => self.state = RecordState::Stopping,
            _ => {}
        }
        let forward = match self.state {
            RecordState::Stopped => false,
            RecordState::Starting => {
                // Recording can only begin on an independently decodable frame.
                if keyframe {
                    self.spans.push(RecordedSpan {
                        start_ns: frame.start_ns,
                        stop_ns: SPAN_OPEN,
                        before_segment_ns: frame.before_segment_ns,
                    });
                    self.state = RecordState::Recording;
                    true
                } else {
                    false
                }
            }
            RecordState::Recording => true,
            RecordState::Stopping => {
                // The span ends just before the keyframe, so the recording is a
                // whole number of GOPs.
                if keyframe {
                    if let Some(span) = self.spans.last_mut() {
                        span.stop_ns = frame.start_ns.max(span.start_ns);
                    }
                    self.state = RecordState::Stopped;
                    false
                } else {
                    true
                }
            }
        };
        self.main_position_ns = self.main_position_ns.max(Some(frame.end_ns));
        forward.then(|| self.place(frame, upstream)).flatten()
    }

    /// The main stream will not advance again, so an open span ends where it
    /// stopped and every parked secondary can decide.
    fn main_ended(&mut self) {
        self.main_ended = true;
        self.close_open_span();
    }

    fn main_flushed(&mut self) {
        self.close_open_span();
        for span in self.spans.drain(..) {
            self.recorded_before_flush_ns = self
                .recorded_before_flush_ns
                .saturating_add(span.before_segment_ns)
                .saturating_add(span.stop_ns - span.start_ns);
        }
        self.main_position_ns = None;
        self.main_ended = false;
        for flushes in self.secondaries.values_mut() {
            flushes.flush(LinkedStream::Deciding);
        }
    }

    fn close_open_span(&mut self) {
        if let (Some(span), Some(position_ns)) = (self.spans.last_mut(), self.main_position_ns) {
            if span.stop_ns == SPAN_OPEN {
                span.stop_ns = position_ns;
            }
        }
        self.state = RecordState::Stopped;
    }

    fn flushes_of(&mut self, secondary: u64) -> &mut FlushPair {
        self.secondaries
            .get_mut(&secondary)
            .expect("a configured secondary is in its group")
    }

    fn secondary_step(
        &mut self,
        secondary: u64,
        frame: RunningFrame,
        upstream: &Segment,
    ) -> Option<Step<Option<RecordedPlace>>> {
        let covered = self
            .main_position_ns
            .is_some_and(|position_ns| position_ns >= frame.end_ns);
        let main_ended = self.main_ended;
        let step = self
            .flushes_of(secondary)
            .following_step(covered, main_ended)?;
        Some(step.map(|following| match following {
            FollowingFrame::Decidable => self.place(frame, upstream),
            FollowingFrame::FromBeforeTheFlush => None,
        }))
    }

    /// Where a frame lands in the output: at the recorded time before it, or
    /// `None` when no span covers it. Every member derives its timeline from this
    /// one function, so the streams stay aligned across a pause.
    fn place(&self, frame: RunningFrame, upstream: &Segment) -> Option<RecordedPlace> {
        let mut recorded_ns = self.recorded_before_flush_ns;
        let mut running_ns = 0u64;
        let mut segment = Segment {
            start: recorded_ns,
            base: running_ns,
            ..*upstream
        };
        for span in &self.spans {
            if frame.start_ns < span.start_ns {
                return None;
            }
            recorded_ns = recorded_ns.saturating_add(span.before_segment_ns);
            if span.start_ns <= upstream.base {
                let before_ns = upstream.base.min(span.stop_ns) - span.start_ns;
                segment.start = recorded_ns.saturating_add(before_ns);
                segment.base = running_ns.saturating_add(before_ns);
            }
            if frame.start_ns < span.stop_ns {
                let recorded_at =
                    |at_ns: u64| recorded_ns.saturating_add(at_ns.saturating_sub(span.start_ns));
                let stop_ns = upstream
                    .stop
                    .and_then(|stop| upstream.to_running_time(stop));
                return Some(RecordedPlace {
                    pts_ns: recorded_at(frame.start_ns)
                        .saturating_add(frame.after_segment_ns)
                        .checked_sub(frame.before_segment_ns),
                    segment: Segment {
                        stop: stop_ns.map(recorded_at),
                        time: i64::try_from(segment.start).unwrap_or(i64::MAX),
                        position: segment.start,
                        ..segment
                    },
                });
            }
            let span_ns = span.stop_ns - span.start_ns;
            recorded_ns = recorded_ns.saturating_add(span_ns);
            running_ns = running_ns.saturating_add(span_ns);
        }
        None
    }
}

static RECORD_GROUPS: NamedGroups<RecordGroup> = NamedGroups::new();

/// # Example
///
/// ```no_run
/// use g2g_plugins::togglerecord::{RecordGroup, ToggleRecord};
///
/// let element = ToggleRecord::main(RecordGroup::new());
/// assert!(!element.is_live());
/// ```
#[derive(Debug)]
pub struct ToggleRecord {
    group: Arc<RecordGroup>,
    /// The `group=` name this element joined, empty for a private group.
    group_name: String,
    main: bool,
    /// Whether this element holds its group's single main slot.
    claimed_main: bool,
    /// The slot of a configured secondary in its group.
    secondary: Option<u64>,
    is_live: bool,
    upstream_segment: Segment,
    /// The segment written since the last flush, when timestamps are rewritten.
    output_segment: Option<Segment>,
    /// Whether every frame on this stream begins its own decodable unit, which
    /// only compressed video does not. A recording may start or stop anywhere on
    /// such a stream, and a secondary needs no keyframe flags at all.
    all_keyframes: bool,
    forwarded: u64,
    configured: bool,
    log_name: LogName,
}

impl ToggleRecord {
    /// The main stream of a private group, which is what a lone `togglerecord`
    /// in a launch line is until `group=` moves it.
    pub fn new() -> Self {
        Self::default()
    }

    /// The stream whose keyframes decide when the group records.
    pub fn main(group: Arc<RecordGroup>) -> Self {
        Self::build(group, String::new(), true)
    }

    /// A stream that follows the main stream's decision.
    pub fn secondary(group: Arc<RecordGroup>) -> Self {
        Self::build(group, String::new(), false)
    }

    fn build(group: Arc<RecordGroup>, group_name: String, main: bool) -> Self {
        Self {
            group,
            group_name,
            main,
            claimed_main: false,
            secondary: None,
            is_live: false,
            upstream_segment: Segment::new(),
            output_segment: None,
            all_keyframes: false,
            forwarded: 0,
            configured: false,
            log_name: LogName::new(),
        }
    }

    /// Pass timestamps through untouched instead of pulling each recording back
    /// onto a continuous timeline.
    pub fn with_is_live(mut self, is_live: bool) -> Self {
        self.is_live = is_live;
        self
    }

    pub fn is_live(&self) -> bool {
        self.is_live
    }

    /// Frames this element let through.
    pub fn forwarded(&self) -> u64 {
        self.forwarded
    }

    pub fn group(&self) -> &Arc<RecordGroup> {
        &self.group
    }

    /// Take the group's main slot, unless another element already has it.
    fn take_main_slot(&mut self) -> Result<(), PropError> {
        if self.claimed_main {
            return Ok(());
        }
        self.group.claim_main()?;
        self.claimed_main = true;
        Ok(())
    }

    fn drop_main_slot(&mut self) {
        if self.claimed_main {
            self.group.release_main();
            self.claimed_main = false;
        }
    }

    fn join_as_secondary(&mut self) {
        if self.configured && !self.main && self.secondary.is_none() {
            self.secondary = Some(self.group.add_secondary());
        }
    }

    fn leave_as_secondary(&mut self) {
        if let Some(secondary) = self.secondary.take() {
            self.group.remove_secondary(secondary);
        }
    }
}

impl Default for ToggleRecord {
    fn default() -> Self {
        Self::main(RecordGroup::new())
    }
}

/// A group outlives the graph that used it when a caller holds it by name, so a
/// rebuilt pipeline has to find the main slot free again.
impl Drop for ToggleRecord {
    fn drop(&mut self) {
        self.drop_main_slot();
        self.leave_as_secondary();
    }
}

impl AsyncElement for ToggleRecord {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "ToggleRecord",
            "Generic",
            "Starts and stops several streams together on the main stream's keyframes",
            crate::AARON_BOXER,
        )
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    /// Whatever the surrounding endpoints settle on flows through: the element
    /// decides when a frame passes, never what shape it has.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::IdentityAny
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if self.main {
            // The launch line may have set `group=` after `main=`, so the slot is
            // taken here as well as in `set_property`.
            self.take_main_slot().map_err(|_| {
                g2g_error!(
                    self,
                    "group `{}` already has a main stream: exactly one member may be main",
                    self.group_name
                );
                G2gError::CapsMismatch
            })?;
        }
        // Only compressed video carries delta frames. A raw or compressed-audio
        // stream can be cut anywhere, which is also why its frames never set
        // `keyframe`.
        self.all_keyframes = !matches!(absolute_caps, Caps::CompressedVideo { .. });
        self.configured = true;
        self.join_as_secondary();
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_domain_follows_input(&self) -> bool {
        true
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
                PipelinePacket::DataFrame(mut frame) => {
                    let Some(pts_ns) = frame.timing.pts() else {
                        g2g_error!(
                            self,
                            "frame without a timestamp cannot be placed in or out of a recording"
                        );
                        return Err(G2gError::CapsMismatch);
                    };
                    let keyframe = self.all_keyframes || frame.timing.keyframe;
                    if !self.main && !keyframe {
                        g2g_error!(
                            self,
                            "compressed secondary stream carries delta frames, which cannot be cut at a recording boundary"
                        );
                        return Err(G2gError::CapsMismatch);
                    }
                    let upstream = &self.upstream_segment;
                    let Some(running) =
                        RunningFrame::new(pts_ns, frame.timing.duration_ns, upstream)
                    else {
                        return Ok(());
                    };
                    let place = match self.secondary {
                        Some(secondary) => {
                            self.group
                                .secondary_frame(secondary, running, upstream)
                                .await
                        }
                        None => self
                            .group
                            .shared
                            .update(|state| state.main_frame(running, keyframe, upstream)),
                    };
                    let Some(place) = place else {
                        return Ok(());
                    };
                    if !self.is_live {
                        let Some(output_pts_ns) = place.pts_ns else {
                            return Ok(());
                        };
                        if self.output_segment != Some(place.segment) {
                            self.output_segment = Some(place.segment);
                            out.push(PipelinePacket::Segment(place.segment)).await?;
                        }
                        // The gaps are eaten, so both timestamps move by the
                        // same amount.
                        let shift =
                            |ns: u64| ns.saturating_add(output_pts_ns).saturating_sub(pts_ns);
                        frame.timing.pts_ns = output_pts_ns;
                        frame.timing.map_dts(shift);
                    }
                    self.forwarded += 1;
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                // The runner forwards the EOS sentinel; the group only needs to
                // know the main stream will not advance again, so a secondary
                // still parked stops waiting.
                PipelinePacket::Eos => {
                    if self.main {
                        self.group.shared.update(GroupState::main_ended);
                    }
                }
                PipelinePacket::Flush => {
                    self.group.shared.update(|state| match self.secondary {
                        Some(secondary) => {
                            state.flushes_of(secondary).flush(LinkedStream::Following);
                        }
                        None => state.main_flushed(),
                    });
                    self.upstream_segment = Segment::new();
                    self.output_segment = None;
                    out.push(PipelinePacket::Flush).await?;
                }
                PipelinePacket::Segment(segment) => {
                    if segment.rate != 1.0 {
                        g2g_error!(
                            self,
                            "a segment has rate {}, a recording takes only rate 1",
                            segment.rate
                        );
                        return Err(G2gError::CapsMismatch);
                    }
                    self.upstream_segment = segment;
                    // rewritten timestamps need a segment of their own, which goes out with the next frame
                    if self.is_live {
                        out.push(PipelinePacket::Segment(segment)).await?;
                    }
                }
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn properties(&self) -> &'static [PropertySpec] {
        TOGGLERECORD_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "record" => {
                self.group
                    .set_record(value.as_bool().ok_or(PropError::Type)?);
                Ok(())
            }
            "is-live" => {
                self.is_live = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "group" => {
                let name = value.as_str().ok_or(PropError::Type)?;
                if name == self.group_name {
                    return Ok(());
                }
                let held_main = self.claimed_main;
                self.drop_main_slot();
                self.leave_as_secondary();
                self.group = if name.is_empty() {
                    RecordGroup::new()
                } else {
                    RECORD_GROUPS.join(name, RecordGroup::new)
                };
                self.group_name = name.to_string();
                if held_main {
                    self.take_main_slot()?;
                }
                self.join_as_secondary();
                Ok(())
            }
            "main" => {
                self.main = value.as_bool().ok_or(PropError::Type)?;
                if self.main {
                    self.leave_as_secondary();
                    self.take_main_slot()?;
                } else {
                    self.drop_main_slot();
                    self.join_as_secondary();
                }
                Ok(())
            }
            "recording" => Err(PropError::ReadOnly),
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "record" => Some(PropValue::Bool(self.group.record())),
            "recording" => Some(PropValue::Bool(self.group.recording())),
            "is-live" => Some(PropValue::Bool(self.is_live)),
            "group" => Some(PropValue::Str(self.group_name.clone())),
            "main" => Some(PropValue::Bool(self.main)),
            _ => None,
        }
    }
}

impl LogSource for ToggleRecord {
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

/// `ToggleRecord`'s properties. `record`, `recording` and `is-live` are gst's;
/// `group` and `main` are what gst spells with request pads on one element.
static TOGGLERECORD_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "record",
        PropKind::Bool,
        "record, from the main stream's next keyframe; settable on any group member",
    )
    .with_default("false"),
    PropertySpec::new(
        "recording",
        PropKind::Bool,
        "whether the group is inside a recorded span",
    )
    .with_default("false")
    .read_only(),
    PropertySpec::new(
        "is-live",
        PropKind::Bool,
        "pass timestamps through instead of eating the not-recording gaps",
    )
    .with_default("false"),
    PropertySpec::new(
        "group",
        PropKind::Str,
        "name shared by the elements that start and stop together, empty for a group of its own",
    )
    .with_default(""),
    PropertySpec::new(
        "main",
        PropKind::Bool,
        "this stream's keyframes decide the recording; exactly one member per group",
    )
    .with_default("true"),
];

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use g2g_core::memory::{MemoryDomain, SystemSlice};
    use g2g_core::{Dim, Frame, FrameTiming, PushOutcome, Rate, RawVideoFormat};

    /// Long enough that a keyframe every 4th frame gives readable timestamps.
    const FRAME_NS: u64 = 40_000_000;

    /// A main stream whose keyframe flags the element has to honour.
    fn h264() -> Caps {
        Caps::CompressedVideo {
            codec: g2g_core::VideoCodec::H264,
            width: Dim::Fixed(2),
            height: Dim::Fixed(2),
            framerate: Rate::Fixed(25 << 16),
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
            alignment: g2g_core::BitstreamAlignment::Unspecified,
        }
    }

    fn raw_video() -> Caps {
        Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(2),
            height: Dim::Fixed(2),
            framerate: Rate::Fixed(25 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    fn frame(index: u64, keyframe: bool) -> PipelinePacket {
        let pts_ns = index * FRAME_NS;
        PipelinePacket::DataFrame(Frame::new(
            MemoryDomain::System(SystemSlice::from_boxed(Box::new([0u8; 16]))),
            FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                duration_ns: FRAME_NS,
                keyframe,
                ..FrameTiming::default()
            },
            index,
        ))
    }

    /// Collects the timestamp of every frame pushed into it.
    #[derive(Default)]
    struct Collect {
        pts: Vec<u64>,
    }

    impl OutputSink for Collect {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            if let PipelinePacket::DataFrame(frame) = packet {
                self.pts.push(frame.timing.pts_ns);
            }
            core::task::Poll::Ready(Ok(PushOutcome::Accepted))
        }
    }

    fn configured_as(mut element: ToggleRecord, caps: &Caps) -> ToggleRecord {
        element
            .configure_pipeline(caps)
            .expect("passthrough caps are accepted");
        element
    }

    /// A stream whose keyframe flags matter, which is what the state machine is
    /// about.
    fn configured(element: ToggleRecord) -> ToggleRecord {
        configured_as(element, &h264())
    }

    #[tokio::test]
    async fn the_main_stream_starts_recording_on_its_next_keyframe() {
        let group = RecordGroup::new();
        let mut main = configured(ToggleRecord::main(group.clone()));
        let mut out = Collect::default();

        // Not recording yet: the keyframe at 0 is dropped like everything else.
        main.process(frame(0, true), &mut out).await.unwrap();
        group.set_record(true);
        // Recording asked for at frame 1, but frames 1..3 are delta frames.
        for index in 1..4 {
            main.process(frame(index, false), &mut out).await.unwrap();
        }
        assert!(out.pts.is_empty(), "no keyframe yet, so nothing recorded");
        assert!(!group.recording());

        main.process(frame(4, true), &mut out).await.unwrap();
        assert!(group.recording(), "the keyframe opened the span");
        main.process(frame(5, false), &mut out).await.unwrap();

        // The gap before the recording is eaten, so the output starts at 0.
        assert_eq!(out.pts, vec![0, FRAME_NS]);
        assert_eq!(main.forwarded(), 2);
    }

    #[tokio::test]
    async fn the_main_stream_stops_just_before_its_next_keyframe() {
        let group = RecordGroup::new();
        let mut main = configured(ToggleRecord::main(group.clone()));
        let mut out = Collect::default();

        group.set_record(true);
        main.process(frame(0, true), &mut out).await.unwrap();
        main.process(frame(1, false), &mut out).await.unwrap();
        group.set_record(false);
        // Still recording: the span only closes at a keyframe.
        main.process(frame(2, false), &mut out).await.unwrap();
        main.process(frame(3, false), &mut out).await.unwrap();
        assert!(group.recording());
        main.process(frame(4, true), &mut out).await.unwrap();
        assert!(!group.recording(), "the keyframe closed the span");
        main.process(frame(5, false), &mut out).await.unwrap();

        assert_eq!(
            out.pts,
            vec![0, FRAME_NS, 2 * FRAME_NS, 3 * FRAME_NS],
            "frames 0..3 recorded, the keyframe at 4 and everything after dropped"
        );
    }

    #[tokio::test]
    async fn a_second_recording_lands_continuously_after_the_first() {
        let group = RecordGroup::new();
        let mut main = configured(ToggleRecord::main(group.clone()));
        let mut out = Collect::default();

        // Record frames 0..3, skip 4..7, record 8..9.
        group.set_record(true);
        for index in 0..4 {
            main.process(frame(index, index % 4 == 0), &mut out)
                .await
                .unwrap();
        }
        group.set_record(false);
        for index in 4..8 {
            main.process(frame(index, index % 4 == 0), &mut out)
                .await
                .unwrap();
        }
        group.set_record(true);
        for index in 8..10 {
            main.process(frame(index, index % 4 == 0), &mut out)
                .await
                .unwrap();
        }

        // Four recorded frames, then the second recording continues at the 5th
        // frame period rather than at its own input timestamp.
        let expected: Vec<u64> = (0..6).map(|i| i * FRAME_NS).collect();
        assert_eq!(out.pts, expected, "the eaten gap leaves no hole");
    }

    #[tokio::test]
    async fn is_live_leaves_the_timestamps_alone() {
        let group = RecordGroup::new();
        let mut main = configured(ToggleRecord::main(group.clone()).with_is_live(true));
        let mut out = Collect::default();

        group.set_record(false);
        for index in 0..4 {
            main.process(frame(index, index % 4 == 0), &mut out)
                .await
                .unwrap();
        }
        group.set_record(true);
        for index in 4..6 {
            main.process(frame(index, index % 4 == 0), &mut out)
                .await
                .unwrap();
        }

        assert_eq!(
            out.pts,
            vec![4 * FRAME_NS, 5 * FRAME_NS],
            "the recording keeps its own timestamps"
        );
    }

    #[tokio::test]
    async fn a_secondary_forwards_exactly_the_span_the_main_stream_decided() {
        let group = RecordGroup::new();
        let mut main = configured(ToggleRecord::main(group.clone()));
        let mut secondary = configured_as(ToggleRecord::secondary(group.clone()), &raw_video());
        let mut main_out = Collect::default();
        let mut secondary_out = Collect::default();

        // Drive the main stream far enough ahead that the secondary never parks:
        // it records frames 4..7 and stops at the keyframe at 8.
        group.set_record(true);
        for index in 0..4 {
            main.process(frame(index, false), &mut main_out)
                .await
                .unwrap();
        }
        main.process(frame(4, true), &mut main_out).await.unwrap();
        for index in 5..8 {
            main.process(frame(index, false), &mut main_out)
                .await
                .unwrap();
        }
        group.set_record(false);
        main.process(frame(8, true), &mut main_out).await.unwrap();
        main.process(frame(9, false), &mut main_out).await.unwrap();

        for index in 0..10 {
            secondary
                .process(frame(index, false), &mut secondary_out)
                .await
                .unwrap();
        }

        assert_eq!(
            main_out.pts,
            vec![0, FRAME_NS, 2 * FRAME_NS, 3 * FRAME_NS],
            "the main stream recorded its frames 4..7"
        );
        assert_eq!(
            secondary_out.pts, main_out.pts,
            "the secondary forwarded the same span on the same timeline"
        );
    }

    #[tokio::test]
    async fn a_secondary_parks_until_the_main_stream_passes_its_frame() {
        let group = RecordGroup::new();
        let mut main = configured(ToggleRecord::main(group.clone()));
        let mut secondary = configured_as(ToggleRecord::secondary(group.clone()), &raw_video());
        let mut main_out = Collect::default();
        let mut secondary_out = Collect::default();

        // The main stream has not produced anything, so the secondary's first
        // frame is undecidable and it must wait.
        assert!(group.shared.lock().main_position_ns.is_none());

        group.set_record(true);
        main.process(frame(0, true), &mut main_out).await.unwrap();
        assert!(
            group.shared.lock().main_position_ns >= Some(FRAME_NS),
            "the main stream covers frame 0"
        );

        secondary
            .process(frame(0, false), &mut secondary_out)
            .await
            .unwrap();
        assert_eq!(secondary_out.pts, vec![0]);
    }

    #[tokio::test]
    async fn a_secondary_stops_waiting_when_the_main_stream_ends() {
        let group = RecordGroup::new();
        let mut main = configured(ToggleRecord::main(group.clone()));
        let mut secondary = configured_as(ToggleRecord::secondary(group.clone()), &raw_video());
        let mut out = Collect::default();

        group.set_record(true);
        main.process(frame(0, true), &mut out).await.unwrap();
        main.process(PipelinePacket::Eos, &mut out).await.unwrap();

        // Frame 0 is inside the span the main stream recorded; frame 5 is past
        // where the main stream stopped, and would park forever if EOS did not
        // both release the wait and close the span.
        secondary.process(frame(0, false), &mut out).await.unwrap();
        secondary.process(frame(5, false), &mut out).await.unwrap();
        assert_eq!(
            out.pts,
            vec![0, 0],
            "the main stream's frame and the secondary's frame over the same span"
        );
    }

    #[tokio::test]
    async fn a_compressed_secondary_refuses_delta_frames() {
        let group = RecordGroup::new();
        let mut secondary = configured(ToggleRecord::secondary(group));
        let mut out = Collect::default();
        assert!(
            secondary.process(frame(0, false), &mut out).await.is_err(),
            "a compressed secondary cannot be cut at a delta frame"
        );
    }

    #[tokio::test]
    async fn a_raw_main_stream_records_from_its_first_frame() {
        // Raw frames set no keyframe flag, so the element has to read "every
        // frame is a cut point" off the caps or a raw pipeline never records.
        let group = RecordGroup::new();
        let mut main = configured_as(ToggleRecord::main(group.clone()), &raw_video());
        let mut out = Collect::default();

        group.set_record(true);
        main.process(frame(0, false), &mut out).await.unwrap();
        main.process(frame(1, false), &mut out).await.unwrap();
        assert_eq!(out.pts, vec![0, FRAME_NS]);

        group.set_record(false);
        main.process(frame(2, false), &mut out).await.unwrap();
        assert_eq!(
            out.pts,
            vec![0, FRAME_NS],
            "the stop lands on the next frame too"
        );
    }

    #[tokio::test]
    async fn a_group_takes_one_main_stream() {
        let group = RecordGroup::new();
        let mut first = ToggleRecord::main(group.clone());
        let mut second = ToggleRecord::main(group);
        assert!(first.configure_pipeline(&raw_video()).is_ok());
        assert!(
            second.configure_pipeline(&raw_video()).is_err(),
            "the second main stream has nothing to decide against"
        );
    }

    #[tokio::test]
    async fn the_group_name_joins_two_elements() {
        let mut first = ToggleRecord::new();
        let mut second = ToggleRecord::new();
        first
            .set_property("group", PropValue::Str("take".into()))
            .unwrap();
        second.set_property("main", PropValue::Bool(false)).unwrap();
        second
            .set_property("group", PropValue::Str("take".into()))
            .unwrap();

        // `record` is the group's, so setting it on the secondary reaches the main.
        second
            .set_property("record", PropValue::Bool(true))
            .unwrap();
        assert_eq!(
            first.get_property("record"),
            Some(PropValue::Bool(true)),
            "both elements read the same flag"
        );
        assert!(Arc::ptr_eq(first.group(), second.group()));
    }

    #[tokio::test]
    async fn recording_reads_back_and_refuses_a_write() {
        let group = RecordGroup::new();
        let mut main = configured(ToggleRecord::main(group.clone()));
        let mut out = Collect::default();
        assert_eq!(main.get_property("recording"), Some(PropValue::Bool(false)));
        group.set_record(true);
        assert_eq!(
            main.get_property("recording"),
            Some(PropValue::Bool(false)),
            "asking to record is not yet recording"
        );
        main.process(frame(0, true), &mut out).await.unwrap();
        assert_eq!(main.get_property("recording"), Some(PropValue::Bool(true)));
        assert_eq!(
            main.set_property("recording", PropValue::Bool(false)),
            Err(PropError::ReadOnly)
        );
    }
}
