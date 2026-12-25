// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use g2g_core::clock::MonotonicClock;
use g2g_core::element::{PresentationStats, QosMessage};
use g2g_core::frame::{Frame, FrameTiming};
use g2g_core::memory::{DomainSet, MemoryDomainKind, SystemSlice};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, ClockCandidate, ClockPriority, ClockSync, ConfigureOutcome,
    ElementMetadata, G2gError, MemoryDomain, OutputSink, Pace, PadTemplate, PadTemplates,
    PipelinePacket, PresentationPacer, PropError, PropValue, PropertySpec, Rate, PACING_PROPERTIES,
};
use g2g_plugins::clock::wait_to_present;
use g2g_plugins::glnv12::{accepted_caps, convert_for_display, DisplayFrame};

use crate::picture_filters::video_size_of;
use crate::run_reports::RunReports;
use crate::{Event, Shared};

pub(crate) const PLAYER_VIDEO_SINK: &str = "playervideosink";

pub(crate) const SYSTEM_FRAMES: DomainSet = DomainSet::only(MemoryDomainKind::System);
#[cfg(feature = "vulkan-video")]
pub(crate) const GPU_OR_SYSTEM_FRAMES: DomainSet =
    DomainSet::only(MemoryDomainKind::WgpuTexture).with(MemoryDomainKind::System);
#[cfg(all(target_os = "linux", feature = "vulkan-video"))]
pub(crate) const GL_SHARED_OR_SYSTEM_FRAMES: DomainSet =
    DomainSet::only(MemoryDomainKind::VulkanTexture).with(MemoryDomainKind::System);

pub(crate) const PLAYER_VIDEO_SINK_METADATA: ElementMetadata = ElementMetadata::new(
    "Player video sink",
    "Sink/Video",
    "Holds each frame until it is due, then hands it to the g2g-player render contexts",
    "Aaron Boxer <boxerab@protonmail.com>",
);

#[derive(Debug)]
pub(crate) struct DueFrame {
    pub(crate) caps: Caps,
    pub(crate) frame: Frame,
}

// a host that redraws at the frame rate gets two frames between some redraws
const MAX_WAITING_FRAMES: usize = 2;

type UpdateCallback = Arc<dyn Fn() + Send + Sync>;

#[derive(Default)]
pub(crate) struct DueFrames {
    waiting: Mutex<VecDeque<DueFrame>>,
    redraw_requested: AtomicBool,
    update: Mutex<Option<UpdateCallback>>,
}

impl std::fmt::Debug for DueFrames {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DueFrames").finish_non_exhaustive()
    }
}

impl DueFrames {
    fn notify_host(&self) {
        let update = self.update.lock().expect("update callback lock").clone();
        if let Some(update) = update {
            update();
        }
    }

    // true when it drops a frame the host never rendered
    fn put(&self, frame: DueFrame) -> bool {
        let mut waiting = self.waiting.lock().expect("due frames lock");
        let is_full = waiting.len() == MAX_WAITING_FRAMES;
        if is_full {
            waiting.pop_front();
        }
        waiting.push_back(frame);
        drop(waiting);
        self.notify_host();
        is_full
    }

    pub(crate) fn clear(&self) {
        self.waiting.lock().expect("due frames lock").clear();
    }

    pub(crate) fn request_redraw(&self) {
        self.redraw_requested.store(true, Ordering::SeqCst);
        self.notify_host();
    }

    pub(crate) fn take_for_render(&self) -> Option<DueFrame> {
        self.redraw_requested.store(false, Ordering::SeqCst);
        let mut waiting = self.waiting.lock().expect("due frames lock");
        let next = waiting.pop_front();
        let has_more = !waiting.is_empty();
        drop(waiting);
        if has_more {
            self.notify_host();
        }
        next
    }

    pub(crate) fn wants_redraw(&self) -> bool {
        self.redraw_requested.load(Ordering::SeqCst)
            || !self.waiting.lock().expect("due frames lock").is_empty()
    }

    pub(crate) fn set_update_callback(&self, update: Option<UpdateCallback>) {
        *self.update.lock().expect("update callback lock") = update;
    }
}

#[derive(Debug)]
pub(crate) struct PlayerVideoSink {
    reports: Arc<RunReports>,
    input_domains: DomainSet,
    caps: Option<Caps>,
    presented: u64,
    pacer: PresentationPacer,
    awaiting_frame_after_flush: bool,
    caps_reported: bool,
    dropped_unrendered: Arc<AtomicU64>,
    delayed: u64,
    recent_pts_ns: VecDeque<u64>,
}

// mpv's estimated-vf-fps averages the last 10 frame durations
const ESTIMATED_FPS_FRAME_DURATIONS: usize = 10;

impl PlayerVideoSink {
    pub(crate) fn new(reports: Arc<RunReports>, input_domains: DomainSet) -> Self {
        Self {
            reports,
            input_domains,
            caps: None,
            presented: 0,
            pacer: PresentationPacer::for_video_sink(),
            awaiting_frame_after_flush: false,
            caps_reported: false,
            dropped_unrendered: Arc::default(),
            delayed: 0,
            recent_pts_ns: VecDeque::new(),
        }
    }

    fn estimate_fps(&mut self, pts_ns: u64) {
        let follows = self.recent_pts_ns.back().is_none_or(|&last| pts_ns > last);
        if pts_ns == FrameTiming::PTS_NONE || !follows {
            return;
        }
        if self.recent_pts_ns.len() > ESTIMATED_FPS_FRAME_DURATIONS {
            self.recent_pts_ns.pop_front();
        }
        self.recent_pts_ns.push_back(pts_ns);
        let (Some(&first), Some(&last)) = (self.recent_pts_ns.front(), self.recent_pts_ns.back())
        else {
            return;
        };
        let durations = self.recent_pts_ns.len() - 1;
        if durations == 0 {
            return;
        }
        let nanoseconds_per_second = 1e9;
        let fps = durations as f64 * nanoseconds_per_second / (last - first) as f64;
        self.reports
            .send(move |shared| shared.set_estimated_vf_fps(Some(fps)));
    }

    fn report_drops(&self) {
        let dropped = self.pacer.late_dropped() + self.dropped_unrendered.load(Ordering::SeqCst);
        self.reports
            .send(move |shared| shared.set_frame_drop_count(dropped));
    }

    fn adopt_caps(&mut self, caps: Caps) {
        if self.caps.as_ref() != Some(&caps) {
            self.caps = Some(caps);
            self.caps_reported = false;
        }
    }
}

impl PadTemplates for PlayerVideoSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink(accepted_caps())])
    }
}

impl AsyncElement for PlayerVideoSink {
    fn latency(&self) -> g2g_core::LatencyReport {
        self.pacer.latency()
    }

    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        PLAYER_VIDEO_SINK_METADATA
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(accepted_caps())
    }

    fn input_domains(&self) -> DomainSet {
        self.input_domains
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.pacer.adopt_framerate(absolute_caps);
        self.adopt_caps(absolute_caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn provide_clock(&self) -> Option<ClockCandidate> {
        Some(ClockCandidate::new(
            ClockPriority::Provider,
            Arc::new(MonotonicClock),
        ))
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.pacer.set_clock_sync(sync);
    }

    fn take_qos(&mut self) -> Option<QosMessage> {
        self.pacer.take_qos()
    }

    fn presentation_stats(&self) -> Option<PresentationStats> {
        Some(PresentationStats {
            presented: self.presented,
            dropped: 0,
            late_dropped: self.pacer.late_dropped(),
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        PACING_PROPERTIES
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        self.pacer
            .set_property(name, &value)
            .unwrap_or(Err(PropError::Unknown))
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        self.pacer.get_property(name)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if let PipelinePacket::CapsChanged(caps) = &packet {
                self.pacer.adopt_framerate(caps);
            }
            match packet {
                PipelinePacket::DataFrame(mut frame) => {
                    self.estimate_fps(frame.timing.pts_ns);
                    let caps = self.caps.as_ref().ok_or(G2gError::NotConfigured)?;
                    // demuxers replace the placeholder caps negotiation fixed before their first frame
                    if !self.caps_reported {
                        let framerate_q16 = match caps.framerate() {
                            Rate::Fixed(framerate_q16) if framerate_q16 > 0 => Some(framerate_q16),
                            _ => None,
                        };
                        let size = video_size_of(caps);
                        self.reports.send(move |shared| {
                            shared.set_framerate_q16(framerate_q16);
                            shared.set_video_out_params(size);
                            shared.events.push(Event::VideoReconfig);
                        });
                        self.caps_reported = true;
                    }
                    let paced = self.pacer.judge(&frame.timing, self.presented);
                    if paced == Pace::Drop {
                        self.report_drops();
                        return Ok(());
                    }
                    // the pacer answers Now with a deadline only once that deadline has passed
                    if paced == Pace::Now && self.pacer.last_deadline_ns().is_some() {
                        self.delayed += 1;
                        let delayed = self.delayed;
                        self.reports
                            .send(move |shared| shared.set_delayed_frame_count(delayed));
                    }
                    let converting = Instant::now();
                    let caps = match &frame.domain {
                        MemoryDomain::WgpuTexture(_) | MemoryDomain::VulkanTexture(_) => {
                            caps.clone()
                        }
                        domain => {
                            // the render contexts run on the host's UI thread, so they only upload
                            let bytes = domain.require_system_slice(PLAYER_VIDEO_SINK)?;
                            let DisplayFrame { caps, converted } =
                                convert_for_display(caps, bytes)?;
                            if let Some(converted) = converted {
                                frame.domain =
                                    MemoryDomain::System(SystemSlice::from_boxed(converted));
                            }
                            caps
                        }
                    };
                    // a 4K conversion takes tens of milliseconds, which run before the deadline instead of after it
                    let converted_ns = converting.elapsed().as_nanos() as u64;
                    let paced = match paced {
                        Pace::Wait(ns) => Pace::Wait(ns.saturating_sub(converted_ns)),
                        other => other,
                    };
                    wait_to_present(paced).await;
                    self.presented += 1;
                    let late_dropped = self.pacer.late_dropped();
                    let dropped_unrendered = self.dropped_unrendered.clone();
                    self.reports.send(move |shared| {
                        if shared.frames.put(DueFrame { caps, frame }) {
                            let unrendered = dropped_unrendered.fetch_add(1, Ordering::SeqCst) + 1;
                            shared.set_frame_drop_count(late_dropped + unrendered);
                        }
                    });
                    if self.awaiting_frame_after_flush {
                        let landed = self.reports.active().is_none_or(Shared::latest_seek_landed);
                        self.awaiting_frame_after_flush = !landed;
                    }
                }
                PipelinePacket::CapsChanged(caps) => self.adopt_caps(caps),
                PipelinePacket::Segment(segment) => self.pacer.set_segment(segment),
                PipelinePacket::Flush => {
                    self.pacer.flush();
                    self.recent_pts_ns.clear();
                    self.reports.send(|shared| shared.frames.clear());
                    if self.reports.active().is_some_and(Shared::take_seek_flush) {
                        self.awaiting_frame_after_flush = true;
                    }
                }
                _ => {}
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use std::task::{Context, Poll};

    use g2g_core::runtime::block_on;
    use g2g_core::PushOutcome;

    use super::*;

    struct NoOutput;

    impl OutputSink for NoOutput {
        fn poll_push(
            &mut self,
            _: &mut Context<'_>,
            _: &mut Option<PipelinePacket>,
        ) -> Poll<Result<PushOutcome, G2gError>> {
            unreachable!("a sink has no output")
        }
    }

    fn frame(sequence: u64) -> DueFrame {
        let domain = MemoryDomain::System(SystemSlice::from_boxed(Box::default()));
        DueFrame {
            caps: accepted_caps().alternatives()[0].clone(),
            frame: Frame::new(domain, FrameTiming::default(), sequence),
        }
    }

    fn taken(frames: &DueFrames) -> Option<u64> {
        frames.take_for_render().map(|due| due.frame.sequence)
    }

    #[test]
    fn two_frames_between_redraws_are_both_drawn() {
        let frames = DueFrames::default();
        let updates = Arc::new(AtomicU64::new(0));
        let counted = updates.clone();
        frames.set_update_callback(Some(Arc::new(move || {
            counted.fetch_add(1, Ordering::SeqCst);
        })));
        assert!(!frames.put(frame(0)));
        assert!(!frames.put(frame(1)));
        assert_eq!(updates.load(Ordering::SeqCst), 2);
        assert_eq!(taken(&frames), Some(0));
        // paused hosts get no later frame to call them back for the second one
        assert_eq!(updates.load(Ordering::SeqCst), 3);
        assert!(frames.wants_redraw());
        assert_eq!(taken(&frames), Some(1));
        assert_eq!(updates.load(Ordering::SeqCst), 3);
        assert!(!frames.wants_redraw());
    }

    #[test]
    fn a_host_that_falls_behind_loses_the_oldest_frame() {
        let frames = DueFrames::default();
        assert_eq!(
            [0, 1, 2].map(|n| frames.put(frame(n))),
            [false, false, true]
        );
        assert_eq!([(); 3].map(|()| taken(&frames)), [Some(1), Some(2), None]);
    }

    #[test]
    fn a_flush_drops_the_waiting_frames() {
        let shared = Arc::new(Shared::default());
        let reports = RunReports::held(shared.clone());
        reports.activate();
        let mut sink = PlayerVideoSink::new(reports, SYSTEM_FRAMES);
        shared.frames.put(frame(0));
        block_on(sink.process(PipelinePacket::Flush, &mut NoOutput)).unwrap();
        assert_eq!(taken(&shared.frames), None);
    }
}
