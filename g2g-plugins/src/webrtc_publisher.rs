// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use core::time::Duration;

use alloc::sync::Arc;

use tokio::sync::{mpsc, oneshot};

use g2g_core::{Caps, ConfigureOutcome, G2gError, PipelinePacket, Reconfigure};

use crate::mux::FirstSegmentTimeline;
use crate::webrtc_codec::{frame_capture_time, Track, WebRtcVideoCodec};
use crate::webrtcsink::{MediaUnit, DEFAULT_QUEUE_DEPTH};

const LEAVE_TIMEOUT: Duration = Duration::from_secs(2);

/// One track that a sink hands unit by unit to a session task.
#[derive(Debug)]
pub(crate) struct TrackPublisher {
    pub(crate) track: Track,
    pub(crate) configured: bool,
    pub(crate) units: Option<mpsc::Sender<MediaUnit>>,
    left: Option<oneshot::Receiver<()>>,
    pub(crate) keyframe_requested: Arc<AtomicBool>,
    pub(crate) bitrate_estimate: Arc<AtomicU64>,
    last_bitrate_sent: u64,
    pub(crate) frames_sent: u64,
    timeline: FirstSegmentTimeline,
}

impl Default for TrackPublisher {
    fn default() -> Self {
        Self {
            track: Track::Video(WebRtcVideoCodec::default()),
            configured: false,
            units: None,
            left: None,
            keyframe_requested: Arc::default(),
            bitrate_estimate: Arc::default(),
            last_bitrate_sent: 0,
            frames_sent: 0,
            timeline: FirstSegmentTimeline::default(),
        }
    }
}

impl TrackPublisher {
    pub(crate) fn configure(&mut self, caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.track = Track::from_caps(caps).ok_or(G2gError::CapsMismatch)?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    pub(crate) fn needs_session(&self, packet: &PipelinePacket) -> Result<bool, G2gError> {
        if !self.configured {
            return Err(G2gError::NotConfigured);
        }
        Ok(self.units.is_none() && matches!(packet, PipelinePacket::DataFrame(_)))
    }

    /// The session task's end: it reads units until the channel closes, and
    /// answers once it has left the session.
    pub(crate) fn open_session(&mut self) -> (mpsc::Receiver<MediaUnit>, oneshot::Sender<()>) {
        let (units, received_units) = mpsc::channel(DEFAULT_QUEUE_DEPTH);
        let (leaving, left) = oneshot::channel();
        self.units = Some(units);
        self.left = Some(left);
        (received_units, leaving)
    }

    pub(crate) async fn send(
        &mut self,
        mut packet: PipelinePacket,
        element: &'static str,
    ) -> Result<(), G2gError> {
        self.timeline.follow(&mut packet);
        match packet {
            PipelinePacket::DataFrame(frame) => {
                let unit = MediaUnit {
                    pts_ns: frame.timing.pts_ns,
                    capture_time: frame_capture_time(&frame),
                    data: frame.domain.require_system_slice(element)?.to_vec(),
                };
                let units = self.units.as_ref().ok_or(G2gError::NotConfigured)?;
                // a closed channel means the session ended
                units.send(unit).await.map_err(|_| G2gError::Shutdown)?;
                self.frames_sent += 1;
            }
            // closing the unit channel makes the task flush, leave and signal
            PipelinePacket::Eos => {
                self.units = None;
                if let Some(left) = self.left.take() {
                    let _ = tokio::time::timeout(LEAVE_TIMEOUT, left).await;
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn take_reconfigure(&mut self) -> Option<Reconfigure> {
        self.keyframe_requested
            .swap(false, Ordering::Relaxed)
            .then_some(Reconfigure::ForceKeyframe)
    }

    pub(crate) fn take_bitrate(&mut self) -> Option<u32> {
        let current = self.bitrate_estimate.load(Ordering::Relaxed);
        if current == 0 || current == self.last_bitrate_sent {
            return None;
        }
        self.last_bitrate_sent = current;
        Some(current.min(u32::MAX as u64) as u32)
    }
}
