// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

use g2g_core::segment::Segment;
use g2g_core::{
    AsyncElement, Caps, ConfigureOutcome, ElementMetadata, Frame, G2gError, OutputSink,
    PipelinePacket,
};
use g2g_plugins::pcmclip::clip_pcm_frame;

#[derive(Debug)]
pub(crate) struct AudioDelay {
    delay_ns: Arc<AtomicI64>,
    caps: Option<Caps>,
    segment: Option<Segment>,
    // a negative delay skips the start of the sound
    skips_start: bool,
}

fn delayed(segment: Segment, delay_ns: i64) -> Segment {
    if let Ok(later_ns) = u64::try_from(delay_ns) {
        return Segment {
            base: segment.base.saturating_add(later_ns),
            ..segment
        };
    }
    let skipped_ns = (delay_ns.unsigned_abs() as f64 * segment.rate.abs()) as u64;
    let start = segment.start.saturating_add(skipped_ns);
    Segment {
        start,
        time: segment
            .time
            .saturating_add(i64::try_from(skipped_ns).unwrap_or(i64::MAX)),
        position: segment.position.max(start),
        ..segment
    }
}

impl AudioDelay {
    pub(crate) fn new(delay_ns: Arc<AtomicI64>) -> Self {
        Self {
            delay_ns,
            caps: None,
            segment: None,
            skips_start: false,
        }
    }

    fn delay(&mut self, segment: Segment) -> Segment {
        let delay_ns = self.delay_ns.load(Ordering::SeqCst);
        let segment = delayed(segment, delay_ns);
        self.skips_start = delay_ns < 0;
        self.segment = Some(segment);
        segment
    }

    fn clip(&self, frame: Frame) -> Result<Option<Frame>, G2gError> {
        let Some(segment) = self.segment.as_ref().filter(|_| self.skips_start) else {
            return Ok(Some(frame));
        };
        if frame.timing.pts().is_none_or(|pts| pts >= segment.start) {
            return Ok(Some(frame));
        }
        let Some(Caps::Audio {
            format,
            channels,
            sample_rate,
            ..
        }) = &self.caps
        else {
            return Err(G2gError::NotConfigured);
        };
        let sample_bytes = format.bytes_per_sample().ok_or(G2gError::CapsMismatch)?;
        let clipped = clip_pcm_frame(
            &frame,
            segment,
            sample_bytes * usize::from(*channels),
            *sample_rate,
        )?;
        Ok(clipped.map(|mut clipped| {
            // gst's audio clipping stamps the first kept sample at the segment start too
            clipped.timing.pts_ns = segment.start;
            clipped
        }))
    }
}

impl AsyncElement for AudioDelay {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Player audio delay",
            "Filter/Effect/Audio",
            "Plays the sound earlier or later than the picture",
            "Aaron Boxer <boxerab@protonmail.com>",
        )
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.caps = Some(absolute_caps.clone());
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
            let packet = match packet {
                PipelinePacket::Segment(segment) => PipelinePacket::Segment(self.delay(segment)),
                PipelinePacket::DataFrame(frame) => {
                    let is_delayed = self.delay_ns.load(Ordering::SeqCst) != 0;
                    if is_delayed && self.segment.is_none() {
                        let segment = self.delay(Segment::new());
                        out.push(PipelinePacket::Segment(segment)).await?;
                    }
                    let Some(frame) = self.clip(frame)? else {
                        return Ok(());
                    };
                    PipelinePacket::DataFrame(frame)
                }
                PipelinePacket::CapsChanged(caps) => {
                    self.caps = Some(caps.clone());
                    PipelinePacket::CapsChanged(caps)
                }
                other => other,
            };
            out.push(packet).await?;
            Ok(())
        })
    }
}
