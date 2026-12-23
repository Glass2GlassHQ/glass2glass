// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;

use g2g_core::log::{short_type_name, Target};
use g2g_core::{
    g2g_error, g2g_warn, AsyncElement, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata,
    Frame, G2gError, LatencyReport, OutputSink, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, VideoCodec,
};

const DEFAULT_MINIMUM_DURATION_NS: u64 = 1_000_000_000;

static GOPBUFFER_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "minimum-duration",
        PropKind::Uint,
        "nanoseconds of video to hold: the oldest GOP is sent once the ones after it last this long",
    )
    .with_default("1000000000"),
    PropertySpec::new(
        "max-size-time",
        PropKind::Uint,
        "nanoseconds of video after which the oldest GOP is sent whatever is left (0 = no limit)",
    )
    .with_default("0"),
];

#[derive(Debug)]
struct Gop {
    start_ns: u64,
    last_frame_ns: u64,
    end_ns: u64,
    // the frames, and the events that came between them
    packets: Vec<PipelinePacket>,
}

/// # Example
///
/// ```no_run
/// use g2g_core::{AsyncElement, PropValue};
/// use g2g_plugins::gopbuffer::GopBuffer;
///
/// // gst-launch equivalent: gopbuffer minimum-duration=10000000000
/// let mut buffer = GopBuffer::new();
/// buffer
///     .set_property("minimum-duration", PropValue::Uint(10_000_000_000))
///     .unwrap();
/// ```
#[derive(Debug)]
pub struct GopBuffer {
    minimum_duration_ns: u64,
    max_size_time_ns: u64,
    // oldest first
    gops: VecDeque<Gop>,
}

impl Default for GopBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl GopBuffer {
    pub fn new() -> Self {
        Self {
            minimum_duration_ns: DEFAULT_MINIMUM_DURATION_NS,
            max_size_time_ns: 0,
            gops: VecDeque::new(),
        }
    }

    fn store(&mut self, frame: Frame) -> Result<(), G2gError> {
        // a reordered picture's pts can lie before the keyframe it depends on
        let Some(at_ns) = frame.timing.dts().or(frame.timing.pts()) else {
            g2g_error!(
                Target::category(short_type_name::<Self>()),
                "needs a timestamp on every frame"
            );
            return Err(G2gError::CapsMismatch);
        };
        let end_ns = at_ns.saturating_add(frame.timing.duration_ns);
        if frame.timing.keyframe {
            if let Some(previous) = self.gops.back_mut() {
                // a new segment can start anywhere, so the time up to it is no video
                let follows_a_segment = previous
                    .packets
                    .iter()
                    .rev()
                    .take_while(|packet| !matches!(packet, PipelinePacket::DataFrame(_)))
                    .any(|packet| matches!(packet, PipelinePacket::Segment(_)));
                if !follows_a_segment {
                    previous.end_ns = previous.end_ns.max(at_ns);
                }
            }
            self.gops.push_back(Gop {
                start_ns: at_ns,
                last_frame_ns: at_ns,
                end_ns,
                packets: Vec::from([PipelinePacket::DataFrame(frame)]),
            });
            return Ok(());
        }
        // no decoder can start on the frames ahead of the first keyframe
        if let Some(gop) = self.gops.back_mut() {
            gop.end_ns = gop.end_ns.max(end_ns);
            gop.last_frame_ns = at_ns;
            gop.packets.push(PipelinePacket::DataFrame(frame));
        }
        Ok(())
    }

    fn oldest_is_due(&self) -> bool {
        let Some(oldest) = self.gops.front() else {
            return false;
        };
        // timestamps can jump back between GOPs, so each GOP counts for its own length
        let rest_ns = self.gops.iter().skip(1).fold(0u64, |total, gop| {
            total.saturating_add(gop.end_ns.saturating_sub(gop.start_ns))
        });
        let rest_is_long_enough = self.gops.len() > 1 && rest_ns >= self.minimum_duration_ns;
        let held_ns = oldest
            .end_ns
            .saturating_sub(oldest.last_frame_ns)
            .saturating_add(rest_ns);
        let over_the_limit = self.max_size_time_ns > 0 && held_ns > self.max_size_time_ns;
        if over_the_limit && !rest_is_long_enough {
            g2g_warn!(
                Target::category(short_type_name::<Self>()),
                "held {held_ns} ns, over max-size-time"
            );
        }
        rest_is_long_enough || over_the_limit
    }

    async fn send_oldest(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        for packet in self
            .gops
            .pop_front()
            .into_iter()
            .flat_map(|gop| gop.packets)
        {
            out.push(packet).await?;
        }
        Ok(())
    }
}

fn is_buffered(caps: &Caps) -> bool {
    matches!(
        caps,
        Caps::CompressedVideo {
            codec: VideoCodec::H264
                | VideoCodec::H265
                | VideoCodec::H266
                | VideoCodec::Vp8
                | VideoCodec::Vp9
                | VideoCodec::Av1,
            ..
        }
    )
}

impl AsyncElement for GopBuffer {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "GopBuffer",
            "Video",
            "Holds a minimum duration of video, cut at keyframes",
            crate::AARON_BOXER,
        )
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        is_buffered(upstream_caps)
            .then(|| upstream_caps.clone())
            .ok_or(G2gError::CapsMismatch)
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::IdentityAny
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if !is_buffered(absolute_caps) {
            g2g_error!(
                Target::category(short_type_name::<Self>()),
                "cannot hold {}",
                absolute_caps.to_gst_string()
            );
            return Err(G2gError::CapsMismatch);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_domain_follows_input(&self) -> bool {
        true
    }

    fn latency(&self) -> LatencyReport {
        let limit_ns = (self.max_size_time_ns > 0).then_some(self.max_size_time_ns);
        LatencyReport {
            live: false,
            min_ns: limit_ns.unwrap_or(self.minimum_duration_ns),
            max_ns: limit_ns,
        }
    }

    fn properties(&self) -> &'static [PropertySpec] {
        GOPBUFFER_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        let field = match name {
            "minimum-duration" => &mut self.minimum_duration_ns,
            "max-size-time" => &mut self.max_size_time_ns,
            _ => return Err(PropError::Unknown),
        };
        *field = value.as_uint().ok_or(PropError::Type)?;
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "minimum-duration" => Some(PropValue::Uint(self.minimum_duration_ns)),
            "max-size-time" => Some(PropValue::Uint(self.max_size_time_ns)),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    self.store(frame)?;
                    while self.oldest_is_due() {
                        self.send_oldest(out).await?;
                    }
                }
                PipelinePacket::Flush => {
                    self.gops.clear();
                    out.push(PipelinePacket::Flush).await?;
                }
                // the runner sends the Eos itself
                PipelinePacket::Eos => {
                    while !self.gops.is_empty() {
                        self.send_oldest(out).await?;
                    }
                }
                event => match self.gops.back_mut() {
                    Some(gop) => gop.packets.push(event),
                    None => {
                        out.push(event).await?;
                    }
                },
            }
            Ok(())
        })
    }
}
