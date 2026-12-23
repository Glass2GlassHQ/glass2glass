// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::{
    Caps, Colorimetry, Dim, FrameTiming, G2gError, Interlace, OutputSink, PipelinePacket,
    PixelAspect, Rate, RawVideoFormat, Segment,
};

// cues carry their own timestamps, so this only labels the caps
const DEFAULT_FRAMERATE_Q16: u32 = 25 << 16;

type CanvasSize = (u32, u32);

fn canvas_caps((width, height): CanvasSize, framerate_q16: u32) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        framerate: Rate::Fixed(framerate_q16),
        interlace: Interlace::Any,
        colorimetry: Colorimetry::UNKNOWN,
        pixel_aspect: PixelAspect::Any,
    }
}

pub(crate) fn default_canvas_caps(size: CanvasSize) -> Caps {
    canvas_caps(size, DEFAULT_FRAMERATE_Q16)
}

pub(crate) fn empty_canvas((width, height): CanvasSize) -> Vec<u8> {
    vec![0u8; width as usize * height as usize * 4]
}

#[derive(Debug)]
pub(crate) struct SubtitleCanvases {
    pub(crate) framerate_q16: u32,
    pub(crate) emitted: u64,
    primed: bool,
    last_caps: Option<Caps>,
}

impl Default for SubtitleCanvases {
    fn default() -> Self {
        Self {
            framerate_q16: DEFAULT_FRAMERATE_Q16,
            emitted: 0,
            primed: false,
            last_caps: None,
        }
    }
}

impl SubtitleCanvases {
    pub(crate) fn caps(&self, size: CanvasSize) -> Caps {
        canvas_caps(size, self.framerate_q16)
    }

    pub(crate) fn reset_timeline(&mut self) {
        self.primed = false;
    }

    pub(crate) async fn send(
        &mut self,
        pixels: Vec<u8>,
        timing: FrameTiming,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let frame = Frame::from_system_bytes(pixels, timing, self.emitted);
        self.emitted += 1;
        out.push(PipelinePacket::DataFrame(frame)).await?;
        Ok(())
    }

    pub(crate) async fn send_empty(
        &mut self,
        size: CanvasSize,
        pts_ns: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let timing = FrameTiming {
            pts_ns,
            dts_ns: pts_ns,
            ..FrameTiming::default()
        };
        self.send(empty_canvas(size), timing, out).await
    }

    pub(crate) async fn prime(
        &mut self,
        size: CanvasSize,
        pts_ns: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        if self.primed {
            return Ok(());
        }
        self.primed = true;
        // compositors wait for a frame on every input, and the first cue can be minutes into a film
        self.send_empty(size, pts_ns, out).await
    }

    pub(crate) async fn start_segment(
        &mut self,
        segment: Segment,
        size: CanvasSize,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        out.push(PipelinePacket::Segment(segment)).await?;
        // the size is not known ahead of the first canvas
        if self.emitted > 0 {
            self.prime(size, segment.start, out).await?;
        }
        Ok(())
    }

    pub(crate) async fn announce_caps(
        &mut self,
        size: CanvasSize,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let caps = self.caps(size);
        self.last_caps = Some(caps.clone());
        out.push(PipelinePacket::CapsChanged(caps)).await?;
        Ok(())
    }

    pub(crate) async fn receive_caps(
        &mut self,
        caps: &Caps,
        size: CanvasSize,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        // The runner feeds back our own solved output caps.
        if self.last_caps.as_ref() == Some(caps) {
            return Ok(());
        }
        self.announce_caps(size, out).await
    }
}
