// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{LogLevel, Target};
use g2g_core::runtime::SeekController;
use g2g_core::time::ticks_to_ns;
use g2g_core::{g2g_warn, Caps, FrameTiming, G2gError, OutputSink, PipelinePacket};

use crate::audioframe::{FrameLocator, Located, SyncFrameHeader};
use crate::capsmismatch::caps_mismatch;
use crate::compressed_audio_passthrough::{push_admitted, OVERLAP_PREROLL_FRAMES};
use crate::demuxseek::DemuxSeek;
use crate::frame_clock::FrameClock;

pub(crate) trait AudioFrameHeader: SyncFrameHeader {
    // false when each frame decodes behind the one before it
    const DECODES_FROM_KEYFRAME: bool = false;

    // `frame` is the whole frame the header opens, and the error text is the reason the stream is refused
    fn caps(&self, frame: &[u8]) -> Result<Caps, &'static str>;
    fn sample_rate(&self) -> u32;
    // per channel, 0 for a frame that has metadata and no audio
    fn samples(&self) -> u64;
    // the number of the frame's first sample, in a format that numbers them
    fn first_sample(&self) -> Option<u64> {
        None
    }

    fn is_keyframe(&self) -> bool {
        true
    }
}

// splits a byte stream of self-syncing audio frames into one frame per buffer, for the parser elements
#[derive(Debug)]
pub(crate) struct SyncFrameParser<H> {
    // unconsumed input bytes, starting at stream offset `buf_offset`
    buf: Vec<u8>,
    buf_offset: u64,
    frames: FrameLocator<H>,
    last_caps: Option<Caps>,
    clock: FrameClock,
    // the sample number that follows the last frame
    next_sample: Option<u64>,
    // a seek re-reads the file from its start and drops the frames before the target
    seek: DemuxSeek<Frame>,
    sequence: u64,
}

impl<H> Default for SyncFrameParser<H> {
    fn default() -> Self {
        Self {
            buf: Vec::new(),
            buf_offset: 0,
            frames: FrameLocator::default(),
            last_caps: None,
            clock: FrameClock::default(),
            next_sample: None,
            seek: DemuxSeek::default(),
            sequence: 0,
        }
    }
}

impl<H: AudioFrameHeader> SyncFrameParser<H> {
    pub(crate) fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.seek.with(app, upstream);
    }

    pub(crate) async fn process(
        &mut self,
        element: &'static str,
        packet: PipelinePacket,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        self.seek.hold_at_segment_end().await;
        self.seek.poll_request();
        match packet {
            PipelinePacket::DataFrame(frame) => {
                if self.seek.dropping_input() {
                    return Ok(());
                }
                let bytes = frame.domain.require_system_slice(element)?;
                let received = self.buf_offset + self.buf.len() as u64;
                self.clock
                    .note_chunk(self.buf_offset, received, &frame.timing);
                self.buf.extend_from_slice(bytes);
                self.drain(element, false, out).await
            }
            PipelinePacket::Eos => {
                let dropping = self.seek.dropping_input();
                if self.seek.eos_before_flush(dropping).await? {
                    return Ok(());
                }
                self.drain(element, true, out).await?;
                self.seek.end_and_wait_for_seek(out).await
            }
            PipelinePacket::Flush => {
                let forward = self.seek.on_flush();
                self.buf.clear();
                self.frames.reset();
                self.clock.reset();
                self.next_sample = None;
                if forward {
                    out.push(PipelinePacket::Flush).await?;
                }
                Ok(())
            }
            // the caps of the frame headers replace the upstream ones
            PipelinePacket::CapsChanged(_) => Ok(()),
            // the held frame is timed by the segment before this one
            PipelinePacket::Segment(segment) => {
                self.drain(element, true, out).await?;
                self.clock.note_segment(&segment);
                out.push(PipelinePacket::Segment(segment)).await.map(|_| ())
            }
            gap @ PipelinePacket::Gap { .. } => {
                self.drain(element, true, out).await?;
                out.push(gap).await.map(|_| ())
            }
            other => out.push(other).await.map(|_| ()),
        }
    }

    async fn drain(
        &mut self,
        element: &'static str,
        eos: bool,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        loop {
            let (start, len) = match self.frames.locate(&self.buf, eos) {
                Located::Frame { start, len } => (start, len),
                Located::NeedMore { junk } => {
                    self.consume(junk);
                    return Ok(());
                }
            };
            if start > 0 {
                g2g_warn!(
                    Target::category(element),
                    "resynchronized past {start} bytes of non-audio"
                );
                self.consume(start);
            }
            let header = H::parse(&self.buf).ok_or(G2gError::CapsMismatch)?;
            let start_offset = self.buf_offset;
            let data = self.consume(len);
            if header.samples() > 0 {
                self.emit(element, data, &header, start_offset, out).await?;
            }
        }
    }

    fn consume(&mut self, len: usize) -> Vec<u8> {
        self.buf_offset += len as u64;
        self.buf.drain(..len).collect()
    }

    async fn emit(
        &mut self,
        element: &'static str,
        data: Vec<u8>,
        header: &H,
        start_offset: u64,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let caps = header
            .caps(&data)
            .map_err(|reason| caps_mismatch(&Target::category(element), LogLevel::Error, reason))?;
        if self.last_caps.as_ref() != Some(&caps) {
            out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
            self.last_caps = Some(caps);
        }
        let (samples, sample_rate) = (header.samples(), header.sample_rate());
        let first_sample = header.first_sample();
        if let (Some(first), Some(expected)) = (first_sample, self.next_sample) {
            self.clock.skip_samples(first.saturating_sub(expected));
        }
        self.next_sample = first_sample.map(|first| first.saturating_add(samples));
        let pts_ns = self.clock.frame_pts(start_offset, samples, sample_rate);
        let frame = Frame::from_system_bytes(
            data,
            FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                duration_ns: ticks_to_ns(samples, sample_rate),
                keyframe: header.is_keyframe(),
                ..FrameTiming::default()
            },
            self.sequence,
        );
        self.sequence += 1;
        let admitted = if H::DECODES_FROM_KEYFRAME {
            self.seek.admit(0, pts_ns, header.is_keyframe(), frame)
        } else {
            self.seek
                .admit_with_preroll(pts_ns, OVERLAP_PREROLL_FRAMES, frame)
        };
        push_admitted(admitted, out).await
    }
}
