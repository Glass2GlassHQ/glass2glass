// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! AC-3 stream parser element (`ac3parse`): an AC-3 byte stream in
//! (`Caps::Audio{Ac3}`, arbitrary chunks from `filesrc`), one syncframe per
//! buffer out.
//!
//! The AC-3 sibling of [`crate::mpegaudioparse`]: an `.ac3` file is a bare
//! sequence of self-syncing frames, and `ffmpegaudiodec` takes one
//! frame per packet, so something has to split the byte stream. Frame lengths
//! and the channel / rate fields come from
//! `ac3_header`, shared with the program-stream
//! demuxer, and the resync rule is the two-header one in
//! `FrameLocator`.
//!
//! An E-AC-3 stream (`Caps::Audio{Eac3}`) goes out one access unit per buffer: the
//! syncframes that code the same six blocks, dependent substreams (the 7.1
//! channels) included. That is the sample MP4 stores and what a decoder needs in
//! one packet. E-AC-3 under AC-3 caps fails the parse.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::runtime::{ElementSeekRoute, SeekController};
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    g2g_error, g2g_warn, AsyncElement, AudioFormat, Caps, CapsConstraint, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
};

use crate::audioframe::{
    ac3_bsid, ac3_header, eac3_access_unit, Ac3Header, Eac3Header, FrameLocator, Located,
    AC3_MAX_BSID, AC3_SAMPLES_PER_FRAME,
};
use crate::compressed_audio_passthrough::{push_admitted, OVERLAP_PREROLL_FRAMES};
use crate::demuxseek::DemuxSeek;
use crate::frame_clock::FrameClock;

/// # Example
///
/// ```no_run
/// use g2g_plugins::ac3parse::Ac3Parse;
///
/// let parser = Ac3Parse::new();
/// assert_eq!(parser.frames_emitted(), 0);
/// ```
#[derive(Debug, Default)]
pub struct Ac3Parse {
    format: Option<AudioFormat>,
    /// Unconsumed input bytes, starting at stream offset `buf_offset`.
    buf: Vec<u8>,
    buf_offset: u64,
    ac3_frames: FrameLocator<Ac3Header>,
    eac3_frames: FrameLocator<Eac3Header>,
    last_caps: Option<Caps>,
    clock: FrameClock,
    // a seek re-reads the file from its start and drops the frames before the target
    seek: DemuxSeek<Frame>,
    sequence: u64,
    log_name: LogName,
}

impl Ac3Parse {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count of access units emitted.
    pub fn frames_emitted(&self) -> u64 {
        self.sequence
    }

    /// Emit every access unit the buffer holds whole.
    async fn drain(&mut self, eos: bool, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let format = self.format.ok_or(G2gError::NotConfigured)?;
        loop {
            // Only the head is tested: the buffer is frame-aligned there once
            // the first frame has been found, so an E-AC-3 syncword cannot be a
            // chance byte pair in data the resync is skipping over.
            if format == AudioFormat::Ac3
                && ac3_bsid(&self.buf).is_some_and(|bsid| bsid > AC3_MAX_BSID)
            {
                g2g_error!(self, "E-AC-3 frame in a stream its caps declare AC-3");
                return Err(G2gError::CapsMismatch);
            }
            let located = if format == AudioFormat::Eac3 {
                self.eac3_frames.locate(&self.buf, eos)
            } else {
                self.ac3_frames.locate(&self.buf, eos)
            };
            let (start, len) = match located {
                Located::Frame { start, len } => (start, len),
                Located::NeedMore { junk } => {
                    self.consume(junk);
                    return Ok(());
                }
            };
            if start > 0 {
                g2g_warn!(self, "resynchronized past {start} bytes of non-audio");
                self.consume(start);
                continue; // the head moved: re-test it for E-AC-3
            }
            let unit = if format == AudioFormat::Eac3 {
                let Some(unit) = eac3_access_unit(&self.buf) else {
                    // a stream cut inside an access unit opens on its later substreams
                    self.consume(len);
                    continue;
                };
                if !unit.ended && !eos {
                    return Ok(());
                }
                AccessUnit {
                    len: unit.len,
                    samples: unit.samples,
                    channels: unit.channels(),
                    sample_rate: unit.sample_rate,
                }
            } else {
                let header = ac3_header(&self.buf).ok_or(G2gError::CapsMismatch)?;
                AccessUnit {
                    len,
                    samples: AC3_SAMPLES_PER_FRAME,
                    channels: header.channels(),
                    sample_rate: header.sample_rate,
                }
            };
            self.emit(format, &unit, out).await?;
        }
    }

    fn consume(&mut self, len: usize) {
        self.buf.drain(..len);
        self.buf_offset += len as u64;
    }

    /// Push the access unit at the head of the buffer with the caps its headers
    /// declare and a presentation time from the running sample count.
    async fn emit(
        &mut self,
        format: AudioFormat,
        unit: &AccessUnit,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let start_offset = self.buf_offset;
        let data = self.buf[..unit.len].to_vec();
        self.consume(unit.len);
        let caps = Caps::Audio {
            format,
            channels: unit.channels,
            sample_rate: unit.sample_rate,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        };
        if self.last_caps.as_ref() != Some(&caps) {
            out.push(PipelinePacket::CapsChanged(caps.clone())).await?;
            self.last_caps = Some(caps);
        }
        let frame_samples = u64::from(unit.samples);
        let pts_ns = self
            .clock
            .frame_pts(start_offset, frame_samples, unit.sample_rate);
        let duration_ns = ticks_to_ns(frame_samples, unit.sample_rate);
        let frame = Frame::from_system_bytes(
            data,
            FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                duration_ns,
                // Every AC-3 and E-AC-3 access unit decodes on its own.
                keyframe: true,
                ..FrameTiming::default()
            },
            self.sequence,
        );
        self.sequence += 1;
        push_admitted(
            self.seek
                .admit_with_preroll(pts_ns, OVERLAP_PREROLL_FRAMES, frame),
            out,
        )
        .await
    }
}

/// One output buffer at the head of the parse buffer: an AC-3 syncframe, or the
/// E-AC-3 syncframes that code the same six blocks.
struct AccessUnit {
    len: usize,
    samples: u32,
    channels: u8,
    sample_rate: u32,
}

const PARSED_FORMATS: &[AudioFormat] = &[AudioFormat::Ac3, AudioFormat::Eac3];

impl AsyncElement for Ac3Parse {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn seek_route(&self) -> Option<ElementSeekRoute> {
        Some(ElementSeekRoute::UpstreamBytes)
    }

    fn set_seek(&mut self, app: SeekController, upstream: SeekController) {
        self.seek.with(app, upstream);
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        crate::compressed_audio_passthrough::require_format(PARSED_FORMATS, upstream_caps)?;
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(crate::compressed_audio_passthrough::passthrough_caps(
            PARSED_FORMATS,
        ))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        crate::compressed_audio_passthrough::require_format(PARSED_FORMATS, absolute_caps)?;
        if let Caps::Audio { format, .. } = absolute_caps {
            self.format = Some(*format);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "AC-3 parser",
            "Codec/Parser/Audio",
            "Splits an AC-3 or E-AC-3 stream into access units and refines caps",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if self.format.is_none() {
                return Err(G2gError::NotConfigured);
            }
            self.seek.hold_at_segment_end().await;
            self.seek.poll_request();
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    if self.seek.dropping_input() {
                        return Ok(());
                    }
                    let slice = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    self.clock.note_chunk(
                        self.buf_offset,
                        self.buf_offset + self.buf.len() as u64,
                        &frame.timing,
                    );
                    self.buf.extend_from_slice(slice);
                    self.drain(false, out).await?;
                }
                // The last frame ends at the end of the stream, so it has no
                // successor to confirm its sync against.
                PipelinePacket::Eos => {
                    if self
                        .seek
                        .eos_before_flush(self.seek.dropping_input())
                        .await?
                    {
                        return Ok(());
                    }
                    self.drain(true, out).await?;
                    self.seek.end_and_wait_for_seek(out).await?;
                }
                PipelinePacket::Flush => {
                    let forward = self.seek.on_flush();
                    self.buf.clear();
                    self.ac3_frames.reset();
                    self.eac3_frames.reset();
                    self.clock.reset();
                    if forward {
                        out.push(PipelinePacket::Flush).await?;
                    }
                }
                // The refined caps this element emits replace the upstream
                // declaration, so an incoming one is not forwarded.
                PipelinePacket::CapsChanged(_) => {}
                // the held frame is timed by the segment before this one
                PipelinePacket::Segment(segment) => {
                    self.drain(true, out).await?;
                    self.clock.note_segment(&segment);
                    out.push(PipelinePacket::Segment(segment)).await?;
                }
                gap @ PipelinePacket::Gap { .. } => {
                    self.drain(true, out).await?;
                    out.push(gap).await?;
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
}

impl LogSource for Ac3Parse {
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

impl PadTemplates for Ac3Parse {
    fn pad_templates() -> Vec<PadTemplate> {
        crate::compressed_audio_passthrough::pad_templates(PARSED_FORMATS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    const NS_PER_SECOND: u64 = 1_000_000_000;

    use g2g_core::PushOutcome;

    use crate::audioframe::test_frames::{ac3_frame, AC3_192K_48000_LEN};

    /// The sample rate and channel count [`ac3_frame`] codes.
    const FRAME_RATE_HZ: u64 = 48_000;
    const FRAME_CHANNELS: u8 = 2;

    #[derive(Default)]
    struct RecordingSink {
        packets: Vec<PipelinePacket>,
    }

    impl OutputSink for RecordingSink {
        fn poll_push(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");
            self.packets.push(packet);
            core::task::Poll::Ready(Ok(PushOutcome::Accepted))
        }
    }

    impl RecordingSink {
        fn frames(&self) -> Vec<&Frame> {
            self.packets
                .iter()
                .filter_map(|p| match p {
                    PipelinePacket::DataFrame(f) => Some(f),
                    _ => None,
                })
                .collect()
        }
    }

    fn ac3_caps() -> Caps {
        // Sentinel pre-parse caps: format pinned, channels/rate unknown.
        Caps::Audio {
            format: AudioFormat::Ac3,
            channels: 0,
            sample_rate: 0,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    fn data_frame(bytes: Vec<u8>) -> PipelinePacket {
        PipelinePacket::DataFrame(Frame::from_system_bytes(bytes, FrameTiming::default(), 0))
    }

    /// Push `bytes` as one buffer, then end the stream.
    async fn parse(bytes: Vec<u8>) -> RecordingSink {
        let mut parser = Ac3Parse::new();
        parser.configure_pipeline(&ac3_caps()).expect("AC-3 caps");
        let mut sink = RecordingSink::default();
        parser
            .process(data_frame(bytes), &mut sink)
            .await
            .expect("the buffer parses");
        parser
            .process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("the tail flushes");
        sink
    }

    fn stream(frames: u8) -> Vec<u8> {
        let mut bytes = Vec::new();
        for fill in 0..frames {
            bytes.extend(ac3_frame(fill));
        }
        bytes
    }

    #[tokio::test]
    async fn resynchronizes_past_leading_garbage() {
        let mut bytes = vec![0u8; 20];
        // A lone syncword that no valid header follows: skipped too.
        bytes.extend_from_slice(&[0x0B, 0x77, 0x00, 0x00, 0xC0, 0x00, 0x00]);
        bytes.extend(stream(3));
        let sink = parse(bytes).await;
        assert_eq!(sink.frames().len(), 3, "every frame behind the garbage");
        assert!(sink
            .frames()
            .iter()
            .all(|f| f.domain.as_system_slice().map(<[u8]>::len) == Some(AC3_192K_48000_LEN)));
    }

    #[tokio::test]
    async fn keeps_44100_frames_whose_padding_alternates() {
        const FSCOD_44100: u8 = 1;
        const FRMSIZECOD_192K: u8 = 20;
        let mut bytes = Vec::new();
        for padding in [0, 1, 0, 1] {
            let mut frame = ac3_frame(0);
            frame[4] = (FSCOD_44100 << 6) | (FRMSIZECOD_192K + padding);
            let len = crate::audioframe::ac3_frame_len(&frame).expect("a valid header");
            frame.resize(len, 0);
            bytes.extend(frame);
        }
        assert_eq!(parse(bytes).await.frames().len(), 4);
    }

    #[tokio::test]
    async fn drops_a_truncated_tail() {
        let mut bytes = stream(2);
        bytes.extend_from_slice(&ac3_frame(2)[..AC3_192K_48000_LEN / 2]);
        let sink = parse(bytes).await;
        assert_eq!(sink.frames().len(), 2, "the half frame is not emitted");
    }

    #[tokio::test]
    async fn frames_split_across_input_buffers() {
        // An odd chunk size, so frames straddle buffer boundaries.
        const CHUNK_LEN: usize = 397;
        let bytes = stream(4);
        let mut parser = Ac3Parse::new();
        parser.configure_pipeline(&ac3_caps()).expect("AC-3 caps");
        let mut sink = RecordingSink::default();
        for piece in bytes.chunks(CHUNK_LEN) {
            parser
                .process(data_frame(piece.to_vec()), &mut sink)
                .await
                .expect("the chunk parses");
        }
        parser
            .process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("the tail flushes");
        assert_eq!(sink.frames().len(), 4);
        assert_eq!(parser.frames_emitted(), 4);
    }

    #[tokio::test]
    async fn stamps_pts_from_the_sample_count() {
        let sink = parse(stream(3)).await;
        let pts =
            |frames: u64| frames * u64::from(AC3_SAMPLES_PER_FRAME) * NS_PER_SECOND / FRAME_RATE_HZ;
        let duration = pts(1);
        let times: Vec<(u64, u64)> = sink
            .frames()
            .iter()
            .map(|f| (f.timing.pts_ns, f.timing.duration_ns))
            .collect();
        assert_eq!(
            times,
            vec![(pts(0), duration), (pts(1), duration), (pts(2), duration)]
        );
    }

    #[tokio::test]
    async fn emits_concrete_caps_once() {
        let sink = parse(stream(3)).await;
        let caps: Vec<&Caps> = sink
            .packets
            .iter()
            .filter_map(|p| match p {
                PipelinePacket::CapsChanged(c) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(
            caps,
            vec![&Caps::Audio {
                format: AudioFormat::Ac3,
                channels: FRAME_CHANNELS,
                sample_rate: FRAME_RATE_HZ as u32,
                channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
            }]
        );
    }

    #[tokio::test]
    async fn rejects_eac3_declared_ac3() {
        /// `bsid` 16 is E-AC-3, whatever the rest of the header says.
        const BSID_EAC3: u8 = 16;
        let mut frame = ac3_frame(0);
        frame[5] = BSID_EAC3 << 3;
        let mut parser = Ac3Parse::new();
        parser.configure_pipeline(&ac3_caps()).expect("AC-3 caps");
        let mut sink = RecordingSink::default();
        let err = parser
            .process(data_frame(frame), &mut sink)
            .await
            .expect_err("the caps declare AC-3");
        assert_eq!(err, G2gError::CapsMismatch);
    }

    #[tokio::test]
    async fn re_bases_on_an_upstream_presentation_time() {
        const DEMUXER_PTS_NS: u64 = 3_000_000_000;
        let mut parser = Ac3Parse::new();
        parser.configure_pipeline(&ac3_caps()).expect("AC-3 caps");
        let mut sink = RecordingSink::default();
        let frame = Frame::from_system_bytes(
            stream(2),
            FrameTiming {
                pts_ns: DEMUXER_PTS_NS,
                ..FrameTiming::default()
            },
            0,
        );
        parser
            .process(PipelinePacket::DataFrame(frame), &mut sink)
            .await
            .expect("the buffer parses");
        parser
            .process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("the tail flushes");
        assert_eq!(sink.frames()[0].timing.pts_ns, DEMUXER_PTS_NS);
    }

    #[tokio::test]
    async fn stamps_each_frame_with_its_own_chunk_time_when_frames_arrive_one_per_chunk() {
        const FIRST_PTS_NS: u64 = 375_833_333;
        const FRAME_NS: u64 = 32_000_000;
        let mut parser = Ac3Parse::new();
        parser.configure_pipeline(&ac3_caps()).expect("AC-3 caps");
        let mut sink = RecordingSink::default();
        let expected: Vec<u64> = (0..3).map(|i| FIRST_PTS_NS + i * FRAME_NS).collect();
        for &pts_ns in &expected {
            let frame = Frame::from_system_bytes(
                stream(1),
                FrameTiming {
                    pts_ns,
                    ..FrameTiming::default()
                },
                0,
            );
            parser
                .process(PipelinePacket::DataFrame(frame), &mut sink)
                .await
                .expect("the chunk parses");
        }
        parser
            .process(PipelinePacket::Eos, &mut sink)
            .await
            .expect("the tail flushes");
        let stamps: Vec<u64> = sink.frames().iter().map(|f| f.timing.pts_ns).collect();
        assert_eq!(stamps, expected);
    }

    #[test]
    fn decodes_the_channel_count_from_acmod_and_lfeon() {
        // acmod 7 (3/2) plus the LFE bit, which sits seven bits into byte 6.
        let mut frame = ac3_frame(0);
        frame[6] = (7 << 5) | 1;
        let header = ac3_header(&frame).expect("a 5.1 header parses");
        assert_eq!(header.channels(), 6);
        assert_eq!(header.frame_len, AC3_192K_48000_LEN);
        // A reserved fscod has no frame length at all.
        let mut reserved = ac3_frame(0);
        reserved[4] |= 0xC0;
        assert!(ac3_header(&reserved).is_none());
        assert!(ac3_header(&[0x0B, 0x77]).is_none());
    }
}
