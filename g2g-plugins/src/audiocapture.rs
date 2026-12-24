// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::sync::atomic::{AtomicU64, Ordering};

use alloc::vec::Vec;

use g2g_core::frame::Frame;
use g2g_core::log::Target;
use g2g_core::metrics::monotonic_ns;
use g2g_core::time::ticks_to_ns;
#[cfg(not(target_os = "windows"))]
use g2g_core::{AudioFormat, PropError, PropValue};
#[cfg(not(any(target_os = "windows", target_os = "android")))]
use g2g_core::{Caps, PropKind, PropertySpec};
use g2g_core::{CaptureAnchor, ClockSync, FrameTiming, G2gError, OutputSink};

use crate::capturequeue::{device_queue, run_device_queue, QueueReceiver, QueueSender};
use crate::skewaverage::SkewAverage;

// 64 periods is 640 ms at the usual 10 ms period
const CAPTURE_QUEUE_DEPTH: usize = 64;

#[cfg(any(target_os = "linux", target_os = "windows"))]
const DEVICE_OPEN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

// what a device thread that never reported back is surfaced as
#[cfg(any(target_os = "linux", target_os = "windows"))]
const DEVICE_OPEN_TIMED_OUT_CODE: i32 = -1;

// gst audiobasesrc drift-tolerance default
const DRIFT_TOLERANCE_NS: u64 = 40_000_000;

// moves the count of captured samples onto the pipeline clock when the two drift apart
#[derive(Debug, Default)]
struct CaptureTimeline {
    anchor: CaptureAnchor,
    skew: SkewAverage,
    offset_ns: i128,
}

impl CaptureTimeline {
    fn stamp(&mut self, sync: &ClockSync, span: CapturedSpan) -> u64 {
        let age_ns = span.duration_ns + span.queued_ns;
        let arrived_ns =
            i128::from(sync.now_ns()) - i128::from(sync.base_time()) - i128::from(age_ns);
        let counted_ns = self.anchor.stamp(sync, span.start_ns, age_ns);
        let skew_ns = arrived_ns - i128::from(counted_ns) - self.offset_ns;
        self.offset_ns += self
            .skew
            .correction(skew_ns, DRIFT_TOLERANCE_NS)
            .unwrap_or(0);
        u64::try_from(i128::from(counted_ns) + self.offset_ns).unwrap_or(0)
    }
}

struct CapturedSpan {
    // by the count of samples
    start_ns: u64,
    duration_ns: u64,
    // since the device delivered it
    queued_ns: u64,
}

#[derive(Debug)]
pub(crate) struct CapturedChunk {
    first_frame: u64,
    frames: u64,
    bytes: Vec<u8>,
}

#[derive(Debug)]
pub(crate) struct CaptureSender {
    pub(crate) queue: QueueSender<CapturedChunk>,
    frame_bytes: usize,
    // counts chunks the full queue drops too, so a drop leaves a gap in the stamps
    next_frame: AtomicU64,
}

pub(crate) type CaptureReceiver = QueueReceiver<CapturedChunk>;

pub(crate) fn capture_queue(
    frame_bytes: usize,
) -> Result<(CaptureSender, CaptureReceiver), G2gError> {
    if frame_bytes == 0 {
        return Err(G2gError::CapsMismatch);
    }
    let (queue, receiver) = device_queue(CAPTURE_QUEUE_DEPTH);
    let sender = CaptureSender {
        queue,
        frame_bytes,
        next_frame: AtomicU64::new(0),
    };
    Ok((sender, receiver))
}

impl CaptureSender {
    // false once the receiver is gone
    pub(crate) fn push(&self, bytes: Vec<u8>) -> bool {
        let frames = (bytes.len() / self.frame_bytes) as u64;
        let first_frame = self.next_frame.fetch_add(frames, Ordering::Relaxed);
        self.queue.push(CapturedChunk {
            first_frame,
            frames,
            bytes,
        })
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) fn wait_for_device(
    ready: &std::sync::mpsc::Receiver<Result<(), i32>>,
) -> Result<(), i32> {
    ready
        .recv_timeout(DEVICE_OPEN_TIMEOUT)
        .unwrap_or(Err(DEVICE_OPEN_TIMED_OUT_CODE))
}

#[cfg(not(any(target_os = "windows", target_os = "android")))]
pub(crate) const SAMPLE_RATE_PROPERTY: PropertySpec =
    PropertySpec::new("samplerate", PropKind::Uint, "samples per second").with_default("48000");

#[cfg(not(any(target_os = "windows", target_os = "android")))]
pub(crate) const CHANNELS_PROPERTY: PropertySpec =
    PropertySpec::new("channels", PropKind::Uint, "channel count").with_default("2");

#[cfg(target_os = "linux")]
pub(crate) const FORMAT_PROPERTY: PropertySpec = PropertySpec::new(
    "format",
    PropKind::Str,
    "capture sample format: S16LE | F32LE | S24LE | S32LE | U8",
)
.with_default("S16LE");

#[cfg(not(target_os = "windows"))]
#[derive(Debug)]
pub(crate) struct CaptureSettings {
    pub(crate) format: AudioFormat,
    pub(crate) sample_rate: u32,
    pub(crate) channels: u8,
    // u64::MAX for no limit
    pub(crate) num_buffers: u64,
    pub(crate) clock_sync: Option<ClockSync>,
}

#[cfg(not(target_os = "windows"))]
impl Default for CaptureSettings {
    fn default() -> Self {
        Self {
            format: AudioFormat::PcmS16Le,
            sample_rate: 48_000,
            channels: 2,
            num_buffers: u64::MAX,
            clock_sync: None,
        }
    }
}

#[cfg(not(target_os = "windows"))]
impl CaptureSettings {
    #[cfg(not(target_os = "android"))]
    pub(crate) fn caps(&self) -> Caps {
        Caps::Audio {
            format: self.format,
            channels: self.channels,
            sample_rate: self.sample_rate,
            channel_layout: g2g_core::ChannelLayout::UNSPECIFIED,
        }
    }

    pub(crate) fn loop_settings(&self, log_category: &'static str) -> CaptureLoopSettings {
        CaptureLoopSettings {
            log_category,
            sample_rate: self.sample_rate,
            clock_sync: self.clock_sync.clone(),
            buffer_limit: self.num_buffers,
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn set_format(&mut self, value: &PropValue) -> Result<(), PropError> {
        let name = value.as_str().ok_or(PropError::Type)?;
        self.format = crate::audioconvert::audio_format_from_str(name).ok_or(PropError::Value)?;
        Ok(())
    }

    pub(crate) fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        // no device captures zero channels or zero samples a second
        match name {
            "samplerate" => {
                self.sample_rate = u32::try_from(value.as_uint().ok_or(PropError::Type)?)
                    .ok()
                    .filter(|rate| *rate > 0)
                    .ok_or(PropError::Value)?;
            }
            "channels" => {
                self.channels = u8::try_from(value.as_uint().ok_or(PropError::Type)?)
                    .ok()
                    .filter(|channels| *channels > 0)
                    .ok_or(PropError::Value)?;
            }
            "num-buffers" => crate::numbuffers::set_num_buffers(&mut self.num_buffers, value)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "samplerate" => Some(PropValue::Uint(u64::from(self.sample_rate))),
            "channels" => Some(PropValue::Uint(u64::from(self.channels))),
            "num-buffers" => Some(crate::numbuffers::get_num_buffers(self.num_buffers)),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub(crate) struct CaptureLoopSettings {
    pub(crate) log_category: &'static str,
    pub(crate) sample_rate: u32,
    pub(crate) clock_sync: Option<ClockSync>,
    // u64::MAX for no limit
    pub(crate) buffer_limit: u64,
}

pub(crate) async fn run_capture(
    receiver: CaptureReceiver,
    settings: CaptureLoopSettings,
    out: &mut dyn OutputSink,
    stop_device: impl FnOnce(),
) -> Result<u64, G2gError> {
    let rate = settings.sample_rate;
    if rate == 0 {
        drop(receiver);
        stop_device();
        return Err(G2gError::CapsMismatch);
    }
    let log = Target::category(settings.log_category);
    let mut timeline = CaptureTimeline::default();
    let mut expected_frame = 0u64;
    run_device_queue(
        receiver,
        settings.buffer_limit,
        out,
        stop_device,
        |delivered, sequence| {
            let queued_ns = delivered.queued_ns();
            let chunk = delivered.item;
            if chunk.frames == 0 {
                return Ok(None);
            }
            if chunk.first_frame > expected_frame {
                g2g_core::g2g_warn!(
                    log,
                    "can't record audio fast enough, dropped {} frames",
                    chunk.first_frame - expected_frame
                );
            }
            expected_frame = chunk.first_frame + chunk.frames;
            let start_ns = ticks_to_ns(chunk.first_frame, rate);
            let duration_ns = ticks_to_ns(expected_frame, rate) - start_ns;
            let pts_ns = match &settings.clock_sync {
                Some(sync) => timeline.stamp(
                    sync,
                    CapturedSpan {
                        start_ns,
                        duration_ns,
                        queued_ns,
                    },
                ),
                None => start_ns,
            };
            let timing = FrameTiming {
                pts_ns,
                dts_ns: pts_ns,
                duration_ns,
                capture_ns: pts_ns,
                arrival_ns: monotonic_ns(),
                keyframe: false,
                ..FrameTiming::default()
            };
            Ok(Some(Frame::from_system_bytes(
                chunk.bytes,
                timing,
                sequence,
            )))
        },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::sync::Arc;
    use alloc::vec;
    use core::task::{Context, Poll};
    use g2g_core::runtime::block_on;
    use g2g_core::{PipelinePacket, PushOutcome};

    const RATE_44K: u32 = 44_100;
    // 10 ms at 44.1 kHz, where whole-ns-per-frame stamping loses 0.7 ns a frame
    const FRAMES_PER_CHUNK: usize = 441;
    const CHUNK_NS: u64 = 10_000_000;
    const MONO_S16_FRAME_BYTES: usize = 2;

    #[derive(Default)]
    struct TimingSink {
        stamps: Vec<(u64, u64)>,
        eos: bool,
    }

    impl OutputSink for TimingSink {
        fn poll_push(
            &mut self,
            _cx: &mut Context<'_>,
            packet: &mut Option<PipelinePacket>,
        ) -> Poll<Result<PushOutcome, G2gError>> {
            match packet.take().expect("a packet") {
                PipelinePacket::DataFrame(frame) => self
                    .stamps
                    .push((frame.timing.pts_ns, frame.timing.duration_ns)),
                PipelinePacket::Eos => self.eos = true,
                _ => {}
            }
            Poll::Ready(Ok(PushOutcome::Accepted))
        }
    }

    fn settings(buffer_limit: u64) -> CaptureLoopSettings {
        CaptureLoopSettings {
            log_category: "audiocapture",
            sample_rate: RATE_44K,
            clock_sync: None,
            buffer_limit,
        }
    }

    fn chunk() -> Vec<u8> {
        vec![0u8; FRAMES_PER_CHUNK * MONO_S16_FRAME_BYTES]
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_number_that_does_not_fit_is_refused() {
        let mut settings = CaptureSettings::default();
        for (name, value) in [
            ("samplerate", 0),
            ("samplerate", (1 << 32) + 1),
            ("channels", 0),
            ("channels", 257),
        ] {
            let result = settings.set_property(name, &PropValue::Uint(value));
            assert_eq!(result, Err(PropError::Value), "{name}={value}");
        }
        assert_eq!((settings.sample_rate, settings.channels), (48_000, 2));
        settings
            .set_property("channels", &PropValue::Uint(6))
            .unwrap();
        assert_eq!(settings.get_property("channels"), Some(PropValue::Uint(6)));
    }

    #[test]
    fn stamps_do_not_drift_at_44_1_khz() {
        let (sender, receiver) = capture_queue(MONO_S16_FRAME_BYTES).expect("queue");
        for _ in 0..CAPTURE_QUEUE_DEPTH {
            assert!(sender.push(chunk()));
        }
        drop(sender);
        let mut sink = TimingSink::default();
        let pushed =
            block_on(run_capture(receiver, settings(u64::MAX), &mut sink, || {})).expect("capture");
        assert_eq!(pushed, CAPTURE_QUEUE_DEPTH as u64);
        for (index, &(pts_ns, duration_ns)) in sink.stamps.iter().enumerate() {
            assert_eq!(pts_ns, index as u64 * CHUNK_NS);
            assert_eq!(duration_ns, CHUNK_NS);
        }
        assert!(sink.eos);
    }

    #[test]
    fn a_full_queue_drops_the_oldest_chunk_and_leaves_a_gap() {
        let dropped = 2;
        let (sender, receiver) = capture_queue(MONO_S16_FRAME_BYTES).expect("queue");
        for _ in 0..CAPTURE_QUEUE_DEPTH + dropped {
            assert!(sender.push(chunk()));
        }
        drop(sender);
        let mut sink = TimingSink::default();
        let pushed =
            block_on(run_capture(receiver, settings(u64::MAX), &mut sink, || {})).expect("capture");
        assert_eq!(pushed, CAPTURE_QUEUE_DEPTH as u64);
        assert_eq!(sink.stamps[0].0, dropped as u64 * CHUNK_NS);
    }

    // the pts of each of `chunks` chunks, captured at the times `captured_at_ns` gives
    fn stamps_on_a_clock(chunks: u64, captured_at_ns: impl Fn(u64) -> u64) -> Vec<u64> {
        let clock = crate::testutil::ManualClock::default();
        let sync = ClockSync::new(
            Arc::new(crate::testutil::ManualClock(Arc::clone(&clock.0))),
            0,
        );
        let mut timeline = CaptureTimeline::default();
        (0..chunks)
            .map(|index| {
                clock.set(captured_at_ns(index) + CHUNK_NS);
                let span = CapturedSpan {
                    start_ns: index * CHUNK_NS,
                    duration_ns: CHUNK_NS,
                    queued_ns: 0,
                };
                timeline.stamp(&sync, span)
            })
            .collect()
    }

    #[test]
    fn a_sound_card_slower_than_the_clock_is_followed() {
        const CHUNKS: u64 = 60 * 100;
        // 0.5 percent, 300 ms in a minute
        let captured_at_ns = |index: u64| index * (CHUNK_NS + 50_000);
        let stamps = stamps_on_a_clock(CHUNKS, captured_at_ns);
        for (index, pts_ns) in (0..).zip(stamps) {
            let error_ns = captured_at_ns(index).abs_diff(pts_ns);
            assert!(error_ns < DRIFT_TOLERANCE_NS, "chunk {index}: {error_ns}");
        }
    }

    #[test]
    fn samples_lost_in_an_overrun_leave_no_lasting_offset() {
        const LOST_NS: u64 = 300_000_000;
        const CHUNKS: u64 = 1_000;
        let captured_at_ns = |index: u64| {
            let lost_ns = if index < CHUNKS / 2 { 0 } else { LOST_NS };
            index * CHUNK_NS + lost_ns
        };
        let last = stamps_on_a_clock(CHUNKS, captured_at_ns)
            .pop()
            .expect("a stamp");
        let error_ns = captured_at_ns(CHUNKS - 1).abs_diff(last);
        assert!(error_ns < DRIFT_TOLERANCE_NS, "{error_ns}");
    }

    #[test]
    fn chunks_delivered_with_jitter_keep_the_count_of_samples() {
        const CHUNKS: u64 = 1_000;
        let stamps = stamps_on_a_clock(CHUNKS, |index| index * CHUNK_NS + index % 3 * 5_000_000);
        for (index, pts_ns) in (0..).zip(stamps) {
            assert_eq!(pts_ns, index * CHUNK_NS);
        }
    }

    #[test]
    fn a_device_failure_ends_the_capture_without_eos() {
        let (sender, receiver) = capture_queue(MONO_S16_FRAME_BYTES).expect("queue");
        assert!(sender.push(chunk()));
        sender.queue.fail(G2gError::CapsMismatch);
        let mut stopped = false;
        let mut sink = TimingSink::default();
        let result = block_on(run_capture(receiver, settings(u64::MAX), &mut sink, || {
            stopped = true
        }));
        assert!(result.is_err());
        assert!(stopped);
        assert_eq!(sink.stamps.len(), 1);
        assert!(!sink.eos);
    }

    #[test]
    fn the_buffer_limit_stops_the_capture_and_the_device_side_sees_it() {
        let (sender, receiver) = capture_queue(MONO_S16_FRAME_BYTES).expect("queue");
        assert!(sender.push(chunk()));
        assert!(sender.push(chunk()));
        let mut sink = TimingSink::default();
        let pushed =
            block_on(run_capture(receiver, settings(1), &mut sink, || {})).expect("capture");
        assert_eq!(pushed, 1);
        assert!(sink.eos);
        assert!(!sender.push(chunk()));
    }
}
