// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::sync::Arc;

use objc2_core_foundation::CFRetained;
use objc2_core_media::CMSampleBuffer;
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetHeight, CVPixelBufferGetIOSurface,
    CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
};

use g2g_core::frame::Frame;
use g2g_core::memory::SystemSlice;
use g2g_core::{
    ClockSync, FrameTiming, G2gError, HardwareError, MemoryDomain, OutputSink, OwnedCvPixelBuffer,
};

use crate::capturequeue::{device_queue, run_device_queue, QueueReceiver, QueueSender};
use crate::cvnv12::{pack_nv12_locked, CvBufferOwner};
use crate::videocapturetimeline::VideoCaptureTimeline;

/// One captured video frame, retained straight from a capture delegate.
pub(crate) struct CapturedVideo {
    pub(crate) buf: CFRetained<CVPixelBuffer>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixel_format: u32,
    pub(crate) io_surface_backed: bool,
}

// SAFETY: the retained pixel buffer crosses from the delegate queue to the run
// loop through a mutex; CoreFoundation retain/release is thread-safe and the
// pixels are immutable after capture.
unsafe impl Send for CapturedVideo {}

/// Retain a delegate-delivered sample buffer's pixel buffer and read its
/// geometry / format / backing, ready to queue for the element's run loop.
pub(crate) fn captured_video_from_sample(sample_buffer: &CMSampleBuffer) -> Option<CapturedVideo> {
    // SAFETY: the sample buffer is valid for the delegate callback; the image
    // buffer is retained (+1) by the accessor, keeping it alive past the
    // delegate's scope as Apple's docs require.
    let image = unsafe { sample_buffer.image_buffer() }?;
    // A CVImageBufferRef IS a CVPixelBufferRef for video output.
    // SAFETY: same-representation CF types; the retain moves over.
    let buf: CFRetained<CVPixelBuffer> = unsafe { CFRetained::cast_unchecked(image) };
    let width = CVPixelBufferGetWidth(&buf) as u32;
    let height = CVPixelBufferGetHeight(&buf) as u32;
    let pixel_format = CVPixelBufferGetPixelFormatType(&buf);
    let io_surface_backed = CVPixelBufferGetIOSurface(Some(&buf)).is_some();
    Some(CapturedVideo {
        buf,
        width,
        height,
        pixel_format,
        io_surface_backed,
    })
}

// screencapturekit stops delivering when an app holds many of its surfaces
const VIDEO_QUEUE_DEPTH: usize = 4;

pub(crate) fn video_queue() -> (QueueSender<CapturedVideo>, QueueReceiver<CapturedVideo>) {
    device_queue(VIDEO_QUEUE_DEPTH)
}

#[derive(Debug)]
pub(crate) struct VideoCaptureSettings {
    pub(crate) clock_sync: Option<ClockSync>,
    // 0 for a screen, which is delivered as it is shown
    pub(crate) period_ns: u64,
    pub(crate) frame_limit: u64,
    pub(crate) cv_output: bool,
}

pub(crate) async fn run_video_capture(
    receiver: QueueReceiver<CapturedVideo>,
    settings: VideoCaptureSettings,
    out: &mut dyn OutputSink,
    stop_device: impl FnOnce(),
) -> Result<u64, G2gError> {
    let mut timeline = VideoCaptureTimeline::new(settings.clock_sync, settings.period_ns);
    let cv_output = settings.cv_output;
    run_device_queue(
        receiver,
        settings.frame_limit,
        out,
        stop_device,
        |delivered, sequence| {
            let timing = timeline.stamp(Some(delivered.delivered_at_ns), delivered.queued_ns());
            Ok(Some(Frame {
                domain: captured_domain(delivered.item, cv_output)?,
                timing: FrameTiming {
                    // unchanged screens send no frames, so the gap before a frame is not its duration
                    duration_ns: 0,
                    ..timing
                },
                sequence,
                meta: Default::default(),
            }))
        },
    )
    .await
}

fn captured_domain(captured: CapturedVideo, cv_output: bool) -> Result<MemoryDomain, G2gError> {
    if cv_output {
        let pointer = CFRetained::as_ptr(&captured.buf).as_ptr() as u64;
        return Ok(MemoryDomain::CvPixelBuffer(OwnedCvPixelBuffer::new(
            pointer,
            captured.width,
            captured.height,
            captured.pixel_format,
            captured.io_surface_backed,
            Arc::new(CvBufferOwner(captured.buf)),
        )));
    }
    let (width, height) = (captured.width as usize, captured.height as usize);
    let packed = pack_nv12_locked(&captured.buf, width, height)
        .ok_or(G2gError::Hardware(HardwareError::Other))?;
    Ok(MemoryDomain::System(SystemSlice::from_boxed(packed)))
}
