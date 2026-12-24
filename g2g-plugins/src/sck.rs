// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! ScreenCaptureKit display capture.
//!
//! [`ScreenCaptureSrc`] is a `SourceLoop` source that captures the main
//! display as NV12 frames through an `SCStream`: shareable-content lookup ->
//! `SCContentFilter` over the first display -> `SCStreamConfiguration` pinned
//! to `'420v'` at the display geometry -> an `SCStreamOutput` delegate feeding
//! the same delegate-to-run-loop handoff as the AVFoundation camera (shared in
//! `cvnv12`). Packed System NV12 by default, `cv-output` for zero-copy
//! IOSurface-backed frames.
//!
//! Screen recording is TCC permission-gated: on a denied or headless host the
//! shareable-content lookup returns nothing, surfacing as the structured
//! hardware error the CI probe asserts (real capture is validated on a Mac
//! with the permission granted).

use core::future::Future;
use core::pin::Pin;
use core::ptr::NonNull;

use std::sync::mpsc;
use std::time::Duration;

use block2::RcBlock;
use dispatch2::{DispatchQueue, DispatchRetained};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{define_class, msg_send, AllocAnyThread, DefinedClass};
use objc2_core_media::CMSampleBuffer;
use objc2_foundation::{NSArray, NSError, NSObject, NSObjectProtocol};
use objc2_screen_capture_kit::{
    SCContentFilter, SCShareableContent, SCStream, SCStreamConfiguration, SCStreamOutput,
    SCStreamOutputType, SCWindow,
};

use g2g_core::query::LatencyReport;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ClockSync, ConfigureOutcome, Dim, G2gError, HardwareError,
    Interlace, OutputSink, PropError, PropKind, PropValue, PropertySpec, Rate, RawVideoFormat,
};

use crate::capturequeue::{IdleWatchdog, QueueReceiver, QueueSender, DEVICE_IDLE_LIMIT};
use crate::cvcapture::{
    captured_video_from_sample, run_video_capture, video_queue, CapturedVideo, VideoCaptureSettings,
};
use crate::cvnv12::K_CV_PIXEL_FORMAT_420V;

use alloc::boxed::Box;

const NOMINAL_FPS: u32 = 30;
const SHAREABLE_CONTENT_TIMEOUT: Duration = Duration::from_secs(5);

fn hw() -> G2gError {
    G2gError::Hardware(HardwareError::Other)
}

/// A retained ObjC pointer crossing the completion-block boundary as a plain
/// integer (the block runs on an arbitrary queue).
struct RetainedPtr(usize);
// SAFETY: carries ownership of one retain; the receiver adopts it exactly once.
unsafe impl Send for RetainedPtr {}

struct OutputIvars {
    sender: QueueSender<CapturedVideo>,
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements; no Drop impl.
    #[unsafe(super(NSObject))]
    #[name = "G2gSckStreamOutput"]
    #[ivars = OutputIvars]
    struct StreamOutput;

    unsafe impl NSObjectProtocol for StreamOutput {}

    unsafe impl SCStreamOutput for StreamOutput {
        #[unsafe(method(stream:didOutputSampleBuffer:ofType:))]
        unsafe fn stream_did_output_sample_buffer_of_type(
            &self,
            _stream: &SCStream,
            sample_buffer: &CMSampleBuffer,
            of_type: SCStreamOutputType,
        ) {
            if of_type != SCStreamOutputType::Screen {
                return;
            }
            let Some(captured) = captured_video_from_sample(sample_buffer) else {
                // ScreenCaptureKit sends imageless `SCFrameStatus.idle` buffers while the display is unchanged
                self.ivars().sender.note_alive();
                return;
            };
            self.ivars().sender.push(captured);
        }
    }
);

impl StreamOutput {
    fn new(sender: QueueSender<CapturedVideo>) -> Retained<Self> {
        let this = Self::alloc().set_ivars(OutputIvars { sender });
        // SAFETY: plain NSObject init.
        unsafe { msg_send![super(this), init] }
    }
}

/// The running stream plus everything that must stay alive with it.
struct StreamState {
    stream: Retained<SCStream>,
    sender: QueueSender<CapturedVideo>,
    _output: Retained<StreamOutput>,
    _queue: DispatchRetained<DispatchQueue>,
    width: u32,
    height: u32,
}

impl Drop for StreamState {
    fn drop(&mut self) {
        // SAFETY: live stream; a fire-and-forget stop (no completion handler).
        unsafe { self.stream.stopCaptureWithCompletionHandler(None) };
    }
}

impl core::fmt::Debug for StreamState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamState")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

/// Fetch the shareable content synchronously (the API is completion-block
/// only). `None` means denied screen-recording permission or no display.
fn shareable_content() -> Option<Retained<SCShareableContent>> {
    let (tx, rx) = mpsc::channel::<Option<RetainedPtr>>();
    let block = RcBlock::new(
        move |content: *mut SCShareableContent, _error: *mut NSError| {
            let ptr = NonNull::new(content).map(|p| {
                // SAFETY: retain inside the callback so the pointer stays valid
                // past it; the receiver adopts this +1.
                let retained = unsafe { Retained::retain(p.as_ptr()) }.expect("non-null");
                RetainedPtr(Retained::into_raw(retained) as usize)
            });
            let _ = tx.send(ptr);
        },
    );
    // SAFETY: the block is valid for the call; ScreenCaptureKit copies it.
    unsafe { SCShareableContent::getShareableContentWithCompletionHandler(&block) };
    let ptr = rx.recv_timeout(SHAREABLE_CONTENT_TIMEOUT).ok()??;
    // SAFETY: adopts the +1 the block took.
    Some(unsafe { Retained::from_raw(ptr.0 as *mut SCShareableContent) }.expect("non-null"))
}

/// Captures the main display as NV12 frames.
///
/// # Example
///
/// ```ignore
/// use g2g_plugins::sck::ScreenCaptureSrc;
///
/// let source = ScreenCaptureSrc::new(120).with_cv_output();
/// ```
#[derive(Debug)]
pub struct ScreenCaptureSrc {
    target_buffers: u64,
    /// Emit retained IOSurface-backed `CVPixelBuffer`s (the zero-copy
    /// domain) instead of packing NV12 to system memory.
    cv_output: bool,
    state: Option<StreamState>,
    receiver: Option<QueueReceiver<CapturedVideo>>,
    configured: bool,
    clock_sync: Option<ClockSync>,
}

// SAFETY: the ObjC objects are used on the element's owning task only (the
// platform elements' single-thread-executor contract); the delegate hands
// frames over through the mutex-guarded shared queue.
unsafe impl Send for ScreenCaptureSrc {}

impl ScreenCaptureSrc {
    /// A display-capture source emitting `target_buffers` frames then EOS
    /// (`u64::MAX` = capture until stopped). Also settable as the `num-buffers`
    /// property.
    pub fn new(target_buffers: u64) -> Self {
        Self {
            target_buffers,
            cv_output: false,
            state: None,
            receiver: None,
            configured: false,
            clock_sync: None,
        }
    }

    /// Emit zero-copy `CvPixelBuffer` frames (display -> Metal with no CPU
    /// copy). Also settable as the `cv-output` property.
    pub fn with_cv_output(mut self) -> Self {
        self.cv_output = true;
        self
    }

    /// Open the stream (if not already) and report the display geometry as the
    /// produced caps; the rate is nominal (the display paces itself).
    fn ensure_open(&mut self) -> Result<Caps, G2gError> {
        if let Some(st) = &self.state {
            return Ok(nv12_caps(st.width, st.height));
        }
        let content = shareable_content().ok_or_else(hw)?;
        // SAFETY: live content object.
        let displays = unsafe { content.displays() };
        let display = displays.iter().next().ok_or_else(hw)?;
        // SAFETY: live display; the CGDisplay-sized ints are positive.
        let (width, height) = unsafe {
            (
                display.width().max(2) as u32,
                display.height().max(2) as u32,
            )
        };
        // Even dims for NV12 chroma subsampling.
        let (width, height) = (width & !1, height & !1);

        let (sender, receiver) = video_queue();
        // SAFETY: plain object construction with live arguments.
        let state = unsafe {
            let excluded = NSArray::<SCWindow>::from_slice(&[]);
            let filter = SCContentFilter::initWithDisplay_excludingWindows(
                SCContentFilter::alloc(),
                &display,
                &excluded,
            );
            let config = SCStreamConfiguration::new();
            config.setWidth(width as usize);
            config.setHeight(height as usize);
            config.setPixelFormat(K_CV_PIXEL_FORMAT_420V);

            let stream = SCStream::initWithFilter_configuration_delegate(
                SCStream::alloc(),
                &filter,
                &config,
                None,
            );
            let queue = DispatchQueue::new("g2g.screencapturesrc", None);
            let output = StreamOutput::new(sender.clone());
            stream
                .addStreamOutput_type_sampleHandlerQueue_error(
                    ProtocolObject::from_ref(&*output),
                    SCStreamOutputType::Screen,
                    Some(&queue),
                )
                .map_err(|_| hw())?;
            // Fire-and-forget start: a failed start delivers no frames and the
            // idle watchdog surfaces it.
            stream.startCaptureWithCompletionHandler(None);
            StreamState {
                stream,
                sender,
                _output: output,
                _queue: queue,
                width,
                height,
            }
        };
        self.state = Some(state);
        self.receiver = Some(receiver);
        Ok(nv12_caps(width, height))
    }
}

fn nv12_caps(w: u32, h: u32) -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Nv12,
        width: Dim::Fixed(w),
        height: Dim::Fixed(h),
        framerate: Rate::Fixed(NOMINAL_FPS << 16),
        interlace: Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::SQUARE,
    }
}

impl SourceLoop for ScreenCaptureSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(g2g_core::caps::fps_period_ns(NOMINAL_FPS), None)
    }

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(self.ensure_open())
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        let caps = self.ensure_open();
        core::future::ready(caps.map(|c| CapsConstraint::Produces(CapsSet::one(c))))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.ensure_open()?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    /// The capture geometry comes from the display, so it is reported as caps
    /// rather than offered as a knob; `num-buffers` matches gst `basesrc`.
    fn properties(&self) -> &'static [PropertySpec] {
        const PROPS: &[PropertySpec] = &[
            PropertySpec::new(
                "cv-output",
                PropKind::Bool,
                "emit retained IOSurface-backed CVPixelBuffers (zero-copy) instead of packed NV12",
            )
            .with_default("false"),
            crate::numbuffers::num_buffers_property("frames to emit then EOS (-1 = forever)"),
        ];
        PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "cv-output" => {
                self.cv_output = value.as_bool().ok_or(PropError::Type)?;
            }
            "num-buffers" => crate::numbuffers::set_num_buffers(&mut self.target_buffers, &value)?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "cv-output" => Some(PropValue::Bool(self.cv_output)),
            "num-buffers" => Some(crate::numbuffers::get_num_buffers(self.target_buffers)),
            _ => None,
        }
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let receiver = self.receiver.take().ok_or(G2gError::NotConfigured)?;
            let state = self.state.take().ok_or(G2gError::NotConfigured)?;
            let watchdog = IdleWatchdog::spawn(state.sender.clone(), DEVICE_IDLE_LIMIT)?;
            let stop_device = move || {
                watchdog.stop();
                drop(state);
            };
            let settings = VideoCaptureSettings {
                clock_sync: self.clock_sync.clone(),
                period_ns: 0,
                frame_limit: self.target_buffers,
                cv_output: self.cv_output,
            };
            run_video_capture(receiver, settings, out, stop_device).await
        })
    }
}
