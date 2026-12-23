// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Pipeline message bus.
//!
//! A pipeline-level channel for asynchronous out-of-band messages: elements
//! notify the application of lifecycle events (EOS, errors, warnings) or
//! custom signals without holding a back-reference to it (design/runtime.md).
//! Many elements produce, one application consumes — a thin **mp-sc** wrapper
//! over the runtime channel ([`crate::runtime::bounded`]).
//!
//! Posting is non-blocking by default (`try_post`): a control message must
//! never stall an element on the data path. The application drains with
//! `try_recv` (non-blocking) or `recv` (awaiting).

use alloc::sync::Arc;

use spin::Mutex;

use crate::error::G2gError;
use crate::runtime::solver::NegotiationFailure;
use crate::runtime::{bounded, Receiver, Sender};
use crate::state::PipelineState;
use crate::tag::TagList;

/// An out-of-band message from an element to the application.
// Not `Eq`: `StreamCollection` carries `Caps`, which is only `PartialEq` (its
// geometry / rate placeholders are not totally ordered). `PartialEq` is enough
// for the bus (assert_eq! in tests, direct comparison); nothing keys on it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum BusMessage {
    /// A new stream has started: posted by the runner's source arm before the
    /// source produces any data, one per source (the GStreamer
    /// `GST_MESSAGE_STREAM_START` analog). Brackets a stream with the
    /// matching [`Eos`](BusMessage::Eos) so an application can track stream
    /// lifetime (e.g. reset per-stream UI on each start).
    StreamStart,
    /// End of stream: posted once by the runner when every arm has ended
    /// without error, so every sink has taken its EOS (the GStreamer
    /// `GST_MESSAGE_EOS` analog), and by any element that observes one itself.
    Eos,
    /// An informational, non-error notification (the GStreamer
    /// `GST_MESSAGE_INFO` analog), the third severity below
    /// [`Warning`](BusMessage::Warning) and [`Error`](BusMessage::Error). Carries
    /// a human-readable message. Posted by elements or the application for
    /// progress / status that is not a problem (a reconnect, a fallback taken),
    /// so it never tears the pipeline down.
    Info(alloc::string::String),
    /// Fatal error; the application should tear the pipeline down.
    Error(G2gError),
    /// The fatal error that ended a run, named with the element instance that
    /// raised it. [`G2gError`] carries no element identity and the runner only
    /// logged the name, which a program cannot act on; an application that wants
    /// to react per element (retrying an auto-plugged decode with a different
    /// decoder) reads this. Posted once, alongside the error the runner returns.
    ElementError {
        /// The failing element's instance name, as the runner assigned it.
        element: alloc::string::String,
        error: G2gError,
    },
    /// Non-fatal condition worth surfacing.
    Warning(G2gError),
    /// A caps negotiation failed, carrying the structured
    /// [`NegotiationFailure`] that names *which* link conflicted on *what*.
    /// The runner still returns the (opaque) `G2gError::CapsMismatch` to its
    /// caller; this preserves the detail the error type can't, so the
    /// application can report the offending element pair.
    NegotiationFailed(NegotiationFailure),
    /// The pipeline's lifecycle state changed. Posted by
    /// [`StateController::set_state`](crate::runtime::StateController) on every
    /// effective transition along the `NULL → READY → PAUSED → PLAYING` ladder.
    StateChanged {
        /// State before the change.
        old: PipelineState,
        /// State after the change.
        new: PipelineState,
    },
    /// An async state change completed: a non-live `Paused` transition
    /// finished once the sink took its preroll buffer. The GStreamer
    /// `ASYNC_DONE` analog; posted once per preroll by
    /// [`StateController::notify_prerolled`](crate::runtime::StateController).
    AsyncDone,
    /// Quality-of-service report: a sink is running behind the pipeline
    /// clock and dropped a frame that arrived too late to present. The
    /// GStreamer `GST_MESSAGE_QOS` analog. Posted by a synchronizing sink
    /// (e.g. [`SyncSink`](../../g2g_plugins/syncsink/struct.SyncSink.html)) when
    /// it drops a late frame, so the application can react (lower the source
    /// rate, simplify the pipeline) instead of silently falling behind. A sink
    /// given a report interval ([`QosTracker::set_report_interval_ns`](crate::QosTracker::set_report_interval_ns))
    /// also posts the same running stats periodically while frames flow, so the
    /// trend is visible before anything is dropped.
    Qos {
        /// Running time (PTS) of the frame this report concerns.
        running_time_ns: u64,
        /// How far past its deadline the frame was, in ns. Signed: positive is
        /// late (behind the clock), negative early.
        jitter_ns: i64,
        /// Frames the sink has presented so far (cumulative).
        processed: u64,
        /// Frames the sink has dropped so far (cumulative, this drop included).
        dropped: u64,
    },
    /// Buffering level report: the fill percent (0-100) of a monitored
    /// link. The GStreamer `GST_MESSAGE_BUFFERING` analog. g2g has no `queue`
    /// element (per-edge `LinkPolicy` is the leaky-queue analog), so this
    /// reports the bounded link channel's own occupancy, posted by the runner's
    /// transform and sink arms for their input link when the level crosses a
    /// quartile band. An application can pause until it sees `100`, surface a
    /// "buffering..." indicator while it is low, or find which interior link
    /// starves by watching `element`.
    Buffering {
        /// Fill of the reported input link, 0 (empty / underrun) to 100 (full).
        percent: u8,
        /// Instance name of the element the reported link feeds (`<category>N`,
        /// or a launch line's `name=`). `None` when the level is a source's own
        /// prebuffer rather than a runner link.
        element: Option<alloc::string::String>,
    },
    /// Stream metadata a demuxer recovered from the container (the GStreamer
    /// `GST_MESSAGE_TAG` analog). Posted out of band so the application can read
    /// title / artist / encoder / etc. without intercepting the data path. A
    /// demuxer with a tag source (e.g. `oggdemux` parsing VorbisComment) posts
    /// it once the metadata header is parsed.
    Tag {
        /// The metadata read from the container.
        tags: TagList,
        /// The program these tags describe, for a container whose metadata is
        /// per program: an MPEG-TS `program_number`, one message per SDT service
        /// entry, so a multi-program transport stream reports each service's own
        /// name. `None` for a container with a single metadata scope
        /// (Matroska, MP4, Ogg, FLV), where the tags describe the whole stream.
        program: Option<u16>,
    },
    /// Metadata scoped to one elementary stream of a container, the stream-scoped
    /// sibling of [`Tag`](BusMessage::Tag) (which stays whole-container). Posted
    /// by a demuxer whose container tags name a track (a Matroska `Tag` whose
    /// `Targets` carries a `TagTrackUID`); `stream_id` is the id that track
    /// has in the posted [`StreamCollection`](BusMessage::StreamCollection), so
    /// the application attaches the tags to the stream it already knows.
    StreamTag {
        /// The tagged stream's id, as announced in the `StreamCollection`.
        stream_id: alloc::string::String,
        /// The tags scoped to that stream.
        tags: TagList,
    },
    /// The chapter list (table of contents) a demuxer recovered from the
    /// container, in file order (the GStreamer `GST_MESSAGE_TOC` analog).
    /// Posted out of band once the container's chapter element is parsed, like
    /// [`Tag`](BusMessage::Tag), so an application can build a chapter menu and
    /// seek to [`Chapter::start_ns`](crate::chapter::Chapter::start_ns) without
    /// intercepting the data path.
    Chapters(alloc::vec::Vec<crate::chapter::Chapter>),
    /// The elementary streams a demuxer found in the container (the GStreamer
    /// `GST_MESSAGE_STREAM_COLLECTION` analog, the data model playbin is
    /// built on). Posted out of band once the demuxer has parsed its track list,
    /// listing *every* available audio / video / text stream (its type and
    /// [`Caps`](crate::caps::Caps)) regardless of which one(s) the demuxer
    /// forwards, so the application can discover what is in the container. App
    /// driven selection among them is a follow-up.
    StreamCollection(crate::stream::StreamCollection),
    /// The set of streams a demuxer now forwards changed in response to an
    /// application selection (the GStreamer `GST_MESSAGE_STREAMS_SELECTED`
    /// analog). Carries the active stream ids (the ids from the
    /// [`StreamCollection`](BusMessage::StreamCollection)), so the app confirms
    /// which streams took effect after a
    /// [`StreamSelectController::select`](crate::runtime::StreamSelectController::select).
    StreamsSelected {
        /// The stream ids the demuxer is now forwarding.
        ids: alloc::vec::Vec<alloc::string::String>,
    },
    /// The total stream duration became known or changed (the GStreamer
    /// `GST_MESSAGE_DURATION_CHANGED` analog). Posted by the runner's
    /// source arm when a source first reports a duration
    /// ([`SourceLoop::query_duration`](crate::runtime::SourceLoop::query_duration)),
    /// so an application can refresh a seek bar's length. The value is also
    /// readable any time from the [`PipelineProgress`](crate::runtime::PipelineProgress)
    /// handle; this message is the push notification of the change.
    DurationChanged {
        /// The new total duration in nanoseconds.
        duration_ns: u64,
    },
    /// A [`SeekFlags::SEGMENT`](crate::segment::SeekFlags::SEGMENT) seek reached
    /// its `stop` (the GStreamer `GST_MESSAGE_SEGMENT_DONE` analog). Posted by
    /// [`SeekController::notify_segment_done`](crate::runtime::SeekController::notify_segment_done)
    /// when a bus is attached to the controller, at the same moment the source
    /// arms the take-once back-channel, so an application that loops a segment
    /// can drive the next loop seek from the bus instead of polling
    /// [`segment_done_count`](crate::runtime::SeekController::segment_done_count).
    SegmentDone {
        /// Stream-time position (ns) where the segment ended.
        position_ns: u64,
    },
    /// A streaming thread started or finished (the GStreamer
    /// `GST_MESSAGE_STREAM_STATUS` enter / leave analog). Only the thread-per-arm
    /// runner ([`run_graph_threaded`](crate::runtime::run_graph_threaded)) posts
    /// it, one `entered: true` before an arm's future first polls on its own OS
    /// thread and one `entered: false` when that future finishes, so an
    /// application can see how many threads the graph is really spread over and
    /// when each ends. The cooperative runner multiplexes every arm on the
    /// caller's executor and posts nothing.
    StreamStatus {
        /// `true` for the thread's enter, `false` for its leave.
        entered: bool,
        /// Identifies the OS thread the arm runs on: a hash of its
        /// `std::thread::ThreadId`, since the id itself has no stable numeric
        /// form. Only equality is meaningful, so an enter pairs with its leave.
        thread_id: u64,
    },
    /// The elected pipeline clock lost the reference it disciplines to (the
    /// GStreamer `GST_MESSAGE_CLOCK_LOST` analog): a PTP clock whose master went
    /// away, say. The runner posts it once per loss, having polled
    /// [`PipelineClock::healthy`](crate::PipelineClock::healthy) on the elected
    /// clock, then re-elects over the candidates that are still healthy and
    /// retargets every sink's [`ClockSync`](crate::ClockSync) at the winner. The
    /// application does not have to act; this says the timeline it was
    /// synchronising to is no longer the one it started with.
    ClockLost,
    /// Application-defined signal carrying an opaque code.
    Custom(u64),
    /// A restarting source reported its state, gst `fallbacksrc`'s
    /// read-only `status` property and its `application/x-fallbacksrc-stats`
    /// structure. Posted on the bus rather than read back off the element,
    /// because a source arm owns its element for the whole run and so cannot
    /// answer a property read mid-run.
    SourceRestart {
        /// The reporting source's instance name, a human label for logs and
        /// telemetry. Not the discriminator: a launch line's `name=` chooses it.
        element: alloc::string::String,
        /// Which of a `fallbacksrc`'s two sources this is, the field to key on.
        /// `None` for a restarting source built directly from Rust rather than
        /// by the launch keyword. Replaces gst's separate `num-retry` /
        /// `num-fallback-retry` field pairs.
        role: Option<crate::runtime::FallbackSourceRole>,
        /// What the source is doing now.
        status: SourceRestartStatus,
        /// Rebuilds this source has attempted so far, gst's `num-retry`. The
        /// first `Running` carries 0.
        retries: u64,
        /// Why the previous life ended, gst's `last-retry-reason`. `Some` on
        /// `Retrying` and on a `Stopped` a spent retry budget caused; `None` on
        /// `Running` and on a `Stopped` a clean end of stream caused.
        reason: Option<SourceRestartReason>,
    },
    /// One metadata record a `metasink` wrote, as the JSON line it went to the
    /// file as: the frame's pts in seconds plus its detections, JSON blobs or
    /// text. Posted per record so a tool reading the bus (`g2g-mcp`) sees the
    /// pipeline's results as they happen, without reading the file back.
    MetadataRecord {
        /// The posting sink's instance name.
        element: alloc::string::String,
        /// The JSON line.
        record: alloc::string::String,
    },
    /// A [`GraphMutator`](crate::runtime::GraphMutator) operation landed or
    /// was refused, for whoever watches the graph besides the caller that got
    /// the same answer back: a dashboard following the topology, a tool
    /// logging what changed. Posted once per operation, reads excluded.
    GraphMutated {
        operation: crate::runtime::MutationKind,
        /// The instance name the operation addressed: the splice position, the
        /// element replaced or removed, the tee or muxer grown.
        node: alloc::string::String,
        /// The instance names the operation created, in stream order (none
        /// for a remove or a property set), or why it was refused.
        outcome: Result<alloc::vec::Vec<alloc::string::String>, crate::runtime::MutationError>,
    },
    FrameIdentity {
        element: alloc::string::String,
        stats: crate::frame_identity::FrameIdentityStats,
    },
    Checksum {
        element: alloc::string::String,
        pts_ns: u64,
        digest: alloc::string::String,
    },
    // gst udpsrc's `GstUDPSrcTimeout` element message, posted again each time the wait repeats
    ReceiveTimeout {
        element: alloc::string::String,
        timeout_ns: u64,
    },
    // gst level's element message: each channel's peak and RMS in dB over one interval, -inf for silence
    Level {
        element: alloc::string::String,
        // the pts of the interval's first sample
        pts_ns: u64,
        peak_db: alloc::vec::Vec<f64>,
        rms_db: alloc::vec::Vec<f64>,
    },
    // gst mpeghuimanager's `mpegh-ui-config` element message: the stream's AudioSceneConfig XML from that frame on
    MpeghUiConfig {
        element: alloc::string::String,
        pts_ns: u64,
        config: alloc::string::String,
    },
    // gst mpeghuimanager's `mpegh-ui-event-result`: an ActionEvent XML, and the UI manager's error code when it was not applied
    MpeghUiEventResult {
        element: alloc::string::String,
        pts_ns: u64,
        action_event: alloc::string::String,
        outcome: Result<(), i32>,
    },
    // gst videocompare's `videocompare` element message: how far each input after the first is from the first one's frame
    VideoCompare {
        element: alloc::string::String,
        pts_ns: u64,
        distances: alloc::vec::Vec<f64>,
    },
    // gst colordetect's `colordetect` element message, posted when the name of the dominant color changes
    ColorDetect {
        element: alloc::string::String,
        pts_ns: u64,
        // a lower case CSS color name
        dominant_color: alloc::string::String,
        // red, green and blue of each color, the dominant one first
        palette: alloc::vec::Vec<[u8; 3]>,
    },
    // gst avwait's `avwait-status` element message, posted when both streams start or stop being dropped
    AvWaitStatus {
        element: alloc::string::String,
        dropping: bool,
        running_time_ns: u64,
    },
    // gst zxing's `barcode` element message
    Barcode {
        element: alloc::string::String,
        pts_ns: u64,
        // the kind of barcode under gst's name for it, such as `QRCode` or `EAN-13`
        symbology: alloc::string::String,
        symbol: alloc::string::String,
        // the picture the barcode is in, when the element was told to attach it
        frame: Option<PostedFrame>,
    },
}

// a whole system memory picture on the bus, gst's `GstSample`
#[derive(Clone, PartialEq)]
pub struct PostedFrame {
    pub caps: crate::Caps,
    pub bytes: alloc::sync::Arc<[u8]>,
}

impl core::fmt::Debug for PostedFrame {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PostedFrame")
            .field("caps", &self.caps)
            .field("bytes", &self.bytes.len())
            .finish()
    }
}

/// What a restarting source is doing, gst `fallbacksrc`'s `status`.
/// g2g has no buffering stage on this path, so gst's `buffering` has no analog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SourceRestartStatus {
    /// A life is running: the first one, or a rebuild that came up.
    Running,
    /// The last life died and a rebuild is due.
    Retrying,
    /// The source ended, cleanly or with its retry budget spent.
    Stopped,
}

/// Why a restarting source's last life ended, gst `fallbacksrc`'s `RetryReason`.
/// gst folds `Rebuild` and `Negotiate` into one `StateChangeFailure`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SourceRestartReason {
    /// The source failed while running.
    Error,
    /// The source ended and the policy asked for another life.
    Eos,
    /// The source delivered nothing for `restart-timeout`.
    Timeout,
    /// Building the replacement source failed.
    Rebuild,
    /// The replacement source refused the caps the run is configured with.
    Negotiate,
}

/// Producer end of the [`Bus`], held by elements. Cloneable so every element
/// gets its own producer; the bus closes once all handles drop.
#[derive(Debug, Clone)]
pub struct BusHandle {
    tx: Sender<BusMessage>,
    tap: Arc<Mutex<Option<Sender<BusMessage>>>>,
}

const TAP_DEPTH: usize = 256;

impl BusHandle {
    /// Post without blocking. Returns `false` if the bus is full or closed —
    /// control messages must never stall an element, so a full bus drops the
    /// message rather than applying backpressure.
    pub fn try_post(&self, message: BusMessage) -> bool {
        self.copy_to_tap(&message);
        self.tx.try_send(message).is_ok()
    }

    /// Post, awaiting capacity. `Shutdown` if the bus (its [`Bus`]) is gone.
    pub async fn post(&self, message: BusMessage) -> Result<(), G2gError> {
        self.copy_to_tap(&message);
        self.tx.send(message).await.map_err(|_| G2gError::Shutdown)
    }

    fn copy_to_tap(&self, message: &BusMessage) {
        let tap = self.tap.lock().clone();
        if let Some(tap) = tap {
            let _ = tap.try_send(message.clone());
        }
    }

    pub fn subscribe(&self) -> Option<Bus> {
        let mut tap = self.tap.lock();
        if tap
            .as_ref()
            .is_some_and(|subscribed| !subscribed.is_closed())
        {
            return None;
        }
        let (copies, rx) = bounded(TAP_DEPTH);
        *tap = Some(copies);
        Some(Bus { rx })
    }
}

/// Consumer end of the pipeline bus, held by the application.
#[derive(Debug)]
pub struct Bus {
    rx: Receiver<BusMessage>,
}

impl Bus {
    /// Build a bus with a bounded backlog and its first producer handle.
    /// Clone the handle to hand producers to more elements.
    pub fn new(capacity: usize) -> (Bus, BusHandle) {
        let (tx, rx) = bounded::<BusMessage>(capacity);
        let tap = Arc::new(Mutex::new(None));
        (Bus { rx }, BusHandle { tx, tap })
    }

    /// Non-blocking drain of one message; `None` when empty.
    pub fn try_recv(&self) -> Option<BusMessage> {
        self.rx.try_recv()
    }

    /// Await the next message; `None` once every handle has dropped and the
    /// backlog is drained.
    pub async fn recv(&self) -> Option<BusMessage> {
        self.rx.recv().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::future::Future;

    /// Single-poll block_on; the bus futures here resolve immediately.
    fn block_on<F: Future>(fut: F) -> F::Output {
        use core::task::{Context, Poll, Waker};
        let mut cx = Context::from_waker(Waker::noop());
        match core::pin::pin!(fut).poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("bus::tests::block_on saw Pending"),
        }
    }

    #[test]
    fn try_post_then_try_recv_is_fifo() {
        let (bus, handle) = Bus::new(4);
        assert!(handle.try_post(BusMessage::Custom(1)));
        assert!(handle.try_post(BusMessage::Eos));
        assert_eq!(bus.try_recv(), Some(BusMessage::Custom(1)));
        assert_eq!(bus.try_recv(), Some(BusMessage::Eos));
        assert_eq!(bus.try_recv(), None);
    }

    #[test]
    fn try_post_drops_on_full() {
        let (_bus, handle) = Bus::new(1);
        assert!(handle.try_post(BusMessage::Custom(1)));
        assert!(
            !handle.try_post(BusMessage::Custom(2)),
            "full bus drops the message"
        );
    }

    #[test]
    fn one_subscriber_at_a_time_gets_a_copy_of_every_post() {
        let (bus, handle) = Bus::new(4);
        let tap = handle.subscribe().expect("the first subscriber");
        assert!(handle.clone().subscribe().is_none());
        assert!(handle.try_post(BusMessage::Custom(1)));
        assert_eq!(bus.try_recv(), Some(BusMessage::Custom(1)));
        assert_eq!(tap.try_recv(), Some(BusMessage::Custom(1)));

        drop(tap);
        let tap = handle.subscribe().expect("the subscription ended");
        block_on(handle.post(BusMessage::Custom(2))).expect("the bus is open");
        assert_eq!(tap.try_recv(), Some(BusMessage::Custom(2)));
    }

    #[test]
    fn try_recv_none_when_empty() {
        let (bus, _handle) = Bus::new(2);
        assert_eq!(bus.try_recv(), None);
    }

    #[test]
    fn recv_none_after_all_handles_drop_and_drained() {
        let (bus, handle) = Bus::new(2);
        handle.try_post(BusMessage::Error(G2gError::Shutdown));
        drop(handle);
        assert_eq!(
            block_on(bus.recv()),
            Some(BusMessage::Error(G2gError::Shutdown))
        );
        assert_eq!(block_on(bus.recv()), None, "closed and drained");
    }

    #[test]
    fn async_post_and_recv_round_trip() {
        let (bus, handle) = Bus::new(2);
        block_on(handle.post(BusMessage::Custom(9))).unwrap();
        assert_eq!(block_on(bus.recv()), Some(BusMessage::Custom(9)));
    }

    #[test]
    fn info_and_stream_start_round_trip() {
        let (bus, handle) = Bus::new(4);
        handle.try_post(BusMessage::StreamStart);
        handle.try_post(BusMessage::Info(alloc::string::String::from(
            "reconnecting",
        )));
        assert_eq!(bus.try_recv(), Some(BusMessage::StreamStart));
        match bus.try_recv() {
            Some(BusMessage::Info(s)) => assert_eq!(s, "reconnecting"),
            other => panic!("expected Info, got {other:?}"),
        }
    }
}
