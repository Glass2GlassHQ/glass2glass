// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::poll_fn;
use core::task::{Poll, Waker};

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use g2g_core::frame::Frame;
use g2g_core::metrics::monotonic_ns;
use g2g_core::{G2gError, OutputSink, PipelinePacket};

#[derive(Debug)]
pub(crate) struct Delivered<T> {
    pub(crate) item: T,
    pub(crate) delivered_at_ns: u64,
}

impl<T> Delivered<T> {
    pub(crate) fn queued_ns(&self) -> u64 {
        monotonic_ns().saturating_sub(self.delivered_at_ns)
    }
}

struct QueueState<T> {
    waiting: VecDeque<Delivered<T>>,
    depth: usize,
    // counts pushes and `note_alive` calls
    #[cfg(any(test, target_os = "macos"))]
    signs_of_life: u64,
    waker: Option<Waker>,
    senders: usize,
    receiver_dropped: bool,
    failure: Option<G2gError>,
}

// a full queue drops its oldest item, as gst audiobasesrc skips ahead when downstream lags
pub(crate) struct QueueSender<T>(Arc<Mutex<QueueState<T>>>);

pub(crate) struct QueueReceiver<T>(Arc<Mutex<QueueState<T>>>);

pub(crate) fn device_queue<T>(depth: usize) -> (QueueSender<T>, QueueReceiver<T>) {
    let state = Arc::new(Mutex::new(QueueState {
        waiting: VecDeque::with_capacity(depth),
        depth,
        #[cfg(any(test, target_os = "macos"))]
        signs_of_life: 0,
        waker: None,
        senders: 1,
        receiver_dropped: false,
        failure: None,
    }));
    (QueueSender(Arc::clone(&state)), QueueReceiver(state))
}

impl<T> core::fmt::Debug for QueueSender<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("QueueSender").finish_non_exhaustive()
    }
}

impl<T> core::fmt::Debug for QueueReceiver<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("QueueReceiver").finish_non_exhaustive()
    }
}

fn wake(waker: Option<Waker>) {
    if let Some(waker) = waker {
        waker.wake();
    }
}

impl<T> QueueSender<T> {
    // false once the receiver is gone
    pub(crate) fn push(&self, item: T) -> bool {
        let mut state = self.0.lock().unwrap();
        if state.receiver_dropped {
            return false;
        }
        #[cfg(any(test, target_os = "macos"))]
        {
            state.signs_of_life += 1;
        }
        if state.waiting.len() == state.depth {
            state.waiting.pop_front();
        }
        state.waiting.push_back(Delivered {
            item,
            delivered_at_ns: monotonic_ns(),
        });
        let waker = state.waker.take();
        drop(state);
        wake(waker);
        true
    }

    #[cfg(any(test, feature = "pipewire", target_os = "macos", target_os = "android"))]
    pub(crate) fn fail(&self, error: G2gError) {
        let mut state = self.0.lock().unwrap();
        state.failure = Some(error);
        let waker = state.waker.take();
        drop(state);
        wake(waker);
    }

    // for a device that reports it has nothing new
    #[cfg(any(test, all(target_os = "macos", feature = "screencapture")))]
    pub(crate) fn note_alive(&self) {
        self.0.lock().unwrap().signs_of_life += 1;
    }

    #[cfg(any(test, target_os = "macos"))]
    fn signs_of_life(&self) -> u64 {
        self.0.lock().unwrap().signs_of_life
    }
}

impl<T> Clone for QueueSender<T> {
    fn clone(&self) -> Self {
        self.0.lock().unwrap().senders += 1;
        Self(Arc::clone(&self.0))
    }
}

impl<T> Drop for QueueSender<T> {
    fn drop(&mut self) {
        let mut state = self.0.lock().unwrap();
        state.senders -= 1;
        let waker = state.waker.take();
        drop(state);
        wake(waker);
    }
}

impl<T> QueueReceiver<T> {
    async fn next(&mut self) -> Result<Option<Delivered<T>>, G2gError> {
        poll_fn(|cx| {
            let mut state = self.0.lock().unwrap();
            if let Some(delivered) = state.waiting.pop_front() {
                return Poll::Ready(Ok(Some(delivered)));
            }
            if let Some(error) = state.failure.take() {
                return Poll::Ready(Err(error));
            }
            if state.senders == 0 {
                return Poll::Ready(Ok(None));
            }
            state.waker = Some(cx.waker().clone());
            Poll::Pending
        })
        .await
    }
}

impl<T> Drop for QueueReceiver<T> {
    fn drop(&mut self) {
        let mut state = self.0.lock().unwrap();
        state.receiver_dropped = true;
        state.waiting.clear();
    }
}

// pushes Eos only if downstream is still open, after stop_device has run
pub(crate) async fn run_device_queue<T>(
    mut receiver: QueueReceiver<T>,
    // u64::MAX for no limit
    frame_limit: u64,
    out: &mut dyn OutputSink,
    stop_device: impl FnOnce(),
    mut frame_of: impl FnMut(Delivered<T>, u64) -> Result<Option<Frame>, G2gError>,
) -> Result<u64, G2gError> {
    let mut sequence = 0u64;
    let mut downstream_open = true;
    let mut failure = None;
    while sequence < frame_limit {
        let frame = match receiver.next().await {
            Ok(Some(delivered)) => frame_of(delivered, sequence),
            Ok(None) => break,
            Err(error) => Err(error),
        };
        let frame = match frame {
            Ok(Some(frame)) => frame,
            Ok(None) => continue,
            Err(error) => {
                failure = Some(error);
                break;
            }
        };
        if out.push(PipelinePacket::DataFrame(frame)).await.is_err() {
            downstream_open = false;
            break;
        }
        sequence += 1;
    }

    drop(receiver);
    stop_device();

    if let Some(error) = failure {
        return Err(error);
    }
    if downstream_open {
        out.push(PipelinePacket::Eos).await?;
    }
    Ok(sequence)
}

#[cfg(all(
    target_os = "macos",
    any(
        feature = "coreaudio",
        feature = "avfoundation",
        feature = "screencapture"
    )
))]
pub(crate) const DEVICE_IDLE_LIMIT: std::time::Duration = std::time::Duration::from_secs(3);

// fails the queue when the device gives no sign of life for `idle_limit`
#[cfg(any(test, target_os = "macos"))]
#[derive(Debug)]
pub(crate) struct IdleWatchdog {
    stop: Arc<core::sync::atomic::AtomicBool>,
    thread: std::thread::JoinHandle<()>,
}

#[cfg(any(test, target_os = "macos"))]
impl IdleWatchdog {
    pub(crate) fn spawn<T: Send + 'static>(
        sender: QueueSender<T>,
        idle_limit: std::time::Duration,
    ) -> Result<Self, G2gError> {
        use core::sync::atomic::{AtomicBool, Ordering};
        use g2g_core::HardwareError;
        use std::time::Instant;

        const CHECKS_PER_LIMIT: u32 = 3;
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name(alloc::string::String::from("g2g-capture-watchdog"))
            .spawn(move || {
                let mut seen = sender.signs_of_life();
                let mut last_progress = Instant::now();
                while !thread_stop.load(Ordering::Acquire) {
                    std::thread::park_timeout(idle_limit / CHECKS_PER_LIMIT);
                    let signs_of_life = sender.signs_of_life();
                    if signs_of_life != seen {
                        seen = signs_of_life;
                        last_progress = Instant::now();
                    } else if last_progress.elapsed() >= idle_limit {
                        sender.fail(G2gError::Hardware(HardwareError::Other));
                        return;
                    }
                }
            })
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        Ok(Self { stop, thread })
    }

    pub(crate) fn stop(self) {
        self.stop.store(true, core::sync::atomic::Ordering::Release);
        self.thread.thread().unpark();
        let _ = self.thread.join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;
    use core::task::Context;
    use g2g_core::runtime::block_on;
    use g2g_core::{FrameTiming, PushOutcome};
    use std::time::Duration;

    const DEPTH: usize = 4;

    #[derive(Default)]
    struct Collected {
        items: Vec<u8>,
        ended: bool,
    }

    impl OutputSink for Collected {
        fn poll_push(
            &mut self,
            _cx: &mut Context<'_>,
            packet: &mut Option<PipelinePacket>,
        ) -> Poll<Result<PushOutcome, G2gError>> {
            match packet.take().expect("a packet") {
                PipelinePacket::DataFrame(frame) => {
                    self.items.extend(frame.domain.as_system_slice().unwrap());
                }
                PipelinePacket::Eos => self.ended = true,
                other => panic!("{other:?}"),
            }
            Poll::Ready(Ok(PushOutcome::Accepted))
        }
    }

    fn collect(
        receiver: QueueReceiver<u8>,
        stop_device: impl FnOnce(),
    ) -> (Result<u64, G2gError>, Collected) {
        let mut sink = Collected::default();
        let run = run_device_queue(
            receiver,
            u64::MAX,
            &mut sink,
            stop_device,
            |delivered, sequence| {
                let bytes = alloc::vec![delivered.item];
                let timing = FrameTiming::default();
                Ok(Some(Frame::from_system_bytes(bytes, timing, sequence)))
            },
        );
        let result = block_on(run);
        (result, sink)
    }

    #[test]
    fn a_device_ahead_of_the_pipeline_leaves_only_its_newest_items() {
        let (sender, receiver) = device_queue(DEPTH);
        for item in 0..10 {
            assert!(sender.push(item));
        }
        drop(sender);
        let (result, sink) = collect(receiver, || {});
        assert_eq!(result, Ok(DEPTH as u64));
        assert_eq!(sink.items, [6, 7, 8, 9]);
        assert!(sink.ended);
    }

    #[test]
    fn an_item_that_waited_reports_how_long() {
        const WAIT: Duration = Duration::from_millis(50);
        let (sender, mut receiver) = device_queue(DEPTH);
        let before_ns = monotonic_ns();
        assert!(sender.push(1));
        let after_ns = monotonic_ns();
        std::thread::sleep(WAIT);
        let delivered = block_on(receiver.next()).unwrap().expect("an item");
        assert!((before_ns..=after_ns).contains(&delivered.delivered_at_ns));
        assert!(delivered.queued_ns() >= WAIT.as_nanos() as u64);
    }

    #[test]
    fn an_item_that_makes_no_frame_ends_the_run_and_stops_the_device() {
        let (sender, receiver) = device_queue(DEPTH);
        assert!(sender.push(1));
        let mut stopped = false;
        let mut sink = Collected::default();
        let run = run_device_queue(
            receiver,
            u64::MAX,
            &mut sink,
            || stopped = true,
            |_, _| Err(G2gError::CapsMismatch),
        );
        assert_eq!(block_on(run), Err(G2gError::CapsMismatch));
        assert!(stopped);
        assert!(!sink.ended);
        assert!(!sender.push(2), "the device side sees the end");
    }

    #[test]
    fn only_a_silent_device_fails() {
        const IDLE_LIMIT: Duration = Duration::from_millis(500);
        let (sender, receiver) = device_queue(DEPTH);
        let watchdog = IdleWatchdog::spawn(sender.clone(), IDLE_LIMIT).expect("thread");
        let device = std::thread::spawn(move || {
            for _ in 0..20 {
                std::thread::sleep(IDLE_LIMIT / 10);
                sender.note_alive();
            }
            assert!(sender.push(7));
            sender
        });
        let (result, sink) = collect(receiver, || watchdog.stop());
        assert!(matches!(result, Err(G2gError::Hardware(_))), "{result:?}");
        assert_eq!(sink.items, [7], "an unchanged screen is no failure");
        assert!(!sink.ended);
        drop(device.join().expect("device thread"));
    }
}
