// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Shared pipeline state controller.
//!
//! A cloneable handle over an atomic [`PipelineState`] plus a `Waker`
//! registry, so an application can drive `set_state(Playing)` from one task
//! while a runner's sink arm awaits flow from another. The data plane gates
//! on the sink: when the state is below `Playing`, the sink stops pulling,
//! the bounded link fills, and backpressure stalls the whole chain upstream
//! with no per-element cooperation. `Playing` opens the gate.
//!
//! **Preroll.** A non-live pipeline in `Paused` admits exactly one
//! buffer per sink (its preroll frame) and then holds; `set_state(Paused)`
//! reports `Async` and completes once the sinks preroll
//! ([`BusMessage::AsyncDone`], [`StateController::await_prerolled`]). A live
//! pipeline produces no preroll buffer: `Paused` reports `NoPreroll` and the
//! gate full-holds. Mark a pipeline live with [`StateController::set_live`].
//!
//! **DAG.** `run_graph_stateful` gates every `Sink` arm, so an arbitrary
//! topology honors the ladder. Preroll aggregates across sinks: the runner
//! calls [`StateController::expect_prerolls`] with the sink count, each sink's
//! [`StateController::notify_prerolled`] decrements it, and the async `Paused`
//! completes (one `AsyncDone`) only when the last sink prerolls. The per-sink
//! "have I prerolled" flag is the arm's own (passed to [`flow_gate`]); the
//! aggregate counter/latch is separate.
//!
//! This is the additive controller layer: the legacy runners
//! (`run_simple_pipeline`, etc.) are untouched; `run_simple_pipeline_stateful`
//! and `run_graph_stateful` opt in by taking a `&StateController`. Graceful
//! mid-stream `Null` teardown (clean source wind-down) is still open.
//!
//! [`flow_gate`]: StateController::flow_gate

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use core::task::{Context, Poll, Waker};
// `AtomicU64` from `core` does not exist on targets without native 64-bit
// atomics (thumbv7em, riscv32); take it from `portable-atomic` like `metrics.rs`,
// so the no_std embedded baseline builds (the `critical-section` feature supplies
// the fallback impl there). The other atomics are natively available.
use portable_atomic::AtomicU64;

use spin::Mutex;

use crate::bus::{BusHandle, BusMessage};
#[cfg(feature = "std")]
use crate::clock::ClockSync;
use crate::clock::{PipelineClock, PlayAnchor};
#[cfg(feature = "std")]
use crate::query::LatencyReport;
use crate::state::{PipelineState, StateChangeReturn};

struct Inner {
    state: AtomicU8,
    /// Whether the pipeline has a live source. A live pipeline produces no
    /// preroll buffer in `Paused` (the clock isn't running), so the sink does a
    /// full hold and `set_state(Paused)` reports `NoPreroll`; a non-live
    /// pipeline prerolls one buffer and reports `Async`. Set at build time via
    /// [`StateController::set_live`].
    live: AtomicBool,
    // the state is set from another process's pipeline, through an ipcpipeline element
    externally_driven: bool,
    /// Whether the pipeline has completed preroll: every sink has taken its
    /// preroll buffer (or the pipeline reached `Playing`). Reset to `false` on a
    /// transition down to `Ready`/`Null` so a later `Paused` re-prerolls.
    prerolled: AtomicBool,
    /// Number of sinks that still owe a preroll buffer before the async
    /// `Paused` transition completes. Set by [`StateController::expect_prerolls`]
    /// (the DAG runner, one per sink); defaults to `1` for the single-sink
    /// simple runner. Each [`StateController::notify_prerolled`] decrements it;
    /// the `1 -> 0` edge completes preroll.
    pending_preroll: AtomicUsize,
    /// The sink count last given to [`StateController::expect_prerolls`], kept so
    /// a transition down to `Ready`/`Null` can re-arm `pending_preroll` for a
    /// replay. Without this, the down-transition clears `prerolled` but leaves
    /// `pending_preroll` at `0`, so the next `Paused` never re-completes preroll.
    preroll_target: AtomicUsize,
    /// Preroll generation. Bumped by [`StateController::request_repreroll`]
    /// (a flushing seek while paused). A sink arm holding a stale generation
    /// re-prerolls: the `flow_gate` reopens even though the arm already took a
    /// preroll buffer this generation, so the post-flush target frame becomes the
    /// new visible preroll. Starts at `0`.
    preroll_gen: AtomicU64,
    /// Flow-gate futures parked while data must not cross. Drained and woken on
    /// every state change so they re-evaluate.
    wakers: Mutex<Vec<Waker>>,
    /// [`PrerollGate`] futures awaiting preroll completion. Woken by
    /// `notify_prerolled` and by the `Playing` transition.
    preroll_wakers: Mutex<Vec<Waker>>,
    /// Optional bus; `set_state` posts a [`BusMessage::StateChanged`] and
    /// `notify_prerolled` posts a [`BusMessage::AsyncDone`] when set.
    bus: Option<BusHandle>,
    /// Elected clock + presentation base-time anchor. Armed by the runner
    /// after clock election; `set_state(Playing)` stamps the anchor with
    /// `clock.now_ns()` (and a transition down to `Ready`/`Null` clears it), so a
    /// sink anchors presentation to the play edge rather than to runner startup
    /// or the preroll frame. `None` until armed (the non-stateful path, or a
    /// pipeline with no elected clock).
    play_anchor: Mutex<Option<(Arc<dyn PipelineClock + Send + Sync>, PlayAnchor)>>,
}

// `dyn PipelineClock` is not `Debug`, so the `play_anchor` field blocks a
// derive; report whether it is armed (and the stamped base time, if any).
impl core::fmt::Debug for Inner {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let anchor = self.play_anchor.lock().as_ref().map(|(_, a)| a.get());
        f.debug_struct("Inner")
            .field(
                "state",
                &PipelineState::from_u8(self.state.load(Ordering::Acquire)),
            )
            .field("live", &self.live.load(Ordering::Acquire))
            .field("externally_driven", &self.externally_driven)
            .field("prerolled", &self.prerolled.load(Ordering::Acquire))
            .field(
                "pending_preroll",
                &self.pending_preroll.load(Ordering::Acquire),
            )
            .field("play_anchor", &anchor)
            .finish_non_exhaustive()
    }
}

/// Cloneable controller for a pipeline's lifecycle state. Every clone shares
/// the same atomic state and waker registry (one `Arc`).
#[derive(Debug, Clone)]
pub struct StateController {
    inner: Arc<Inner>,
}

impl StateController {
    /// New controller starting in `initial`, with no bus. Non-live by default.
    pub fn new(initial: PipelineState) -> Self {
        Self::build(initial, None, false)
    }

    pub fn externally_driven(initial: PipelineState) -> Self {
        Self::build(initial, None, true)
    }

    pub fn is_externally_driven(&self) -> bool {
        self.inner.externally_driven
    }

    /// As [`StateController::new`], but `set_state` posts a
    /// [`BusMessage::StateChanged`] to `bus` on every effective transition and
    /// `notify_prerolled` posts a [`BusMessage::AsyncDone`].
    pub fn with_bus(initial: PipelineState, bus: BusHandle) -> Self {
        Self::build(initial, Some(bus), false)
    }

    fn build(initial: PipelineState, bus: Option<BusHandle>, externally_driven: bool) -> Self {
        Self {
            inner: Arc::new(Inner {
                state: AtomicU8::new(initial.as_u8()),
                live: AtomicBool::new(false),
                externally_driven,
                prerolled: AtomicBool::new(false),
                pending_preroll: AtomicUsize::new(1),
                preroll_target: AtomicUsize::new(1),
                preroll_gen: AtomicU64::new(0),
                wakers: Mutex::new(Vec::new()),
                preroll_wakers: Mutex::new(Vec::new()),
                bus,
                play_anchor: Mutex::new(None),
            }),
        }
    }

    /// Arm the `Playing`-transition presentation anchor: the runner passes
    /// the elected clock after clock election, and the returned [`PlayAnchor`] is
    /// stamped with `clock.now_ns()` on the next `set_state(Playing)` (cleared on
    /// a transition down to `Ready`/`Null`). The runner hands the same anchor to
    /// each sink via [`ClockSync::with_play_anchor`](crate::clock::ClockSync), so
    /// the sink presents the first frame at the moment streaming actually began.
    pub fn arm_play_anchor(&self, clock: Arc<dyn PipelineClock + Send + Sync>) -> PlayAnchor {
        let anchor = PlayAnchor::new();
        // If the pipeline is already `Playing` when armed (unusual; arming is a
        // startup step), stamp immediately so the anchor is never left unset.
        if self.state() == PipelineState::Playing {
            anchor.stamp(clock.now_ns());
        }
        *self.inner.play_anchor.lock() = Some((clock, anchor.clone()));
        anchor
    }

    /// Mark the pipeline live (a live source) or non-live. Set once at build
    /// time, before the run. A live pipeline does not preroll in `Paused`.
    pub fn set_live(&self, live: bool) {
        self.inner.live.store(live, Ordering::Release);
    }

    /// Whether the pipeline is marked live.
    pub fn is_live(&self) -> bool {
        self.inner.live.load(Ordering::Acquire)
    }

    /// Current state.
    pub fn state(&self) -> PipelineState {
        PipelineState::from_u8(self.inner.state.load(Ordering::Acquire))
    }

    /// Whether the pipeline is flowing.
    pub fn is_playing(&self) -> bool {
        self.state() == PipelineState::Playing
    }

    /// Whether the (non-live) sink has taken its preroll buffer, completing an
    /// async `Paused` transition.
    pub fn is_prerolled(&self) -> bool {
        self.inner.prerolled.load(Ordering::Acquire)
    }

    /// Move to `new`. Wakes every parked gate so it re-evaluates, posts
    /// `StateChanged { old, new }` (when a bus is wired), and adjusts the
    /// preroll flag for the target:
    ///
    /// - `Playing` marks prerolled (preroll is trivially satisfied) and wakes
    ///   any [`await_prerolled`](StateController::await_prerolled) waiters.
    /// - `Ready` / `Null` clear prerolled so a later `Paused` re-prerolls.
    ///
    /// Return code (on an effective transition; a no-op returns `Success`):
    /// `Paused` returns [`StateChangeReturn::NoPreroll`] when live (no preroll
    /// buffer is coming) or [`StateChangeReturn::Async`] when non-live (the
    /// change completes when the sink prerolls); every other target returns
    /// [`StateChangeReturn::Success`].
    pub fn set_state(&self, new: PipelineState) -> StateChangeReturn {
        let old = PipelineState::from_u8(self.inner.state.swap(new.as_u8(), Ordering::AcqRel));
        if old == new {
            return StateChangeReturn::Success;
        }

        // Drain under the same lock the gate registers under, so a gate that
        // read the old state and is about to park cannot miss this wake (it
        // holds the lock across its load + push; see `FlowGate`).
        let mut w = self.inner.wakers.lock();
        for waker in w.drain(..) {
            waker.wake();
        }
        drop(w);

        if let Some(bus) = &self.inner.bus {
            bus.try_post(BusMessage::StateChanged { old, new });
        }

        // Preroll bookkeeping for the target state, after `StateChanged` so a
        // `Playing` transition posts `StateChanged` then `AsyncDone`.
        match new {
            // Playing trivially satisfies preroll regardless of how many sinks
            // were still pending.
            PipelineState::Playing => {
                // M176: stamp the presentation base time at the play edge, so a
                // sink anchors to when streaming began (not startup / preroll).
                if let Some((clock, anchor)) = &*self.inner.play_anchor.lock() {
                    match anchor.get() {
                        Some(_) => anchor.resume(clock.now_ns()),
                        None => anchor.stamp(clock.now_ns()),
                    }
                }
                self.inner.pending_preroll.store(0, Ordering::Release);
                self.complete_preroll();
            }
            PipelineState::Ready | PipelineState::Null => {
                // M176: clear the anchor so the next `Playing` re-stamps rather
                // than reusing a stale epoch (a stop/replay re-bases presentation).
                if let Some((_, anchor)) = &*self.inner.play_anchor.lock() {
                    anchor.clear();
                }
                // Re-arm the preroll count alongside clearing the latch so a
                // later `Paused` can re-complete preroll; the previous cycle
                // drained `pending_preroll` to 0.
                self.inner.pending_preroll.store(
                    self.inner.preroll_target.load(Ordering::Acquire),
                    Ordering::Release,
                );
                self.inner.prerolled.store(false, Ordering::Release);
            }
            PipelineState::Paused if old == PipelineState::Playing => {
                if let Some((clock, anchor)) = &*self.inner.play_anchor.lock() {
                    anchor.pause(clock.now_ns());
                }
            }
            PipelineState::Paused => {}
        }

        match new {
            PipelineState::Paused if self.is_live() => StateChangeReturn::NoPreroll,
            PipelineState::Paused => StateChangeReturn::Async,
            _ => StateChangeReturn::Success,
        }
    }

    // false, with the state unchanged, when the run has elected no clock
    #[must_use]
    pub fn play_after(&self, delay_ns: u64) -> bool {
        match &*self.inner.play_anchor.lock() {
            Some((clock, anchor)) => anchor.stamp(clock.now_ns().saturating_add(delay_ns)),
            None => return false,
        }
        self.set_state(PipelineState::Playing);
        true
    }

    pub fn running_time_ns(&self) -> Option<u64> {
        if !self.is_playing() {
            return None;
        }
        let armed = self.inner.play_anchor.lock();
        let (clock, anchor) = armed.as_ref()?;
        let since_base = clock.now_ns().saturating_sub(anchor.get()?);
        Some(since_base.saturating_sub(anchor.paused_total_ns()))
    }

    pub fn changed_from(&self, seen: PipelineState) -> StateChange {
        StateChange {
            inner: Arc::clone(&self.inner),
            seen,
        }
    }

    /// Declare how many sinks must preroll before the async `Paused` transition
    /// completes. The DAG runner calls this once at startup (one per `Sink`
    /// node); the single-sink simple runner relies on the default of `1`.
    /// `expect_prerolls(0)` (a graph with no sinks) completes preroll at once.
    pub fn expect_prerolls(&self, sinks: usize) {
        self.inner.preroll_target.store(sinks, Ordering::Release);
        self.inner.pending_preroll.store(sinks, Ordering::Release);
        if sinks == 0 {
            self.complete_preroll();
        }
    }

    /// Re-arm preroll for a flushing seek issued while paused. The app
    /// calls this alongside a flushing [`Seek`](crate::segment::Seek) on a paused
    /// pipeline: the sinks have already prerolled and are holding (so they are not
    /// draining the links and the source is backpressured, unable to observe the
    /// seek), and a fresh `Flush` + post-seek segment are about to flow. Bumping
    /// the generation reopens each sink's `flow_gate` so it drains the stale
    /// pre-seek frames (discarded until the `Flush`), then prerolls the post-flush
    /// target frame and re-completes preroll (a fresh `AsyncDone`). A no-op once
    /// `Playing` (no async preroll there). Reuses the last
    /// [`expect_prerolls`](StateController::expect_prerolls) target.
    pub fn request_repreroll(&self) {
        if self.state() == PipelineState::Playing {
            return;
        }
        // gstreamer's flushing seek restarts running time at zero
        if let Some((_, anchor)) = &*self.inner.play_anchor.lock() {
            anchor.restart();
        }
        self.inner.preroll_gen.fetch_add(1, Ordering::AcqRel);
        self.inner.prerolled.store(false, Ordering::Release);
        self.inner.pending_preroll.store(
            self.inner.preroll_target.load(Ordering::Acquire),
            Ordering::Release,
        );
        // Wake parked flow gates so they re-evaluate against the new generation.
        let mut w = self.inner.wakers.lock();
        for waker in w.drain(..) {
            waker.wake();
        }
    }

    /// The current preroll generation. A sink arm remembers the value it
    /// last prerolled at and re-prerolls when it observes a newer one.
    pub fn preroll_generation(&self) -> u64 {
        self.inner.preroll_gen.load(Ordering::Acquire)
    }

    /// Record that *one* sink took its preroll buffer. The DAG runner's sink
    /// arms each call this after their first buffer in non-live `Paused`; the
    /// `1 -> 0` edge (the last sink) completes the pipeline preroll, waking
    /// [`await_prerolled`](StateController::await_prerolled) waiters and posting
    /// [`BusMessage::AsyncDone`] exactly once. A call once preroll is already
    /// complete is a no-op.
    pub fn notify_prerolled(&self) {
        let mut cur = self.inner.pending_preroll.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return; // already complete
            }
            match self.inner.pending_preroll.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if cur == 1 {
                        self.complete_preroll();
                    }
                    return;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Latch preroll complete: wake awaiters and post `AsyncDone` once.
    fn complete_preroll(&self) {
        if !self.inner.prerolled.swap(true, Ordering::AcqRel) {
            let mut w = self.inner.preroll_wakers.lock();
            for waker in w.drain(..) {
                waker.wake();
            }
            drop(w);
            if let Some(bus) = &self.inner.bus {
                bus.try_post(BusMessage::AsyncDone);
            }
        }
    }

    /// A future a sink arm awaits before pulling its next packet. `self_prerolled`
    /// is the arm's own "I have already taken my preroll buffer" flag (preroll
    /// is per-sink, so the arm tracks it locally, not via the aggregate latch):
    ///
    /// - `Playing` → [`Flow::Go`]; `Null` → [`Flow::Stop`].
    /// - non-live `Paused` → `Go` while `!self_prerolled` (admit this sink's one
    ///   preroll frame), then `Pending` until `Playing`.
    /// - live `Paused` / `Ready` → `Pending` (no flow).
    ///
    /// `self_gen` is the preroll generation the arm last prerolled at:
    /// when [`request_repreroll`](StateController::request_repreroll) bumps the
    /// controller's generation past it, the gate reopens (`Go`) even with
    /// `self_prerolled` set, so the arm re-prerolls the post-flush frame. Pass
    /// [`preroll_generation`](StateController::preroll_generation) at arm start.
    pub fn flow_gate(&self, self_prerolled: bool, self_gen: u64) -> FlowGate {
        FlowGate {
            inner: self.inner.clone(),
            self_prerolled,
            self_gen,
        }
    }

    /// A future that resolves once preroll has completed (or the pipeline is
    /// `Playing`). After `set_state(Paused)` returns `Async`, await this before
    /// `set_state(Playing)` to start from a prerolled sink.
    pub fn await_prerolled(&self) -> PrerollGate {
        PrerollGate {
            inner: self.inner.clone(),
        }
    }
}

#[cfg(feature = "std")]
pub(crate) fn pipeline_clock_sync(
    clock: Arc<dyn PipelineClock + Send + Sync>,
    base_time_ns: u64,
    state: Option<&StateController>,
    latency: LatencyReport,
) -> ClockSync {
    let sync = match state {
        Some(controller) => {
            let anchor = controller.arm_play_anchor(clock.clone());
            ClockSync::with_play_anchor(clock, base_time_ns, anchor)
        }
        None => ClockSync::new(clock, base_time_ns),
    };
    sync.with_path_latency(latency)
}

#[cfg(feature = "std")]
pub(crate) fn fallback_source_sync(
    state: Option<&StateController>,
    latency: LatencyReport,
) -> ClockSync {
    // gst hands live sources its system clock when no element provides one
    let clock = Arc::new(crate::clock::MonotonicClock);
    let base_time_ns = clock.now_ns();
    pipeline_clock_sync(clock, base_time_ns, state, latency)
}

/// What a sink arm should do after awaiting [`StateController::flow_gate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    /// `Playing`: pull and process the next packet.
    Go,
    /// `Null`: the pipeline is torn down; the arm should stop.
    Stop,
}

/// Future returned by [`StateController::flow_gate`]. Owns an `Arc` clone of
/// the controller's inner state so it carries no lifetime.
#[derive(Debug)]
pub struct FlowGate {
    inner: Arc<Inner>,
    self_prerolled: bool,
    self_gen: u64,
}

impl Future for FlowGate {
    type Output = Flow;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Flow> {
        match PipelineState::from_u8(self.inner.state.load(Ordering::Acquire)) {
            PipelineState::Null => return Poll::Ready(Flow::Stop),
            PipelineState::Playing => return Poll::Ready(Flow::Go),
            PipelineState::Ready | PipelineState::Paused => {}
        }
        // Hold the waker lock across the state load + park. `set_state` takes
        // the same lock to drain/wake *after* swapping the state, so either we
        // observe the new state here (and return Ready) or we park the waker
        // before `set_state` can drain it. No lost wakeup either way.
        let mut wakers = self.inner.wakers.lock();
        let go_or_park = |wakers: &mut Vec<Waker>, go: bool| {
            if go {
                Poll::Ready(Flow::Go)
            } else {
                if !wakers.iter().any(|w| w.will_wake(cx.waker())) {
                    wakers.push(cx.waker().clone());
                }
                Poll::Pending
            }
        };
        match PipelineState::from_u8(self.inner.state.load(Ordering::Acquire)) {
            PipelineState::Null => Poll::Ready(Flow::Stop),
            PipelineState::Playing => Poll::Ready(Flow::Go),
            PipelineState::Ready => go_or_park(&mut wakers, false),
            // Non-live `Paused` admits exactly one buffer per sink (its preroll
            // frame): `Go` until this arm marks itself prerolled, then park
            // until `Playing`. Live `Paused` admits nothing.
            PipelineState::Paused => {
                let live = self.inner.live.load(Ordering::Acquire);
                // Admit this arm's one preroll buffer per generation: while not
                // yet prerolled, or once a `request_repreroll` has bumped the
                // generation past the one this arm last prerolled at (M360).
                let stale_gen = self.self_gen != self.inner.preroll_gen.load(Ordering::Acquire);
                go_or_park(&mut wakers, !live && (!self.self_prerolled || stale_gen))
            }
        }
    }
}

#[derive(Debug)]
pub struct StateChange {
    inner: Arc<Inner>,
    seen: PipelineState,
}

impl Future for StateChange {
    type Output = PipelineState;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<PipelineState> {
        // `set_state` drains the wakers under this lock after swapping the state, so no change is missed
        let mut wakers = self.inner.wakers.lock();
        let now = PipelineState::from_u8(self.inner.state.load(Ordering::Acquire));
        if now != self.seen {
            return Poll::Ready(now);
        }
        if !wakers.iter().any(|w| w.will_wake(cx.waker())) {
            wakers.push(cx.waker().clone());
        }
        Poll::Pending
    }
}

/// Future returned by [`StateController::await_prerolled`]. Resolves once the
/// sink has taken its preroll buffer (or the pipeline reached `Playing`).
#[derive(Debug)]
pub struct PrerollGate {
    inner: Arc<Inner>,
}

impl Future for PrerollGate {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        // Same lock discipline as `FlowGate`: register under the lock that
        // `mark_prerolled` drains under, after swapping the flag.
        let mut wakers = self.inner.preroll_wakers.lock();
        if self.inner.prerolled.load(Ordering::Acquire) {
            Poll::Ready(())
        } else {
            if !wakers.iter().any(|w| w.will_wake(cx.waker())) {
                wakers.push(cx.waker().clone());
            }
            Poll::Pending
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::Bus;
    struct FlagWaker(Arc<AtomicBool>);

    impl alloc::task::Wake for FlagWaker {
        fn wake(self: Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    /// A waker that flips a shared flag when woken, so a test can prove the
    /// gate's parked waker is actually fired by `set_state`.
    fn flag_waker(flag: Arc<AtomicBool>) -> Waker {
        Waker::from(Arc::new(FlagWaker(flag)))
    }

    #[test]
    fn changed_from_wakes_and_resolves_on_the_next_transition() {
        let sc = StateController::new(PipelineState::Ready);
        let mut change = core::pin::pin!(sc.changed_from(PipelineState::Ready));
        let woken = Arc::new(AtomicBool::new(false));
        let waker = flag_waker(Arc::clone(&woken));
        let mut cx = Context::from_waker(&waker);
        assert_eq!(change.as_mut().poll(&mut cx), Poll::Pending);
        sc.set_state(PipelineState::Playing);
        assert!(woken.load(Ordering::SeqCst));
        assert_eq!(
            change.as_mut().poll(&mut cx),
            Poll::Ready(PipelineState::Playing)
        );
    }

    #[test]
    fn set_state_returns_reflect_preroll_model() {
        let sc = StateController::new(PipelineState::Null);
        assert_eq!(sc.state(), PipelineState::Null);
        // Non-live `Paused` is async: it completes when the sink prerolls.
        assert_eq!(
            sc.set_state(PipelineState::Paused),
            StateChangeReturn::Async
        );
        assert_eq!(sc.state(), PipelineState::Paused);
        assert!(!sc.is_playing());
        assert_eq!(
            sc.set_state(PipelineState::Playing),
            StateChangeReturn::Success
        );
        assert!(sc.is_playing());
        // A no-op transition returns Success.
        assert_eq!(
            sc.set_state(PipelineState::Playing),
            StateChangeReturn::Success
        );

        // A live pipeline produces no preroll buffer in `Paused`.
        let live = StateController::new(PipelineState::Null);
        live.set_live(true);
        assert_eq!(
            live.set_state(PipelineState::Paused),
            StateChangeReturn::NoPreroll
        );
    }

    #[test]
    fn nonlive_paused_admits_one_preroll_then_holds() {
        let sc = StateController::new(PipelineState::Paused); // non-live
        let flag = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let waker = flag_waker(flag);
        let mut cx = Context::from_waker(&waker);

        // A not-yet-prerolled arm gets `Go` (its one preroll frame).
        let mut gate = sc.flow_gate(false, 0);
        // SAFETY: `gate` pinned to the stack for this poll.
        let pinned = unsafe { Pin::new_unchecked(&mut gate) };
        assert_eq!(
            pinned.poll(&mut cx),
            Poll::Ready(Flow::Go),
            "preroll frame admitted"
        );

        // Once the arm has prerolled, the gate holds until Playing.
        let mut held = sc.flow_gate(true, 0);
        // SAFETY: pinned to the stack for this poll.
        let pinned = unsafe { Pin::new_unchecked(&mut held) };
        assert_eq!(pinned.poll(&mut cx), Poll::Pending, "holds after preroll");

        sc.set_state(PipelineState::Playing);
        // SAFETY: same pinned gate, re-polled after the transition.
        let pinned = unsafe { Pin::new_unchecked(&mut held) };
        assert_eq!(pinned.poll(&mut cx), Poll::Ready(Flow::Go));
    }

    #[test]
    fn live_paused_holds_fully_and_wakes_on_play() {
        let sc = StateController::new(PipelineState::Paused);
        sc.set_live(true);
        let flag = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let waker = flag_waker(flag.clone());
        let mut cx = Context::from_waker(&waker);

        let mut gate = sc.flow_gate(false, 0);
        // Live `Paused` admits nothing: the gate parks immediately.
        // SAFETY: `gate` pinned to the stack for the poll.
        let pinned = unsafe { Pin::new_unchecked(&mut gate) };
        assert_eq!(pinned.poll(&mut cx), Poll::Pending, "no preroll when live");
        assert!(!flag.load(Ordering::SeqCst));

        sc.set_state(PipelineState::Playing);
        assert!(
            flag.load(Ordering::SeqCst),
            "transition woke the parked gate"
        );
        // SAFETY: same pinned gate, re-polled after the wake.
        let pinned = unsafe { Pin::new_unchecked(&mut gate) };
        assert_eq!(pinned.poll(&mut cx), Poll::Ready(Flow::Go));
    }

    #[test]
    fn notify_prerolled_resolves_await_and_posts_asyncdone() {
        let (bus, handle) = Bus::new(8);
        let sc = StateController::with_bus(PipelineState::Paused, handle);
        let flag = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let waker = flag_waker(flag.clone());
        let mut cx = Context::from_waker(&waker);

        let mut g = sc.await_prerolled();
        // SAFETY: `g` pinned to the stack for this poll.
        let pinned = unsafe { Pin::new_unchecked(&mut g) };
        assert_eq!(pinned.poll(&mut cx), Poll::Pending, "not prerolled yet");

        sc.notify_prerolled();
        assert!(flag.load(Ordering::SeqCst), "preroll woke the awaiter");
        assert_eq!(bus.try_recv(), Some(BusMessage::AsyncDone));

        // SAFETY: same pinned awaiter, re-polled after preroll.
        let pinned = unsafe { Pin::new_unchecked(&mut g) };
        assert_eq!(pinned.poll(&mut cx), Poll::Ready(()));

        // Idempotent: a second notify posts nothing.
        sc.notify_prerolled();
        assert_eq!(bus.try_recv(), None);
    }

    #[test]
    fn request_repreroll_reopens_a_held_gate_for_the_next_generation() {
        // M360: a prerolled sink (gen 0) holds in non-live Paused. A
        // `request_repreroll` bumps the generation and reopens the gate so the
        // arm re-prerolls the post-flush frame, then re-arms the preroll latch.
        let sc = StateController::new(PipelineState::Paused);
        let flag = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let waker = flag_waker(flag.clone());
        let mut cx = Context::from_waker(&waker);

        // The arm prerolled at generation 0: the gate holds (one buffer already
        // taken this generation).
        let mut gate = sc.flow_gate(true, 0);
        // SAFETY: pinned to the stack for the poll.
        let pinned = unsafe { Pin::new_unchecked(&mut gate) };
        assert_eq!(pinned.poll(&mut cx), Poll::Pending, "prerolled gate holds");
        sc.notify_prerolled();
        assert!(sc.is_prerolled());

        // A flushing seek while paused re-arms preroll: generation advances, the
        // latch resets, and the parked gate is woken.
        assert_eq!(sc.preroll_generation(), 0);
        sc.request_repreroll();
        assert_eq!(sc.preroll_generation(), 1, "generation advanced");
        assert!(!sc.is_prerolled(), "preroll latch re-armed");
        assert!(
            flag.load(Ordering::SeqCst),
            "request_repreroll woke the held gate"
        );

        // The arm still holds gen 0, so on re-poll the gate reopens (a stale
        // generation re-prerolls), admitting the post-flush target frame.
        // SAFETY: same pinned gate, re-polled after the wake.
        let pinned = unsafe { Pin::new_unchecked(&mut gate) };
        assert_eq!(
            pinned.poll(&mut cx),
            Poll::Ready(Flow::Go),
            "stale generation re-prerolls"
        );

        // Once the arm has caught up to the new generation and re-prerolled, it
        // holds again (one buffer per generation).
        let mut held = sc.flow_gate(true, 1);
        // SAFETY: pinned to the stack for the poll.
        let pinned = unsafe { Pin::new_unchecked(&mut held) };
        assert_eq!(
            pinned.poll(&mut cx),
            Poll::Pending,
            "re-prerolled gate holds again"
        );
    }

    #[test]
    fn request_repreroll_is_a_noop_while_playing() {
        // Playing has no async preroll, so a re-preroll request must not corrupt
        // the latch / generation.
        let sc = StateController::new(PipelineState::Playing);
        sc.request_repreroll();
        assert_eq!(
            sc.preroll_generation(),
            0,
            "no generation bump while Playing"
        );
    }

    #[test]
    fn multi_sink_preroll_aggregates_to_one_asyncdone() {
        // M78: with two sinks, preroll completes only when the *last* one
        // reports, and `AsyncDone` fires exactly once.
        let (bus, handle) = Bus::new(8);
        let sc = StateController::with_bus(PipelineState::Paused, handle);
        sc.expect_prerolls(2);

        sc.notify_prerolled();
        assert!(
            !sc.is_prerolled(),
            "first sink alone does not complete preroll"
        );
        assert_eq!(
            bus.try_recv(),
            None,
            "no AsyncDone until every sink prerolls"
        );

        sc.notify_prerolled();
        assert!(sc.is_prerolled(), "last sink completes preroll");
        assert_eq!(bus.try_recv(), Some(BusMessage::AsyncDone));

        // Surplus notify (or a re-report) does not post a second AsyncDone.
        sc.notify_prerolled();
        assert_eq!(bus.try_recv(), None);
    }

    #[test]
    fn replay_re_arms_preroll_after_down_transition() {
        // A stop/replay (Playing -> Ready -> Paused) must preroll again: the
        // down-transition clears the latch AND re-arms the sink count, so a
        // later Paused can re-complete without re-calling expect_prerolls.
        let (bus, handle) = Bus::new(16);
        let sc = StateController::with_bus(PipelineState::Paused, handle);
        sc.expect_prerolls(2);
        sc.notify_prerolled();
        sc.notify_prerolled();
        assert!(sc.is_prerolled(), "initial preroll completes");

        sc.set_state(PipelineState::Playing);
        sc.set_state(PipelineState::Ready); // stop
        assert!(!sc.is_prerolled(), "down-transition clears preroll");
        sc.set_state(PipelineState::Paused); // replay

        sc.notify_prerolled();
        assert!(!sc.is_prerolled(), "first sink alone does not re-complete");
        sc.notify_prerolled();
        assert!(sc.is_prerolled(), "re-armed preroll completes on replay");

        let dones = core::iter::from_fn(|| bus.try_recv())
            .filter(|m| matches!(m, BusMessage::AsyncDone))
            .count();
        assert_eq!(dones, 2, "one AsyncDone per preroll cycle");
    }

    #[test]
    fn playing_force_completes_pending_prerolls() {
        // Going to Playing completes preroll even with sinks still pending.
        let (bus, handle) = Bus::new(8);
        let sc = StateController::with_bus(PipelineState::Paused, handle);
        sc.expect_prerolls(3);
        sc.notify_prerolled(); // 1 of 3
        assert!(!sc.is_prerolled());

        sc.set_state(PipelineState::Playing);
        assert!(
            sc.is_prerolled(),
            "Playing satisfies the remaining prerolls"
        );
        // Drain StateChanged, expect exactly one AsyncDone.
        let dones = core::iter::from_fn(|| bus.try_recv())
            .filter(|m| matches!(m, BusMessage::AsyncDone))
            .count();
        assert_eq!(dones, 1);
    }

    #[test]
    fn play_anchor_stamps_at_playing_and_clears_on_stop() {
        use crate::clock::PipelineClock;
        // A clock that advances each read, so a stamp captures a distinct value.
        struct Ticking(core::sync::atomic::AtomicU64);
        impl PipelineClock for Ticking {
            fn now_ns(&self) -> u64 {
                self.0.fetch_add(1000, Ordering::SeqCst)
            }
        }
        let clock = Arc::new(Ticking(core::sync::atomic::AtomicU64::new(5000)));

        let sc = StateController::new(PipelineState::Paused); // non-live, prerolling
        let anchor = sc.arm_play_anchor(clock.clone());
        assert_eq!(anchor.get(), None, "unstamped until Playing");

        // The play edge stamps the anchor with the clock reading at that moment.
        sc.set_state(PipelineState::Playing);
        assert_eq!(
            anchor.get(),
            Some(5000),
            "stamped at the Playing transition"
        );

        // A stop clears it so a later Playing re-stamps a fresh epoch.
        sc.set_state(PipelineState::Ready);
        assert_eq!(anchor.get(), None, "cleared on the way down");
        sc.set_state(PipelineState::Playing);
        assert_eq!(anchor.get(), Some(6000), "re-stamped on the next play");
    }

    #[test]
    fn resuming_after_a_pause_keeps_the_base_time_and_counts_the_pause() {
        use crate::clock::PipelineClock;
        struct Settable(Arc<core::sync::atomic::AtomicU64>);
        impl PipelineClock for Settable {
            fn now_ns(&self) -> u64 {
                self.0.load(Ordering::SeqCst)
            }
        }
        let now = Arc::new(core::sync::atomic::AtomicU64::new(1_000));
        let sc = StateController::new(PipelineState::Paused);
        let anchor = sc.arm_play_anchor(Arc::new(Settable(now.clone())));

        sc.set_state(PipelineState::Playing);
        now.store(3_000, Ordering::SeqCst);
        sc.set_state(PipelineState::Paused);
        now.store(7_000, Ordering::SeqCst);
        sc.set_state(PipelineState::Playing);

        assert_eq!(anchor.get(), Some(1_000));
        assert_eq!(anchor.paused_total_ns(), 4_000);
    }

    #[test]
    fn play_after_puts_running_time_zero_past_the_play_edge() {
        use crate::clock::PipelineClock;
        struct Settable(Arc<core::sync::atomic::AtomicU64>);
        impl PipelineClock for Settable {
            fn now_ns(&self) -> u64 {
                self.0.load(Ordering::SeqCst)
            }
        }
        let now = Arc::new(core::sync::atomic::AtomicU64::new(1_000));
        let sc = StateController::new(PipelineState::Paused);
        assert!(!sc.play_after(500), "no clock to start on yet");
        assert_eq!(sc.state(), PipelineState::Paused);
        let anchor = sc.arm_play_anchor(Arc::new(Settable(now.clone())));
        assert_eq!(sc.running_time_ns(), None);

        assert!(sc.play_after(500));
        assert_eq!(sc.state(), PipelineState::Playing);
        assert_eq!(anchor.get(), Some(1_500));
        now.store(1_700, Ordering::SeqCst);
        assert_eq!(sc.running_time_ns(), Some(200));

        sc.set_state(PipelineState::Paused);
        assert_eq!(sc.running_time_ns(), None);
        now.store(2_700, Ordering::SeqCst);
        sc.set_state(PipelineState::Playing);
        now.store(2_800, Ordering::SeqCst);
        assert_eq!(sc.running_time_ns(), Some(300));
    }

    #[test]
    fn a_paused_seek_restarts_the_base_time_at_the_next_play() {
        use crate::clock::PipelineClock;
        struct Settable(Arc<core::sync::atomic::AtomicU64>);
        impl PipelineClock for Settable {
            fn now_ns(&self) -> u64 {
                self.0.load(Ordering::SeqCst)
            }
        }
        let now = Arc::new(core::sync::atomic::AtomicU64::new(1_000));
        let sc = StateController::new(PipelineState::Paused);
        let anchor = sc.arm_play_anchor(Arc::new(Settable(now.clone())));

        sc.set_state(PipelineState::Playing);
        now.store(3_000, Ordering::SeqCst);
        sc.set_state(PipelineState::Paused);
        sc.request_repreroll();
        now.store(7_000, Ordering::SeqCst);
        sc.set_state(PipelineState::Playing);

        assert_eq!(anchor.get(), Some(7_000));
        assert_eq!(anchor.paused_total_ns(), 0);
    }

    #[test]
    fn gate_stops_on_null() {
        let sc = StateController::new(PipelineState::Null);
        let flag = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let waker = flag_waker(flag);
        let mut cx = Context::from_waker(&waker);
        let mut gate = sc.flow_gate(false, 0);
        // SAFETY: `gate` pinned to the stack for this poll.
        let pinned = unsafe { Pin::new_unchecked(&mut gate) };
        assert_eq!(pinned.poll(&mut cx), Poll::Ready(Flow::Stop));
    }

    #[test]
    fn set_state_posts_state_changed_to_bus() {
        let (bus, handle) = Bus::new(8);
        let sc = StateController::with_bus(PipelineState::Null, handle);
        sc.set_state(PipelineState::Ready);
        sc.set_state(PipelineState::Ready); // no-op, posts nothing
        sc.set_state(PipelineState::Playing);
        assert_eq!(
            bus.try_recv(),
            Some(BusMessage::StateChanged {
                old: PipelineState::Null,
                new: PipelineState::Ready
            })
        );
        assert_eq!(
            bus.try_recv(),
            Some(BusMessage::StateChanged {
                old: PipelineState::Ready,
                new: PipelineState::Playing
            })
        );
        // The `Playing` transition also satisfies preroll, so `AsyncDone`
        // follows the `StateChanged` (it never prerolled while Ready).
        assert_eq!(bus.try_recv(), Some(BusMessage::AsyncDone));
        assert_eq!(bus.try_recv(), None, "the no-op transition posted nothing");
    }
}
