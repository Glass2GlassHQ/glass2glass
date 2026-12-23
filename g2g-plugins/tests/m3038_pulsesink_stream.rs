// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![cfg(all(target_os = "linux", feature = "pulse-sink"))]

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use g2g_core::clock::PlayAnchor;
use g2g_core::frame::Frame;
use g2g_core::runtime::block_on;
use g2g_core::{
    AsyncElement, AudioFormat, Caps, ChannelLayout, ClockSync, DriftClock, FrameTiming, G2gError,
    HardwareError, OutputSink, PipelineClock, PipelinePacket, PushOutcome,
};
use g2g_plugins::pulsesink::PulseSink;
use libpulse_binding::callbacks::ListResult;
use libpulse_binding::context::{Context, FlagSet, State};
use libpulse_binding::mainloop::standard::Mainloop;
use libpulse_binding::operation::State as OperationState;
use libpulse_binding::proplist::properties::APPLICATION_NAME;

const RATE: u32 = 48_000;
const CHUNK_BYTES: usize = RATE as usize / 100 * 4;
const CHUNKS_PER_SECOND: usize = 100;
const SERVER_TIMEOUT: Duration = Duration::from_secs(5);

struct NullSink;
impl OutputSink for NullSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        packet_slot.take();
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

#[derive(Clone, Copy)]
struct SinkInput {
    index: u32,
    corked: bool,
}

struct PulseServer {
    context: Context,
    mainloop: Mainloop,
}

impl PulseServer {
    fn connect() -> Option<Self> {
        let mut mainloop = Mainloop::new()?;
        let mut context = Context::new(&mainloop, "g2g-m3038-observer")?;
        context.connect(None, FlagSet::NOAUTOSPAWN, None).ok()?;
        while context.get_state() != State::Ready {
            if !mainloop.iterate(true).is_success() || !context.get_state().is_good() {
                return None;
            }
        }
        Some(Self { context, mainloop })
    }

    fn sink_input(&mut self, application: &str) -> Option<SinkInput> {
        let found = Rc::new(RefCell::new(None));
        let on_info = Rc::clone(&found);
        let application = application.to_string();
        let operation = self
            .context
            .introspect()
            .get_sink_input_info_list(move |result| {
                if let ListResult::Item(info) = result {
                    if info.proplist.get_str(APPLICATION_NAME).as_ref() == Some(&application) {
                        *on_info.borrow_mut() = Some(SinkInput {
                            index: info.index,
                            corked: info.corked,
                        });
                    }
                }
            });
        while operation.get_state() == OperationState::Running {
            assert!(self.mainloop.iterate(true).is_success());
        }
        let input = *found.borrow();
        input
    }

    fn wait_for_corked(&mut self, application: &str, corked: bool) -> SinkInput {
        let deadline = Instant::now() + SERVER_TIMEOUT;
        while Instant::now() < deadline {
            match self.sink_input(application) {
                Some(input) if input.corked == corked => return input,
                _ => thread::sleep(Duration::from_millis(5)),
            }
        }
        panic!("no stream of {application} with corked={corked} on the server");
    }

    fn kill(&mut self, input: SinkInput) {
        let operation = self
            .context
            .introspect()
            .kill_sink_input(input.index, |killed| assert!(killed));
        while operation.get_state() == OperationState::Running {
            assert!(self.mainloop.iterate(true).is_success());
        }
    }
}

struct Playback {
    clock: Arc<DriftClock>,
    anchor: PlayAnchor,
    ended: Receiver<Result<u64, G2gError>>,
}

impl Playback {
    fn start(application: &str, chunks: usize) -> Self {
        let mut sink = PulseSink::with_app_name(application);
        let clock = sink.clock();
        let anchor = PlayAnchor::new();
        anchor.stamp(clock.now_ns());
        sink.set_clock_sync(ClockSync::with_play_anchor(
            clock.clone(),
            clock.now_ns(),
            anchor.clone(),
        ));
        sink.configure_pipeline(&Caps::Audio {
            format: AudioFormat::PcmS16Le,
            channels: 2,
            sample_rate: RATE,
            channel_layout: ChannelLayout::UNSPECIFIED,
        })
        .expect("the server accepts a playback stream");
        let (ended_tx, ended) = channel();
        thread::spawn(move || {
            let _ = ended_tx.send(play_silence(&mut sink, chunks));
        });
        Self {
            clock,
            anchor,
            ended,
        }
    }

    // the sink corks nothing when a pause comes before the first sample plays
    fn wait_until_heard(&self) {
        let deadline = Instant::now() + SERVER_TIMEOUT;
        while self.clock.observations() < 2 {
            assert!(Instant::now() < deadline, "the stream never plays");
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn pause(&self) {
        self.anchor.pause(self.clock.now_ns());
    }

    fn resume(&self) {
        self.anchor.resume(self.clock.now_ns());
    }

    fn result(&self) -> Result<u64, G2gError> {
        self.ended
            .recv_timeout(SERVER_TIMEOUT)
            .expect("playback ends")
    }
}

fn play_silence(sink: &mut PulseSink, chunks: usize) -> Result<u64, G2gError> {
    for sequence in 0..chunks as u64 {
        let timing = FrameTiming {
            pts_ns: sequence * 1_000_000_000 / CHUNKS_PER_SECOND as u64,
            ..Default::default()
        };
        let frame = Frame::from_system_bytes(vec![0; CHUNK_BYTES], timing, sequence);
        block_on(sink.process(PipelinePacket::DataFrame(frame), &mut NullSink))?;
    }
    block_on(sink.process(PipelinePacket::Eos, &mut NullSink))?;
    Ok(sink.bytes_written())
}

#[test]
fn a_pause_corks_the_stream_and_a_resume_plays_the_rest() {
    const APPLICATION: &str = "g2g-m3038-pause";
    const CHUNKS: usize = 2 * CHUNKS_PER_SECOND;
    let Some(mut server) = PulseServer::connect() else {
        eprintln!("skip m3038: no reachable PulseAudio server");
        return;
    };
    let playback = Playback::start(APPLICATION, CHUNKS);
    playback.wait_until_heard();
    playback.pause();
    server.wait_for_corked(APPLICATION, true);
    playback.resume();
    server.wait_for_corked(APPLICATION, false);
    let written = playback.result().expect("the stream plays to its end");
    // the resync after a resume may drop or add a few milliseconds
    let missing = (CHUNKS * CHUNK_BYTES).abs_diff(written as usize);
    assert!(
        missing < CHUNK_BYTES * 10,
        "{missing} bytes off after a pause"
    );
}

#[test]
fn a_pipeline_stopped_while_paused_plays_again() {
    const APPLICATION: &str = "g2g-m3038-stop";
    let Some(mut server) = PulseServer::connect() else {
        eprintln!("skip m3038: no reachable PulseAudio server");
        return;
    };
    let playback = Playback::start(APPLICATION, 2 * CHUNKS_PER_SECOND);
    playback.wait_until_heard();
    playback.pause();
    server.wait_for_corked(APPLICATION, true);
    playback.anchor.clear();
    playback.anchor.stamp(playback.clock.now_ns());
    playback.result().expect("the stream plays to its end");
}

#[test]
fn a_stream_the_server_ends_fails_the_sink() {
    const APPLICATION: &str = "g2g-m3038-kill";
    let Some(mut server) = PulseServer::connect() else {
        eprintln!("skip m3038: no reachable PulseAudio server");
        return;
    };
    let playback = Playback::start(APPLICATION, 60 * CHUNKS_PER_SECOND);
    let input = server.wait_for_corked(APPLICATION, false);
    server.kill(input);
    assert!(matches!(
        playback.result(),
        Err(G2gError::Hardware(HardwareError::PulseAudio(_)))
    ));
}
