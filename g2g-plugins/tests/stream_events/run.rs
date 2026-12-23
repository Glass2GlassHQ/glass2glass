// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::sync::{Arc, Mutex};
use std::time::Duration;

use g2g_core::element::{BoxFuture, DynAsyncElement};
use g2g_core::frame::Frame;
use g2g_core::runtime::{
    DynMultiInputElement, DynMultiOutputElement, GraphNode, GraphNodeRef, RunBuilder,
    SeekController, SeekFormat, SourceLoop,
};
use g2g_core::{
    AsyncElement, Caps, ConfigureOutcome, FrameTiming, G2gError, Graph, OutputSink, PadId,
    PipelinePacket, Segment,
};

use super::media::Unit;
use crate::raw_convert::ZeroClock;

#[derive(Debug, Clone)]
pub(crate) enum Step {
    Unit(Unit),
    Caps(Caps),
    Segment(Segment),
    Gap { pts_ns: u64, duration_ns: u64 },
    Flush,
    Eos,
}

impl Step {
    pub(crate) fn packet(&self) -> PipelinePacket {
        match self {
            Step::Unit(unit) => PipelinePacket::DataFrame(Frame::from_system_bytes(
                unit.bytes.clone(),
                unit.timing,
                0,
            )),
            Step::Caps(caps) => PipelinePacket::CapsChanged(caps.clone()),
            Step::Segment(segment) => PipelinePacket::Segment(*segment),
            Step::Gap {
                pts_ns,
                duration_ns,
            } => PipelinePacket::Gap {
                pts_ns: *pts_ns,
                duration_ns: *duration_ns,
            },
            Step::Flush => PipelinePacket::Flush,
            Step::Eos => PipelinePacket::Eos,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Step::Unit(_) => "frame",
            Step::Caps(_) => "caps change",
            Step::Segment(_) => "segment",
            Step::Gap { .. } => "gap",
            Step::Flush => "flush",
            Step::Eos => "eos",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SentFrame {
    pub(crate) timing: FrameTiming,
    // `None` for a frame outside system memory
    pub(crate) bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Event {
    Caps(Caps),
    Frame(SentFrame),
    Segment(Segment),
    Gap,
    Flush,
    Eos,
    Other,
}

impl From<PipelinePacket> for Event {
    fn from(packet: PipelinePacket) -> Self {
        match packet {
            PipelinePacket::CapsChanged(caps) => Event::Caps(caps),
            PipelinePacket::DataFrame(frame) => Event::Frame(SentFrame {
                timing: frame.timing,
                bytes: frame
                    .domain
                    .require_system_bytes("stream-events")
                    .ok()
                    .map(|bytes| bytes.into_owned()),
            }),
            PipelinePacket::Segment(segment) => Event::Segment(segment),
            PipelinePacket::Gap { .. } => Event::Gap,
            PipelinePacket::Flush => Event::Flush,
            PipelinePacket::Eos => Event::Eos,
            _ => Event::Other,
        }
    }
}

// what came out of one port, by the step that made it come out
pub(crate) type PortEvents = Vec<Vec<Event>>;

#[derive(Debug, Default)]
struct Progress {
    step: usize,
    // a source could not send a step, so the others stop too
    failed: bool,
    events: usize,
    ports: Vec<PortEvents>,
}

type SharedProgress = Arc<Mutex<Progress>>;

// polls without a new packet at a sink after which a step has gone through
const QUIET_POLLS: usize = 4;

async fn settle(progress: &SharedProgress) {
    let events = || progress.lock().expect("progress").events;
    let mut seen = events();
    let mut quiet = 0;
    while quiet < QUIET_POLLS {
        tokio::task::spawn_blocking(|| {})
            .await
            .expect("an empty job");
        tokio::task::yield_now().await;
        let now = events();
        quiet = if now == seen { quiet + 1 } else { 0 };
        seen = now;
    }
}

// sends the steps of its pad, each once every step before it has gone through
struct ScriptedSource {
    pad: usize,
    caps: Caps,
    script: Arc<Vec<(usize, Step)>>,
    progress: SharedProgress,
    seek: Option<SeekController>,
}

impl SourceLoop for ScriptedSource {
    type RunFuture<'a> = BoxFuture<'a, Result<u64, G2gError>>;
    type CapsFuture<'a> = core::future::Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        core::future::ready(Ok(self.caps.clone()))
    }

    fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    // the run then carries on after an Eos
    fn seek_format(&self) -> Option<SeekFormat> {
        self.seek.is_some().then_some(SeekFormat::Time)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            settle(&self.progress).await;
            let mut frames = 0;
            for (index, (_, step)) in self
                .script
                .iter()
                .enumerate()
                .filter(|(_, (pad, _))| *pad == self.pad)
            {
                loop {
                    let (reached, failed) = {
                        let progress = self.progress.lock().expect("progress");
                        (progress.step == index, progress.failed)
                    };
                    if failed {
                        return Ok(frames);
                    }
                    if reached {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                frames += u64::from(matches!(step, Step::Unit(_)));
                let sent = out.push(step.packet()).await;
                settle(&self.progress).await;
                let mut progress = self.progress.lock().expect("progress");
                if let Err(error) = sent {
                    progress.failed = true;
                    return Err(error);
                }
                progress.step = index + 1;
            }
            if let Some(seek) = &self.seek {
                seek.let_run_end();
            }
            Ok(frames)
        })
    }
}

struct PortSink {
    port: usize,
    progress: SharedProgress,
}

impl AsyncElement for PortSink {
    type ProcessFuture<'a> = core::future::Ready<Result<(), G2gError>>;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        let mut progress = self.progress.lock().expect("progress");
        let step = progress.step;
        progress.events += 1;
        progress.ports[self.port][step].push(packet.into());
        core::future::ready(Ok(()))
    }
}

pub(crate) enum Subject {
    Transform(Box<dyn DynAsyncElement>),
    FanIn(Box<dyn DynMultiInputElement>),
    FanOut(Box<dyn DynMultiOutputElement>, usize),
}

// more packets than any one step puts on a link
const LINK_CAPACITY: usize = 512;
// opening the temporary file of `downloadbuffer` takes over 5 seconds on a busy Windows machine
const STALL: Duration = Duration::from_secs(60);

// runs `subject` in a graph between scripted sources and collecting sinks
pub(crate) async fn run_in_graph(
    subject: Subject,
    inputs: &[Caps],
    script: Vec<(usize, Step)>,
) -> Result<Vec<PortEvents>, String> {
    let output_count = match &subject {
        Subject::FanOut(_, outputs) => *outputs,
        _ => 1,
    };
    let progress: SharedProgress = Arc::new(Mutex::new(Progress {
        // the last one is for what comes out once the script is over
        ports: vec![vec![Vec::new(); script.len() + 1]; output_count],
        ..Progress::default()
    }));
    let script = Arc::new(script);
    // the runner takes no seek, and so ends at Eos, where a muxer is in the graph
    let seek = (!matches!(subject, Subject::FanIn(_))).then(SeekController::new);
    if let Some(seek) = &seek {
        seek.keep_run_open();
    }

    let mut graph: Graph<GraphNode> = Graph::new();
    let input_count = u8::try_from(inputs.len()).expect("few inputs");
    let (element_inputs, element_outputs): (Vec<PadId>, Vec<PadId>) = match subject {
        Subject::Transform(element) => {
            let node = graph.add_transform(GraphNodeRef::Element(element));
            (vec![node.into()], vec![node.into()])
        }
        Subject::FanIn(element) => {
            let node = graph.add_muxer(GraphNodeRef::Muxer(element), input_count);
            let pads = (0..input_count).map(|pad| node.input(pad)).collect();
            (pads, vec![node.output()])
        }
        Subject::FanOut(element, outputs) => {
            let outputs = u8::try_from(outputs).expect("few outputs");
            let node = graph.add_demux(GraphNodeRef::Demux(element), outputs);
            let pads = (0..outputs).map(|port| node.out(port)).collect();
            (vec![node.input()], pads)
        }
    };
    for (pad, (caps, input)) in inputs.iter().zip(element_inputs).enumerate() {
        let source = graph.add_source(GraphNodeRef::Source(Box::new(ScriptedSource {
            pad,
            caps: caps.clone(),
            script: script.clone(),
            progress: progress.clone(),
            seek: seek.clone(),
        })));
        graph.link(source, input).expect("a free input pad");
    }
    for (port, output) in element_outputs.into_iter().enumerate() {
        let sink = graph.add_sink(GraphNodeRef::Element(Box::new(PortSink {
            port,
            progress: progress.clone(),
        })));
        graph.link(output, sink).expect("a free output pad");
    }

    let mut run = RunBuilder::new(graph, &ZeroClock, LINK_CAPACITY);
    if let Some(seek) = &seek {
        run = run.with_seek_controller(seek);
    }
    let outcome = tokio::time::timeout(STALL, run.run()).await;
    let mut progress = progress.lock().expect("progress");
    let step = script
        .get(progress.step)
        .map_or("the end".into(), |(pad, step)| {
            format!("step {} (a {} on input {pad})", progress.step, step.name())
        });
    match outcome {
        Err(_) => Err(format!("the run hung at {step}")),
        Ok(Err(error)) => Err(format!("the run failed at {step}: {error:?}")),
        Ok(Ok(_)) => Ok(std::mem::take(&mut progress.ports)),
    }
}

pub(crate) async fn run_transform(
    element: Box<dyn DynAsyncElement>,
    caps: &Caps,
    steps: &[Step],
) -> Result<PortEvents, String> {
    let script = steps.iter().map(|step| (0, step.clone())).collect();
    let ports = run_in_graph(
        Subject::Transform(element),
        std::slice::from_ref(caps),
        script,
    )
    .await?;
    Ok(ports.into_iter().flatten().collect())
}
