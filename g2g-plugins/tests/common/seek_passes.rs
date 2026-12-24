// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use g2g_core::runtime::{attach_seek_controller, parse_launch, LaunchFactory, RunBuilder};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, ConfigureOutcome, Frame, G2gError, OutputSink,
    PipelinePacket, Seek, SeekFlags, Segment, StreamType,
};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::default_registry;

const LINK_CAPACITY: usize = 4;
const RUN_LIMIT: Duration = Duration::from_secs(20);
const POLL_INTERVAL: Duration = Duration::from_millis(5);

// what one sink received under one segment
#[derive(Debug, Clone)]
pub(crate) struct Pass {
    pub(crate) kind: StreamType,
    pub(crate) segment: Segment,
    pub(crate) frames: Vec<(u64, Vec<u8>)>,
}

impl Pass {
    pub(crate) fn pts(&self) -> Vec<u64> {
        self.frames.iter().map(|(pts_ns, _)| *pts_ns).collect()
    }

    pub(crate) fn bytes(&self) -> Vec<u8> {
        let frames = self.frames.iter().map(|(_, bytes)| bytes.as_slice());
        frames.collect::<Vec<_>>().concat()
    }
}

type Passes = Arc<Mutex<Vec<Pass>>>;

thread_local! {
    // where the sinks of the line this thread parses record
    static PARSED_LINE: RefCell<Passes> = RefCell::default();
}

struct PassSink {
    passes: Passes,
    kind: StreamType,
    // the place in `passes` of the pass that is open
    open: Option<usize>,
}

impl PassSink {
    fn begin(&mut self, segment: Segment) {
        let mut passes = self.passes.lock().unwrap();
        self.open = Some(passes.len());
        passes.push(Pass {
            kind: self.kind,
            segment,
            frames: Vec::new(),
        });
    }

    fn take_frame(&mut self, frame: &Frame) {
        if self.open.is_none() {
            self.begin(Segment::new());
        }
        let open = self.open.expect("a pass is open");
        let bytes = frame.domain.as_system_slice().expect("system memory");
        let frame = (frame.timing.pts_ns, bytes.to_vec());
        self.passes.lock().unwrap()[open].frames.push(frame);
    }
}

impl AsyncElement for PassSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.kind = StreamType::of(absolute_caps);
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        match &packet {
            PipelinePacket::Segment(segment) => self.begin(*segment),
            PipelinePacket::DataFrame(frame) => self.take_frame(frame),
            _ => {}
        }
        Box::pin(async { Ok(()) })
    }
}

// Runs `line`, whose `{sink}`s record, with the first seek queued ahead of the run and each other one sent
// once the stream or the segment before it ended. The passes that got no frame are left out.
pub(crate) async fn passes_of(line: &str, seeks: &[Seek]) -> Result<Vec<Pass>, G2gError> {
    const SINK: &str = "passsink";
    let passes = Passes::default();
    let mut registry = default_registry();
    PARSED_LINE.set(passes.clone());
    registry.register_launch(LaunchFactory::new(SINK, Vec::new(), || {
        Box::new(PassSink {
            passes: PARSED_LINE.with_borrow(Clone::clone),
            kind: StreamType::Audio,
            open: None,
        })
    }));
    let line = line.replace("{sink}", SINK);
    let mut graph =
        parse_launch(&registry, &line).unwrap_or_else(|e| panic!("parses `{line}`: {e}"));
    let app = attach_seek_controller(&mut graph).unwrap_or_else(|e| panic!("`{line}` seeks: {e}"));
    let (first, later) = match seeks.split_first() {
        Some((first, later)) => (Some(*first), later),
        None => (None, &[][..]),
    };
    if let Some(first) = first {
        app.seek(first);
    }
    let clock = WallClock::new();
    let run = RunBuilder::new(graph, &clock, LINK_CAPACITY)
        .with_seek_controller(&app)
        .run();
    app.keep_run_open();
    let pass_ended = async |seek: Option<Seek>| {
        let loops = seek.is_some_and(|seek| seek.flags.contains(SeekFlags::SEGMENT));
        let has_ended = || match loops {
            true => app.take_segment_done().is_some(),
            false => app.stream_ended(),
        };
        while !has_ended() {
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    };
    let drive = async {
        let mut playing = first;
        for seek in later {
            pass_ended(playing).await;
            app.seek(*seek).wait().await;
            playing = Some(*seek);
        }
        pass_ended(playing).await;
        app.let_run_end();
        app.shutdown();
        std::future::pending::<()>().await;
    };
    let ran = async {
        tokio::select! {
            ran = run => ran,
            () = drive => unreachable!("the seeks never end the run"),
        }
    };
    tokio::time::timeout(RUN_LIMIT, ran)
        .await
        .unwrap_or_else(|_| panic!("`{line}` ends with {seeks:?}"))?;
    let passes = passes.lock().unwrap();
    let played = passes.iter().filter(|pass| !pass.frames.is_empty());
    Ok(played.cloned().collect())
}

pub(crate) fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR")).replace('\\', "/")
}
