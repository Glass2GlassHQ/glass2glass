// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::cell::RefCell;
use core::future::Future;
use core::pin::Pin;
use core::task::{ready, Context, Poll};

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::bus::BusHandle;
use crate::caps::Caps;
use crate::element::{BoxFuture, OutputSink, PushOutcome};
use crate::error::G2gError;
use crate::fanout::{MultiOutputSink, MultiOutputSource};
use crate::frame::PipelinePacket;
use crate::g2g_warn;
use crate::log::{short_type_name, Target};
use crate::query::LatencyReport;
use crate::runtime::join::join_until_error;
use crate::runtime::DynSourceLoop;

// one output for each source, so the sources of one presentation start and fail together
pub(crate) struct JoinedSources {
    sources: Vec<Box<dyn DynSourceLoop>>,
    // empty until the sources are asked for their caps
    caps: Vec<Caps>,
}

impl JoinedSources {
    pub(crate) fn new(sources: Vec<Box<dyn DynSourceLoop>>) -> Self {
        Self {
            sources,
            caps: Vec::new(),
        }
    }
}

impl MultiOutputSource for JoinedSources {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    fn output_count(&self) -> usize {
        self.sources.len()
    }

    fn output_caps(&self, output: usize) -> Result<Caps, G2gError> {
        self.caps
            .get(output)
            .cloned()
            .ok_or(G2gError::NotConfigured)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        for source in &mut self.sources {
            source.set_bus(bus.clone());
        }
    }

    fn latency(&self) -> LatencyReport {
        self.sources
            .iter()
            .map(|source| source.latency())
            .reduce(LatencyReport::join_branches)
            .unwrap_or(LatencyReport::ZERO)
    }

    async fn resolve_output_caps(&mut self) -> Result<(), G2gError> {
        let mut caps = Vec::with_capacity(self.sources.len());
        for source in &mut self.sources {
            caps.push(source.intercept_caps().await?);
        }
        self.caps = caps;
        Ok(())
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn MultiOutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if self.caps.is_empty() {
                self.resolve_output_caps().await?;
            }
            for (source, caps) in self.sources.iter_mut().zip(&self.caps) {
                source.configure_pipeline(caps)?;
            }
            let out = RefCell::new(out);
            let runs = self
                .sources
                .iter_mut()
                .enumerate()
                .map(|(port, source)| -> BoxFuture<'_, Result<u64, G2gError>> {
                    let mut sink = PortSink {
                        out: &out,
                        port,
                        push_begun: false,
                        eos_sent: false,
                    };
                    Box::pin(async move {
                        let frames = source.run(&mut sink).await?;
                        if !sink.eos_sent {
                            let sink: &mut dyn OutputSink = &mut sink;
                            sink.push(PipelinePacket::Eos).await?;
                        }
                        Ok(frames)
                    })
                })
                .collect();
            Ok(join_until_error(runs).await?.into_iter().sum())
        })
    }
}

struct PortSink<'s, 'o> {
    out: &'s RefCell<&'o mut dyn MultiOutputSink>,
    port: usize,
    push_begun: bool,
    eos_sent: bool,
}

impl OutputSink for PortSink<'_, '_> {
    fn begin_push(&mut self) {
        self.push_begun = false;
    }

    fn poll_push(
        &mut self,
        cx: &mut Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        let mut out = self.out.borrow_mut();
        // `MultiOutputSink` tracks one push at a time, so a push starts once its port has room for it
        if !self.push_begun {
            // a source that starts over leaves the timeline of the others, so the session restarts instead
            if matches!(packet, Some(PipelinePacket::Flush)) {
                g2g_warn!(
                    Target::category(short_type_name::<JoinedSources>()),
                    "source {} starts over, ending the session it shares",
                    self.port
                );
                return Poll::Ready(Err(G2gError::Shutdown));
            }
            ready!(out.poll_port_ready(cx, self.port))?;
            self.eos_sent |= matches!(packet, Some(PipelinePacket::Eos));
            out.begin_push_to(self.port);
            self.push_begun = true;
        }
        out.poll_push_to(cx, self.port, packet)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caps::ByteStreamEncoding;
    use crate::element::ConfigureOutcome;
    use crate::fanout::MultiSenderSink;
    use crate::runtime::{link, SenderSink, SourceLoop};
    use core::future::{pending, ready, Ready};

    struct Source {
        starts_over: bool,
    }

    impl SourceLoop for Source {
        type RunFuture<'a> = BoxFuture<'a, Result<u64, G2gError>>;
        type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

        fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
            ready(Ok(Caps::ByteStream {
                encoding: ByteStreamEncoding::IsoBmff,
            }))
        }

        fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
            Ok(ConfigureOutcome::Accepted)
        }

        fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
            Box::pin(async move {
                if self.starts_over {
                    out.push(PipelinePacket::Flush).await?;
                }
                pending().await
            })
        }
    }

    #[test]
    fn a_source_that_starts_over_ends_the_session() {
        let sources = [false, true]
            .map(|starts_over| -> Box<dyn DynSourceLoop> { Box::new(Source { starts_over }) });
        let mut session = JoinedSources::new(Vec::from(sources));
        let (senders, receivers): (Vec<_>, Vec<_>) = (0..2)
            .map(|_| {
                let (sender, receiver) = link(1);
                (SenderSink::new(sender), receiver)
            })
            .unzip();
        let mut ports = MultiSenderSink::new(senders);
        let mut context = Context::from_waker(core::task::Waker::noop());
        let run = core::pin::pin!(session.run(&mut ports)).poll(&mut context);
        assert!(matches!(run, Poll::Ready(Err(_))));
        assert!(receivers
            .iter()
            .all(|receiver| receiver.try_recv().is_none()));
    }
}
