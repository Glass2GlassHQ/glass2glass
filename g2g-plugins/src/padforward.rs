// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;

use g2g_core::runtime::{Receiver, Sender};
use g2g_core::{G2gError, MultiOutputSink, OutputSink, PipelinePacket, PushOutcome};

/// Access units a pad may run ahead of the drain loop before its session blocks,
/// so a stalled branch backs its own publisher up rather than the others.
pub(crate) const PAD_QUEUE: usize = 4;

/// One pad's downstream end. The sessions are polled concurrently in a single
/// task, so they cannot each hold the [`MultiOutputSink`]; each pushes onto the
/// shared channel tagged with its output port, and [`forward_pads`], which owns
/// the sink, forwards it.
#[derive(Debug)]
pub(crate) struct PadSink {
    port: usize,
    tx: Sender<(usize, PipelinePacket)>,
    /// The in-flight tagged packet of a blocked push (the drain channel wants
    /// `(port, packet)`, so the caller's slot cannot hold it directly).
    staged: Option<(usize, PipelinePacket)>,
}

impl PadSink {
    pub(crate) fn new(port: usize, tx: Sender<(usize, PipelinePacket)>) -> Self {
        Self {
            port,
            tx,
            staged: None,
        }
    }
}

impl OutputSink for PadSink {
    fn begin_push(&mut self) {
        self.staged = None;
    }

    fn poll_push(
        &mut self,
        cx: &mut core::task::Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        use core::task::Poll;
        if self.staged.is_none() {
            let taken = packet.take().expect("poll_push without a packet");
            self.staged = Some((self.port, taken));
        }
        // The drain loop is gone only once the graph is shutting down.
        match self.tx.poll_send(cx, &mut self.staged) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Ok(())) => Poll::Ready(Ok(PushOutcome::Accepted)),
            Poll::Ready(Err(_)) => {
                self.staged = None;
                Poll::Ready(Err(G2gError::Shutdown))
            }
        }
    }
}

/// Run `producers`, which push through [`PadSink`]s, while forwarding what they
/// queue on `rx` to `out`, then flush the queue once they and their senders are
/// gone.
pub(crate) async fn forward_pads<T>(
    producers: impl Future<Output = T>,
    rx: &Receiver<(usize, PipelinePacket)>,
    out: &mut dyn MultiOutputSink,
) -> Result<T, G2gError> {
    let mut producers = core::pin::pin!(producers);
    let finished = loop {
        tokio::select! {
            biased;
            outcome = &mut producers => break outcome,
            item = rx.recv() => {
                if let Some((port, packet)) = item {
                    out.push_to(port, packet).await?;
                }
            }
        }
    };
    while let Some((port, packet)) = rx.recv().await {
        out.push_to(port, packet).await?;
    }
    Ok(finished)
}
