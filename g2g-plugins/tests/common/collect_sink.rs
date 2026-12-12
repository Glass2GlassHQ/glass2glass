// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::element::{AsyncElement, OutputSink, PushOutcome};
use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::{Caps, ConfigureOutcome, G2gError};

#[derive(Debug, Default)]
pub(crate) struct CollectSink {
    pub(crate) packets: Vec<PipelinePacket>,
}

impl OutputSink for CollectSink {
    fn poll_push(
        &mut self,
        _cx: &mut core::task::Context<'_>,
        packet_slot: &mut Option<PipelinePacket>,
    ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
        self.packets
            .push(packet_slot.take().expect("poll_push without a packet"));
        core::task::Poll::Ready(Ok(PushOutcome::Accepted))
    }
}

// as a graph's sink it records every packet it is handed
impl AsyncElement for CollectSink {
    type ProcessFuture<'a>
        = core::future::Ready<Result<(), G2gError>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        self.packets.push(packet);
        core::future::ready(Ok(()))
    }
}

#[allow(dead_code)] // not every test file that collects packets feeds a byte stream
pub(crate) async fn feed_in_chunks<E: AsyncElement>(
    element: &mut E,
    bytes: &[u8],
    sink: &mut CollectSink,
) {
    const READ_CHUNK_LEN: usize = 4096;
    for chunk in bytes.chunks(READ_CHUNK_LEN) {
        let frame = Frame::from_system_bytes(chunk.to_vec(), FrameTiming::default(), 0);
        element
            .process(PipelinePacket::DataFrame(frame), sink)
            .await
            .expect("process chunk");
    }
    element
        .process(PipelinePacket::Eos, sink)
        .await
        .expect("Eos");
}
