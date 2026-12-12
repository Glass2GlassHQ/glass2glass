// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::element::AsyncElement;
use g2g_core::frame::PipelinePacket;
use g2g_core::{Caps, G2gError};
use g2g_plugins::rtppayloader::{PayloadedCodec, RtpPayloader};
use g2g_plugins::udpsink::UdpSink;

#[path = "collect_sink.rs"]
pub(crate) mod collect_sink;

use collect_sink::CollectSink;

// a payloader feeding a udpsink, linked the way `rtph264pay ! udpsink` links them
pub(crate) struct PayloadedUdpSink {
    pub(crate) payloader: RtpPayloader,
    pub(crate) sink: UdpSink,
}

impl PayloadedUdpSink {
    pub(crate) fn new(codec: PayloadedCodec, input: &Caps, mut sink: UdpSink) -> Self {
        let mut payloader = RtpPayloader::new(codec);
        payloader
            .configure_pipeline(input)
            .expect("the payloader takes the input caps");
        sink.configure_pipeline(&Caps::ANY_RTP)
            .expect("udpsink takes RTP");
        Self { payloader, sink }
    }

    pub(crate) async fn process(&mut self, packet: PipelinePacket) -> Result<(), G2gError> {
        let mut discarded = CollectSink::default();
        // the runner, not the payloader, carries EOS on to the sink
        if matches!(packet, PipelinePacket::Eos) {
            return self.sink.process(packet, &mut discarded).await;
        }
        let mut payloaded = CollectSink::default();
        self.payloader.process(packet, &mut payloaded).await?;
        for packet in payloaded.packets {
            self.sink.process(packet, &mut discarded).await?;
        }
        Ok(())
    }
}
