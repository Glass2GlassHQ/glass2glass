// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::{ready, Ready};

use g2g_core::element::BoxFuture;
use g2g_core::runtime::SourceLoop;
use g2g_core::{Caps, ConfigureOutcome, G2gError, OutputSink, PipelinePacket};

#[derive(Debug)]
pub(crate) struct ScriptedSource {
    pub(crate) caps: Caps,
    pub(crate) packets: Vec<PipelinePacket>,
}

impl SourceLoop for ScriptedSource {
    type RunFuture<'a> = BoxFuture<'a, Result<u64, G2gError>>;
    type CapsFuture<'a> = Ready<Result<Caps, G2gError>>;

    fn intercept_caps(&mut self) -> Self::CapsFuture<'_> {
        ready(Ok(self.caps.clone()))
    }

    fn configure_pipeline(&mut self, _caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let packets = core::mem::take(&mut self.packets);
            let count = packets.len() as u64;
            for packet in packets {
                out.push(packet).await?;
            }
            Ok(count)
        })
    }
}
