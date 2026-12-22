// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;

use g2g_core::{
    Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, G2gError, MultiOutputElement,
    MultiOutputSink, PipelinePacket,
};

use crate::outputselector::push_to_every_port;

#[derive(Debug)]
pub struct RoundRobin {
    ports: usize,
    next_port: usize,
}

impl RoundRobin {
    pub fn new(ports: usize) -> Self {
        assert!(ports > 0, "RoundRobin needs at least one output");
        Self {
            ports,
            next_port: 0,
        }
    }
}

impl MultiOutputElement for RoundRobin {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_input(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Round robin",
            "Generic",
            "Sends each frame to the next output in turn",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::DataFrame(_) => {
                    let port = self.next_port;
                    self.next_port = (port + 1) % self.ports;
                    out.push_to(port, packet).await?;
                }
                control => push_to_every_port(control, out).await?,
            }
            Ok(())
        })
    }
}
