// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Output selector (`output-selector`). Routes the single input to exactly one of
//! its N outputs, chosen by the `active-pad` property; the other outputs receive
//! no frames. The g2g analog of GStreamer's `output-selector`, switchable live.
//! `no_std`.
//!
//! Every output carries the input caps (a broadcast-tee fan-out, not a content
//! demux), so timing / caps changes are broadcast to all outputs while only the
//! active output gets data. That keeps an inactive branch negotiated, so a live
//! switch to it works without renegotiation.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;

use g2g_core::{
    Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, G2gError, MultiOutputElement,
    MultiOutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
};

#[derive(Debug)]
pub struct OutputSelector {
    ports: usize,
    active: usize,
}

impl OutputSelector {
    pub fn new(ports: usize) -> Self {
        assert!(ports > 0, "OutputSelector needs at least one output");
        Self { ports, active: 0 }
    }

    pub fn with_active(mut self, active: usize) -> Self {
        self.active = active.min(self.ports - 1);
        self
    }
}

pub(crate) async fn push_to_every_port(
    packet: PipelinePacket,
    out: &mut dyn MultiOutputSink,
) -> Result<(), G2gError> {
    for port in 0..out.port_count() {
        let copy = match &packet {
            PipelinePacket::CapsChanged(caps) => PipelinePacket::CapsChanged(caps.clone()),
            PipelinePacket::Segment(segment) => PipelinePacket::Segment(*segment),
            PipelinePacket::Flush => PipelinePacket::Flush,
            PipelinePacket::SpliceInfo(section) => PipelinePacket::SpliceInfo(section.share()),
            &PipelinePacket::Gap {
                pts_ns,
                duration_ns,
            } => PipelinePacket::Gap {
                pts_ns,
                duration_ns,
            },
            // the runner sends the end of stream to every output after `process` returns
            _ => return Ok(()),
        };
        out.push_to(port, copy).await?;
    }
    Ok(())
}

impl MultiOutputElement for OutputSelector {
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
            "Output selector",
            "Generic",
            "Sends the input to the one output the active-pad property picks",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        OUTPUTSELECTOR_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "active-pad" => {
                let idx = value.as_uint().ok_or(PropError::Type)? as usize;
                if idx >= self.ports {
                    return Err(PropError::Value);
                }
                self.active = idx;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "active-pad" => Some(PropValue::Uint(self.active as u64)),
            _ => None,
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn MultiOutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                // Data goes only to the active output.
                PipelinePacket::DataFrame(_) => {
                    out.push_to(self.active, packet).await?;
                }
                // an inactive branch has the current caps and segment when a switch reaches it
                control => push_to_every_port(control, out).await?,
            }
            Ok(())
        })
    }
}

static OUTPUTSELECTOR_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "active-pad",
    PropKind::Uint,
    "index of the output to route to",
)];

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use g2g_core::{Frame, FrameTiming, PushOutcome};

    #[derive(Default)]
    struct CollectSink {
        // per-port received sequences.
        got: Vec<Vec<u64>>,
    }
    impl CollectSink {
        fn new(ports: usize) -> Self {
            Self {
                got: (0..ports).map(|_| Vec::new()).collect(),
            }
        }
    }
    impl MultiOutputSink for CollectSink {
        fn poll_push_to(
            &mut self,
            _cx: &mut core::task::Context<'_>,
            port: usize,
            packet_slot: &mut Option<PipelinePacket>,
        ) -> core::task::Poll<Result<PushOutcome, G2gError>> {
            let packet = packet_slot.take().expect("poll_push without a packet");

            if let PipelinePacket::DataFrame(f) = &packet {
                self.got[port].push(f.sequence);
            }
            core::task::Poll::Ready(Ok(PushOutcome::Accepted))
        }
        fn port_count(&self) -> usize {
            self.got.len()
        }
    }

    fn frame(seq: u64) -> PipelinePacket {
        PipelinePacket::DataFrame(Frame::from_system_bytes(
            vec![0u8; 4],
            FrameTiming::default(),
            seq,
        ))
    }

    #[tokio::test]
    async fn routes_to_active_output_only() {
        let mut s = OutputSelector::new(2);
        let mut out = CollectSink::new(2);
        s.process(frame(1), &mut out).await.unwrap();
        s.set_property("active-pad", PropValue::Uint(1)).unwrap();
        s.process(frame(2), &mut out).await.unwrap();
        assert_eq!(out.got[0], vec![1]);
        assert_eq!(out.got[1], vec![2]);
    }

    #[test]
    fn active_pad_out_of_range_rejected() {
        let mut s = OutputSelector::new(2);
        assert_eq!(
            s.set_property("active-pad", PropValue::Uint(9))
                .unwrap_err(),
            PropError::Value
        );
    }
}
