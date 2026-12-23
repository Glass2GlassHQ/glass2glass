// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::bus::BusHandle;
use crate::caps::{Caps, CapsSet};
use crate::element::{
    AsyncElement, CollectedPackets, ConfigureOutcome, DynAsyncElement, OutputSink, Reconfigure,
};
use crate::error::G2gError;
use crate::format_element::CapsConstraint;
use crate::frame::PipelinePacket;
use crate::g2g_error;
use crate::log::{short_type_name, LogName, LogSource};
use crate::memory::{DomainSet, GpuDevice, MemoryDomainKind};
use crate::query::{AllocationParams, LatencyReport};
use crate::runtime::autoplug::{is_raw_audio, is_raw_video, Registry};
use crate::runtime::launch::{decode_chain, ParseError};
use crate::runtime::solver::{resolve_forward_output, ForwardResolve};
use crate::segment::Segment;
use crate::stream::StreamType;

const PICTURE_CONVERTER: &str = "videoconvert";
const SOUND_CONVERTER: &str = "audioconvert";

type Chain = Vec<Box<dyn DynAsyncElement>>;

// decodes a stream that changes its codec, into the raw format it decoded to first
pub(crate) struct ItemDecoder {
    registry: Arc<Registry>,
    preferred: MemoryDomainKind,
    input: Caps,
    chain: Chain,
    // configured for `input`, and takes over from `chain` at the change of codec
    next_chain: Option<Chain>,
    output: Option<Caps>,
    segment: Option<Segment>,
    live: bool,
    bus: Option<BusHandle>,
    allocation: Option<AllocationParams>,
    log_name: LogName,
}

impl ItemDecoder {
    pub(crate) fn new(
        registry: Arc<Registry>,
        input: &Caps,
        preferred: MemoryDomainKind,
    ) -> Result<Self, ParseError> {
        let chain = build_chain(&registry, input, preferred, None)?;
        Ok(Self {
            registry,
            preferred,
            input: input.clone(),
            chain,
            next_chain: None,
            output: None,
            segment: None,
            live: false,
            bus: None,
            allocation: None,
            log_name: LogName::new(),
        })
    }

    fn chain_for(&self, input: &Caps) -> Result<Chain, G2gError> {
        let mut chain = build_chain(&self.registry, input, self.preferred, self.output.as_ref())
            .map_err(|error| {
                g2g_error!(self, "{error}");
                G2gError::CapsMismatch
            })?;
        for element in &mut chain {
            element.configure_liveness(self.live);
            if let Some(bus) = &self.bus {
                element.set_bus(bus.clone());
            }
        }
        configure_chain(&mut chain, input, self.output.as_ref())?;
        if let (Some(allocation), Some(last)) = (&self.allocation, chain.last_mut()) {
            last.configure_allocation(allocation);
        }
        Ok(chain)
    }
}

fn is_raw(caps: &Caps) -> bool {
    is_raw_video(caps) || is_raw_audio(caps)
}

fn same_raw_format(first: &Caps, second: &Caps) -> bool {
    match (first, second) {
        (Caps::RawVideo { format: a, .. }, Caps::RawVideo { format: b, .. }) => a == b,
        (Caps::Audio { format: a, .. }, Caps::Audio { format: b, .. }) => a == b,
        _ => false,
    }
}

fn same_codec(first: &Caps, second: &Caps) -> bool {
    match (first, second) {
        (Caps::CompressedVideo { codec: a, .. }, Caps::CompressedVideo { codec: b, .. }) => a == b,
        _ => same_raw_format(first, second),
    }
}

fn constraints_of(chain: &Chain) -> Vec<CapsConstraint<'_>> {
    chain
        .iter()
        .map(|element| element.caps_constraint_as_transform())
        .collect()
}

fn derive_through(constraints: &[CapsConstraint<'_>], input: &Caps) -> CapsSet {
    let mut link = CapsSet::one(input.clone());
    for constraint in constraints {
        link = link
            .alternatives()
            .iter()
            .map(|caps| constraint.derive_output(caps))
            .fold(CapsSet::from_alternatives(Vec::new()), |all, made| {
                all.union(&made)
            });
    }
    link
}

fn build_chain(
    registry: &Registry,
    input: &Caps,
    preferred: MemoryDomainKind,
    output: Option<&Caps>,
) -> Result<Chain, ParseError> {
    let kind = StreamType::of(input);
    let raw = |caps: &Caps| is_raw(caps) && StreamType::of(caps) == kind;
    let plug = |target: &dyn Fn(&Caps) -> bool| {
        decode_chain(registry, input, target, preferred, &[])
            .ok_or_else(|| ParseError::no_decode_chain(input))
    };
    let Some(output) = output else {
        return plug(&raw);
    };
    let mut chain = plug(&|caps| same_raw_format(caps, output)).or_else(|_| plug(&raw))?;
    // a decoder can be built with another output than the one the search picked it for
    let decoded = derive_through(&constraints_of(&chain), input);
    if decoded
        .alternatives()
        .iter()
        .any(|caps| same_raw_format(caps, output))
    {
        return Ok(chain);
    }
    let converter = match kind {
        StreamType::Audio => SOUND_CONVERTER,
        _ => PICTURE_CONVERTER,
    };
    let converter = registry
        .make_element(converter)
        .ok_or_else(|| ParseError::UnknownElement(converter.to_string()))?;
    chain.push(converter);
    Ok(chain)
}

fn configure(element: &mut dyn DynAsyncElement, caps: &Caps) -> Result<(), G2gError> {
    match element.configure_pipeline(caps)? {
        ConfigureOutcome::Accepted => Ok(()),
        ConfigureOutcome::ReFixate(_) => Err(G2gError::CapsMismatch),
    }
}

fn configure_chain(chain: &mut Chain, input: &Caps, output: Option<&Caps>) -> Result<(), G2gError> {
    let mut link = input.clone();
    let elements = chain.len();
    for (index, element) in chain.iter_mut().enumerate() {
        let made = match output {
            Some(output) if index + 1 == elements => Some(output.clone()),
            _ => {
                let constraint = element.caps_constraint_as_transform();
                let made = constraint.derive_output(&link);
                made.alternatives().first().cloned()
            }
        };
        configure(element.as_mut(), &link)?;
        if let Some(made) = made {
            element.configure_output(&made)?;
            link = made;
        }
    }
    Ok(())
}

async fn hand_to(
    element: &mut dyn DynAsyncElement,
    packet: PipelinePacket,
    output: Option<&Caps>,
    out: &mut dyn OutputSink,
) -> Result<(), G2gError> {
    let packet = match packet {
        PipelinePacket::CapsChanged(caps) => {
            let made = resolve_forward_output(
                &element.caps_constraint_as_transform(),
                &caps,
                None,
                output,
            );
            configure(element, &caps)?;
            // `AsyncElement::process` takes the output caps of the element in a `CapsChanged`
            PipelinePacket::CapsChanged(match made {
                ForwardResolve::Fixed(made) => {
                    element.configure_output(&made)?;
                    made
                }
                _ => caps,
            })
        }
        packet => packet,
    };
    element.process(packet, out).await
}

fn without_end_of_stream(sent: CollectedPackets) -> impl Iterator<Item = PipelinePacket> {
    sent.packets
        .into_iter()
        .filter(|packet| !matches!(packet, PipelinePacket::Eos))
}

async fn run_through(
    chain: &mut Chain,
    packet: PipelinePacket,
    output: Option<&Caps>,
    out: &mut dyn OutputSink,
) -> Result<(), G2gError> {
    let ends = matches!(packet, PipelinePacket::Eos);
    let Some((last, earlier)) = chain.split_last_mut() else {
        if !ends {
            out.push(packet).await?;
        }
        return Ok(());
    };
    let mut packets = Vec::from([packet]);
    for element in earlier {
        let mut sent = CollectedPackets::default();
        for packet in packets {
            hand_to(element.as_mut(), packet, None, &mut sent).await?;
        }
        packets = without_end_of_stream(sent).collect();
        if ends {
            packets.push(PipelinePacket::Eos);
        }
    }
    for packet in packets {
        hand_to(last.as_mut(), packet, output, out).await?;
    }
    Ok(())
}

impl AsyncElement for ItemDecoder {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    // empty for another codec, whose raw caps are known once it decodes
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        let constraints = constraints_of(&self.chain);
        let format = self.output.clone();
        CapsConstraint::DerivedOutput(Box::new(move |input| {
            let made = derive_through(&constraints, input);
            let decoded = |caps: &&Caps| {
                is_raw(caps)
                    && format
                        .as_ref()
                        .is_none_or(|format| same_raw_format(format, caps))
            };
            CapsSet::from_alternatives(
                made.alternatives()
                    .iter()
                    .filter(decoded)
                    .cloned()
                    .collect(),
            )
        }))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if same_codec(&self.input, absolute_caps) {
            configure_chain(&mut self.chain, absolute_caps, self.output.as_ref())?;
        } else {
            self.next_chain = Some(self.chain_for(absolute_caps)?);
        }
        self.input = absolute_caps.clone();
        Ok(ConfigureOutcome::Accepted)
    }

    fn configure_output(&mut self, output_caps: &Caps) -> Result<(), G2gError> {
        self.output = Some(output_caps.clone());
        match self.chain.last_mut() {
            Some(last) => last.configure_output(output_caps),
            None => Ok(()),
        }
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            let output = self.output.as_ref();
            let packet = match packet {
                PipelinePacket::CapsChanged(_) => {
                    if let Some(next_chain) = self.next_chain.take() {
                        let mut held = CollectedPackets::default();
                        run_through(&mut self.chain, PipelinePacket::Eos, output, &mut held)
                            .await?;
                        for packet in without_end_of_stream(held) {
                            out.push(packet).await?;
                        }
                        self.chain = next_chain;
                        if let Some(segment) = self.segment {
                            let segment = PipelinePacket::Segment(segment);
                            let mut already_sent = CollectedPackets::default();
                            run_through(&mut self.chain, segment, output, &mut already_sent)
                                .await?;
                        }
                    }
                    // the runner's packet has the raw caps it expects this element to make
                    PipelinePacket::CapsChanged(self.input.clone())
                }
                PipelinePacket::Segment(segment) => {
                    self.segment = Some(segment);
                    PipelinePacket::Segment(segment)
                }
                packet => packet,
            };
            run_through(&mut self.chain, packet, output, out).await
        })
    }

    fn latency(&self) -> LatencyReport {
        self.chain
            .iter()
            .map(|element| element.latency())
            .fold(LatencyReport::ZERO, LatencyReport::combine)
    }

    fn configure_liveness(&mut self, live: bool) {
        self.live = live;
        for element in &mut self.chain {
            element.configure_liveness(live);
        }
    }

    fn output_memory(&self) -> MemoryDomainKind {
        self.chain
            .last()
            .map_or(MemoryDomainKind::System, |last| last.output_memory())
    }

    fn output_domains(&self) -> DomainSet {
        self.chain
            .last()
            .map_or(DomainSet::only(MemoryDomainKind::System), |last| {
                last.output_domains()
            })
    }

    fn input_domains(&self) -> DomainSet {
        self.chain
            .first()
            .map_or(DomainSet::ALL, |first| first.input_domains())
    }

    fn gpu_device(&self) -> Option<GpuDevice> {
        self.chain.last().and_then(|last| last.gpu_device())
    }

    fn propose_allocation(&self, caps: &Caps) -> Option<AllocationParams> {
        self.chain
            .first()
            .and_then(|first| first.propose_allocation(caps))
    }

    fn configure_allocation(&mut self, params: &AllocationParams) {
        self.allocation = Some(params.clone());
        if let Some(last) = self.chain.last_mut() {
            last.configure_allocation(params);
        }
    }

    fn take_reconfigure(&mut self) -> Option<Reconfigure> {
        self.chain
            .last_mut()
            .and_then(|last| last.take_reconfigure())
    }

    fn handles_qos(&self) -> bool {
        self.chain.last().is_some_and(|last| last.handles_qos())
    }

    fn relays_qos(&self) -> bool {
        self.chain.last().is_none_or(|last| last.relays_qos())
    }

    #[cfg(feature = "metadata")]
    fn meta_transform(&self) -> Option<crate::meta::Transform> {
        self.chain.last().and_then(|last| last.meta_transform())
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn set_bus(&mut self, bus: BusHandle) {
        for element in &mut self.chain {
            element.set_bus(bus.clone());
        }
        self.bus = Some(bus);
    }
}

impl LogSource for ItemDecoder {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}
