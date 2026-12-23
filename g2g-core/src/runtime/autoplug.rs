// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Auto-plug: a runtime element registry plus a decode-chain search over the
//! static pad-template metadata (design/caps.md, design/TODO.md "Auto-plug /
//! element registry / `decodebin`-equivalent").
//!
//! GStreamer's `decodebin` takes the caps coming off a source and walks the
//! registry for a chain of element factories whose pad templates compose from
//! that input down to raw, then instantiates the chain as a bin. We have the
//! type-level metadata already ([`PadTemplates`], [`PadTemplate`]) and a solver
//! that answers "can A's source feed B's sink?" ([`pad_link`]); what was
//! missing was (a) a runtime enumeration of element types and (b) the search
//! that composes their templates into an ordered chain.
//!
//! Two layers, split by what they need:
//! - **Search** (`runtime`, no_std + alloc). [`ElementDesc`] is a name + its
//!   pad templates; [`find_chain`] runs a breadth-first search over caps states,
//!   each edge an element whose sink accepts the current caps, until an
//!   element's source produces caps satisfying the target. Shortest chain wins.
//!   This is the intellectual core and is testable without constructing a
//!   single element.
//! - **Registry** (`std`). [`Registry`] pairs each [`ElementDesc`] with a
//!   parameterless factory producing a boxed [`DynAsyncElement`], so
//!   [`Registry::autoplug`] returns the instantiated chain ready to splice onto
//!   [`run_graph`](crate::runtime::run_graph) as a sub-graph of transforms.
//!
//! The search picks element *types*; it does not fixate geometry or framerate.
//! A decoder's source template is "raw video at any geometry", so the search
//! state stays open and the concrete values are chosen later at instance
//! negotiation when the chain is run. The target is therefore a shape predicate
//! (see [`is_raw_video`]), not a fixed caps.

use alloc::vec::Vec;

use crate::caps::{Caps, CapsSet, RawVideoFormat};
use crate::memory::MemoryDomainKind;
use crate::pad_template::{pad_link, PadCaps, PadDirection, PadTemplate};
use crate::runtime::solver::NegotiationFailure;

/// Whether an element's path is hardware-accelerated. This is independent of
/// where the output frames land ([`CapabilityDescriptor::output_memory`]): an
/// ffmpeg VA-API decoder is hardware yet downloads to `System`, while a CPU
/// decoder is software and `System`. Auto-plug can prefer / avoid hardware per
/// request (throughput vs power) separately from the memory domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Acceleration {
    /// CPU / pure-software path (the default).
    #[default]
    Software,
    /// Fixed-function / GPU / platform hardware decode or encode.
    Hardware,
}

/// What an element offers the auto-plug search beyond its pad templates: the
/// signals used to choose among several elements that satisfy the same caps.
///
/// This generalizes a bare output-memory tag, the principled alternative to a
/// flat global rank. A single integer cannot express that the best element is
/// context-dependent (a hardware decoder that keeps frames on the GPU beats a
/// faster one that forces a PCIe download when the consumer is GPU-resident), so
/// [`score`](Self::score) ranks a candidate against a [`SelectionContext`]; the
/// numeric [`rank`](Self::rank) is only the deterministic tiebreaker among
/// otherwise-equal candidates (the explicit-override knob GStreamer's rank gets
/// right). All-default descriptors score equally, so registration order decides,
/// leaving a plain pipeline's selection unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapabilityDescriptor {
    /// The memory feature the source pad emits (a `decodebin` caps feature,
    /// GStreamer's `memory:CUDAMemory` analog). Caps geometry / format is in the
    /// pad templates; the *memory domain* is not, so it rides here. Matching the
    /// consumer's domain avoids a copy / download (e.g. pick `NvDec` -> `Cuda`).
    pub output_memory: MemoryDomainKind,
    /// Hardware vs software path.
    pub acceleration: Acceleration,
    /// Deterministic tiebreaker among candidates of equal score (higher wins);
    /// default 0. Use it to order otherwise-equivalent backends (e.g. two ffmpeg
    /// codecs), or as an operator override, not as the primary selector.
    pub rank: i16,
    pub cost: FrameCost,
}

impl Default for CapabilityDescriptor {
    fn default() -> Self {
        Self {
            output_memory: MemoryDomainKind::System,
            acceleration: Acceleration::Software,
            rank: 0,
            cost: FrameCost::UNKNOWN,
        }
    }
}

// wall time of one frame through an element
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameCost {
    pub fixed_us: u32,
    pub per_megapixel_us: u32,
}

impl FrameCost {
    // adds nothing to a chain's cost and does not make the chain priced
    pub const UNKNOWN: Self = Self {
        fixed_us: 0,
        per_megapixel_us: 0,
    };

    fn is_known(self) -> bool {
        self != Self::UNKNOWN
    }

    fn micros(self, pixels: u64) -> u64 {
        let scaled = u64::from(self.per_megapixel_us).saturating_mul(pixels) / PIXELS_PER_MEGAPIXEL;
        u64::from(self.fixed_us).saturating_add(scaled)
    }
}

// wall time of the converter the runner splices on a `from` to `to` edge, per megabyte of frame
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DomainTransferCost {
    pub from: MemoryDomainKind,
    pub to: MemoryDomainKind,
    pub per_megabyte_us: u32,
}

const PIXELS_PER_MEGAPIXEL: u64 = 1_000_000;
const BYTES_PER_MEGABYTE: u64 = 1_000_000;

// the rank `G2G_PLUGIN_FEATURE_RANK`'s `max` sets, which cost never overrides
const PINNED_RANK: i16 = i16::MAX;

impl CapabilityDescriptor {
    /// Score this candidate against what the search wants; higher is tried first.
    /// Memory-domain match dominates (it removes a download, the structural win),
    /// then a hardware preference, then the explicit [`rank`](Self::rank).
    pub fn score(&self, ctx: &SelectionContext) -> i32 {
        let mut s = 0i32;
        if self.output_memory == ctx.preferred_memory {
            s += 1000;
        }
        if ctx.prefer_hardware && self.acceleration == Acceleration::Hardware {
            s += 100;
        }
        s + self.rank as i32
    }
}

/// What the auto-plug search optimizes for among elements that satisfy the same
/// caps. The default (`System` memory, no hardware preference) reproduces a plain
/// pipeline's selection, so existing behavior is unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SelectionContext {
    /// The memory domain the consumer wants the frames in (avoids a download when
    /// it matches a producer's [`CapabilityDescriptor::output_memory`]).
    pub preferred_memory: MemoryDomainKind,
    /// Prefer a hardware path when one is available.
    pub prefer_hardware: bool,
}

/// An element type's autoplug-relevant metadata: a display name and its static
/// pad templates (typically `<E as PadTemplates>::pad_templates()`). The search
/// reads only the first sink and first source template; multi-pad elements
/// (tees, muxers) are not auto-plug candidates and are simply never matched.
#[derive(Debug, Clone)]
pub struct ElementDesc {
    /// Human-readable type name, used to report the chosen chain.
    pub name: &'static str,
    /// The element type's pad templates, in declaration order.
    pub templates: Vec<PadTemplate>,
    /// Auto-plug selection signals (output memory, hardware, rank): how the
    /// search picks this among elements satisfying the same caps. See
    /// [`CapabilityDescriptor`].
    pub capabilities: CapabilityDescriptor,
    // a limit the template cannot state, like a hardware minimum size
    pub accepts_input: Option<fn(&Caps) -> bool>,
    // output caps that depend on the input caps, which a fixed source template cannot state
    pub derive_output: Option<fn(&Caps) -> CapsSet>,
}

impl ElementDesc {
    /// Build a descriptor from a name and its pad templates. The capabilities
    /// default (software, `System` memory, rank 0); tag a GPU / hardware producer
    /// with the builders below.
    pub fn new(name: &'static str, templates: Vec<PadTemplate>) -> Self {
        Self {
            name,
            templates,
            capabilities: CapabilityDescriptor::default(),
            accepts_input: None,
            derive_output: None,
        }
    }

    /// Tag the memory feature this element's source pad produces. Builder form.
    pub fn with_output_memory(mut self, kind: MemoryDomainKind) -> Self {
        self.capabilities.output_memory = kind;
        self
    }

    /// Tag this element's path as hardware-accelerated. Builder form.
    pub fn with_acceleration(mut self, acceleration: Acceleration) -> Self {
        self.capabilities.acceleration = acceleration;
        self
    }

    /// Set the deterministic tiebreaker rank (higher wins among equal scores).
    pub fn with_rank(mut self, rank: i16) -> Self {
        self.capabilities.rank = rank;
        self
    }

    pub fn with_cost(mut self, cost: FrameCost) -> Self {
        self.capabilities.cost = cost;
        self
    }

    /// The memory feature the element's source pad emits.
    pub fn output_memory(&self) -> MemoryDomainKind {
        self.capabilities.output_memory
    }

    /// First sink (input) pad template, if any.
    fn sink(&self) -> Option<&PadTemplate> {
        self.templates
            .iter()
            .find(|t| t.direction == PadDirection::Sink)
    }

    /// First source (output) pad template, if any.
    fn source(&self) -> Option<&PadTemplate> {
        self.templates
            .iter()
            .find(|t| t.direction == PadDirection::Source)
    }

    /// If this element accepts caps shaped like `input` on its sink pad, the
    /// caps set its source pad can then produce; `None` if it has no sink or
    /// source pad, or its sink rejects `input`.
    ///
    /// Acceptance reuses the negotiation solver: `input` is wrapped as a
    /// producer and linked against the sink template. An `Unfixable` link (both
    /// sides still open, e.g. geometry `Any` feeding `Any`) counts as accepted,
    /// since the search resolves shapes, not concrete values, exactly as
    /// [`types_can_link`](crate::pad_template::types_can_link) does.
    fn step(&self, input: &Caps) -> Option<CapsSet> {
        let sink = self.sink()?;
        let source = self.source()?;
        let input_as_src = PadTemplate::source(CapsSet::one(input.clone()));
        match pad_link(&input_as_src, sink) {
            Ok(_) | Err(NegotiationFailure::Unfixable { .. })
                if self.accepts_input.is_none_or(|accepts| accepts(input)) =>
            {
                if let Some(derive) = self.derive_output {
                    let derived = derive(input);
                    return (!derived.is_empty()).then_some(derived);
                }
                match &source.caps {
                    PadCaps::Fixed(set) => Some(set.clone()),
                    // A wildcard source pad produces nothing concrete to advance on.
                    PadCaps::Any => None,
                }
            }
            _ => None,
        }
    }
}

/// Shape predicate: the caps are raw (decoded) video. The canonical
/// `decodebin` target, "walk from this input down to raw video." Bayer sensor
/// samples are not decoded yet, since they still need a demosaic.
pub fn is_raw_video(caps: &Caps) -> bool {
    matches!(caps, Caps::RawVideo { format, .. } if !matches!(format, RawVideoFormat::Bayer(_)))
}

/// Shape predicate: the caps are raw (decoded) PCM audio. The audio half of the
/// `decodebin` target, "walk down to raw audio." [`Caps::Audio`] is overloaded:
/// it also carries compressed AAC / Opus (the demuxer / parser output), so this
/// matches only the PCM formats, not a compressed stream still labelled `Audio`.
pub fn is_raw_audio(caps: &Caps) -> bool {
    matches!(caps, Caps::Audio { format, .. } if crate::caps::pcm_gst_format(*format).is_some())
}

/// One element on an auto-plugged chain: which registered [`ElementDesc`] it is
/// (`index` into the searched slice) and the output caps the search chose for it
/// (the source-pad alternative it was matched to produce). The caps pin the
/// media type and format the element must emit, which a format-flexible element
/// (a converter, a multi-format decoder) needs to be constructed; geometry and
/// framerate may still be open and fixate later at instance negotiation.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainLink {
    /// Index into the `descs` slice passed to [`find_chain`].
    pub index: usize,
    /// The caps this element was chosen to produce on its source pad.
    pub output: Caps,
}

/// Find the shortest chain of registered element types that converts `input`
/// caps into caps satisfying `target`, returning the chain in order (upstream
/// first): for each hop, the descriptor index and the output caps the search
/// picked for it.
///
/// Returns `Some(vec![])` if `input` already satisfies `target` (no elements
/// needed), or `None` if no chain exists within `max_depth` hops. The search is
/// breadth-first over caps states, so the first chain found is the shortest. An
/// element is never used twice on the same path, which terminates same-shape
/// loops (e.g. a parser whose sink and source are both H.264).
pub fn find_chain(
    descs: &[ElementDesc],
    input: &Caps,
    target: &dyn Fn(&Caps) -> bool,
    max_depth: usize,
) -> Option<Vec<ChainLink>> {
    find_chain_preferring(descs, input, target, max_depth, MemoryDomainKind::System)
}

/// Like [`find_chain`], but biases ties toward a chain whose terminal element
/// emits the `preferred` memory feature. Thin wrapper over [`find_chain_with`]
/// with a memory-only [`SelectionContext`] and no domain transfer costs.
pub fn find_chain_preferring(
    descs: &[ElementDesc],
    input: &Caps,
    target: &dyn Fn(&Caps) -> bool,
    max_depth: usize,
    preferred: MemoryDomainKind,
) -> Option<Vec<ChainLink>> {
    find_chain_with(
        descs,
        input,
        target,
        max_depth,
        memory_only_context(preferred),
        &[],
    )
}

fn memory_only_context(preferred: MemoryDomainKind) -> SelectionContext {
    SelectionContext {
        preferred_memory: preferred,
        prefer_hardware: false,
    }
}

/// Like [`find_chain`], but scores candidates against `ctx` ([`SelectionContext`])
/// to choose among elements that satisfy the same caps. Among equal-length
/// chains, the higher-scoring candidate ([`CapabilityDescriptor::score`]) is
/// tried first, so a GPU consumer can request `Cuda` and get `NvDec` ahead of a
/// CPU decoder.
///
/// The context only reorders which candidate is *tried first* at each hop; if no
/// chain matching the preference exists, the search still finds any valid one. A
/// default `ctx` scores every candidate equally, so the visit order is
/// registration order and a plain pipeline's selection is unchanged.
///
/// When `input` carries a fixed width and height and the first chain found is
/// priced, the search goes on past it and returns the cheapest priced chain
/// within `max_depth`: the elements' [`FrameCost`]s at that size plus the
/// `transfer_costs` entry for moving the last element's output frame into
/// `ctx.preferred_memory`. A chain is priced when one of its elements has a
/// known cost and any transfer it needs is listed, so an element nobody
/// measured keeps the selection it had without costs. Ties keep the chain
/// found first. Otherwise, and whenever the first chain holds a `max`-pinned
/// element, the first chain found is the result, the shortest one.
pub fn find_chain_with(
    descs: &[ElementDesc],
    input: &Caps,
    target: &dyn Fn(&Caps) -> bool,
    max_depth: usize,
    ctx: SelectionContext,
    transfer_costs: &[DomainTransferCost],
) -> Option<Vec<ChainLink>> {
    if target(input) {
        return Some(Vec::new());
    }
    let pricing = ChainPricing::for_input(input, ctx.preferred_memory, transfer_costs);
    // Visit order: highest score first, ties broken by registration order (the
    // sort is stable). A default context scores all candidates 0, so this is
    // registration order (no behavior change).
    let mut order: Vec<usize> = (0..descs.len()).collect();
    order.sort_by_key(|&i| core::cmp::Reverse(descs[i].capabilities.score(&ctx)));
    let mut cheapest: Option<PricedChain> = None;
    // BFS frontier: each entry is a reached caps state and the element path
    // that produced it. Depth is bounded by max_depth so an unsatisfiable
    // target terminates even with cycle-free same-shape elements.
    let mut frontier: Vec<(Caps, Vec<ChainLink>)> = Vec::from([(input.clone(), Vec::new())]);
    for _ in 0..max_depth {
        let mut next: Vec<(Caps, Vec<ChainLink>)> = Vec::new();
        for (caps, path) in &frontier {
            for &i in &order {
                if path.iter().any(|link| link.index == i) {
                    continue;
                }
                let desc = &descs[i];
                let Some(out_set) = desc.step(caps) else {
                    continue;
                };
                for out in out_set.alternatives() {
                    let mut new_path = path.clone();
                    new_path.push(ChainLink {
                        index: i,
                        output: out.clone(),
                    });
                    if target(out) {
                        let finished =
                            settle_complete_chain(pricing.as_ref(), &mut cheapest, descs, new_path);
                        if finished.is_some() {
                            return finished;
                        }
                        continue;
                    }
                    let costs_too_much =
                        cheapest
                            .as_ref()
                            .zip(pricing.as_ref())
                            .is_some_and(|(best, pricing)| {
                                pricing.elements_cost(descs, &new_path) >= best.cost
                            });
                    if !costs_too_much {
                        next.push((out.clone(), new_path));
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    cheapest.map(|priced| priced.chain)
}

// the chain to return right away, or `None` while a cheaper one may still turn up
fn settle_complete_chain(
    pricing: Option<&ChainPricing<'_>>,
    cheapest: &mut Option<PricedChain>,
    descs: &[ElementDesc],
    chain: Vec<ChainLink>,
) -> Option<Vec<ChainLink>> {
    let Some(pricing) = pricing else {
        return Some(chain);
    };
    if let Some(best) = cheapest {
        if let Some(cost) = pricing.chain_cost(descs, &chain) {
            best.keep_cheaper(cost, chain);
        }
        return None;
    }
    let Some(cost) = pricing.first_chain_cost(descs, &chain) else {
        return Some(chain);
    };
    *cheapest = Some(PricedChain { cost, chain });
    None
}

// each element's cost at the input's fixed size, plus the transfer into the consumer's domain
#[derive(Debug)]
struct ChainPricing<'a> {
    width: u32,
    height: u32,
    preferred: MemoryDomainKind,
    transfer_costs: &'a [DomainTransferCost],
}

impl<'a> ChainPricing<'a> {
    // `None` unless both dimensions are fixed
    fn for_input(
        input: &Caps,
        preferred: MemoryDomainKind,
        transfer_costs: &'a [DomainTransferCost],
    ) -> Option<Self> {
        let (width, height, _) = input.dims()?;
        Some(Self {
            width: width.fixed()?,
            height: height.fixed()?,
            preferred,
            transfer_costs,
        })
    }

    fn pixels(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    fn elements_cost(&self, descs: &[ElementDesc], chain: &[ChainLink]) -> u64 {
        chain.iter().fold(0, |total, link| {
            total.saturating_add(descs[link.index].capabilities.cost.micros(self.pixels()))
        })
    }

    fn chain_cost(&self, descs: &[ElementDesc], chain: &[ChainLink]) -> Option<u64> {
        let measured = chain
            .iter()
            .any(|link| descs[link.index].capabilities.cost.is_known());
        if !measured {
            return None;
        }
        let transfer = self.transfer_cost(descs, chain.last()?)?;
        Some(self.elements_cost(descs, chain).saturating_add(transfer))
    }

    // a chain holding a pinned element is final, so it gets no price to beat
    fn first_chain_cost(&self, descs: &[ElementDesc], chain: &[ChainLink]) -> Option<u64> {
        let pinned = chain
            .iter()
            .any(|link| descs[link.index].capabilities.rank == PINNED_RANK);
        if pinned {
            return None;
        }
        self.chain_cost(descs, chain)
    }

    fn transfer_cost(&self, descs: &[ElementDesc], last: &ChainLink) -> Option<u64> {
        let produced = descs[last.index].capabilities.output_memory;
        if produced == self.preferred {
            return Some(0);
        }
        let per_megabyte_us = self
            .transfer_costs
            .iter()
            .find(|transfer| transfer.from == produced && transfer.to == self.preferred)?
            .per_megabyte_us;
        let Caps::RawVideo { format, .. } = &last.output else {
            return None;
        };
        let frame_bytes = format.unpadded_frame_bytes(self.width, self.height)?;
        Some(u64::from(per_megabyte_us).saturating_mul(frame_bytes) / BYTES_PER_MEGABYTE)
    }
}

#[derive(Debug)]
struct PricedChain {
    cost: u64,
    chain: Vec<ChainLink>,
}

impl PricedChain {
    // a tie keeps the chain found first
    fn keep_cheaper(&mut self, cost: u64, chain: Vec<ChainLink>) {
        if cost < self.cost {
            *self = Self { cost, chain };
        }
    }
}

/// The media kind a demux output-pad / muxer input-pad reference names:
/// `video_0` -> [`Video`](PadKind::Video), `audio_1` ->
/// [`Audio`](PadKind::Audio), a bare `d.` / `m.` or `src_2` / `sink_2` ->
/// [`Any`](PadKind::Any). Defined outside the std-gated `factory` module because
/// the `no_std` fan-in trait ([`MultiInputElement::input_pad_index`](crate::fanout::MultiInputElement::input_pad_index)) uses it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadKind {
    Video,
    Audio,
    Text,
    Any,
}

/// A parsed pad reference from a `gst-launch` line (output or input pad),
/// e.g. `d.video_0` -> `{ Video, 0 }`, `m.audio_1` -> `{ Audio, 1 }`, a bare `d.`
/// -> `{ Any, n }`. Handed to a [`DemuxSelectHook`] (output) or
/// [`MultiInputElement::input_pad_index`] (input) to map each request to a stream
/// or input index.
///
/// [`MultiInputElement::input_pad_index`]: crate::MultiInputElement::input_pad_index
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PadRequest {
    pub kind: PadKind,
    pub index: usize,
}

/// Names the encoders that produce a coded target caps, most preferred first
/// (the `encodebin` expansion takes the first one this build registered).
pub type EncoderProvider = fn(&Caps) -> Option<&'static [EncoderChoice]>;

/// Names the muxers that write a container caps, most preferred first.
pub type MuxerProvider = fn(&Caps) -> Option<&'static [&'static str]>;

/// One encoder an encoding profile's stream can be produced by: the launch
/// element and the properties that pin it to that codec (a multi-codec encoder
/// like `vpxenc` or `nvenc` selects with `codec=`). The `encodebin` expansion
/// takes the first choice whose element this build registered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderChoice {
    pub element: &'static str,
    pub props: &'static [(&'static str, &'static str)],
}

impl EncoderChoice {
    /// An encoder that needs no property to produce this codec.
    pub const fn plain(element: &'static str) -> Self {
        Self {
            element,
            props: &[],
        }
    }

    /// An encoder whose codec is selected by properties.
    pub const fn with_props(
        element: &'static str,
        props: &'static [(&'static str, &'static str)],
    ) -> Self {
        Self { element, props }
    }
}

/// Which of a `fallbacksrc`'s two sources a [`RestartSourceHook`] is wrapping:
/// the `uri=` one or the `fallback-uri=` one. Carried on
/// [`BusMessage::SourceRestart`](crate::BusMessage::SourceRestart) so an
/// application tells the two apart without reading the instance name, which a
/// launch line's `name=` chooses. Defined outside the std-gated `factory` module
/// because the bus (`runtime`, not `std`) names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackSourceRole {
    Main,
    Fallback,
}

#[cfg(feature = "std")]
mod factory {
    use super::*;
    use alloc::boxed::Box;

    use alloc::format;
    use alloc::string::{String, ToString};
    use alloc::sync::Arc;
    use core::panic::RefUnwindSafe;

    use crate::element::{AsyncElement, DynAsyncElement};
    use crate::error::G2gError;
    use crate::fanout::{DynMultiOutputSource, MultiOutputElement};
    use crate::frame::Frame;
    use crate::graph::{Graph, GraphError, NodeId, PadId};
    use crate::memory::{DomainSet, GpuDevice};
    use crate::pad_template::{PadCaps, PadDirection, PadTemplate, PadTemplates};
    use crate::property::{
        format_specs, ElementMetadata, PropError, PropKind, PropValue, PropertySpec,
    };
    use crate::runtime::content_keys::share_content_keys;
    use crate::runtime::item_decoder::ItemDecoder;
    use crate::runtime::launch::ParseError;
    use crate::runtime::{
        ConverterFactory, DynMultiInputElement, DynMultiOutputElement, DynSourceLoop, GraphNode,
        GraphNodeRef, UnblockHandle,
    };
    use crate::stream::StreamType;

    const CONVERTER_MAX_DEPTH: usize = 4;

    /// Structured, owned introspection of one registered element: the same facts
    /// [`Registry::inspect`] renders as a `gst-inspect` text dump, exposed as data
    /// so external tooling (the searchable element reference on the docs site,
    /// generated by `g2g-docgen`) reads from one source of truth. Built by
    /// [`Registry::describe`] / [`Registry::describe_all`].
    #[derive(Debug, Clone)]
    pub struct ElementDoc {
        /// Registry / `gst-launch` name.
        pub name: String,
        /// Human-readable long name (may be empty).
        pub long_name: String,
        /// `/`-separated kinds, e.g. `"Codec/Encoder/Audio"`.
        pub classification: String,
        /// One-paragraph description of what the element does.
        pub description: String,
        /// Author / origin.
        pub author: String,
        /// Role in a launch line, including source variants for fan-out and URI bins.
        pub role: String,
        /// Host- or device-only runtime path: compiled, not promised in CI.
        /// See `STABILITY.md` (Tier 3).
        pub experimental: bool,
        /// Output caps (sources / muxers), the debug spelling; `None` for a
        /// transform / sink, which advertises pad templates instead.
        pub caps: Option<String>,
        /// Pad templates as `"DIR: caps"` lines (transforms / sinks).
        pub pads: Vec<String>,
        /// Settable properties, in declaration order.
        pub properties: Vec<PropertyDoc>,
    }

    /// One settable property, owned (the [`ElementDoc`] counterpart of a
    /// [`PropertySpec`](crate::PropertySpec)).
    #[derive(Debug, Clone)]
    pub struct PropertyDoc {
        /// Property name (`key=value` in a launch line).
        pub name: String,
        /// One-line description.
        pub blurb: String,
        /// Type label as `gst-inspect` names it (`"String"`, `"Unsigned Integer"`).
        pub type_label: String,
        /// Default value as text, if any.
        pub default: Option<String>,
        /// Accepted `(min, max)` range as text, for a numeric property.
        pub range: Option<(String, String)>,
        /// Named choices of an enum-like string property.
        pub enum_values: Option<String>,
        pub readable: bool,
        pub writable: bool,
    }

    /// Owned [`PropertyDoc`]s from a static spec table.
    fn property_docs(specs: &[crate::property::PropertySpec]) -> Vec<PropertyDoc> {
        specs
            .iter()
            .map(|s| PropertyDoc {
                name: s.name.to_string(),
                blurb: s.blurb.to_string(),
                type_label: s.kind.label().to_string(),
                default: s.default.map(|d| d.to_string()),
                range: s.range.map(|(a, b)| (a.to_string(), b.to_string())),
                enum_values: s.enum_values.map(|v| v.to_string()),
                readable: s.flags.readable,
                writable: s.flags.writable,
            })
            .collect()
    }

    /// Each pad template as `DIR:` followed by one indented gst caps string per
    /// alternative, or `DIR: ANY`.
    fn pad_docs(templates: &[PadTemplate]) -> Vec<String> {
        templates
            .iter()
            .map(|t| {
                let dir = match t.direction {
                    PadDirection::Sink => "SINK",
                    PadDirection::Source => "SRC",
                };
                match &t.caps {
                    PadCaps::Fixed(set) => format!("{dir}:\n{}", indented(&caps_set_text(set))),
                    PadCaps::Any => format!("{dir}: ANY"),
                }
            })
            .collect()
    }

    fn caps_set_text(set: &CapsSet) -> String {
        set.alternatives()
            .iter()
            .map(Caps::to_gst_string)
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn indented(text: &str) -> String {
        text.lines()
            .map(|line| format!("  {line}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// A registered element type: its autoplug metadata plus a constructor
    /// producing a boxed transform/sink for the graph runner. The constructor
    /// receives the output caps the search chose for this hop (see
    /// [`ChainLink::output`]), so a format-flexible element configures itself to
    /// produce the right format. It is a plain `fn` pointer, the common case
    /// being a non-capturing closure `|out| Box::new(MyTransform::new(out))`
    /// coerced at the call site; an element with a fixed output ignores the arg
    /// (`|_| Box::new(MyDecoder::new())`).
    #[derive(Clone)]
    pub struct ElementFactory {
        desc: ElementDesc,
        build: fn(&Caps) -> Box<dyn DynAsyncElement>,
    }

    impl ElementFactory {
        /// Register an element type by name, pad templates, and constructor.
        pub fn new(
            name: &'static str,
            templates: Vec<PadTemplate>,
            build: fn(&Caps) -> Box<dyn DynAsyncElement>,
        ) -> Self {
            Self {
                desc: ElementDesc::new(name, templates),
                build,
            }
        }

        /// Build from a [`PadTemplates`] type, pulling its templates from the
        /// trait so the registration site names only the type and constructor.
        pub fn of<E: PadTemplates>(
            name: &'static str,
            build: fn(&Caps) -> Box<dyn DynAsyncElement>,
        ) -> Self {
            Self::new(name, E::pad_templates(), build)
        }

        /// Tag the memory feature this factory's element produces on its source
        /// pad (see [`ElementDesc::output_memory`]); used by the domain-aware
        /// auto-plug search to prefer e.g. a `Cuda` producer for a GPU consumer.
        /// Builder form, defaulting to `System`.
        pub fn produces(mut self, kind: crate::memory::MemoryDomainKind) -> Self {
            self.desc = self.desc.with_output_memory(kind);
            self
        }

        /// Tag this factory's element as a hardware-accelerated path, so a
        /// hardware-preferring auto-plug search ([`SelectionContext::prefer_hardware`])
        /// favors it. Builder form.
        pub fn hardware(mut self) -> Self {
            self.desc = self.desc.with_acceleration(Acceleration::Hardware);
            self
        }

        /// Set the deterministic tiebreaker rank (higher wins among candidates of
        /// equal score); the explicit-override knob. Builder form, default 0.
        pub fn rank(mut self, rank: i16) -> Self {
            self.desc = self.desc.with_rank(rank);
            self
        }

        pub fn accepting_input(mut self, accepts: fn(&Caps) -> bool) -> Self {
            self.desc.accepts_input = Some(accepts);
            self
        }

        pub fn deriving_output(mut self, derive: fn(&Caps) -> CapsSet) -> Self {
            self.desc.derive_output = Some(derive);
            self
        }

        pub fn cost(mut self, cost: FrameCost) -> Self {
            self.desc = self.desc.with_cost(cost);
            self
        }

        /// Instantiate a fresh boxed element configured to produce `output`.
        pub fn build(&self, output: &Caps) -> Box<dyn DynAsyncElement> {
            (self.build)(output)
        }

        /// This factory's autoplug descriptor.
        pub fn desc(&self) -> &ElementDesc {
            &self.desc
        }
    }

    /// The fixed caps of the first template facing `direction`, if it has any
    /// (a wildcard pad constrains nothing, so it answers `None`).
    fn pad_caps(templates: &[PadTemplate], direction: PadDirection) -> Option<&CapsSet> {
        templates
            .iter()
            .find(|t| t.direction == direction)
            .and_then(|t| match &t.caps {
                PadCaps::Fixed(s) => Some(s),
                PadCaps::Any => None,
            })
    }

    /// A named element factory for the `gst-launch` text parser and the
    /// `gst-inspect` dump: a *parameterless* constructor plus the element's
    /// pad templates. Unlike [`ElementFactory`] (the autoplug factory, built from
    /// the chosen output caps), this default-constructs the element so the parser
    /// can then apply `key=value` properties to it, the
    /// `gst_element_factory_make` + `g_object_set` model.
    #[derive(Clone)]
    pub struct LaunchFactory {
        name: &'static str,
        templates: Vec<PadTemplate>,
        build: fn() -> Box<dyn DynAsyncElement>,
        usable: Option<fn() -> Result<(), String>>,
        experimental: bool,
    }

    impl LaunchFactory {
        /// Register a transform / sink by name, pad templates, and a
        /// parameterless constructor (`|| Box::new(MyElement::new())`).
        pub fn new(
            name: &'static str,
            templates: Vec<PadTemplate>,
            build: fn() -> Box<dyn DynAsyncElement>,
        ) -> Self {
            Self {
                name,
                templates,
                build,
                usable: None,
                experimental: false,
            }
        }

        /// Build from a [`PadTemplates`] type, pulling its templates from the
        /// trait so the registration site names only the type and constructor.
        pub fn of<E: PadTemplates>(
            name: &'static str,
            build: fn() -> Box<dyn DynAsyncElement>,
        ) -> Self {
            Self::new(name, E::pad_templates(), build)
        }

        /// Declare a check for whether this element can run on this machine
        /// right now, beyond having been compiled in: a display sink asking
        /// whether there is a display to present on, say. The check returns why
        /// not as its error, which the `auto*sink` fallback warning prints.
        ///
        /// Only [`register_alias`](Registry::register_alias) consults it, so an
        /// `autovideosink` falls through a sink with nothing to draw on while a
        /// pipeline naming that sink outright still fails and says why.
        pub fn with_usable(mut self, usable: fn() -> Result<(), String>) -> Self {
            self.usable = Some(usable);
            self
        }

        /// Mark this element experimental: its runtime path is host- or
        /// device-validated, not a CI promise. `g2g-inspect` prints it.
        pub fn with_experimental(mut self) -> Self {
            self.experimental = true;
            self
        }

        /// Whether this factory declared [`Self::with_experimental`].
        pub fn experimental(&self) -> bool {
            self.experimental
        }

        /// This factory's element name.
        pub fn name(&self) -> &'static str {
            self.name
        }

        /// Whether this element can run here, per the check it declared, with
        /// the reason when it cannot. `Ok` when it declared none.
        pub fn usable(&self) -> Result<(), String> {
            self.usable.map_or(Ok(()), |check| check())
        }
    }

    enum AliasTarget {
        Usable,
        Unusable(String),
        NotBuilt,
    }

    impl core::fmt::Debug for LaunchFactory {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("LaunchFactory")
                .field("name", &self.name)
                .finish_non_exhaustive()
        }
    }

    /// A named fan-in muxer factory for the `gst-launch` parser: an
    /// N-to-1 element built per use with the input count the parser derives from
    /// link degree. Unlike [`LaunchFactory`] (a single-in / single-out transform
    /// or sink), the constructor takes the input count, because a
    /// [`MultiInputElement`](crate::MultiInputElement)'s `input_count` must match
    /// the muxer node's input-pad count.
    #[derive(Clone)]
    pub struct MuxerFactory {
        name: &'static str,
        build: fn(usize) -> Box<dyn DynMultiInputElement>,
        input_kinds: Option<&'static [StreamType]>,
    }

    impl MuxerFactory {
        /// Register a fan-in muxer by name and an input-count constructor
        /// (`|n| Box::new(MyMux::new(n, ...))`).
        pub fn new(name: &'static str, build: fn(usize) -> Box<dyn DynMultiInputElement>) -> Self {
            Self {
                name,
                build,
                input_kinds: None,
            }
        }

        // a bare fan-out ref into this muxer takes a stream of one of these kinds, any kind when unset
        pub fn with_input_kinds(mut self, kinds: &'static [StreamType]) -> Self {
            self.input_kinds = Some(kinds);
            self
        }

        /// This factory's element name.
        pub fn name(&self) -> &'static str {
            self.name
        }
    }

    impl core::fmt::Debug for MuxerFactory {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("MuxerFactory")
                .field("name", &self.name)
                .finish_non_exhaustive()
        }
    }

    /// A named fan-out demuxer factory for the `gst-launch` parser: the
    /// transpose of [`MuxerFactory`]. A 1-to-N element built per use with the
    /// output count the parser derives from link degree (the `d.` references),
    /// because a [`MultiOutputElement`](crate::fanout::MultiOutputElement)'s
    /// output-pad count must match the demux node's fan-out.
    #[derive(Clone)]
    pub struct DemuxFactory {
        name: &'static str,
        build: fn(usize) -> Box<dyn DynMultiOutputElement>,
        routes_one_named_pad: bool,
    }

    /// Factory for a terminal fan-out *source*: a 0-in / N-out
    /// [`MultiOutputSource`](crate::fanout::MultiOutputSource) generating every
    /// output itself (a WebRTC session receiving its tracks). The build takes
    /// the linked output count so the parser can validate it against the
    /// element's intrinsic port count.
    #[derive(Clone)]
    pub struct FanoutSrcFactory {
        name: &'static str,
        build: fn(usize) -> Box<dyn crate::fanout::DynMultiOutputSource>,
        metadata: ElementMetadata,
    }

    impl FanoutSrcFactory {
        pub fn new(
            name: &'static str,
            build: fn(usize) -> Box<dyn crate::fanout::DynMultiOutputSource>,
        ) -> Self {
            Self {
                name,
                build,
                metadata: ElementMetadata::default(),
            }
        }

        /// Factory details for the element catalog and inspection tools.
        pub fn with_metadata(mut self, metadata: ElementMetadata) -> Self {
            self.metadata = metadata;
            self
        }

        /// This factory's element name.
        pub fn name(&self) -> &'static str {
            self.name
        }
    }

    impl core::fmt::Debug for FanoutSrcFactory {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("FanoutSrcFactory")
                .field("name", &self.name)
                .finish_non_exhaustive()
        }
    }

    impl DemuxFactory {
        /// Register a fan-out demuxer by name and an output-count constructor
        /// (`|n| Box::new(MyDemux::new(n, ...))`).
        pub fn new(name: &'static str, build: fn(usize) -> Box<dyn DynMultiOutputElement>) -> Self {
            Self {
                name,
                build,
                routes_one_named_pad: false,
            }
        }

        // a single link from a named pad (`d.src_cea608 ! ...`) builds this demux with one port
        pub fn routing_one_named_pad(mut self) -> Self {
            self.routes_one_named_pad = true;
            self
        }

        /// This factory's element name.
        pub fn name(&self) -> &'static str {
            self.name
        }
    }

    impl core::fmt::Debug for DemuxFactory {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("DemuxFactory")
                .field("name", &self.name)
                .finish_non_exhaustive()
        }
    }

    const DEMUX_INSPECT_PORTS: usize = 2;
    const URI_DECODE_BIN: &str = "uridecodebin";
    const URI_DECODE_BIN_PROPERTIES: &[PropertySpec] = &[PropertySpec::new(
        "uri",
        PropKind::Str,
        "URI of the media to open and decode",
    )];

    /// One registered element's facts, as `Registry::inspect` prints them and
    /// `Registry::describe` returns them.
    struct ElementFacts<'r> {
        role: &'static str,
        experimental: bool,
        metadata: ElementMetadata,
        /// Output caps text, for a source or a muxer.
        output_caps: Option<String>,
        /// Pad templates, for a transform or sink.
        templates: Option<&'r [PadTemplate]>,
        /// How a fan-in or fan-out element gets its pad count.
        link_degree: Option<&'static str>,
        properties: &'static [PropertySpec],
    }

    /// Format an element's pad templates the way `gst-inspect` lists them: each
    /// pad's direction, then the caps it accepts or produces.
    fn format_templates(templates: &[PadTemplate]) -> String {
        pad_docs(templates)
            .iter()
            .map(|pad| format!("{}\n", indented(pad)))
            .collect()
    }

    /// Why [`Registry::decodebin`] could not splice a chain.
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum DecodebinError {
        /// No chain of registered elements converts the input caps to the target
        /// within the depth bound.
        NoChain,
        /// A graph link failed (e.g. a pad was out of range or already linked).
        Graph(GraphError),
    }

    impl From<GraphError> for DecodebinError {
        fn from(e: GraphError) -> Self {
            DecodebinError::Graph(e)
        }
    }

    /// The representative caps a `PadTemplates` type declares on its source pad:
    /// the first alternative of its first source template, or `None` if it has
    /// no source pad or only a wildcard one. This is what a g2g source "knows it
    /// produces" without byte-stream `typefind`, the input an auto-plugged
    /// decode chain starts from.
    pub fn declared_source_caps<S: PadTemplates>() -> Option<Caps> {
        match S::pad_template(PadDirection::Source)?.caps {
            PadCaps::Fixed(set) => set.alternatives().first().cloned(),
            PadCaps::Any => None,
        }
    }

    /// A registered source element: its declared output caps and a constructor.
    /// Unlike [`ElementFactory`] (transforms / sinks, which the search composes),
    /// a source is the *root* of a graph, so it carries its output caps directly
    /// rather than being matched into a chain. Use [`declared_source_caps`] to
    /// derive the caps from a [`PadTemplates`] type.
    #[derive(Clone)]
    pub struct SourceFactory {
        name: &'static str,
        // the first alternative is the declared output, the rest what negotiation may pick
        outputs: CapsSet,
        build: fn() -> Box<dyn DynSourceLoop>,
        caps_from_filter: bool,
        experimental: bool,
    }

    impl SourceFactory {
        /// Register a source by name, its declared output caps, and constructor.
        pub fn new(
            name: &'static str,
            output: Caps,
            build: fn() -> Box<dyn DynSourceLoop>,
        ) -> Self {
            Self {
                name,
                outputs: CapsSet::one(output),
                build,
                caps_from_filter: false,
                experimental: false,
            }
        }

        /// In launch lines, use the sole downstream caps filter's description
        /// as the default for this source's string `caps` property.
        pub fn with_caps_from_filter(mut self) -> Self {
            self.caps_from_filter = true;
            self
        }

        pub fn with_template_outputs<S: PadTemplates>(mut self) -> Self {
            let Some(PadCaps::Fixed(set)) = S::pad_template(PadDirection::Source).map(|t| t.caps)
            else {
                return self;
            };
            let mut outputs = self.outputs.alternatives().to_vec();
            for caps in set.alternatives() {
                if !outputs.contains(caps) {
                    outputs.push(caps.clone());
                }
            }
            self.outputs = CapsSet::from_alternatives(outputs);
            self
        }

        fn output(&self) -> &Caps {
            &self.outputs.alternatives()[0]
        }

        fn outputs_text(&self) -> String {
            caps_set_text(&self.outputs)
        }

        /// Mark this source experimental: its runtime path is host- or
        /// device-validated, not a CI promise. `g2g-inspect` prints it.
        pub fn with_experimental(mut self) -> Self {
            self.experimental = true;
            self
        }

        /// Whether this factory declared [`Self::with_experimental`].
        pub fn experimental(&self) -> bool {
            self.experimental
        }
    }

    impl core::fmt::Debug for SourceFactory {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("SourceFactory")
                .field("name", &self.name)
                .field("outputs", &self.outputs)
                .finish_non_exhaustive()
        }
    }

    /// A parsed URI, split at `://` into a scheme and the remainder. The
    /// remainder is left uninterpreted: each [`UriSourceFactory`] reads it the
    /// way its scheme needs (a host:port for `udp://`, a filesystem path for
    /// `file://`, the whole URI for `rtsp://`). Minimal by design, so core pulls
    /// no URL-parsing dependency; scheme-specific parsing lives in the handler.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Uri<'a> {
        /// The full URI as given, e.g. `rtsp://host:554/stream`.
        pub raw: &'a str,
        /// The scheme before `://`, lowercased-by-convention by the caller.
        pub scheme: &'a str,
        /// Everything after `://`: authority + path + query, uninterpreted.
        pub rest: &'a str,
    }

    impl<'a> Uri<'a> {
        /// Split `raw` at the first `://`. `None` if there is no `://` or the
        /// scheme is empty.
        pub fn parse(raw: &'a str) -> Option<Uri<'a>> {
            let (scheme, rest) = raw.split_once("://")?;
            if scheme.is_empty() {
                return None;
            }
            Some(Uri { raw, scheme, rest })
        }
    }

    // the element a bare `scheme://...` launch stage builds, and the property its URI sets
    #[derive(Debug, Clone, Copy)]
    pub struct UriStage {
        pub element: &'static str,
        pub property: &'static str,
        pub value: fn(Uri<'_>) -> Option<String>,
    }

    /// Why [`Registry::build_uridecodebin`] could not assemble a graph.
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum UriError {
        /// The URI did not parse as `scheme://rest`, or a handler could not
        /// interpret its scheme-specific remainder (e.g. a bad `host:port`).
        Malformed,
        /// No URI handler is registered for the scheme.
        UnknownScheme,
        /// The source's caps could not be decoded to the target (wraps the
        /// `decodebin` failure).
        Decode(DecodebinError),
        Unreadable,
        // typefind recognized none of the source's leading bytes
        UnknownContent,
    }

    impl From<DecodebinError> for UriError {
        fn from(e: DecodebinError) -> Self {
            UriError::Decode(e)
        }
    }

    /// A URI handler's build function: parse a [`Uri`] into a constructed source
    /// plus the caps it produces (the `decodebin` input).
    type UriSourceBuild = fn(&Uri) -> Result<UriSource, UriError>;

    pub struct UriSource {
        pub source: Box<dyn DynSourceLoop>,
        pub caps: Caps,
        // each decoded picture carries a crop rectangle, which a `videocrop` after the decoder applies
        pub has_clean_aperture: bool,
    }

    impl core::fmt::Debug for UriSource {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("UriSource")
                .field("caps", &self.caps)
                .field("has_clean_aperture", &self.has_clean_aperture)
                .finish_non_exhaustive()
        }
    }

    /// A URI-scheme handler: maps a parsed [`Uri`] to a constructed source and
    /// the source's declared output caps (the `decodebin` input). The analog of
    /// GStreamer's `GstURIHandler`. Unlike [`SourceFactory`] (a parameterless
    /// `playbin` root named directly), this builds the source *from the URI*, so
    /// `udp://host:port` and `file://path` configure themselves.
    #[derive(Clone)]
    pub struct UriSourceFactory {
        scheme: &'static str,
        build: UriSourceBuild,
    }

    impl UriSourceFactory {
        /// Register a handler for `scheme` (e.g. `"rtsp"`, `"udp"`, `"file"`).
        /// `build` parses the URI's remainder, constructs the source, and
        /// returns it with the caps it produces.
        pub fn new(scheme: &'static str, build: UriSourceBuild) -> Self {
            Self { scheme, build }
        }
    }

    impl core::fmt::Debug for UriSourceFactory {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("UriSourceFactory")
                .field("scheme", &self.scheme)
                .finish_non_exhaustive()
        }
    }

    /// Why [`Registry::build_playbin`] could not assemble a graph.
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum PlaybinError {
        /// No source is registered under the requested name.
        UnknownSource,
        /// The source's caps could not be decoded to the target (wraps the
        /// `decodebin` failure: no chain, or a graph link error).
        Decode(DecodebinError),
    }

    impl From<DecodebinError> for PlaybinError {
        fn from(e: DecodebinError) -> Self {
            PlaybinError::Decode(e)
        }
    }

    pub type CapsTarget = Box<dyn Fn(&Caps) -> bool>;

    /// One output branch of a `playbin` graph: the elementary stream a
    /// demux port carries, the raw target to decode it to, and the sink it ends in.
    /// The caller derives these from the demux's announced
    /// [`StreamCollection`](crate::stream::StreamCollection) and its selection: one
    /// `PlaybinPort` per selected stream, in demux port order.
    pub struct PlaybinPort {
        /// The port's elementary-stream caps (e.g. H.264), the decode-chain input
        /// the registry auto-plugs from.
        pub input_caps: Caps,
        /// The raw shape to decode the port to (commonly [`is_raw_video`] for a
        /// video port, [`is_raw_audio`] for an audio port).
        pub target: CapsTarget,
        /// The terminal sink for this branch (e.g. an `autovideosink` /
        /// `autoaudiosink` chosen by the stream kind).
        pub sink: Box<dyn DynAsyncElement>,
    }

    impl core::fmt::Debug for PlaybinPort {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("PlaybinPort")
                .field("input_caps", &self.input_caps)
                .finish_non_exhaustive()
        }
    }

    /// Why [`Registry::build_playbin_graph`] could not assemble a graph.
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum PlaybinGraphError {
        /// No output ports were given (a `playbin` needs at least one stream).
        NoPorts,
        /// The URI could not be dispatched to a source (wraps the scheme failure).
        Uri(UriError),
        /// Linking the source to the demux failed.
        Graph(GraphError),
        /// A port's decode chain could not be spliced (no chain, or a link error).
        Decode(DecodebinError),
    }

    impl From<UriError> for PlaybinGraphError {
        fn from(e: UriError) -> Self {
            PlaybinGraphError::Uri(e)
        }
    }
    impl From<GraphError> for PlaybinGraphError {
        fn from(e: GraphError) -> Self {
            PlaybinGraphError::Graph(e)
        }
    }
    impl From<DecodebinError> for PlaybinGraphError {
        fn from(e: DecodebinError) -> Self {
            PlaybinGraphError::Decode(e)
        }
    }

    /// Property assignments for the elements an auto-plug search selects, keyed
    /// by factory name: the auto-plug counterpart of a launch line's `key=value`.
    /// A caller that never names the chain's elements (that is the point of
    /// auto-plug) still needs to reach into them, e.g. `("videoscale", "width",
    /// 640)` or `("filesink", "location", "out.mp4")`, so geometry, a device
    /// index, or a file path is just a property name, not a special-cased
    /// construction parameter.
    ///
    /// Applied by the `*_with_params` entry points right after the factory builds
    /// the element, through the element's
    /// [`set_property`](crate::AsyncElement::set_property), so an element only has
    /// to expose the knob it already exposes to `gst-launch`. An assignment
    /// addressing a factory the search did not select goes unused (the search
    /// legitimately picks a different chain); one a *selected* element rejects is
    /// an [`AutoplugError::Property`].
    #[derive(Debug, Clone, Default)]
    pub struct AutoplugParams {
        assignments: Vec<(String, String, PropValue)>,
    }

    impl AutoplugParams {
        /// No assignments (auto-plug behaves exactly as the paramless entry points).
        pub fn new() -> Self {
            Self::default()
        }

        /// Assign `property = value` on the element built from the factory named
        /// `element`. Builder form; assignments apply in the order given.
        pub fn set(mut self, element: &str, property: &str, value: PropValue) -> Self {
            self.assignments
                .push((element.to_string(), property.to_string(), value));
            self
        }

        /// Apply every assignment addressed to the factory named `element` to a
        /// just-built instance of it.
        fn apply(
            &self,
            element: &str,
            target: &mut dyn DynAsyncElement,
        ) -> Result<(), AutoplugError> {
            for (name, property, value) in &self.assignments {
                if name != element {
                    continue;
                }
                target
                    .set_property(property, value.clone())
                    .map_err(|source| AutoplugError::Property {
                        element: name.clone(),
                        property: property.clone(),
                        source,
                    })?;
            }
            Ok(())
        }
    }

    /// Why a params-carrying auto-plug entry point
    /// ([`Registry::decodebin_with_params`], [`Registry::build_playbin_with_params`],
    /// [`Registry::build_playbin_graph_with_params`]) failed. One type across the
    /// three, since they share every failure but the entry-specific first step.
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum AutoplugError {
        /// No source is registered under the requested name.
        UnknownSource,
        /// No output ports were given (a `playbin` needs at least one stream).
        NoPorts,
        /// No chain of registered elements converts the input caps to the target
        /// within the depth bound.
        NoChain,
        /// The URI could not be dispatched to a source.
        Uri(UriError),
        /// A graph link failed.
        Graph(GraphError),
        /// A selected element rejected an [`AutoplugParams`] assignment: an
        /// unknown property name, a type mismatch, or an out-of-range value.
        Property {
            element: String,
            property: String,
            source: PropError,
        },
    }

    impl From<GraphError> for AutoplugError {
        fn from(e: GraphError) -> Self {
            AutoplugError::Graph(e)
        }
    }

    impl From<UriError> for AutoplugError {
        fn from(e: UriError) -> Self {
            AutoplugError::Uri(e)
        }
    }

    impl From<DecodebinError> for AutoplugError {
        fn from(e: DecodebinError) -> Self {
            match e {
                DecodebinError::NoChain => AutoplugError::NoChain,
                DecodebinError::Graph(e) => AutoplugError::Graph(e),
            }
        }
    }

    /// A `playbin uri=X` auto-fan-out hook: given the registry and the
    /// URI, probe the container and assemble a complete multi-stream
    /// `source -> demux -> per-stream decode -> sink` graph, the auto
    /// counterpart of [`Registry::build_playbin_graph`]. `Ok(Some(graph))`
    /// handled it; `Ok(None)` declined (e.g. an unprobed scheme or a container
    /// the hook does not parse), so [`parse_launch`](crate::runtime::parse_launch)
    /// falls back to single-stream `playbin`; `Err` aborts the parse. A plain
    /// `fn` pointer, so `Registry` stays `Default` / `Debug`; the plugin crate
    /// that owns the container parsing registers it via
    /// [`Registry::register_playbin`]. Cross-crate by design: the text DSL lives
    /// in core, the Matroska parsing in `g2g-plugins`.
    pub type PlaybinHook =
        fn(&Registry, &PlaybinSinks<'_>, &str) -> Result<Option<Graph<GraphNode>>, ParseError>;

    // the elements a `playbin` line's `video-sink` and `audio-sink` name
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct PlaybinSinks<'a> {
        pub video: &'a str,
        pub audio: &'a str,
    }

    impl PlaybinSinks<'static> {
        // what a `playbin` plays through when its line names no sink
        pub const AUTO: Self = Self {
            video: "autovideosink",
            audio: "autoaudiosink",
        };
    }

    /// One output port of a [`UriFanout`]: the elementary [`Caps`] the demuxer
    /// emits on it, and the kind of media it carries.
    #[derive(Clone, Debug)]
    pub struct UriFanoutPort {
        pub caps: Caps,
        pub stream_type: crate::stream::StreamType,
        // each decoded picture carries a crop rectangle, which a `videocrop` after the decoder applies
        pub has_clean_aperture: bool,
    }

    /// What produces a [`UriFanout`]'s ports. A file container splits one byte
    /// stream with a demuxer; a session protocol delivers every track itself.
    /// Each carries the rebuild its restart wrapper calls.
    pub enum UriFanoutHead {
        /// A byte source feeding a multi-output demuxer, one port per demux
        /// output. `rebuild` builds another byte source for the same URI, the
        /// input [`RestartSourceHook`] needs.
        Demux {
            source: Box<dyn DynSourceLoop>,
            rebuild: UriRebuild,
            demux: Box<dyn DynMultiOutputElement>,
        },
        /// A source that produces every port itself, with nothing between it and
        /// the switches: an RTSP session's video and audio tracks off one
        /// `DESCRIBE`. `rebuild` is the input [`RestartFanoutSourceHook`] needs.
        FanoutSource {
            source: Box<dyn DynMultiOutputSource>,
            rebuild: FanoutRebuild,
        },
    }

    impl core::fmt::Debug for UriFanoutHead {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            match self {
                Self::Demux { .. } => f.write_str("Demux"),
                Self::FanoutSource { .. } => f.write_str("FanoutSource"),
            }
        }
    }

    /// A URI probed into an open-ported fan-out: what produces the ports,
    /// and one entry per port. The open-ported sibling of [`PlaybinHook`], whose
    /// graph is already closed on its own sinks: a lone `fallbacksrc` needs the
    /// ports themselves, because a `fallbackswitch` sits between each port and
    /// its sink.
    pub struct UriFanout {
        pub head: UriFanoutHead,
        pub ports: Vec<UriFanoutPort>,
        // the URI's streams that play from a source of their own, as separate audio does
        pub other_sources: Vec<UriFanout>,
    }

    impl core::fmt::Debug for UriFanout {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("UriFanout")
                .field("head", &self.head)
                .field("ports", &self.ports)
                .field("other_sources", &self.other_sources)
                .finish()
        }
    }

    /// A URI fan-out hook: probe the URI's container and return the byte
    /// source, the demuxer, and its ports, or `Ok(None)` to decline a container
    /// the hook does not parse. `Err` aborts the parse. A plain `fn` pointer for
    /// the same reason as [`PlaybinHook`]; registered via
    /// [`Registry::register_uri_fanout`].
    pub type UriFanoutHook = fn(&Registry, &str) -> Result<Option<UriFanout>, ParseError>;

    // the streams of a list of URIs played one after the other, `iterations` times over (0 for ever)
    pub type UriPlaylistHook =
        fn(&Registry, uris: &[String], iterations: u32) -> Result<UriFanout, ParseError>;

    pub type DomainConverterHook =
        fn(MemoryDomainKind, MemoryDomainKind, Option<GpuDevice>) -> Option<GraphNode>;

    /// When a `fallbacksrc` rebuilds the source behind a URI. The
    /// timeouts are nanoseconds, as gst's `fallbacksrc` takes them.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct RestartPolicy {
        /// Rebuild the source when it ends cleanly, not only when it fails or
        /// stalls.
        pub restart_on_eos: bool,
        /// How long the source may deliver nothing before it is rebuilt. Zero
        /// disables the stall check.
        pub restart_timeout_ns: u64,
        /// How long after the first failure (counted from the last delivered
        /// frame) a rebuild may still start. Once spent, the source stops
        /// retrying and ends its stream. Zero means no rebuild at all.
        pub retry_timeout_ns: u64,
    }

    /// Builds a fresh source (and its declared caps) for one URI each time it is
    /// called, the rebuild half of [`RestartSourceHook`]. Handed out by
    /// [`Registry::uri_source_rebuilder`]; owns its URI so it stays `'static`.
    pub type UriRebuild = Box<dyn Fn() -> Result<(Box<dyn DynSourceLoop>, Caps), UriError> + Send>;

    /// The application's own source for one side of a `fallbacksrc`: the main
    /// side when the line has no `uri=` (gst's `source`), the fallback
    /// side when it has no `fallback-uri=` (gst's `fallback-source`). A
    /// factory because a source runs once: it is called at parse and again for
    /// every restart, each call returning a fresh source and the caps it produces.
    #[derive(Clone)]
    pub struct FallbacksrcSourceFactory {
        // RefUnwindSafe keeps Registry UnwindSafe
        build: Arc<dyn Fn() -> (Box<dyn DynSourceLoop>, Caps) + Send + Sync + RefUnwindSafe>,
    }

    impl FallbacksrcSourceFactory {
        pub fn new(
            build: impl Fn() -> (Box<dyn DynSourceLoop>, Caps) + Send + Sync + RefUnwindSafe + 'static,
        ) -> Self {
            Self {
                build: Arc::new(build),
            }
        }

        pub(crate) fn build(&self) -> (Box<dyn DynSourceLoop>, Caps) {
            (self.build)()
        }

        pub(crate) fn rebuilder(&self) -> UriRebuild {
            let factory = self.clone();
            Box::new(move || Ok(factory.build()))
        }
    }

    impl core::fmt::Debug for FallbacksrcSourceFactory {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("FallbacksrcSourceFactory")
                .finish_non_exhaustive()
        }
    }

    /// Wraps a URI source in one that rebuilds it with `rebuild` under `policy`
    /// when it fails, stalls, or (under `restart_on_eos`) ends. Registered
    /// via [`Registry::register_restart_source`]; when none is registered a
    /// `fallbacksrc` runs its sources unwrapped, as before. `unblock`, when set,
    /// is the handle each life waits on before it delivers. A plain `fn`
    /// pointer for the same reason as [`PlaybinHook`]; cross-crate because the
    /// restart delay needs a timer core does not have.
    pub type RestartSourceHook = fn(
        source: Box<dyn DynSourceLoop>,
        rebuild: UriRebuild,
        policy: RestartPolicy,
        role: FallbackSourceRole,
        unblock: Option<UnblockHandle>,
    ) -> Box<dyn DynSourceLoop>;

    /// Builds a fresh multi-output source for one URI each time it is called, the
    /// rebuild half of [`RestartFanoutSourceHook`]. Owns its URI so it
    /// stays `'static`. There are no declared caps alongside it, unlike
    /// [`UriRebuild`]: a multi-output source answers `output_caps` per port
    /// itself.
    pub type FanoutRebuild =
        Box<dyn Fn() -> Result<Box<dyn DynMultiOutputSource>, UriError> + Send>;

    /// [`RestartSourceHook`] for a multi-output source: the same policy
    /// over a session that delivers several tracks, so a dead RTSP session is
    /// rebuilt with every track back on one timeline. Registered via
    /// [`Registry::register_restart_fanout_source`]; when none is registered a
    /// fanned-out session runs unwrapped and a death hands its switches to their
    /// fallbacks for good.
    pub type RestartFanoutSourceHook = fn(
        source: Box<dyn DynMultiOutputSource>,
        rebuild: FanoutRebuild,
        policy: RestartPolicy,
        role: FallbackSourceRole,
        unblock: Option<UnblockHandle>,
    ) -> Box<dyn DynMultiOutputSource>;

    pub type SpliceInfoShift = fn(cue: &mut Frame, shift_ns: i128) -> Result<(), G2gError>;

    /// An explicit-demux fan-out hook, the sibling of [`PlaybinHook`] for a
    /// named demux element inside a user-authored line
    /// (`filesrc location=x.mkv ! matroskademux name=d  d.video_0 ! ...  d.audio_0 ! ...`).
    /// Given the demux element name, its upstream file location, and the ordered
    /// output-pad requests the line makes, the hook probes the file and builds the
    /// multi-output demuxer with one port per request (in request order), or
    /// returns `None` to decline (a different hook's container, an unreadable file,
    /// or an unsatisfiable request). Cross-crate by design: the DSL lives in core,
    /// the container probing in `g2g-plugins`. Registered via
    /// [`Registry::register_demux_select`].
    pub type DemuxSelectHook = fn(
        name: &str,
        location: &str,
        pads: &[PadRequest],
    ) -> Option<Box<dyn DynMultiOutputElement>>;

    // a demux fed by a network source, which has no file to probe: port i carries
    // the stream `wanted[i]` (its consumer's sink caps, `None` for one that takes any)
    // accepts and `pads[i]` names, a `None` result declines
    pub type DemuxCapsSelectHook = fn(
        name: &str,
        wanted: &[Option<CapsSet>],
        pads: &[PadRequest],
    ) -> Option<Box<dyn DynMultiOutputElement>>;

    // a single-output demux with one consumer and no `stream` set: the `stream` value
    // for the consumer's sink caps `accepted`, `None` keeps the demux's default
    pub type DemuxStreamHook = fn(name: &str, accepted: &CapsSet) -> Option<String>;

    /// A `decodebin` fan-out hook: the decode-per-port sibling of
    /// [`DemuxSelectHook`], for `filesrc location=x.mkv ! decodebin name=d
    /// d.video_0 ! ...  d.audio_0 ! ...`. Unlike the demux-select hook it is NOT
    /// keyed by an element name (a `decodebin` names no container): each registered
    /// hook is given the file and the container caps its source sniffed, and returns
    /// `Some` only for the container it parses, so the parser tries them in turn. It returns the multi-output demuxer with a
    /// port per stream the file carries, plus what each port carries, so the
    /// parser can match the line's branches to ports and auto-plug a decoder chain
    /// onto each (the demuxer emits elementary streams; `decodebin` decodes them to
    /// raw). `None` declines (a different container or an unreadable file).
    /// Registered via [`Registry::register_decodebin_select`].
    pub type DecodebinSelectHook =
        fn(
            location: &str,
            caps: &Caps,
        ) -> Option<(Box<dyn DynMultiOutputElement>, Vec<UriFanoutPort>)>;

    /// The single-stream demux + decode chain a bare (non-fan-out) `decodebin`
    /// should build for a file-backed container whose default single-stream demux
    /// guesses the wrong port. A single-stream demuxer fixes its output pad
    /// at negotiation before parsing any byte, so it defaults to a video port; an
    /// audio-only MPEG-TS then auto-plugs a video decoder and fails "no caps
    /// overlap". `expand_decodebin` consults a hook so the demux instead selects the
    /// container's real (audio) stream, building `filesrc ! demux stream=X !
    /// <decoder> ! ...`.
    #[derive(Debug, Clone)]
    pub struct PrimaryStream {
        /// The single-stream demux element to plug (e.g. `"tsdemux"`).
        pub demux: &'static str,
        /// Properties that select the primary stream on `demux` (e.g.
        /// `[("stream", "aac")]`).
        pub props: Vec<(String, String)>,
        /// The elementary caps the demux emits for that stream, the auto-plug input
        /// for the decoder chain spliced after it.
        pub caps: Caps,
        // each decoded picture carries a crop rectangle, which a `videocrop` after the decoder applies
        pub has_clean_aperture: bool,
        // each decoded picture is one tile of a grid, which a `tilegridassembler` after the decoder joins
        pub has_tile_grid: bool,
        // the demux needs a content key for it
        pub encrypted: bool,
    }

    #[derive(Debug, Clone, Default)]
    pub struct ContainerStreams {
        // video first, decodebin takes the first one the element after it can use
        pub streams: Vec<PrimaryStream>,
        // the container's codec id for each audio or video stream the demux drops
        pub unsupported: Vec<String>,
    }

    /// A bare-`decodebin` primary-stream hook: given the upstream file
    /// location and the container caps, sniff the container and return the
    /// single-stream demux + stream selection for each stream it can forward, or
    /// `None` when the file is unreadable or the hook does not parse the
    /// container. A demux whose port caps are fixed before parsing (TsDemux,
    /// TsDemux) must name the stream even when a video track is present. Registered
    /// via [`Registry::register_primary_stream`].
    pub type PrimaryStreamHook = fn(location: &str, caps: &Caps) -> Option<ContainerStreams>;

    // the streams a source element sends for a manifest URI under its launch properties, `None` for any other URI
    pub type ManifestStreamsHook =
        fn(uri: &str, props: &[(String, String)]) -> Option<ContainerStreams>;

    // a source element whose `location` is a manifest URI
    #[derive(Debug, Clone, Copy)]
    pub struct ManifestSource {
        pub element: &'static str,
        pub streams: ManifestStreamsHook,
    }

    const CLEAN_APERTURE_CROP: &str = "videocrop";
    const TILE_GRID_ASSEMBLER: &str = "tilegridassembler";
    const AUDIO_STRETCHER: &str = "scaletempo";

    // the property of a source that changes the playback rate to hold a live stream at its latency
    pub const KEEP_TARGET_LATENCY: &str = "keep-target-latency";

    fn keeps_target_latency(graph: &Graph<GraphNode>, demuxed: PadId) -> bool {
        graph
            .edges()
            .iter()
            .find(|edge| edge.dst.node == demuxed.node)
            .and_then(|edge| graph.element(edge.src.node))
            .is_some_and(|node| match node {
                GraphNodeRef::Source(source) => {
                    source.get_property(KEEP_TARGET_LATENCY) == Some(PropValue::Bool(true))
                }
                _ => false,
            })
    }

    const RANK_SPEC_EXCLUDED: &str = "none";
    const RANK_SPEC_MAX: &str = "max";

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum RankOverride {
        Excluded,
        Rank(i16),
    }

    impl RankOverride {
        // beats any memory-domain or hardware score bonus
        pub const MAX: Self = Self::Rank(PINNED_RANK);
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum RankSpecError {
        Malformed(String),
        UnknownFactory(String),
    }

    impl core::fmt::Debug for ElementFactory {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.debug_struct("ElementFactory")
                .field("name", &self.desc.name)
                .finish_non_exhaustive()
        }
    }

    /// The memory domain a consumer accepting `accepted` wants its frames in: its
    /// most-preferred domain (GPU-resident before `System`, per `DomainSet`).
    /// [`DomainSet::ALL`] is the default an element that never declared carries,
    /// meaning "imposes no requirement" rather than "wants any domain", so it
    /// derives `System` and leaves a plain pipeline's selection alone.
    fn memory_preference(accepted: DomainSet) -> MemoryDomainKind {
        if accepted == DomainSet::ALL {
            return MemoryDomainKind::System;
        }
        accepted.preferred().unwrap_or(MemoryDomainKind::System)
    }

    /// A runtime collection of element factories the auto-plugger searches over,
    /// the analog of GStreamer's plugin registry. Registration order is the
    /// tie-break only indirectly: [`find_chain`] is breadth-first, so among
    /// equal-length chains the one whose elements register earliest is found
    /// first.
    #[derive(Debug, Clone, Default)]
    pub struct Registry {
        factories: Vec<ElementFactory>,
        sources: Vec<SourceFactory>,
        uris: Vec<UriSourceFactory>,
        launch: Vec<LaunchFactory>,
        muxers: Vec<MuxerFactory>,
        demuxes: Vec<DemuxFactory>,
        fanout_srcs: Vec<FanoutSrcFactory>,
        /// gst-canonical-name aliases: each maps a name to an ordered list
        /// of registered targets, the first that is actually registered wins. A
        /// plain rename is a one-entry list; `autovideosink` is a fallback chain
        /// (`waylandsink`, `kmssink`, ..., `fakevideosink`). Resolved at `make_*` time,
        /// so an alias whose targets are all feature-gated-out simply misses.
        aliases: Vec<(&'static str, &'static [&'static str])>,
        uri_sources: Vec<(&'static str, UriStage)>,
        uri_sinks: Vec<(&'static str, UriStage)>,
        /// The `playbin uri=X` auto-fan-out hooks. A lone
        /// `playbin` in a text pipeline tries each in registration order until one
        /// handles the URI (`Ok(Some)`); each declines (`Ok(None)`) a container it
        /// does not parse, so one hook per container type coexists (MKV, TS, ...).
        /// Empty (the default) leaves `playbin` as the single-stream pipeline.
        playbin: Vec<PlaybinHook>,
        /// URI fan-out hooks, the open-ported siblings of `playbin`. A
        /// lone `fallbacksrc uri=X` tries each in registration order until one
        /// claims the container, then puts a `fallbackswitch` between every port
        /// and its sink. Empty (the default) leaves `fallbacksrc` single-stream.
        uri_fanout: Vec<UriFanoutHook>,
        uri_playlist: Option<UriPlaylistHook>,
        /// Explicit-demux fan-out hooks: a named demux element with several
        /// output-pad references and a file source upstream tries each in order
        /// until one builds the multi-output demuxer (`Some`); each declines
        /// (`None`) a container it does not parse. Empty (the default) leaves a
        /// demux element single-stream (its default launch registration).
        demux_select: Vec<DemuxSelectHook>,
        demux_caps_select: Vec<DemuxCapsSelectHook>,
        demux_stream: Vec<DemuxStreamHook>,
        /// `decodebin` fan-out hooks: the decode-per-port sibling of
        /// `demux_select`. A `decodebin name=d` with several `d.` refs and a file
        /// upstream tries each until one parses the container, returning the
        /// demuxer + per-port caps so the parser splices a decoder onto each port.
        decodebin_select: Vec<DecodebinSelectHook>,
        /// The `fallbacksrc` source-restart hook. `None` (the default)
        /// leaves a `fallbacksrc`'s sources unwrapped: a dead main source stays
        /// dead and the switch holds the fallback.
        restart_source: Option<RestartSourceHook>,
        /// The `fallbacksrc` restart hook for a fanned-out session, the
        /// multi-output sibling of `restart_source`. `None` (the default) leaves a
        /// fanned-out session unwrapped.
        restart_fanout_source: Option<RestartFanoutSourceHook>,
        splice_info_shift: Option<SpliceInfoShift>,
        /// The `fallbacksrc` manual-unblock handle, the release control
        /// each life of a `manual-unblock=true` source waits on. `None` (the
        /// default) makes `manual-unblock=true` a parse error, since nothing
        /// could release the source.
        unblock: Option<UnblockHandle>,
        /// The application's source for a `fallbacksrc` with no `uri=`.
        /// `None` (the default) makes such a line a parse error.
        fallbacksrc_main_source: Option<FallbacksrcSourceFactory>,
        // None leaves a line with no `fallback-uri=` the dummy generators
        fallbacksrc_fallback_source: Option<FallbacksrcSourceFactory>,
        /// Bare-`decodebin` primary-stream hooks: a `filesrc location=X !
        /// decodebin` on a container tries each until one sniffs the file and names
        /// the single-stream demux + stream selection for its primary decodable
        /// stream. Empty (the default) keeps the demux's declared default port, so
        /// an audio-only container plugs the wrong (video) decoder.
        primary_stream: Vec<PrimaryStreamHook>,
        manifest_sources: Vec<ManifestSource>,
        /// Optional parser injector: given a decode-chain input caps,
        /// returns a parser element to splice in just before the decoder (e.g. an
        /// access-unit-re-framing `h264parse` for `CompressedVideo { H264, .. }`),
        /// or `None` to decode the input directly. A decoder fed un-aligned units
        /// (one MPEG-TS PES that is not one access unit) mis-parses; this is how
        /// the registry mirrors GStreamer's `decodebin` always inserting a parser.
        /// Maps input caps to the LAUNCH NAME of the parser (a name, not a
        /// boxed element, so the name-based `decodebin` expansion in `parse_launch`
        /// shares the one mapping); the element is built via
        /// [`make_element`](Self::make_element). A bare function pointer so the
        /// registry stays `Debug` + `Default`; [`default_registry`](crate) sets it.
        /// `None` (the default) decodes directly, preserving the prior behaviour
        /// for registries that do not set it.
        parser_provider: Option<fn(&Caps) -> Option<&'static str>>,
        /// Encoder candidates for a coded target caps, in preference order
        /// (hardware before software), consulted by the `encodebin` expansion.
        encoder_provider: Option<EncoderProvider>,
        /// Muxer candidates for a container caps, in preference order.
        muxer_provider: Option<MuxerProvider>,
        /// The memory-domain converter factory `parse_launch` splices with.
        /// The converter elements live outside this crate, so the registry
        /// carries the factory; `None` (the default) leaves a domain mismatch to
        /// fail loud at negotiation, as it did before.
        domain_converter: Option<DomainConverterHook>,
        forbid_implicit_downloads: bool,
        transfer_costs: Vec<DomainTransferCost>,
        rank_overridden: Vec<&'static str>,
    }

    fn uri_stage(stages: &[(&'static str, UriStage)], scheme: &str) -> Option<UriStage> {
        stages
            .iter()
            .find(|(registered, _)| *registered == scheme)
            .map(|(_, stage)| *stage)
    }

    impl Registry {
        /// An empty registry.
        pub fn new() -> Self {
            Self::default()
        }

        /// Register one element factory (a transform / sink the search composes
        /// into chains), returning `&mut self` to chain calls.
        pub fn register(&mut self, factory: ElementFactory) -> &mut Self {
            self.factories.push(factory);
            self
        }

        /// Register one source factory (a graph root for [`Self::build_playbin`]),
        /// returning `&mut self` to chain calls.
        pub fn register_source(&mut self, source: SourceFactory) -> &mut Self {
            self.sources.push(source);
            self
        }

        /// Register one URI-scheme handler (a graph root for
        /// [`build_uridecodebin`](Self::build_uridecodebin)), returning
        /// `&mut self` to chain calls.
        pub fn register_uri(&mut self, handler: UriSourceFactory) -> &mut Self {
            self.uris.push(handler);
            self
        }

        /// Register a named transform / sink for the `gst-launch` parser and
        /// `gst-inspect`, returning `&mut self` to chain calls.
        pub fn register_launch(&mut self, factory: LaunchFactory) -> &mut Self {
            self.launch.push(factory);
            self
        }

        /// Register a named fan-in muxer for the `gst-launch` parser,
        /// returning `&mut self` to chain calls.
        pub fn register_muxer(&mut self, factory: MuxerFactory) -> &mut Self {
            self.muxers.push(factory);
            self
        }

        /// Register a named fan-out demuxer for the `gst-launch` parser,
        /// returning `&mut self` to chain calls.
        pub fn register_fanout_src(&mut self, factory: FanoutSrcFactory) -> &mut Self {
            self.fanout_srcs.push(factory);
            self
        }

        /// Whether `name` is a registered terminal fan-out source.
        pub fn is_fanout_src(&self, name: &str) -> bool {
            self.fanout_srcs.iter().any(|f| f.name == name)
        }

        pub fn is_source(&self, name: &str) -> bool {
            let name = self.resolve_alias(name);
            self.sources.iter().any(|s| s.name == name)
        }

        /// Build a registered terminal fan-out source with `outputs` ports.
        pub fn make_fanout_src(
            &self,
            name: &str,
            outputs: usize,
        ) -> Option<Box<dyn crate::fanout::DynMultiOutputSource>> {
            self.fanout_srcs
                .iter()
                .find(|f| f.name == name)
                .map(|f| (f.build)(outputs))
        }

        pub fn register_demux(&mut self, factory: DemuxFactory) -> &mut Self {
            self.demuxes.push(factory);
            self
        }

        /// Register a `playbin uri=X` auto-fan-out hook: a lone `playbin`
        /// in a [`parse_launch`](crate::runtime::parse_launch) pipeline tries the
        /// registered hooks in order until one handles the URI. Register one per
        /// container type (MKV, TS, ...); each declines a container it does not
        /// parse. Returns `&mut self` to chain calls.
        pub fn register_playbin(&mut self, hook: PlaybinHook) -> &mut Self {
            self.playbin.push(hook);
            self
        }

        /// The registered URI fan-out hooks, tried in order by a lone
        /// `fallbacksrc uri=X` in a [`parse_launch`](crate::runtime::parse_launch)
        /// pipeline.
        pub fn uri_fanout_hooks(&self) -> &[UriFanoutHook] {
            &self.uri_fanout
        }

        /// Register a URI fan-out hook: a lone `fallbacksrc uri=X` tries
        /// the registered hooks in order until one claims the container, then
        /// carries every port it reports at once. Register one per container
        /// type; each declines a container it does not parse. Returns `&mut self`
        /// to chain calls.
        pub fn register_uri_fanout(&mut self, hook: UriFanoutHook) -> &mut Self {
            self.uri_fanout.push(hook);
            self
        }

        pub fn uri_playlist_hook(&self) -> Option<UriPlaylistHook> {
            self.uri_playlist
        }

        pub fn register_uri_playlist(&mut self, hook: UriPlaylistHook) -> &mut Self {
            self.uri_playlist = Some(hook);
            self
        }

        /// The registered explicit-demux fan-out hooks, tried in order by
        /// [`parse_launch`](crate::runtime::parse_launch) for a named demux element
        /// with several output-pad references and a file source upstream.
        pub fn demux_select_hooks(&self) -> &[DemuxSelectHook] {
            &self.demux_select
        }

        /// Register an explicit-demux fan-out hook: a named demux element
        /// (`matroskademux name=d  d.video_0 ! ...  d.audio_0 ! ...`) fed by a file
        /// source tries the registered hooks in order until one probes the file and
        /// builds the multi-output demuxer. Register one per container type; each
        /// declines a container it does not parse. Returns `&mut self` to chain.
        pub fn register_demux_select(&mut self, hook: DemuxSelectHook) -> &mut Self {
            self.demux_select.push(hook);
            self
        }

        pub fn demux_caps_select_hooks(&self) -> &[DemuxCapsSelectHook] {
            &self.demux_caps_select
        }

        pub fn register_demux_caps_select(&mut self, hook: DemuxCapsSelectHook) -> &mut Self {
            self.demux_caps_select.push(hook);
            self
        }

        pub fn demux_stream_hooks(&self) -> &[DemuxStreamHook] {
            &self.demux_stream
        }

        pub fn register_demux_stream(&mut self, hook: DemuxStreamHook) -> &mut Self {
            self.demux_stream.push(hook);
            self
        }

        /// The `decodebin` fan-out hooks, tried in order by
        /// [`parse_launch`](crate::runtime::parse_launch) for a `decodebin name=d`
        /// with several `d.` references and a file source upstream.
        pub fn decodebin_select_hooks(&self) -> &[DecodebinSelectHook] {
            &self.decodebin_select
        }

        /// Register a `decodebin` fan-out hook: a `decodebin name=d` fed by a
        /// file source tries the registered hooks until one parses the container,
        /// returning the multi-output demuxer + per-port caps so the parser splices
        /// a decoder onto each port. One per container type. Returns `&mut self`.
        pub fn register_decodebin_select(&mut self, hook: DecodebinSelectHook) -> &mut Self {
            self.decodebin_select.push(hook);
            self
        }

        /// The `fallbacksrc` source-restart hook, if one is registered.
        pub fn restart_source_hook(&self) -> Option<RestartSourceHook> {
            self.restart_source
        }

        /// Register the `fallbacksrc` source-restart hook: the wrapper
        /// that rebuilds a URI source when it fails, stalls, or ends. One per
        /// registry; a second call replaces the first. Returns `&mut self`.
        pub fn register_restart_source(&mut self, hook: RestartSourceHook) -> &mut Self {
            self.restart_source = Some(hook);
            self
        }

        /// The `fallbacksrc` restart hook for a fanned-out session, if one
        /// is registered.
        pub fn restart_fanout_source_hook(&self) -> Option<RestartFanoutSourceHook> {
            self.restart_fanout_source
        }

        /// Register the `fallbacksrc` restart hook for a fanned-out session,
        /// the multi-output sibling of
        /// [`register_restart_source`](Self::register_restart_source). One per
        /// registry; a second call replaces the first. Returns `&mut self`.
        pub fn register_restart_fanout_source(
            &mut self,
            hook: RestartFanoutSourceHook,
        ) -> &mut Self {
            self.restart_fanout_source = Some(hook);
            self
        }

        pub(crate) fn splice_info_shift(&self) -> Option<SpliceInfoShift> {
            self.splice_info_shift
        }

        pub fn register_splice_info_shift(&mut self, shift: SpliceInfoShift) -> &mut Self {
            self.splice_info_shift = Some(shift);
            self
        }

        /// The `fallbacksrc` manual-unblock handle, if one is registered.
        pub fn unblock_handle(&self) -> Option<UnblockHandle> {
            self.unblock.clone()
        }

        /// Register the `fallbacksrc` manual-unblock handle: the release
        /// control every life of a `manual-unblock=true` source waits on, stored
        /// as a clone so the application keeps its own. One per registry; a
        /// second call replaces the first. Returns `&mut self`.
        pub fn register_unblock_handle(&mut self, handle: &UnblockHandle) -> &mut Self {
            self.unblock = Some(handle.clone());
            self
        }

        /// The application's source for a `fallbacksrc` with no `uri=`, if
        /// one is registered.
        pub fn fallbacksrc_main_source(&self) -> Option<FallbacksrcSourceFactory> {
            self.fallbacksrc_main_source.clone()
        }

        /// Register the source a `fallbacksrc` with no `uri=` runs as its main
        /// source. A `uri=` on the line still wins, as in gst. One per
        /// registry, a second call replaces the first. Returns `&mut self`.
        pub fn register_fallbacksrc_main_source(
            &mut self,
            factory: FallbacksrcSourceFactory,
        ) -> &mut Self {
            self.fallbacksrc_main_source = Some(factory);
            self
        }

        pub fn fallbacksrc_fallback_source(&self) -> Option<FallbacksrcSourceFactory> {
            self.fallbacksrc_fallback_source.clone()
        }

        /// The fallback source of a `fallbacksrc` with no `fallback-uri=`,
        /// in place of the dummy generators. A second call replaces the first.
        pub fn register_fallbacksrc_fallback_source(
            &mut self,
            factory: FallbacksrcSourceFactory,
        ) -> &mut Self {
            self.fallbacksrc_fallback_source = Some(factory);
            self
        }

        /// Register a bare-`decodebin` primary-stream hook: a `filesrc
        /// location=X ! decodebin` on a container tries each until one sniffs the
        /// file and names the single-stream demux + stream selection for its primary
        /// decodable stream. One per container type. Returns `&mut self`.
        pub fn register_primary_stream(&mut self, hook: PrimaryStreamHook) -> &mut Self {
            self.primary_stream.push(hook);
            self
        }

        pub fn register_manifest_source(&mut self, source: ManifestSource) -> &mut Self {
            self.manifest_sources.push(source);
            self
        }

        pub(crate) fn manifest_streams(
            &self,
            uri: &str,
            props: &[(String, String)],
        ) -> Option<(&'static str, ContainerStreams)> {
            self.manifest_sources
                .iter()
                .find_map(|source| Some((source.element, (source.streams)(uri, props)?)))
        }

        /// The single-stream demux selections for a bare `decodebin` on the
        /// container at `location` with `caps`, from the first hook that parses it;
        /// `None` when none applies (an unreadable file, or no hook
        /// registered for the container).
        pub fn container_streams(&self, location: &str, caps: &Caps) -> Option<ContainerStreams> {
            let mut listed = self.container_streams_with_encrypted(location, caps)?;
            let (encrypted, clear): (Vec<_>, Vec<_>) = listed
                .streams
                .into_iter()
                .partition(|stream| stream.encrypted);
            listed.streams = clear;
            listed.unsupported.extend(
                encrypted
                    .iter()
                    .map(|stream| alloc::format!("encrypted {}", stream.caps.to_gst_string())),
            );
            Some(listed)
        }

        // `container_streams` lists encrypted streams as unsupported, for a caller with no content key
        pub fn container_streams_with_encrypted(
            &self,
            location: &str,
            caps: &Caps,
        ) -> Option<ContainerStreams> {
            // a network source's location is a URI, which the file hooks would open as a path
            if Uri::parse(location).is_some() {
                return self
                    .manifest_streams(location, &[])
                    .map(|(_, streams)| streams);
            }
            self.primary_stream
                .iter()
                .find_map(|hook| hook(location, caps))
        }

        // a demuxer's pad template lists raw video, so only the hook's stream list says which decoder a file needs
        pub(crate) fn source_container_streams(
            &self,
            source: &dyn DynSourceLoop,
            caps: &Caps,
        ) -> Option<(String, ContainerStreams)> {
            let Some(PropValue::Str(location)) = source.get_property("location") else {
                return None;
            };
            let streams = self
                .container_streams_with_encrypted(&location, caps)
                .filter(|listed| !listed.streams.is_empty())?;
            Some((location, streams))
        }

        // empty for a source of an elementary stream, and for one no hook lists
        pub(crate) fn clear_source_streams(&self, source: &UriSource) -> Vec<PrimaryStream> {
            self.source_container_streams(source.source.as_ref(), &source.caps)
                .map(|(_, listed)| listed.streams)
                .unwrap_or_default()
                .into_iter()
                .filter(|stream| !stream.encrypted)
                .collect()
        }

        /// Set the parser injector consulted by [`decodebin`](Self::decodebin) and
        /// [`decodebin_preferring`](Self::decodebin_preferring): before a
        /// decode chain is spliced, `provider(input)` may name a registered parser
        /// (e.g. an access-unit-re-framing `h264parse`) to prepend ahead of the
        /// decoder, so the decoder is fed one access unit per packet. The
        /// name-based `decodebin` expansion in `parse_launch` consults the same
        /// mapping via [`parser_name`](Self::parser_name). Returns
        /// `&mut self` to chain calls.
        pub fn set_parser_provider(
            &mut self,
            provider: fn(&Caps) -> Option<&'static str>,
        ) -> &mut Self {
            self.parser_provider = Some(provider);
            self
        }

        /// Set the encoder chooser consulted by the `encodebin` expansion: for a
        /// coded target caps (a stream of an encoding profile), `provider(target)`
        /// names the launch elements that can produce it, most preferred first, and
        /// [`encoder_choice`](Self::encoder_choice) takes the first one this build
        /// actually registered. Returns `&mut self` to chain calls.
        pub fn set_encoder_provider(&mut self, provider: EncoderProvider) -> &mut Self {
            self.encoder_provider = Some(provider);
            self
        }

        /// Set the muxer chooser consulted by the `encodebin` expansion: for a
        /// container caps, `provider(container)` names the muxers that write it,
        /// most preferred first. Returns `&mut self` to chain calls.
        pub fn set_muxer_provider(&mut self, provider: MuxerProvider) -> &mut Self {
            self.muxer_provider = Some(provider);
            self
        }

        /// The encoder that produces `target`: the first candidate this build
        /// registered and can run, with the properties that pin it to this codec.
        /// `None` when no provider is set, the target has no candidates, or every
        /// candidate is compiled out (the "no encoder for this profile" a caller
        /// reports).
        pub fn encoder_choice(&self, target: &Caps) -> Option<&'static EncoderChoice> {
            let candidates = self
                .encoder_provider
                .and_then(|provider| provider(target))?;
            candidates
                .iter()
                .find(|choice| self.has_usable_launch(choice.element))
        }

        /// The launch name of the muxer that writes `container`, chosen the way
        /// [`encoder_choice`](Self::encoder_choice) chooses an encoder.
        pub fn muxer_name(&self, container: &Caps) -> Option<&'static str> {
            let candidates = self
                .muxer_provider
                .and_then(|provider| provider(container))?;
            candidates.iter().copied().find(|name| {
                self.has_usable_launch(name) || self.muxers.iter().any(|m| m.name == *name)
            })
        }

        /// Whether a launch factory of this name is registered and its
        /// `with_usable` check (if any) passes here.
        pub fn unusable_encoders(&self, target: &Caps) -> Vec<String> {
            let Some(candidates) = self.encoder_provider.and_then(|provider| provider(target))
            else {
                return Vec::new();
            };
            candidates
                .iter()
                .filter_map(|choice| {
                    let reason = self.unusable_reason(choice.element)?;
                    Some(format!("{} ({reason})", choice.element))
                })
                .collect()
        }

        pub fn unusable_reason(&self, name: &str) -> Option<String> {
            // names that run here and names this build lacks both give None
            if let Some(factory) = self.launch.iter().find(|factory| factory.name == name) {
                return factory.usable().err();
            }
            let (_, targets) = self.aliases.iter().find(|(alias, _)| *alias == name)?;
            if self.resolve_alias(name) != name {
                return None;
            }
            let reasons: Vec<String> = targets
                .iter()
                .filter_map(|&target| match self.alias_target(target) {
                    AliasTarget::Unusable(reason) => Some(format!("{target} ({reason})")),
                    AliasTarget::Usable | AliasTarget::NotBuilt => None,
                })
                .collect();
            (!reasons.is_empty()).then(|| reasons.join(", "))
        }

        fn has_usable_launch(&self, name: &str) -> bool {
            self.launch
                .iter()
                .any(|factory| factory.name == name && factory.usable().is_ok())
        }

        /// Set the memory-domain converter factory a parsed pipeline is spliced
        /// with: after the graph is built, an edge whose producer and
        /// consumer share no memory domain gets `factory(from, to)` inserted, so a
        /// text pipeline reaches a GPU sink from a GPU decoder without naming the
        /// bridge element. Returns `&mut self` to chain calls.
        pub fn set_domain_converter(&mut self, factory: DomainConverterHook) -> &mut Self {
            self.domain_converter = Some(factory);
            self
        }

        /// Require a download element to be named in the launch line.
        pub fn forbid_implicit_downloads(&mut self) -> &mut Self {
            self.forbid_implicit_downloads = true;
            self
        }

        /// Price the converter the domain-converter factory builds for one edge,
        /// so the cost-based search can weigh a chain whose output needs it.
        pub fn register_transfer_cost(&mut self, transfer: DomainTransferCost) -> &mut Self {
            self.transfer_costs.push(transfer);
            self
        }

        pub fn splice_domain_converters<'a>(
            &self,
            graph: Graph<GraphNodeRef<'a>>,
        ) -> Graph<GraphNodeRef<'a>> {
            match self.domain_converter {
                Some(factory) => {
                    crate::runtime::auto_plug_domain_converters(graph, &|from, to, device| {
                        if self.forbid_implicit_downloads && !from.is_system() && to.is_system() {
                            return None;
                        }
                        factory(from, to, device)
                    })
                }
                None => graph,
            }
        }

        /// The launch name of the re-framing parser `decodebin` prepends ahead of
        /// a decoder for `input` caps, if the provider names one.
        pub fn parser_name(&self, input: &Caps) -> Option<&'static str> {
            self.parser_provider.and_then(|provider| provider(input))
        }

        /// Prepend the [`parser_provider`](Self::set_parser_provider)'s parser to a
        /// just-autoplugged decode chain, when one is configured and the chain is a
        /// real decode (non-empty: an already-satisfied input needs no parser).
        /// Returns the launch name of the parser it prepended, so a caller with
        /// [`AutoplugParams`] can address it like any other auto-plugged element.
        pub(crate) fn maybe_prepend_parser(
            &self,
            input: &Caps,
            elements: &mut Vec<Box<dyn DynAsyncElement>>,
        ) -> Option<&'static str> {
            if elements.is_empty() {
                return None;
            }
            let name = self.parser_name(input)?;
            let parser = self.make_element(name)?;
            elements.insert(0, parser);
            Some(name)
        }

        /// The registered [`PlaybinHook`]s, in registration order (empty if none,
        /// so `playbin` stays the single-stream pipeline). The parser tries
        /// them in turn for a lone `playbin uri=`.
        pub fn playbin_hooks(&self) -> &[PlaybinHook] {
            &self.playbin
        }

        /// Register a gst-canonical-name alias: `name` resolves, at
        /// `make_source` / `make_element` time, to the first of `targets` that is
        /// actually registered. Use a one-entry list for a plain rename
        /// (`avdec_h264` -> `ffmpegdec`) and a fallback chain for an auto element
        /// (`autovideosink` -> `["waylandsink", "kmssink", "fakevideosink"]`). Returns
        /// `&mut self` to chain calls.
        pub fn register_alias(
            &mut self,
            name: &'static str,
            targets: &'static [&'static str],
        ) -> &mut Self {
            self.aliases.push((name, targets));
            self
        }

        pub fn register_uri_source(&mut self, scheme: &'static str, stage: UriStage) -> &mut Self {
            self.uri_sources.push((scheme, stage));
            self
        }

        pub fn register_uri_sink(&mut self, scheme: &'static str, stage: UriStage) -> &mut Self {
            self.uri_sinks.push((scheme, stage));
            self
        }

        pub fn uri_source(&self, scheme: &str) -> Option<UriStage> {
            uri_stage(&self.uri_sources, scheme)
        }

        pub fn uri_sink(&self, scheme: &str) -> Option<UriStage> {
            uri_stage(&self.uri_sinks, scheme)
        }

        /// Resolve a name through the alias table to the first target that is
        /// registered and can run here, or the name itself when it is not an
        /// alias. One hop only (aliases do not chain to other aliases).
        ///
        /// A launch target that declared a
        /// [`with_usable`](LaunchFactory::with_usable) check is skipped when the
        /// check says no, so `autovideosink` falls past a display sink that was
        /// compiled in but has no display to present on. The last entry of an
        /// auto alias is a fake sink, which always runs.
        pub(crate) fn resolve_alias<'a>(&self, name: &'a str) -> &'a str {
            if let Some((_, targets)) = self.aliases.iter().find(|(a, _)| *a == name) {
                for &t in *targets {
                    if let AliasTarget::Usable = self.alias_target(t) {
                        return t;
                    }
                }
            }
            name
        }

        fn alias_target(&self, target: &str) -> AliasTarget {
            if let Some(factory) = self.launch.iter().find(|f| f.name == target) {
                return match factory.usable() {
                    Ok(()) => AliasTarget::Usable,
                    Err(reason) => AliasTarget::Unusable(reason),
                };
            }
            if self.sources.iter().any(|s| s.name == target)
                || self.muxers.iter().any(|m| m.name == target)
                || self.demuxes.iter().any(|d| d.name == target)
            {
                return AliasTarget::Usable;
            }
            AliasTarget::NotBuilt
        }

        fn alias_fallthrough(&self, alias: &str, resolved: &str) -> String {
            let (_, targets) = self
                .aliases
                .iter()
                .find(|(a, _)| *a == alias)
                .expect("only an alias resolves to another name");
            let mut skipped: Vec<String> = Vec::new();
            let mut not_built: Vec<&str> = Vec::new();
            for &target in targets.iter().take_while(|&&t| t != resolved) {
                match self.alias_target(target) {
                    AliasTarget::Unusable(reason) => skipped.push(format!("{target} ({reason})")),
                    AliasTarget::NotBuilt => not_built.push(target),
                    AliasTarget::Usable => {}
                }
            }
            let mut parts: Vec<String> = Vec::new();
            if !skipped.is_empty() {
                parts.push(format!("cannot run here: {}", skipped.join(", ")));
            }
            if !not_built.is_empty() {
                parts.push(format!("not in this build: {}", not_built.join(", ")));
            }
            parts.join("; ")
        }

        /// Construct a registered source by name (the parser's first element).
        /// `None` if no source is registered under `name` (after alias resolution).
        pub fn make_source(&self, name: &str) -> Option<Box<dyn DynSourceLoop>> {
            let name = self.resolve_alias(name);
            self.sources
                .iter()
                .find(|s| s.name == name)
                .map(|s| (s.build)())
        }

        pub(crate) fn source_takes_caps_from_filter(&self, name: &str) -> bool {
            let name = self.resolve_alias(name);
            self.sources
                .iter()
                .find(|s| s.name == name)
                .is_some_and(|s| s.caps_from_filter)
        }

        /// Construct a registered transform / sink by name (a parser interior or
        /// tail element), default-configured. `None` if `name` is not registered
        /// via [`register_launch`](Self::register_launch) (after alias resolution).
        pub fn make_element(&self, name: &str) -> Option<Box<dyn DynAsyncElement>> {
            const DISCARDING_SINKS: [&str; 3] = ["fakesink", "fakevideosink", "fakeaudiosink"];
            let resolved = self.resolve_alias(name);
            if DISCARDING_SINKS.contains(&resolved) && name != resolved {
                crate::g2g_warn!(
                    crate::log::Target::category(crate::log::short_type_name::<Self>()),
                    "{name} found no usable sink ({}), using {resolved}: the pipeline runs but its output goes nowhere",
                    self.alias_fallthrough(name, resolved)
                );
            }
            self.launch
                .iter()
                .find(|f| f.name == resolved)
                .map(|f| (f.build)())
        }

        /// The caps a registered element is known to produce on its source pad,
        /// without constructing or negotiating it: a source's declared output, or
        /// a transform / sink's first fixed source-pad template alternative.
        /// `None` for an unregistered name or one whose source pad is wildcard.
        /// The `decodebin` parser uses this to learn its upstream caps (the input
        /// to the auto-plug search). Reads the factory-declared media type; it does
        /// not reflect instance properties that re-type the output (e.g. a
        /// `filesrc`'s `bytestream-format`).
        pub fn declared_output_caps(&self, name: &str) -> Option<Caps> {
            let name = self.resolve_alias(name);
            if let Some(s) = self.sources.iter().find(|s| s.name == name) {
                return Some(s.output().clone());
            }
            let f = self.launch.iter().find(|f| f.name == name)?;
            let t = f
                .templates
                .iter()
                .find(|t| t.direction == PadDirection::Source)?;
            match &t.caps {
                PadCaps::Fixed(set) => set.alternatives().first().cloned(),
                PadCaps::Any => None,
            }
        }

        // `None` for an unregistered name or one whose sink pad takes any caps
        pub fn declared_input_caps(&self, name: &str) -> Option<CapsSet> {
            let name = self.resolve_alias(name);
            let f = self.launch.iter().find(|f| f.name == name)?;
            let t = f
                .templates
                .iter()
                .find(|t| t.direction == PadDirection::Sink)?;
            match &t.caps {
                PadCaps::Fixed(set) => Some(set.clone()),
                PadCaps::Any => None,
            }
        }

        /// Construct a registered fan-in muxer by name with `inputs` input pads
        /// (the parser derives the count from link degree, so it matches the
        /// muxer node's input-pad count). `None` if `name` is not registered via
        /// [`register_muxer`](Self::register_muxer).
        pub fn make_muxer(
            &self,
            name: &str,
            inputs: usize,
        ) -> Option<Box<dyn DynMultiInputElement>> {
            let name = self.resolve_alias(name);
            self.muxers
                .iter()
                .find(|m| m.name == name)
                .map(|m| (m.build)(inputs))
        }

        /// Construct a registered fan-out demuxer by name with `outputs` output
        /// pads (the parser derives the count from the `d.` link degree, so it
        /// matches the demux node's fan-out). `None` if `name` is not registered
        /// via [`register_demux`](Self::register_demux).
        pub fn make_demux(
            &self,
            name: &str,
            outputs: usize,
        ) -> Option<Box<dyn DynMultiOutputElement>> {
            let name = self.resolve_alias(name);
            self.demuxes
                .iter()
                .find(|d| d.name == name)
                .map(|d| (d.build)(outputs))
        }

        /// Whether `name` is registered as a fan-out demuxer (the parser uses this
        /// to allow a multi-output node without an explicit `tee`).
        pub fn is_demux(&self, name: &str) -> bool {
            self.demuxes.iter().any(|d| d.name == name)
        }

        pub fn demux_routes_one_named_pad(&self, name: &str) -> bool {
            self.demuxes
                .iter()
                .any(|d| d.name == name && d.routes_one_named_pad)
        }

        /// Whether `name` is registered as a fan-in muxer. The transpose of
        /// [`is_demux`](Self::is_demux): the parser uses it to build a fan-in node
        /// from a name whose link degree is one, which is how an element whose
        /// output cadence is its own (`livesync`) reaches a plain chain, since the
        /// deadline tick only reaches a fan-in arm.
        pub fn is_muxer(&self, name: &str) -> bool {
            let name = self.resolve_alias(name);
            self.muxers.iter().any(|m| m.name == name)
        }

        // `None` for an unregistered name or a muxer that takes any kind of stream
        pub fn muxer_input_kinds(&self, name: &str) -> Option<&'static [StreamType]> {
            let name = self.resolve_alias(name);
            self.muxers
                .iter()
                .find(|m| m.name == name)
                .and_then(|m| m.input_kinds)
        }

        /// Whether `name` is registered as a transform / sink, the thing
        /// [`make_element`](Self::make_element) builds. A name registered both
        /// ways (`mp4mux`, `textoverlay`) is its single-input element at link
        /// degree one and its muxer above that, so the parser has to tell the two
        /// registrations apart without constructing either.
        pub fn is_launch_element(&self, name: &str) -> bool {
            let name = self.resolve_alias(name);
            self.launch.iter().any(|f| f.name == name)
        }

        /// Whether the single-input element registered as `name` accepts what
        /// the element registered as `upstream` puts out. `None` when either
        /// side is unregistered or its pad is a wildcard: the parser cannot
        /// tell, and treats that as acceptance.
        pub fn launch_element_accepts(&self, name: &str, upstream: &str) -> Option<bool> {
            let name = self.resolve_alias(name);
            let upstream = self.resolve_alias(upstream);
            let produced = match self.sources.iter().find(|s| s.name == upstream) {
                Some(source) => source.outputs.clone(),
                None => {
                    let factory = self.launch.iter().find(|f| f.name == upstream)?;
                    pad_caps(&factory.templates, PadDirection::Source)?.clone()
                }
            };
            let factory = self.launch.iter().find(|f| f.name == name)?;
            let sink = factory
                .templates
                .iter()
                .find(|t| t.direction == PadDirection::Sink)?;
            if matches!(sink.caps, PadCaps::Any) {
                return None;
            }
            Some(produced.alternatives().iter().any(|caps| {
                let as_source = PadTemplate::source(CapsSet::one(caps.clone()));
                matches!(
                    pad_link(&as_source, sink),
                    Ok(_) | Err(NegotiationFailure::Unfixable { .. })
                )
            }))
        }

        /// Whether `name` names something this registry can build: any factory
        /// list, or an alias resolving into one. The launch parser asks this to
        /// tell a new chain's head from a typo'd property, since both are bare
        /// tokens with no `=`.
        pub fn knows_element(&self, name: &str) -> bool {
            let name = self.resolve_alias(name);
            self.sources.iter().any(|s| s.name == name)
                || self.launch.iter().any(|f| f.name == name)
                || self.muxers.iter().any(|m| m.name == name)
                || self.demuxes.iter().any(|d| d.name == name)
                || self.fanout_srcs.iter().any(|f| f.name == name)
                || self.factories.iter().any(|f| f.desc.name == name)
        }

        /// The names in the inspection catalog, in registration order within
        /// each kind of element.
        pub fn element_names(&self) -> Vec<&'static str> {
            let mut names: Vec<_> = self
                .sources
                .iter()
                .map(|s| s.name)
                .chain(self.launch.iter().map(|f| f.name))
                // A muxer dual-registered as a launch element (e.g. `mp4mux`) is
                // already listed above; only emit muxer-only names here.
                .chain(
                    self.muxers
                        .iter()
                        .map(|m| m.name)
                        .filter(|name| !self.launch.iter().any(|f| f.name == *name)),
                )
                .chain(self.demuxes.iter().map(|d| d.name).filter(|name| {
                    !self.launch.iter().any(|f| f.name == *name)
                        && !self.muxers.iter().any(|m| m.name == *name)
                }))
                .collect();
            for source in &self.fanout_srcs {
                if !names.contains(&source.name) {
                    names.push(source.name);
                }
            }
            if self.has_uri_decode_bin() && !names.contains(&URI_DECODE_BIN) {
                names.push(URI_DECODE_BIN);
            }
            names
        }

        fn has_uri_decode_bin(&self) -> bool {
            !self.uris.is_empty() || !self.uri_fanout.is_empty()
        }

        /// One line per registerable element, `name: Long-name` (the long name
        /// from the element's [`metadata`](crate::AsyncElement::metadata), or just
        /// the name when it declares none), for the `gst-inspect` element index.
        /// Sorted by name, as `gst-inspect` sorts its index. Each element is
        /// default-built to read its metadata (side-effect-free, like
        /// [`inspect`](Self::inspect)).
        pub fn element_listing(&self) -> Vec<String> {
            use alloc::string::ToString;
            let mut names = self.element_names();
            names.sort_unstable();
            names
                .into_iter()
                .filter_map(|name| {
                    let facts = self.element_facts(name)?;
                    let mut line = name.to_string();
                    if !facts.metadata.long_name.is_empty() {
                        line.push_str(": ");
                        line.push_str(facts.metadata.long_name);
                    }
                    if facts.experimental {
                        line.push_str(" [experimental]");
                    }
                    Some(line)
                })
                .collect()
        }

        /// What [`inspect`](Self::inspect) and [`describe`](Self::describe)
        /// report about the named element, `None` if it is not registered. The
        /// element is default-built to read its property table (the specs are
        /// `&'static`, behind an instance method), so building must be
        /// side-effect-free, as the in-tree constructors are.
        fn element_facts(&self, name: &str) -> Option<ElementFacts<'_>> {
            if let Some(s) = self.sources.iter().find(|s| s.name == name) {
                let src = (s.build)();
                return Some(ElementFacts {
                    role: "source",
                    experimental: s.experimental,
                    metadata: src.metadata(),
                    output_caps: Some(s.outputs_text()),
                    templates: None,
                    link_degree: None,
                    properties: src.properties(),
                });
            }
            if let Some(f) = self.launch.iter().find(|f| f.name == name) {
                let el = (f.build)();
                return Some(ElementFacts {
                    role: "element",
                    experimental: f.experimental,
                    metadata: el.metadata(),
                    output_caps: None,
                    templates: Some(f.templates.as_slice()),
                    link_degree: None,
                    properties: el.properties(),
                });
            }
            if let Some(m) = self.muxers.iter().find(|m| m.name == name) {
                // A one-input instance: the real input count is derived from link
                // degree at parse, not needed here.
                let mux = (m.build)(1);
                return Some(ElementFacts {
                    role: "muxer (fan-in)",
                    experimental: false,
                    metadata: mux.metadata(),
                    output_caps: mux.output_caps().ok().map(|caps| caps.to_gst_string()),
                    templates: None,
                    link_degree: Some("Inputs: derived from link degree"),
                    properties: mux.properties(),
                });
            }
            if let Some(d) = self.demuxes.iter().find(|d| d.name == name) {
                let demux = (d.build)(DEMUX_INSPECT_PORTS);
                return Some(ElementFacts {
                    role: "demuxer (fan-out)",
                    experimental: false,
                    metadata: demux.metadata(),
                    output_caps: None,
                    templates: None,
                    link_degree: Some("Outputs: derived from link degree"),
                    properties: demux.properties(),
                });
            }
            if let Some(s) = self.fanout_srcs.iter().find(|s| s.name == name) {
                let source = (s.build)(1);
                return Some(ElementFacts {
                    role: "source (fan-out)",
                    experimental: false,
                    metadata: s.metadata,
                    output_caps: None,
                    templates: None,
                    link_degree: Some("Outputs: multiple source pads"),
                    properties: source.properties(),
                });
            }
            (name == URI_DECODE_BIN && self.has_uri_decode_bin()).then(|| ElementFacts {
                role: "source (bin)",
                experimental: false,
                metadata: ElementMetadata::new(
                    "URI decode bin",
                    "Generic/Bin/Decoder",
                    "Opens a URI and selects demuxers and decoders for its streams",
                    "",
                ),
                output_caps: None,
                templates: None,
                link_degree: Some("Outputs: determined by the URI and linked pads"),
                properties: URI_DECODE_BIN_PROPERTIES,
            })
        }

        /// A `gst-inspect`-style dump for the named element: its role, its
        /// settable properties, and (for a transform / sink) its pad templates.
        /// An alias dumps the element it resolves to here, under a line naming
        /// it. `None` if the name is not registered.
        pub fn inspect(&self, name: &str) -> Option<String> {
            use crate::property::format_metadata;
            use core::fmt::Write;
            let Some(facts) = self.element_facts(name) else {
                let resolved = self.resolve_alias(name);
                if resolved == name {
                    return None;
                }
                let mut out = format!("{name} is an alias, here for {resolved}");
                let fallthrough = self.alias_fallthrough(name, resolved);
                if !fallthrough.is_empty() {
                    let _ = write!(out, " ({fallthrough})");
                }
                let _ = write!(out, "\n\n{}", self.inspect(resolved)?);
                return Some(out);
            };
            let mut out = format_metadata(name, &facts.metadata);
            let _ = writeln!(out, "  Role           {}", facts.role);
            if facts.experimental {
                let _ = writeln!(out, "  Stability      experimental");
            }
            if let Some(caps) = &facts.output_caps {
                let _ = writeln!(out, "\nOutput caps:\n{}", indented(caps));
            }
            if let Some(templates) = facts.templates {
                let _ = write!(out, "\nPad Templates:\n{}", format_templates(templates));
            }
            if let Some(line) = facts.link_degree {
                let _ = writeln!(out, "\n{line}");
            }
            let _ = write!(
                out,
                "\nElement Properties:\n{}",
                format_specs(facts.properties)
            );
            Some(out)
        }

        /// Structured introspection: the same facts [`inspect`](Self::inspect)
        /// dumps as text, returned as an [`ElementDoc`] for tooling to render
        /// (e.g. the searchable element reference the docs site is generated from).
        /// `None` if the name is not registered.
        pub fn describe(&self, name: &str) -> Option<ElementDoc> {
            let facts = self.element_facts(name)?;
            let m = facts.metadata;
            Some(ElementDoc {
                name: name.to_string(),
                long_name: m.long_name.to_string(),
                classification: m.classification.to_string(),
                description: m.description.to_string(),
                author: m.author.to_string(),
                role: facts.role.to_string(),
                experimental: facts.experimental,
                caps: facts.output_caps,
                pads: facts.templates.map(pad_docs).unwrap_or_default(),
                properties: property_docs(facts.properties),
            })
        }

        /// Every registered element as an [`ElementDoc`], in the same order as
        /// [`element_names`](Self::element_names) (sources, transforms / sinks,
        /// then muxer-only, demux-only and fan-out source names). The
        /// structured catalog behind `g2g-docgen`.
        pub fn describe_all(&self) -> Vec<ElementDoc> {
            self.element_names()
                .into_iter()
                .filter_map(|n| self.describe(n))
                .collect()
        }

        /// The descriptors of every registered factory, in registration order,
        /// indexed identically to the [`find_chain`] result.
        fn descs(&self) -> Vec<ElementDesc> {
            self.factories.iter().map(|f| f.desc.clone()).collect()
        }

        /// The descriptors the search may pick from with `avoided` factories left
        /// out, plus each one's index into [`descs`](Self::descs) (a chain link
        /// names a factory by that index, which leaving entries out would shift).
        fn descs_avoiding(&self, avoided: &[&str]) -> (Vec<ElementDesc>, Vec<usize>) {
            self.factories
                .iter()
                .enumerate()
                .filter(|(_, f)| !avoided.contains(&f.desc.name))
                .map(|(i, f)| (f.desc.clone(), i))
                .unzip()
        }

        pub fn override_rank(&mut self, name: &str, rank: RankOverride) -> bool {
            let Some(name) = self
                .factories
                .iter()
                .map(|f| f.desc.name)
                .find(|registered| *registered == name)
            else {
                return false;
            };
            match rank {
                RankOverride::Excluded => self.factories.retain(|f| f.desc.name != name),
                RankOverride::Rank(rank) => self
                    .factories
                    .iter_mut()
                    .filter(|f| f.desc.name == name)
                    .for_each(|f| f.desc.capabilities.rank = rank),
            }
            self.rank_overridden.push(name);
            true
        }

        // GST_PLUGIN_FEATURE_RANK syntax, minus gst's named middle ranks
        pub fn apply_rank_spec(&mut self, spec: &str) -> Result<(), RankSpecError> {
            for entry in spec.split(',').map(str::trim).filter(|e| !e.is_empty()) {
                let malformed = || RankSpecError::Malformed(entry.to_string());
                let (name, rank) = entry.split_once(':').ok_or_else(malformed)?;
                let rank = match rank.trim().to_ascii_lowercase().as_str() {
                    RANK_SPEC_EXCLUDED => RankOverride::Excluded,
                    RANK_SPEC_MAX => RankOverride::MAX,
                    number => RankOverride::Rank(number.parse().map_err(|_| malformed())?),
                };
                let name = name.trim();
                if !self.override_rank(name, rank) {
                    return Err(RankSpecError::UnknownFactory(name.to_string()));
                }
            }
            Ok(())
        }

        pub fn rank_overridden(&self, name: &str) -> bool {
            self.rank_overridden.contains(&name)
        }

        /// The names of the shortest chain that avoids every factory in
        /// `avoided`: the retry after one of them turned out not to decode the
        /// stream, where the search would otherwise pick it again. An empty
        /// `avoided` is [`autoplug_names_preferring`](Self::autoplug_names_preferring).
        pub fn autoplug_names_avoiding(
            &self,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
            preferred: MemoryDomainKind,
            avoided: &[&str],
        ) -> Option<Vec<&'static str>> {
            let (descs, indices) = self.descs_avoiding(avoided);
            let chain = find_chain_with(
                &descs,
                input,
                target,
                max_depth,
                memory_only_context(preferred),
                &self.transfer_costs,
            )?;
            Some(
                chain
                    .into_iter()
                    .map(|link| self.factories[indices[link.index]].desc.name)
                    .collect(),
            )
        }

        /// [`autoplug_names_avoiding`](Self::autoplug_names_avoiding), instantiated.
        pub fn autoplug_avoiding(
            &self,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
            preferred: MemoryDomainKind,
            avoided: &[&str],
        ) -> Option<Vec<Box<dyn DynAsyncElement>>> {
            let (descs, indices) = self.descs_avoiding(avoided);
            let chain = find_chain_with(
                &descs,
                input,
                target,
                max_depth,
                memory_only_context(preferred),
                &self.transfer_costs,
            )?;
            let chain = chain
                .into_iter()
                .map(|link| ChainLink {
                    index: indices[link.index],
                    output: link.output,
                })
                .collect();
            self.instantiate(chain, &AutoplugParams::new()).ok()
        }

        /// The factory whose element the runner would name `instance` (its type's
        /// log category plus a number, e.g. `VulkanVideoDec0` -> `vulkanvideodec`).
        /// The bus names a failing element by instance; acting on it per factory,
        /// to auto-plug around the one that failed, needs the way back.
        ///
        /// Only a launch factory the auto-plug search can also choose is a
        /// candidate. Each is default-constructed to be asked its category, which
        /// costs an allocation and opens nothing (a decoder reaches its device at
        /// `configure_pipeline`). `None` if no such factory matches.
        pub fn factory_of_instance(&self, instance: &str) -> Option<&'static str> {
            let category = instance.trim_end_matches(|c: char| c.is_ascii_digit());
            if category.is_empty() {
                return None;
            }
            // `FpsDisplaySink::new` probes for a display and logs a warning when there is none
            self.launch
                .iter()
                .filter(|f| self.factories.iter().any(|a| a.desc.name == f.name))
                .find(|f| (f.build)().log_category() == category)
                .map(|f| f.name)
        }

        /// The names of the shortest chain converting `input` into caps
        /// satisfying `target`, without instantiating anything. `Some(vec![])`
        /// if `input` already satisfies `target`; `None` if no chain exists
        /// within `max_depth`.
        pub fn autoplug_names(
            &self,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
        ) -> Option<Vec<&'static str>> {
            let descs = self.descs();
            let chain = find_chain_with(
                &descs,
                input,
                target,
                max_depth,
                memory_only_context(MemoryDomainKind::System),
                &self.transfer_costs,
            )?;
            Some(
                chain
                    .into_iter()
                    .map(|link| self.factories[link.index].desc.name)
                    .collect(),
            )
        }

        /// Find the shortest chain converting `input` into caps satisfying
        /// `target` and instantiate it: an ordered list of boxed elements
        /// (upstream first), each configured to produce the caps the search
        /// chose for it, ready to splice onto [`run_graph`] as transforms.
        /// `Some(vec![])` if no elements are needed; `None` if no chain exists.
        ///
        /// [`run_graph`]: crate::runtime::run_graph
        pub fn autoplug(
            &self,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
        ) -> Option<Vec<Box<dyn DynAsyncElement>>> {
            let descs = self.descs();
            let chain = find_chain_with(
                &descs,
                input,
                target,
                max_depth,
                memory_only_context(MemoryDomainKind::System),
                &self.transfer_costs,
            )?;
            self.instantiate(chain, &AutoplugParams::new()).ok()
        }

        pub fn converters(self: Arc<Self>) -> ConverterFactory<'static> {
            Arc::new(move |produced: &Caps, accepted: &CapsSet| {
                self.autoplug(
                    produced,
                    &|caps| accepted.accepts(caps),
                    CONVERTER_MAX_DEPTH,
                )
            })
        }

        /// Build every element of a found chain, each configured to produce the
        /// caps the search chose for it, then apply the [`AutoplugParams`]
        /// assignments addressed to its factory. With no assignments this cannot
        /// fail, which is why the [`Option`]-returning entry points can drop the
        /// error.
        fn instantiate(
            &self,
            chain: Vec<ChainLink>,
            params: &AutoplugParams,
        ) -> Result<Vec<Box<dyn DynAsyncElement>>, AutoplugError> {
            chain
                .into_iter()
                .map(|link| {
                    let factory = &self.factories[link.index];
                    let mut element = factory.build(&link.output);
                    params.apply(factory.desc.name, element.as_mut())?;
                    Ok(element)
                })
                .collect()
        }

        /// `decodebin`-equivalent: auto-plug a decode chain and splice it into
        /// `graph` as a run of transforms between an existing output pad `from`
        /// (which produces `input` caps) and an existing input pad `to`. Returns
        /// the inserted transform node ids in chain order.
        ///
        /// This is the "returns a sub-graph onto `run_graph`" payoff: the caller
        /// builds its source and sink, names the input caps and the target shape
        /// ([`is_raw_video`] for playback), and the registry fills the middle. An
        /// empty chain (input already satisfies `target`) links `from` straight
        /// to `to`.
        ///
        /// The memory-domain preference comes from the graph itself: the
        /// element behind `to` declares what memory it accepts
        /// ([`input_domains`](crate::AsyncElement::input_domains)), so a
        /// Cuda-only consumer gets the `Cuda`-producing decoder without the
        /// caller naming a domain (see
        /// [`derived_memory_preference`](Self::derived_memory_preference)).
        /// [`decodebin_preferring`](Self::decodebin_preferring) overrides it.
        pub fn decodebin(
            &self,
            graph: &mut Graph<GraphNode>,
            from: impl Into<PadId>,
            to: impl Into<PadId>,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
        ) -> Result<Vec<NodeId>, DecodebinError> {
            let to: PadId = to.into();
            let preferred = Self::derived_memory_preference(graph, to);
            let mut elements = self
                .autoplug_preferring(input, target, max_depth, preferred)
                .ok_or(DecodebinError::NoChain)?;
            let _ = self.maybe_prepend_parser(input, &mut elements);
            let from: PadId = from.into();
            if StreamType::of(input) == StreamType::Audio && keeps_target_latency(graph, from) {
                let stretcher = self
                    .audio_stretcher()
                    .map_err(|_| DecodebinError::NoChain)?;
                elements.push(stretcher);
            }
            Self::splice_chain(graph, from, to, elements)
        }

        // plays the decoded sound at the rate of its segment
        pub(crate) fn audio_stretcher(&self) -> Result<Box<dyn DynAsyncElement>, ParseError> {
            self.make_element(AUDIO_STRETCHER)
                .ok_or_else(|| ParseError::UnknownElement(AUDIO_STRETCHER.to_string()))
        }

        // a port whose pictures carry a crop rectangle gets a bare `videocrop` after its decoder
        pub fn decodebin_port(
            &self,
            graph: &mut Graph<GraphNode>,
            from: impl Into<PadId>,
            to: impl Into<PadId>,
            port: &UriFanoutPort,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
        ) -> Result<Vec<NodeId>, DecodebinError> {
            let to = self.crop_ahead_of(graph, to.into(), port)?;
            self.decodebin(graph, from, to, &port.caps, target, max_depth)
        }

        // the pad the decoder of `port` links to
        fn crop_ahead_of(
            &self,
            graph: &mut Graph<GraphNode>,
            to: PadId,
            port: &UriFanoutPort,
        ) -> Result<PadId, DecodebinError> {
            if !port.has_clean_aperture {
                return Ok(to);
            }
            // without the crop element no chain reaches the cropped picture
            let crop = self
                .clean_aperture_crop()
                .map_err(|_| DecodebinError::NoChain)?;
            let crop = graph.add_transform(GraphNodeRef::Element(crop));
            graph.link(crop, to)?;
            Ok(crop.into())
        }

        // `decodebin_port` for a port whose stream changes its codec from one playlist item to the next
        pub(crate) fn decode_items(
            &self,
            graph: &mut Graph<GraphNode>,
            from: PadId,
            to: PadId,
            port: &UriFanoutPort,
        ) -> Result<(), DecodebinError> {
            let to = self.crop_ahead_of(graph, to, port)?;
            let preferred = Self::derived_memory_preference(graph, to);
            let decoder = ItemDecoder::new(Arc::new(self.clone()), &port.caps, preferred)
                .map_err(|_| DecodebinError::NoChain)?;
            let decoder = graph.add_transform(GraphNodeRef::element(decoder));
            graph.link(from, decoder)?;
            graph.link(decoder, to)?;
            Ok(())
        }

        // with no inset set, `videocrop` cuts each picture to the crop rectangle its frame carries
        pub(crate) fn clean_aperture_crop(&self) -> Result<Box<dyn DynAsyncElement>, ParseError> {
            self.make_element(CLEAN_APERTURE_CROP)
                .ok_or_else(|| ParseError::UnknownElement(CLEAN_APERTURE_CROP.to_string()))
        }

        pub(crate) fn tile_grid_assembler(&self) -> Result<Box<dyn DynAsyncElement>, ParseError> {
            self.make_element(TILE_GRID_ASSEMBLER)
                .ok_or_else(|| ParseError::UnknownElement(TILE_GRID_ASSEMBLER.to_string()))
        }

        /// The memory domain the decode chain's consumer wants, read off the
        /// element behind the `to` pad: the most-preferred domain of its declared
        /// [`input_domains`](crate::AsyncElement::input_domains) (GPU-resident
        /// before `System`, per `DomainSet`). An element that declares no
        /// requirement ([`DomainSet::ALL`], the default) or a pad with no element
        /// behind it (a tee) derives `System`, the plain selection, so an ordinary
        /// graph is unaffected.
        ///
        /// The walk continues past an element only when it declares
        /// [`output_domain_follows_input`](crate::AsyncElement::output_domain_follows_input),
        /// as the allocation cascade does: a default `ALL` means "declares no
        /// requirement", not "passes any domain through", and most CPU elements
        /// never declare, so walking past them would hand a GPU frame to an
        /// element that can only read host bytes.
        pub fn derived_memory_preference(graph: &Graph<GraphNode>, to: PadId) -> MemoryDomainKind {
            let mut accepted = DomainSet::ALL;
            let mut consumer = to.node;
            while let Some(node) = graph.element(consumer) {
                accepted = accepted.intersect(node.input_domains());
                let GraphNodeRef::Element(element) = node else {
                    break;
                };
                let mut outputs = graph
                    .edges()
                    .iter()
                    .filter(|edge| edge.src.node == consumer);
                let (Some(only_output), None) = (outputs.next(), outputs.next()) else {
                    break;
                };
                if !element.output_domain_follows_input() {
                    break;
                }
                consumer = only_output.dst.node;
            }
            memory_preference(accepted)
        }

        /// The memory domain the element registered under `name` wants its frames
        /// in, the same rule as
        /// [`derived_memory_preference`](Self::derived_memory_preference) but
        /// reached by launch name rather than through a built graph: the
        /// text parser expands a `decodebin` before any element exists, so its
        /// consumer is still just a name. An unregistered name derives `System`.
        ///
        /// The name is default-constructed to be asked, since `input_domains` is a
        /// per-instance method and every implementation of it is constant per
        /// element type; a factory-level copy of the same fact could drift from it.
        /// A launch factory's constructor takes no arguments and opens nothing (a
        /// sink reaches its device in `configure_pipeline`), so the throwaway
        /// instance costs an allocation.
        pub fn declared_memory_preference(&self, name: &str) -> MemoryDomainKind {
            self.make_element(name)
                .map(|element| memory_preference(element.input_domains()))
                .unwrap_or(MemoryDomainKind::System)
        }

        /// [`decodebin`](Self::decodebin) with per-element property assignments
        /// (see [`AutoplugParams`]): each element the search selects, plus the
        /// injected parser, gets the assignments addressed to its factory name
        /// applied before it is spliced into the graph. The consumer's memory
        /// domain is derived the same way as in [`decodebin`](Self::decodebin).
        #[allow(clippy::too_many_arguments)]
        pub fn decodebin_with_params(
            &self,
            graph: &mut Graph<GraphNode>,
            from: impl Into<PadId>,
            to: impl Into<PadId>,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
            params: &AutoplugParams,
        ) -> Result<Vec<NodeId>, AutoplugError> {
            let to: PadId = to.into();
            let mut elements = self.autoplug_with_params(
                input,
                target,
                max_depth,
                memory_only_context(Self::derived_memory_preference(graph, to)),
                params,
            )?;
            if let Some(parser) = self.maybe_prepend_parser(input, &mut elements) {
                params.apply(parser, elements[0].as_mut())?;
            }
            Ok(Self::splice_chain(graph, from, to, elements)?)
        }

        /// Insert `elements` as a run of transforms between output pad `from` and
        /// input pad `to`, returning the inserted node ids in chain order. The
        /// shared splice for [`decodebin`](Self::decodebin) and
        /// [`decodebin_preferring`](Self::decodebin_preferring).
        fn splice_chain(
            graph: &mut Graph<GraphNode>,
            from: impl Into<PadId>,
            to: impl Into<PadId>,
            elements: Vec<Box<dyn DynAsyncElement>>,
        ) -> Result<Vec<NodeId>, DecodebinError> {
            let mut prev: PadId = from.into();
            let to: PadId = to.into();
            let mut inserted = Vec::with_capacity(elements.len());
            for boxed in elements {
                let node = graph.add_transform(GraphNodeRef::Element(boxed));
                graph.link(prev, node)?;
                inserted.push(node);
                prev = node.into();
            }
            graph.link(prev, to)?;
            Ok(inserted)
        }

        /// Domain-aware [`autoplug_names`](Self::autoplug_names): bias ties toward a
        /// chain whose terminal element emits the `preferred` memory feature (see
        /// [`ElementDesc::output_memory`]). `MemoryDomainKind::System` reproduces
        /// the default selection; `Cuda` prefers e.g. `NvDec` over a CPU decoder.
        pub fn autoplug_names_preferring(
            &self,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
            preferred: MemoryDomainKind,
        ) -> Option<Vec<&'static str>> {
            let descs = self.descs();
            let chain = find_chain_with(
                &descs,
                input,
                target,
                max_depth,
                memory_only_context(preferred),
                &self.transfer_costs,
            )?;
            Some(
                chain
                    .into_iter()
                    .map(|link| self.factories[link.index].desc.name)
                    .collect(),
            )
        }

        pub fn raw_video_target_for_sink(
            &self,
            input: &Caps,
            sink: &str,
            max_depth: usize,
        ) -> Option<CapsTarget> {
            let sink = self.make_element(sink)?;
            let sink_takes_raw_video: CapsTarget = Box::new(move |caps| {
                // display sinks pass any caps through intercept_caps and list their formats only in the constraint
                let declared = match sink.caps_constraint_as_sink() {
                    crate::CapsConstraint::Accepts(accepted) => accepted.accepts(caps),
                    _ => true,
                };
                is_raw_video(caps) && declared && sink.intercept_caps(caps).is_ok()
            });
            self.autoplug_names_preferring(
                input,
                &*sink_takes_raw_video,
                max_depth,
                MemoryDomainKind::System,
            )?;
            Some(sink_takes_raw_video)
        }

        /// Domain-aware [`autoplug`](Self::autoplug): instantiate the chain the
        /// domain-aware search picks (see
        /// [`autoplug_names_preferring`](Self::autoplug_names_preferring)).
        pub fn autoplug_preferring(
            &self,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
            preferred: MemoryDomainKind,
        ) -> Option<Vec<Box<dyn DynAsyncElement>>> {
            let descs = self.descs();
            let chain = find_chain_with(
                &descs,
                input,
                target,
                max_depth,
                memory_only_context(preferred),
                &self.transfer_costs,
            )?;
            self.instantiate(chain, &AutoplugParams::new()).ok()
        }

        /// Capability-aware [`autoplug_names`](Self::autoplug_names): score
        /// candidates against `ctx` ([`SelectionContext`]) to choose among
        /// elements satisfying the same caps (memory domain, hardware, then a rank
        /// tiebreaker). The generalization of
        /// [`autoplug_names_preferring`](Self::autoplug_names_preferring) (which is
        /// the memory-only case); a default `ctx` is the plain selection.
        pub fn autoplug_names_with(
            &self,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
            ctx: SelectionContext,
        ) -> Option<Vec<&'static str>> {
            let descs = self.descs();
            let chain =
                find_chain_with(&descs, input, target, max_depth, ctx, &self.transfer_costs)?;
            Some(
                chain
                    .into_iter()
                    .map(|link| self.factories[link.index].desc.name)
                    .collect(),
            )
        }

        /// Capability-aware [`autoplug`](Self::autoplug): instantiate the chain the
        /// capability-scored search ([`autoplug_names_with`](Self::autoplug_names_with))
        /// picks.
        pub fn autoplug_with(
            &self,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
            ctx: SelectionContext,
        ) -> Option<Vec<Box<dyn DynAsyncElement>>> {
            let descs = self.descs();
            let chain =
                find_chain_with(&descs, input, target, max_depth, ctx, &self.transfer_costs)?;
            self.instantiate(chain, &AutoplugParams::new()).ok()
        }

        /// Capability-aware [`autoplug`](Self::autoplug) that also applies
        /// `params` to each element it builds (see [`AutoplugParams`]). The
        /// instantiation half of [`decodebin_with_params`](Self::decodebin_with_params).
        pub fn autoplug_with_params(
            &self,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
            ctx: SelectionContext,
            params: &AutoplugParams,
        ) -> Result<Vec<Box<dyn DynAsyncElement>>, AutoplugError> {
            let descs = self.descs();
            let chain =
                find_chain_with(&descs, input, target, max_depth, ctx, &self.transfer_costs)
                    .ok_or(AutoplugError::NoChain)?;
            self.instantiate(chain, params)
        }

        /// Domain-aware [`decodebin`](Self::decodebin): splice in the chain the
        /// domain-aware search picks, biased toward `preferred` memory (e.g. `Cuda`
        /// to prefer `NvDec` when the downstream consumer is GPU-resident).
        ///
        /// `preferred` wins over what `decodebin` would derive from the consumer's
        /// declared input domains, so this is the caller's override (ask for
        /// `System` and a Cuda-accepting consumer still gets the CPU decoder, with
        /// the converter auto-plug uploading on the edge).
        #[allow(clippy::too_many_arguments)]
        pub fn decodebin_preferring(
            &self,
            graph: &mut Graph<GraphNode>,
            from: impl Into<PadId>,
            to: impl Into<PadId>,
            input: &Caps,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
            preferred: MemoryDomainKind,
        ) -> Result<Vec<NodeId>, DecodebinError> {
            let mut elements = self
                .autoplug_preferring(input, target, max_depth, preferred)
                .ok_or(DecodebinError::NoChain)?;
            let _ = self.maybe_prepend_parser(input, &mut elements);
            Self::splice_chain(graph, from, to, elements)
        }

        /// `playbin`-equivalent: assemble a complete runnable graph from a
        /// registered source name and a sink, auto-plugging the decode chain in
        /// between. Looks up the source factory, takes its declared output caps
        /// as the `decodebin` input, and returns `source -> chain -> sink` ready
        /// for [`run_graph`](crate::runtime::run_graph). This is the "just play
        /// this" entry point, minus the URI-scheme front door (the caller still
        /// names the source rather than passing a `uri=`).
        pub fn build_playbin<Sk: AsyncElement + 'static>(
            &self,
            source_name: &str,
            sink: Sk,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
        ) -> Result<Graph<GraphNode>, PlaybinError> {
            let source = self
                .sources
                .iter()
                .find(|s| s.name == source_name)
                .ok_or(PlaybinError::UnknownSource)?;
            let mut graph: Graph<GraphNode> = Graph::new();
            let src = graph.add_source(GraphNodeRef::Source((source.build)()));
            let snk = graph.add_sink(GraphNodeRef::element(sink));
            self.decodebin(&mut graph, src, snk, source.output(), target, max_depth)?;
            Ok(graph)
        }

        /// [`build_playbin`](Self::build_playbin) with per-element property
        /// assignments for the auto-plugged chain (see [`AutoplugParams`]).
        pub fn build_playbin_with_params<Sk: AsyncElement + 'static>(
            &self,
            source_name: &str,
            sink: Sk,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
            params: &AutoplugParams,
        ) -> Result<Graph<GraphNode>, AutoplugError> {
            let source = self
                .sources
                .iter()
                .find(|s| s.name == source_name)
                .ok_or(AutoplugError::UnknownSource)?;
            let mut graph: Graph<GraphNode> = Graph::new();
            let src = graph.add_source(GraphNodeRef::Source((source.build)()));
            let snk = graph.add_sink(GraphNodeRef::element(sink));
            self.decodebin_with_params(
                &mut graph,
                src,
                snk,
                source.output(),
                target,
                max_depth,
                params,
            )?;
            Ok(graph)
        }

        /// `uridecodebin`-equivalent: the URI-scheme front door to
        /// [`build_playbin`](Self::build_playbin). Parses `uri`, dispatches to
        /// the registered [`UriSourceFactory`] for its scheme to construct the
        /// source from the URI, then auto-plugs `source -> chain -> sink` down
        /// to `target`, returning a graph ready for
        /// [`run_graph`](crate::runtime::run_graph).
        ///
        /// `target` is a shape predicate (commonly [`is_raw_video`] for
        /// playback); the source's runtime caps are resolved at negotiation, so
        /// the handler's declared output caps only need to name the *media type*
        /// the right decoder is plugged for.
        /// Dispatch a URI to its registered scheme handler, constructing the
        /// source from the URI and returning it with the caps it produces (the
        /// decode-chain input). The lower half of
        /// [`build_uridecodebin`](Self::build_uridecodebin), exposed so the
        /// `uridecodebin` / `playbin` text-parser nodes can splice the source into
        /// a larger graph instead of getting a complete one.
        pub fn build_uri_source(&self, uri: &str) -> Result<UriSource, UriError> {
            let parsed = Uri::parse(uri).ok_or(UriError::Malformed)?;
            let handler = self
                .uris
                .iter()
                .find(|h| h.scheme == parsed.scheme)
                .ok_or(UriError::UnknownScheme)?;
            (handler.build)(&parsed)
        }

        /// A closure that builds a fresh source for `uri` on every call, the way
        /// [`build_uri_source`](Self::build_uri_source) does once, so a restart
        /// wrapper can replace a dead source without holding the registry. Fails
        /// now for a malformed URI or an unregistered scheme; a handler's own
        /// per-build failure surfaces from each call.
        pub fn uri_source_rebuilder(&self, uri: &str) -> Result<UriRebuild, UriError> {
            let parsed = Uri::parse(uri).ok_or(UriError::Malformed)?;
            let build = self
                .uris
                .iter()
                .find(|h| h.scheme == parsed.scheme)
                .map(|h| h.build)
                .ok_or(UriError::UnknownScheme)?;
            let uri = String::from(uri);
            Ok(Box::new(move || {
                let parsed = Uri::parse(&uri).ok_or(UriError::Malformed)?;
                build(&parsed).map(|built| (built.source, built.caps))
            }))
        }

        pub fn build_uridecodebin<Sk: AsyncElement + 'static>(
            &self,
            uri: &str,
            sink: Sk,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
        ) -> Result<Graph<GraphNode>, UriError> {
            self.build_source_decodebin(self.build_uri_source(uri)?, sink, target, max_depth)
        }

        /// Auto-plug `source -> chain -> sink` from an *already constructed*
        /// source and what it produces, the lower half of
        /// [`build_uridecodebin`](Self::build_uridecodebin) factored out so a
        /// caller that built (or wrapped) its own source can still get the decode
        /// chain auto-plugged. A gapless playlist source (`GaplessSrc`) uses this
        /// to splice its decode chain without the URI-handler step.
        pub fn build_source_decodebin<Sk: AsyncElement + 'static>(
            &self,
            source: UriSource,
            sink: Sk,
            target: &dyn Fn(&Caps) -> bool,
            max_depth: usize,
        ) -> Result<Graph<GraphNode>, UriError> {
            let primary = self
                .clear_source_streams(&source)
                .into_iter()
                .find(|stream| self.autoplug(&stream.caps, target, max_depth).is_some());
            let mut graph: Graph<GraphNode> = Graph::new();
            let src = graph.add_source(GraphNodeRef::Source(source.source));
            let snk = graph.add_sink(GraphNodeRef::element(sink));
            let (from, port) = match primary {
                Some(stream) => {
                    let demux = crate::runtime::build_element(self, stream.demux, &stream.props)
                        .map_err(|_| DecodebinError::NoChain)?;
                    let demux = graph.add_transform(GraphNodeRef::Element(demux));
                    graph.link(src, demux).map_err(DecodebinError::from)?;
                    let port = UriFanoutPort {
                        stream_type: StreamType::of(&stream.caps),
                        caps: stream.caps,
                        has_clean_aperture: stream.has_clean_aperture,
                    };
                    (PadId::from(demux), port)
                }
                None => {
                    let port = UriFanoutPort {
                        stream_type: StreamType::of(&source.caps),
                        caps: source.caps,
                        has_clean_aperture: source.has_clean_aperture,
                    };
                    (PadId::from(src), port)
                }
            };
            self.decodebin_port(&mut graph, from, snk, &port, target, max_depth)?;
            share_content_keys(&mut graph);
            Ok(graph)
        }

        /// `playbin`-equivalent: assemble a complete runnable graph that
        /// splits a container into its selected streams and decodes each to its own
        /// sink. Builds the source from `uri`, adds `demux` (a
        /// [`MultiOutputElement`], e.g. `MkvDemuxN`) as a fan-out node, and for each
        /// [`PlaybinPort`] (one per selected stream, in port order) auto-plugs a
        /// decode chain from that port's elementary caps to its sink. Returns
        /// `source -> demux -> {decode chain -> sink}` ready for
        /// [`run_graph`](crate::runtime::run_graph), the multi-stream counterpart of
        /// [`build_uridecodebin`](Self::build_uridecodebin).
        ///
        /// The app derives `ports` from the demux's announced
        /// [`StreamCollection`](crate::stream::StreamCollection) and its
        /// selection; `demux`'s port count must equal `ports.len()`. Each
        /// branch retypes from the demux's (byte-stream) input caps to its
        /// elementary stream via the per-port `CapsChanged` the demux emits, so a
        /// branch element must tolerate the startup broadcast and re-solve then (the
        /// demux-node contract); per-branch static negotiation against the port
        /// caps is a follow-up.
        pub fn build_playbin_graph<D: MultiOutputElement + 'static>(
            &self,
            uri: &str,
            demux: D,
            ports: Vec<PlaybinPort>,
            max_depth: usize,
        ) -> Result<Graph<GraphNode>, PlaybinGraphError> {
            if ports.is_empty() {
                return Err(PlaybinGraphError::NoPorts);
            }
            let source = self.build_uri_source(uri)?.source;
            self.build_playbin_graph_with_source(source, demux, ports, max_depth)
        }

        /// [`build_playbin_graph`](Self::build_playbin_graph) with per-element
        /// property assignments applied to every branch's auto-plugged chain (see
        /// [`AutoplugParams`]). The same assignments are offered to each branch, so
        /// a factory selected on two branches is configured identically.
        pub fn build_playbin_graph_with_params<D: MultiOutputElement + 'static>(
            &self,
            uri: &str,
            demux: D,
            ports: Vec<PlaybinPort>,
            max_depth: usize,
            params: &AutoplugParams,
        ) -> Result<Graph<GraphNode>, AutoplugError> {
            if ports.is_empty() {
                return Err(AutoplugError::NoPorts);
            }
            let source = self.build_uri_source(uri)?.source;
            let mut graph: Graph<GraphNode> = Graph::new();
            let src = graph.add_source(GraphNodeRef::Source(source));
            let outputs = ports.len() as u8;
            let demux = graph.add_demux(GraphNode::demux(demux), outputs);
            graph.link(src, demux.input())?;
            for (i, port) in ports.into_iter().enumerate() {
                let snk = graph.add_sink(GraphNodeRef::Element(port.sink));
                self.decodebin_with_params(
                    &mut graph,
                    demux.out(i as u8),
                    snk,
                    &port.input_caps,
                    &*port.target,
                    max_depth,
                    params,
                )?;
            }
            Ok(graph)
        }

        /// Like [`build_playbin_graph`](Self::build_playbin_graph) but with a
        /// pre-built byte source instead of one derived from the URI's scheme
        /// handler. The `playbin uri=` auto-fan-out hook uses this: having
        /// probed the file to choose the demuxer, it already knows the container,
        /// so it supplies the matching raw-byte source directly rather than the
        /// URI handler's source (which, for `file://`, may self-demux a *different*
        /// container, e.g. MP4). `source` must emit the byte stream `demux`
        /// expects.
        pub fn build_playbin_graph_with_source<D: MultiOutputElement + 'static>(
            &self,
            source: Box<dyn DynSourceLoop>,
            demux: D,
            ports: Vec<PlaybinPort>,
            max_depth: usize,
        ) -> Result<Graph<GraphNode>, PlaybinGraphError> {
            if ports.is_empty() {
                return Err(PlaybinGraphError::NoPorts);
            }
            let mut graph: Graph<GraphNode> = Graph::new();
            let src = graph.add_source(GraphNodeRef::Source(source));
            let outputs = ports.len() as u8;
            let demux = graph.add_demux(GraphNode::demux(demux), outputs);
            graph.link(src, demux.input())?;
            for (i, port) in ports.into_iter().enumerate() {
                let snk = graph.add_sink(GraphNodeRef::Element(port.sink));
                self.decodebin(
                    &mut graph,
                    demux.out(i as u8),
                    snk,
                    &port.input_caps,
                    &*port.target,
                    max_depth,
                )?;
            }
            Ok(graph)
        }
    }
}

#[cfg(feature = "std")]
pub use factory::{
    declared_source_caps, AutoplugError, AutoplugParams, CapsTarget, ContainerStreams,
    DecodebinError, DecodebinSelectHook, DemuxCapsSelectHook, DemuxFactory, DemuxSelectHook,
    DemuxStreamHook, DomainConverterHook, ElementDoc, ElementFactory, FallbacksrcSourceFactory,
    FanoutRebuild, FanoutSrcFactory, LaunchFactory, ManifestSource, ManifestStreamsHook,
    MuxerFactory, PlaybinError, PlaybinGraphError, PlaybinHook, PlaybinPort, PlaybinSinks,
    PrimaryStream, PrimaryStreamHook, PropertyDoc, RankOverride, RankSpecError, Registry,
    RestartFanoutSourceHook, RestartPolicy, RestartSourceHook, SourceFactory, SpliceInfoShift, Uri,
    UriError, UriFanout, UriFanoutHead, UriFanoutHook, UriFanoutPort, UriPlaylistHook, UriRebuild,
    UriSource, UriSourceFactory, UriStage, KEEP_TARGET_LATENCY,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caps::{Dim, Rate, RawVideoFormat, VideoCodec};

    fn h264(width: Dim) -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width,
            height: Dim::Any,
            framerate: Rate::Any,
            colorimetry: crate::Colorimetry::UNKNOWN,
            pixel_aspect: crate::PixelAspect::Any,
            alignment: crate::BitstreamAlignment::Unspecified,
        }
    }

    fn raw(format: RawVideoFormat) -> Caps {
        Caps::RawVideo {
            format,
            width: Dim::Any,
            height: Dim::Any,
            framerate: Rate::Any,
            interlace: crate::Interlace::Any,
            colorimetry: crate::Colorimetry::UNKNOWN,
            pixel_aspect: crate::PixelAspect::Any,
        }
    }

    /// H.264 in, H.264 out (a parser: refines but never changes media type).
    fn parser() -> ElementDesc {
        ElementDesc::new(
            "h264parse",
            Vec::from([
                PadTemplate::sink(CapsSet::one(h264(Dim::Any))),
                PadTemplate::source(CapsSet::one(h264(Dim::Any))),
            ]),
        )
    }

    /// H.264 in, raw NV12 out (a decoder).
    fn decoder() -> ElementDesc {
        ElementDesc::new(
            "h264dec",
            Vec::from([
                PadTemplate::sink(CapsSet::one(h264(Dim::Any))),
                PadTemplate::source(CapsSet::one(raw(RawVideoFormat::Nv12))),
            ]),
        )
    }

    /// Raw NV12 in, raw RGBA out (a converter).
    fn convert() -> ElementDesc {
        ElementDesc::new(
            "videoconvert",
            Vec::from([
                PadTemplate::sink(CapsSet::one(raw(RawVideoFormat::Nv12))),
                PadTemplate::source(CapsSet::one(raw(RawVideoFormat::Rgba8))),
            ]),
        )
    }

    /// A second H.264 -> NV12 decoder tagged as a Cuda-producing hardware path
    /// (a native NVDEC analog), to exercise capability-based selection.
    fn gpu_decoder() -> ElementDesc {
        ElementDesc::new(
            "nvdec",
            Vec::from([
                PadTemplate::sink(CapsSet::one(h264(Dim::Any))),
                PadTemplate::source(CapsSet::one(raw(RawVideoFormat::Nv12))),
            ]),
        )
        .with_output_memory(MemoryDomainKind::Cuda)
        .with_acceleration(Acceleration::Hardware)
    }

    /// Just the descriptor indices of a found chain, for terse assertions.
    fn indices(chain: &[ChainLink]) -> Vec<usize> {
        chain.iter().map(|l| l.index).collect()
    }

    #[test]
    fn capability_score_ranks_domain_then_hardware_then_rank() {
        let sys = CapabilityDescriptor::default();
        let cuda = CapabilityDescriptor {
            output_memory: MemoryDomainKind::Cuda,
            ..Default::default()
        };
        let ctx_cuda = SelectionContext {
            preferred_memory: MemoryDomainKind::Cuda,
            prefer_hardware: false,
        };
        assert!(
            cuda.score(&ctx_cuda) > sys.score(&ctx_cuda),
            "a memory-domain match dominates"
        );

        let hw = CapabilityDescriptor {
            acceleration: Acceleration::Hardware,
            ..Default::default()
        };
        let ctx_hw = SelectionContext {
            preferred_memory: MemoryDomainKind::System,
            prefer_hardware: true,
        };
        assert!(
            hw.score(&ctx_hw) > sys.score(&ctx_hw),
            "a hardware preference favors hardware"
        );

        let ranked = CapabilityDescriptor {
            rank: 5,
            ..Default::default()
        };
        let plain = SelectionContext::default();
        assert!(
            ranked.score(&plain) > sys.score(&plain),
            "rank breaks an otherwise-equal tie"
        );
    }

    #[test]
    fn default_context_keeps_registration_order() {
        // CPU decoder first, GPU second: a plain search picks the CPU decoder, so
        // a default pipeline's selection is unchanged by the capability machinery.
        let descs = [decoder(), gpu_decoder()];
        let chain = find_chain_with(
            &descs,
            &h264(Dim::Any),
            &is_raw_video,
            4,
            SelectionContext::default(),
            &[],
        )
        .expect("a decoder reaches raw");
        assert_eq!(
            indices(&chain),
            Vec::from([0usize]),
            "default = registration order (CPU first)"
        );
    }

    #[test]
    fn cuda_preference_selects_the_gpu_decoder() {
        // The same two decoders; a Cuda preference flips the choice to the GPU
        // decoder even though it is registered second (avoids a download).
        let descs = [decoder(), gpu_decoder()];
        let ctx = SelectionContext {
            preferred_memory: MemoryDomainKind::Cuda,
            prefer_hardware: false,
        };
        let chain = find_chain_with(&descs, &h264(Dim::Any), &is_raw_video, 4, ctx, &[])
            .expect("reaches raw");
        assert_eq!(
            indices(&chain),
            Vec::from([1usize]),
            "Cuda preference picks the GPU decoder"
        );
    }

    #[test]
    fn input_check_refusal_falls_back_to_the_next_decoder() {
        const SMALLEST_ACCEPTED_WIDTH: u32 = 128;
        fn accepts_wide_enough(input: &Caps) -> bool {
            !matches!(
                input,
                Caps::CompressedVideo { width: Dim::Fixed(width), .. }
                    if *width < SMALLEST_ACCEPTED_WIDTH
            )
        }
        let mut checked_gpu_decoder = gpu_decoder();
        checked_gpu_decoder.accepts_input = Some(accepts_wide_enough);
        let descs = [decoder(), checked_gpu_decoder];
        let ctx = SelectionContext {
            preferred_memory: MemoryDomainKind::Cuda,
            prefer_hardware: false,
        };
        let decoder_for = |width: u32| {
            let chain =
                find_chain_with(&descs, &h264(Dim::Fixed(width)), &is_raw_video, 4, ctx, &[])
                    .expect("reaches raw");
            indices(&chain)
        };
        assert_eq!(decoder_for(SMALLEST_ACCEPTED_WIDTH), Vec::from([1usize]));
        assert_eq!(
            decoder_for(SMALLEST_ACCEPTED_WIDTH - 1),
            Vec::from([0usize])
        );
    }

    #[test]
    fn rank_breaks_ties_among_equal_candidates() {
        // Two equivalent CPU decoders; the higher-ranked one wins regardless of
        // registration order (the explicit-override tiebreaker).
        let descs = [decoder(), decoder().with_rank(10)];
        let chain = find_chain_with(
            &descs,
            &h264(Dim::Any),
            &is_raw_video,
            4,
            SelectionContext::default(),
            &[],
        )
        .expect("reaches raw");
        assert_eq!(
            indices(&chain),
            Vec::from([1usize]),
            "higher rank wins the tie"
        );
    }

    const SOFTWARE_DECODE: FrameCost = FrameCost {
        fixed_us: 0,
        per_megapixel_us: 600,
    };
    const HARDWARE_DECODE: FrameCost = FrameCost {
        fixed_us: 2800,
        per_megapixel_us: 0,
    };
    const DOWNLOAD: DomainTransferCost = DomainTransferCost {
        from: MemoryDomainKind::Cuda,
        to: MemoryDomainKind::System,
        per_megabyte_us: 170,
    };
    const UHD: (u32, u32) = (3840, 2160);
    const FULL_HD: (u32, u32) = (1920, 1080);

    fn sized_h264((width, height): (u32, u32)) -> Caps {
        Caps::CompressedVideo {
            codec: VideoCodec::H264,
            width: Dim::Fixed(width),
            height: Dim::Fixed(height),
            framerate: Rate::Any,
            colorimetry: crate::Colorimetry::UNKNOWN,
            pixel_aspect: crate::PixelAspect::Any,
            alignment: crate::BitstreamAlignment::Unspecified,
        }
    }

    fn priced_decoders() -> [ElementDesc; 2] {
        [
            decoder().with_cost(SOFTWARE_DECODE),
            gpu_decoder().with_cost(HARDWARE_DECODE),
        ]
    }

    fn cheapest_decoder(
        descs: &[ElementDesc],
        input: &Caps,
        preferred: MemoryDomainKind,
    ) -> &'static str {
        let chain = find_chain_with(
            descs,
            input,
            &is_raw_video,
            4,
            memory_only_context(preferred),
            &[DOWNLOAD],
        )
        .expect("a decoder reaches raw");
        assert_eq!(chain.len(), 1);
        descs[chain[0].index].name
    }

    #[test]
    fn a_large_picture_takes_the_hardware_decoder_and_its_download() {
        let descs = priced_decoders();
        let chosen = cheapest_decoder(&descs, &sized_h264(UHD), MemoryDomainKind::System);
        assert_eq!(chosen, "nvdec");
    }

    #[test]
    fn a_small_picture_keeps_the_software_decoder() {
        let descs = priced_decoders();
        let chosen = cheapest_decoder(&descs, &sized_h264(FULL_HD), MemoryDomainKind::System);
        assert_eq!(chosen, "h264dec");
    }

    #[test]
    fn an_unsized_input_keeps_registration_order() {
        let descs = priced_decoders();
        let chosen = cheapest_decoder(&descs, &h264(Dim::Any), MemoryDomainKind::System);
        assert_eq!(chosen, "h264dec");
    }

    #[test]
    fn a_max_pin_wins_over_cost() {
        let [software, hardware] = priced_decoders();
        let descs = [software.with_rank(PINNED_RANK), hardware];
        let chosen = cheapest_decoder(&descs, &sized_h264(UHD), MemoryDomainKind::System);
        assert_eq!(chosen, "h264dec");
    }

    #[test]
    fn unmeasured_decoders_keep_registration_order_at_any_size() {
        let descs = [decoder(), gpu_decoder()];
        let chosen = cheapest_decoder(&descs, &sized_h264(UHD), MemoryDomainKind::System);
        assert_eq!(chosen, "h264dec");
    }

    #[test]
    fn a_transfer_without_a_price_never_replaces_the_first_chain() {
        // nothing prices the upload a software decoder would need to reach a Cuda consumer
        let descs = priced_decoders();
        let chosen = cheapest_decoder(&descs, &sized_h264(FULL_HD), MemoryDomainKind::Cuda);
        assert_eq!(chosen, "nvdec");
    }

    #[test]
    fn finds_single_decoder_for_h264_to_raw() {
        let descs = [parser(), decoder()];
        let chain = find_chain(&descs, &h264(Dim::Fixed(1280)), &is_raw_video, 4)
            .expect("decoder bridges H.264 to raw");
        // Shortest path is the decoder alone (the parser is same-shape, so it
        // never shortens the route to raw), and it was chosen to emit NV12.
        assert_eq!(indices(&chain), Vec::from([1usize]));
        assert_eq!(chain[0].output, raw(RawVideoFormat::Nv12));
    }

    #[test]
    fn empty_chain_when_input_already_satisfies_target() {
        let descs = [decoder()];
        let chain =
            find_chain(&descs, &raw(RawVideoFormat::Nv12), &is_raw_video, 4).expect("already raw");
        assert!(
            chain.is_empty(),
            "no elements needed when input is already raw"
        );
    }

    #[test]
    fn finds_multi_element_chain_to_a_specific_format() {
        // Target a format only the converter produces, forcing decoder -> convert.
        let descs = [parser(), decoder(), convert()];
        let target = |c: &Caps| {
            matches!(
                c,
                Caps::RawVideo {
                    format: RawVideoFormat::Rgba8,
                    ..
                }
            )
        };
        let chain = find_chain(&descs, &h264(Dim::Any), &target, 4)
            .expect("decode then convert reaches RGBA");
        assert_eq!(
            indices(&chain),
            Vec::from([1usize, 2usize]),
            "decoder then converter"
        );
        // The converter hop carries the chosen output the builder needs: RGBA.
        assert_eq!(chain.last().unwrap().output, raw(RawVideoFormat::Rgba8));
    }

    #[test]
    fn no_chain_when_target_unreachable() {
        // Only a parser is registered: H.264 can never become raw.
        let descs = [parser()];
        assert!(
            find_chain(&descs, &h264(Dim::Any), &is_raw_video, 8).is_none(),
            "a parser alone cannot reach raw video"
        );
    }

    #[test]
    fn respects_max_depth() {
        // The decoder -> convert chain is length 2; a depth bound of 1 can't
        // reach the RGBA-only target.
        let descs = [decoder(), convert()];
        let target = |c: &Caps| {
            matches!(
                c,
                Caps::RawVideo {
                    format: RawVideoFormat::Rgba8,
                    ..
                }
            )
        };
        assert!(
            find_chain(&descs, &h264(Dim::Any), &target, 1).is_none(),
            "1 hop is too shallow"
        );
        assert!(
            find_chain(&descs, &h264(Dim::Any), &target, 2).is_some(),
            "2 hops suffice"
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn uri_parse_splits_scheme_and_rest() {
        let u = Uri::parse("rtsp://cam.local:554/stream1?tcp").expect("valid uri");
        assert_eq!(u.scheme, "rtsp");
        assert_eq!(u.rest, "cam.local:554/stream1?tcp");
        assert_eq!(u.raw, "rtsp://cam.local:554/stream1?tcp");

        let f = Uri::parse("file:///home/a/clip.mp4").expect("valid file uri");
        assert_eq!(f.scheme, "file");
        assert_eq!(
            f.rest, "/home/a/clip.mp4",
            "file:// leaves an absolute path"
        );

        let udp = Uri::parse("udp://0.0.0.0:5004").expect("valid udp uri");
        assert_eq!((udp.scheme, udp.rest), ("udp", "0.0.0.0:5004"));
    }

    #[cfg(feature = "std")]
    #[test]
    fn uri_parse_rejects_malformed() {
        assert!(Uri::parse("notauri").is_none(), "no scheme separator");
        assert!(Uri::parse("://nohost").is_none(), "empty scheme");
    }

    /// A trivial element for graph-shape tests: accepts any caps, never runs. The
    /// registered factory's pad-template descriptor (not this body) drives autoplug.
    #[cfg(feature = "std")]
    #[derive(Debug, Default)]
    struct Dummy;
    #[cfg(feature = "std")]
    impl crate::PadTemplates for Dummy {
        fn pad_templates() -> Vec<PadTemplate> {
            Vec::new()
        }
    }
    #[cfg(feature = "std")]
    impl crate::AsyncElement for Dummy {
        type ProcessFuture<'a> = core::pin::Pin<
            alloc::boxed::Box<dyn core::future::Future<Output = Result<(), crate::G2gError>> + 'a>,
        >;
        fn intercept_caps(&self, c: &Caps) -> Result<Caps, crate::G2gError> {
            Ok(c.clone())
        }
        fn configure_pipeline(
            &mut self,
            _c: &Caps,
        ) -> Result<crate::ConfigureOutcome, crate::G2gError> {
            Ok(crate::ConfigureOutcome::Accepted)
        }
        fn process<'a>(
            &'a mut self,
            _p: crate::PipelinePacket,
            _o: &'a mut dyn crate::OutputSink,
        ) -> Self::ProcessFuture<'a> {
            alloc::boxed::Box::pin(async { Ok(()) })
        }
    }

    /// A configured `parser_provider` prepends its parser to every auto-plugged
    /// decode chain (so a decoder is fed access-unit-aligned input), and only then.
    #[cfg(feature = "std")]
    #[test]
    fn decodebin_inserts_the_parser_provider_before_the_decoder() {
        use crate::runtime::{GraphNode, GraphNodeRef};
        use crate::Graph;

        // An H.264 -> raw "decoder" factory; the element body is irrelevant to the
        // graph shape, so a Dummy stands in.
        fn dec_factory() -> ElementFactory {
            ElementFactory::new(
                "h264dec",
                Vec::from([
                    PadTemplate::sink(CapsSet::one(h264(Dim::Any))),
                    PadTemplate::source(CapsSet::one(raw(RawVideoFormat::Nv12))),
                ]),
                |_| alloc::boxed::Box::new(Dummy),
            )
        }
        let build = |provider: bool| -> usize {
            let mut reg = Registry::new();
            reg.register(dec_factory());
            if provider {
                // The provider names a registered launch element (M676), the
                // identity-caps re-framing parser.
                reg.register_launch(LaunchFactory::new(
                    "auparse",
                    Vec::from([
                        PadTemplate::sink(CapsSet::one(h264(Dim::Any))),
                        PadTemplate::source(CapsSet::one(h264(Dim::Any))),
                    ]),
                    || alloc::boxed::Box::new(Dummy),
                ));
                reg.set_parser_provider(|caps| match caps {
                    Caps::CompressedVideo {
                        codec: VideoCodec::H264,
                        ..
                    } => Some("auparse"),
                    _ => None,
                });
            }
            let mut g: Graph<GraphNode> = Graph::new();
            let head = g.add_transform(GraphNodeRef::element(Dummy));
            let tail = g.add_sink(GraphNodeRef::element(Dummy));
            reg.decodebin(&mut g, head, tail, &h264(Dim::Any), &is_raw_video, 4)
                .expect("h264 -> raw chain")
                .len()
        };
        assert_eq!(
            build(false),
            1,
            "no provider: the decode chain is just the decoder"
        );
        assert_eq!(
            build(true),
            2,
            "provider: a parser is spliced in ahead of the decoder"
        );
    }

    #[cfg(feature = "std")]
    fn decoder_factory(name: &'static str) -> ElementFactory {
        ElementFactory::new(
            name,
            Vec::from([
                PadTemplate::sink(CapsSet::one(h264(Dim::Any))),
                PadTemplate::source(CapsSet::one(raw(RawVideoFormat::Nv12))),
            ]),
            |_| alloc::boxed::Box::new(Dummy),
        )
    }

    #[cfg(feature = "std")]
    fn cpu_and_gpu_decoders() -> Registry {
        let mut reg = Registry::new();
        reg.register(decoder_factory("h264dec"));
        reg.register(
            decoder_factory("nvdec")
                .produces(MemoryDomainKind::Cuda)
                .hardware(),
        );
        reg
    }

    #[cfg(feature = "std")]
    fn chosen_for_system_memory(reg: &Registry) -> Vec<&'static str> {
        reg.autoplug_names_preferring(&h264(Dim::Any), &is_raw_video, 4, MemoryDomainKind::System)
            .expect("h264 -> raw chain")
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_max_rank_beats_the_memory_domain_match() {
        let mut reg = cpu_and_gpu_decoders();
        assert_eq!(chosen_for_system_memory(&reg), ["h264dec"]);
        assert!(reg.override_rank("nvdec", RankOverride::MAX));
        assert_eq!(chosen_for_system_memory(&reg), ["nvdec"]);
        assert!(reg.rank_overridden("nvdec"));
        assert!(!reg.rank_overridden("h264dec"));
    }

    #[cfg(feature = "std")]
    #[test]
    fn an_excluded_factory_leaves_the_search() {
        let mut reg = cpu_and_gpu_decoders();
        assert_eq!(reg.apply_rank_spec("h264dec:none"), Ok(()));
        assert_eq!(chosen_for_system_memory(&reg), ["nvdec"]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_rank_spec_takes_gst_syntax_and_rejects_bad_entries() {
        let mut reg = cpu_and_gpu_decoders();
        assert_eq!(reg.apply_rank_spec(" h264dec:-5 , nvdec:MAX,"), Ok(()));
        assert_eq!(chosen_for_system_memory(&reg), ["nvdec"]);
        assert!(reg.rank_overridden("h264dec"));

        let malformed = |entry: &str| Err(RankSpecError::Malformed(entry.into()));
        assert_eq!(reg.apply_rank_spec("nvdec"), malformed("nvdec"));
        assert_eq!(
            reg.apply_rank_spec("nvdec:primary"),
            malformed("nvdec:primary")
        );
        assert_eq!(
            reg.apply_rank_spec("nosuchdec:max"),
            Err(RankSpecError::UnknownFactory("nosuchdec".into()))
        );
    }

    #[cfg(feature = "std")]
    const NO_DISPLAY: &str = "no display";

    #[cfg(feature = "std")]
    fn named_sink(name: &'static str) -> LaunchFactory {
        LaunchFactory::new(name, Vec::new(), || alloc::boxed::Box::new(Dummy))
    }

    #[cfg(feature = "std")]
    #[test]
    fn an_alias_falls_past_a_target_that_cannot_run_here() {
        let mut reg = Registry::new();
        reg.register_launch(
            named_sink("displaysink").with_usable(|| Err(alloc::string::String::from(NO_DISPLAY))),
        );
        reg.register_launch(named_sink("nullsink"));
        reg.register_alias("autosink", &["displaysink", "nullsink"]);

        assert_eq!(reg.resolve_alias("autosink"), "nullsink");
        assert!(
            reg.make_element("displaysink").is_some(),
            "naming the sink outright still builds it, so it reports its own failure"
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn an_alias_falling_back_to_fakesink_warns() {
        let _guard = crate::log::tests::GLOBAL_GUARD.lock();
        let logs = crate::log::RingSink::new(64);
        crate::log::set_sink(crate::log::tests::current_thread_only(logs.clone()));
        crate::log::set_default_level(crate::log::LogLevel::Warn);
        const UNBUILT_SINK: &str = "unbuiltsink";
        let mut reg = Registry::new();
        reg.register_launch(
            named_sink("displaysink").with_usable(|| Err(alloc::string::String::from(NO_DISPLAY))),
        );
        reg.register_launch(named_sink("fakesink"));
        reg.register_alias("autosink", &["displaysink", UNBUILT_SINK, "fakesink"]);

        assert!(reg.make_element("fakesink").is_some());
        assert!(
            logs.snapshot().is_empty(),
            "naming fakesink outright is not a fallback"
        );
        assert!(reg.make_element("autosink").is_some());
        let records = logs.snapshot();
        crate::log::reset();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].level, crate::log::LogLevel::Warn);
        let message = &records[0].message;
        assert!(
            message.contains("autosink"),
            "the warning names the alias: {message}"
        );
        assert!(
            message.contains(&alloc::format!(
                "cannot run here: displaysink ({NO_DISPLAY})"
            )),
            "the warning names the skipped sink and why: {message}"
        );
        assert!(
            message.contains(&alloc::format!("not in this build: {UNBUILT_SINK}")),
            "the warning names the sink this build left out: {message}"
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn an_alias_whose_targets_cannot_run_here_says_why() {
        let mut reg = Registry::new();
        reg.register_launch(
            named_sink("displaysink").with_usable(|| Err(alloc::string::String::from(NO_DISPLAY))),
        );
        reg.register_alias("gstdisplaysink", &["displaysink"]);

        let error = crate::runtime::launch::build_element(&reg, "gstdisplaysink", &[]).err();
        assert_eq!(
            error,
            Some(crate::runtime::launch::ParseError::CannotRunHere {
                element: "gstdisplaysink".into(),
                reason: alloc::format!("displaysink ({NO_DISPLAY})"),
            })
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn the_encoders_that_cannot_run_here_are_listed_with_why() {
        const NO_DRIVER: &str = "no driver";
        static CHOICES: &[EncoderChoice] = &[
            EncoderChoice::plain("hardwareenc"),
            EncoderChoice::plain("unbuiltenc"),
        ];
        let mut reg = Registry::new();
        reg.register_launch(
            named_sink("hardwareenc").with_usable(|| Err(alloc::string::String::from(NO_DRIVER))),
        );
        reg.set_encoder_provider(|_| Some(CHOICES));
        let target = h264(Dim::Any);

        assert_eq!(reg.encoder_choice(&target), None);
        assert_eq!(
            reg.unusable_encoders(&target),
            [alloc::format!("hardwareenc ({NO_DRIVER})")]
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn an_alias_takes_the_first_target_that_can_run_here() {
        let mut reg = Registry::new();
        reg.register_launch(named_sink("displaysink").with_usable(|| Ok(())));
        reg.register_launch(named_sink("nullsink"));
        reg.register_alias("autosink", &["displaysink", "nullsink"]);

        assert_eq!(reg.resolve_alias("autosink"), "displaysink");
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_target_declaring_no_check_stays_usable() {
        let mut reg = Registry::new();
        reg.register_launch(named_sink("plainsink"));
        reg.register_alias("autosink", &["plainsink"]);

        assert_eq!(reg.resolve_alias("autosink"), "plainsink");
    }

    #[cfg(feature = "std")]
    #[test]
    fn element_listing_is_sorted_by_name() {
        let mut reg = Registry::new();
        reg.register_launch(named_sink("zsink"));
        reg.register_launch(named_sink("asink"));
        let names: Vec<alloc::string::String> = reg
            .element_listing()
            .iter()
            .map(|line| line.split(':').next().unwrap_or(line).into())
            .collect();
        assert_eq!(names, ["asink", "zsink"]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn inspect_prints_experimental_only_when_declared() {
        let mut reg = Registry::new();
        reg.register_launch(named_sink("gpusink").with_experimental());
        reg.register_launch(named_sink("plainsink"));

        let gpu = reg.inspect("gpusink").expect("registered");
        assert!(
            gpu.contains("Stability      experimental"),
            "declared experimental: {gpu}"
        );
        assert!(
            reg.element_listing()
                .iter()
                .any(|l| l.contains("gpusink") && l.contains("[experimental]")),
            "listing tags the name"
        );
        let doc = reg.describe("gpusink").expect("described");
        assert!(doc.experimental);

        let plain = reg.inspect("plainsink").expect("registered");
        assert!(
            !plain.contains("experimental"),
            "unmarked factory stays quiet: {plain}"
        );
        assert!(!reg.describe("plainsink").expect("described").experimental);
    }
}
