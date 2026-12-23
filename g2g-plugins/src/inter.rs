// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! In-process links between independent graphs (`intersink` / `intersrc`), the
//! gst-plugins-rs `intersink` / `intersrc` analog. An `intersink` publishes its
//! stream under a `producer-name`, and every `intersrc` with that name receives
//! it, through a bounded queue that drops the oldest frame when full.

use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicUsize, Ordering};

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use spin::Mutex;

use g2g_core::frame::Frame;
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::runtime::{bounded, Receiver, SendError, Sender, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError,
    LatencyReport, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropKind,
    PropValue, PropertySpec,
};

const DEFAULT_PRODUCER_NAME: &str = "default";
const DEFAULT_MAX_BUFFERS: usize = 16;
const DEFAULT_MAX_BUFFERS_TEXT: &str = "16";
// a sink is never told the memory domain its input negotiated
pub(crate) const CARRIED_DOMAIN: MemoryDomainKind = MemoryDomainKind::System;

// one name can carry one link of each kind, as a gst `inter*` channel does
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum LinkKind {
    AnyMedia,
    Video,
    Audio,
    Text,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct LinkName {
    pub(crate) kind: LinkKind,
    pub(crate) name: String,
}

#[derive(Debug)]
struct Consumer {
    id: usize,
    sender: Sender<PipelinePacket>,
}

#[derive(Debug, Default)]
struct ProducerSlot {
    caps: Option<Caps>,
    streaming: bool,
    // of a video link, for a consumer that joins after a still picture
    last_picture: Option<Frame>,
    consumers: Vec<Consumer>,
}

impl ProducerSlot {
    fn announce_caps(&mut self, caps: &Caps) {
        self.caps = Some(caps.clone());
        self.last_picture = None;
        self.consumers.retain(|consumer| {
            deliver_dropping_oldest(
                &consumer.sender,
                PipelinePacket::CapsChanged(caps.clone()),
                is_data_frame,
            )
        });
    }
}

static PRODUCERS: Mutex<BTreeMap<LinkName, ProducerSlot>> = Mutex::new(BTreeMap::new());
static NEXT_CONSUMER_ID: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn deliver_dropping_oldest<T>(
    sender: &Sender<T>,
    item: T,
    droppable: impl Fn(&T) -> bool,
) -> bool {
    let item = match sender.try_send(item) {
        Ok(()) => return true,
        Err((_, SendError::Closed)) => return false,
        Err((item, SendError::Full)) => item,
    };
    sender.evict_front_matching(droppable);
    !matches!(sender.try_send(item), Err((_, SendError::Closed)))
}

fn is_data_frame(packet: &PipelinePacket) -> bool {
    matches!(packet, PipelinePacket::DataFrame(_))
}

// the one producer of a link, from its first caps until `end` or drop
#[derive(Debug, Default)]
pub(crate) struct Producer {
    claimed: Option<LinkName>,
}

impl Producer {
    pub(crate) fn announce(&mut self, link: &LinkName, caps: &Caps) -> Result<(), G2gError> {
        let mut producers = PRODUCERS.lock();
        if let Some(claimed) = &self.claimed {
            let slot = producers.get_mut(claimed);
            if let Some(slot) = slot.filter(|slot| slot.caps.as_ref() != Some(caps)) {
                slot.announce_caps(caps);
            }
            return Ok(());
        }
        let slot = producers.entry(link.clone()).or_default();
        if slot.caps.is_some() {
            return Err(G2gError::NotConfigured);
        }
        slot.announce_caps(caps);
        self.claimed = Some(link.clone());
        Ok(())
    }

    pub(crate) fn publish(&self, mut frame: Frame) -> Result<(), G2gError> {
        let link = self.claimed.as_ref().ok_or(G2gError::NotConfigured)?;
        if frame.domain.kind() != CARRIED_DOMAIN {
            return Err(G2gError::UnsupportedDomain);
        }
        let mut consumers = match PRODUCERS.lock().get_mut(link) {
            Some(slot) => {
                slot.streaming = true;
                if link.kind == LinkKind::Video {
                    frame.domain.make_shareable();
                    slot.last_picture = Some(frame.share());
                }
                core::mem::take(&mut slot.consumers)
            }
            None => return Ok(()),
        };
        // frame copies happen outside the lock every graph shares
        let mut frame = Some(frame);
        let mut remaining = consumers.len();
        consumers.retain(|consumer| {
            remaining -= 1;
            let copy = if remaining == 0 {
                frame.take()
            } else {
                frame.as_ref().map(Frame::share)
            };
            copy.is_some_and(|copy| {
                deliver_dropping_oldest(
                    &consumer.sender,
                    PipelinePacket::DataFrame(copy),
                    is_data_frame,
                )
            })
        });
        if let Some(slot) = PRODUCERS.lock().get_mut(link) {
            consumers.append(&mut slot.consumers);
            slot.consumers = consumers;
        }
        Ok(())
    }

    pub(crate) fn end(&mut self) {
        if let Some(link) = self.claimed.take() {
            PRODUCERS.lock().remove(&link);
        }
    }
}

impl Drop for Producer {
    fn drop(&mut self) {
        self.end();
    }
}

pub(crate) fn producer_caps(link: &LinkName) -> Option<Caps> {
    PRODUCERS.lock().get(link)?.caps.clone()
}

pub(crate) fn subscribe(link: &LinkName, max_buffers: usize) -> Subscription {
    let (sender, receiver) = bounded(max_buffers);
    let id = NEXT_CONSUMER_ID.fetch_add(1, Ordering::Relaxed);
    let mut producers = PRODUCERS.lock();
    let slot = producers.entry(link.clone()).or_default();
    let caps = slot.caps.clone().map(PipelinePacket::CapsChanged);
    let picture = slot.last_picture.as_ref().map(Frame::share);
    for packet in caps
        .into_iter()
        .chain(picture.map(PipelinePacket::DataFrame))
    {
        deliver_dropping_oldest(&sender, packet, is_data_frame);
    }
    slot.consumers.push(Consumer { id, sender });
    Subscription {
        link: link.clone(),
        id,
        receiver,
        joined_mid_stream: slot.streaming,
    }
}

#[derive(Debug)]
pub(crate) struct Subscription {
    link: LinkName,
    id: usize,
    pub(crate) receiver: Receiver<PipelinePacket>,
    joined_mid_stream: bool,
}

impl Drop for Subscription {
    fn drop(&mut self) {
        let mut producers = PRODUCERS.lock();
        let Some(slot) = producers.get_mut(&self.link) else {
            return;
        };
        slot.consumers.retain(|consumer| consumer.id != self.id);
        if slot.caps.is_none() && slot.consumers.is_empty() {
            producers.remove(&self.link);
        }
    }
}

fn any_media_link(producer_name: &str) -> LinkName {
    LinkName {
        kind: LinkKind::AnyMedia,
        name: producer_name.to_string(),
    }
}

/// Publishes its input to every `intersrc` with the same `producer-name`. One
/// `intersink` per name at a time.
#[derive(Debug)]
pub struct InterSink {
    producer_name: String,
    producer: Producer,
}

impl Default for InterSink {
    fn default() -> Self {
        Self {
            producer_name: DEFAULT_PRODUCER_NAME.to_string(),
            producer: Producer::default(),
        }
    }
}

impl InterSink {
    pub fn new() -> Self {
        Self::default()
    }
}

impl AsyncElement for InterSink {
    type ProcessFuture<'a>
        = core::future::Ready<Result<(), G2gError>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(CARRIED_DOMAIN)
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let link = any_media_link(&self.producer_name);
        self.producer.announce(&link, absolute_caps)?;
        Ok(ConfigureOutcome::Accepted)
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Inter-graph sink",
            "Sink",
            "Publishes its stream to every intersrc with the same producer-name",
            crate::AARON_BOXER,
        )
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        core::future::ready(match packet {
            PipelinePacket::DataFrame(frame) => self.producer.publish(frame),
            PipelinePacket::CapsChanged(caps) => self
                .producer
                .announce(&any_media_link(&self.producer_name), &caps),
            PipelinePacket::Eos => {
                self.producer.end();
                Ok(())
            }
            _ => Ok(()),
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        INTERSINK_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "producer-name" => {
                self.producer_name = value.as_str().ok_or(PropError::Type)?.to_string();
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "producer-name" => Some(PropValue::Str(self.producer_name.clone())),
            _ => None,
        }
    }
}

impl PadTemplates for InterSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink_any()])
    }
}

static INTERSINK_PROPS: &[PropertySpec] = &[PropertySpec::new(
    "producer-name",
    PropKind::Str,
    "name the intersrc consumers connect to",
)
.with_default(DEFAULT_PRODUCER_NAME)];

/// Emits the stream of the `intersink` with the same `producer-name`, waiting
/// for one to start if none has.
#[derive(Debug)]
pub struct InterSrc {
    producer_name: String,
    max_buffers: usize,
    subscription: Option<Subscription>,
    caps: Option<Caps>,
}

impl Default for InterSrc {
    fn default() -> Self {
        Self {
            producer_name: DEFAULT_PRODUCER_NAME.to_string(),
            max_buffers: DEFAULT_MAX_BUFFERS,
            subscription: None,
            caps: None,
        }
    }
}

impl InterSrc {
    pub fn new() -> Self {
        Self::default()
    }

    async fn producer_caps(&mut self) -> Result<Caps, G2gError> {
        if let Some(caps) = &self.caps {
            return Ok(caps.clone());
        }
        let subscription = self.subscription.get_or_insert_with(|| {
            subscribe(&any_media_link(&self.producer_name), self.max_buffers)
        });
        let Some(PipelinePacket::CapsChanged(caps)) = subscription.receiver.recv().await else {
            return Err(G2gError::CapsMismatch);
        };
        self.caps = Some(caps.clone());
        Ok(caps)
    }
}

impl SourceLoop for InterSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;
    type CapsFuture<'a>
        = Pin<Box<dyn Future<Output = Result<Caps, G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        Box::pin(self.producer_caps())
    }

    async fn caps_constraint(&mut self) -> Result<CapsConstraint<'_>, G2gError> {
        Ok(CapsConstraint::Produces(CapsSet::one(
            self.producer_caps().await?,
        )))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if self.caps.is_none() {
            return Err(G2gError::CapsMismatch);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let subscription = self.subscription.take().ok_or(G2gError::NotConfigured)?;
            let compressed_video = matches!(self.caps, Some(Caps::CompressedVideo { .. }));
            let mut awaiting_keyframe = compressed_video && subscription.joined_mid_stream;
            let mut pushed = 0u64;
            while let Some(packet) = subscription.receiver.recv().await {
                if let PipelinePacket::DataFrame(frame) = &packet {
                    if awaiting_keyframe && !frame.timing.keyframe {
                        continue;
                    }
                    awaiting_keyframe = false;
                    pushed += 1;
                }
                out.push(packet).await?;
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(pushed)
        })
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(0, None)
    }

    fn output_memory(&self) -> MemoryDomainKind {
        CARRIED_DOMAIN
    }

    fn properties(&self) -> &'static [PropertySpec] {
        INTERSRC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "producer-name" => {
                self.producer_name = value.as_str().ok_or(PropError::Type)?.to_string();
            }
            "max-buffers" => {
                let max_buffers = value.as_uint().ok_or(PropError::Type)?;
                self.max_buffers = usize::try_from(max_buffers)
                    .ok()
                    .filter(|max_buffers| *max_buffers > 0)
                    .ok_or(PropError::Value)?;
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "producer-name" => Some(PropValue::Str(self.producer_name.clone())),
            "max-buffers" => Some(PropValue::Uint(self.max_buffers as u64)),
            _ => None,
        }
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Inter-graph source",
            "Source",
            "Emits the stream of the intersink with the same producer-name",
            crate::AARON_BOXER,
        )
    }
}

static INTERSRC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "producer-name",
        PropKind::Str,
        "name of the intersink to receive from",
    )
    .with_default(DEFAULT_PRODUCER_NAME),
    PropertySpec::new(
        "max-buffers",
        PropKind::Uint,
        "frames queued from the producer before the oldest is dropped",
    )
    .with_default(DEFAULT_MAX_BUFFERS_TEXT),
];
