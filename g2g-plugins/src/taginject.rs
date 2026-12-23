// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Tag inject: sends a hand-written tag list down the stream and posts it on
//! the bus, the gst `taginject` analog. Use it to give a stream a title / artist
//! a muxer downstream writes, or to exercise an application's tag handling
//! without a tagged file.
//!
//! `tags` takes gst's taglist syntax, parsed by [`crate::tagproperty`]. The bus
//! message is a [`BusMessage::Tag`](g2g_core::BusMessage::Tag) for either
//! `scope`, since the element knows no `StreamCollection` id to name the stream by.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;

use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::{
    AsyncElement, BusHandle, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, G2gError,
    OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec, TagList, TagScope,
};

use crate::streamtags::announced;
use crate::tagproperty::TagsProperty;

const STREAM_SCOPE: &str = "stream";
const GLOBAL_SCOPE: &str = "global";

/// # Example
///
/// ```no_run
/// use g2g_plugins::taginject::TagInject;
///
/// // gst-launch equivalent: taginject tags="title=A Title,artist=Someone"
/// let element = TagInject::new();
/// ```
#[derive(Debug)]
pub struct TagInject {
    tags: TagsProperty,
    bus: Option<BusHandle>,
    posted: bool,
    scope: TagScope,
    configured: bool,
    log_name: LogName,
}

impl Default for TagInject {
    fn default() -> Self {
        Self::new()
    }
}

impl TagInject {
    pub fn new() -> Self {
        Self {
            tags: TagsProperty::default(),
            bus: None,
            posted: false,
            scope: TagScope::Stream,
            configured: false,
            log_name: LogName::default(),
        }
    }

    pub fn with_scope(mut self, scope: TagScope) -> Self {
        self.scope = scope;
        self
    }

    /// Attach the pipeline bus the tags are posted on.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    /// The tags parsed from the `tags` property.
    pub fn tags(&self) -> &TagList {
        self.tags.tags()
    }

    async fn announce_tags(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        if self.posted {
            return Ok(());
        }
        self.posted = true;
        let tags = self.tags.tags().clone();
        if let Some(tags) = announced(tags, self.scope, self.bus.as_ref()) {
            out.push(tags).await?;
        }
        Ok(())
    }
}

impl AsyncElement for TagInject {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "TagInject",
            "Generic",
            "Sends hand-written metadata down the stream and posts it on the bus",
            crate::AARON_BOXER,
        )
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    /// Wildcard pass-through: tags describe a stream of any media type.
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::IdentityAny
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn output_domain_follows_input(&self) -> bool {
        true
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    self.announce_tags(out).await?;
                    out.push(PipelinePacket::DataFrame(frame)).await?;
                }
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        TAGINJECT_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "tags" => self.tags.set(value.as_str().ok_or(PropError::Type)?),
            "scope" => {
                self.scope = match value.as_str().ok_or(PropError::Type)? {
                    GLOBAL_SCOPE => TagScope::Global,
                    STREAM_SCOPE => TagScope::Stream,
                    _ => return Err(PropError::Value),
                };
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "tags" => self.tags.value(),
            "scope" => Some(PropValue::Str(
                match self.scope {
                    TagScope::Global => GLOBAL_SCOPE,
                    TagScope::Stream => STREAM_SCOPE,
                }
                .into(),
            )),
            _ => None,
        }
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }
}

impl LogSource for TagInject {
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

/// `TagInject`'s settable properties, named as gst `taginject`.
static TAGINJECT_PROPS: &[PropertySpec] = &[
    TagsProperty::SPEC,
    PropertySpec::new(
        "scope",
        PropKind::Str,
        "what the tags describe: stream, or global for the whole file",
    )
    .with_enum_values("stream | global")
    .with_default(STREAM_SCOPE),
];
