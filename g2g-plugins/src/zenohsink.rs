// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use std::sync::mpsc;

use tokio::sync::oneshot;
use zenoh::Wait;

use g2g_core::log::{short_type_name, LogName, LogSource, Target};
use g2g_core::{
    g2g_error, g2g_warn, AsyncElement, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata,
    G2gError, HardwareError, NetworkFailure, OutputSink, PadTemplate, PadTemplates, PipelinePacket,
    PropError, PropValue, PropertySpec,
};

use crate::zenoh::{
    open_session, ros2_attachment, zenoh_property_table, OpenSession, Ros2Entity, ZenohSettings,
};

#[derive(Debug)]
struct PublishThread {
    payloads: mpsc::Sender<Vec<u8>>,
    finished: oneshot::Receiver<()>,
}

#[derive(Debug)]
pub struct ZenohSink {
    settings: ZenohSettings,
    publishing: Option<PublishThread>,
    published: u64,
    configured: bool,
    log_name: LogName,
}

impl Default for ZenohSink {
    fn default() -> Self {
        Self::new()
    }
}

fn publish_all(open: OpenSession, ros2: bool, payloads: mpsc::Receiver<Vec<u8>>) {
    let publisher = match open
        .session
        .declare_publisher(open.key_expression.clone())
        .wait()
    {
        Ok(publisher) => publisher,
        Err(error) => {
            g2g_warn!(Target::category("zenohsink"), "declare publisher: {error}");
            return;
        }
    };
    let gid = open.session.zid().to_le_bytes();
    let mut sequence = 0i64;
    for payload in payloads {
        let put = publisher.put(payload);
        let put = if ros2 {
            sequence += 1;
            let now = g2g_core::metrics::unix_time_ns();
            put.attachment(ros2_attachment(sequence, now, gid))
        } else {
            put
        };
        if let Err(error) = put.wait() {
            g2g_warn!(Target::category("zenohsink"), "publish: {error}");
            return;
        }
    }
}

impl ZenohSink {
    pub fn new() -> Self {
        Self {
            settings: ZenohSettings::new(),
            publishing: None,
            published: 0,
            configured: false,
            log_name: LogName::default(),
        }
    }

    pub fn published(&self) -> u64 {
        self.published
    }

    fn node_name(&self) -> &str {
        self.log_name
            .instance()
            .unwrap_or_else(|| short_type_name::<Self>())
    }

    async fn start(&self) -> Result<PublishThread, G2gError> {
        let config = self.settings.config()?;
        let key_expr = self.settings.key_expr.clone();
        let ros2 = self.settings.ros2_topic(self.node_name())?;
        let (opened_sender, opened) = oneshot::channel();
        let (finished_sender, finished) = oneshot::channel();
        let (payloads, queued) = mpsc::channel();
        std::thread::Builder::new()
            .name(String::from("zenohsink"))
            .spawn(move || {
                let open = open_session(config, &key_expr, ros2.as_ref(), Ros2Entity::Publisher);
                let open = match open {
                    Ok(open) => open,
                    Err(error) => {
                        let _ = opened_sender.send(Err(error));
                        return;
                    }
                };
                if opened_sender.send(Ok(())).is_ok() {
                    publish_all(open, ros2.is_some(), queued);
                }
                let _ = finished_sender.send(());
            })
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        opened
            .await
            .map_err(|_| G2gError::Network(NetworkFailure::Stream))??;
        Ok(PublishThread { payloads, finished })
    }
}

impl AsyncElement for ZenohSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Zenoh sink",
            "Sink/Network",
            "Publishes each frame's bytes on a zenoh key expression or a ROS 2 topic",
            crate::AARON_BOXER,
        )
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if self.settings.key_expr.is_empty() {
            g2g_error!(self, "key-expr is required");
            return Err(G2gError::Hardware(HardwareError::Other));
        }
        self.settings.ros2_topic(self.node_name())?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let payload = frame
                        .domain
                        .as_system_slice()
                        .ok_or(G2gError::CapsMismatch)?
                        .to_vec();
                    if self.publishing.is_none() {
                        self.publishing = Some(self.start().await?);
                    }
                    let publishing = self.publishing.as_ref().ok_or(G2gError::NotConfigured)?;
                    publishing
                        .payloads
                        .send(payload)
                        .map_err(|_| G2gError::Network(NetworkFailure::Stream))?;
                    self.published += 1;
                    Ok(())
                }
                PipelinePacket::Eos => {
                    let Some(PublishThread { payloads, finished }) = self.publishing.take() else {
                        return Ok(());
                    };
                    // the publishing thread sends what is queued, then ends once the channel closes
                    drop(payloads);
                    let _ = finished.await;
                    Ok(())
                }
                _ => Ok(()),
            }
        })
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn properties(&self) -> &'static [PropertySpec] {
        ZENOHSINK_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        self.settings
            .set_property(name, &value)
            .unwrap_or(Err(PropError::Unknown))
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        self.settings.get_property(name)
    }
}

impl LogSource for ZenohSink {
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

impl PadTemplates for ZenohSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink_any()])
    }
}

static ZENOHSINK_PROPS: &[PropertySpec] = zenoh_property_table![];
