// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::time::Duration;

use tokio::sync::{mpsc, oneshot};
use zenoh::Wait;

use g2g_core::clock::ClockSync;
use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogName, LogSource, Target};
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    g2g_error, g2g_warn, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, FrameTiming, G2gError, HardwareError, LatencyReport, NetworkFailure,
    OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropValue, PropertySpec,
};

use crate::zenoh::{open_session, zenoh_property_table, OpenSession, Ros2Entity, ZenohSettings};

const OUTPUT_CAPS: Caps = Caps::ByteStream {
    encoding: ByteStreamEncoding::Raw,
};

#[derive(Debug)]
pub struct ZenohSrc {
    settings: ZenohSettings,
    message_limit: u64,
    received: u64,
    configured: bool,
    clock_sync: Option<ClockSync>,
    log_name: LogName,
}

impl Default for ZenohSrc {
    fn default() -> Self {
        Self::new()
    }
}

// how often the subscribing thread checks that the source still wants samples
const STOPPED_POLL: Duration = Duration::from_millis(100);

fn forward_samples(open: OpenSession, samples: mpsc::UnboundedSender<Vec<u8>>) {
    let subscriber = match open
        .session
        .declare_subscriber(open.key_expression.clone())
        .wait()
    {
        Ok(subscriber) => subscriber,
        Err(error) => {
            g2g_warn!(Target::category("zenohsrc"), "declare subscriber: {error}");
            return;
        }
    };
    while !samples.is_closed() {
        match subscriber.recv_timeout(STOPPED_POLL) {
            Ok(Some(sample)) => {
                if samples
                    .send(sample.payload().to_bytes().into_owned())
                    .is_err()
                {
                    return;
                }
            }
            Ok(None) => {}
            Err(error) => {
                g2g_warn!(Target::category("zenohsrc"), "receive: {error}");
                return;
            }
        }
    }
}

impl ZenohSrc {
    pub fn new() -> Self {
        Self {
            settings: ZenohSettings::new(),
            message_limit: u64::MAX,
            received: 0,
            configured: false,
            clock_sync: None,
            log_name: LogName::default(),
        }
    }

    pub fn received(&self) -> u64 {
        self.received
    }

    fn node_name(&self) -> &str {
        self.log_name
            .instance()
            .unwrap_or_else(|| short_type_name::<Self>())
    }

    async fn receive(&mut self, out: &mut dyn OutputSink) -> Result<(), G2gError> {
        let config = self.settings.config()?;
        let key_expr = self.settings.key_expr.clone();
        let ros2 = self.settings.ros2_topic(self.node_name())?;
        let (opened_sender, opened) = oneshot::channel();
        let (samples, mut arrivals) = mpsc::unbounded_channel();
        std::thread::Builder::new()
            .name(String::from("zenohsrc"))
            .spawn(move || {
                match open_session(config, &key_expr, ros2.as_ref(), Ros2Entity::Subscriber) {
                    Ok(open) => {
                        if opened_sender.send(Ok(())).is_ok() {
                            forward_samples(open, samples);
                        }
                    }
                    Err(error) => {
                        let _ = opened_sender.send(Err(error));
                    }
                }
            })
            .map_err(|_| G2gError::Hardware(HardwareError::Other))?;
        opened
            .await
            .map_err(|_| G2gError::Network(NetworkFailure::Stream))??;
        let sync = self.clock_sync.clone().ok_or(G2gError::NotConfigured)?;
        while self.received < self.message_limit {
            let payload = arrivals
                .recv()
                .await
                .ok_or(G2gError::Network(NetworkFailure::Stream))?;
            let frame = Frame::from_system_bytes(
                payload,
                FrameTiming {
                    pts_ns: sync.now_ns().saturating_sub(sync.base_time()),
                    arrival_ns: g2g_core::metrics::monotonic_ns(),
                    ..FrameTiming::default()
                },
                self.received,
            );
            self.received += 1;
            out.push(PipelinePacket::DataFrame(frame)).await?;
        }
        Ok(())
    }
}

impl SourceLoop for ZenohSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;
    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(OUTPUT_CAPS))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(OUTPUT_CAPS))))
    }

    fn configured_output_caps(&self) -> Option<Caps> {
        Some(OUTPUT_CAPS)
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

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Zenoh source",
            "Source/Network",
            "Emits each sample on a zenoh key expression or a ROS 2 topic as a frame",
            crate::AARON_BOXER,
        )
    }

    fn latency(&self) -> LatencyReport {
        LatencyReport::live(0, None)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            if crate::numbuffers::finished_at_zero_limit(self.message_limit, out).await? {
                return Ok(0);
            }
            self.receive(out).await?;
            out.push(PipelinePacket::Eos).await?;
            Ok(self.received)
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        ZENOHSRC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if let Some(result) = self.settings.set_property(name, &value) {
            return result;
        }
        match name {
            "num-buffers" => crate::numbuffers::set_num_buffers(&mut self.message_limit, &value),
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        if let Some(value) = self.settings.get_property(name) {
            return Some(value);
        }
        match name {
            "num-buffers" => Some(crate::numbuffers::get_num_buffers(self.message_limit)),
            _ => None,
        }
    }
}

impl LogSource for ZenohSrc {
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

impl PadTemplates for ZenohSrc {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::source(CapsSet::one(OUTPUT_CAPS))])
    }
}

static ZENOHSRC_PROPS: &[PropertySpec] =
    zenoh_property_table![crate::numbuffers::num_buffers_property(
        "samples to emit then EOS (-1 = until shutdown)"
    ),];
