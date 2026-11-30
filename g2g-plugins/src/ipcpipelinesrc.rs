// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::format;
use alloc::sync::Arc;

use tokio::net::unix::OwnedReadHalf;
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;

use g2g_core::bus::{BusHandle, BusMessage};
use g2g_core::clock::ClockSync;
use g2g_core::g2g_error;
use g2g_core::log::LogSource;
use g2g_core::runtime::{SourceLoop, StateController};
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError, NetworkFailure,
    OutputSink, PipelinePacket, PropError, PropValue, PropertySpec,
};

use crate::arrivalstamp::SenderTimelineShift;
use crate::ipcchannel::{self, ControlRate, IpcMessage, IpcSettings, IpcWriter};
use crate::remotewire::{leading_caps, FramedRead};

#[derive(Debug)]
struct SrcLink {
    reader: OwnedReadHalf,
    framed: FramedRead,
    writer: Arc<AsyncMutex<IpcWriter>>,
    relay: Option<JoinHandle<()>>,
}

impl Drop for SrcLink {
    fn drop(&mut self) {
        if let Some(relay) = &self.relay {
            relay.abort();
        }
    }
}

#[derive(Debug, Default)]
pub struct IpcPipelineSrc {
    settings: IpcSettings,
    state: Option<StateController>,
    bus: Option<BusHandle>,
    link: Option<SrcLink>,
    discovered: Option<Caps>,
    current_caps: Option<Caps>,
    configured: bool,
    control_rate: Option<ControlRate>,
    clock_sync: Option<ClockSync>,
}

impl LogSource for IpcPipelineSrc {
    fn log_category(&self) -> &'static str {
        "ipcpipelinesrc"
    }
}

impl IpcPipelineSrc {
    pub fn new(fdin: i32, fdout: i32) -> Self {
        let mut source = Self::default();
        source.settings.fds = ipcchannel::IpcFds { fdin, fdout };
        source
    }

    fn follows(&self) -> bool {
        ipcchannel::follows(self.state.as_ref())
    }

    fn fail(&self, reason: &str) -> G2gError {
        g2g_error!(self, "{reason}");
        let error = G2gError::Network(NetworkFailure::Stream);
        if let Some(bus) = &self.bus {
            bus.try_post(BusMessage::Error(error.clone()));
        }
        error
    }

    fn ensure_link(&mut self) -> Result<(), G2gError> {
        if self.link.is_some() {
            return Ok(());
        }
        let connection = ipcchannel::connect(self.settings.fds)?;
        let relay = (!self.follows()).then(|| {
            ipcchannel::spawn_state_relay(Arc::clone(&connection.writer), self.state.clone())
        });
        self.link = Some(SrcLink {
            reader: connection.reader,
            framed: FramedRead::default(),
            writer: connection.writer,
            relay,
        });
        Ok(())
    }

    async fn next_data(&mut self) -> Result<Option<PipelinePacket>, G2gError> {
        let limits = self.settings.limits;
        loop {
            let link = self.link.as_mut().ok_or(G2gError::NotConfigured)?;
            let message = match ipcchannel::receive(&mut link.reader, &mut link.framed, &limits)
                .await
            {
                Ok(message) => message,
                Err(_) => return Err(self.fail("the peer sent a malformed or oversized message")),
            };
            let Some(message) = message else {
                return Ok(None);
            };
            match message {
                IpcMessage::Data(packet) => return self.checked(packet).map(Some),
                IpcMessage::State(state) => {
                    self.admit_control()?;
                    if !self.follows() {
                        return Err(self.fail("the peer sent a state change, which only the controlling pipeline may do"));
                    }
                    if let Some(controller) = &self.state {
                        controller.set_state(state);
                    }
                }
                IpcMessage::Error(text) => {
                    self.admit_control()?;
                    return Err(self.fail(&format!("the peer pipeline failed: {text:?}")));
                }
            }
        }
    }

    fn admit_control(&mut self) -> Result<(), G2gError> {
        let limits = self.settings.limits;
        let rate = self.control_rate.get_or_insert_with(ControlRate::new);
        if rate.admit(&limits).is_err() {
            return Err(self.fail("the peer exceeded max-control-rate"));
        }
        Ok(())
    }

    fn checked(&mut self, packet: PipelinePacket) -> Result<PipelinePacket, G2gError> {
        let limits = self.settings.limits;
        match &packet {
            PipelinePacket::CapsChanged(caps) => {
                if ipcchannel::check_caps(caps, &limits).is_err() {
                    return Err(self.fail("the peer announced caps beyond max-width or max-height"));
                }
                self.current_caps = Some(caps.clone());
            }
            PipelinePacket::DataFrame(frame)
                if ipcchannel::check_frame(frame, self.current_caps.as_ref()).is_err() =>
            {
                return Err(self.fail("the peer sent a frame smaller than its caps describe"));
            }
            _ => {}
        }
        Ok(packet)
    }

    async fn ensure_discovered(&mut self) -> Result<Caps, G2gError> {
        if let Some(caps) = &self.discovered {
            return Ok(caps.clone());
        }
        self.ensure_link()?;
        let first = self.next_data().await?;
        let caps = leading_caps(first)?;
        self.discovered = Some(caps.clone());
        Ok(caps)
    }

    async fn report_failure(&self, error: &G2gError) {
        let Some(link) = &self.link else {
            return;
        };
        let text = format!("{error:?}");
        let _ = link
            .writer
            .lock()
            .await
            .send(&IpcMessage::Error(text))
            .await;
    }
}

impl SourceLoop for IpcPipelineSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = Pin<Box<dyn Future<Output = Result<Caps, G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        Box::pin(async move { self.ensure_discovered().await })
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        Box::pin(async move {
            let caps = self.ensure_discovered().await?;
            Ok(CapsConstraint::Produces(CapsSet::one(caps)))
        })
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn set_state_controller(&mut self, state: StateController) {
        self.state = Some(state);
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "IPC pipeline source",
            "Source",
            "Receives the stream of a pipeline running in another process over a file descriptor",
            crate::AARON_BOXER,
        )
    }

    fn properties(&self) -> &'static [PropertySpec] {
        ipcchannel::PROPERTIES
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        if self.link.is_some() && matches!(name, "fdin" | "fdout") {
            return Err(PropError::Value);
        }
        self.settings.set(name, &value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        self.settings.get(name)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let caps = self.discovered.clone().ok_or(G2gError::NotConfigured)?;
            out.push(PipelinePacket::CapsChanged(caps)).await?;
            let mut timeline = SenderTimelineShift::new(self.clock_sync.clone());
            let mut emitted = 0u64;
            loop {
                let Some(packet) = self.next_data().await? else {
                    return Err(self.fail("the peer closed the link without an end of stream"));
                };
                let packet = match packet {
                    PipelinePacket::Eos => {
                        out.push(PipelinePacket::Eos).await?;
                        return Ok(emitted);
                    }
                    PipelinePacket::DataFrame(mut frame) => {
                        frame.timing = timeline.apply(frame.timing);
                        emitted += 1;
                        PipelinePacket::DataFrame(frame)
                    }
                    other => other,
                };
                if let Err(error) = out.push(packet).await {
                    self.report_failure(&error).await;
                    return Err(error);
                }
            }
        })
    }
}
