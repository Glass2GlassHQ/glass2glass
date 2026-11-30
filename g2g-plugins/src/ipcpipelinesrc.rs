// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::format;
use alloc::sync::Arc;

use tokio::net::unix::OwnedReadHalf;
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;

use g2g_core::bus::{Bus, BusHandle, BusMessage};
use g2g_core::g2g_error;
use g2g_core::log::LogSource;
use g2g_core::runtime::{
    publish_duration, select2, Either, PendingSeekAnswer, PipelineProgress, SeekController,
    SeekFormat, SeekRefusal, SourceLoop, StateController,
};
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, G2gError, LatencyReport,
    NetworkFailure, OutputSink, PipelinePacket, PropError, PropValue, PropertySpec,
};

use crate::ipcchannel::{self, ControlRate, FollowerRelay, IpcMessage, IpcSettings, IpcWriter};
use crate::remotewire::{leading_caps, FramedRead};

#[derive(Debug)]
struct SrcLink {
    reader: OwnedReadHalf,
    framed: FramedRead,
    writer: Arc<AsyncMutex<IpcWriter>>,
    state_relay: Option<JoinHandle<()>>,
    copies: Option<Bus>,
    follower_relay: Option<FollowerRelay>,
}

impl Drop for SrcLink {
    fn drop(&mut self) {
        if let Some(relay) = &self.state_relay {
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
    peer_latency: LatencyReport,
    peer_latency_changed: bool,
    progress: Option<PipelineProgress>,
    peer_duration: Option<u64>,
    peer_duration_changed: bool,
    seeks: Option<SeekController>,
    next_seek_id: u32,
    unanswered_seeks: VecDeque<(u32, PendingSeekAnswer)>,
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
        let follows = self.follows();
        let state_relay = (!follows).then(|| {
            ipcchannel::spawn_state_relay(Arc::clone(&connection.writer), self.state.clone())
        });
        // copies posted before `run` wait in the subscription
        let copies = self
            .bus
            .as_ref()
            .filter(|_| follows)
            .and_then(BusHandle::subscribe);
        self.link = Some(SrcLink {
            reader: connection.reader,
            framed: FramedRead::default(),
            writer: connection.writer,
            state_relay,
            copies,
            follower_relay: None,
        });
        Ok(())
    }

    async fn next_data(&mut self) -> Result<Option<PipelinePacket>, G2gError> {
        let limits = self.settings.limits;
        loop {
            // `wait_event` resolves at once forever after a shutdown
            let seeks = self.seeks.clone().filter(|seeks| !seeks.is_shutdown());
            let link = self.link.as_mut().ok_or(G2gError::NotConfigured)?;
            let receive = ipcchannel::receive(&mut link.reader, &mut link.framed, &limits);
            let received = match &seeks {
                Some(seeks) => match select2(receive, seeks.wait_event()).await {
                    Either::Left(received) => received,
                    Either::Right(()) => {
                        self.pass_on_seek(seeks).await?;
                        continue;
                    }
                },
                None => receive.await,
            };
            let message = match received {
                Ok(message) => message,
                Err(_) => return Err(self.fail("the peer sent a malformed or oversized message")),
            };
            let Some(message) = message else {
                return Ok(None);
            };
            if !matches!(message, IpcMessage::Data(_)) {
                self.admit_control()?;
            }
            if self.follows() && matches!(message, IpcMessage::Bus(_) | IpcMessage::Duration(_)) {
                return Err(self.fail(
                    "the peer sent a bus message or a duration, which only a follower pipeline may do",
                ));
            }
            match message {
                IpcMessage::Data(packet) => return self.checked(packet).map(Some),
                IpcMessage::State(state) => {
                    if !self.follows() {
                        return Err(self.fail("the peer sent a state change, which only the controlling pipeline may do"));
                    }
                    if let Some(controller) = &self.state {
                        controller.set_state(state);
                    }
                }
                IpcMessage::Error(text) => {
                    return Err(self.fail(&format!("the peer pipeline failed: {text:?}")));
                }
                IpcMessage::Latency(latency) => {
                    self.peer_latency_changed |= latency != self.peer_latency;
                    self.peer_latency = latency;
                }
                IpcMessage::SeekAnswer { id, outcome } => {
                    let Some((_, answer)) = self
                        .unanswered_seeks
                        .pop_front()
                        .filter(|(sent, _)| *sent == id)
                    else {
                        return Err(self.fail("the peer answered a seek it was not sent"));
                    };
                    answer.answer(outcome);
                }
                IpcMessage::Seek { .. } => {
                    return Err(self.fail("the peer sent a seek to a source"));
                }
                IpcMessage::Position(_) => {
                    return Err(self.fail("the peer sent a position to a source"));
                }
                IpcMessage::Bus(message) => {
                    if let Some(bus) = &self.bus {
                        bus.try_post(message);
                    }
                }
                IpcMessage::Duration(ns) => {
                    self.peer_duration_changed |= self.peer_duration != Some(ns);
                    self.peer_duration = Some(ns);
                }
            }
        }
    }

    async fn pass_on_seek(&mut self, seeks: &SeekController) -> Result<(), G2gError> {
        if self.follows() {
            seeks.take_seek(|_| Err(SeekRefusal::NothingSeekable));
            return Ok(());
        }
        let Some((seek, answer)) = seeks.take_seek_deferred() else {
            return Ok(());
        };
        let id = self.next_seek_id;
        self.next_seek_id = id.wrapping_add(1);
        let link = self.link.as_ref().ok_or(G2gError::NotConfigured)?;
        link.writer
            .lock()
            .await
            .send(&IpcMessage::Seek { id, seek })
            .await?;
        self.unanswered_seeks.push_back((id, answer));
        Ok(())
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

    fn start_follower_relay(&mut self) -> Result<(), G2gError> {
        if !self.follows() {
            return Ok(());
        }
        let link = self.link.as_mut().ok_or(G2gError::NotConfigured)?;
        link.follower_relay = Some(ipcchannel::spawn_follower_relay(
            Arc::clone(&link.writer),
            link.copies.take(),
            self.progress.clone(),
        ));
        Ok(())
    }

    fn publish_peer_duration(&mut self) {
        if let (true, Some(ns)) = (
            core::mem::take(&mut self.peer_duration_changed),
            self.peer_duration,
        ) {
            publish_duration(self.progress.as_ref(), self.bus.as_ref(), ns);
        }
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

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn set_state_controller(&mut self, state: StateController) {
        self.state = Some(state);
    }

    fn set_progress(&mut self, progress: PipelineProgress) {
        self.progress = Some(progress);
    }

    fn latency(&self) -> LatencyReport {
        self.peer_latency
    }

    fn seek_format(&self) -> Option<SeekFormat> {
        Some(SeekFormat::Time)
    }

    fn set_seek(&mut self, controller: SeekController) {
        self.seeks = Some(controller);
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
            self.start_follower_relay()?;
            self.publish_peer_duration();
            out.push(PipelinePacket::CapsChanged(caps)).await?;
            let mut emitted = 0u64;
            loop {
                let packet = self.next_data().await?;
                if core::mem::take(&mut self.peer_latency_changed) {
                    out.latency_changed(self.peer_latency);
                }
                self.publish_peer_duration();
                let Some(packet) = packet else {
                    return Err(self.fail("the peer closed the link without an end of stream"));
                };
                match packet {
                    PipelinePacket::Eos => {
                        out.push(PipelinePacket::Eos).await?;
                        return Ok(emitted);
                    }
                    PipelinePacket::DataFrame(_) => emitted += 1,
                    _ => {}
                }
                if let Err(error) = out.push(packet).await {
                    self.report_failure(&error).await;
                    return Err(error);
                }
            }
        })
    }
}
