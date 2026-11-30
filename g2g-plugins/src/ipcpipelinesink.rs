// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use tokio::net::unix::OwnedReadHalf;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;

use g2g_core::bus::{BusHandle, BusMessage};
use g2g_core::g2g_error;
use g2g_core::log::Target;
use g2g_core::memory::DomainSet;
use g2g_core::runtime::{
    PathLatency, PipelineProgress, SeekController, SeekOutcome, SeekRefusal, SeekTicket,
    SinkPosition, StateController,
};
use g2g_core::wire::ENCODABLE_DOMAINS;
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, G2gError, LatencyReport,
    NetworkFailure, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError, PropValue,
    PropertySpec,
};

use crate::ipcchannel::{
    self, ControlRate, FollowerRelay, IpcLimits, IpcMessage, IpcSettings, IpcWriter,
};
use crate::remotewire::{FramedRead, PeerCaps};

const LOG_CATEGORY: &str = "ipcpipelinesink";

#[derive(Debug)]
struct SinkLink {
    writer: Arc<AsyncMutex<IpcWriter>>,
    failure: Arc<Mutex<Option<String>>>,
    ended: Arc<AtomicBool>,
    reader: JoinHandle<()>,
    tasks: Vec<JoinHandle<()>>,
    relay: Option<FollowerRelay>,
}

impl Drop for SinkLink {
    fn drop(&mut self) {
        self.reader.abort();
        for task in &self.tasks {
            task.abort();
        }
    }
}

#[derive(Debug, Default)]
pub struct IpcPipelineSink {
    settings: IpcSettings,
    state: Option<StateController>,
    seeks: Option<SeekController>,
    path_latency: Option<PathLatency>,
    progress: Option<PipelineProgress>,
    played: Arc<Mutex<Option<SinkPosition>>>,
    bus: Option<BusHandle>,
    caps: PeerCaps,
    link: Option<SinkLink>,
}

type SeekAnswerQueue = UnboundedSender<(u32, Result<SeekTicket, SeekRefusal>)>;

async fn answer_seeks(
    writer: Arc<AsyncMutex<IpcWriter>>,
    mut seeks: UnboundedReceiver<(u32, Result<SeekTicket, SeekRefusal>)>,
) {
    while let Some((id, ticket)) = seeks.recv().await {
        let outcome = match ticket {
            Ok(ticket) => ticket.wait().await,
            Err(refusal) => SeekOutcome::Refused(refusal),
        };
        let answer = IpcMessage::SeekAnswer { id, outcome };
        if writer.lock().await.send(&answer).await.is_err() {
            return;
        }
    }
}

fn stream_failure() -> G2gError {
    G2gError::Network(NetworkFailure::Stream)
}

struct PeerReader {
    reader: OwnedReadHalf,
    limits: IpcLimits,
    follower_state: Option<StateController>,
    seeks: Option<SeekController>,
    seek_answers: SeekAnswerQueue,
    played: Arc<Mutex<Option<SinkPosition>>>,
    bus: Option<BusHandle>,
    failure: Arc<Mutex<Option<String>>>,
    ended: Arc<AtomicBool>,
}

const CONTROLLER_ONLY: &str =
    "the peer sent a state change or a seek, which only the controlling pipeline may do";
const FOLLOWER_ONLY: &str =
    "the peer sent a bus message or a position, which only a follower pipeline may do";

impl PeerReader {
    async fn read_until_failure(mut self) {
        let Some(reason) = self.first_failure().await else {
            return;
        };
        g2g_error!(Target::category(LOG_CATEGORY), "{reason}");
        if let Some(bus) = &self.bus {
            bus.try_post(BusMessage::Error(stream_failure()));
        }
        if let Ok(mut failure) = self.failure.lock() {
            *failure = Some(reason);
        }
    }

    async fn first_failure(&mut self) -> Option<String> {
        let mut framed = FramedRead::default();
        let mut rate = ControlRate::new();
        loop {
            let message =
                match ipcchannel::receive(&mut self.reader, &mut framed, &self.limits).await {
                    Ok(Some(message)) => message,
                    Ok(None) if self.ended.load(Ordering::Acquire) => return None,
                    Ok(None) => {
                        return Some("the peer closed the link before the end of stream".into())
                    }
                    Err(_) => return Some("the peer sent a malformed or oversized message".into()),
                };
            if rate.admit(&self.limits).is_err() {
                return Some("the peer exceeded max-control-rate".into());
            }
            match message {
                IpcMessage::Error(text) => {
                    return Some(format!("the peer pipeline failed: {text:?}"))
                }
                IpcMessage::State(state) => {
                    let Some(controller) = &self.follower_state else {
                        return Some(CONTROLLER_ONLY.into());
                    };
                    controller.set_state(state);
                }
                IpcMessage::Seek { .. } if self.follower_state.is_none() => {
                    return Some(CONTROLLER_ONLY.into());
                }
                IpcMessage::Seek { id, seek } => {
                    let ticket = match &self.seeks {
                        Some(seeks) => Ok(seeks.seek_relayed(id, seek)),
                        None => Err(SeekRefusal::NothingSeekable),
                    };
                    if self.seek_answers.send((id, ticket)).is_err() {
                        return Some("the seek answers stopped".into());
                    }
                }
                IpcMessage::Bus(_) | IpcMessage::Position(_) if self.follower_state.is_some() => {
                    return Some(FOLLOWER_ONLY.into());
                }
                IpcMessage::Bus(message) => {
                    if let Some(bus) = &self.bus {
                        bus.try_post(message);
                    }
                }
                IpcMessage::Position(ns) => {
                    if let Some(played) = self.played.lock().ok().and_then(|played| played.clone())
                    {
                        played.set(ns);
                    }
                }
                IpcMessage::Data(_)
                | IpcMessage::Latency(_)
                | IpcMessage::SeekAnswer { .. }
                | IpcMessage::Duration(_) => {
                    return Some(
                        "the peer sent a sink data, latency, a duration or a seek answer".into(),
                    );
                }
            }
        }
    }
}

impl IpcPipelineSink {
    pub fn new(fdin: i32, fdout: i32) -> Self {
        let mut sink = Self::default();
        sink.settings.fds = ipcchannel::IpcFds { fdin, fdout };
        sink
    }

    fn ensure_link(&mut self) -> Result<(), G2gError> {
        if self.link.is_some() {
            return Ok(());
        }
        let connection = ipcchannel::connect(self.settings.fds)?;
        let follower_state = self
            .state
            .clone()
            .filter(|state| ipcchannel::follows(Some(state)));
        let failure = Arc::new(Mutex::new(None));
        let ended = Arc::new(AtomicBool::new(false));
        let (seek_answers, queued_seeks) = unbounded_channel();
        let mut tasks = Vec::from([tokio::spawn(answer_seeks(
            Arc::clone(&connection.writer),
            queued_seeks,
        ))]);
        let relay = if follower_state.is_none() {
            tasks.push(ipcchannel::spawn_state_relay(
                Arc::clone(&connection.writer),
                self.state.clone(),
            ));
            None
        } else {
            let copies = self.bus.as_ref().and_then(BusHandle::subscribe);
            Some(ipcchannel::spawn_follower_relay(
                Arc::clone(&connection.writer),
                copies,
                None,
            ))
        };
        let reader = PeerReader {
            reader: connection.reader,
            limits: self.settings.limits,
            follower_state,
            seeks: self.seeks.clone(),
            seek_answers,
            played: Arc::clone(&self.played),
            bus: self.bus.clone(),
            failure: Arc::clone(&failure),
            ended: Arc::clone(&ended),
        };
        self.link = Some(SinkLink {
            writer: connection.writer,
            failure,
            ended,
            reader: tokio::spawn(reader.read_until_failure()),
            tasks,
            relay,
        });
        Ok(())
    }

    async fn await_follower_end(&mut self) -> Result<(), G2gError> {
        let link = self.link.as_mut().ok_or(G2gError::NotConfigured)?;
        // the follower closes the link after its run ends and its relay drains
        let _ = (&mut link.reader).await;
        match self.peer_failure() {
            Some(reason) => {
                g2g_error!(Target::category(LOG_CATEGORY), "{reason}");
                Err(stream_failure())
            }
            None => Ok(()),
        }
    }

    fn peer_failure(&self) -> Option<String> {
        let link = self.link.as_ref()?;
        link.failure.lock().ok()?.clone()
    }

    async fn deliver(&mut self, packet: PipelinePacket) -> Result<(), G2gError> {
        let link = self.link.as_ref().ok_or(G2gError::NotConfigured)?;
        if let (PipelinePacket::Eos, Some(relay)) = (&packet, &link.relay) {
            // the controller stops reading at the end of stream
            relay.flush().await;
        }
        let mut writer = link.writer.lock().await;
        if ipcchannel::follows(self.state.as_ref()) {
            writer.send_duration(self.progress.as_ref()).await?;
        } else {
            // the follower parks its sinks until its state arrives, so data sent first fills its links
            writer.send_state(self.state.as_ref()).await?;
        }
        // the far side fixes its liveness when it folds latency, which follows its first caps
        let path_latency = self.path_latency.as_ref().map(PathLatency::current);
        writer
            .send_latency(path_latency.unwrap_or(LatencyReport::ZERO))
            .await?;
        if let Some(caps) = self.caps.take_unsent() {
            writer
                .send(&IpcMessage::Data(PipelinePacket::CapsChanged(caps)))
                .await?;
        }
        if matches!(packet, PipelinePacket::Eos) {
            link.ended.store(true, Ordering::Release);
        }
        writer.send(&IpcMessage::Data(packet)).await
    }
}

impl AsyncElement for IpcPipelineSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::AcceptsAny
    }

    fn input_domains(&self) -> DomainSet {
        ENCODABLE_DOMAINS
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        // a follower's sink is gated until its state arrives, so the link opens before any frame
        self.ensure_link()?;
        self.caps.set_current(absolute_caps.clone());
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn set_state_controller(&mut self, state: StateController) {
        self.state = Some(state);
    }

    fn relay_seeks(&mut self, app: SeekController) {
        self.seeks = Some(app);
    }

    fn configure_path_latency(&mut self, path: PathLatency) {
        self.path_latency = Some(path);
    }

    fn set_progress(&mut self, progress: PipelineProgress) {
        self.progress = Some(progress);
    }

    fn adopt_position(&mut self, position: SinkPosition) -> Option<SinkPosition> {
        if ipcchannel::follows(self.state.as_ref()) {
            return Some(position);
        }
        if let Ok(mut played) = self.played.lock() {
            *played = Some(position);
        }
        None
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if let Some(reason) = self.peer_failure() {
                g2g_error!(Target::category(LOG_CATEGORY), "{reason}");
                return Err(stream_failure());
            }
            if let PipelinePacket::CapsChanged(caps) = packet {
                self.caps.set_current(caps);
                return Ok(());
            }
            let ends = matches!(packet, PipelinePacket::Eos);
            self.deliver(packet).await?;
            if ends && !ipcchannel::follows(self.state.as_ref()) {
                self.await_follower_end().await?;
            }
            Ok(())
        })
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "IPC pipeline sink",
            "Sink",
            "Sends its stream to a pipeline running in another process over a file descriptor",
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
}

impl PadTemplates for IpcPipelineSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink_any()])
    }
}
