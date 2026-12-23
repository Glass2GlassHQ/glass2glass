// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::cell::RefCell;
use core::fmt;
use core::future::Future;
use core::pin::Pin;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use core::task::{ready, Context, Poll};

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use g2g_core::element::{BoxFuture, DynAsyncElement};
use g2g_core::fanout::{
    DynMultiOutputSource, MultiOutputSink, MultiOutputSinkExt, MultiOutputSource,
};
use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::runtime::{
    apply_props, join_until_error, link, select2, ContentKeyStore, DynMultiOutputElement,
    DynSourceLoop, Either, ParseError, Registry, SenderSink, UriError, UriFanout, UriFanoutHead,
    UriFanoutPort,
};
use g2g_core::stream::StreamType;
use g2g_core::{
    g2g_error, g2g_info, Caps, G2gError, HardwareError, OutputSink, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, PushOutcome, RunningProperties, Segment,
};

use crate::fallbacksrc::finish_ports;
use crate::gaplesssrc::{running_end_ns, FrameEnds};
use crate::scte35::shift_splice_info;
use crate::splitmuxsrc::same_stream;

const BYTES_AHEAD_OF_DEMUXER: usize = 4;

/// The fan-out behind `uriplaylistbin`: the streams of the first URI, each carried on by the
/// same stream of every later URI. `iterations` of 0 repeats the list without end.
pub fn uri_playlist_fanout(
    registry: &Registry,
    uris: &[String],
    iterations: u32,
) -> Result<UriFanout, ParseError> {
    let first_uri = uris
        .first()
        .ok_or_else(|| ParseError::Uri("the playlist has no URI".to_string()))?;
    let registry = Arc::new(registry.clone());
    let first = PlaylistItem::open(&registry, first_uri)?;
    let ports = first.ports.clone();
    let source = UriPlaylistSrc {
        registry: registry.clone(),
        uris: uris.to_vec(),
        iterations,
        ports: ports.clone(),
        first: Some(first),
        position: Arc::default(),
        log_name: LogName::new(),
    };
    let uris = uris.to_vec();
    Ok(UriFanout {
        head: UriFanoutHead::FanoutSource {
            source: Box::new(source),
            rebuild: Box::new(move || {
                match uri_playlist_fanout(&registry, &uris, iterations).map(|fanout| fanout.head) {
                    Ok(UriFanoutHead::FanoutSource { source, .. }) => Ok(source),
                    _ => Err(UriError::Unreadable),
                }
            }),
        },
        ports,
        other_sources: Vec::new(),
    })
}

enum ItemReader {
    Demuxed {
        source: Box<dyn DynSourceLoop>,
        demux: Box<dyn DynMultiOutputElement>,
    },
    SingleStream {
        source: Box<dyn DynSourceLoop>,
        framer: Option<Box<dyn DynAsyncElement>>,
    },
    Session(Box<dyn DynMultiOutputSource>),
}

struct ItemPart {
    reader: ItemReader,
    ports: usize,
}

// the graph holds no node for an item's source and demuxer, so the runtime cannot join their content keys
fn share_content_keys(
    source: &mut Box<dyn DynSourceLoop>,
    slot: Option<&mut Option<ContentKeyStore>>,
) {
    if let Some(slot) = slot {
        *slot = source.share_content_keys();
    }
}

struct PlaylistItem {
    // one for each source, as separate audio has
    parts: Vec<ItemPart>,
    // the ports of every part, in their order
    ports: Vec<UriFanoutPort>,
}

impl PlaylistItem {
    fn open(registry: &Registry, uri: &str) -> Result<Self, ParseError> {
        for hook in registry.uri_fanout_hooks() {
            let Some(mut fanout) = hook(registry, uri)? else {
                continue;
            };
            let other_sources = core::mem::take(&mut fanout.other_sources);
            let mut parts = Vec::new();
            let mut ports = Vec::new();
            for fanout in core::iter::once(fanout).chain(other_sources) {
                let reader = match fanout.head {
                    UriFanoutHead::Demux {
                        mut source,
                        mut demux,
                        ..
                    } => {
                        share_content_keys(&mut source, demux.content_key_slot());
                        ItemReader::Demuxed { source, demux }
                    }
                    UriFanoutHead::FanoutSource { source, .. } => ItemReader::Session(source),
                };
                parts.push(ItemPart {
                    reader,
                    ports: fanout.ports.len(),
                });
                ports.extend(fanout.ports);
            }
            return Ok(Self { parts, ports });
        }
        Self::open_single_stream(registry, uri)
    }

    fn open_single_stream(registry: &Registry, uri: &str) -> Result<Self, ParseError> {
        let built = registry
            .build_uri_source(uri)
            .map_err(|error| ParseError::Uri(alloc::format!("{uri}: {error:?}")))?;
        let listed = match built.source.get_property("location") {
            Some(PropValue::Str(location)) => registry.container_streams(&location, &built.caps),
            _ => None,
        };
        let container_stream = listed.and_then(|listed| listed.streams.into_iter().next());
        let framed = match container_stream {
            Some(stream) => Some((stream.demux, stream.props, stream.caps)),
            None => registry
                .parser_name(&built.caps)
                .map(|parser| (parser, Vec::new(), built.caps.clone())),
        };
        let (mut framer, caps) = match framed {
            Some((name, props, caps)) => {
                let mut framer = registry
                    .make_element(name)
                    .ok_or_else(|| ParseError::UnknownElement(name.to_string()))?;
                apply_props(&mut framer, name, &props)?;
                (Some(framer), caps)
            }
            None => (None, built.caps),
        };
        if matches!(caps, Caps::ByteStream { .. }) {
            return Err(ParseError::no_decode_chain(&caps));
        }
        let mut source = built.source;
        let key_slot = framer.as_mut().and_then(|framer| framer.content_key_slot());
        share_content_keys(&mut source, key_slot);
        Ok(Self {
            parts: Vec::from([ItemPart {
                reader: ItemReader::SingleStream { source, framer },
                ports: 1,
            }]),
            ports: Vec::from([UriFanoutPort {
                stream_type: StreamType::of(&caps),
                caps,
                has_clean_aperture: built.has_clean_aperture,
            }]),
        })
    }

    async fn play(
        self,
        output: PlaylistOutput<'_>,
        playlist_ports: &[Option<usize>],
    ) -> Result<(), G2gError> {
        let output = RefCell::new(output);
        let mut playing: Vec<BoxFuture<'_, Result<(), G2gError>>> = Vec::new();
        let mut first_port = 0;
        for part in self.parts {
            let end_port = first_port + part.ports;
            let mut sink = ItemSink {
                output: &output,
                playlist_ports: playlist_ports[first_port..end_port].to_vec(),
                placed: false,
                push_begun: false,
            };
            let streams = &self.ports[first_port..end_port];
            playing.push(Box::pin(async move {
                sink.announce(streams).await?;
                part.reader.play(&mut sink).await
            }));
            first_port = end_port;
        }
        join_until_error(playing).await?;
        Ok(())
    }
}

impl ItemReader {
    async fn play(self, out: &mut ItemSink<'_, '_>) -> Result<(), G2gError> {
        match self {
            ItemReader::Session(mut source) => {
                source.run(out).await?;
            }
            ItemReader::SingleStream {
                mut source,
                framer: None,
            } => {
                let caps = source.intercept_caps().await?;
                source.configure_pipeline(&caps)?;
                source.run(&mut SinglePort { out }).await?;
            }
            ItemReader::SingleStream {
                source,
                framer: Some(framer),
            } => {
                let single_port = SinglePort { out };
                feed(
                    source,
                    FramedPort {
                        framer,
                        single_port,
                    },
                )
                .await?;
            }
            ItemReader::Demuxed { source, demux } => {
                feed(source, DemuxedPorts { demux, out }).await?;
            }
        }
        Ok(())
    }
}

trait ByteConsumer {
    fn configure(&mut self, caps: &Caps) -> Result<(), G2gError>;
    async fn take(&mut self, packet: PipelinePacket) -> Result<(), G2gError>;
}

struct DemuxedPorts<'a, 's, 'o> {
    demux: Box<dyn DynMultiOutputElement>,
    out: &'a mut ItemSink<'s, 'o>,
}

impl ByteConsumer for DemuxedPorts<'_, '_, '_> {
    fn configure(&mut self, caps: &Caps) -> Result<(), G2gError> {
        self.demux.configure_pipeline(caps).map(|_| ())
    }

    async fn take(&mut self, packet: PipelinePacket) -> Result<(), G2gError> {
        self.demux.process(packet, self.out).await
    }
}

struct FramedPort<'a, 's, 'o> {
    framer: Box<dyn DynAsyncElement>,
    single_port: SinglePort<'a, 's, 'o>,
}

impl ByteConsumer for FramedPort<'_, '_, '_> {
    fn configure(&mut self, caps: &Caps) -> Result<(), G2gError> {
        self.framer.configure_pipeline(caps).map(|_| ())
    }

    async fn take(&mut self, packet: PipelinePacket) -> Result<(), G2gError> {
        self.framer.process(packet, &mut self.single_port).await
    }
}

async fn feed(
    mut source: Box<dyn DynSourceLoop>,
    mut consumer: impl ByteConsumer,
) -> Result<(), G2gError> {
    let caps = source.intercept_caps().await?;
    source.configure_pipeline(&caps)?;
    consumer.configure(&caps)?;
    let (sender, receiver) = link(BYTES_AHEAD_OF_DEMUXER);
    let mut bytes = SenderSink::new(sender);
    let mut consuming = core::pin::pin!(async {
        consumer
            .take(PipelinePacket::Segment(Segment::new()))
            .await?;
        while let Some(packet) = receiver.recv().await {
            let ends = matches!(packet, PipelinePacket::Eos);
            consumer.take(packet).await?;
            if ends {
                break;
            }
        }
        Ok::<(), G2gError>(())
    });
    match select2(source.run(&mut bytes), consuming.as_mut()).await {
        Either::Left(read) => {
            read?;
            consuming.await
        }
        Either::Right(consumed) => consumed,
    }
}

struct PortTimeline {
    caps: Caps,
    // downstream was sent `caps`
    caps_sent: bool,
    // the segment downstream has
    segment: Segment,
    frame_ends: FrameEnds,
    frames: u64,
    // how far this port's timestamps ran ahead of its running time at an item's first frame
    pts_ahead_ns: i64,
    // what the current item's timestamps are moved by, fixed once its first frame is out
    shift_ns: i64,
    item_has_frames: bool,
}

impl PortTimeline {
    fn new(port: &UriFanoutPort) -> Self {
        Self {
            caps: port.caps.clone(),
            caps_sent: false,
            segment: Segment::new(),
            frame_ends: FrameEnds::default(),
            frames: 0,
            pts_ahead_ns: 0,
            shift_ns: 0,
            item_has_frames: false,
        }
    }
}

struct PlaylistTimeline {
    ports: Vec<PortTimeline>,
    // running time the current item starts at, `None` while the first item keeps its own segments
    item_start_ns: Option<u64>,
    // latest running time any port has reached
    end_ns: u64,
}

impl PlaylistTimeline {
    fn new(ports: &[UriFanoutPort]) -> Self {
        Self {
            ports: ports.iter().map(PortTimeline::new).collect(),
            item_start_ns: None,
            end_ns: 0,
        }
    }

    fn frames(&self) -> u64 {
        self.ports.iter().map(|port| port.frames).sum()
    }

    // every port of an item starts together, after the longest port of the item before it
    async fn start_next_item(&mut self, out: &mut dyn MultiOutputSink) -> Result<(), G2gError> {
        self.item_start_ns = Some(self.end_ns);
        for port in 0..self.ports.len() {
            let timeline = &mut self.ports[port];
            timeline.frame_ends.start_stream();
            timeline.item_has_frames = false;
            let opening = self.place_segment(port, Segment::new());
            out.push_to(port, PipelinePacket::Segment(opening)).await?;
        }
        Ok(())
    }

    fn place_segment(&mut self, port: usize, segment: Segment) -> Segment {
        let timeline = &mut self.ports[port];
        let placed = match self.item_start_ns {
            None => segment,
            Some(item_start_ns) => {
                let base = item_start_ns.saturating_add(segment.base);
                if !timeline.item_has_frames {
                    let start = base.saturating_add_signed(timeline.pts_ahead_ns);
                    timeline.shift_ns = start as i64 - segment.start as i64;
                }
                let shift_ns = timeline.shift_ns;
                let start = segment.start.saturating_add_signed(shift_ns);
                Segment {
                    base,
                    start,
                    stop: segment
                        .stop
                        .map(|stop| stop.saturating_add_signed(shift_ns)),
                    position: segment.position.saturating_add_signed(shift_ns),
                    ..segment
                }
            }
        };
        timeline.segment = placed;
        placed
    }

    // `None` for a packet downstream does not get
    fn place(
        &mut self,
        port: usize,
        packet: PipelinePacket,
    ) -> Result<Option<PipelinePacket>, G2gError> {
        Ok(match packet {
            PipelinePacket::Eos => None,
            PipelinePacket::CapsChanged(caps) => {
                let timeline = &mut self.ports[port];
                let known = timeline.caps_sent && timeline.caps == caps;
                timeline.caps = caps.clone();
                timeline.caps_sent = true;
                (!known).then_some(PipelinePacket::CapsChanged(caps))
            }
            PipelinePacket::Segment(segment) => {
                let before = self.ports[port].segment;
                let placed = self.place_segment(port, segment);
                (placed != before).then_some(PipelinePacket::Segment(placed))
            }
            PipelinePacket::DataFrame(mut frame) => {
                let timeline = &mut self.ports[port];
                let shift_ns = timeline.shift_ns;
                if !timeline.item_has_frames {
                    timeline.item_has_frames = true;
                    timeline.pts_ahead_ns =
                        timeline.segment.start as i64 - timeline.segment.base as i64;
                }
                if let Some(pts_ns) = frame.timing.pts() {
                    frame.timing.pts_ns = pts_ns.saturating_add_signed(shift_ns);
                    let end_ns = timeline.frame_ends.end_of(&frame, Some(&timeline.caps));
                    self.end_ns = self.end_ns.max(running_end_ns(&timeline.segment, end_ns));
                }
                frame
                    .timing
                    .map_dts(|dts_ns| dts_ns.saturating_add_signed(shift_ns));
                // every item numbers its frames from zero
                frame.sequence = timeline.frames;
                timeline.frames += 1;
                Some(PipelinePacket::DataFrame(frame))
            }
            PipelinePacket::Gap {
                pts_ns,
                duration_ns,
            } => Some(PipelinePacket::Gap {
                pts_ns: pts_ns.saturating_add_signed(self.ports[port].shift_ns),
                duration_ns,
            }),
            PipelinePacket::SpliceInfo(mut cue) => {
                shift_splice_info(&mut cue, i128::from(self.ports[port].shift_ns))?;
                Some(PipelinePacket::SpliceInfo(cue))
            }
            other => Some(other),
        })
    }
}

struct PlaylistOutput<'o> {
    out: &'o mut dyn MultiOutputSink,
    timeline: &'o mut PlaylistTimeline,
}

struct ItemSink<'s, 'o> {
    // the parts of an item push to it in turn
    output: &'s RefCell<PlaylistOutput<'o>>,
    // the playlist port each port of the part continues, `None` for a stream the first item lacks
    playlist_ports: Vec<Option<usize>>,
    // the packet in the caller's slot is already on the playlist's timeline, so a re-poll leaves it alone
    placed: bool,
    push_begun: bool,
}

impl ItemSink<'_, '_> {
    // a source without a demuxer sends no caps ahead of its first frame
    async fn announce(&mut self, streams: &[UriFanoutPort]) -> Result<(), G2gError> {
        for (index, stream) in streams.iter().enumerate() {
            let changes_codec = self.playlist_ports[index].is_some_and(|port| {
                let output = self.output.borrow();
                !same_stream(&output.timeline.ports[port].caps, &stream.caps)
            });
            if changes_codec {
                let caps = PipelinePacket::CapsChanged(stream.caps.clone());
                self.push_to(index, caps).await?;
            }
        }
        Ok(())
    }
}

impl MultiOutputSink for ItemSink<'_, '_> {
    fn begin_push_to(&mut self, _port: usize) {
        self.placed = false;
        self.push_begun = false;
    }

    fn poll_push_to(
        &mut self,
        cx: &mut Context<'_>,
        port: usize,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        let Some(port) = self.playlist_ports[port] else {
            packet.take();
            return Poll::Ready(Ok(PushOutcome::Accepted));
        };
        let PlaylistOutput { out, timeline } = &mut *self.output.borrow_mut();
        if !self.placed {
            let taken = packet.take().expect("poll_push without a packet");
            *packet = timeline.place(port, taken)?;
            if packet.is_none() {
                return Poll::Ready(Ok(PushOutcome::Accepted));
            }
            self.placed = true;
        }
        // `MultiOutputSink` tracks one push at a time, so a push starts once its port has room for it
        if !self.push_begun {
            ready!(out.poll_port_ready(cx, port))?;
            out.begin_push_to(port);
            self.push_begun = true;
        }
        out.poll_push_to(cx, port, packet)
    }

    fn poll_port_ready(&mut self, cx: &mut Context<'_>, port: usize) -> Poll<Result<(), G2gError>> {
        match self.playlist_ports[port] {
            Some(port) => self.output.borrow_mut().out.poll_port_ready(cx, port),
            None => Poll::Ready(Ok(())),
        }
    }

    fn port_count(&self) -> usize {
        self.playlist_ports.len()
    }
}

struct SinglePort<'a, 's, 'o> {
    out: &'a mut ItemSink<'s, 'o>,
}

impl OutputSink for SinglePort<'_, '_, '_> {
    fn begin_push(&mut self) {
        self.out.begin_push_to(0);
    }

    fn poll_push(
        &mut self,
        cx: &mut Context<'_>,
        packet: &mut Option<PipelinePacket>,
    ) -> Poll<Result<PushOutcome, G2gError>> {
        self.out.poll_push_to(cx, 0, packet)
    }
}

const CURRENT_ITERATION: &str = "current-iteration";
const CURRENT_URI_INDEX: &str = "current-uri-index";

#[derive(Debug, Default)]
struct PlaylistPosition {
    iteration: AtomicU32,
    uri_index: AtomicUsize,
}

impl RunningProperties for PlaylistPosition {
    fn set_property(&self, name: &str, _value: PropValue) -> Result<(), PropError> {
        match self.get_property(name) {
            Some(_) => Err(PropError::ReadOnly),
            None => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        let value = match name {
            CURRENT_ITERATION => u64::from(self.iteration.load(Ordering::Relaxed)),
            CURRENT_URI_INDEX => self.uri_index.load(Ordering::Relaxed) as u64,
            _ => return None,
        };
        Some(PropValue::Uint(value))
    }
}

static URI_PLAYLIST_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        CURRENT_ITERATION,
        PropKind::Uint,
        "which time over the list is being played, from 0, and always 0 when iterations is 0",
    )
    .read_only(),
    PropertySpec::new(
        CURRENT_URI_INDEX,
        PropKind::Uint,
        "the place in uris of the item being played, from 0",
    )
    .read_only(),
];

/// Plays the streams of a list of URIs one after the other as one continuous timeline.
pub struct UriPlaylistSrc {
    registry: Arc<Registry>,
    uris: Vec<String>,
    iterations: u32,
    ports: Vec<UriFanoutPort>,
    first: Option<PlaylistItem>,
    position: Arc<PlaylistPosition>,
    log_name: LogName,
}

impl fmt::Debug for UriPlaylistSrc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UriPlaylistSrc")
            .field("uris", &self.uris)
            .field("iterations", &self.iterations)
            .field("ports", &self.ports)
            .finish_non_exhaustive()
    }
}

// text is not decoded, so only the same format can follow it
fn continues_port(port: &UriFanoutPort, item: &UriFanoutPort) -> bool {
    port.stream_type == item.stream_type
        && (port.stream_type != StreamType::Text || port.caps == item.caps)
}

impl UriPlaylistSrc {
    fn playlist_ports(
        &self,
        uri: &str,
        item: &[UriFanoutPort],
    ) -> Result<Vec<Option<usize>>, G2gError> {
        let mut playlist_ports = alloc::vec![None; item.len()];
        for (port, stream) in self.ports.iter().enumerate() {
            let mut candidates: Vec<usize> = (0..item.len())
                .filter(|&candidate| playlist_ports[candidate].is_none())
                .filter(|&candidate| continues_port(stream, &item[candidate]))
                .collect();
            candidates.sort_by_key(|&candidate| !same_stream(&stream.caps, &item[candidate].caps));
            let continued = candidates.first().copied();
            let Some(continued) = continued else {
                g2g_error!(
                    self,
                    "{uri} has no {} stream to follow the first item's",
                    stream.caps.to_gst_string()
                );
                return Err(G2gError::CapsMismatch);
            };
            playlist_ports[continued] = Some(port);
        }
        Ok(playlist_ports)
    }

    fn open(&self, uri: &str) -> Result<PlaylistItem, G2gError> {
        PlaylistItem::open(&self.registry, uri).map_err(|error| {
            g2g_error!(self, "cannot play {uri}: {error}");
            G2gError::Hardware(HardwareError::Io(0))
        })
    }
}

impl MultiOutputSource for UriPlaylistSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    fn output_count(&self) -> usize {
        self.ports.len()
    }

    fn output_caps(&self, output: usize) -> Result<Caps, G2gError> {
        self.ports
            .get(output)
            .map(|port| port.caps.clone())
            .ok_or(G2gError::NotConfigured)
    }

    fn properties(&self) -> &'static [PropertySpec] {
        URI_PLAYLIST_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        self.position.set_property(name, value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        self.position.get_property(name)
    }

    fn running_properties(&self) -> Option<Arc<dyn RunningProperties>> {
        Some(self.position.clone())
    }

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn MultiOutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            let mut timeline = PlaylistTimeline::new(&self.ports);
            let mut first = self.first.take();
            let mut iteration = 0u32;
            while self.iterations == 0 || iteration < self.iterations {
                for (index, uri) in self.uris.iter().enumerate() {
                    let item = match first.take() {
                        Some(item) => item,
                        None => {
                            let item = self.open(uri)?;
                            timeline.start_next_item(out).await?;
                            item
                        }
                    };
                    g2g_info!(self, "iteration {iteration}, item {index}: {uri}");
                    if self.iterations > 0 {
                        self.position.iteration.store(iteration, Ordering::Relaxed);
                    }
                    self.position.uri_index.store(index, Ordering::Relaxed);
                    let frames_before = timeline.frames();
                    let playlist_ports = self.playlist_ports(uri, &item.ports)?;
                    let output = PlaylistOutput {
                        out: &mut *out,
                        timeline: &mut timeline,
                    };
                    item.play(output, &playlist_ports)
                        .await
                        .inspect_err(|error| {
                            g2g_error!(self, "{uri} failed: {error:?}");
                        })?;
                    // an endless playlist of files without a frame never yields to the executor
                    if timeline.frames() == frames_before {
                        g2g_error!(self, "{uri} has no frame to play");
                        return Err(G2gError::CapsMismatch);
                    }
                }
                // an endless playlist can outlast the counter
                iteration = iteration.wrapping_add(1);
            }
            finish_ports(out, timeline.frames()).await
        })
    }
}

impl LogSource for UriPlaylistSrc {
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
