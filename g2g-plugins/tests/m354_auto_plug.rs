// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! M354: domain-converter auto-plug. `auto_plug_domain_converters` splices a
//! memory-domain converter onto any edge whose producer and consumer cannot agree
//! on a domain, the structural complement to the M351/M352 in-band negotiation
//! (which settles a shared domain when one exists). The mechanism tests use fake
//! elements + a fake converter (domains are declarative, so no GPU is needed),
//! so they run in CI. The hardware test (`nvenc` feature) proves the real CUDA
//! path on the 3060.

use core::future::Future;
use core::pin::Pin;
use std::boxed::Box;
use std::sync::{Arc, Mutex};

use g2g_core::memory::{DomainSet, GpuDevice, GpuVendor};
use g2g_core::runtime::{auto_plug_domain_converters, run_graph, GraphNode, SourceLoop};
use g2g_core::{
    AsyncElement, Caps, CapsConstraint, CapsSet, ConfigureOutcome, Dim, Frame, FrameTiming,
    G2gError, Graph, MemoryDomainKind, NodeId, OutputSink, PipelineClock, PipelinePacket, Rate,
    RawVideoFormat,
};
use g2g_plugins::capsfilter::CapsFilter;
use g2g_plugins::deinterlace::{Deinterlace, DeinterlaceMode};
use g2g_plugins::identity::IdentityTransform;

struct NullClock;
impl PipelineClock for NullClock {
    fn now_ns(&self) -> u64 {
        0
    }
}

fn nv12() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Nv12,
        width: Dim::Fixed(8),
        height: Dim::Fixed(8),
        framerate: Rate::Fixed(30 << 16),
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

fn nv12_any() -> CapsSet {
    CapsSet::one(Caps::RawVideo {
        format: RawVideoFormat::Nv12,
        width: Dim::Any,
        height: Dim::Any,
        framerate: Rate::Any,
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    })
}

fn frame(seq: u64) -> PipelinePacket {
    PipelinePacket::DataFrame(Frame::from_system_bytes(
        vec![seq as u8],
        FrameTiming::default(),
        seq,
    ))
}

/// Fake source emitting `count` frames, advertising `domains` as what it can
/// deliver into (a single domain, or the pair a GPU decoder that can also
/// download offers).
struct FakeSource {
    count: u32,
    domains: DomainSet,
}

impl FakeSource {
    /// The plain system-memory source, the default shape.
    fn system(count: u32) -> Self {
        Self {
            count,
            domains: DomainSet::only(MemoryDomainKind::System),
        }
    }
}

impl SourceLoop for FakeSource {
    type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(nv12()))
    }
    fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }
    fn output_domains(&self) -> DomainSet {
        self.domains
    }
    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            for seq in 0..self.count as u64 {
                out.push(frame(seq)).await?;
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(self.count as u64)
        })
    }
}

/// Fake converter: a pass-through that *declares* it emits `emits`, so a
/// downstream domain-strict consumer is satisfied. The runtime frame is left as
/// it is (domains are declarative for the splice decision; the real CUDA copy is
/// the hardware test's job).
struct FakeConverter {
    emits: MemoryDomainKind,
}

impl AsyncElement for FakeConverter {
    type ProcessFuture<'a> = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>;

    fn intercept_caps(&self, upstream: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream.clone())
    }
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(nv12_any())
    }
    fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }
    fn output_memory(&self) -> MemoryDomainKind {
        self.emits
    }
    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            match packet {
                PipelinePacket::Eos => {}
                other => {
                    out.push(other).await?;
                }
            }
            Ok(())
        })
    }
}

/// Sink with a domain requirement; counts the frames it receives.
struct DomainSink {
    requires: DomainSet,
    seen: Arc<Mutex<u64>>,
}

impl AsyncElement for DomainSink {
    type ProcessFuture<'a> = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>;

    fn intercept_caps(&self, upstream: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream.clone())
    }
    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(nv12_any())
    }
    fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }
    fn input_domains(&self) -> DomainSet {
        self.requires
    }
    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if matches!(packet, PipelinePacket::DataFrame(_)) {
                *self.seen.lock().unwrap() += 1;
            }
            Ok(())
        })
    }
}

/// Fake factory: the three pairs the real CUDA factory covers, an upload into
/// CUDA, a CUDA -> GPU-texture bridge, and a download.
fn fake_factory(
    from: MemoryDomainKind,
    to: MemoryDomainKind,
    _device: Option<GpuDevice>,
) -> Option<GraphNode> {
    match (from, to) {
        (MemoryDomainKind::System, MemoryDomainKind::Cuda) => {
            Some(GraphNode::element(FakeConverter {
                emits: MemoryDomainKind::Cuda,
            }))
        }
        (MemoryDomainKind::Cuda, MemoryDomainKind::WgpuTexture) => {
            Some(GraphNode::element(FakeConverter {
                emits: MemoryDomainKind::WgpuTexture,
            }))
        }
        (MemoryDomainKind::Cuda, MemoryDomainKind::System) => {
            Some(GraphNode::element(FakeConverter {
                emits: MemoryDomainKind::System,
            }))
        }
        _ => None,
    }
}

fn element_name(graph: &Graph<GraphNode>, node: NodeId) -> &'static str {
    graph.element(node).expect("an element").log_category()
}

fn feeder(graph: &Graph<GraphNode>, node: NodeId) -> NodeId {
    graph
        .edges()
        .iter()
        .find(|e| e.dst.node == node)
        .expect("an edge into the node")
        .src
        .node
}

#[tokio::test]
async fn download_goes_after_a_chain_of_capsfilters() {
    let seen = Arc::new(Mutex::new(0u64));
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource {
        count: 3,
        domains: DomainSet::only(MemoryDomainKind::Cuda),
    }));
    let first = g.add_transform(GraphNode::element(CapsFilter::new(nv12())));
    let second = g.add_transform(GraphNode::element(CapsFilter::new(nv12())));
    let snk = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::only(MemoryDomainKind::System),
        seen: Arc::clone(&seen),
    }));
    g.link(src, first).unwrap();
    g.link(first, second).unwrap();
    g.link(second, snk).unwrap();

    let g = auto_plug_domain_converters(g, &fake_factory);
    assert_eq!(g.node_count(), 5, "one converter was spliced");
    let converter = feeder(&g, snk);
    assert_eq!(element_name(&g, converter), "FakeConverter");
    assert_eq!(feeder(&g, converter), second);

    run_graph(g, &NullClock, 4).await.expect("runs");
    assert_eq!(*seen.lock().unwrap(), 3);
}

#[tokio::test]
async fn download_goes_after_an_identity() {
    let seen = Arc::new(Mutex::new(0u64));
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource {
        count: 3,
        domains: DomainSet::only(MemoryDomainKind::Cuda),
    }));
    let identity = g.add_transform(GraphNode::element(IdentityTransform::new()));
    let snk = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::only(MemoryDomainKind::System),
        seen: Arc::clone(&seen),
    }));
    g.link(src, identity).unwrap();
    g.link(identity, snk).unwrap();

    let g = auto_plug_domain_converters(g, &fake_factory);
    let converter = feeder(&g, snk);
    assert_eq!(element_name(&g, converter), "FakeConverter");
    assert_eq!(feeder(&g, converter), identity);

    run_graph(g, &NullClock, 4).await.expect("runs");
    assert_eq!(*seen.lock().unwrap(), 3);
}

#[tokio::test]
async fn capsfilter_hands_the_sink_domain_to_a_multi_domain_producer() {
    let seen = Arc::new(Mutex::new(0u64));
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource {
        count: 3,
        domains: DomainSet::only(MemoryDomainKind::Cuda).with(MemoryDomainKind::System),
    }));
    let filter = g.add_transform(GraphNode::element(CapsFilter::new(nv12())));
    let snk = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::only(MemoryDomainKind::System),
        seen: Arc::clone(&seen),
    }));
    g.link(src, filter).unwrap();
    g.link(filter, snk).unwrap();

    let g = auto_plug_domain_converters(g, &fake_factory);
    assert_eq!(g.node_count(), 3, "the producer can emit System itself");

    let stats = run_graph(g, &NullClock, 4).await.expect("runs");
    let allocation = stats.allocation.expect("the source got a proposal");
    assert_eq!(allocation.domain, MemoryDomainKind::System);
    assert_eq!(*seen.lock().unwrap(), 3);
}

#[tokio::test]
async fn deinterlace_hands_the_sink_domain_to_a_multi_domain_producer() {
    let seen = Arc::new(Mutex::new(0u64));
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource {
        count: 3,
        domains: DomainSet::only(MemoryDomainKind::Cuda).with(MemoryDomainKind::System),
    }));
    let deinterlace = g.add_transform(GraphNode::element(
        Deinterlace::new().with_mode(DeinterlaceMode::Auto),
    ));
    let snk = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::only(MemoryDomainKind::System),
        seen: Arc::clone(&seen),
    }));
    g.link(src, deinterlace).unwrap();
    g.link(deinterlace, snk).unwrap();

    let g = auto_plug_domain_converters(g, &fake_factory);
    assert_eq!(g.node_count(), 3, "the producer can emit System itself");

    let stats = run_graph(g, &NullClock, 4).await.expect("runs");
    let allocation = stats.allocation.expect("the source got a proposal");
    assert_eq!(allocation.domain, MemoryDomainKind::System);
    assert_eq!(*seen.lock().unwrap(), 3);
}

#[tokio::test]
async fn weaving_deinterlace_settles_a_dma_buf_producer_on_system_memory() {
    let seen = Arc::new(Mutex::new(0u64));
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource {
        count: 0,
        domains: DomainSet::only(MemoryDomainKind::DmaBuf).with(MemoryDomainKind::System),
    }));
    let deinterlace = g.add_transform(GraphNode::element(
        Deinterlace::new().with_mode(DeinterlaceMode::Interlaced),
    ));
    let snk = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::ALL,
        seen: Arc::clone(&seen),
    }));
    g.link(src, deinterlace).unwrap();
    g.link(deinterlace, snk).unwrap();

    let g = auto_plug_domain_converters(g, &fake_factory);
    let stats = run_graph(g, &NullClock, 4).await.expect("runs");
    let allocation = stats.allocation.expect("the source got a proposal");
    assert_eq!(allocation.domain, MemoryDomainKind::System);
}

/// A System producer feeding a Cuda-only consumer gets a converter spliced, and
/// the spliced graph negotiates and runs.
#[tokio::test]
async fn splices_converter_on_linear_domain_conflict() {
    let seen = Arc::new(Mutex::new(0u64));
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource::system(4)));
    let snk = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::only(MemoryDomainKind::Cuda),
        seen: Arc::clone(&seen),
    }));
    g.link(src, snk).unwrap();

    let g = auto_plug_domain_converters(g, &fake_factory);
    assert_eq!(
        g.node_count(),
        3,
        "a converter was spliced between source and sink"
    );

    let stats = run_graph(g, &NullClock, 4)
        .await
        .expect("spliced graph runs");
    assert_eq!(stats.frames_consumed, 4);
    assert_eq!(
        *seen.lock().unwrap(),
        4,
        "all frames reached the Cuda-only sink via the converter"
    );
}

fn gpu_transform_into_system_sink(seen: &Arc<Mutex<u64>>) -> Graph<GraphNode> {
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource::system(4)));
    let gpu = g.add_transform(GraphNode::element(FakeConverter {
        emits: MemoryDomainKind::Cuda,
    }));
    let snk = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::only(MemoryDomainKind::System),
        seen: Arc::clone(seen),
    }));
    g.link(src, gpu).unwrap();
    g.link(gpu, snk).unwrap();
    g
}

#[tokio::test]
async fn a_gpu_transform_into_a_system_sink_fails_before_the_first_frame() {
    let seen = Arc::new(Mutex::new(0u64));
    let result = run_graph(gpu_transform_into_system_sink(&seen), &NullClock, 4).await;
    assert!(matches!(result, Err(G2gError::UnsupportedDomain)));
    assert_eq!(*seen.lock().unwrap(), 0, "no frame reached the sink");

    let spliced = auto_plug_domain_converters(gpu_transform_into_system_sink(&seen), &fake_factory);
    run_graph(spliced, &NullClock, 4)
        .await
        .expect("the spliced download satisfies the sink");
    assert_eq!(*seen.lock().unwrap(), 4);
}

/// No conflict, no splice: a System sink leaves the graph untouched.
#[tokio::test]
async fn no_splice_when_domains_agree() {
    let seen = Arc::new(Mutex::new(0u64));
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource::system(3)));
    let snk = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::only(MemoryDomainKind::System),
        seen: Arc::clone(&seen),
    }));
    g.link(src, snk).unwrap();

    let g = auto_plug_domain_converters(g, &fake_factory);
    assert_eq!(g.node_count(), 2, "domains agree, nothing spliced");
    run_graph(g, &NullClock, 4).await.expect("runs");
    assert_eq!(*seen.lock().unwrap(), 3);
}

/// Tee fan-out: only the branch whose consumer conflicts with the (traced-through
/// the tee) producer domain gets a converter; the agreeing branch is untouched.
#[tokio::test]
async fn splices_only_the_conflicting_tee_branch() {
    let cuda_seen = Arc::new(Mutex::new(0u64));
    let sys_seen = Arc::new(Mutex::new(0u64));
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource::system(5)));
    let tee = g.add_tee(2);
    let cuda = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::only(MemoryDomainKind::Cuda),
        seen: Arc::clone(&cuda_seen),
    }));
    let sys = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::only(MemoryDomainKind::System),
        seen: Arc::clone(&sys_seen),
    }));
    g.link(src, tee.input()).unwrap();
    g.link(tee.out(0), cuda).unwrap();
    g.link(tee.out(1), sys).unwrap();

    let g = auto_plug_domain_converters(g, &fake_factory);
    assert_eq!(
        g.node_count(),
        5,
        "exactly one converter spliced (on the Cuda branch)"
    );

    let stats = run_graph(g, &NullClock, 4)
        .await
        .expect("spliced diamond runs");
    assert_eq!(
        stats.frames_consumed, 10,
        "5 frames to each of the two branches"
    );
    assert_eq!(
        *cuda_seen.lock().unwrap(),
        5,
        "Cuda branch fed via the converter"
    );
    assert_eq!(*sys_seen.lock().unwrap(), 5, "System branch untouched");
}

// --- Hardware: the real CUDA path on an NVIDIA GPU. ---

/// A CPU-side NV12 stream feeds `NvEnc` (CUDA-only input) with no hand-wiring:
/// `auto_plug_cuda_converters` splices a `CudaUpload`, so the System source
/// reaches the encoder and produces H.264. Skips gracefully without a GPU.
#[cfg(all(target_os = "linux", feature = "nvenc"))]
#[tokio::test]
async fn auto_plugs_cuda_upload_before_nvenc() {
    use g2g_plugins::cuda::auto_plug_cuda_converters;
    use g2g_plugins::nvenc::NvEnc;

    const W: u32 = 320;
    const H: u32 = 240;

    fn nv12_hw() -> Caps {
        Caps::RawVideo {
            format: RawVideoFormat::Nv12,
            width: Dim::Fixed(W),
            height: Dim::Fixed(H),
            framerate: Rate::Fixed(30 << 16),
            interlace: g2g_core::Interlace::Any,
            colorimetry: g2g_core::Colorimetry::UNKNOWN,
            pixel_aspect: g2g_core::PixelAspect::Any,
        }
    }

    /// System NV12 source at HW geometry.
    struct HwSysSource {
        count: u32,
    }
    impl SourceLoop for HwSysSource {
        type RunFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>;
        type CapsFuture<'a>
            = core::future::Ready<Result<Caps, G2gError>>
        where
            Self: 'a;
        fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
            core::future::ready(Ok(nv12_hw()))
        }
        fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
            Ok(ConfigureOutcome::Accepted)
        }
        fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
            let n = self.count;
            Box::pin(async move {
                let total = (W * H + 2 * (W / 2) * (H / 2)) as usize;
                for seq in 0..n as u64 {
                    let mut buf = vec![128u8; total];
                    for (i, b) in buf[..(W * H) as usize].iter_mut().enumerate() {
                        *b = ((i as u64 + seq) & 0xff) as u8;
                    }
                    out.push(PipelinePacket::DataFrame(Frame::from_system_bytes(
                        buf,
                        FrameTiming {
                            pts_ns: seq * 33_000_000,
                            ..FrameTiming::default()
                        },
                        seq,
                    )))
                    .await?;
                }
                out.push(PipelinePacket::Eos).await?;
                Ok(n as u64)
            })
        }
    }

    /// Records H.264 Annex-B access units.
    struct AuSink {
        aus: Arc<Mutex<Vec<Vec<u8>>>>,
    }
    impl AsyncElement for AuSink {
        type ProcessFuture<'a> = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>;
        fn intercept_caps(&self, upstream: &Caps) -> Result<Caps, G2gError> {
            Ok(upstream.clone())
        }
        fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
            CapsConstraint::AcceptsAny
        }
        fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
            Ok(ConfigureOutcome::Accepted)
        }
        fn process<'a>(
            &'a mut self,
            packet: PipelinePacket,
            _out: &'a mut dyn OutputSink,
        ) -> Self::ProcessFuture<'a> {
            Box::pin(async move {
                if let PipelinePacket::DataFrame(f) = packet {
                    if let Some(s) = f.domain.as_system_slice() {
                        self.aus.lock().unwrap().push(s.to_vec());
                    }
                }
                Ok(())
            })
        }
    }

    let aus = Arc::new(Mutex::new(Vec::new()));
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(HwSysSource { count: 8 }));
    let enc = g.add_transform(GraphNode::element(NvEnc::new()));
    let snk = g.add_sink(GraphNode::element(AuSink {
        aus: Arc::clone(&aus),
    }));
    g.link(src, enc).unwrap();
    g.link(enc, snk).unwrap();

    // The System source and CUDA-only NvEnc disagree on domain; auto-plug bridges.
    let g = auto_plug_cuda_converters(g);
    assert_eq!(
        g.node_count(),
        4,
        "a CudaUpload was spliced between source and NvEnc"
    );

    match run_graph(g, &NullClock, 4).await {
        Ok(_) => {}
        Err(G2gError::Hardware(_)) => {
            std::eprintln!("skipping auto_plugs_cuda_upload_before_nvenc: no NVIDIA GPU");
            return;
        }
        Err(e) => panic!("unexpected error: {e:?}"),
    }
    let aus = aus.lock().unwrap();
    assert!(
        !aus.is_empty(),
        "encoder produced H.264 via the auto-plugged CudaUpload"
    );
    assert!(
        aus.iter().any(|au| au.windows(3).any(|w| w == [0, 0, 1])),
        "access units carry Annex-B start codes",
    );
}

/// A decoder that can keep frames on the GPU *or* download them, feeding a sink
/// that takes a GPU texture *or* system memory (M1017: `nvdec ! wgpusink`): the
/// only domain they share is system memory, so without this rule the frame would
/// make a PCIe round trip. A bridge between their GPU domains is spliced instead.
#[tokio::test]
async fn splices_a_gpu_bridge_rather_than_agreeing_on_system_memory() {
    let seen = Arc::new(Mutex::new(0u64));
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource {
        count: 4,
        domains: DomainSet::only(MemoryDomainKind::Cuda).with(MemoryDomainKind::System),
    }));
    let snk = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::only(MemoryDomainKind::WgpuTexture).with(MemoryDomainKind::System),
        seen: Arc::clone(&seen),
    }));
    g.link(src, snk).unwrap();

    let g = auto_plug_domain_converters(g, &fake_factory);
    assert_eq!(g.node_count(), 3, "the GPU bridge was spliced");
    let bridge = g
        .edges()
        .iter()
        .find(|e| e.dst.node == snk)
        .expect("an edge into the sink");
    assert_eq!(
        g.element(bridge.src.node).unwrap().output_domains(),
        DomainSet::only(MemoryDomainKind::WgpuTexture),
        "the sink is now fed the GPU texture domain it prefers"
    );

    let stats = run_graph(g, &NullClock, 4)
        .await
        .expect("spliced graph runs");
    assert_eq!(stats.frames_consumed, 4);
    assert_eq!(*seen.lock().unwrap(), 4);
}

/// The same decoder feeding a system-memory-only sink is left alone (M1017:
/// `nvdec ! waylandsink`): system memory is what the consumer asked for, and the
/// decoder's own download is the way there.
#[tokio::test]
async fn no_bridge_when_the_consumer_wants_system_memory() {
    let seen = Arc::new(Mutex::new(0u64));
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource {
        count: 3,
        domains: DomainSet::only(MemoryDomainKind::Cuda).with(MemoryDomainKind::System),
    }));
    let snk = g.add_sink(GraphNode::element(DomainSink {
        requires: DomainSet::only(MemoryDomainKind::System),
        seen: Arc::clone(&seen),
    }));
    g.link(src, snk).unwrap();

    let g = auto_plug_domain_converters(g, &fake_factory);
    assert_eq!(g.node_count(), 2, "nothing spliced");
    run_graph(g, &NullClock, 4).await.expect("runs");
    assert_eq!(*seen.lock().unwrap(), 3);
}

/// A Cuda pass-through that declares the GPU it runs on, or none to follow its input.
struct GpuStage {
    device: Option<GpuDevice>,
}

impl AsyncElement for GpuStage {
    type ProcessFuture<'a> = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>;

    fn intercept_caps(&self, upstream: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream.clone())
    }
    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::Identity(nv12_any())
    }
    fn configure_pipeline(&mut self, _: &Caps) -> Result<ConfigureOutcome, G2gError> {
        Ok(ConfigureOutcome::Accepted)
    }
    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::Cuda)
    }
    fn output_memory(&self) -> MemoryDomainKind {
        MemoryDomainKind::Cuda
    }
    fn gpu_device(&self) -> Option<GpuDevice> {
        self.device
    }
    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move { out.push(packet).await.map(drop) })
    }
}

const FIRST_GPU: GpuDevice = GpuDevice {
    vendor: GpuVendor::Nvidia,
    ordinal: 0,
};
const SECOND_GPU: GpuDevice = GpuDevice {
    vendor: GpuVendor::Amd,
    ordinal: 0,
};

type ConverterRequest = (MemoryDomainKind, MemoryDomainKind, Option<GpuDevice>);

struct SplicedAcrossGpus {
    graph: Graph<GraphNode>,
    stage: NodeId,
    requests: Vec<ConverterRequest>,
}

// decoder on `producer` -> a stage following it -> a stage on `consumer`
fn splice_across_gpus(producer: GpuDevice, consumer: Option<GpuDevice>) -> SplicedAcrossGpus {
    let mut g: Graph<GraphNode> = Graph::new();
    let src = g.add_source(GraphNode::source(FakeSource {
        count: 1,
        domains: DomainSet::only(MemoryDomainKind::Cuda),
    }));
    let decoder = g.add_transform(GraphNode::element(GpuStage {
        device: Some(producer),
    }));
    let follower = g.add_transform(GraphNode::element(GpuStage { device: None }));
    let stage = g.add_transform(GraphNode::element(GpuStage { device: consumer }));
    g.link(src, decoder).unwrap();
    g.link(decoder, follower).unwrap();
    g.link(follower, stage).unwrap();
    let requests = Mutex::new(Vec::new());
    let factory = |from, to, device| {
        requests.lock().unwrap().push((from, to, device));
        Some(GraphNode::element(FakeConverter { emits: to }))
    };
    let graph = auto_plug_domain_converters(g, &factory);
    SplicedAcrossGpus {
        graph,
        stage,
        requests: requests.into_inner().unwrap(),
    }
}

#[test]
fn a_stage_on_another_gpu_gets_a_copy_onto_its_device() {
    let spliced = splice_across_gpus(FIRST_GPU, Some(SECOND_GPU));
    assert_eq!(
        spliced.requests,
        [(
            MemoryDomainKind::Cuda,
            MemoryDomainKind::Cuda,
            Some(SECOND_GPU)
        )]
    );
    let converter = feeder(&spliced.graph, spliced.stage);
    assert_eq!(element_name(&spliced.graph, converter), "FakeConverter");
}

#[test]
fn stages_on_the_same_gpu_or_following_it_need_no_copy() {
    for consumer in [Some(FIRST_GPU), None] {
        let spliced = splice_across_gpus(FIRST_GPU, consumer);
        assert!(spliced.requests.is_empty(), "{consumer:?}");
        assert_eq!(spliced.graph.node_count(), 4, "{consumer:?}");
    }
}
