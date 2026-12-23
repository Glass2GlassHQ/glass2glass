// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! M1010: a glass2glass plugin **written in C**.
//!
//! Compiles `tests/fixtures/c-plugin/plugin.c` against the hand-written header
//! in `g2g-plugin/include/`, `dlopen`s the result, and runs a pipeline through
//! the `cpasser` element it registers.
//!
//! What that proves, in order of how much it matters:
//!
//! 1. The v2 boundary is writable without Rust. No `g2g-core` type, no Rust
//!    ABI, no shared toolchain, and frames still cross with their payload
//!    ownership intact.
//! 2. The header and the Rust type set agree. The C fixture reports `sizeof`
//!    for every ABI struct and the test compares each against the Rust type, so
//!    a field added on one side and forgotten on the other fails here rather
//!    than corrupting memory in a pipeline.
//! 3. A shorter vtable loads. The C element declares a `struct_size` that stops
//!    before the reserved slots and leaves `configure_pipeline` /
//!    `configure_output` null, and the host substitutes its own defaults.
//!
//! The fixture builds against `g2g_plugin_v2.h` and against `g2g_plugin_v3.h`,
//! so a v2 plugin binary keeps loading next to v3 ones, and against a copy of
//! `g2g_plugin_v3.h` whose vtable ends before the timeline entries.
//!
//! It shells out to a C compiler: `cc -shared` / `-dynamiclib` on Unix, MSVC
//! `cl /LD` on Windows.
//!
//! Requires the `plugin-loader` feature:
//!   cargo test -p g2g-plugins --features plugin-loader --test plugin_c_abi
#![cfg(any(unix, target_env = "msvc"))]

use std::path::{Path, PathBuf};

use g2g_core::frame::{Frame, FrameTiming, PipelinePacket};
use g2g_core::property::PropValue;
use g2g_core::runtime::{parse_launch, run_graph, GraphNodeRef};
use g2g_core::{
    Caps, Colorimetry, Dim, Graph, Interlace, PixelAspect, Rate, RawVideoFormat, Segment,
};
use g2g_plugins::clock::WallClock;
use g2g_plugins::plugin_loader;
use g2g_plugins::registry::default_registry;

#[path = "common/collect_sink.rs"]
mod collect_sink;
mod common;
#[path = "common/scripted_source.rs"]
mod scripted_source;
use collect_sink::CollectSink;
use common::compile_c_plugin;
use scripted_source::ScriptedSource;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Header {
    V2,
    V3,
    // the V3 header as it was before `finish_timeline` and `reset_timeline`
    V3BeforeTimelineEntries,
}

const HEADERS: [Header; 2] = [Header::V2, Header::V3];

/// Compile the C fixture into a shared library and return its path.
fn build_c_plugin(header: Header) -> PathBuf {
    // One compile per process: the tests run on parallel threads, and a
    // dlopen against a library the compiler is still writing fails with
    // "file too short".
    static V2: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    static V3: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    static V3_BEFORE: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    match header {
        Header::V2 => V2.get_or_init(|| build_c_plugin_uncached(header)).clone(),
        Header::V3 => V3.get_or_init(|| build_c_plugin_uncached(header)).clone(),
        Header::V3BeforeTimelineEntries => V3_BEFORE
            .get_or_init(|| build_c_plugin_uncached(header))
            .clone(),
    }
}

fn build_c_plugin_uncached(header: Header) -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include = match header {
        Header::V2 | Header::V3 => manifest_dir.join("../g2g-plugin/include"),
        Header::V3BeforeTimelineEntries => {
            manifest_dir.join("tests/fixtures/c-plugin/before-timeline-entries")
        }
    };
    let mut flags: Vec<std::ffi::OsString> = vec!["-I".into(), include.into()];
    let build_dir = match header {
        Header::V2 => "build",
        Header::V3 => {
            flags.push("-DG2G_PLUGIN_V3".into());
            "build-v3"
        }
        Header::V3BeforeTimelineEntries => {
            flags.push("-DG2G_PLUGIN_V3".into());
            flags.push("-DG2G_PLUGIN_BEFORE_TIMELINE_ENTRIES".into());
            "build-before-timeline-entries"
        }
    };
    let out_dir = manifest_dir.join("tests/fixtures/c-plugin").join(build_dir);
    compile_c_plugin(&flags, &out_dir)
}

/// `sizeof` for every ABI struct, in the order `g2g_c_plugin_layout` reports.
/// Kept beside the Rust types it is compared against.
fn rust_layout_for<C>() -> Vec<usize> {
    use g2g_plugin::abi::*;
    use std::mem::size_of;
    vec![
        size_of::<FfiStr>(),
        size_of::<FfiDim>(),
        size_of::<FfiRate>(),
        size_of::<C>(),
        size_of::<FfiCapsSet<C>>(),
        size_of::<FfiFrame>(),
        size_of::<FfiPacket<C>>(),
        size_of::<async_ffi::FfiPoll<FfiStatus>>(),
        size_of::<async_ffi::LocalFfiFuture<FfiStatus>>(),
        size_of::<FfiOutputSinkVtable<C>>(),
        size_of::<FfiOutputSink<C>>(),
        size_of::<FfiPropStr>(),
        size_of::<FfiPropValue>(),
        size_of::<FfiPropertySpec>(),
        size_of::<FfiElementMetadata>(),
        size_of::<FfiElementVtable<C>>(),
        size_of::<FfiElementRegistration<C>>(),
        size_of::<FfiRegistrar<C>>(),
        size_of::<FfiCapability>(),
        size_of::<FfiPluginDescriptor>(),
    ]
}

fn rust_layout(header: Header) -> Vec<usize> {
    match header {
        Header::V2 => rust_layout_for::<g2g_plugin::abi::FfiCapsV2>(),
        Header::V3 | Header::V3BeforeTimelineEntries => {
            rust_layout_for::<g2g_plugin::abi::FfiCaps>()
        }
    }
}

const LAYOUT_NAMES: &[&str] = &[
    "G2gStr",
    "G2gDim",
    "G2gRate",
    "G2gCaps",
    "G2gCapsSet",
    "G2gFrame",
    "G2gPacket",
    "G2gPoll",
    "G2gFuture",
    "G2gOutputSinkVtable",
    "G2gOutputSink",
    "G2gPropStr",
    "G2gPropValue",
    "G2gPropertySpec",
    "G2gElementMetadata",
    "G2gElementVtable",
    "G2gElementRegistration",
    "G2gRegistrar",
    "G2gCapability",
    "G2gPluginDescriptor",
];

/// Read the C side's struct sizes out of the built library.
fn c_layout(so: &Path) -> Vec<usize> {
    let expected = rust_layout(Header::V3).len();
    // SAFETY: loading a library runs its initialisers; this one is built from
    // the fixture source in this repo by the test itself.
    let lib = unsafe { libloading::Library::new(so) }.expect("the C plugin opens");
    // SAFETY: the symbol's type matches `g2g_c_plugin_layout` in plugin.c.
    let probe: libloading::Symbol<unsafe extern "C" fn(*mut usize, usize)> =
        unsafe { lib.get(b"g2g_c_plugin_layout") }.expect("the layout probe is exported");
    let mut out = vec![0usize; expected];
    // SAFETY: `out` has `expected` slots and that is the count passed in.
    unsafe { probe(out.as_mut_ptr(), expected) };
    out
}

#[test]
fn the_c_header_and_the_rust_abi_agree_on_every_struct() {
    // The drift guard. `g2g_plugin_v2.h` is hand-written, so nothing but this
    // stops a field landing on one side only.
    for header in HEADERS {
        let so = build_c_plugin(header);
        let from_c = c_layout(&so);
        let from_rust = rust_layout(header);
        for ((name, c), rust) in LAYOUT_NAMES.iter().zip(&from_c).zip(&from_rust) {
            assert_eq!(
                c, rust,
                "{header:?} {name}: the C header says {c} bytes, the Rust type is {rust}"
            );
        }
    }
}

#[test]
fn a_c_plugin_loads_and_carries_frames_through_a_pipeline() {
    for header in HEADERS {
        carries_frames_through_a_pipeline(header);
    }
}

#[test]
fn a_plugin_built_before_the_timeline_entries_loads_and_runs() {
    let header = Header::V3BeforeTimelineEntries;
    let vtable = LAYOUT_NAMES
        .iter()
        .position(|name| *name == "G2gElementVtable")
        .unwrap();
    assert!(
        c_layout(&build_c_plugin(header))[vtable] < rust_layout(header)[vtable],
        "the plugin's vtable is the shorter one"
    );
    carries_frames_through_a_pipeline(header);
    assert_eq!(timeline_calls(header), [0, 0]);
}

#[test]
fn a_c_plugin_is_called_at_a_loop_and_at_a_seek() {
    // the runner also finishes and resets at the first segment, and a flush only resets
    for header in HEADERS {
        assert_eq!(timeline_calls(header), [3, 4], "{header:?}");
    }
}

// how often `finish_timeline` and `reset_timeline` were called
fn timeline_calls(header: Header) -> [u64; 2] {
    const PERIOD_NS: u64 = 40_000_000;
    let mut registry = default_registry();
    plugin_loader::load_plugin(&build_c_plugin(header), &mut registry).unwrap();
    let mut element = registry.make_element("ctimeline").unwrap();

    let frame = |pts_ns| {
        let timing = FrameTiming {
            pts_ns,
            ..FrameTiming::default()
        };
        PipelinePacket::DataFrame(Frame::from_system_bytes(vec![0; 4], timing, 0))
    };
    let looped = Segment {
        base: PERIOD_NS,
        ..Segment::new()
    };
    let mut source = ScriptedSource {
        caps: Caps::RawVideo {
            format: RawVideoFormat::Rgba8,
            width: Dim::Fixed(1),
            height: Dim::Fixed(1),
            framerate: Rate::Fixed(25 << 16),
            interlace: Interlace::Progressive,
            colorimetry: Colorimetry::UNKNOWN,
            pixel_aspect: PixelAspect::SQUARE,
        },
        packets: vec![
            frame(0),
            PipelinePacket::Segment(looped),
            frame(0),
            PipelinePacket::Flush,
            PipelinePacket::Segment(Segment::new()),
            frame(PERIOD_NS),
            PipelinePacket::Eos,
        ],
    };
    let mut sink = CollectSink::default();
    let mut graph = Graph::new();
    let from = graph.add_source(GraphNodeRef::source_ref(&mut source));
    let through = graph.add_transform(GraphNodeRef::element_ref(element.as_mut()));
    let to = graph.add_sink(GraphNodeRef::element_ref(&mut sink));
    graph.link(from, through).unwrap();
    graph.link(through, to).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    runtime
        .block_on(run_graph(graph, &WallClock::new(), 4))
        .unwrap();
    let arrived = |packet: &&PipelinePacket| matches!(packet, PipelinePacket::DataFrame(_));
    assert_eq!(sink.packets.iter().filter(arrived).count(), 3);
    ["finished", "reset"].map(|name| match element.get_property(name) {
        Some(PropValue::Uint(calls)) => calls,
        other => panic!("{name} is {other:?}"),
    })
}

fn carries_frames_through_a_pipeline(header: Header) {
    let so = build_c_plugin(header);
    let mut reg = default_registry();
    assert!(!reg.element_names().contains(&"cpasser"));

    plugin_loader::load_plugin(&so, &mut reg).expect("a C plugin loads like any other");
    assert!(
        reg.element_names().contains(&"cpasser"),
        "the C plugin registered `cpasser`"
    );

    // Its vtable leaves configure_pipeline and configure_output null; the host
    // fills both with its own default, so negotiation still completes.
    let element = reg.make_element("cpasser").expect("the registry builds it");
    assert_eq!(element.metadata().long_name, "C counting filter");
    drop(element);

    let graph = parse_launch(&reg, "videotestsrc num-buffers=3 ! cpasser ! fakesink")
        .expect("a pipeline using the C element parses");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let stats = rt
        .block_on(run_graph(graph, &WallClock::new(), 4))
        .expect("pipeline runs");
    assert_eq!(
        stats.frames_consumed, 3,
        "every frame crossed into C and came back out"
    );
}

#[test]
fn a_property_reaches_the_c_element_and_reads_back() {
    let so = build_c_plugin(Header::V2);
    let mut reg = default_registry();
    plugin_loader::load_plugin(&so, &mut reg).expect("the C plugin loads");

    // Read back through the C get_property, then drive the whole thing from a
    // launch line so set_property crosses too.
    let element = reg.make_element("cpasser").expect("the registry builds it");
    assert_eq!(
        element.get_property("enabled"),
        Some(g2g_core::property::PropValue::Bool(true))
    );
    assert_eq!(element.get_property("nonesuch"), None);
    drop(element);

    let graph = parse_launch(
        &reg,
        "videotestsrc num-buffers=3 ! cpasser enabled=false ! fakesink",
    )
    .expect("pipeline parses");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let stats = rt
        .block_on(run_graph(graph, &WallClock::new(), 4))
        .expect("pipeline runs");
    assert_eq!(
        stats.frames_consumed, 0,
        "the C element dropped every frame, so the property arrived"
    );
}
