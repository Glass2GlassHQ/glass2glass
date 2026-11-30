// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Host gst-python-ml elements as first-class glass2glass elements.
//!
//! Experimental (Tier 3 in `STABILITY.md`): no stability promise.
//!
//! gst-python-ml factored its ML logic away from GStreamer: the inference
//! `tasks/`, the engine `MLEngineMixin`, and the per-frame work all run with no
//! framework types, behind three seams selected by the `MP_BACKEND` env var:
//! `FrameIO` (read/write/append-blob a buffer), `AnalyticsBackend` (attach
//! detection metadata), and the element base classes. Today only a `gst`
//! backend exists. This crate is the g2g host those seams target: it embeds
//! CPython in the g2g process, exposes a native `g2g` module that backs
//! `FrameIO` / `AnalyticsBackend` against the live Rust
//! [`Frame`](g2g_core::Frame), and wraps a hosted element instance in a g2g
//! [`AsyncElement`](g2g_core::AsyncElement) so it negotiates caps and flows
//! frames like any other node.
//!
//! Build layers:
//! - **default (`std`)**: the [`PyTransform`] shell and the pixel-format
//!   mapping ([`format`](mod@crate::format)) compile. Caps negotiation works;
//!   the per-frame Python call returns
//!   [`G2gError::UnsupportedDomain`](g2g_core::G2gError::UnsupportedDomain)
//!   because there is no interpreter. This keeps the crate in
//!   `cargo check --workspace` without libpython.
//! - **`python`**: pulls pyo3 + numpy, embeds CPython, and runs the hosted
//!   element for real. OS-coupled, off the no_std / RTOS baseline.
//!
//! Two zero-copy frame paths reach the hosted element: System memory over the
//! Python buffer protocol (`g2g_process`), and a GPU-resident CUDA frame over
//! `__cuda_array_interface__` / `__dlpack__`, one `g2g.CudaPlane` per NV12 plane
//! handed to `g2g_process_cuda` (or its batch and produce siblings). The `host`
//! and `cuda_plane` modules carry the contracts, the plane layout, and the
//! CUDA-context caveat.
//!
//! This crate links `std` unconditionally (embedding CPython is the most
//! OS-coupled thing in the tree). The `std` feature only forwards to
//! `g2g-core/std`; it is not a no_std gate on this crate.

pub mod format;

mod aggregator;
mod element;
mod hosted_input;
mod props;
mod sink;
mod source;
mod text_output;
pub use aggregator::PyAggregator;
pub use element::PyTransform;
pub use sink::PySink;
pub use source::PySource;

/// Register the hosted Python elements as `gst-launch` / autoplug factories on
/// `registry`, so they are instantiable by name like any built-in:
/// - `pyelement module=... class=... draw-label=...` — a transform, or with both
///   its `src` and `text_src` pads linked, a transform with a second, text output;
/// - `pysink module=... class=...` — a sink;
/// - `pysrc module=... class=... format=... width=... height=... framerate=...
///   num-buffers=...` — a source;
/// - `pyaggregator module=... class=... draw-label=...` — an N-in/1-out batching
///   muxer (its input count comes from link degree).
///
/// The parser default-constructs each and applies its `key=value` properties via
/// the property system, then negotiation + `configure_pipeline` spawn the worker.
/// Call after `g2g_plugins::default_registry` (or any `Registry`). Building the
/// per-frame path still needs the `python` feature.
#[cfg(feature = "std")]
pub fn register(registry: &mut g2g_core::runtime::Registry) {
    use g2g_core::runtime::{DemuxFactory, LaunchFactory, MuxerFactory, SourceFactory};
    use g2g_core::{Caps, Dim, Rate, RawVideoFormat};

    registry.register_launch(LaunchFactory::of::<PyTransform>(PYELEMENT, || {
        Box::new(PyTransform::new("", ""))
    }));
    // two linked source pads build this face, one builds the transform above
    registry.register_demux(DemuxFactory::new(PYELEMENT, |_outputs| {
        Box::new(text_output::PyTransformWithText::new())
    }));

    registry.register_launch(LaunchFactory::of::<PySink>(PYSINK, || {
        Box::new(PySink::new("", ""))
    }));

    registry.register_muxer(MuxerFactory::new(PYAGGREGATOR, |inputs| {
        Box::new(PyAggregator::new("", "", inputs))
    }));

    // The declared caps are the default; `format=`/`width=`/... properties
    // refine them, and `intercept_caps` returns the refined set at negotiation.
    let default_caps = Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(320),
        height: Dim::Fixed(240),
        framerate: Rate::Fixed(30 << 16),
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    };
    registry.register_source(SourceFactory::new("pysrc", default_caps, || {
        Box::new(PySource::new("", ""))
    }));
}

/// Registry name of the hosted transform, [`PyTransform`].
pub const PYELEMENT: &str = "pyelement";
/// Registry name of the hosted batching aggregator, [`PyAggregator`].
pub const PYAGGREGATOR: &str = "pyaggregator";
/// Registry name of the hosted sink, [`PySink`].
pub const PYSINK: &str = "pysink";

/// The [`Registry::inspect`](g2g_core::runtime::Registry::inspect) dump of
/// `element` hosting `class` from `module`, its property list extended with the
/// ones the class declares. `None` unless `element` is a registered
/// [`PYELEMENT`], [`PYAGGREGATOR`] or [`PYSINK`].
#[cfg(feature = "std")]
pub fn inspect_hosted_class(
    registry: &g2g_core::runtime::Registry,
    element: &str,
    module: &str,
    class: &str,
) -> Option<String> {
    use g2g_core::property::format_specs;
    use g2g_core::AsyncElement as _;
    use g2g_core::MultiInputElement as _;

    let (unhosted, hosted) = match element {
        PYELEMENT => (
            PyTransform::new("", "").properties(),
            PyTransform::new(module, class).properties(),
        ),
        PYAGGREGATOR => (
            PyAggregator::new("", "", 1).properties(),
            PyAggregator::new(module, class, 1).properties(),
        ),
        PYSINK => (
            PySink::new("", "").properties(),
            PySink::new(module, class).properties(),
        ),
        _ => return None,
    };
    let dump = registry.inspect(element)?;
    // The property list closes the dump, so swapping it keeps the rest intact.
    let head = dump.strip_suffix(&format_specs(unhosted))?;
    Some(format!("{head}{}", format_specs(hosted)))
}

#[cfg(feature = "python")]
mod cuda_plane;
#[cfg(feature = "python")]
mod host;
#[cfg(feature = "python")]
pub use host::init_host;
