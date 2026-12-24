// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! C-ABI surface the GStreamer GObject shell (`csrc/gstglass2glass.c`) calls.
//!
//! The shell owns all GObject / GStreamer boilerplate (type registration, pad
//! templates, vmethod thunks); it includes the real GStreamer headers, so the
//! struct layouts the C compiler sees are correct by construction. This module
//! is the *only* g2g-side FFI: opaque handle in, bytes in/out. Everything async
//! lives behind [`BridgeGraph`].
//!
//! Gated by the `gstreamer` feature (which the C shim build also keys off).

use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use core::slice;

use g2g_core::memory::{OwnedDmaBuf, SystemSlice};
use g2g_core::meta::FrameMetaSet;
use g2g_core::{Caps, Dim, Frame, MemoryDomain};

use g2g_plugins::capsfilter::{normalize_gst_caps, parse_caps, read_memory_feature};
use g2g_plugins::gstplanes::GstVideoPlanes;

#[cfg(feature = "gst-analytics")]
use crate::analytics::{G2gAnalyticsMtd, G2gAnalyticsPlan, GstAnalyticsReader, GstAnalyticsWriter};
use crate::bridge::BridgeGraph;
#[cfg(feature = "gst-analytics")]
use g2g_core::meta::AnalyticsMeta;

// ---- GStreamer plugin entry points ------------------------------------------
//
// Authored in Rust on purpose: rustc exports only its own `#[no_mangle]` symbols
// from a cdylib and localizes anything pulled from a statically-linked C archive,
// so a C `GST_PLUGIN_DEFINE` descriptor is invisible to GStreamer's loader. The
// loader derives the plugin name from the `libgst<name>.so` filename and calls
// `gst_plugin_<name>_get_desc`; for this plugin the file is `libgstglass2glass.so`
// and the name is `glass2glass`. The heavy GObject machinery (the element type,
// pad templates, vmethods) stays in C and is reached only through the
// `plugin_init` function pointer in the descriptor below.

/// `GstPluginDesc` (gst/gstplugin.h). ABI-stable across GStreamer 1.x: two
/// `gint`, the string/init fields, then `gpointer _gst_reserved[GST_PADDING]`
/// (`GST_PADDING` == 4).
#[repr(C)]
#[derive(Debug)]
struct GstPluginDesc {
    major_version: i32,
    minor_version: i32,
    name: *const c_char,
    description: *const c_char,
    plugin_init: unsafe extern "C" fn(*mut c_void) -> i32,
    version: *const c_char,
    license: *const c_char,
    source: *const c_char,
    package: *const c_char,
    origin: *const c_char,
    release_datetime: *const c_char,
    _gst_reserved: [*mut c_void; 4],
}

// The descriptor holds raw pointers (to static C strings), so it is not `Sync` by
// default; the wrapper certifies the statics it points at are immutable and
// 'static, which they are.
struct PluginDesc(GstPluginDesc);
// SAFETY: every pointer field targets a 'static, immutable NUL-terminated byte
// string literal (or a 'static fn); the struct is never mutated after init.
unsafe impl Sync for PluginDesc {}

impl core::fmt::Debug for PluginDesc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("PluginDesc(..)")
    }
}

extern "C" {
    /// The real `plugin_init` (registers the `glass2glass` element + its GObject
    /// type); defined in `csrc/gstglass2glass.c`, reached via the descriptor.
    fn glass2glass_plugin_init(plugin: *mut c_void) -> i32;

    /// Static-registration entry GStreamer offers for non-dynamic linking.
    fn gst_plugin_register_static(
        major_version: i32,
        minor_version: i32,
        name: *const c_char,
        description: *const c_char,
        init_func: unsafe extern "C" fn(*mut c_void) -> i32,
        version: *const c_char,
        license: *const c_char,
        source: *const c_char,
        package: *const c_char,
        origin: *const c_char,
    ) -> i32;
}

// GStreamer core version this plugin is compiled against (gst/gstversion.h).
const GST_VERSION_MAJOR: i32 = 1;
const GST_VERSION_MINOR: i32 = 26;

// `b"...\0"` literals (not `c"..."`, which is 1.77+; MSRV here is 1.75) give
// 'static NUL-terminated C strings.
const NAME: &[u8] = b"glass2glass\0";
const DESCRIPTION: &[u8] = b"Embed glass2glass sub-graphs in a GStreamer pipeline\0";
const VERSION: &[u8] = b"0.5.0\0";
const LICENSE: &[u8] = b"MPL-2.0\0";
const SOURCE: &[u8] = b"glass2glass\0";
const PACKAGE: &[u8] = b"glass2glass\0";
const ORIGIN: &[u8] = b"https://github.com/Glass2GlassHQ\0";

static DESC: PluginDesc = PluginDesc(GstPluginDesc {
    major_version: GST_VERSION_MAJOR,
    minor_version: GST_VERSION_MINOR,
    name: NAME.as_ptr().cast::<c_char>(),
    description: DESCRIPTION.as_ptr().cast::<c_char>(),
    plugin_init: glass2glass_plugin_init,
    version: VERSION.as_ptr().cast::<c_char>(),
    license: LICENSE.as_ptr().cast::<c_char>(),
    source: SOURCE.as_ptr().cast::<c_char>(),
    package: PACKAGE.as_ptr().cast::<c_char>(),
    origin: ORIGIN.as_ptr().cast::<c_char>(),
    release_datetime: ptr::null(),
    _gst_reserved: [ptr::null_mut(); 4],
});

/// Plugin descriptor accessor: GStreamer's dynamic loader resolves this by name
/// (from the `libgstglass2glass.so` filename) after dlopen.
#[no_mangle]
pub extern "C" fn gst_plugin_glass2glass_get_desc() -> *const c_void {
    core::ptr::addr_of!(DESC.0).cast::<c_void>()
}

/// Static-registration entry point (used when the plugin is linked, not loaded).
#[no_mangle]
pub extern "C" fn gst_plugin_glass2glass_register() {
    // SAFETY: all arguments are 'static C strings / a valid init fn; the call is
    // GStreamer's documented static-plugin registration.
    unsafe {
        gst_plugin_register_static(
            GST_VERSION_MAJOR,
            GST_VERSION_MINOR,
            NAME.as_ptr().cast::<c_char>(),
            DESCRIPTION.as_ptr().cast::<c_char>(),
            glass2glass_plugin_init,
            VERSION.as_ptr().cast::<c_char>(),
            LICENSE.as_ptr().cast::<c_char>(),
            SOURCE.as_ptr().cast::<c_char>(),
            PACKAGE.as_ptr().cast::<c_char>(),
            ORIGIN.as_ptr().cast::<c_char>(),
        );
    }
}

/// Opaque handle the C shell stores per element instance. A boxed
/// [`BridgeGraph`]; created at `set_caps`, destroyed at `stop`.
#[derive(Debug)]
pub struct G2gBridge {
    graph: BridgeGraph,
    output_caps: Option<Caps>,
    #[cfg(feature = "gst-analytics")]
    analytics_in: GstAnalyticsReader,
    #[cfg(feature = "gst-analytics")]
    analytics_out: GstAnalyticsWriter,
}

impl G2gBridge {
    fn take_frame_meta(&mut self) -> FrameMetaSet {
        #[cfg_attr(not(feature = "gst-analytics"), expect(unused_mut))]
        let mut meta = FrameMetaSet::new();
        #[cfg(feature = "gst-analytics")]
        if let Some(analytics) = core::mem::take(&mut self.analytics_in).finish() {
            meta.attach(analytics);
        }
        meta
    }
}

/// An output frame lent to C: a borrowed view plus the owning boxed [`Frame`].
/// C copies `data[..len]` into its `GstBuffer`, then calls
/// [`g2g_bridge_out_release`] to drop the frame. A dma-buf frame is released
/// only once GStreamer frees the memory wrapping it, since its producer may
/// recycle the buffer as soon as the frame drops.
#[repr(C)]
#[derive(Debug)]
pub struct G2gOut {
    /// `0` = system-memory bytes (`data`/`len` valid), `1` = dma-buf
    /// (`fd`/`stride`/`offset` valid, for a zero-copy hand-back).
    kind: c_int,
    /// System path: borrowed bytes, valid until release.
    data: *const u8,
    len: usize,
    /// DMABUF path: the descriptor (still owned by the g2g frame; the C side
    /// `dup`s it to build a `GstBuffer`) plus where each plane sits in it.
    fd: c_int,
    planes: GstVideoPlanes,
    pts_ns: u64,
    /// Type-erased `Box<Frame>` keeping the payload (`data` or `fd`) alive until
    /// release.
    owner: *mut c_void,
}

static LOG_INIT: std::sync::Once = std::sync::Once::new();

/// Build an embedded sub-graph for `appsrc ! <fragment> ! <out_caps> ! appsink`.
/// `in_caps` describes the pushed buffers, `out_caps` the frames the graph
/// produces (the negotiated src-pad caps). When the two are equal the sub-graph
/// is caps/size-preserving; when they differ the fragment rescales / reformats.
/// Returns null on a null/invalid argument or a parse error (the shell logs and
/// fails `set_caps`).
///
/// # Safety
/// `fragment`, `in_caps`, `out_caps` must be valid NUL-terminated C strings (or
/// null), borrowed only for this call.
#[no_mangle]
pub unsafe extern "C" fn g2g_bridge_create(
    fragment: *const c_char,
    in_caps: *const c_char,
    out_caps: *const c_char,
) -> *mut G2gBridge {
    // SAFETY: caller contract on the C strings.
    let (Some(fragment), Some(in_caps)) =
        (unsafe { opt_str(fragment) }, unsafe { opt_str(in_caps) })
    else {
        return ptr::null_mut();
    };
    // the reason a sub-graph fails is only ever logged
    LOG_INIT.call_once(g2g_core::log::init_from_env);
    let in_caps = normalize_gst_caps(in_caps);
    // A null / absent out_caps means "same as input" (the preserving case).
    // SAFETY: caller contract on `out_caps`.
    let out_caps = match unsafe { opt_str(out_caps) } {
        Some(s) => normalize_gst_caps(s),
        None => in_caps.clone(),
    };
    let output_caps = read_memory_feature(&out_caps).and_then(|memory| parse_caps(&memory.caps));
    match BridgeGraph::with_output_caps(fragment, &in_caps, &out_caps) {
        Ok(graph) => Box::into_raw(Box::new(G2gBridge {
            graph,
            output_caps,
            #[cfg(feature = "gst-analytics")]
            analytics_in: GstAnalyticsReader::default(),
            #[cfg(feature = "gst-analytics")]
            analytics_out: GstAnalyticsWriter::default(),
        })),
        Err(_) => ptr::null_mut(),
    }
}

/// Fill `*out` with where each plane of a tightly packed frame of `caps` (a
/// GStreamer caps string) sits, the layout g2g frames use. Returns 1 for fixed
/// raw video caps, 0 for anything else (encoded, dma-buf, unparseable) or a null
/// argument.
///
/// # Safety
/// `caps` must be a valid NUL-terminated C string (or null); `out` must point to
/// a writable [`GstVideoPlanes`] (or be null).
#[no_mangle]
pub unsafe extern "C" fn g2g_bridge_tight_planes(
    caps: *const c_char,
    out: *mut GstVideoPlanes,
) -> c_int {
    // SAFETY: caller contract on `caps`.
    let Some(caps) = (unsafe { opt_str(caps) }) else {
        return 0;
    };
    let planes = parse_caps(&normalize_gst_caps(caps))
        .as_ref()
        .and_then(GstVideoPlanes::tight_for_caps);
    // SAFETY: caller contract: `out` is null or writable.
    match (planes, unsafe { out.as_mut() }) {
        (Some(planes), Some(out)) => {
            *out = planes;
            1
        }
        _ => 0,
    }
}

// a full feed for longer than this means the graph is stuck
const PUSH_RETRY_ATTEMPTS: u32 = 1000;
const PUSH_RETRY_INTERVAL: core::time::Duration = core::time::Duration::from_micros(100);

/// Push one buffer (copied) into the sub-graph, retrying briefly if the feed is
/// momentarily full. Returns 1 on success, 0 if it stayed full (the graph is
/// wedged) or the handle is null.
///
/// # Safety
/// `bridge` must be a live handle from [`g2g_bridge_create`]; `data` must point
/// to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn g2g_bridge_push_buf(
    bridge: *mut G2gBridge,
    data: *const u8,
    len: usize,
    pts_ns: u64,
) -> c_int {
    // SAFETY: caller contract.
    let Some(bridge) = (unsafe { bridge.as_mut() }) else {
        return 0;
    };
    if data.is_null() && len != 0 {
        return 0;
    }
    // gst maps an empty buffer to a null pointer
    let bytes = if len == 0 {
        &[][..]
    } else {
        // SAFETY: caller guarantees `len` readable bytes at `data`.
        unsafe { slice::from_raw_parts(data, len) }
    };
    let meta = bridge.take_frame_meta();
    let mut frame = MemoryDomain::System(SystemSlice::from_boxed(bytes.into()));
    // each retry pushes a refcounted handle instead of copying the bytes again
    frame.make_shareable();
    // The 1-in / 1-out shell pulls after every push, so the bounded feed only
    // fills under a transient stall; a short bounded retry rides it out without
    // a hard busy-loop.
    for _ in 0..PUSH_RETRY_ATTEMPTS {
        if bridge.graph.push_frame(frame.share(), pts_ns, meta.clone()) {
            return 1;
        }
        std::thread::sleep(PUSH_RETRY_INTERVAL);
    }
    0
}

/// Import a DMABUF buffer into the sub-graph zero-copy: `fd` is `dup`ed (so the
/// sub-graph's descriptor lifetime is independent of GStreamer's, which keeps
/// the original) and handed downstream without copying pixel bytes. Returns 1 on
/// success, 0 if the feed is full / the handle is null / the `dup` failed.
///
/// The fragment's first element must accept the `DmaBuf` domain (a GPU import);
/// a system-memory fragment has no consumer for it. Use [`g2g_bridge_push_buf`]
/// for the mapped-bytes path.
///
/// # Safety
/// `bridge` must be a live handle; `fd` must be a valid DMABUF descriptor owned
/// by the caller for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn g2g_bridge_push_dmabuf(
    bridge: *mut G2gBridge,
    fd: c_int,
    stride: u32,
    offset: u32,
    pts_ns: u64,
) -> c_int {
    // SAFETY: caller contract.
    let Some(bridge) = (unsafe { bridge.as_mut() }) else {
        return 0;
    };
    let meta = bridge.take_frame_meta();
    // Duplicate the fd: GStreamer retains ownership of the buffer's original, and
    // the g2g `OwnedDmaBuf` closes only this dup on drop.
    extern "C" {
        fn dup(fd: c_int) -> c_int;
    }
    // SAFETY: `dup` on a valid fd returns a new owned fd or -1.
    let dup_fd = unsafe { dup(fd) };
    if dup_fd < 0 {
        return 0;
    }
    // SAFETY: `dup_fd` is a fresh fd this call solely owns; ownership transfers
    // to the `OwnedDmaBuf`, which closes it on drop.
    let dmabuf = unsafe { g2g_core::memory::OwnedDmaBuf::from_raw(dup_fd, stride, offset) };
    c_int::from(
        bridge
            .graph
            .push_frame(MemoryDomain::DmaBuf(dmabuf), pts_ns, meta),
    )
}

const PULL_ENDED: c_int = -1;
const PULL_UNSUPPORTED_DOMAIN: c_int = -2;
const PULL_GRAPH_FAILED: c_int = -3;

#[cfg(target_os = "linux")]
fn dmabuf_planes(dmabuf: &OwnedDmaBuf, output_caps: Option<&Caps>) -> Option<GstVideoPlanes> {
    let Some(Caps::RawVideo {
        format,
        width: Dim::Fixed(width),
        height: Dim::Fixed(height),
        ..
    }) = output_caps
    else {
        return None;
    };
    GstVideoPlanes::of_dmabuf(dmabuf, *format, *width, *height)
}

// gst has no dma-buf memory off Linux
#[cfg(not(target_os = "linux"))]
fn dmabuf_planes(_dmabuf: &OwnedDmaBuf, _output_caps: Option<&Caps>) -> Option<GstVideoPlanes> {
    None
}

/// Block until the next processed frame and lend it to C via `*out`. Returns 1
/// with `*out` filled (`kind` selects the system-bytes vs dma-buf payload), -1 at
/// end-of-stream (or null handle), -2 for a memory domain the shell cannot hand
/// back or a dma-buf whose modifier differs from the output caps, -3 when the sub-graph stopped with an error (caps that did not
/// negotiate, an element that failed). The embedded `appsink` takes dma-buf or
/// system memory, so the auto-plug downloads a wgpu or CUDA frame first; -2 is
/// left for a domain g2g has no download converter for.
///
/// # Safety
/// `bridge` must be a live handle; `out` must point to writable [`G2gOut`].
#[no_mangle]
pub unsafe extern "C" fn g2g_bridge_pull_buf(bridge: *mut G2gBridge, out: *mut G2gOut) -> c_int {
    // SAFETY: caller contract.
    let Some(bridge) = (unsafe { bridge.as_mut() }) else {
        return PULL_ENDED;
    };
    let Some(frame) = bridge.graph.pull_blocking() else {
        return match bridge.graph.shutdown() {
            Ok(_) => PULL_ENDED,
            Err(_) => PULL_GRAPH_FAILED,
        };
    };
    let boxed = Box::new(frame);
    let pts_ns = boxed.timing.pts_ns;
    let cout = match &boxed.domain {
        g2g_core::MemoryDomain::System(slice) => G2gOut {
            kind: 0,
            data: slice.as_slice().as_ptr(),
            len: slice.as_slice().len(),
            fd: -1,
            planes: GstVideoPlanes::default(),
            pts_ns,
            owner: ptr::null_mut(),
        },
        // the C side describes the buffer by the output caps alone
        g2g_core::MemoryDomain::DmaBuf(dmabuf)
            if dmabuf.modifier() != bridge.graph.output_modifier() =>
        {
            g2g_core::g2g_error!(
                g2g_core::log::Target::category("g2g-bridge"),
                "the output caps declare modifier {:#x} but the frame has {:#x}",
                bridge.graph.output_modifier(),
                dmabuf.modifier()
            );
            return PULL_UNSUPPORTED_DOMAIN;
        }
        g2g_core::MemoryDomain::DmaBuf(dmabuf) => {
            let Some(planes) = dmabuf_planes(dmabuf, bridge.output_caps.as_ref()) else {
                g2g_core::g2g_error!(
                    g2g_core::log::Target::category("g2g-bridge"),
                    "the dma-buf planes do not fit the output caps {:?}",
                    bridge.output_caps
                );
                return PULL_UNSUPPORTED_DOMAIN;
            };
            G2gOut {
                kind: 1,
                data: ptr::null(),
                len: 0,
                fd: dmabuf.as_raw(),
                planes,
                pts_ns,
                owner: ptr::null_mut(),
            }
        }
        _ => return PULL_UNSUPPORTED_DOMAIN,
    };
    // Only now transfer ownership (so an early `-2` return does not leak the box).
    let mut cout = cout;
    cout.owner = Box::into_raw(boxed).cast::<c_void>();
    // SAFETY: caller contract: `out` is writable.
    unsafe { *out = cout };
    1
}

/// Release a frame lent by [`g2g_bridge_pull_buf`]. Passing a zeroed/owner-null
/// `out` is a no-op.
///
/// # Safety
/// `out` must point to a [`G2gOut`] filled by [`g2g_bridge_pull_buf`] and not
/// already released.
#[no_mangle]
pub unsafe extern "C" fn g2g_bridge_out_release(out: *mut G2gOut) {
    // SAFETY: caller contract.
    let Some(out) = (unsafe { out.as_mut() }) else {
        return;
    };
    if out.owner.is_null() {
        return;
    }
    // SAFETY: `owner` came from `Box::into_raw(Box<Frame>)` in pull_buf. Dropping
    // it releases the system slice or closes the dma-buf fd.
    drop(unsafe { Box::from_raw(out.owner.cast::<Frame>()) });
    out.owner = ptr::null_mut();
    out.data = ptr::null();
    out.len = 0;
    out.fd = -1;
}

/// # Safety
/// `bridge` must be a live handle, and every pointer in `mtd` null or valid for
/// its length during this call.
#[cfg(feature = "gst-analytics")]
#[no_mangle]
pub unsafe extern "C" fn g2g_bridge_in_mtd(
    bridge: *mut G2gBridge,
    mtd: *const G2gAnalyticsMtd,
    frame_width: u32,
    frame_height: u32,
) {
    // SAFETY: caller contract.
    let (Some(bridge), Some(mtd)) = (unsafe { bridge.as_mut() }, unsafe { mtd.as_ref() }) else {
        return;
    };
    // SAFETY: caller contract on the pointers inside `mtd`.
    unsafe { bridge.analytics_in.read(mtd, frame_width, frame_height) };
}

/// # Safety
/// `bridge` must be a live handle.
#[cfg(feature = "gst-analytics")]
#[no_mangle]
pub unsafe extern "C" fn g2g_bridge_in_relation(
    bridge: *mut G2gBridge,
    from: u32,
    to: u32,
    kind: u32,
) {
    // SAFETY: caller contract.
    if let Some(bridge) = unsafe { bridge.as_mut() } {
        bridge.analytics_in.relate(from, to, kind);
    }
}

/// # Safety
/// `bridge` must be a live handle, and `out` filled by [`g2g_bridge_pull_buf`]
/// and not yet released.
#[cfg(feature = "gst-analytics")]
#[no_mangle]
pub unsafe extern "C" fn g2g_bridge_out_analytics(
    bridge: *mut G2gBridge,
    out: *const G2gOut,
    frame_width: u32,
    frame_height: u32,
) -> G2gAnalyticsPlan {
    // SAFETY: caller contract.
    let Some(bridge) = (unsafe { bridge.as_mut() }) else {
        return G2gAnalyticsPlan::default();
    };
    // SAFETY: caller contract.
    let out = unsafe { out.as_ref() };
    // SAFETY: a non-null `owner` is the `Box<Frame>` pull_buf lent.
    let frame = out.and_then(|out| unsafe { out.owner.cast::<Frame>().as_ref() });
    let meta = frame.and_then(|frame| frame.meta.get::<AnalyticsMeta>());
    bridge.analytics_out.plan(meta, frame_width, frame_height)
}

/// Signal EOS, join the run thread, and free the handle. Passing null is a
/// no-op.
///
/// # Safety
/// `bridge` must be a handle from [`g2g_bridge_create`] not already destroyed.
#[no_mangle]
pub unsafe extern "C" fn g2g_bridge_destroy(bridge: *mut G2gBridge) {
    if bridge.is_null() {
        return;
    }
    // SAFETY: caller contract: `bridge` came from `Box::into_raw` and is freed
    // once. Dropping the inner `BridgeGraph` signals EOS and joins its thread.
    drop(unsafe { Box::from_raw(bridge) });
}

/// Borrow a C string as `&str`, or `None` for null / non-UTF-8.
///
/// # Safety
/// `p`, if non-null, must be a valid NUL-terminated C string.
unsafe fn opt_str<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    // SAFETY: caller contract on `p`.
    unsafe { core::ffi::CStr::from_ptr(p) }.to_str().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" {
        fn g2g_bridge_planes_size() -> usize;
        fn g2g_bridge_out_size() -> usize;
    }

    #[test]
    fn planes_match_the_c_struct() {
        // SAFETY: returns a sizeof, no arguments.
        let c_size = unsafe { g2g_bridge_planes_size() };
        assert_eq!(c_size, core::mem::size_of::<GstVideoPlanes>());
    }

    #[test]
    fn out_matches_the_c_struct() {
        // SAFETY: returns a sizeof, no arguments.
        let c_size = unsafe { g2g_bridge_out_size() };
        assert_eq!(c_size, core::mem::size_of::<G2gOut>());
    }

    // gst maps an empty buffer to a null pointer
    #[test]
    fn an_empty_buffer_with_a_null_pointer_goes_through() {
        let caps = c"video/x-raw,format=RGBA,width=2,height=2,framerate=30/1";
        // SAFETY: the strings are NUL-terminated and outlive the call.
        let bridge = unsafe { g2g_bridge_create(c"identity".as_ptr(), caps.as_ptr(), ptr::null()) };
        assert!(!bridge.is_null(), "the bridge builds");
        // SAFETY: `bridge` is live, and a null pointer covers no bytes.
        assert_eq!(unsafe { g2g_bridge_push_buf(bridge, ptr::null(), 0, 0) }, 1);
        // SAFETY: as above, the call fails before it reads the 16 bytes.
        let pushed = unsafe { g2g_bridge_push_buf(bridge, ptr::null(), 16, 0) };
        assert_eq!(pushed, 0, "16 bytes at a null pointer are refused");
        // SAFETY: `bridge` came from `g2g_bridge_create` and is destroyed once.
        unsafe { g2g_bridge_destroy(bridge) };
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_dmabuf_hands_its_own_plane_layout_to_c() {
        use g2g_core::meta::{Plane, PlaneLayout};
        use g2g_core::RawVideoFormat;
        use std::os::fd::IntoRawFd;

        let (width, height, stride, chroma_offset) = (16, 8, 64, 64 * 16);
        let caps = c"video/x-raw(memory:DMABuf),format=DMA_DRM,drm-format=NV12,width=16,height=8,framerate=30/1";
        // SAFETY: the strings are NUL-terminated and outlive the call.
        let bridge = unsafe { g2g_bridge_create(c"identity".as_ptr(), caps.as_ptr(), ptr::null()) };
        assert!(!bridge.is_null(), "the bridge builds");
        // chroma follows padded luma rows, past where plane 0's stride and the height put it
        let layout = PlaneLayout::new(&[
            Plane { offset: 0, stride },
            Plane {
                offset: chroma_offset,
                stride,
            },
        ])
        .expect("two planes");
        let fd = std::fs::File::open("/dev/null")
            .expect("open /dev/null")
            .into_raw_fd();
        // SAFETY: `fd` is a fresh fd this test solely owns; ownership transfers to the OwnedDmaBuf.
        let dmabuf =
            unsafe { OwnedDmaBuf::from_raw(fd, stride as u32, 0) }.with_plane_layout(layout);
        // SAFETY: `bridge` is the live handle created above.
        let graph = unsafe { &(*bridge).graph };
        assert!(graph.push_dmabuf(dmabuf, 0));

        let mut out = core::mem::MaybeUninit::<G2gOut>::uninit();
        // SAFETY: `bridge` is live and `out` is writable.
        assert_eq!(unsafe { g2g_bridge_pull_buf(bridge, out.as_mut_ptr()) }, 1);
        // SAFETY: a return of 1 fills `out`.
        let mut out = unsafe { out.assume_init() };
        let expected = GstVideoPlanes::of_layout(&layout, RawVideoFormat::Nv12, width, height)
            .expect("the layout fits NV12");
        assert_eq!(out.planes, expected);
        // SAFETY: `out` came from `g2g_bridge_pull_buf` and is released once.
        unsafe { g2g_bridge_out_release(&mut out) };
        // SAFETY: `bridge` came from `g2g_bridge_create` and is destroyed once.
        unsafe { g2g_bridge_destroy(bridge) };
    }
}
