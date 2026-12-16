// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! Application source (`appsrc`): the application pushes buffers into a running
//! pipeline, the `gst-appsrc` analog.
//!
//! The element and the application live on different threads (the pipeline runs
//! on its own thread, e.g. via `g2g-capi`), so the hand-off is a bounded
//! [`g2g_core::runtime`] channel: pushing wakes the element's `run` arm through
//! the runtime's `Waker`, the same cross-thread wake the Python host relies on.
//!
//! Because the registry builds elements from a parameterless `fn` (the
//! `gst-launch` model), the application cannot hand the element a channel
//! directly. Instead it [`register_appsrc`]s a named feed *before* launch; the
//! `appsrc channel=<name>` element claims the matching receiver at
//! `configure_pipeline`. The name defaults to `"default"` for the common
//! single-`appsrc` pipeline.
//!
//! v1 copies the pushed bytes into a `System` frame; a zero-copy lend (a foreign
//! buffer with a free callback) is a planned follow-up.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};

use spin::Mutex;

use g2g_core::frame::Frame;
use g2g_core::memory::{DomainSet, MemoryDomainKind, OwnedDmaBuf, SystemSlice};
use g2g_core::meta::FrameMetaSet;
use g2g_core::runtime::{bounded, Receiver, Sender, SourceLoop};
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata, FrameTiming, G2gError,
    MemoryDomain, OutputSink, PipelinePacket, PropError, PropKind, PropValue, PropertySpec,
    RawVideoFormat,
};
use g2g_core::{Dim, Rate};

use crate::capsfilter::parse_caps_set;
use crate::memory_domain_names::{domain_names, parse_domains};

/// Bounded depth of the application -> element feed. A push past this returns
/// "full" rather than blocking, so a fast producer never stalls; the pipeline
/// drains it as it runs.
const FEED_DEPTH: usize = 16;

/// One item crossing the feed channel: a frame in some memory domain (an owned
/// or foreign-lent `System` slice, or an imported `DmaBuf` descriptor) or the
/// end-of-stream marker.
#[derive(Debug)]
enum AppItem {
    Frame {
        domain: MemoryDomain,
        pts_ns: u64,
        meta: FrameMetaSet,
    },
    Eos,
}

/// Named feed receivers, keyed by the `appsrc channel` property. Populated by
/// [`register_appsrc`] (application side) and drained once by the matching
/// element at `configure_pipeline`. A global is the bridge the parameterless
/// `fn` factory forces; entries are removed on pickup so they neither leak nor
/// collide across runs.
static FEEDS: Mutex<BTreeMap<String, Receiver<AppItem>>> = Mutex::new(BTreeMap::new());

/// The application's handle to push buffers into an `appsrc channel=<name>`.
/// Cloneable producer; the feed closes (and the source emits EOS) when every
/// handle drops, or on an explicit [`end_of_stream`](AppSrcFeed::end_of_stream).
#[derive(Debug, Clone)]
pub struct AppSrcFeed {
    tx: Sender<AppItem>,
}

impl AppSrcFeed {
    /// Push one buffer with presentation timestamp `pts_ns`, copying `data` into
    /// an owned `System` frame. Returns `false` if the feed is full (retry
    /// later) or the pipeline has gone away.
    pub fn push(&self, data: &[u8], pts_ns: u64) -> bool {
        self.push_slice(
            SystemSlice::from_boxed(data.to_vec().into_boxed_slice()),
            pts_ns,
        )
    }

    /// Push one buffer and wait for channel capacity. Returns `false` only if
    /// the pipeline has gone away.
    #[cfg(feature = "std")]
    pub fn push_blocking(&self, data: &[u8], pts_ns: u64) -> bool {
        self.push_slice_blocking(
            SystemSlice::from_boxed(data.to_vec().into_boxed_slice()),
            pts_ns,
        )
    }

    /// Push a pre-built buffer, for the zero-copy path: pass a
    /// [`SystemSlice::from_foreign`] to lend the application's bytes without a
    /// copy (the free callback fires when the frame is finally dropped).
    /// Returns `false` (releasing `slice`) if the feed is full or closed.
    pub fn push_slice(&self, slice: SystemSlice, pts_ns: u64) -> bool {
        self.push_frame(MemoryDomain::System(slice), pts_ns, FrameMetaSet::new())
    }

    pub fn push_frame(&self, domain: MemoryDomain, pts_ns: u64, meta: FrameMetaSet) -> bool {
        self.tx
            .try_send(AppItem::Frame {
                domain,
                pts_ns,
                meta,
            })
            .is_ok()
    }

    /// Push a pre-built buffer and wait for channel capacity. Returns `false`
    /// only if the pipeline has gone away.
    #[cfg(feature = "std")]
    pub fn push_slice_blocking(&self, slice: SystemSlice, pts_ns: u64) -> bool {
        g2g_core::runtime::block_on(self.tx.send(AppItem::Frame {
            domain: MemoryDomain::System(slice),
            pts_ns,
            meta: FrameMetaSet::new(),
        }))
        .is_ok()
    }

    /// Push an imported DMABUF frame: the descriptor stays on the GPU/producer,
    /// no bytes are copied. `dmabuf` owns its fd (dup it from the producer's, so
    /// the two lifetimes are independent). Returns `false` (dropping `dmabuf`,
    /// which closes its fd) if the feed is full or closed. The element's
    /// `output-domains` must include `dmabuf`, and the downstream element must
    /// accept the `DmaBuf` memory domain; a system-memory consumer needs an
    /// import/download step first.
    pub fn push_dmabuf(&self, dmabuf: OwnedDmaBuf, pts_ns: u64) -> bool {
        self.push_frame(MemoryDomain::DmaBuf(dmabuf), pts_ns, FrameMetaSet::new())
    }

    /// Signal end-of-stream: the source emits a final `Eos` and `run` returns.
    pub fn end_of_stream(&self) -> bool {
        self.tx.try_send(AppItem::Eos).is_ok()
    }

    /// Signal end-of-stream and wait for channel capacity.
    #[cfg(feature = "std")]
    pub fn end_of_stream_blocking(&self) -> bool {
        g2g_core::runtime::block_on(self.tx.send(AppItem::Eos)).is_ok()
    }
}

/// Register a feed under `channel` and return the application's push handle. Call
/// before launching the pipeline that contains `appsrc channel=<channel>`.
pub fn register_appsrc(channel: &str) -> AppSrcFeed {
    let (tx, rx) = bounded::<AppItem>(FEED_DEPTH);
    FEEDS.lock().insert(channel.to_string(), rx);
    AppSrcFeed { tx }
}

/// Nominal output caps for the registry / autoplug descriptor. The real caps
/// come from the `caps` property at parse time (via [`AppSrc::intercept_caps`]).
fn nominal_caps() -> Caps {
    Caps::RawVideo {
        format: RawVideoFormat::Rgba8,
        width: Dim::Fixed(320),
        height: Dim::Fixed(240),
        framerate: Rate::Fixed(30 << 16),
        interlace: g2g_core::Interlace::Any,
        colorimetry: g2g_core::Colorimetry::UNKNOWN,
        pixel_aspect: g2g_core::PixelAspect::Any,
    }
}

/// Application push source. Set its `caps` (fully fixed, `gst-launch` syntax) and
/// `channel` properties; buffers arrive from the matching [`register_appsrc`].
/// `output-domains` declares the memory domains the pushed frames come in
/// (default `system`); a frame in any other domain fails the run.
///
/// # Example
///
/// ```no_run
/// use g2g_plugins::appsrc::{register_appsrc, AppSrc};
///
/// // gst-launch: appsrc channel=cam caps=video/x-raw,format=RGBA,width=320,height=240,framerate=30/1 ! fakesink
/// let feed = register_appsrc("cam");
/// let src = AppSrc::new();
/// let rgba = vec![0u8; 320 * 240 * 4];
/// feed.push(&rgba, 0);
/// ```
#[derive(Debug)]
pub struct AppSrc {
    channel: String,
    caps: Option<(String, Caps)>,
    output_domains: DomainSet,
    configured: bool,
    feed: Option<Receiver<AppItem>>,
    seq: u64,
}

impl Default for AppSrc {
    fn default() -> Self {
        Self {
            channel: String::new(),
            caps: None,
            output_domains: DomainSet::only(MemoryDomainKind::System),
            configured: false,
            feed: None,
            seq: 0,
        }
    }
}

impl AppSrc {
    pub fn new() -> Self {
        Self::default()
    }

    fn channel_name(&self) -> &str {
        if self.channel.is_empty() {
            "default"
        } else {
            &self.channel
        }
    }
}

impl SourceLoop for AppSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;
    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(
            self.caps
                .as_ref()
                .map(|(_, caps)| caps.clone())
                .ok_or(G2gError::CapsMismatch),
        )
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        let constraint = match &self.caps {
            Some((_, caps)) => Ok(CapsConstraint::Produces(CapsSet::one(caps.clone()))),
            None => Err(G2gError::CapsMismatch),
        };
        core::future::ready(constraint)
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        if self.caps.is_none() {
            return Err(G2gError::CapsMismatch);
        }
        // Claim the application's feed registered under this channel. Absent one,
        // there is no producer, so fail startup loudly rather than hang.
        self.feed = FEEDS.lock().remove(self.channel_name());
        if self.feed.is_none() {
            return Err(G2gError::NotConfigured);
        }
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let feed = self.feed.take().ok_or(G2gError::NotConfigured)?;
            let keyframe = self
                .caps
                .as_ref()
                .is_some_and(|(_, caps)| caps.is_raw_media());
            let mut pushed = 0u64;
            // The loop ends when the pattern stops matching: an explicit
            // `AppItem::Eos`, or `None` once every feed handle has dropped.
            while let Some(AppItem::Frame {
                domain,
                pts_ns,
                meta,
            }) = feed.recv().await
            {
                if !self.output_domains.contains(domain.kind()) {
                    return Err(G2gError::UnsupportedDomain);
                }
                let frame = Frame {
                    domain,
                    timing: FrameTiming {
                        pts_ns,
                        dts_ns: pts_ns,
                        keyframe,
                        ..FrameTiming::default()
                    },
                    sequence: self.seq,
                    meta,
                };
                self.seq += 1;
                out.push(PipelinePacket::DataFrame(frame)).await?;
                pushed += 1;
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(pushed)
        })
    }

    fn output_memory(&self) -> MemoryDomainKind {
        self.output_domains
            .preferred()
            .unwrap_or(MemoryDomainKind::System)
    }

    fn output_domains(&self) -> DomainSet {
        self.output_domains
    }

    fn properties(&self) -> &'static [PropertySpec] {
        APPSRC_PROPS
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "channel" => {
                self.channel = value.as_str().ok_or(PropError::Type)?.to_string();
                Ok(())
            }
            "caps" => {
                let s = value.as_str().ok_or(PropError::Type)?;
                let set = parse_caps_set(s).ok_or(PropError::Value)?;
                // appsrc declares a single fixed output; take the first
                // alternative (a fully-specified caps yields exactly one).
                let caps = set
                    .alternatives()
                    .first()
                    .cloned()
                    .ok_or(PropError::Value)?;
                self.caps = Some((s.to_string(), caps));
                Ok(())
            }
            "output-domains" => {
                self.output_domains = parse_domains(value.as_str().ok_or(PropError::Type)?)?;
                Ok(())
            }
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "channel" => Some(PropValue::Str(self.channel_name().to_string())),
            "caps" => self
                .caps
                .as_ref()
                .map(|(text, _)| PropValue::Str(text.clone())),
            "output-domains" => Some(PropValue::Str(domain_names(self.output_domains))),
            _ => None,
        }
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "Application source",
            "Source",
            "Emits buffers the application pushes in via register_appsrc / g2g_appsrc_push",
            crate::AARON_BOXER,
        )
    }
}

static APPSRC_PROPS: &[PropertySpec] = &[
    PropertySpec::new("channel", PropKind::Str, "feed name matching register_appsrc (default \"default\")"),
    PropertySpec::new("caps", PropKind::Str, "fixed output caps, gst-launch syntax (e.g. video/x-raw,format=RGBA,width=320,height=240,framerate=30/1)"),
    PropertySpec::new("output-domains", PropKind::Str, "comma-separated set of memory domains the pushed frames come in, e.g. dmabuf (default system)"),
];

/// The registry needs this source's declared output caps; see `nominal_caps`.
pub fn registered_output_caps() -> Caps {
    nominal_caps()
}
