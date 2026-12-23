// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! DASH source (DashSrc, `dash` feature): fetches an MPD manifest, selects a
//! Representation (simple bandwidth-capped ABR), and streams its fMP4 init +
//! media segments downstream as a `Caps::ByteStream{IsoBmff}` for `fmp4demux`,
//! or its MPEG-TS segments as `Caps::ByteStream{MpegTs}` for `tsdemux`, then
//! `Eos`. The [`mpd`](crate::mpd) parser does the manifest work; this adds
//! the fetching (via `reqwest`, shared with [`HlsSrc`](crate::hlssrc)) and the
//! `SegmentTemplate` `$Number$` / `$Time$` addressing.
//!
//! `SegmentList` is also supported: an explicit ordered list of
//! `<SegmentURL>` entries, each a `@media` URL and/or a `mediaRange` byte range
//! of the `BaseURL` resource, with an `<Initialization>` (`sourceURL` / `range`).
//! A range-only entry fetches just its sub-range with an HTTP `Range` request,
//! the DASH analog of HLS `#EXT-X-BYTERANGE`, so a single-file CMAF DASH stream
//! plays.
//!
//! Live (`type="dynamic"`): the MPD is reloaded on its refresh period, and
//! every addressing mode but `SegmentBase` gets its available segment window
//! from the wall clock against `availabilityStartTime` + `Period@start`, bounded
//! by `timeShiftBufferDepth`: a `SegmentTimeline` or `SegmentList` entry listed
//! ahead of its availability time is held back like a `@duration` segment.
//! Playback starts `suggestedPresentationDelay` behind the live edge
//! (see [`presentation_delay_secs`]) rather than replaying the whole window. An
//! `@availabilityTimeOffset` moves each segment's availability that many seconds
//! ahead of its nominal completion, so a chunked low-latency packager's newest
//! segment is fetched while it is still being written.
//!
//! That wall clock is the server's: the local clock plus the offset measured
//! from the first `UTCTiming` source whose scheme is supported (`direct`,
//! `http-head`, `http-xsdate`, `http-iso`, `http-ntp`, `ntp`, `sntp`) and that
//! answers, the next one being tried when one fails. It is re-measured every 30
//! minutes, or every 30 seconds after a failed measurement, as gst's
//! `dashdemux` does.
//!
//! Segment times are period-relative presentation times: a template's
//! `@presentationTimeOffset` is already off them (`$Time$` URLs keep the media
//! value). Seek targets and stream time are presentation time across the whole
//! MPD, a segment's time plus its Period's `@start`, as in gst's `dashdemux`.
//!
//! Multi-period: the Periods play through back to back, each with its own
//! `BaseURL` / template / Representation choice. The first media of a Period
//! goes out behind a [`PipelinePacket::Segment`] that maps its timestamps onto
//! the presentation time of the Period start, so running time and stream time
//! both continue across the boundary. A seek finds the Period holding the target
//! first, then the segment.
//!
//! CMAF chunked consumption (`low-latency`): a segment response is read as
//! a stream and each complete chunk (`styp` / `moof`+`mdat`) is pushed downstream
//! as it arrives, so the media of a segment the packager is still writing flows at
//! chunk latency instead of segment latency. `@availabilityTimeOffset` decides
//! *when* such a segment is fetched, this decides how it is consumed.
//!
//! Scope: one `DataFrame` per segment (per chunk under `low-latency`);
//! `SegmentBase` (`sidx`-indexed single resource), `SegmentList` and both
//! `SegmentTemplate` profiles.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use g2g_core::log::LogSource;
use g2g_core::query::LatencyReport;
use g2g_core::runtime::{
    eos_then_wait_for_seek, flushing_only, ContentKeyStore, PropTarget, SeekController, SeekFormat,
    SeekRefusal, SourceLoop, KEEP_TARGET_LATENCY,
};
use g2g_core::time::ticks_to_ns;
use g2g_core::{
    g2g_debug, g2g_error, g2g_warn, BusHandle, ByteStreamEncoding, Caps, CapsConstraint, CapsSet,
    ClockSync, ConfigureOutcome, ElementMetadata, G2gError, OutputSink, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, RunningProperties, Seek, Segment, StreamType,
};

use crate::abr::BandwidthEstimator;
use crate::adaptiveseek::{
    unless_seek, AdaptiveTimeline, FinishedOrSeek, LiveWindow, SharedOrigin,
};
use crate::cenc::{new_key_handle, sample_kids, CencKeyHandle};
use crate::clearkey::{default_kids, LicenseClient};
use crate::dashcatchup::{LatencyControl, LatencyTarget, UpcomingSegment};
use crate::dashclock::{local_now_unix, RequestSpan, ServerClock};
use crate::dashevents::{SegmentPlace, SpliceCue, SpliceEventReader};
use crate::dashtiles::{
    state_absent_tiles, BaseSegment, Selection, SelectionId, TileMode, TileView,
    VisibleRegionController,
};
use crate::dashts::{EventUnitReader, TsChunker};
use crate::fetch::{
    body_read_err, byte_frame, get_bytes_retrying, get_range_bytes_retrying, get_response_retrying,
    get_text, get_text_retrying, is_file_url, is_origin_failure, resolve_url, unless_stalled,
    FetchRetry, MAX_MANIFEST_BYTES, MAX_SEGMENT_BYTES,
};
use crate::fmp4::CmafChunker;
use crate::fmp4segment::{earliest_media_ns, first_track_timeline, TrackTimeline};
use crate::httperror::http_err;
use crate::httpsrc::{cookie_jar, validate_cookies, COOKIES_PROPERTY};
use crate::mpd::{
    live_start_offset, parse, parse_sidx, AdaptationSet, ByteRange, LiveEdge, Mpd, Period,
    Representation, ResolvedSegment,
};

/// Fallback distance behind the live edge when the MPD suggests none, in ms.
/// DASH has no equivalent of the HLS three-target-duration rule (RFC 8216
/// §6.3.3): DASH-IF leaves the choice to the client and says only that
/// `suggestedPresentationDelay` wins when present. GStreamer `dashdemux`
/// defaults its `presentation-delay` property to 10s, so match that.
const DEFAULT_PRESENTATION_DELAY_MS: u64 = 10_000;

// no retry, so a wrong URL fails the start at once
async fn fetch_manifest(
    client: &reqwest::Client,
    url: &str,
) -> Result<(Mpd, RequestSpan), G2gError> {
    let sent_unix = local_now_unix();
    let text = get_text(client, url, MAX_MANIFEST_BYTES).await?;
    parse_manifest(&text, sent_unix)
}

async fn reload_manifest(
    client: &reqwest::Client,
    url: &str,
) -> Result<(Mpd, RequestSpan), G2gError> {
    let sent_unix = local_now_unix();
    let text = get_text_retrying(client, url, MAX_MANIFEST_BYTES, FetchRetry::BUDGETED).await?;
    parse_manifest(&text, sent_unix)
}

fn parse_manifest(text: &str, sent_unix: f64) -> Result<(Mpd, RequestSpan), G2gError> {
    let request = RequestSpan {
        sent_unix,
        answered_unix: local_now_unix(),
    };
    let mpd = parse(text).map_err(|_| G2gError::CapsMismatch)?;
    Ok((mpd, request))
}

fn period_base_url(manifest_url: &str, mpd: &Mpd, period: &Period) -> String {
    let mpd_base = match &mpd.base_url {
        Some(base) => resolve_url(manifest_url, base),
        None => String::from(manifest_url),
    };
    match &period.base_url {
        Some(base) => resolve_url(&mpd_base, base),
        None => mpd_base,
    }
}

// what a DashSrc sends first: the init segment, or the first segment of an MPEG-TS Representation
#[derive(Debug)]
pub(crate) struct FirstMedia {
    // the DashSrc content that plays it
    pub(crate) content: Option<StreamType>,
    pub(crate) encoding: ByteStreamEncoding,
    pub(crate) bytes: Vec<u8>,
    // the MPD is live and has a ServiceDescription with the latency to play it at
    pub(crate) has_target_latency: bool,
}

// the AdaptationSet `source` plays, then the audio one when that is another, without those that have no init segment
pub(crate) async fn first_media(source: DashSrc) -> Result<Vec<FirstMedia>, G2gError> {
    let client = source.http_client()?;
    let manifest_url = &source.url;
    let (mpd, _) = fetch_manifest(&client, manifest_url).await?;
    let mut media: Vec<FirstMedia> = Vec::new();
    let mut played_set: Option<&AdaptationSet> = None;
    for content in [source.content, Some(StreamType::Audio)] {
        let first = mpd.periods.iter().enumerate().find_map(|(index, period)| {
            let set = period.adaptation_set(content, &source.audio_language)?;
            Some((index, set, set.select(source.bandwidth_cap())?))
        });
        let Some((index, set, representation)) = first else {
            continue;
        };
        if played_set.is_some_and(|played_set| core::ptr::eq(played_set, set)) {
            continue;
        }
        played_set.get_or_insert(set);
        let period = &mpd.periods[index];
        let base =
            representation_base(&period_base_url(manifest_url, &mpd, period), representation);
        let encoding = container_of(representation);
        let first_file = match encoding {
            ByteStreamEncoding::MpegTs => {
                let span_secs = period_span_secs(&mpd, index);
                let edge = mpd.live_edge(period, 0.0);
                let (segments, ..) = load_rep(
                    &client,
                    &base,
                    representation,
                    span_secs,
                    edge.as_ref(),
                    local_now_unix(),
                )
                .await?;
                // the oldest segment of a live window can be gone by the time it is requested
                let segment = match mpd.dynamic {
                    true => segments.last(),
                    false => segments.first(),
                };
                segment.map(|segment| (segment.url.clone(), segment.byte_range))
            }
            _ => representation.init(),
        };
        let Some((url, range)) = first_file else {
            continue;
        };
        let bytes =
            fetch_segment(&client, &seg_url(&base, &url), range, FetchRetry::BUDGETED).await?;
        media.push(FirstMedia {
            content,
            encoding,
            bytes,
            has_target_latency: mpd.dynamic && mpd.service_latency.is_some(),
        });
    }
    Ok(media)
}

fn period_start_ns(period: &Period) -> u64 {
    (period.start_secs * 1_000_000_000.0) as u64
}

/// Convert a time in `timescale` units to nanoseconds.
fn to_ns(time: u64, timescale: u32) -> u64 {
    ticks_to_ns(time, timescale.max(1))
}

#[derive(Debug, Clone, Copy)]
struct PlayedSegment {
    time: u64,
    duration: u64,
    timescale: u32,
}

impl PlayedSegment {
    // rounded up, so the segment just played stays played in a finer timescale
    fn rescaled(self, time: u64, timescale: u32) -> u64 {
        let rescaled =
            (u128::from(time) * u128::from(timescale)).div_ceil(u128::from(self.timescale));
        u64::try_from(rescaled).unwrap_or(u64::MAX)
    }

    fn time_in(self, timescale: u32) -> u64 {
        self.rescaled(self.time, timescale)
    }

    // the time @duration gives a segment can be off by half its length, so a SegmentTimeline can list it later
    fn precedes(self, segment: &ResolvedSegment, timescale: u32) -> bool {
        let middle = self.time.saturating_add(self.duration / 2);
        segment.time > self.rescaled(middle, timescale)
    }
}

/// Resolve a segment / init URL against the base. An empty URL means the piece
/// is a byte range of the `BaseURL` resource itself (a pure byte-range
/// `SegmentList` / `Initialization`), so the base is fetched directly.
pub(crate) fn seg_url(base: &str, url: &str) -> String {
    if url.is_empty() {
        String::from(base)
    } else {
        resolve_url(base, url)
    }
}

/// Fetch a segment, issuing a `Range` request when the segment carries a byte
/// sub-range (single-file CMAF), else fetching the whole resource.
pub(crate) async fn fetch_segment(
    client: &reqwest::Client,
    url: &str,
    range: Option<ByteRange>,
    retry: FetchRetry,
) -> Result<Vec<u8>, G2gError> {
    match range {
        Some(r) => {
            get_range_bytes_retrying(client, url, r.offset, r.length, MAX_SEGMENT_BYTES, retry)
                .await
        }
        None => get_bytes_retrying(client, url, MAX_SEGMENT_BYTES, retry).await,
    }
}

// under in-band key rotation only the media names its keys, not the MPD
async fn fetch_named_keys(
    client: &reqwest::Client,
    licenses: &mut Option<LicenseClient>,
    media: &[u8],
) {
    if let Some(licenses) = licenses {
        licenses.fetch_keys(client, sample_kids(media)).await;
    }
}

struct FetchedMedia {
    segment_ahead: Option<Segment>,
    cues_ahead: Vec<SpliceCue>,
    bytes: Vec<u8>,
}

async fn push_cues(
    cues: Vec<SpliceCue>,
    out: &mut dyn OutputSink,
    sequence: u64,
) -> Result<(), G2gError> {
    for cue in cues {
        out.push(cue.into_packet(sequence)).await?;
    }
    Ok(())
}

enum SegmentChunker {
    Cmaf(CmafChunker),
    MpegTs(TsChunker),
}

impl SegmentChunker {
    fn feed(&mut self, bytes: &[u8]) -> Result<(), G2gError> {
        match self {
            Self::Cmaf(chunker) => chunker.feed(bytes),
            Self::MpegTs(chunker) => {
                chunker.feed(bytes);
                Ok(())
            }
        }
    }

    fn next_chunk(&mut self) -> Result<Option<Vec<u8>>, G2gError> {
        match self {
            Self::Cmaf(chunker) => chunker.next_chunk(),
            Self::MpegTs(chunker) => Ok(chunker.next_chunk()),
        }
    }

    fn finish(&mut self) -> Option<Vec<u8>> {
        match self {
            Self::Cmaf(chunker) => chunker.finish(),
            Self::MpegTs(chunker) => chunker.finish(),
        }
    }
}

struct SegmentRequest<'a> {
    client: &'a reqwest::Client,
    url: &'a str,
    retry: FetchRetry,
}

struct AheadOfChunk {
    segment: Option<Segment>,
    cues: Vec<SpliceCue>,
}

/// Consume a segment response as it arrives, pushing each complete CMAF
/// chunk (`styp` / `moof`+`mdat`), or each run of whole transport stream packets,
/// downstream instead of waiting for
/// the whole body, which is what a low-latency packager writing an open segment
/// serves. Returns the total body length (what the ABR estimator measures). The
/// frames pushed concatenate to exactly the response body, so the demuxer sees
/// the same byte stream the whole-response path hands it.
async fn stream_segment_chunks(
    request: SegmentRequest<'_>,
    out: &mut dyn OutputSink,
    sequence: &mut u64,
    licenses: &mut Option<LicenseClient>,
    mut chunker: SegmentChunker,
    mut ahead_of: impl FnMut(&[u8]) -> AheadOfChunk,
) -> Result<usize, G2gError> {
    let SegmentRequest { client, url, retry } = request;
    let mut resp = get_response_retrying(client, url, MAX_SEGMENT_BYTES, retry).await?;
    let mut total = 0usize;
    let mut body_ended = false;
    while !body_ended {
        let received = unless_stalled(retry.stall_limit(), resp.chunk()).await;
        match received.map_err(|failure| body_read_err(url, failure))? {
            Some(bytes) => {
                total = total.saturating_add(bytes.len());
                chunker.feed(&bytes)?;
            }
            None => body_ended = true,
        }
        loop {
            // A response that ends mid-chunk (or carries no `mdat` at all) still forwards
            // its bytes: the demuxer, not the fetch loop, judges the box structure.
            let chunk = match chunker.next_chunk()? {
                Some(chunk) => chunk,
                None if body_ended => match chunker.finish() {
                    Some(tail) => tail,
                    None => break,
                },
                None => break,
            };
            fetch_named_keys(client, licenses, &chunk).await;
            let ahead = ahead_of(&chunk);
            if let Some(segment) = ahead.segment {
                out.push(PipelinePacket::Segment(segment)).await?;
            }
            push_cues(ahead.cues, out, *sequence).await?;
            out.push(PipelinePacket::DataFrame(byte_frame(chunk, *sequence)))
                .await?;
            *sequence += 1;
        }
    }
    Ok(total)
}

/// Resolve a Representation's addressing into the run loop's working set: the
/// ordered segments, the timescale, and the init descriptor. A `SegmentBase`
/// representation fetches + parses its `sidx` here (the only async case); the
/// `sidx` carries the authoritative timescale. Used for the initial pick and on
/// every ABR switch.
///
/// A live Representation instead takes its segments from the wall-clock window
/// (`live`), which is empty until the Period's first segment is available: a
/// `SegmentTimeline` or `SegmentList` entry is held back until its availability
/// time just like a `@duration` segment.
pub(crate) async fn load_rep(
    client: &reqwest::Client,
    base: &str,
    rep: &Representation,
    total_secs: f64,
    live: Option<&LiveEdge>,
    now_unix: f64,
) -> Result<
    (
        Vec<ResolvedSegment>,
        u32,
        Option<(String, Option<ByteRange>)>,
    ),
    G2gError,
> {
    let init = rep.init();
    if let Some(index_range) = rep.segment_base().map(|sb| sb.index_range) {
        let idx_bytes = fetch_segment(
            client,
            &seg_url(base, ""),
            Some(index_range),
            FetchRetry::BUDGETED,
        )
        .await?;
        let sidx = parse_sidx(&idx_bytes).ok_or(G2gError::CapsMismatch)?;
        return Ok((
            sidx.subsegments(index_range.offset),
            sidx.timescale.max(1),
            init,
        ));
    }
    if let Some(segs) =
        live.and_then(|edge| rep.live_segments(edge, now_unix, period_end_secs(total_secs)))
    {
        return Ok((segs, rep.timescale(), init));
    }
    Ok((rep.resolved_segments(total_secs), rep.timescale(), init))
}

/// The declared presentation span of Period `idx` in seconds: its `@duration`,
/// else the gap to the next Period's `@start`, else what remains of
/// `mediaPresentationDuration` after its `@start`. A Period's `@duration`
/// template covers only its own span, so this (not the whole presentation) is
/// what its segment count is computed from.
fn period_span_secs(mpd: &Mpd, idx: usize) -> f64 {
    let period = &mpd.periods[idx];
    if let Some(d) = period.duration_secs {
        return d.max(0.0);
    }
    if let Some(next) = mpd.periods.get(idx + 1) {
        let gap = next.start_secs - period.start_secs;
        if gap > 0.0 {
            return gap;
        }
    }
    (mpd.duration_secs - period.start_secs).max(0.0)
}

fn period_end_secs(span_secs: f64) -> Option<f64> {
    (span_secs > 0.0).then_some(span_secs)
}

/// # Example
///
/// ```no_run
/// use g2g_plugins::dashsrc::DashSrc;
///
/// let source = DashSrc::new("https://example.com/live/manifest.mpd")
///     .with_low_latency()
///     .with_max_bandwidth(6_000_000);
/// ```
#[derive(Debug)]
pub struct DashSrc {
    url: String,
    /// ABR cap: select the highest-bandwidth Representation at or below this
    /// (0 = no cap, pick the highest available).
    max_bandwidth: u64,
    /// Live-MPD reload interval in ms (0 = derive from `minimumUpdatePeriod`).
    reload_interval_ms: u64,
    /// How far behind the live edge a dynamic manifest starts, in ms
    /// (0 = derive; see [`presentation_delay_secs`]).
    presentation_delay_ms: u64,
    /// Optional time-seek channel: resolves a TIME seek to the Period and
    /// then the media segment whose start time precedes the target, flushes,
    /// re-emits the init segment, and resumes there.
    seek: Option<SeekController>,
    /// Throughput-driven ABR: when set, the run loop measures each segment
    /// download and re-selects the Representation whose bandwidth fits the
    /// estimate (under `max_bandwidth`), switching mid-stream (new init re-emitted,
    /// resuming after the last segment played). Off by default (a fixed up-front
    /// Representation).
    abr: bool,
    /// Duration-keyed prebuffer target in ms (0 = off): fetch this much media
    /// ahead before emitting, posting `Buffering` on the attached bus.
    prebuffer_ms: u64,
    /// Consume a segment chunk by chunk as the packager writes it instead
    /// of once its whole response has arrived. Off by default.
    low_latency: bool,
    visible_region: VisibleRegionController,
    skip_hidden_tiles: bool,
    tile_mode: TileMode,
    // None plays the video, or the first AdaptationSet without video
    pub(crate) content: Option<StreamType>,
    // empty plays the first audio AdaptationSet
    audio_language: String,
    shared_origin: Option<SharedOrigin>,
    cookies: String,
    bus: Option<BusHandle>,
    // without a store no license is requested
    content_keys: Option<CencKeyHandle>,
    configured: bool,
    probed: Option<(Mpd, RequestSpan)>,
    container: Option<ByteStreamEncoding>,
    latency: LatencyReport,
    keep_target_latency: bool,
    clock_sync: Option<ClockSync>,
}

impl DashSrc {
    pub fn new(url: impl Into<String>) -> Self {
        let mut source = Self {
            url: String::new(),
            max_bandwidth: 0,
            reload_interval_ms: 0,
            presentation_delay_ms: 0,
            seek: None,
            abr: false,
            prebuffer_ms: 0,
            low_latency: false,
            visible_region: VisibleRegionController::default(),
            skip_hidden_tiles: false,
            tile_mode: TileMode::default(),
            content: None,
            audio_language: String::new(),
            shared_origin: None,
            cookies: String::new(),
            bus: None,
            content_keys: None,
            configured: false,
            probed: None,
            container: None,
            latency: LatencyReport::ZERO,
            keep_target_latency: false,
            clock_sync: None,
        };
        source.set_url(url.into());
        source
    }

    fn set_url(&mut self, url: String) {
        let (location, hints) = crate::uridecodebin::stream_hints(&url);
        if let Some(language) = hints.audio_language {
            self.audio_language = language;
            self.url = String::from(location);
        } else {
            self.url = url;
        }
    }

    /// Play the first audio AdaptationSet in `language`, or in a regional form
    /// of it, when one is listed. A `#audio-lang=` fragment on the URL sets it too.
    pub fn with_audio_language(mut self, language: impl Into<String>) -> Self {
        self.audio_language = language.into();
        self
    }

    /// Consume each segment chunk by chunk as it arrives: the response
    /// body is read as a stream and every complete CMAF chunk
    /// (`styp` / `moof`+`mdat`) is pushed downstream immediately, so a segment a
    /// low-latency packager is still writing plays from its first chunk instead of
    /// its last. The byte stream downstream is unchanged, only its timing.
    ///
    /// An MPEG-TS segment goes on in runs of whole packets.
    ///
    /// Ignored for a byte-range segment (single-file `SegmentList` / `SegmentBase`,
    /// where a server may answer a `Range` with the whole resource) and while
    /// `prebuffer-ms` is set (prebuffering deliberately trades latency for
    /// robustness and owns emission order), and for an H.265 tile set, whose
    /// tile segments are joined; those fetch whole responses.
    pub fn with_low_latency(mut self) -> Self {
        self.low_latency = true;
        self
    }

    pub fn with_visible_region(mut self, controller: VisibleRegionController) -> Self {
        self.visible_region = controller;
        self
    }

    // leaves the hidden tiles of an H.265 tile set grey instead of fetching their lowest quality
    pub fn without_hidden_tiles(mut self) -> Self {
        self.skip_hidden_tiles = true;
        self
    }

    pub fn with_tile_mode(mut self, mode: TileMode) -> Self {
        self.tile_mode = mode;
        self
    }

    /// Play the first AdaptationSet of `content`, for a second source beside
    /// the one playing the video.
    pub fn with_content(mut self, content: StreamType) -> Self {
        self.content = Some(content);
        self
    }

    // every source on one origin keeps the presentation's offsets between its AdaptationSets
    pub(crate) fn with_shared_origin(mut self, origin: SharedOrigin) -> Self {
        self.shared_origin = Some(origin);
        self
    }

    fn tile_view(&self) -> TileView {
        TileView {
            visible: self.visible_region.visible_region(),
            skip_hidden: self.skip_hidden_tiles,
            mode: self.tile_mode,
        }
    }

    /// Buffer this many milliseconds of media (summed segment durations)
    /// before emitting, and again after a flushing seek. `0` disables
    /// prebuffering. The duration-keyed sibling of `HttpSrc::prebuffer-bytes`.
    pub fn with_prebuffer_ms(mut self, ms: u64) -> Self {
        self.prebuffer_ms = ms;
        self
    }

    /// Attach the pipeline bus so prebuffering posts
    /// [`g2g_core::BusMessage::Buffering`] level reports.
    pub fn with_bus(mut self, bus: BusHandle) -> Self {
        self.bus = Some(bus);
        self
    }

    /// Fetch the ClearKey licenses the MPD's `dashif:Laurl` offers into `keys`,
    /// the store the demuxer after this source decrypts with.
    /// [`parse_launch`](g2g_core::runtime::parse_launch) shares one by itself.
    pub fn with_content_keys(mut self, keys: CencKeyHandle) -> Self {
        self.content_keys = Some(keys);
        self
    }

    /// Enable throughput-driven ABR: measure each segment's download and
    /// re-select the Representation whose declared bandwidth fits the smoothed
    /// estimate (under any `max_bandwidth` cap), switching mid-stream and
    /// re-emitting the init segment on a change. Off by default. Shares the
    /// estimator with [`HlsSrc`](crate::hlssrc).
    pub fn with_abr(mut self) -> Self {
        self.abr = true;
        self
    }

    /// Make the source time-seekable: `run` polls `controller` before each
    /// segment fetch and, on a flushing seek, selects the Period and then the
    /// segment containing the target (the last whose start precedes it), emits
    /// `Flush`, re-emits the init segment for a reset downstream demuxer, emits
    /// the post-flush `Segment`, and resumes there. The application keeps a
    /// clone to scrub.
    pub fn with_seek(mut self, controller: SeekController) -> Self {
        self.seek = Some(controller);
        self
    }

    // audio needs a `scaletempo` behind the decoder to play at the changed rate
    pub fn with_keep_target_latency(mut self) -> Self {
        self.keep_target_latency = true;
        self
    }

    /// Cap Representation selection to this bitrate (bits/sec); 0 picks the highest.
    pub fn with_max_bandwidth(mut self, bits_per_sec: u64) -> Self {
        self.max_bandwidth = bits_per_sec;
        self
    }

    /// Override the live-MPD reload interval (ms); 0 derives it from the MPD
    /// `minimumUpdatePeriod`.
    pub fn with_reload_interval_ms(mut self, ms: u64) -> Self {
        self.reload_interval_ms = ms;
        self
    }

    /// Override how far behind the live edge a dynamic manifest starts (ms);
    /// 0 derives it (see [`presentation_delay_secs`]). Larger is more robust
    /// against download stalls, smaller is lower latency.
    pub fn with_presentation_delay_ms(mut self, ms: u64) -> Self {
        self.presentation_delay_ms = ms;
        self
    }

    /// How far behind the live edge to start a dynamic manifest, in seconds:
    /// the `presentation-delay-ms` override when set, else the target latency of
    /// the MPD's `ServiceDescription`, else its `suggestedPresentationDelay` (which DASH-IF says a client should prefer
    /// over any value of its own), else [`DEFAULT_PRESENTATION_DELAY_MS`]. The
    /// available window bounds it, so a delay past the start of the
    /// `timeShiftBufferDepth` window starts at the window front.
    fn presentation_delay_secs(&self, mpd: &Mpd) -> f64 {
        if self.presentation_delay_ms != 0 {
            return self.presentation_delay_ms as f64 / 1000.0;
        }
        mpd.service_latency
            .as_ref()
            .map(|latency| f64::from(latency.target_ms) / 1000.0)
            .or(mpd.suggested_presentation_delay_secs)
            .unwrap_or(DEFAULT_PRESENTATION_DELAY_MS as f64 / 1000.0)
    }

    fn bandwidth_cap(&self) -> Option<u64> {
        (self.max_bandwidth != 0).then_some(self.max_bandwidth)
    }
}

fn container_of(representation: &Representation) -> ByteStreamEncoding {
    match representation.is_mpeg_ts() {
        true => ByteStreamEncoding::MpegTs,
        false => ByteStreamEncoding::IsoBmff,
    }
}

// the longest segment the MPD declares, else the longest gap between the listed segments, as the DASH spec defines it
fn max_segment_duration_secs(mpd: &Mpd, segs: &[ResolvedSegment], timescale: u32) -> f64 {
    mpd.max_segment_duration_secs.unwrap_or_else(|| {
        let longest_gap = segs
            .windows(2)
            .map(|pair| pair[1].time.saturating_sub(pair[0].time))
            .max()
            .unwrap_or(0);
        longest_gap as f64 / f64::from(timescale.max(1))
    })
}

// gst dashdemux's live seek range: the time-shift buffer up to one segment before now, a segment only being available once it ends
fn live_window(
    mpd: &Mpd,
    now_unix: f64,
    segs: &[ResolvedSegment],
    timescale: u32,
) -> Result<LiveWindow, SeekRefusal> {
    let availability_start_unix = mpd
        .availability_start_unix
        .ok_or(SeekRefusal::NoLiveWindow)?;
    let now_secs = now_unix - availability_start_unix;
    if now_secs <= 0.0 {
        return Err(SeekRefusal::NoLiveWindow);
    }
    let start_secs = mpd
        .time_shift_buffer_depth_secs
        .map_or(0.0, |depth| now_secs - depth);
    let stop_secs = now_secs - max_segment_duration_secs(mpd, segs, timescale);
    let to_ns = |secs: f64| (secs.max(0.0) * 1_000_000_000.0) as u64;
    Ok(LiveWindow {
        start_ns: to_ns(start_secs),
        stop_ns: to_ns(stop_secs),
    })
}

fn admit_seek(
    mpd: &Mpd,
    now_unix: f64,
    segs: &[ResolvedSegment],
    timescale: u32,
    seek: Seek,
) -> Result<Seek, SeekRefusal> {
    let seek = flushing_only(seek)?;
    if !mpd.dynamic {
        return Ok(seek);
    }
    live_window(mpd, now_unix, segs, timescale)?.admit(seek)
}

/// The index of the media segment playing at `target_ns`: the first whose end,
/// converted from `timescale` units to ns, is past the target, so a target in a
/// gap between two segments lands on the one after it. A target before the first
/// segment clamps to it, one past the last segment to the last, and empty input
/// returns `0`.
fn segment_for_time(segs: &[ResolvedSegment], timescale: u32, target_ns: u64) -> usize {
    segs.iter()
        .position(|seg| to_ns(seg.time.saturating_add(seg.duration), timescale) > target_ns)
        .unwrap_or(segs.len().saturating_sub(1))
}

pub(crate) const DASHSRC: &str = "dashsrc";

impl LogSource for DashSrc {
    fn log_category(&self) -> &'static str {
        DASHSRC
    }
}

impl PropTarget for DashSrc {
    fn specs(&self) -> &'static [PropertySpec] {
        self.properties()
    }

    fn set(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        self.set_property(name, value)
    }
}

// a manifest without `minimumUpdatePeriod` reloads every second, and a shorter one no faster
const DEFAULT_MANIFEST_RELOAD_MS: u64 = 1000;

fn manifest_reload_ms(minimum_update_period_secs: Option<f64>) -> u64 {
    let declared_ms = minimum_update_period_secs
        .map_or(DEFAULT_MANIFEST_RELOAD_MS, |secs| (secs * 1000.0) as u64);
    declared_ms.max(DEFAULT_MANIFEST_RELOAD_MS)
}

impl DashSrc {
    fn http_client(&self) -> Result<reqwest::Client, G2gError> {
        reqwest::Client::builder()
            .cookie_provider(cookie_jar(&self.url, &self.cookies)?)
            .build()
            .map_err(http_err)
    }

    async fn probe(&mut self) -> Result<(), G2gError> {
        if self.probed.is_some() {
            return Ok(());
        }
        let (mpd, manifest_request) = fetch_manifest(&self.http_client()?, &self.url).await?;
        if mpd.dynamic {
            self.latency = LatencyReport::live(self.prebuffer_ms.saturating_mul(1_000_000), None);
        }
        self.container = mpd
            .periods
            .iter()
            .find_map(|period| {
                period
                    .adaptation_set(self.content, &self.audio_language)?
                    .select(self.bandwidth_cap())
            })
            .map(container_of);
        self.probed = Some((mpd, manifest_request));
        Ok(())
    }
}

pub(crate) fn representation_base(period_base: &str, representation: &Representation) -> String {
    match &representation.base_url {
        Some(url) => resolve_url(period_base, url),
        None => String::from(period_base),
    }
}

impl SourceLoop for DashSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = Pin<Box<dyn Future<Output = Result<Caps, G2gError>> + 'a>>
    where
        Self: 'a;

    fn latency(&self) -> LatencyReport {
        self.latency
    }

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        Box::pin(async move {
            self.probe().await?;
            let encoding = self.container.ok_or(G2gError::CapsMismatch)?;
            Ok(Caps::ByteStream { encoding })
        })
    }

    async fn caps_constraint(&mut self) -> Result<CapsConstraint<'_>, G2gError> {
        let caps = self.intercept_caps().await?;
        Ok(CapsConstraint::Produces(CapsSet::one(caps)))
    }

    fn set_bus(&mut self, bus: BusHandle) {
        self.bus = Some(bus);
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn set_clock_sync(&mut self, sync: ClockSync) {
        self.clock_sync = Some(sync);
    }

    fn seek_format(&self) -> Option<SeekFormat> {
        Some(SeekFormat::Time)
    }

    fn set_seek(&mut self, controller: SeekController) {
        self.seek = Some(controller);
    }

    fn share_content_keys(&mut self) -> Option<ContentKeyStore> {
        Some(self.content_keys.get_or_insert_with(new_key_handle).clone())
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let client = self.http_client()?;
            let cap = self.bandwidth_cap();

            let (mut mpd, manifest_request) = match self.probed.take() {
                Some(probed) => probed,
                None => fetch_manifest(&client, &self.url).await?,
            };
            // every live availability is computed on the server's clock
            let mut clock = ServerClock::default();
            if mpd.dynamic {
                clock.poll(&client, &mpd, manifest_request).await;
            }

            let mut container = self.container;
            let mut sequence = 0u64;
            // Duration-keyed prebuffer window (0 = pass-through); init segments
            // ride it with duration 0 so ordering survives an ABR re-init.
            let mut window =
                crate::segprebuf::SegmentPrebuffer::new(self.prebuffer_ms, self.bus.clone());
            // Fallback duration for the last segment of a list (no successor to
            // diff against): the previous segment's duration.
            let mut last_dur_ns = 0u64;
            let mut init_emitted = false;
            // Largest segment start time already played; on a live reload only
            // segments past it are new (SegmentTimeline times are monotonic).
            let mut last_played: Option<PlayedSegment> = None;
            let mut last_played_file: Option<(String, Option<ByteRange>)> = None;
            let mut playing: Option<SelectionId> = None;
            // ABR throughput estimate, persisted across live reloads. The effective
            // selection cap is the estimate (when ABR is on and a sample exists),
            // else the user `max_bandwidth` cap.
            let mut estimator = BandwidthEstimator::new();
            let sel_cap = |est: &BandwidthEstimator| {
                if self.abr {
                    est.effective_cap(self.max_bandwidth)
                } else {
                    cap
                }
            };
            let mut period_idx = 0usize;
            // A boundary was crossed: the next Period's first media is preceded
            // by a `Segment` carrying the running-time offset.
            let mut boundary_pending = false;
            // the presentation time a seek moved playback to, applied once its Period is loaded
            let mut seek_target_ns: Option<u64> = None;
            // a seek taken while a download was in flight
            let mut taken_seek: Option<Seek> = None;
            // Live playback positions itself once per Period, not on every
            // manifest reload (a reload continues from `last_played`).
            let mut positioned = false;
            // the playing Representation's init, `None` when it has no video track or no init segment
            let mut init_header: Option<crate::fmp4::Header> = None;
            let mut init_timeline: Option<TrackTimeline> = None;
            let mut init_tracks: Vec<crate::fmp4::TrackHeader> = Vec::new();
            // the first playing AdaptationSet's license server, for the keys its samples name
            let mut licenses: Option<LicenseClient> = None;
            let mut splice_events = SpliceEventReader::default();
            let mut timeline = AdaptiveTimeline::new(self.shared_origin.clone());
            if mpd.dynamic {
                period_idx =
                    mpd.live_period_index(clock.now_unix(), self.presentation_delay_secs(&mpd));
            } else if let (Some(origin), Some(first)) = (&self.shared_origin, mpd.periods.first()) {
                // a track that starts late in the first Period keeps its distance from the others
                origin.get_or_init(|| period_start_ns(first));
            }
            let mut latency_control = self
                .clock_sync
                .clone()
                .filter(|_| self.keep_target_latency && mpd.dynamic)
                .map(LatencyControl::new);
            let mut manifest_loaded = tokio::time::Instant::now();
            'manifest: loop {
                let period = &mpd.periods[period_idx];
                let period_start_ns = period_start_ns(period);
                let period_base = period_base_url(&self.url, &mpd, period);
                let delay_secs = self.presentation_delay_secs(&mpd);
                let edge = mpd.live_edge(period, delay_secs);
                let latency_target = LatencyTarget::of(&mpd, period, delay_secs);
                // `SegmentTemplate` ($Number$/$Time$, SegmentTimeline or @duration),
                // an explicit `SegmentList`, or a `sidx`-indexed `SegmentBase` all
                // resolve to one ordered segment list (see `load_rep`). Pick the
                // Representation fitting the current estimate (or the user cap).
                let Some(set) = period.adaptation_set(self.content, &self.audio_language) else {
                    if period_idx + 1 < mpd.periods.len() {
                        // an ad Period can lack the audio or the video of the others
                        period_idx += 1;
                        boundary_pending = true;
                        continue 'manifest;
                    }
                    return Err(G2gError::CapsMismatch);
                };
                // the events go out once when one source plays the video and another the audio
                let sends_events = period
                    .adaptation_set(None, &self.audio_language)
                    .is_some_and(|lead| core::ptr::eq(lead, set));
                let selection = Selection::of(period, set, sel_cap(&estimator), self.tile_view())
                    .ok_or(G2gError::CapsMismatch)?;
                let mut rep = selection.representation;
                let mpeg_ts = rep.is_mpeg_ts();
                if *container.get_or_insert(container_of(rep)) != container_of(rep) {
                    g2g_error!(
                        self,
                        "Representation {} changes the container mid-stream",
                        rep.id
                    );
                    return Err(G2gError::CapsMismatch);
                }
                // a reload can pick another Representation than the one playing
                let selection_id = Some(selection.id());
                if playing != selection_id {
                    playing = selection_id;
                    init_emitted = false;
                }
                let span_secs = period_span_secs(&mpd, period_idx);
                let mut loaded_unix = clock.now_unix();
                let mut base = representation_base(&period_base, rep);
                let (mut segs, mut timescale, mut init) =
                    load_rep(&client, &base, rep, span_secs, edge.as_ref(), loaded_unix).await?;
                // the next live Period can be listed before this one has ended
                let lists_period_end = |rep: &Representation, at_unix: f64| {
                    edge.as_ref().is_none_or(|e| {
                        rep.lists_period_end(e, at_unix, period_end_secs(span_secs))
                    })
                };
                let mut period_listed_whole = lists_period_end(rep, loaded_unix);
                let mut tiles = selection.tile_playback(&period_base, span_secs, edge, loaded_unix);

                // a restarted origin starts its timeline over
                // a Period that has ended can list fewer segments than its open form offered
                let timeline_went_back = mpd.dynamic
                    && period_idx + 1 == mpd.periods.len()
                    && last_played.is_some_and(|played| {
                        segs.last()
                            .is_some_and(|newest| newest.time < played.time_in(timescale))
                    });
                if timeline_went_back {
                    g2g_warn!(
                        self,
                        "{} went back before the last segment played, restarting at its live edge",
                        self.url
                    );
                    out.push(PipelinePacket::Flush).await?;
                    splice_events.forget_sent();
                    period_idx = mpd.live_period_index(clock.now_unix(), delay_secs);
                    last_played = None;
                    last_played_file = None;
                    last_dur_ns = 0;
                    init_emitted = false;
                    positioned = false;
                    latency_control = None;
                    continue 'manifest;
                }

                // the first segments of a new Period can have been offered by the open form of the one before
                let played_in_last_period = segs
                    .iter()
                    .find(|seg| {
                        Some((seg_url(&base, &seg.url), seg.byte_range)) == last_played_file
                    })
                    .filter(|_| mpd.dynamic && !positioned);
                let mut idx = 0usize;
                if let Some(target_ns) = seek_target_ns.take() {
                    idx = segment_for_time(
                        &segs,
                        timescale,
                        target_ns.saturating_sub(period_start_ns),
                    );
                    positioned = true;
                } else if let Some(played) = played_in_last_period {
                    last_played = Some(PlayedSegment {
                        time: played.time,
                        duration: played.duration,
                        timescale,
                    });
                    positioned = true;
                } else if mpd.dynamic && !positioned && !segs.is_empty() {
                    // Live: start near the live edge rather than replaying the whole
                    // available window (the wall-clock window, or every listed
                    // segment when the manifest has no availabilityStartTime).
                    idx = live_start_offset(&segs, timescale, (delay_secs * 1e9) as u64);
                    positioned = true;
                }
                loop {
                    // Apply a pending flushing time seek before the next fetch:
                    // flush, reload the Period containing the target, and re-emit
                    // the init segment (a downstream demuxer reset on the flush
                    // needs its moov again).
                    let seek = taken_seek.take().or_else(|| {
                        self.seek.as_ref().and_then(|controller| {
                            controller.take_seek(|seek| {
                                admit_seek(&mpd, clock.now_unix(), &segs, timescale, seek)
                            })
                        })
                    });
                    if let Some(seek) = seek {
                        // Queued lookahead is pre-seek media: drop it (and
                        // re-arm the prebuffer fill) before flushing.
                        window.clear();
                        splice_events.forget_sent();
                        out.push(PipelinePacket::Flush).await?;
                        period_idx = mpd.period_index_at(seek.start as f64 / 1_000_000_000.0);
                        seek_target_ns = Some(seek.start);
                        // Jumped by index; clear the reload-dedup watermark so
                        // the target segment is not skipped as "already played".
                        last_played = None;
                        last_played_file = None;
                        last_dur_ns = 0;
                        init_emitted = false;
                        boundary_pending = false;
                        timeline.seek(seek);
                        // the viewer chose this distance from the live edge
                        latency_control = None;
                        continue 'manifest;
                    }

                    if !init_emitted {
                        init_header = None;
                        init_timeline = None;
                        init_tracks.clear();
                        licenses = None;
                        if let (Some(keys), Some(playing)) = (&self.content_keys, &playing) {
                            for set in period
                                .adaptation_sets
                                .iter()
                                .filter(|set| playing.plays(set))
                            {
                                let Some(mut set_licenses) =
                                    LicenseClient::new(&self.url, &set.content_protections, keys)
                                else {
                                    continue;
                                };
                                set_licenses
                                    .fetch_keys(&client, default_kids(&set.content_protections))
                                    .await;
                                licenses.get_or_insert(set_licenses);
                            }
                        }
                        if let Some((init_url, init_range)) = &init {
                            let url = seg_url(&base, init_url);
                            g2g_debug!(self, "init segment {url}");
                            let bytes =
                                fetch_segment(&client, &url, *init_range, FetchRetry::BUDGETED)
                                    .await?;
                            fetch_named_keys(&client, &mut licenses, &bytes).await;
                            init_header = crate::fmp4::parse_header(&bytes).ok();
                            init_timeline = first_track_timeline(&bytes);
                            if tiles.is_some() {
                                init_tracks = crate::fmp4::parse_all_tracks(&bytes)?;
                            }
                            if !bytes.is_empty() {
                                let init = FetchedMedia {
                                    segment_ahead: None,
                                    cues_ahead: Vec::new(),
                                    bytes,
                                };
                                window.admit(init, 0);
                            }
                        }
                        init_emitted = true;
                    }

                    // Fetch phase: pull segments into the window while it is
                    // below its duration target (or empty) and segments remain.
                    if idx < segs.len() && window.wants_fetch() {
                        // Bytes + elapsed of the segment just fetched, for the ABR
                        // estimator (None when this index was skipped on a live reload).
                        let mut measured: Option<(usize, u64)> = None;
                        {
                            let seg = &segs[idx];
                            if last_played.is_none_or(|played| played.precedes(seg, timescale)) {
                                // Play time of this segment: the start-time delta to
                                // its successor; the last segment reuses the previous
                                // duration (no successor to diff against).
                                let duration_ns = match segs.get(idx + 1) {
                                    Some(n) if n.time > seg.time => {
                                        to_ns(n.time - seg.time, timescale)
                                    }
                                    _ => last_dur_ns,
                                };
                                last_dur_ns = duration_ns;
                                let url = seg_url(&base, &seg.url);
                                g2g_debug!(self, "segment {url}");
                                // a live origin answers 404 or 425 until it publishes the segment
                                let retry = FetchRetry {
                                    live_segment_duration: edge.is_some().then(|| {
                                        // the first segment played has no earlier one to take a duration from
                                        let listed_ns = to_ns(seg.duration, timescale);
                                        core::time::Duration::from_nanos(duration_ns.max(listed_ns))
                                    }),
                                };
                                let t0 = g2g_core::metrics::monotonic_ns();
                                // Low latency: read the body as a stream and push
                                // each CMAF chunk as it lands. The prebuffer window
                                // is empty here whenever it is disabled, so pushing
                                // from inside the fetch keeps emission ordered.
                                let period_time_ns = to_ns(seg.time, timescale);
                                // the media at `period_time_ns`, past any the Period leaves out
                                let ahead_of_period_ns = to_ns(seg.ahead_of_period, timescale);
                                let past_period_start =
                                    |pts_ns: u64| pts_ns.saturating_add(ahead_of_period_ns);
                                let presentation_start_ns =
                                    period_start_ns.saturating_add(period_time_ns);
                                let place = SegmentPlace {
                                    period_start_ns,
                                    start_ns: period_time_ns,
                                    duration_ns: to_ns(seg.duration, timescale),
                                    presentation_time_offset_ns: rep.presentation_time_offset_ns(),
                                    skipped_media_ns: init_timeline
                                        .map_or(0, |track| track.media_start_ns()),
                                };
                                let upcoming = UpcomingSegment {
                                    period_start_ns,
                                    period_time_ns,
                                    duration_ns: place.duration_ns,
                                };
                                if let (Some(control), Some(target)) =
                                    (&latency_control, latency_target)
                                {
                                    if let Some(latency_ns) = control.latency_ns(
                                        &timeline,
                                        target,
                                        upcoming,
                                        clock.now_unix(),
                                    ) {
                                        let rate = control.rate(target, upcoming, latency_ns);
                                        g2g_debug!(
                                            self,
                                            "latency {} ms, playing at {rate:.3}",
                                            latency_ns / 1_000_000
                                        );
                                        timeline.set_rate(rate);
                                    }
                                }
                                let mut event_units = EventUnitReader::default();
                                let mut cues_ahead_of = |media: &[u8]| {
                                    if !sends_events {
                                        return Vec::new();
                                    }
                                    let mut cues = splice_events.mpd_cues(
                                        &*self,
                                        &period.event_streams,
                                        place,
                                    );
                                    if mpeg_ts {
                                        for unit in event_units.completed_by(media) {
                                            cues.extend(
                                                splice_events.inband_cues(&*self, &unit, place),
                                            );
                                        }
                                    } else {
                                        cues.extend(
                                            splice_events.inband_cues(&*self, media, place),
                                        );
                                    }
                                    cues
                                };
                                let pushed_in_chunks = tiles.is_none()
                                    && self.low_latency
                                    && self.prebuffer_ms == 0
                                    && seg.byte_range.is_none()
                                    && !is_file_url(&url);
                                let download = async {
                                    if let Some(tiles) = &mut tiles {
                                        let base = BaseSegment {
                                            url: url.clone(),
                                            byte_range: seg.byte_range,
                                            start_ns: period_time_ns,
                                        };
                                        let view = self.tile_view();
                                        let mut bytes =
                                            tiles.fetch(&*self, &client, base, view, retry).await?;
                                        let len = bytes.len();
                                        fetch_named_keys(&client, &mut licenses, &bytes).await;
                                        let earliest_pts_ns =
                                            state_absent_tiles(&mut bytes, &init_tracks);
                                        let segment_ahead = timeline.segment_ahead(
                                            &*self,
                                            presentation_start_ns,
                                            core::mem::take(&mut boundary_pending),
                                            || earliest_pts_ns.map(past_period_start),
                                        );
                                        let media = FetchedMedia {
                                            segment_ahead,
                                            cues_ahead: cues_ahead_of(&bytes),
                                            bytes,
                                        };
                                        window.admit(media, duration_ns);
                                        Ok(len)
                                    } else if pushed_in_chunks {
                                        let skipped_ns =
                                            init_timeline.map_or(0, |track| track.media_start_ns());
                                        let chunker = if mpeg_ts {
                                            SegmentChunker::MpegTs(TsChunker::default())
                                        } else {
                                            SegmentChunker::Cmaf(CmafChunker::new(
                                                MAX_SEGMENT_BYTES,
                                            ))
                                        };
                                        let ahead_of = |chunk: &[u8]| AheadOfChunk {
                                            segment: timeline.segment_ahead(
                                                &*self,
                                                presentation_start_ns,
                                                core::mem::take(&mut boundary_pending),
                                                || {
                                                    if mpeg_ts {
                                                        return crate::tsdemux::earliest_pts_ns(
                                                            chunk,
                                                        )
                                                        .map(past_period_start);
                                                    }
                                                    // the media time is the Period-relative time past what the edit list skips
                                                    Some(period_time_ns.saturating_add(skipped_ns))
                                                },
                                            ),
                                            cues: cues_ahead_of(chunk),
                                        };
                                        stream_segment_chunks(
                                            SegmentRequest {
                                                client: &client,
                                                url: &url,
                                                retry,
                                            },
                                            out,
                                            &mut sequence,
                                            &mut licenses,
                                            chunker,
                                            ahead_of,
                                        )
                                        .await
                                    } else {
                                        match fetch_segment(&client, &url, seg.byte_range, retry)
                                            .await
                                        {
                                            Ok(bytes) => {
                                                let len = bytes.len();
                                                fetch_named_keys(&client, &mut licenses, &bytes)
                                                    .await;
                                                if !bytes.is_empty() {
                                                    let segment_ahead = timeline.segment_ahead(
                                                        &*self,
                                                        presentation_start_ns,
                                                        core::mem::take(&mut boundary_pending),
                                                        || {
                                                            let earliest_pts_ns = if mpeg_ts {
                                                                crate::tsdemux::earliest_pts_ns(&bytes)
                                                            } else {
                                                                match &init_header {
                                                                    Some(header) => crate::fmp4::earliest_fragment_pts_ns(&bytes, header),
                                                                    None => earliest_media_ns(&bytes, &init_timeline?),
                                                                }
                                                            };
                                                            earliest_pts_ns.map(past_period_start)
                                                        },
                                                    );
                                                    let media = FetchedMedia {
                                                        segment_ahead,
                                                        cues_ahead: cues_ahead_of(&bytes),
                                                        bytes,
                                                    };
                                                    window.admit(media, duration_ns);
                                                }
                                                Ok(len)
                                            }
                                            Err(error) => Err(error),
                                        }
                                    }
                                };
                                let fetched = match unless_seek(
                                    self.seek.as_ref(),
                                    |seek| {
                                        admit_seek(&mpd, clock.now_unix(), &segs, timescale, seek)
                                    },
                                    download,
                                )
                                .await
                                {
                                    FinishedOrSeek::Finished(fetched) => fetched,
                                    FinishedOrSeek::Seek(seek) => {
                                        taken_seek = Some(seek);
                                        continue;
                                    }
                                };
                                last_played = Some(PlayedSegment {
                                    time: seg.time,
                                    duration: seg.duration,
                                    timescale,
                                });
                                last_played_file = Some((url.clone(), seg.byte_range));
                                match fetched {
                                    Ok(len) => {
                                        if let Some(control) = &mut latency_control {
                                            let chunked_ns = match pushed_in_chunks {
                                                true => rep.availability_time_offset_ns(),
                                                false => 0,
                                            };
                                            control
                                                .segment_arrived(&timeline, upcoming, chunked_ns);
                                        }
                                        measured = Some((
                                            len,
                                            g2g_core::metrics::monotonic_ns().saturating_sub(t0),
                                        ))
                                    }
                                    Err(error) if mpd.dynamic && is_origin_failure(&error) => {
                                        g2g_warn!(
                                            self,
                                            "{url} failed with {error:?}, skipping it and reloading the manifest"
                                        );
                                        idx = segs.len();
                                        continue;
                                    }
                                    Err(error) => return Err(error),
                                }
                            }
                        }
                        idx += 1;

                        // ABR: feed the measured throughput and, if the best-fitting
                        // Representation changed, switch to it (re-resolve its segments
                        // / init, re-emit the init). A live list resolved now can start
                        // later than the old one, so the walk restarts at its front and
                        // `last_played` skips what was played. The `seg` borrow above has
                        // ended, so reassigning is safe.
                        if self.abr {
                            if let Some((len, elapsed)) = measured {
                                estimator.sample(len, elapsed);
                                if let Some(selection) = Selection::of(
                                    period,
                                    set,
                                    sel_cap(&estimator),
                                    self.tile_view(),
                                ) {
                                    let best = selection.representation;
                                    let selection_id = Some(selection.id());
                                    if playing != selection_id {
                                        playing = selection_id;
                                        rep = best;
                                        base = representation_base(&period_base, best);
                                        loaded_unix = clock.now_unix();
                                        let (s, ts, ini) = load_rep(
                                            &client,
                                            &base,
                                            best,
                                            span_secs,
                                            edge.as_ref(),
                                            loaded_unix,
                                        )
                                        .await?;
                                        period_listed_whole = lists_period_end(best, loaded_unix);
                                        segs = s;
                                        timescale = ts;
                                        init = ini;
                                        init_emitted = false;
                                        idx = 0;
                                        tiles = selection.tile_playback(
                                            &period_base,
                                            span_secs,
                                            edge,
                                            loaded_unix,
                                        );
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // Emit phase: push the window front downstream. An empty
                    // window with nothing left to fetch ends this pass (live
                    // reload or end of manifest).
                    if let Some(media) = window.pop() {
                        if let Some(segment) = media.segment_ahead {
                            out.push(PipelinePacket::Segment(segment)).await?;
                        }
                        push_cues(media.cues_ahead, out, sequence).await?;
                        out.push(PipelinePacket::DataFrame(byte_frame(media.bytes, sequence)))
                            .await?;
                        sequence += 1;
                        continue;
                    }
                    break;
                }

                // This Period is played out. A following Period continues the
                // presentation: restart the per-Period state and re-enter with
                // the boundary pending.
                if period_idx + 1 < mpd.periods.len() && period_listed_whole {
                    period_idx += 1;
                    last_played = None;
                    last_dur_ns = 0;
                    init_emitted = false;
                    positioned = false;
                    boundary_pending = true;
                    continue 'manifest;
                }

                // static (VOD, or the final live update) ends the stream
                if !mpd.dynamic {
                    if eos_then_wait_for_seek(self.seek.as_ref(), out).await? {
                        continue 'manifest;
                    }
                    return Ok(sequence);
                }
                // Live: wait the update period, then refetch the manifest.
                let interval_ms = if self.reload_interval_ms != 0 {
                    self.reload_interval_ms
                } else {
                    manifest_reload_ms(mpd.minimum_update_period_secs)
                };
                let interval = core::time::Duration::from_millis(interval_ms.max(1));
                let secs_until_segment = edge.as_ref().and_then(|edge| {
                    let until_after_load =
                        rep.secs_until_next_segment(edge, loaded_unix, period_end_secs(span_secs))?;
                    let since_load = clock.now_unix() - loaded_unix;
                    Some((until_after_load - since_load).max(0.0))
                });
                // a segment the loaded MPD already covers is fetched once it is available, and the reload waits for its turn
                let until_reload = interval.saturating_sub(manifest_loaded.elapsed());
                let (wait, reload) = match secs_until_segment {
                    Some(secs) if secs < until_reload.as_secs_f64() => {
                        (core::time::Duration::from_secs_f64(secs), false)
                    }
                    Some(_) => (until_reload, true),
                    None => (interval, true),
                };
                let waited = unless_seek(
                    self.seek.as_ref(),
                    |seek| admit_seek(&mpd, clock.now_unix(), &segs, timescale, seek),
                    tokio::time::sleep(wait),
                )
                .await;
                if let FinishedOrSeek::Seek(seek) = waited {
                    taken_seek = Some(seek);
                    continue 'manifest;
                }
                if !reload {
                    continue 'manifest;
                }
                let playing_start_secs = mpd.periods[period_idx].start_secs;
                let manifest_request;
                (mpd, manifest_request) = reload_manifest(&client, &self.url).await?;
                manifest_loaded = tokio::time::Instant::now();
                if mpd.dynamic {
                    clock.poll(&client, &mpd, manifest_request).await;
                }
                // Periods that aged out of the window drop off the front, so the
                // one playing is found by its start, not its old index.
                period_idx = mpd
                    .periods
                    .iter()
                    .position(|p| p.start_secs == playing_start_secs)
                    .unwrap_or(0);
            }
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        DASHSRC_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "DASH source",
            "Source/Network",
            "Reads a DASH MPD and streams its segments",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "location" => {
                self.set_url(String::from(value.as_str().ok_or(PropError::Type)?));
                Ok(())
            }
            "max-bandwidth" => match value {
                PropValue::Uint(v) => {
                    self.max_bandwidth = v;
                    Ok(())
                }
                _ => Err(PropError::Type),
            },
            "reload-interval-ms" => match value {
                PropValue::Uint(v) => {
                    self.reload_interval_ms = v;
                    Ok(())
                }
                _ => Err(PropError::Type),
            },
            "presentation-delay-ms" => match value {
                PropValue::Uint(v) => {
                    self.presentation_delay_ms = v;
                    Ok(())
                }
                _ => Err(PropError::Type),
            },
            "abr" => match value {
                PropValue::Bool(v) => {
                    self.abr = v;
                    Ok(())
                }
                _ => Err(PropError::Type),
            },
            "prebuffer-ms" => match value {
                PropValue::Uint(v) => {
                    self.prebuffer_ms = v;
                    Ok(())
                }
                _ => Err(PropError::Type),
            },
            "low-latency" => match value {
                PropValue::Bool(v) => {
                    self.low_latency = v;
                    Ok(())
                }
                _ => Err(PropError::Type),
            },
            KEEP_TARGET_LATENCY => {
                self.keep_target_latency = value.as_bool().ok_or(PropError::Type)?;
                Ok(())
            }
            "skip-hidden-tiles" => match value {
                PropValue::Bool(v) => {
                    self.skip_hidden_tiles = v;
                    Ok(())
                }
                _ => Err(PropError::Type),
            },
            "tile-mode" => {
                let nick = value.as_str().ok_or(PropError::Type)?;
                self.tile_mode = TileMode::from_nick(nick).ok_or(PropError::Value)?;
                Ok(())
            }
            "cookies" => {
                let cookies = value.as_str().ok_or(PropError::Type)?;
                validate_cookies(cookies)?;
                self.cookies = String::from(cookies);
                Ok(())
            }
            AUDIO_LANGUAGE => {
                self.audio_language = String::from(value.as_str().ok_or(PropError::Type)?);
                Ok(())
            }
            CONTENT_TYPE => {
                self.content = match value.as_str().ok_or(PropError::Type)? {
                    "auto" => None,
                    "video" => Some(StreamType::Video),
                    "audio" => Some(StreamType::Audio),
                    _ => return Err(PropError::Value),
                };
                Ok(())
            }
            _ => self.visible_region.set_property(name, value),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "location" => Some(PropValue::Str(self.url.clone())),
            "max-bandwidth" => Some(PropValue::Uint(self.max_bandwidth)),
            "reload-interval-ms" => Some(PropValue::Uint(self.reload_interval_ms)),
            "presentation-delay-ms" => Some(PropValue::Uint(self.presentation_delay_ms)),
            "abr" => Some(PropValue::Bool(self.abr)),
            "prebuffer-ms" => Some(PropValue::Uint(self.prebuffer_ms)),
            "low-latency" => Some(PropValue::Bool(self.low_latency)),
            KEEP_TARGET_LATENCY => Some(PropValue::Bool(self.keep_target_latency)),
            "skip-hidden-tiles" => Some(PropValue::Bool(self.skip_hidden_tiles)),
            "tile-mode" => Some(PropValue::Str(String::from(self.tile_mode.nick()))),
            "cookies" => Some(PropValue::Str(self.cookies.clone())),
            AUDIO_LANGUAGE => Some(PropValue::Str(self.audio_language.clone())),
            CONTENT_TYPE => Some(PropValue::Str(String::from(
                self.content.map_or("auto", StreamType::name),
            ))),
            _ => self.visible_region.get_property(name),
        }
    }

    fn running_properties(&self) -> Option<Arc<dyn RunningProperties>> {
        Some(Arc::new(self.visible_region.clone()))
    }
}

const CONTENT_TYPE: &str = "content-type";
const AUDIO_LANGUAGE: &str = "audio-lang";

static DASHSRC_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        CONTENT_TYPE,
        PropKind::Str,
        "which AdaptationSet to play: video, audio, or auto for the video and else the first one",
    )
    .with_default("auto"),
    PropertySpec::new(
        AUDIO_LANGUAGE,
        PropKind::Str,
        "language of the audio AdaptationSet to play, such as en, when the MPD lists it",
    ),
    PropertySpec::new("location", PropKind::Str, "MPD manifest URL (.mpd)"),
    PropertySpec::new(
        "max-bandwidth",
        PropKind::Uint,
        "ABR cap in bits/sec; 0 selects the highest-bandwidth Representation",
    ),
    PropertySpec::new(
        "reload-interval-ms",
        PropKind::Uint,
        "live-MPD reload interval in ms; 0 derives it from minimumUpdatePeriod",
    ),
    PropertySpec::new(
        "presentation-delay-ms",
        PropKind::Uint,
        "how far behind the live edge a dynamic MPD starts, ms; 0 uses the MPD's target latency or suggestedPresentationDelay",
    )
    .with_default("0"),
    PropertySpec::new(
        "abr",
        PropKind::Bool,
        "throughput-driven Representation switching (measure downloads, re-select mid-stream)",
    )
    .with_default("false"),
    PropertySpec::new(
        "prebuffer-ms",
        PropKind::Uint,
        "media to buffer ahead before emitting, ms; posts Buffering bus messages (0 = off)",
    )
    .with_default("0"),
    PropertySpec::new(
        "low-latency",
        PropKind::Bool,
        "push a segment on while the packager still writes it, by CMAF chunk or by MPEG-TS packets",
    )
    .with_default("false"),
    PropertySpec::new(
        KEEP_TARGET_LATENCY,
        PropKind::Bool,
        "play a live MPD slightly faster or slower until it is presentation-delay-ms or the MPD's target latency behind the encoder, audio needs a scaletempo",
    )
    .with_default("false"),
    VisibleRegionController::PROPERTY,
    PropertySpec::new(
        "skip-hidden-tiles",
        PropKind::Bool,
        "leave the tiles outside visible-region grey instead of fetching their lowest quality",
    )
    .with_default("false"),
    TileMode::PROPERTY,
    COOKIES_PROPERTY,
];

#[cfg(test)]
mod tests {
    use super::{manifest_reload_ms, segment_for_time, DEFAULT_MANIFEST_RELOAD_MS};
    use crate::mpd::parse;

    #[test]
    fn a_seek_into_a_timeline_gap_lands_on_the_segment_after_it() {
        const NANOS_PER_MILLISECOND: u64 = 1_000_000;
        let xml = r#"<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static"
          mediaPresentationDuration="PT7S"><Period><AdaptationSet mimeType="video/mp4">
          <SegmentTemplate media="$Time$.m4s" timescale="1000">
            <SegmentTimeline><S t="0" d="1000"/><S t="5000" d="1000" r="1"/></SegmentTimeline>
          </SegmentTemplate>
          <Representation id="r" bandwidth="1"/>
        </AdaptationSet></Period></MPD>"#;
        let mpd = parse(xml).unwrap();
        let representation = &mpd.periods[0].adaptation_sets[0].representations[0];
        let segments = representation.resolved_segments(mpd.duration_secs);
        let timescale = representation.timescale();
        let index_at = |milliseconds: u64| {
            segment_for_time(&segments, timescale, milliseconds * NANOS_PER_MILLISECOND)
        };
        assert_eq!(index_at(500), 0);
        assert_eq!(index_at(2500), 1, "inside the gap");
        assert_eq!(index_at(5500), 1);
        assert_eq!(index_at(6500), 2);
        assert_eq!(index_at(9000), 2, "past the end");
    }

    #[test]
    fn a_zero_minimum_update_period_reloads_no_faster_than_the_default() {
        assert_eq!(manifest_reload_ms(Some(0.0)), DEFAULT_MANIFEST_RELOAD_MS);
        assert_eq!(manifest_reload_ms(None), DEFAULT_MANIFEST_RELOAD_MS);
        assert_eq!(manifest_reload_ms(Some(2.5)), 2500);
    }
}
