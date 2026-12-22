// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! HLS playlist parser (RFC 8216), pure `no_std + alloc`. Parses the two
//! `.m3u8` forms: a *master* playlist (a set of `#EXT-X-STREAM-INF` variant
//! streams for ABR selection) and a *media* playlist (an ordered list of
//! `#EXTINF` segments). `HlsSrc` drives this; the parser does no
//! I/O so it is fully unit-testable.
//!
//! A playlist is one form or the other: presence of any `#EXT-X-STREAM-INF`
//! makes it a master, otherwise it is a media playlist. URIs are kept verbatim
//! (absolute or relative); the caller resolves them against the playlist URL.
//!
//! [`write_media`] is the other direction, rendering a [`MediaPlaylist`] back to
//! `.m3u8` text for `HlsSink` to publish.

use alloc::string::String;
use alloc::vec::Vec;

use crate::textencoding::{hex_array, hex_encode};
use core::fmt::Write as _;

// RFC 8216bis 4.4.6.2 VIDEO-RANGE
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoRange {
    Sdr,
    Hlg,
    Pq,
}

impl VideoRange {
    fn name(self) -> &'static str {
        match self {
            VideoRange::Sdr => "SDR",
            VideoRange::Hlg => "HLG",
            VideoRange::Pq => "PQ",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        [VideoRange::Sdr, VideoRange::Hlg, VideoRange::Pq]
            .into_iter()
            .find(|range| range.name() == name)
    }
}

/// One variant stream in a master playlist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variant {
    pub bandwidth: u64,
    pub resolution: Option<(u32, u32)>,
    pub codecs: Option<String>,
    // SUPPLEMENTAL-CODECS, a codec a player may decode in place of one in CODECS with its compatibility brand, `dvh1.08.06/db1p`
    pub supplemental_codecs: Option<String>,
    // FRAME-RATE in thousandths of a frame per second, the three decimals it is written with
    pub frame_rate_millihertz: Option<u32>,
    pub video_range: Option<VideoRange>,
    pub uri: String,
    /// `AUDIO` group-id this variant binds (its alternate-audio renditions live in
    /// [`MasterPlaylist::renditions`] under this group), `None` when audio is
    /// multiplexed into the variant's own segments.
    pub audio_group: Option<String>,
    /// `SUBTITLES` group-id this variant binds, `None` when it carries none.
    pub subtitles_group: Option<String>,
    /// `VIDEO` group-id this variant binds (alternate video renditions), `None`
    /// for the common single-video case.
    pub video_group: Option<String>,
}

impl Variant {
    /// The `CODECS` attribute split into individual RFC 6381 codec strings
    /// (`avc1.4d401e`, `mp4a.40.2`, ...), empty when the attribute is absent.
    pub fn codec_list(&self) -> Vec<&str> {
        match &self.codecs {
            Some(c) => c
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect(),
            None => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IFrameVariant {
    pub bandwidth: u64,
    pub resolution: Option<(u32, u32)>,
    pub codecs: Option<String>,
    pub video_range: Option<VideoRange>,
    pub uri: String,
}

/// The kind of an alternate rendition (`#EXT-X-MEDIA:TYPE=`). `ClosedCaptions`
/// renditions carry no URI (they ride in the video stream).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaType {
    Audio,
    Video,
    Subtitles,
    ClosedCaptions,
}

/// One alternate rendition declared by `#EXT-X-MEDIA` (RFC 8216 §4.3.4.1): a
/// named, grouped audio / video / subtitle track a variant can bind via its
/// `AUDIO` / `VIDEO` / `SUBTITLES` attribute. The discovery unit behind HLS
/// rendition selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rendition {
    pub media_type: MediaType,
    pub group_id: String,
    pub name: String,
    /// `LANGUAGE` (RFC 5646 tag), `None` when the tag omits it.
    pub language: Option<String>,
    /// Rendition playlist URI; `None` for a rendition multiplexed into the
    /// variant's segments (allowed for `AUDIO`/`VIDEO`) or for `CLOSED-CAPTIONS`.
    pub uri: Option<String>,
    /// `DEFAULT=YES`: play this rendition absent an explicit choice.
    pub default: bool,
    /// `AUTOSELECT=YES`: eligible for automatic selection (e.g. by language).
    pub autoselect: bool,
}

/// `#EXT-X-KEY` encryption method. `SampleAes` is recognized but unsupported by
/// `HlsSrc` (per-sample, not whole-segment encryption); a
/// `METHOD=NONE` tag clears the key rather than producing one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyMethod {
    Aes128,
    SampleAes,
    // RFC 8216bis 4.4.4.4: fMP4 segments under the cenc scheme
    SampleAesCtr,
}

/// The decryption context a preceding `#EXT-X-KEY` puts in effect for a segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentKey {
    pub method: KeyMethod,
    /// Key resource URI (the caller resolves it against the playlist URL).
    pub uri: String,
    /// Explicit `IV` (16 bytes) from the tag, or `None` to derive it from the
    /// segment's media-sequence number.
    pub iv: Option<[u8; 16]>,
    /// The key identifier this key decrypts, from the de-facto `KEYID=0x<32 hex>`
    /// attribute packagers emit for CENC content (RFC 8216 defines no such
    /// attribute; hls.js reads the same one). It binds the playlist key to the
    /// `tenc` / `seig` KID an fMP4 segment names, which is what lets a re-keyed
    /// stream pick the right key per sample.
    pub key_id: Option<[u8; 16]>,
    /// `KEYFORMAT`, the DRM system the URI is for, `None` for the default "identity".
    pub key_format: Option<String>,
}

/// A byte sub-range of a resource: HLS `#EXT-X-BYTERANGE` /
/// `#EXT-X-MAP:BYTERANGE`, DASH `mediaRange` / `range` / `indexRange`. `length`
/// bytes starting at `offset`. Single-file CMAF/fMP4 packs the init segment and
/// every media fragment into one resource addressed by range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteRange {
    pub offset: u64,
    pub length: u64,
}

/// One partial segment (`#EXT-X-PART`, RFC 8216bis §4.4.4.9): a fraction of a
/// media segment a low-latency server publishes before the whole segment is
/// ready. Its position in [`Segment::parts`] is the Part Index the
/// `_HLS_part` delivery directive names, so a malformed tag fails the parse
/// rather than shifting every index after it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub uri: String,
    /// `DURATION` in milliseconds.
    pub duration_ms: u32,
    /// `BYTERANGE` sub-range of `uri`, `None` for a whole-resource part.
    pub byte_range: Option<ByteRange>,
    /// `INDEPENDENT=YES`: the part starts with an independently decodable frame,
    /// so playback can join on it.
    pub independent: bool,
    /// `GAP=YES`: the part is missing and its URI must not be fetched.
    pub gap: bool,
}

/// One media segment in a media playlist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// Empty for the still-being-produced segment at the end of a low-latency
    /// playlist: its `#EXT-X-PART`s are published but its `#EXTINF` and URI are
    /// not, so only [`parts`](Self::parts) can be fetched.
    pub uri: String,
    /// Segment duration in milliseconds (from `#EXTINF`, seconds * 1000), or the
    /// summed part durations for a segment still being produced.
    pub duration_ms: u32,
    /// The `#EXT-X-KEY`s in effect, one per `KEYFORMAT`, empty if unencrypted.
    pub keys: Vec<SegmentKey>,
    /// `#EXT-X-BYTERANGE` sub-range of `uri`, `None` for a whole-resource segment.
    pub byte_range: Option<ByteRange>,
    /// `#EXT-X-GAP`: the segment is missing and its URI must not be fetched
    /// (RFC 8216bis §4.4.4.7). A live packager pads a freshly started playlist
    /// with these, so a client that loads them gets a 404 instead of a stream.
    pub gap: bool,
    /// `#EXT-X-DISCONTINUITY`: the timestamps, encoding or codec may change from
    /// the segment before.
    pub discontinuity: bool,
    /// `#EXT-X-PART` partial segments, in Part Index order. Empty on a plain
    /// playlist; a low-latency one carries them for the segments near the live
    /// edge.
    pub parts: Vec<Part>,
    // the `#EXT-X-MAP` in effect, which an ad break or codec switch can change partway through
    pub map: Option<InitSegment>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InitSegment {
    pub uri: String,
    pub byte_range: Option<ByteRange>,
}

impl Segment {
    /// The segment is still being produced: only its published parts exist.
    pub fn incomplete(&self) -> bool {
        self.uri.is_empty()
    }
}

/// `#EXT-X-SERVER-CONTROL` (RFC 8216bis §4.4.3.8): the delivery directives the
/// server accepts, which is what tells a client low-latency playback is on offer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServerControl {
    /// `CAN-BLOCK-RELOAD=YES`: a playlist request carrying `_HLS_msn` /
    /// `_HLS_part` is held until that part is published, replacing timed polling.
    pub can_block_reload: bool,
    /// `PART-HOLD-BACK` in ms: how far behind the live edge a client should start.
    pub part_hold_back_ms: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MasterPlaylist {
    pub variants: Vec<Variant>,
    /// Alternate renditions from `#EXT-X-MEDIA` (alternate audio, subtitles, ...),
    /// grouped by `group_id`; a variant binds a group via its `audio_group` /
    /// `subtitles_group` / `video_group`.
    pub renditions: Vec<Rendition>,
    /// `#EXT-X-SESSION-KEY`s, the keys the media playlists use, so a player can start DRM early.
    pub session_keys: Vec<SegmentKey>,
    pub i_frame_variants: Vec<IFrameVariant>,
}

impl MasterPlaylist {
    /// The renditions in `group_id` of the given `media_type` (e.g. the alternate
    /// audio tracks a variant's `AUDIO` group offers), in declaration order.
    pub fn renditions_in(&self, media_type: MediaType, group_id: &str) -> Vec<&Rendition> {
        self.renditions
            .iter()
            .filter(|r| r.media_type == media_type && r.group_id == group_id)
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaPlaylist {
    pub target_duration_secs: u32,
    pub media_sequence: u64,
    // `#EXT-X-DISCONTINUITY-SEQUENCE`: how many discontinuities the segments no longer listed had
    pub discontinuity_sequence: u64,
    pub segments: Vec<Segment>,
    /// `#EXT-X-ENDLIST` present: a complete VOD playlist (no live reload).
    pub end_list: bool,
    /// `#EXT-X-PART-INF:PART-TARGET` in ms, present only on a playlist that
    /// publishes partial segments.
    pub part_target_ms: Option<u32>,
    pub server_control: Option<ServerControl>,
    // `#EXT-X-PRELOAD-HINT:TYPE=PART`: the part the server publishes next
    pub preload_hint_uri: Option<String>,
    // `#EXT-X-I-FRAMES-ONLY`: each segment is one keyframe, a byte range of a media segment
    pub i_frames_only: bool,
}

/// Three part targets is the `PART-HOLD-BACK` a client assumes when the server
/// declares none (RFC 8216bis §4.4.3.8 sets that as the minimum).
const PART_HOLD_BACK_TARGETS: u32 = 3;

impl MediaPlaylist {
    // fMP4 playlists carry an EXT-X-MAP, MPEG-TS ones do not
    pub fn first_init_segment(&self) -> Option<&InitSegment> {
        self.segments
            .iter()
            .find_map(|segment| segment.map.as_ref())
    }

    /// Whether the playlist offers low-latency delivery: partial segments plus a
    /// server that holds a playlist request until the next part is published.
    /// Both halves are needed, since parts a client can only poll for on the
    /// `TARGETDURATION` timer arrive no sooner than whole segments.
    pub fn low_latency(&self) -> bool {
        self.part_target_ms.is_some()
            && self
                .server_control
                .is_some_and(|control| control.can_block_reload)
    }

    /// How far behind the live edge to start playing: `PART-HOLD-BACK`, else
    /// three part targets. `0` when the playlist publishes no parts.
    pub fn part_hold_back_ms(&self) -> u32 {
        let default = self
            .part_target_ms
            .map_or(0, |t| t.saturating_mul(PART_HOLD_BACK_TARGETS));
        self.server_control
            .and_then(|control| control.part_hold_back_ms)
            .unwrap_or(default)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Playlist {
    Master(MasterPlaylist),
    Media(MediaPlaylist),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HlsError {
    /// Missing the leading `#EXTM3U` tag.
    NotAPlaylist,
    /// A tag that requires a following URI line had none.
    DanglingTag,
    /// An `#EXT-X-PART` missing its `DURATION` or `URI`. Part Indices are
    /// positional (the `_HLS_part` directive names one), so a part that cannot
    /// be read fails the playlist instead of shifting the ones after it.
    MalformedPart,
    MalformedKey,
    /// An `#EXT-X-MEDIA-SEQUENCE` that is not a number, or that numbers the last
    /// segment past `u64::MAX`.
    MalformedMediaSequence,
    MalformedDiscontinuitySequence,
}

// the lowest is the fallback when every entry exceeds the cap
pub(crate) fn select_by_bandwidth<T>(
    entries: &[T],
    bandwidth: impl Fn(&T) -> u64,
    max_bandwidth: Option<u64>,
) -> Option<&T> {
    entries
        .iter()
        .filter(|entry| max_bandwidth.is_none_or(|cap| bandwidth(entry) <= cap))
        .max_by_key(|entry| bandwidth(entry))
        .or_else(|| entries.iter().min_by_key(|entry| bandwidth(entry)))
}

impl MasterPlaylist {
    /// Pick the highest-bandwidth variant at or below `max_bandwidth` (the
    /// overall highest when `None`, the lowest when nothing fits).
    pub fn select(&self, max_bandwidth: Option<u64>) -> Option<&Variant> {
        select_by_bandwidth(&self.variants, |v| v.bandwidth, max_bandwidth)
    }

    /// Pick a rendition from `group_id` of `media_type` by `language` preference:
    /// a `LANGUAGE` match wins (exact case-insensitive, then a primary-tag
    /// prefix so `en` matches `en-US`); absent a match or a preference, the
    /// `DEFAULT=YES` rendition, else the first in declaration order. `None` for an
    /// empty group. The `playbin` HLS fan-out uses this to honour a
    /// `#audio-lang=` / `#subtitle-lang=` URI hint when choosing the alternate
    /// audio / subtitle rendition.
    pub fn pick_rendition(
        &self,
        media_type: MediaType,
        group_id: &str,
        language: Option<&str>,
    ) -> Option<&Rendition> {
        let group = self.renditions_in(media_type, group_id);
        language
            .and_then(|wanted| {
                select_by_language(&group, |rendition| rendition.language.as_deref(), wanted)
            })
            .or_else(|| group.iter().find(|r| r.default))
            .or_else(|| group.first())
            .copied()
    }
}

// the entry in `wanted`, else one in a regional form of it
pub(crate) fn select_by_language<'a, T>(
    entries: &'a [T],
    language: impl Fn(&T) -> Option<&str>,
    wanted: &str,
) -> Option<&'a T> {
    let wanted = wanted.trim();
    if wanted.is_empty() {
        return None;
    }
    let find = |matches: fn(&str, &str) -> bool| {
        entries
            .iter()
            .find(|entry| language(entry).is_some_and(|listed| matches(listed, wanted)))
    };
    find(str::eq_ignore_ascii_case).or_else(|| find(lang_prefix_match))
}

/// True when `lang` is a regional refinement of the primary subtag `pref`, e.g.
/// `lang_prefix_match("en-US", "en")`. A bare equal is handled by the caller's
/// case-insensitive exact check, so this only matches the `pref-` prefix form.
fn lang_prefix_match(lang: &str, pref: &str) -> bool {
    let (lb, pb) = (lang.as_bytes(), pref.as_bytes());
    lb.len() > pb.len() && lb[pb.len()] == b'-' && lb[..pb.len()].eq_ignore_ascii_case(pb)
}

/// Parse a `.m3u8` playlist. Returns master or media form.
pub fn parse(text: &str) -> Result<Playlist, HlsError> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());

    match lines.next() {
        Some("#EXTM3U") => {}
        _ => return Err(HlsError::NotAPlaylist),
    }

    let mut variants = Vec::new();
    let mut i_frame_variants = Vec::new();
    let mut renditions = Vec::new();
    let mut segments = Vec::new();
    let mut target_duration_secs = 0u32;
    let mut media_sequence = 0u64;
    let mut discontinuity_sequence = 0u64;
    let mut current_map: Option<InitSegment> = None;
    let mut end_list = false;
    let mut i_frames_only = false;
    // RFC 8216bis 4.4.4.4: an `#EXT-X-KEY` applies until the next one with the same
    // KEYFORMAT or a METHOD of NONE
    let mut current_keys: Vec<SegmentKey> = Vec::new();
    let mut session_keys = Vec::new();
    // A tag carries over to the next URI line: Some(duration_ms) for a segment,
    // or the variant being built for a stream-inf.
    let mut pending_segment: Option<u32> = None;
    let mut pending_variant: Option<Variant> = None;
    // `#EXT-X-BYTERANGE` for the next segment: (length, explicit offset). An
    // absent offset is resolved from the previous sub-range of the same URI.
    let mut pending_byterange: Option<(u64, Option<u64>)> = None;
    // `#EXT-X-GAP` and `#EXT-X-DISCONTINUITY` apply to the next segment.
    let mut pending_gap = false;
    let mut pending_discontinuity = false;
    let mut part_target_ms = None;
    let mut server_control = None;
    let mut preload_hint_uri = None;
    // `#EXT-X-PART`s seen since the last segment: they precede the `#EXTINF` of
    // the segment they belong to, and a run left over at the end is the segment
    // still being produced.
    let mut pending_parts: Vec<Part> = Vec::new();

    for line in lines {
        if let Some(attrs) = line.strip_prefix("#EXT-X-STREAM-INF:") {
            pending_variant = Some(parse_stream_inf(attrs));
        } else if let Some(attrs) = line.strip_prefix("#EXT-X-I-FRAME-STREAM-INF:") {
            if let Some(variant) = parse_i_frame_stream_inf(attrs) {
                i_frame_variants.push(variant);
            }
        } else if let Some(attrs) = line.strip_prefix("#EXT-X-MEDIA:") {
            if let Some(r) = parse_media(attrs) {
                renditions.push(r);
            }
        } else if let Some(rest) = line.strip_prefix("#EXTINF:") {
            pending_segment = Some(parse_extinf_ms(rest));
        } else if let Some(rest) = line.strip_prefix("#EXT-X-BYTERANGE:") {
            pending_byterange = Some(parse_byterange(rest));
        } else if let Some(rest) = line.strip_prefix("#EXT-X-TARGETDURATION:") {
            target_duration_secs = rest.trim().parse().unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("#EXT-X-MEDIA-SEQUENCE:") {
            media_sequence = rest
                .trim()
                .parse()
                .map_err(|_| HlsError::MalformedMediaSequence)?;
        } else if let Some(rest) = line.strip_prefix("#EXT-X-DISCONTINUITY-SEQUENCE:") {
            discontinuity_sequence = rest
                .trim()
                .parse()
                .map_err(|_| HlsError::MalformedDiscontinuitySequence)?;
        } else if let Some(attrs) = line.strip_prefix("#EXT-X-MAP:") {
            let pairs = attr_pairs(attrs);
            let uri = pairs
                .iter()
                .find(|(k, _)| *k == "URI")
                .map(|(_, v)| String::from(v.trim_matches('"')));
            let byte_range = pairs
                .iter()
                .find(|(k, _)| *k == "BYTERANGE")
                .and_then(|(_, v)| {
                    let (length, offset) = parse_byterange(v.trim_matches('"'));
                    (length > 0).then_some(ByteRange {
                        offset: offset.unwrap_or(0),
                        length,
                    })
                });
            current_map = uri.map(|uri| InitSegment { uri, byte_range });
        } else if let Some(attrs) = line.strip_prefix("#EXT-X-KEY:") {
            match parse_key(attrs)? {
                Some(key) => {
                    current_keys.retain(|current| current.key_format != key.key_format);
                    current_keys.push(key);
                }
                None => current_keys.clear(),
            }
        } else if let Some(attrs) = line.strip_prefix("#EXT-X-SESSION-KEY:") {
            session_keys.push(parse_key(attrs)?.ok_or(HlsError::MalformedKey)?);
        } else if let Some(attrs) = line.strip_prefix("#EXT-X-PART:") {
            pending_parts.push(parse_part(attrs, &pending_parts).ok_or(HlsError::MalformedPart)?);
        } else if let Some(attrs) = line.strip_prefix("#EXT-X-PART-INF:") {
            part_target_ms = attr_pairs(attrs)
                .iter()
                .find(|(k, _)| *k == "PART-TARGET")
                .and_then(|(_, v)| parse_thousandths(v));
        } else if let Some(attrs) = line.strip_prefix("#EXT-X-SERVER-CONTROL:") {
            let pairs = attr_pairs(attrs);
            let find = |name: &str| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
            server_control = Some(ServerControl {
                can_block_reload: find("CAN-BLOCK-RELOAD") == Some("YES"),
                part_hold_back_ms: find("PART-HOLD-BACK").and_then(parse_thousandths),
            });
        } else if let Some(attrs) = line.strip_prefix("#EXT-X-PRELOAD-HINT:") {
            let pairs = attr_pairs(attrs);
            let find = |name: &str| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
            if find("TYPE") == Some("PART") {
                preload_hint_uri = find("URI").map(|uri| String::from(uri.trim_matches('"')));
            }
        } else if line == "#EXT-X-ENDLIST" {
            end_list = true;
        } else if line == "#EXT-X-I-FRAMES-ONLY" {
            i_frames_only = true;
        } else if line == "#EXT-X-GAP" {
            pending_gap = true;
        } else if line == "#EXT-X-DISCONTINUITY" {
            pending_discontinuity = true;
        } else if line.starts_with('#') {
            // any other tag / comment: ignored
        } else if let Some(mut variant) = pending_variant.take() {
            variant.uri = String::from(line);
            variants.push(variant);
        } else if let Some(duration_ms) = pending_segment.take() {
            let uri = String::from(line);
            let byte_range = pending_byterange.take().map(|(length, offset)| {
                // An absent `@offset` continues from the previous sub-range of the
                // same resource (RFC 8216 §4.3.2.2), else starts at 0.
                let offset = offset.unwrap_or_else(|| {
                    segments
                        .last()
                        .filter(|s: &&Segment| s.uri == uri)
                        .and_then(|s| s.byte_range)
                        .map_or(0, |r| r.offset.saturating_add(r.length))
                });
                ByteRange { offset, length }
            });
            segments.push(Segment {
                uri,
                duration_ms,
                keys: current_keys.clone(),
                byte_range,
                gap: core::mem::take(&mut pending_gap),
                discontinuity: core::mem::take(&mut pending_discontinuity),
                parts: core::mem::take(&mut pending_parts),
                map: current_map.clone(),
            });
        }
        // a bare URI with no pending tag is ignored
    }

    if pending_variant.is_some() || pending_segment.is_some() {
        return Err(HlsError::DanglingTag);
    }

    // Parts with no `#EXTINF` after them are the segment the server is still
    // producing: it plays as a segment whose only fetchable pieces are its parts.
    if !pending_parts.is_empty() {
        let duration_ms = pending_parts
            .iter()
            .fold(0u32, |sum, p| sum.saturating_add(p.duration_ms));
        segments.push(Segment {
            uri: String::new(),
            duration_ms,
            keys: current_keys.clone(),
            byte_range: None,
            gap: pending_gap,
            discontinuity: pending_discontinuity,
            parts: pending_parts,
            map: current_map.clone(),
        });
    }

    if !variants.is_empty() || !renditions.is_empty() || !i_frame_variants.is_empty() {
        Ok(Playlist::Master(MasterPlaylist {
            variants,
            renditions,
            session_keys,
            i_frame_variants,
        }))
    } else {
        if media_sequence.checked_add(segments.len() as u64).is_none() {
            return Err(HlsError::MalformedMediaSequence);
        }
        Ok(Playlist::Media(MediaPlaylist {
            target_duration_secs,
            media_sequence,
            discontinuity_sequence,
            segments,
            end_list,
            part_target_ms,
            server_control,
            preload_hint_uri,
            i_frames_only,
        }))
    }
}

/// Parse an `#EXT-X-PART` attribute list. `DURATION` and `URI` are required
/// (`None` without them, which the caller turns into a parse failure);
/// `prev_parts` resolves a `BYTERANGE` that omits its `@offset`, which continues
/// from the previous part of the same resource.
fn parse_part(attrs: &str, prev_parts: &[Part]) -> Option<Part> {
    let pairs = attr_pairs(attrs);
    let find = |name: &str| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
    let duration_ms = parse_thousandths(find("DURATION")?)?;
    let uri = String::from(find("URI")?.trim_matches('"'));
    let byte_range = find("BYTERANGE").and_then(|v| {
        let (length, offset) = parse_byterange(v.trim_matches('"'));
        let offset = offset.unwrap_or_else(|| {
            prev_parts
                .iter()
                .rev()
                .find(|p| p.uri == uri)
                .and_then(|p| p.byte_range)
                .map_or(0, |r| r.offset.saturating_add(r.length))
        });
        (length > 0).then_some(ByteRange { offset, length })
    });
    Some(Part {
        uri,
        duration_ms,
        byte_range,
        independent: find("INDEPENDENT") == Some("YES"),
        gap: find("GAP") == Some("YES"),
    })
}

/// Parse an `#EXT-X-STREAM-INF` attribute list. Unknown attributes are ignored;
/// the URI is filled in by the caller from the following line.
fn parse_stream_inf(attrs: &str) -> Variant {
    let mut bandwidth = 0u64;
    let mut resolution = None;
    let mut codecs = None;
    let mut supplemental_codecs = None;
    let mut frame_rate_millihertz = None;
    let mut video_range = None;
    let mut audio_group = None;
    let mut subtitles_group = None;
    let mut video_group = None;
    let unquote = |v: &str| String::from(v.trim_matches('"'));
    for (key, value) in attr_pairs(attrs) {
        match key {
            "BANDWIDTH" => bandwidth = value.parse().unwrap_or(0),
            "RESOLUTION" => resolution = parse_resolution(value),
            "CODECS" => codecs = Some(unquote(value)),
            "SUPPLEMENTAL-CODECS" => supplemental_codecs = Some(unquote(value)),
            "FRAME-RATE" => frame_rate_millihertz = parse_thousandths(value),
            "VIDEO-RANGE" => video_range = VideoRange::from_name(value),
            "AUDIO" => audio_group = Some(unquote(value)),
            "SUBTITLES" => subtitles_group = Some(unquote(value)),
            "VIDEO" => video_group = Some(unquote(value)),
            _ => {}
        }
    }
    Variant {
        bandwidth,
        resolution,
        codecs,
        supplemental_codecs,
        frame_rate_millihertz,
        video_range,
        uri: String::new(),
        audio_group,
        subtitles_group,
        video_group,
    }
}

fn parse_i_frame_stream_inf(attrs: &str) -> Option<IFrameVariant> {
    // RFC 8216 4.3.4.3 requires URI, so a tag without one is skipped like a malformed EXT-X-MEDIA
    let uri = attr_pairs(attrs)
        .iter()
        .find(|(key, _)| *key == "URI")
        .map(|(_, value)| String::from(value.trim_matches('"')))?;
    let variant = parse_stream_inf(attrs);
    Some(IFrameVariant {
        bandwidth: variant.bandwidth,
        resolution: variant.resolution,
        codecs: variant.codecs,
        video_range: variant.video_range,
        uri,
    })
}

/// Parse an `#EXT-X-MEDIA` attribute list into a [`Rendition`]. Requires `TYPE`,
/// `GROUP-ID`, and `NAME` (RFC 8216 §4.3.4.1); an unknown / missing `TYPE` or a
/// missing required field yields `None` (the tag is skipped, not a parse error).
fn parse_media(attrs: &str) -> Option<Rendition> {
    let pairs = attr_pairs(attrs);
    let find = |name: &str| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
    let unquote = |v: &str| String::from(v.trim_matches('"'));
    let media_type = match find("TYPE")? {
        "AUDIO" => MediaType::Audio,
        "VIDEO" => MediaType::Video,
        "SUBTITLES" => MediaType::Subtitles,
        "CLOSED-CAPTIONS" => MediaType::ClosedCaptions,
        _ => return None,
    };
    Some(Rendition {
        media_type,
        group_id: unquote(find("GROUP-ID")?),
        name: unquote(find("NAME")?),
        language: find("LANGUAGE").map(unquote),
        uri: find("URI").map(unquote),
        default: find("DEFAULT") == Some("YES"),
        autoselect: find("AUTOSELECT") == Some("YES"),
    })
}

const IDENTITY_KEY_FORMAT: &str = "identity";

/// Parse an `#EXT-X-KEY` attribute list. `METHOD=NONE` yields `None`, clearing
/// encryption.
fn parse_key(attrs: &str) -> Result<Option<SegmentKey>, HlsError> {
    let pairs = attr_pairs(attrs);
    let find = |name: &str| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
    let method = match find("METHOD") {
        Some("NONE") => return Ok(None),
        Some("AES-128") => KeyMethod::Aes128,
        Some("SAMPLE-AES") => KeyMethod::SampleAes,
        Some("SAMPLE-AES-CTR") => KeyMethod::SampleAesCtr,
        _ => return Err(HlsError::MalformedKey),
    };
    let uri = String::from(find("URI").ok_or(HlsError::MalformedKey)?.trim_matches('"'));
    let hex_attribute = |name: &str| {
        find(name)
            .map(|value| parse_iv(value).ok_or(HlsError::MalformedKey))
            .transpose()
    };
    Ok(Some(SegmentKey {
        method,
        uri,
        iv: hex_attribute("IV")?,
        key_id: hex_attribute("KEYID")?,
        key_format: find("KEYFORMAT")
            .map(|format| format.trim_matches('"'))
            .filter(|format| *format != IDENTITY_KEY_FORMAT)
            .map(String::from),
    }))
}

/// `IV=0x<32 hex digits>` -> 16 bytes. Anything else is rejected.
fn parse_iv(value: &str) -> Option<[u8; 16]> {
    let hex = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))?;
    hex_array(hex)
}

/// Split a comma-separated `KEY=VALUE` attribute list, respecting double-quoted
/// values (which may contain commas, as `CODECS` does).
fn attr_pairs(attrs: &str) -> Vec<(&str, &str)> {
    let mut pairs = Vec::new();
    let bytes = attrs.as_bytes();
    let (mut start, mut in_quotes) = (0usize, false);
    let mut i = 0;
    while i <= bytes.len() {
        let at_end = i == bytes.len();
        if !at_end && bytes[i] == b'"' {
            in_quotes = !in_quotes;
        }
        if at_end || (bytes[i] == b',' && !in_quotes) {
            if let Some((k, v)) = attrs[start..i].split_once('=') {
                pairs.push((k.trim(), v.trim()));
            }
            start = i + 1;
        }
        i += 1;
    }
    pairs
}

fn parse_resolution(value: &str) -> Option<(u32, u32)> {
    let (w, h) = value.split_once('x')?;
    Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
}

/// `<n>[@<o>]` (an `#EXT-X-BYTERANGE` value or a MAP `BYTERANGE` attribute) ->
/// (length `n`, optional offset `o`). A missing / malformed length yields `0`,
/// so a bogus tag produces an inert range rather than a parse failure.
fn parse_byterange(rest: &str) -> (u64, Option<u64>) {
    let (n, o) = match rest.trim().split_once('@') {
        Some((n, o)) => (n, Some(o)),
        None => (rest.trim(), None),
    };
    let length = n.trim().parse().unwrap_or(0);
    let offset = o.and_then(|o| o.trim().parse().ok());
    (length, offset)
}

/// `#EXTINF:<seconds>[,<title>]` -> duration in ms. Seconds may be fractional.
fn parse_extinf_ms(rest: &str) -> u32 {
    parse_thousandths(rest.split(',').next().unwrap_or("")).unwrap_or(0)
}

/// A fractional-seconds attribute (`#EXTINF`, `PART-TARGET`, `PART-HOLD-BACK`,
/// `DURATION`) -> milliseconds. `None` for anything not a finite non-negative
/// number, and a value beyond `u32::MAX` ms saturates rather than wrapping. The
/// `+ 0.5` rounds: `9.009` is not exactly representable, and truncating it would
/// lose a millisecond off every segment duration (`round` is std-only).
fn parse_thousandths(value: &str) -> Option<u32> {
    match value.trim().parse::<f64>() {
        Ok(s) if s.is_finite() && s >= 0.0 => Some((s * 1000.0 + 0.5).min(u32::MAX as f64) as u32),
        _ => None,
    }
}

/// Render a media playlist as `.m3u8` text, the inverse of [`parse`]: the tags a
/// player needs to fetch the segments, in RFC 8216 order. `#EXT-X-VERSION` is
/// derived from the features used (6 for an `#EXT-X-MAP`, 4 for byte ranges,
/// else 3 for the fractional `#EXTINF` durations), and `#EXT-X-KEY` is written
/// only where the key in effect changes, including a `METHOD=NONE` to clear it.
fn media_type_name(media_type: MediaType) -> &'static str {
    match media_type {
        MediaType::Audio => "AUDIO",
        MediaType::Video => "VIDEO",
        MediaType::Subtitles => "SUBTITLES",
        MediaType::ClosedCaptions => "CLOSED-CAPTIONS",
    }
}

// RFC 8216 4.3.4: the renditions, each variant's EXT-X-STREAM-INF and URI, then the I-frame variants
pub fn write_master(playlist: &MasterPlaylist) -> String {
    let mut out = String::from("#EXTM3U\n#EXT-X-VERSION:6\n#EXT-X-INDEPENDENT-SEGMENTS\n");
    for key in &playlist.session_keys {
        let _ = writeln!(out, "#EXT-X-SESSION-KEY:{}", key_attributes(key));
    }
    for rendition in &playlist.renditions {
        let _ = write!(
            out,
            "#EXT-X-MEDIA:TYPE={},GROUP-ID=\"{}\",NAME=\"{}\"",
            media_type_name(rendition.media_type),
            rendition.group_id,
            rendition.name
        );
        if let Some(language) = &rendition.language {
            let _ = write!(out, ",LANGUAGE=\"{language}\"");
        }
        if rendition.default {
            out.push_str(",DEFAULT=YES");
        }
        if rendition.autoselect {
            out.push_str(",AUTOSELECT=YES");
        }
        if let Some(uri) = &rendition.uri {
            let _ = write!(out, ",URI=\"{uri}\"");
        }
        out.push('\n');
    }
    for variant in &playlist.variants {
        let _ = write!(out, "#EXT-X-STREAM-INF:BANDWIDTH={}", variant.bandwidth);
        if let Some(codecs) = &variant.codecs {
            let _ = write!(out, ",CODECS=\"{codecs}\"");
        }
        if let Some((width, height)) = variant.resolution {
            let _ = write!(out, ",RESOLUTION={width}x{height}");
        }
        if let Some(millihertz) = variant.frame_rate_millihertz {
            let _ = write!(
                out,
                ",FRAME-RATE={}.{:03}",
                millihertz / 1000,
                millihertz % 1000
            );
        }
        if let Some(video_range) = variant.video_range {
            let _ = write!(out, ",VIDEO-RANGE={}", video_range.name());
        }
        if let Some(supplemental_codecs) = &variant.supplemental_codecs {
            let _ = write!(out, ",SUPPLEMENTAL-CODECS=\"{supplemental_codecs}\"");
        }
        let groups = [
            ("AUDIO", &variant.audio_group),
            ("VIDEO", &variant.video_group),
            ("SUBTITLES", &variant.subtitles_group),
        ];
        for (name, group) in groups {
            if let Some(group) = group {
                let _ = write!(out, ",{name}=\"{group}\"");
            }
        }
        let _ = writeln!(out, "\n{}", variant.uri);
    }
    for variant in &playlist.i_frame_variants {
        let _ = write!(
            out,
            "#EXT-X-I-FRAME-STREAM-INF:BANDWIDTH={}",
            variant.bandwidth
        );
        if let Some(codecs) = &variant.codecs {
            let _ = write!(out, ",CODECS=\"{codecs}\"");
        }
        if let Some((width, height)) = variant.resolution {
            let _ = write!(out, ",RESOLUTION={width}x{height}");
        }
        if let Some(video_range) = variant.video_range {
            let _ = write!(out, ",VIDEO-RANGE={}", video_range.name());
        }
        let _ = writeln!(out, ",URI=\"{}\"", variant.uri);
    }
    out
}

pub fn write_media(playlist: &MediaPlaylist) -> String {
    let mut out = String::from("#EXTM3U\n");
    let version = if playlist.first_init_segment().is_some() {
        6
    } else if playlist.i_frames_only || playlist.segments.iter().any(|s| s.byte_range.is_some()) {
        4
    } else {
        3
    };
    let _ = writeln!(out, "#EXT-X-VERSION:{version}");
    let _ = writeln!(
        out,
        "#EXT-X-TARGETDURATION:{}",
        playlist.target_duration_secs
    );
    let _ = writeln!(out, "#EXT-X-MEDIA-SEQUENCE:{}", playlist.media_sequence);
    if playlist.discontinuity_sequence > 0 {
        let _ = writeln!(
            out,
            "#EXT-X-DISCONTINUITY-SEQUENCE:{}",
            playlist.discontinuity_sequence
        );
    }
    if playlist.i_frames_only {
        out.push_str("#EXT-X-I-FRAMES-ONLY\n");
    }
    if let Some(control) = playlist.server_control {
        out.push_str("#EXT-X-SERVER-CONTROL:");
        let mut attributes = Vec::new();
        if control.can_block_reload {
            attributes.push(String::from("CAN-BLOCK-RELOAD=YES"));
        }
        if let Some(hold_back_ms) = control.part_hold_back_ms {
            attributes.push(alloc::format!(
                "PART-HOLD-BACK={}",
                seconds_text(hold_back_ms)
            ));
        }
        let _ = writeln!(out, "{}", attributes.join(","));
    }
    if let Some(part_target_ms) = playlist.part_target_ms {
        let _ = writeln!(
            out,
            "#EXT-X-PART-INF:PART-TARGET={}",
            seconds_text(part_target_ms)
        );
    }
    let mut keys_in_effect: &[SegmentKey] = &[];
    let mut map_in_effect: Option<&InitSegment> = None;
    for segment in &playlist.segments {
        if segment.discontinuity {
            out.push_str("#EXT-X-DISCONTINUITY\n");
        }
        if let Some(map) = segment
            .map
            .as_ref()
            .filter(|&map| Some(map) != map_in_effect)
        {
            let _ = write!(out, "#EXT-X-MAP:URI=\"{}\"", map.uri);
            if let Some(r) = map.byte_range {
                let _ = write!(out, ",BYTERANGE=\"{}@{}\"", r.length, r.offset);
            }
            out.push('\n');
            map_in_effect = Some(map);
        }
        // RFC 8216bis 4.4.4.4: EXT-X-KEY tags before an EXT-X-MAP also cover its init section, which sample encryption leaves clear
        if segment.keys != keys_in_effect {
            out.push_str(&key_tags(keys_in_effect, &segment.keys));
            keys_in_effect = &segment.keys;
        }
        for part in &segment.parts {
            let _ = write!(
                out,
                "#EXT-X-PART:DURATION={},URI=\"{}\"",
                seconds_text(part.duration_ms),
                part.uri
            );
            if let Some(r) = part.byte_range {
                let _ = write!(out, ",BYTERANGE=\"{}@{}\"", r.length, r.offset);
            }
            if part.independent {
                out.push_str(",INDEPENDENT=YES");
            }
            if part.gap {
                out.push_str(",GAP=YES");
            }
            out.push('\n');
        }
        // the segment still being produced lists only its parts
        if segment.incomplete() {
            continue;
        }
        let _ = writeln!(out, "#EXTINF:{},", seconds_text(segment.duration_ms));
        if let Some(r) = segment.byte_range {
            let _ = writeln!(out, "#EXT-X-BYTERANGE:{}@{}", r.length, r.offset);
        }
        let _ = writeln!(out, "{}", segment.uri);
    }
    if let Some(uri) = &playlist.preload_hint_uri {
        let _ = writeln!(out, "#EXT-X-PRELOAD-HINT:TYPE=PART,URI=\"{uri}\"");
    }
    if playlist.end_list {
        out.push_str("#EXT-X-ENDLIST\n");
    }
    out
}

fn seconds_text(milliseconds: u32) -> String {
    alloc::format!("{}.{:03}", milliseconds / 1000, milliseconds % 1000)
}

// RFC 8216bis 4.4.4.4: a key stays in effect until a tag with its KEYFORMAT replaces it, so dropping a format needs a METHOD=NONE first
fn key_tags(previous: &[SegmentKey], next: &[SegmentKey]) -> String {
    let mut tags = String::new();
    let replaces_every_format = previous
        .iter()
        .all(|old| next.iter().any(|new| new.key_format == old.key_format));
    if !replaces_every_format {
        tags.push_str("#EXT-X-KEY:METHOD=NONE\n");
    }
    for key in next {
        tags.push_str("#EXT-X-KEY:");
        tags.push_str(&key_attributes(key));
        tags.push('\n');
    }
    tags
}

fn key_attributes(key: &SegmentKey) -> String {
    let method = match key.method {
        KeyMethod::Aes128 => "AES-128",
        KeyMethod::SampleAes => "SAMPLE-AES",
        KeyMethod::SampleAesCtr => "SAMPLE-AES-CTR",
    };
    let mut attributes = String::new();
    let _ = write!(attributes, "METHOD={method},URI=\"{}\"", key.uri);
    if let Some(iv) = key.iv {
        let _ = write!(attributes, ",IV=0x{}", hex_encode(&iv));
    }
    if let Some(kid) = key.key_id {
        let _ = write!(attributes, ",KEYID=0x{}", hex_encode(&kid));
    }
    if let Some(format) = &key.key_format {
        let _ = write!(
            attributes,
            ",KEYFORMAT=\"{format}\",KEYFORMATVERSIONS=\"1\""
        );
    }
    attributes
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::string::ToString;

    #[test]
    fn parse_iv_rejects_non_ascii_without_panicking() {
        // 29 hex zeros + a 3-byte char: 32 bytes total but not ASCII, so the old
        // str-index slicing would panic on a char boundary. Must reject cleanly.
        let mut bad = String::from("0x");
        bad.push_str(&"0".repeat(29));
        bad.push('€');
        assert!(parse_iv(&bad).is_none());
        // a valid IV still parses
        assert_eq!(
            parse_iv("0x000102030405060708090a0b0c0d0e0f"),
            Some([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
        );
    }

    #[test]
    fn parses_media_playlist_with_fractional_durations() {
        let text = "#EXTM3U\n\
            #EXT-X-VERSION:3\n\
            #EXT-X-TARGETDURATION:10\n\
            #EXT-X-MEDIA-SEQUENCE:7\n\
            #EXTINF:9.009,\n\
            seg0.ts\n\
            #EXTINF:9.009,\n\
            seg1.ts\n\
            #EXTINF:3.003,\n\
            seg2.ts\n\
            #EXT-X-ENDLIST\n";
        let Playlist::Media(m) = parse(text).unwrap() else {
            panic!("expected media playlist");
        };
        assert_eq!(m.target_duration_secs, 10);
        assert_eq!(m.media_sequence, 7);
        assert!(m.end_list);
        assert_eq!(m.segments.len(), 3);
        assert_eq!(
            m.segments[0],
            Segment {
                uri: "seg0.ts".into(),
                duration_ms: 9009,
                keys: Vec::new(),
                byte_range: None,
                gap: false,
                discontinuity: false,
                parts: Vec::new(),
                map: None,
            }
        );
        assert_eq!(m.segments[2].duration_ms, 3003);
    }

    #[test]
    fn parses_fmp4_media_playlist_with_init_map() {
        let text = "#EXTM3U\n\
            #EXT-X-TARGETDURATION:4\n\
            #EXT-X-MAP:URI=\"init.mp4\"\n\
            #EXTINF:4.0,\n\
            seg0.m4s\n\
            #EXT-X-ENDLIST\n";
        let Playlist::Media(m) = parse(text).unwrap() else {
            panic!("expected media playlist");
        };
        assert_eq!(
            m.first_init_segment().map(|map| map.uri.as_str()),
            Some("init.mp4"),
            "EXT-X-MAP init segment recovered"
        );
        assert_eq!(m.segments[0].uri, "seg0.m4s");
    }

    /// A live packager pads a freshly started playlist with `#EXT-X-GAP`
    /// placeholders whose URI it never wrote (mediamtx names them all
    /// `gap.mp4`). The flag has to survive the parse or `HlsSrc` fetches them and
    /// takes a 404.
    #[test]
    fn marks_ext_x_gap_segments() {
        let text = "#EXTM3U\n\
            #EXT-X-TARGETDURATION:1\n\
            #EXT-X-MEDIA-SEQUENCE:1\n\
            #EXT-X-GAP\n\
            #EXTINF:1.0,\n\
            gap.mp4\n\
            #EXTINF:1.0,\n\
            seg2.mp4\n";
        let Playlist::Media(m) = parse(text).unwrap() else {
            panic!("expected media playlist");
        };
        assert!(m.segments[0].gap, "the tagged segment is a gap");
        assert!(
            !m.segments[1].gap,
            "the tag applies to one segment, not the rest of the playlist"
        );
    }

    #[test]
    fn parses_byterange_segments_with_implicit_and_explicit_offsets() {
        // Single-file CMAF: init + three fragments are sub-ranges of one resource.
        // The first BYTERANGE gives an explicit offset; the rest continue from the
        // previous sub-range of the same URI (absent @offset).
        let text = "#EXTM3U\n\
            #EXT-X-TARGETDURATION:1\n\
            #EXT-X-MAP:URI=\"all.mp4\",BYTERANGE=\"800@0\"\n\
            #EXTINF:1.0,\n#EXT-X-BYTERANGE:200@800\nall.mp4\n\
            #EXTINF:1.0,\n#EXT-X-BYTERANGE:300\nall.mp4\n\
            #EXTINF:1.0,\n#EXT-X-BYTERANGE:150\nall.mp4\n\
            #EXT-X-ENDLIST\n";
        let Playlist::Media(m) = parse(text).unwrap() else {
            panic!("expected media playlist");
        };
        assert_eq!(
            m.first_init_segment(),
            Some(&InitSegment {
                uri: "all.mp4".into(),
                byte_range: Some(ByteRange {
                    offset: 0,
                    length: 800
                })
            })
        );
        assert_eq!(m.segments.len(), 3);
        assert_eq!(
            m.segments[0].byte_range,
            Some(ByteRange {
                offset: 800,
                length: 200
            })
        );
        // Implicit offset continues after the previous sub-range (800+200=1000).
        assert_eq!(
            m.segments[1].byte_range,
            Some(ByteRange {
                offset: 1000,
                length: 300
            })
        );
        // And again (1000+300=1300).
        assert_eq!(
            m.segments[2].byte_range,
            Some(ByteRange {
                offset: 1300,
                length: 150
            })
        );
    }

    #[test]
    fn each_segment_carries_the_map_in_effect() {
        let text = "#EXTM3U\n\
            #EXT-X-MAP:URI=\"main.mp4\"\n\
            #EXTINF:4.0,\nmain0.m4s\n\
            #EXT-X-DISCONTINUITY\n\
            #EXT-X-MAP:URI=\"ad.mp4\"\n\
            #EXTINF:4.0,\nad0.m4s\n\
            #EXT-X-ENDLIST\n";
        let Playlist::Media(m) = parse(text).unwrap() else {
            panic!("expected media playlist");
        };
        let maps: Vec<Option<&str>> = m
            .segments
            .iter()
            .map(|segment| segment.map.as_ref().map(|map| map.uri.as_str()))
            .collect();
        assert_eq!(maps, [Some("main.mp4"), Some("ad.mp4")]);
    }

    #[test]
    fn ts_media_playlist_has_no_init_map() {
        let text = "#EXTM3U\n#EXTINF:4.0,\nseg0.ts\n#EXT-X-ENDLIST\n";
        let Playlist::Media(m) = parse(text).unwrap() else {
            panic!("expected media playlist");
        };
        assert_eq!(m.first_init_segment(), None);
    }

    #[test]
    fn parses_master_and_selects_by_bandwidth() {
        let text = "#EXTM3U\n\
            #EXT-X-STREAM-INF:BANDWIDTH=800000,RESOLUTION=640x360,CODECS=\"avc1.4d401e,mp4a.40.2\"\n\
            low.m3u8\n\
            #EXT-X-STREAM-INF:BANDWIDTH=2400000,RESOLUTION=1280x720\n\
            high.m3u8\n";
        let Playlist::Master(master) = parse(text).unwrap() else {
            panic!("expected master playlist");
        };
        assert_eq!(master.variants.len(), 2);
        assert_eq!(master.variants[0].resolution, Some((640, 360)));
        assert_eq!(
            master.variants[0].codecs.as_deref(),
            Some("avc1.4d401e,mp4a.40.2")
        );

        // No cap: highest bandwidth wins.
        assert_eq!(master.select(None).unwrap().uri, "high.m3u8");
        // Cap below the high variant: the low one is chosen.
        assert_eq!(master.select(Some(1_000_000)).unwrap().uri, "low.m3u8");
        // Cap below everything: falls back to the lowest.
        assert_eq!(master.select(Some(1)).unwrap().uri, "low.m3u8");
    }

    #[test]
    fn parses_master_renditions_and_variant_group_links() {
        // A master with two alternate audio renditions (an AUDIO group) and a
        // subtitle rendition, plus a variant binding both groups.
        let text = "#EXTM3U\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aac\",NAME=\"English\",LANGUAGE=\"en\",DEFAULT=YES,AUTOSELECT=YES,URI=\"audio/en.m3u8\"\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aac\",NAME=\"Français\",LANGUAGE=\"fr\",AUTOSELECT=YES,URI=\"audio/fr.m3u8\"\n\
            #EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID=\"subs\",NAME=\"English\",LANGUAGE=\"en\",URI=\"subs/en.m3u8\"\n\
            #EXT-X-STREAM-INF:BANDWIDTH=2400000,RESOLUTION=1280x720,CODECS=\"avc1.4d401e,mp4a.40.2\",AUDIO=\"aac\",SUBTITLES=\"subs\"\n\
            video/720p.m3u8\n";
        let Playlist::Master(master) = parse(text).unwrap() else {
            panic!("expected master playlist");
        };
        assert_eq!(master.variants.len(), 1);
        let v = &master.variants[0];
        assert_eq!(v.audio_group.as_deref(), Some("aac"));
        assert_eq!(v.subtitles_group.as_deref(), Some("subs"));
        assert_eq!(v.codec_list(), alloc::vec!["avc1.4d401e", "mp4a.40.2"]);

        // The variant's audio group offers two alternate renditions, in order.
        let audio = master.renditions_in(MediaType::Audio, "aac");
        assert_eq!(audio.len(), 2);
        assert_eq!(audio[0].name, "English");
        assert_eq!(audio[0].language.as_deref(), Some("en"));
        assert!(audio[0].default, "first audio rendition is DEFAULT=YES");
        assert_eq!(audio[0].uri.as_deref(), Some("audio/en.m3u8"));
        assert_eq!(audio[1].language.as_deref(), Some("fr"));
        assert!(!audio[1].default);

        let subs = master.renditions_in(MediaType::Subtitles, "subs");
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0].uri.as_deref(), Some("subs/en.m3u8"));
    }

    #[test]
    fn pick_rendition_honours_language_then_default() {
        let text = "#EXTM3U\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"English\",LANGUAGE=\"en\",DEFAULT=YES,URI=\"a/en.m3u8\"\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"Français\",LANGUAGE=\"fr-FR\",URI=\"a/fr.m3u8\"\n\
            #EXT-X-STREAM-INF:BANDWIDTH=1,AUDIO=\"a\"\nv.m3u8\n";
        let Playlist::Master(m) = parse(text).unwrap() else {
            panic!("master")
        };

        // Exact language (case-insensitive).
        assert_eq!(
            m.pick_rendition(MediaType::Audio, "a", Some("FR-fr"))
                .unwrap()
                .name,
            "Français"
        );
        // Primary-subtag prefix: `fr` matches `fr-FR`.
        assert_eq!(
            m.pick_rendition(MediaType::Audio, "a", Some("fr"))
                .unwrap()
                .name,
            "Français"
        );
        // No preference -> the DEFAULT=YES rendition.
        assert_eq!(
            m.pick_rendition(MediaType::Audio, "a", None).unwrap().name,
            "English"
        );
        // An unknown language falls back to DEFAULT, not nothing.
        assert_eq!(
            m.pick_rendition(MediaType::Audio, "a", Some("de"))
                .unwrap()
                .name,
            "English"
        );
        // An empty group yields None.
        assert!(m
            .pick_rendition(MediaType::Audio, "nope", Some("en"))
            .is_none());
    }

    #[test]
    fn media_only_renditions_still_form_a_master() {
        // A playlist with #EXT-X-MEDIA but no #EXT-X-STREAM-INF is still a master
        // (renditions present), not mis-parsed as an empty media playlist.
        let text = "#EXTM3U\n\
            #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"main\",URI=\"a.m3u8\"\n";
        let Playlist::Master(master) = parse(text).unwrap() else {
            panic!("expected master playlist");
        };
        assert!(master.variants.is_empty());
        assert_eq!(master.renditions.len(), 1);
        assert_eq!(master.renditions[0].media_type, MediaType::Audio);
    }

    #[test]
    fn ext_x_key_applies_to_following_segments_until_changed() {
        let text = "#EXTM3U\n\
            #EXT-X-KEY:METHOD=AES-128,URI=\"k1.key\",IV=0x00000000000000000000000000000001\n\
            #EXTINF:4.0,\n\
            seg0.ts\n\
            #EXTINF:4.0,\n\
            seg1.ts\n\
            #EXT-X-KEY:METHOD=NONE\n\
            #EXTINF:4.0,\n\
            seg2.ts\n\
            #EXT-X-KEY:METHOD=AES-128,URI=\"k2.key\"\n\
            #EXTINF:4.0,\n\
            seg3.ts\n\
            #EXT-X-ENDLIST\n";
        let Playlist::Media(m) = parse(text).unwrap() else {
            panic!("expected media playlist");
        };
        let mut iv1 = [0u8; 16];
        iv1[15] = 1;
        assert_eq!(
            m.segments[0].keys,
            [SegmentKey {
                method: KeyMethod::Aes128,
                uri: "k1.key".into(),
                iv: Some(iv1),
                key_id: None,
                key_format: None,
            }],
        );
        // The key carries forward to the next segment unchanged.
        assert_eq!(m.segments[1].keys, m.segments[0].keys);
        // METHOD=NONE clears it.
        assert!(m.segments[2].keys.is_empty());
        // A new key with no IV defaults to a sequence-derived IV (resolved later).
        assert_eq!(
            m.segments[3].keys,
            [SegmentKey {
                method: KeyMethod::Aes128,
                uri: "k2.key".into(),
                iv: None,
                key_id: None,
                key_format: None,
            }],
        );
    }

    #[test]
    fn keys_with_different_keyformats_apply_together_until_their_own_format_replaces_them() {
        let text = "#EXTM3U\n\
            #EXT-X-KEY:METHOD=SAMPLE-AES-CTR,URI=\"k1.key\",KEYFORMAT=\"identity\"\n\
            #EXT-X-KEY:METHOD=SAMPLE-AES-CTR,URI=\"data:text/plain;base64,AAAA\",KEYFORMAT=\"urn:uuid:edef8ba9-79d6-4ace-a3c8-27dcd51d21ed\",KEYFORMATVERSIONS=\"1\"\n\
            #EXTINF:4.0,\n\
            seg0.m4s\n\
            #EXT-X-KEY:METHOD=SAMPLE-AES-CTR,URI=\"k2.key\"\n\
            #EXTINF:4.0,\n\
            seg1.m4s\n";
        let Playlist::Media(m) = parse(text).unwrap() else {
            panic!("expected media playlist");
        };
        let uris = |segment: &Segment| -> Vec<String> {
            segment.keys.iter().map(|key| key.uri.clone()).collect()
        };
        assert_eq!(
            uris(&m.segments[0]),
            ["k1.key", "data:text/plain;base64,AAAA"]
        );
        assert_eq!(m.segments[0].keys[0].key_format, None);
        assert_eq!(
            uris(&m.segments[1]),
            ["data:text/plain;base64,AAAA", "k2.key"]
        );
        assert!(m.segments[1]
            .keys
            .iter()
            .all(|key| key.method == KeyMethod::SampleAesCtr));
    }

    #[test]
    fn a_key_that_cannot_be_applied_fails_the_playlist() {
        for key in [
            "METHOD=SAMPLE-AES-CBC,URI=\"k.key\"",
            "URI=\"k.key\"",
            "METHOD=AES-128",
            "METHOD=AES-128,URI=\"k.key\",IV=0x01",
            "METHOD=SAMPLE-AES,URI=\"k.key\",KEYID=zz",
        ] {
            let text = alloc::format!("#EXTM3U\n#EXT-X-KEY:{key}\n#EXTINF:4.0,\nseg0.ts\n");
            assert_eq!(parse(&text).err(), Some(HlsError::MalformedKey), "{key}");
        }
    }

    #[test]
    fn written_media_playlist_parses_back_identically() {
        // Every media-playlist feature the writer emits: an fMP4 init map, a
        // rotating key, byte ranges, a discontinuity, and a closing ENDLIST.
        let mut iv = [0u8; 16];
        iv[15] = 0x2a;
        let key = SegmentKey {
            method: KeyMethod::Aes128,
            uri: "k.key".into(),
            iv: Some(iv),
            key_id: None,
            key_format: None,
        };
        let drm_key = SegmentKey {
            method: KeyMethod::Aes128,
            uri: "skd://key".into(),
            iv: None,
            key_id: Some([7; 16]),
            key_format: Some("com.apple.streamingkeydelivery".into()),
        };
        let init = InitSegment {
            uri: "init.mp4".into(),
            byte_range: None,
        };
        let original = MediaPlaylist {
            target_duration_secs: 4,
            media_sequence: 12,
            discontinuity_sequence: 3,
            segments: alloc::vec![
                Segment {
                    uri: "seg0.m4s".into(),
                    duration_ms: 4000,
                    keys: Vec::new(),
                    byte_range: None,
                    gap: false,
                    discontinuity: false,
                    parts: Vec::new(),
                    map: Some(init.clone()),
                },
                Segment {
                    uri: "seg1.m4s".into(),
                    duration_ms: 3960,
                    keys: alloc::vec![key.clone(), drm_key],
                    byte_range: Some(ByteRange {
                        offset: 900,
                        length: 250,
                    }),
                    gap: false,
                    discontinuity: false,
                    parts: Vec::new(),
                    map: Some(init.clone()),
                },
                Segment {
                    uri: "seg2.m4s".into(),
                    duration_ms: 120,
                    keys: alloc::vec![key],
                    byte_range: None,
                    gap: false,
                    discontinuity: true,
                    parts: Vec::new(),
                    map: Some(init.clone()),
                },
            ],
            end_list: true,
            part_target_ms: None,
            server_control: None,
            preload_hint_uri: None,
            i_frames_only: false,
        };
        let text = write_media(&original);
        assert!(
            text.starts_with("#EXTM3U\n#EXT-X-VERSION:6\n"),
            "an EXT-X-MAP playlist declares version 6: {text}"
        );
        assert!(
            text.contains("#EXTINF:3.960,\n"),
            "fractional EXTINF: {text}"
        );
        let Playlist::Media(back) = parse(&text).unwrap() else {
            panic!("expected media playlist");
        };
        assert_eq!(back, original);
    }

    #[test]
    fn a_media_sequence_that_numbers_segments_past_u64_fails_the_playlist() {
        let playlist = |sequence: &str| {
            parse(&format!(
                "#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXT-X-MEDIA-SEQUENCE:{sequence}\n#EXTINF:9.0,\nseg0.ts\n"
            ))
        };
        assert!(playlist(&(u64::MAX - 1).to_string()).is_ok());
        assert_eq!(
            playlist(&u64::MAX.to_string()),
            Err(HlsError::MalformedMediaSequence)
        );
        assert_eq!(playlist("seven"), Err(HlsError::MalformedMediaSequence));
    }

    #[test]
    fn rejects_non_playlist() {
        assert_eq!(parse("not a playlist\n"), Err(HlsError::NotAPlaylist));
    }

    #[test]
    fn flags_dangling_segment_tag() {
        let text = "#EXTM3U\n#EXTINF:5.0,\n";
        assert_eq!(parse(text), Err(HlsError::DanglingTag));
    }

    /// The low-latency shape a real LL-HLS packager (mediamtx) publishes: parts
    /// precede the `#EXTINF` of the segment they belong to, and the run of parts
    /// left at the end is the segment still being produced.
    const PART_SECS: f64 = 0.2;
    const SEGMENT_SECS: f64 = 1.0;
    const HOLD_BACK_SECS: f64 = 0.5;

    fn ll_playlist(hold_back: Option<f64>) -> String {
        let control = match hold_back {
            Some(h) => alloc::format!("CAN-BLOCK-RELOAD=YES,PART-HOLD-BACK={h:.5}"),
            None => String::from("CAN-BLOCK-RELOAD=YES"),
        };
        alloc::format!(
            "#EXTM3U\n\
             #EXT-X-VERSION:10\n\
             #EXT-X-TARGETDURATION:1\n\
             #EXT-X-SERVER-CONTROL:{control},CAN-SKIP-UNTIL=6.00000\n\
             #EXT-X-PART-INF:PART-TARGET={PART_SECS:.5}\n\
             #EXT-X-MEDIA-SEQUENCE:79\n\
             #EXT-X-MAP:URI=\"init.mp4\"\n\
             #EXTINF:{SEGMENT_SECS:.5},\n\
             seg79.mp4\n\
             #EXT-X-PART:DURATION={PART_SECS:.5},URI=\"part400.mp4\",INDEPENDENT=YES\n\
             #EXT-X-PART:DURATION={PART_SECS:.5},URI=\"part401.mp4\"\n\
             #EXTINF:{SEGMENT_SECS:.5},\n\
             seg80.mp4\n\
             #EXT-X-PART:DURATION={PART_SECS:.5},URI=\"part402.mp4\",INDEPENDENT=YES\n\
             #EXT-X-PART:DURATION={PART_SECS:.5},URI=\"part403.mp4\",GAP=YES\n\
             #EXT-X-PRELOAD-HINT:TYPE=PART,URI=\"part404.mp4\"\n"
        )
    }

    #[test]
    fn parses_low_latency_tags_and_trailing_partial_segment() {
        let part_ms = (PART_SECS * 1000.0) as u32;
        let Playlist::Media(m) = parse(&ll_playlist(Some(HOLD_BACK_SECS))).unwrap() else {
            panic!("expected media playlist");
        };
        assert_eq!(
            m.part_target_ms,
            Some(part_ms),
            "EXT-X-PART-INF PART-TARGET"
        );
        assert_eq!(
            m.server_control,
            Some(ServerControl {
                can_block_reload: true,
                part_hold_back_ms: Some((HOLD_BACK_SECS * 1000.0) as u32),
            })
        );
        assert!(m.low_latency(), "parts plus a blocking-reload server");
        assert_eq!(m.part_hold_back_ms(), (HOLD_BACK_SECS * 1000.0) as u32);

        // Three segments: two complete, then the one being produced.
        assert_eq!(m.segments.len(), 3);
        assert!(
            m.segments[0].parts.is_empty(),
            "an older segment lost its parts"
        );
        assert!(!m.segments[0].incomplete());

        // The parts before an #EXTINF belong to that segment, not the previous one.
        let seg80 = &m.segments[1];
        assert_eq!(seg80.uri, "seg80.mp4");
        assert_eq!(seg80.parts.len(), 2);
        assert_eq!(seg80.parts[0].uri, "part400.mp4");
        assert_eq!(seg80.parts[0].duration_ms, part_ms);
        assert!(seg80.parts[0].independent);
        assert!(!seg80.parts[1].independent);

        // The trailing run of parts is the segment still being produced: no URI,
        // duration summed from its parts, and the GAP part flagged.
        let open = &m.segments[2];
        assert!(open.incomplete(), "no #EXTINF yet, so only its parts exist");
        assert_eq!(open.parts.len(), 2);
        assert_eq!(open.duration_ms, part_ms * 2);
        assert!(!open.parts[0].gap);
        assert!(open.parts[1].gap, "GAP=YES part must not be fetched");
    }

    #[test]
    fn part_hold_back_falls_back_to_three_part_targets() {
        let Playlist::Media(m) = parse(&ll_playlist(None)).unwrap() else {
            panic!("expected media playlist");
        };
        assert_eq!(m.server_control.unwrap().part_hold_back_ms, None);
        assert_eq!(m.part_hold_back_ms(), (PART_SECS * 1000.0) as u32 * 3);
    }

    #[test]
    fn plain_playlist_offers_no_low_latency() {
        let text = "#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4.0,\nseg0.ts\n";
        let Playlist::Media(m) = parse(text).unwrap() else {
            panic!("expected media playlist");
        };
        assert!(!m.low_latency());
        assert_eq!(m.part_target_ms, None);
        assert_eq!(m.server_control, None);
        assert_eq!(m.part_hold_back_ms(), 0);
        assert!(m.segments[0].parts.is_empty());
    }

    /// A server that declares SERVER-CONTROL without publishing parts (a plain
    /// playlist with delta updates) is not a low-latency one: blocking a reload
    /// on a part index that does not exist would hang.
    #[test]
    fn server_control_without_parts_is_not_low_latency() {
        let text = "#EXTM3U\n#EXT-X-TARGETDURATION:4\n\
                    #EXT-X-SERVER-CONTROL:CAN-BLOCK-RELOAD=YES\n\
                    #EXTINF:4.0,\nseg0.ts\n";
        let Playlist::Media(m) = parse(text).unwrap() else {
            panic!("expected media playlist");
        };
        assert!(!m.low_latency());
    }

    #[test]
    fn malformed_part_fails_the_parse() {
        // A Part Index is positional (the `_HLS_part` directive names it), so a
        // part that cannot be read has to fail the playlist, not be skipped.
        for attrs in [
            "URI=\"p.mp4\"",               // no DURATION
            "DURATION=0.2",                // no URI
            "DURATION=abc,URI=\"p.mp4\"",  // unparseable DURATION
            "DURATION=-0.2,URI=\"p.mp4\"", // negative DURATION
        ] {
            let text = alloc::format!("#EXTM3U\n#EXT-X-PART:{attrs}\n");
            assert_eq!(
                parse(&text),
                Err(HlsError::MalformedPart),
                "must reject #EXT-X-PART:{attrs}"
            );
        }
    }

    #[test]
    fn part_byterange_continues_from_the_previous_part_of_the_resource() {
        // Single-file CMAF: consecutive parts are sub-ranges of one resource, the
        // second omitting its @offset.
        let text = "#EXTM3U\n\
            #EXT-X-PART-INF:PART-TARGET=0.2\n\
            #EXT-X-PART:DURATION=0.2,URI=\"all.mp4\",BYTERANGE=\"200@800\"\n\
            #EXT-X-PART:DURATION=0.2,URI=\"all.mp4\",BYTERANGE=\"300\"\n";
        let Playlist::Media(m) = parse(text).unwrap() else {
            panic!("expected media playlist");
        };
        let parts = &m.segments[0].parts;
        assert_eq!(
            parts[0].byte_range,
            Some(ByteRange {
                offset: 800,
                length: 200
            })
        );
        assert_eq!(
            parts[1].byte_range,
            Some(ByteRange {
                offset: 1000,
                length: 300
            })
        );
    }

    #[test]
    fn a_written_master_playlist_parses_back_to_itself() {
        let master = MasterPlaylist {
            variants: Vec::from([Variant {
                bandwidth: 2_400_000,
                resolution: Some((1280, 720)),
                codecs: Some(String::from("hvc1.2.4.L93.90,mp4a.40.2,wvtt")),
                supplemental_codecs: Some(String::from("dvh1.08.04/db1p")),
                frame_rate_millihertz: Some(23_976),
                video_range: Some(VideoRange::Pq),
                uri: String::from("video_0.m3u8"),
                audio_group: Some(String::from("audio")),
                subtitles_group: Some(String::from("subtitles")),
                video_group: None,
            }]),
            renditions: Vec::from([
                Rendition {
                    media_type: MediaType::Audio,
                    group_id: String::from("audio"),
                    name: String::from("English"),
                    language: Some(String::from("en")),
                    uri: Some(String::from("audio_1.m3u8")),
                    default: true,
                    autoselect: true,
                },
                Rendition {
                    media_type: MediaType::Subtitles,
                    group_id: String::from("subtitles"),
                    name: String::from("English"),
                    language: None,
                    uri: Some(String::from("text_2.m3u8")),
                    default: false,
                    autoselect: false,
                },
            ]),
            session_keys: Vec::from([SegmentKey {
                method: KeyMethod::SampleAes,
                uri: String::from("skd://key"),
                iv: None,
                key_id: None,
                key_format: Some(String::from("com.apple.streamingkeydelivery")),
            }]),
            i_frame_variants: Vec::from([IFrameVariant {
                bandwidth: 86_000,
                resolution: Some((1280, 720)),
                codecs: Some(String::from("avc1.64001F")),
                video_range: Some(VideoRange::Hlg),
                uri: String::from("video_0_iframes.m3u8"),
            }]),
        };
        assert_eq!(
            parse(&write_master(&master)).unwrap(),
            Playlist::Master(master)
        );
    }

    #[test]
    fn a_written_low_latency_playlist_parses_back_to_itself() {
        let part = |uri: &str, independent: bool| Part {
            uri: String::from(uri),
            duration_ms: 500,
            byte_range: None,
            independent,
            gap: false,
        };
        let segment = |uri: &str, parts: Vec<Part>| Segment {
            uri: String::from(uri),
            duration_ms: 500 * parts.len() as u32,
            keys: Vec::new(),
            byte_range: None,
            gap: false,
            discontinuity: false,
            parts,
            map: None,
        };
        let playlist = MediaPlaylist {
            target_duration_secs: 1,
            media_sequence: 7,
            discontinuity_sequence: 0,
            segments: Vec::from([
                segment(
                    "seg7.m4s",
                    Vec::from([part("seg7.part0.m4s", true), part("seg7.part1.m4s", false)]),
                ),
                segment("", Vec::from([part("seg8.part0.m4s", true)])),
            ]),
            end_list: false,
            part_target_ms: Some(500),
            server_control: Some(ServerControl {
                can_block_reload: true,
                part_hold_back_ms: Some(1500),
            }),
            preload_hint_uri: Some(String::from("seg8.part1.m4s")),
            i_frames_only: false,
        };
        let text = write_media(&playlist);
        let Playlist::Media(parsed) = parse(&text).unwrap() else {
            panic!("a media playlist: {text}");
        };
        assert_eq!(parsed, playlist, "{text}");
        assert!(parsed.low_latency());
    }
}
