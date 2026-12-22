// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! HLS packaging sink (`hlssink`). Cuts the muxed byte stream arriving on its
//! sink pad into media segment files and publishes a rolling `.m3u8` media
//! playlist beside them, so a standard HLS client can play the output live or,
//! after `#EXT-X-ENDLIST`, as VOD:
//!
//! ```text
//! ... ! tsmux ! hlssink location=seg%05d.ts playlist-location=out.m3u8
//! ... ! mp4mux fragment-duration=2000 ! hlssink location=seg%05d.m4s init-location=init.mp4
//! ```
//!
//! The muxer stays a separate element (GStreamer's `hlssink2` bundles one
//! internally), so the same sink packages MPEG-TS or CMAF / fMP4 depending on
//! what feeds it.
//!
//! A segment may only start at a keyframe, and closes at the first keyframe at
//! or past `target-duration` (`0` cuts at every keyframe and leaves the pacing to
//! the muxer). The two containers say "keyframe" differently:
//!
//! - MPEG-TS: one input frame is one access unit, so `FrameTiming::keyframe`
//!   marks the boundary candidates and the frame PTSs give the durations.
//! - fMP4: the byte stream is walked as boxes. A `moof` whose first sample is a
//!   sync sample opens a fragment and is a boundary candidate; the `trun` sample
//!   durations in the track timescale give the exact segment duration. `ftyp` +
//!   `moov` are the init segment: written once to `init-location` and named by
//!   the playlist's `#EXT-X-MAP`.
//!
//! Playlist URIs are the *basename* of the segment path (prefixed by
//! `playlist-root` when set), so the playlist, its segments, and the init
//! segment are expected to live in one directory.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use std::fs;
use std::io::Write;

use g2g_core::{
    AsyncElement, ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome,
    ElementMetadata, G2gError, OutputSink, PadTemplate, PadTemplates, PipelinePacket, PropError,
    PropKind, PropValue, PropertySpec, TextFormat,
};

use crate::cenc::{
    fragment_seig_kid, parse_pssh, parse_sinf, CencDefaults, CencScheme, PLAYREADY_SYSTEM_ID,
    WIDEVINE_SYSTEM_ID,
};
use crate::filesink::{io_err, path_io_err};
use crate::fmp4segment::{
    fragment_info, keyframe_ranges, segment_bits_per_second, Fmp4Segmenter, KeyframeRange,
};
use crate::hls::{
    write_media, ByteRange, InitSegment, KeyMethod, MediaPlaylist, Part, Segment, SegmentKey,
    ServerControl,
};
use crate::mp4box::{boxes, find_box, mp4_box, protected_entry_sinf, sample_entries};
use crate::multifilesink::expand;
use crate::subparse::{write_cue_block, WEBVTT_HEADER};
use crate::textencoding::{base64_encode, hex_encode};
use g2g_core::log::short_type_name;

/// # Example
///
/// ```no_run
/// use g2g_plugins::hlssink::HlsSink;
///
/// // ... ! tsmux ! hlssink location=seg%05d.ts playlist-location=out.m3u8
/// let sink = HlsSink::new("seg%05d.ts")
///     .with_playlist_location("out.m3u8")
///     .with_target_duration(4);
/// ```
pub struct HlsSink {
    location: String,
    playlist_location: String,
    init_location: String,
    playlist_root: String,
    // empty writes one file per segment
    single_media_file: String,
    single_file: Option<fs::File>,
    single_file_length: u64,
    target_duration_secs: u64,
    playlist_length: u64,
    max_files: u64,
    /// What the segments hold, from the negotiated caps.
    segment_format: Option<SegmentFormat>,
    /// Index of the next segment file (the `location` pattern's printf field).
    index: u64,
    /// MPEG-TS only: bytes of the segment being cut, and its duration so far.
    open_segment: Vec<u8>,
    open_duration_ns: u64,
    fmp4: Fmp4Segmenter,
    written_init_segment: Option<InitSegment>,
    /// MPEG-TS only: the PTS the open segment starts at, the last PTS seen, and
    /// the last inter-frame delta (the final frame's duration is not carried, so
    /// the previous delta stands in for it).
    segment_start_pts_ns: u64,
    last_pts_ns: Option<u64>,
    frame_duration_ns: u64,
    // WebVTT only: where the latest cue of the open window ends
    last_cue_end_ns: u64,
    playlist: MediaPlaylist,
    /// Segment files on disk in write order, for `max-files` pruning.
    on_disk: VecDeque<String>,
    segments_written: u64,
    peak_bits_per_second: u64,
    // 0 writes no partial segments
    part_target_ms: u64,
    // LL-HLS: the parts of the segment being written, and the part files of the newest whole segments
    open_parts: Vec<Part>,
    part_paths: VecDeque<Vec<String>>,
    // empty when the stream is clear
    key_uri: String,
    fairplay_key_uri: String,
    // the IV of SAMPLE-AES MPEG-TS segments, which tsmux encrypts with
    encryption_iv: Option<[u8; 16]>,
    // the #EXT-X-KEYs of the last segment written
    segment_keys: Vec<SegmentKey>,
    // the init segment's encrypted track
    protection: Option<CencDefaults>,
    // empty writes no I-frame playlist
    i_frame_playlist_location: String,
    i_frame_playlist: MediaPlaylist,
    // MPEG-TS only: the keyframes of the open segment
    open_i_frames: Vec<KeyframeRange>,
    // the I-frame entries of each listed segment, oldest first
    i_frames_per_segment: VecDeque<usize>,
    i_frame_peak_bits_per_second: u64,
    #[cfg(feature = "http-server")]
    http_address: String,
    // `None` serves nothing, `Some(0)` lets the OS pick the port
    #[cfg(feature = "http-server")]
    http_port: Option<u16>,
    #[cfg(feature = "http-server")]
    file_server: Option<crate::httpserver::FileServer>,
    // this sink's own server's file table, or one shared with other sinks
    #[cfg(feature = "http-server")]
    publisher: Option<crate::httpserver::FilePublisher>,
}

impl core::fmt::Debug for HlsSink {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HlsSink")
            .field("location", &self.location)
            .field("playlist_location", &self.playlist_location)
            .field("target_duration_secs", &self.target_duration_secs)
            .field("playlist_length", &self.playlist_length)
            .field("max_files", &self.max_files)
            .field("segments_written", &self.segments_written)
            .finish_non_exhaustive()
    }
}

impl Default for HlsSink {
    fn default() -> Self {
        Self::new("segment%05d.ts")
    }
}

fn refusal<T>(reason: &str) -> G2gError {
    g2g_core::g2g_error!(
        g2g_core::log::Target::category(short_type_name::<T>()),
        "{reason}"
    );
    G2gError::CapsMismatch
}

// the key-uri and fairplay-key-uri placeholder for the hex KID, one URI per key under key rotation
const KID_PLACEHOLDER: &str = "$KID$";

fn track_protection(moov: &[u8]) -> Result<Option<CencDefaults>, G2gError> {
    let mut protection = None;
    for (_, trak) in boxes(moov).filter(|(kind, _)| *kind == b"trak") {
        if let Some(sinf) = sample_entries(trak).and_then(protected_entry_sinf) {
            protection = Some(parse_sinf(sinf)?);
        }
    }
    Ok(protection)
}

impl HlsSink {
    /// `location` is a printf-style segment pattern with one integer field, e.g.
    /// `segment%05d.ts`; without a field the index is appended.
    pub fn new(location: impl Into<String>) -> Self {
        let empty_playlist = MediaPlaylist {
            target_duration_secs: 0,
            media_sequence: 0,
            segments: Vec::new(),
            end_list: false,
            part_target_ms: None,
            server_control: None,
            preload_hint_uri: None,
            i_frames_only: false,
        };
        Self {
            location: location.into(),
            playlist_location: String::from("playlist.m3u8"),
            init_location: String::from("init.mp4"),
            playlist_root: String::new(),
            single_media_file: String::new(),
            single_file: None,
            single_file_length: 0,
            target_duration_secs: 15,
            playlist_length: 5,
            max_files: 10,
            segment_format: None,
            index: 0,
            open_segment: Vec::new(),
            open_duration_ns: 0,
            fmp4: Fmp4Segmenter::default(),
            written_init_segment: None,
            part_target_ms: 0,
            open_parts: Vec::new(),
            part_paths: VecDeque::new(),
            key_uri: String::new(),
            fairplay_key_uri: String::new(),
            encryption_iv: None,
            segment_keys: Vec::new(),
            protection: None,
            i_frame_playlist_location: String::new(),
            i_frame_playlist: MediaPlaylist {
                i_frames_only: true,
                ..empty_playlist.clone()
            },
            open_i_frames: Vec::new(),
            i_frames_per_segment: VecDeque::new(),
            i_frame_peak_bits_per_second: 0,
            segment_start_pts_ns: 0,
            last_pts_ns: None,
            last_cue_end_ns: 0,
            frame_duration_ns: 0,
            playlist: empty_playlist,
            on_disk: VecDeque::new(),
            segments_written: 0,
            peak_bits_per_second: 0,
            #[cfg(feature = "http-server")]
            http_address: String::from(HTTP_DEFAULT_ADDRESS),
            #[cfg(feature = "http-server")]
            http_port: None,
            #[cfg(feature = "http-server")]
            file_server: None,
            #[cfg(feature = "http-server")]
            publisher: None,
        }
    }

    #[cfg(feature = "http-server")]
    pub(crate) fn with_publisher(mut self, publisher: crate::httpserver::FilePublisher) -> Self {
        self.publisher = Some(publisher);
        self
    }

    pub(crate) fn init_segment(&self) -> &[u8] {
        self.fmp4.init()
    }

    // a rotating key belongs to its segments, so no session key covers it
    pub(crate) fn session_keys(&self) -> &[SegmentKey] {
        let rotating = self
            .protection
            .as_ref()
            .is_some_and(CencDefaults::rotates_keys);
        if rotating {
            return &[];
        }
        &self.segment_keys
    }

    // RFC 8216 4.3.4.2 BANDWIDTH: the highest segment bit rate
    pub(crate) fn peak_bits_per_second(&self) -> u64 {
        self.peak_bits_per_second
    }

    pub(crate) fn i_frame_peak_bits_per_second(&self) -> u64 {
        self.i_frame_peak_bits_per_second
    }

    /// Serve the playlist, init segment and listed segments over HTTP on
    /// `address:port`. Port 0 lets the OS pick, read back with [`Self::http_port`].
    #[cfg(feature = "http-server")]
    pub fn with_http_server(mut self, address: impl Into<String>, port: u16) -> Self {
        self.http_address = address.into();
        self.http_port = Some(port);
        self
    }

    /// The port the HTTP server listens on, once configured.
    #[cfg(feature = "http-server")]
    pub fn http_port(&self) -> Option<u16> {
        self.file_server.as_ref().map(|server| server.port())
    }

    #[cfg(feature = "http-server")]
    fn publish(&self, path: &str, content_type: &'static str) {
        if let Some(publisher) = &self.publisher {
            publisher.publish(basename(path), path, content_type);
        }
    }

    #[cfg(not(feature = "http-server"))]
    fn publish(&self, _path: &str, _content_type: &'static str) {}

    #[cfg(feature = "http-server")]
    fn withdraw(&self, path: &str) {
        if let Some(publisher) = &self.publisher {
            publisher.withdraw(basename(path));
        }
    }

    #[cfg(not(feature = "http-server"))]
    fn withdraw(&self, _path: &str) {}

    /// Where the `.m3u8` media playlist is written.
    pub fn with_playlist_location(mut self, path: impl Into<String>) -> Self {
        self.playlist_location = path.into();
        self
    }

    /// Where the fMP4 init segment (`ftyp`+`moov`) is written. Unused for
    /// MPEG-TS, which carries its PAT/PMT in every segment.
    pub fn with_init_location(mut self, path: impl Into<String>) -> Self {
        self.init_location = path.into();
        self
    }

    /// Prefix prepended to each segment URI in the playlist, for serving the
    /// segments from a different path than the playlist.
    pub fn with_playlist_root(mut self, root: impl Into<String>) -> Self {
        self.playlist_root = root.into();
        self
    }

    pub fn with_single_media_file(mut self, path: impl Into<String>) -> Self {
        self.single_media_file = path.into();
        self
    }

    /// Target segment duration in seconds; a segment closes at the first keyframe
    /// at or past it. `0` cuts at every keyframe.
    pub fn with_target_duration(mut self, secs: u64) -> Self {
        self.target_duration_secs = secs;
        self
    }

    /// How many segments the playlist lists (`0` = every segment ever written,
    /// the VOD case). Dropping the oldest advances `#EXT-X-MEDIA-SEQUENCE`.
    pub fn with_playlist_length(mut self, count: u64) -> Self {
        self.playlist_length = count;
        self
    }

    /// How many segment files to keep on disk (`0` = keep all).
    pub fn with_max_files(mut self, count: u64) -> Self {
        self.max_files = count;
        self
    }

    /// Segments closed and written so far.
    pub fn segments_written(&self) -> u64 {
        self.segments_written
    }

    /// The playlist as published, for tests and for a caller serving it from
    /// memory.
    pub fn playlist(&self) -> &MediaPlaylist {
        &self.playlist
    }

    /// The URI a segment path gets in the playlist: its basename, under
    /// `playlist-root` when one is set.
    fn playlist_uri(&self, path: &str) -> String {
        let name = basename(path);
        if self.playlist_root.is_empty() {
            return String::from(name);
        }
        let sep = if self.playlist_root.ends_with('/') {
            ""
        } else {
            "/"
        };
        alloc::format!("{}{sep}{name}", self.playlist_root)
    }

    fn target_duration_ns(&self) -> u64 {
        self.target_duration_secs.saturating_mul(1_000_000_000)
    }

    fn append_to_single_file(&mut self, bytes: &[u8]) -> Result<ByteRange, G2gError> {
        let file = match &mut self.single_file {
            Some(file) => file,
            None => {
                let file = fs::File::create(&self.single_media_file).map_err(|e| {
                    path_io_err(
                        short_type_name::<Self>(),
                        "create",
                        &self.single_media_file,
                        e,
                    )
                })?;
                self.single_file.insert(file)
            }
        };
        file.write_all(bytes).map_err(io_err)?;
        file.flush().map_err(io_err)?;
        let range = ByteRange {
            offset: self.single_file_length,
            length: bytes.len() as u64,
        };
        self.single_file_length += range.length;
        Ok(range)
    }

    // RFC 8216bis 4.4.4.4: SAMPLE-AES over fMP4 is cbcs and SAMPLE-AES-CTR is cenc, one key line per DRM system
    fn segment_keys_for(
        &self,
        protection: &CencDefaults,
        kid: [u8; 16],
        moov_or_moof: &[u8],
    ) -> Result<Vec<SegmentKey>, G2gError> {
        const WIDEVINE_KEY_FORMAT: &str = "urn:uuid:edef8ba9-79d6-4ace-a3c8-27dcd51d21ed";
        const PLAYREADY_KEY_FORMAT: &str = "com.microsoft.playready";
        const FAIRPLAY_KEY_FORMAT: &str = "com.apple.streamingkeydelivery";
        let method = match protection.scheme {
            CencScheme::Cbcs => KeyMethod::SampleAes,
            CencScheme::Cenc => KeyMethod::SampleAesCtr,
            _ => {
                return Err(refusal::<Self>(
                    "HLS signals the cbcs and cenc schemes only",
                ))
            }
        };
        let key = |uri: String, key_id: Option<[u8; 16]>, key_format: Option<&str>| SegmentKey {
            method,
            uri,
            iv: None,
            key_id,
            key_format: key_format.map(String::from),
        };
        let key_uri = |template: &str| template.replace(KID_PLACEHOLDER, &hex_encode(&kid));
        let mut keys = Vec::new();
        if !self.key_uri.is_empty() {
            keys.push(key(key_uri(&self.key_uri), Some(kid), None));
        }
        for (_, payload) in boxes(moov_or_moof).filter(|(kind, _)| *kind == b"pssh") {
            let bytes = mp4_box(b"pssh", payload);
            let pssh =
                parse_pssh(&bytes).ok_or_else(|| refusal::<Self>("a pssh box is malformed"))?;
            // Shaka Packager's KEYFORMAT and data URI for each system
            match pssh.system_id {
                WIDEVINE_SYSTEM_ID => keys.push(key(
                    alloc::format!("data:text/plain;base64,{}", base64_encode(&bytes)),
                    Some(kid),
                    Some(WIDEVINE_KEY_FORMAT),
                )),
                PLAYREADY_SYSTEM_ID => keys.push(key(
                    alloc::format!(
                        "data:text/plain;charset=UTF-16;base64,{}",
                        base64_encode(&pssh.data)
                    ),
                    None,
                    Some(PLAYREADY_KEY_FORMAT),
                )),
                _ => {}
            }
        }
        if !self.fairplay_key_uri.is_empty() {
            if method != KeyMethod::SampleAes {
                return Err(refusal::<Self>("FairPlay decrypts cbcs only, not cenc"));
            }
            keys.push(key(
                key_uri(&self.fairplay_key_uri),
                None,
                Some(FAIRPLAY_KEY_FORMAT),
            ));
        }
        if keys.is_empty() {
            return Err(refusal::<Self>(
                "an encrypted init segment needs key-uri, fairplay-key-uri or a Widevine or PlayReady pssh",
            ));
        }
        Ok(keys)
    }

    // RFC 8216bis 4.4.4.4: key lines apply to whole segments, so every fragment of one must name the same key
    fn rotating_keys(
        &self,
        protection: &CencDefaults,
        media: &[u8],
        segment_keys_so_far: Option<&[SegmentKey]>,
    ) -> Result<Vec<SegmentKey>, G2gError> {
        let mut signalled = segment_keys_so_far.map(<[SegmentKey]>::to_vec);
        for (_, moof) in boxes(media).filter(|(kind, _)| *kind == b"moof") {
            let kid = fragment_seig_kid(moof, protection.scheme).ok_or_else(|| {
                refusal::<Self>("a segment under key rotation names no key in a seig sample group")
            })?;
            let keys = self.segment_keys_for(protection, kid, moof)?;
            if signalled
                .as_ref()
                .is_some_and(|signalled| *signalled != keys)
            {
                return Err(refusal::<Self>(
                    "the key changes inside a segment: make crypto-period-duration a multiple of the segment length",
                ));
            }
            signalled = Some(keys);
        }
        signalled.ok_or(G2gError::CapsMismatch)
    }

    fn write_init(&mut self) -> Result<(), G2gError> {
        let init = self.fmp4.init().to_vec();
        let moov = find_box(&init, b"moov").ok_or(G2gError::CapsMismatch)?;
        self.protection = track_protection(moov)?;
        self.segment_keys = match &self.protection {
            None => Vec::new(),
            Some(protection) if protection.rotates_keys() => {
                let names_one_key =
                    |uri: &String| !uri.is_empty() && !uri.contains(KID_PLACEHOLDER);
                if names_one_key(&self.key_uri) || names_one_key(&self.fairplay_key_uri) {
                    return Err(refusal::<Self>(
                        "under key rotation key-uri and fairplay-key-uri need $KID$, so each key gets its own URI",
                    ));
                }
                Vec::new()
            }
            Some(protection) => self.segment_keys_for(protection, protection.kid, moov)?,
        };
        let (path, byte_range) = if self.single_media_file.is_empty() {
            fs::write(&self.init_location, &init).map_err(|e| {
                path_io_err(short_type_name::<Self>(), "write", &self.init_location, e)
            })?;
            (self.init_location.clone(), None)
        } else {
            let range = self.append_to_single_file(&init)?;
            (self.single_media_file.clone(), Some(range))
        };
        self.written_init_segment = Some(InitSegment {
            uri: self.playlist_uri(&path),
            byte_range,
        });
        self.publish(&path, FMP4_CONTENT_TYPE);
        Ok(())
    }

    // the path the segment went to, and its range when every segment shares one file
    fn write_segment(&mut self, segment: &[u8]) -> Result<(String, Option<ByteRange>), G2gError> {
        if !self.single_media_file.is_empty() {
            let range = self.append_to_single_file(segment)?;
            return Ok((self.single_media_file.clone(), Some(range)));
        }
        let path = expand(&self.location, self.index);
        let mut file = fs::File::create(&path)
            .map_err(|e| path_io_err(short_type_name::<Self>(), "create", &path, e))?;
        file.write_all(segment).map_err(io_err)?;
        file.flush().map_err(io_err)?;
        self.index += 1;
        self.on_disk.push_back(path.clone());
        Ok((path, None))
    }

    /// Write a finished segment out, list it, and republish the playlist.
    fn close_segment(&mut self, segment: &[u8], duration_ns: u64) -> Result<(), G2gError> {
        if !self.fmp4.init().is_empty() && self.written_init_segment.is_none() {
            self.write_init()?;
        }
        let content_type = self
            .segment_format
            .ok_or(G2gError::NotConfigured)?
            .content_type();
        if let Some(protection) = self.protection.clone().filter(CencDefaults::rotates_keys) {
            self.segment_keys = self.rotating_keys(&protection, segment, None)?;
        }
        let (path, byte_range) = self.write_segment(segment)?;
        self.segments_written += 1;
        if let Some(bits_per_second) = segment_bits_per_second(segment.len(), duration_ns) {
            self.peak_bits_per_second = self.peak_bits_per_second.max(bits_per_second);
        }
        self.publish(&path, content_type);

        let parts = core::mem::take(&mut self.open_parts);
        let part_paths = (0..parts.len())
            .map(|part| part_path(&path, part))
            .collect();
        self.playlist.segments.push(Segment {
            uri: self.playlist_uri(&path),
            duration_ms: (duration_ns / 1_000_000) as u32,
            keys: self.segment_keys.clone(),
            byte_range,
            gap: false,
            discontinuity: false,
            parts,
            map: self.written_init_segment.clone(),
        });
        if self.part_target_ms > 0 {
            self.prune_parts(part_paths)?;
        }

        if self.playlist_length > 0 {
            while self.playlist.segments.len() as u64 > self.playlist_length {
                self.playlist.segments.remove(0);
                self.playlist.media_sequence += 1;
            }
        }
        // RFC 8216 6.3.3: EXT-X-TARGETDURATION must be at least the longest
        // listed segment, rounded to seconds, and may never be 0.
        let longest = self
            .playlist
            .segments
            .iter()
            .map(|s| s.duration_ms.div_ceil(1000) as u64)
            .max()
            .unwrap_or(0);
        self.playlist.target_duration_secs = self
            .target_duration_secs
            .max(longest)
            .max(1)
            .min(u32::MAX as u64) as u32;

        if !self.i_frame_playlist_location.is_empty() {
            self.list_i_frames(segment, duration_ns)?;
        }

        while self.max_files > 0 && self.on_disk.len() as u64 > self.max_files {
            if let Some(old) = self.on_disk.pop_front() {
                self.withdraw(&old);
                let _ = fs::remove_file(old);
            }
        }
        self.write_playlist()
    }

    fn list_i_frames(&mut self, segment: &[u8], duration_ns: u64) -> Result<(), G2gError> {
        let listed = self
            .playlist
            .segments
            .last()
            .cloned()
            .ok_or(G2gError::NotConfigured)?;
        let keyframes = match self.segment_format {
            Some(SegmentFormat::Fmp4) => {
                let lead_track = *self
                    .fmp4
                    .timescales()
                    .first()
                    .ok_or(G2gError::CapsMismatch)?;
                keyframe_ranges(segment, lead_track)?
            }
            _ => core::mem::take(&mut self.open_i_frames),
        };
        let segment_offset = listed.byte_range.map_or(0, |range| range.offset);
        let ends_ns = keyframes
            .iter()
            .skip(1)
            .map(|next| next.start_ns)
            .chain([duration_ns]);
        for (keyframe, end_ns) in keyframes.iter().zip(ends_ns) {
            let keyframe_duration_ns = end_ns.saturating_sub(keyframe.start_ns);
            if let Some(bits_per_second) =
                segment_bits_per_second(keyframe.length as usize, keyframe_duration_ns)
            {
                self.i_frame_peak_bits_per_second =
                    self.i_frame_peak_bits_per_second.max(bits_per_second);
            }
            self.i_frame_playlist.segments.push(Segment {
                duration_ms: (keyframe_duration_ns / 1_000_000) as u32,
                byte_range: Some(ByteRange {
                    offset: segment_offset + keyframe.offset,
                    length: keyframe.length,
                }),
                parts: Vec::new(),
                ..listed.clone()
            });
        }
        self.i_frames_per_segment.push_back(keyframes.len());
        while self.i_frames_per_segment.len() > self.playlist.segments.len() {
            if let Some(dropped) = self.i_frames_per_segment.pop_front() {
                self.i_frame_playlist.segments.drain(..dropped);
                self.i_frame_playlist.media_sequence += dropped as u64;
            }
        }
        self.i_frame_playlist.target_duration_secs = self.playlist.target_duration_secs;
        self.write_i_frame_playlist()
    }

    // RFC 8216bis 6.2.2: parts stay listed for the last three segments, so older part files go
    fn prune_parts(&mut self, closed_part_paths: Vec<String>) -> Result<(), G2gError> {
        self.part_paths.push_back(closed_part_paths);
        while self.part_paths.len() > PARTED_SEGMENTS_KEPT {
            for path in self.part_paths.pop_front().unwrap_or_default() {
                self.withdraw(&path);
                fs::remove_file(&path)
                    .map_err(|e| path_io_err(short_type_name::<Self>(), "remove", &path, e))?;
            }
        }
        let segments = self.playlist.segments.len();
        for segment in &mut self.playlist.segments[..segments.saturating_sub(PARTED_SEGMENTS_KEPT)]
        {
            segment.parts.clear();
        }
        Ok(())
    }

    fn next_part_path(&self) -> String {
        part_path(&expand(&self.location, self.index), self.open_parts.len())
    }

    // one CMAF chunk, its moof and mdat, becomes one part of the segment being written
    fn write_part(&mut self, bytes: &[u8], duration_ns: u64) -> Result<(), G2gError> {
        let media: Vec<u8> = boxes(bytes)
            .filter(|(kind, _)| *kind != b"ftyp" && *kind != b"moov")
            .flat_map(|(kind, payload)| crate::mp4box::mp4_box(kind, payload))
            .collect();
        let Some(moof) = find_box(&media, b"moof") else {
            return Ok(());
        };
        if self.fmp4.timescales().len() != 1 {
            g2g_core::g2g_error!(
                g2g_core::log::Target::category(short_type_name::<Self>()),
                "part-target needs a CMAF track file: set cmaf=true on the mp4mux feeding it"
            );
            return Err(G2gError::CapsMismatch);
        }
        if duration_ns > self.part_target_ms.saturating_mul(1_000_000) {
            g2g_core::g2g_error!(
                g2g_core::log::Target::category(short_type_name::<Self>()),
                "a {duration_ns} ns chunk is longer than part-target: set mp4mux chunk-duration at or below it"
            );
            return Err(G2gError::CapsMismatch);
        }
        if !self.fmp4.init().is_empty() && self.written_init_segment.is_none() {
            self.write_init()?;
        }
        if let Some(protection) = self.protection.clone().filter(CencDefaults::rotates_keys) {
            let open_segment_keys = (!self.open_parts.is_empty()).then_some(&self.segment_keys[..]);
            self.segment_keys = self.rotating_keys(&protection, &media, open_segment_keys)?;
        }
        let independent = fragment_info(moof, media.len())?.starts_with_sync_sample;
        let path = self.next_part_path();
        fs::write(&path, &media)
            .map_err(|e| path_io_err(short_type_name::<Self>(), "write", &path, e))?;
        self.publish(&path, FMP4_CONTENT_TYPE);
        self.open_parts.push(Part {
            uri: self.playlist_uri(&path),
            duration_ms: (duration_ns / 1_000_000) as u32,
            byte_range: None,
            independent,
            gap: false,
        });
        self.write_playlist()
    }

    // the playlist as written: the whole segments, then the parts of the one being written and a hint at the next part
    fn published_playlist(&self) -> MediaPlaylist {
        let mut playlist = self.playlist.clone();
        if self.part_target_ms == 0 || playlist.end_list {
            return playlist;
        }
        if !self.open_parts.is_empty() {
            playlist.segments.push(Segment {
                uri: String::new(),
                duration_ms: self.open_parts.iter().map(|part| part.duration_ms).sum(),
                keys: self.segment_keys.clone(),
                byte_range: None,
                gap: false,
                discontinuity: false,
                parts: self.open_parts.clone(),
                map: self.written_init_segment.clone(),
            });
        }
        playlist.preload_hint_uri = Some(self.playlist_uri(&self.next_part_path()));
        playlist
    }

    fn write_playlist(&self) -> Result<(), G2gError> {
        replace_playlist(&self.playlist_location, &self.published_playlist())?;
        self.publish_playlist();
        Ok(())
    }

    fn write_i_frame_playlist(&self) -> Result<(), G2gError> {
        replace_playlist(&self.i_frame_playlist_location, &self.i_frame_playlist)?;
        self.publish(&self.i_frame_playlist_location, PLAYLIST_CONTENT_TYPE);
        Ok(())
    }

    #[cfg(feature = "http-server")]
    fn publish_playlist(&self) {
        let Some(publisher) = &self.publisher else {
            return;
        };
        let name = basename(&self.playlist_location);
        if self.part_target_ms == 0 {
            publisher.publish(name, &self.playlist_location, PLAYLIST_CONTENT_TYPE);
            return;
        }
        let edge = crate::httpserver::LivePlaylistEdge {
            next_msn: self.playlist.media_sequence + self.playlist.segments.len() as u64,
            next_part: self.open_parts.len() as u64,
            target_duration_ms: u64::from(self.playlist.target_duration_secs.max(1)) * 1000,
            preload_hint: Some(String::from(basename(&self.next_part_path()))),
            ended: self.playlist.end_list,
        };
        publisher.publish_live_playlist(name, &self.playlist_location, PLAYLIST_CONTENT_TYPE, edge);
    }

    #[cfg(not(feature = "http-server"))]
    fn publish_playlist(&self) {}

    /// One MPEG-TS input frame: a whole access unit's packets. The keyframe flag
    /// says whether it may open a segment.
    fn push_ts(&mut self, bytes: &[u8], pts_ns: u64, keyframe: bool) -> Result<(), G2gError> {
        let keyframe_offset_ns = pts_ns.saturating_sub(self.segment_start_pts_ns);
        // an empty segment never cuts, that would write a zero-length file at the first keyframe
        if keyframe
            && !self.open_segment.is_empty()
            && keyframe_offset_ns >= self.target_duration_ns()
        {
            // the keyframe ends the segment, the delta of an interleaved audio frame would misstate its length
            self.open_duration_ns = keyframe_offset_ns;
            self.close_open_ts_segment()?;
        }
        if self.open_segment.is_empty() {
            self.segment_start_pts_ns = pts_ns;
        }
        if keyframe && !self.i_frame_playlist_location.is_empty() {
            self.open_i_frames.push(KeyframeRange {
                offset: self.open_segment.len() as u64,
                length: bytes.len() as u64,
                start_ns: pts_ns.saturating_sub(self.segment_start_pts_ns),
            });
        }
        if let Some(prev) = self.last_pts_ns {
            if pts_ns > prev {
                self.frame_duration_ns = pts_ns - prev;
            }
        }
        self.last_pts_ns = Some(pts_ns);
        self.open_segment.extend_from_slice(bytes);
        // Through the end of this frame: its own duration is only known once the
        // next one arrives, so the previous delta stands in for it.
        self.open_duration_ns = pts_ns
            .saturating_sub(self.segment_start_pts_ns)
            .saturating_add(self.frame_duration_ns);
        Ok(())
    }

    fn close_open_ts_segment(&mut self) -> Result<(), G2gError> {
        if self.open_segment.is_empty() {
            return Ok(());
        }
        let segment = core::mem::take(&mut self.open_segment);
        let duration_ns = core::mem::take(&mut self.open_duration_ns);
        self.close_segment(&segment, duration_ns)
    }

    // RFC 8216 3.5: X-TIMESTAMP-MAP maps cue time 0 to media time 0, which holds for an fMP4 track starting at tfdt 0
    fn close_cue_window(&mut self, duration_ns: u64) -> Result<(), G2gError> {
        let mut segment =
            alloc::format!("{WEBVTT_HEADER}\nX-TIMESTAMP-MAP=MPEGTS:0,LOCAL:00:00:00.000\n\n")
                .into_bytes();
        segment.append(&mut self.open_segment);
        self.segment_start_pts_ns += duration_ns;
        self.close_segment(&segment, duration_ns)
    }

    // windows are cut on time, not on cues, so the playlist also covers the gaps between cues
    fn push_cue(&mut self, text: &[u8], pts_ns: u64, duration_ns: u64) -> Result<(), G2gError> {
        let target = self.target_duration_ns();
        while target > 0 && pts_ns >= self.segment_start_pts_ns.saturating_add(target) {
            self.close_cue_window(target)?;
        }
        let end_ns = pts_ns.saturating_add(duration_ns);
        let block = write_cue_block(
            0,
            pts_ns,
            end_ns,
            &String::from_utf8_lossy(text),
            TextFormat::WebVtt,
        );
        self.open_segment.extend_from_slice(block.as_bytes());
        self.last_cue_end_ns = self.last_cue_end_ns.max(end_ns);
        Ok(())
    }

    fn close_open_cue_window(&mut self) -> Result<(), G2gError> {
        if self.open_segment.is_empty() {
            return Ok(());
        }
        let duration_ns = self
            .last_cue_end_ns
            .saturating_sub(self.segment_start_pts_ns);
        self.close_cue_window(duration_ns)
    }

    /// One fMP4 input frame: whole top-level boxes (an init segment, a fragment,
    /// or a CMAF chunk).
    fn push_bmff(&mut self, bytes: &[u8]) -> Result<(), G2gError> {
        let open_before_ns = self.fmp4.open_duration_ns();
        let closed = self.fmp4.push(bytes, self.target_duration_ns())?;
        // a chunk that opened a new segment is all of that segment so far
        let chunk_ns = match closed.is_empty() {
            true => self.fmp4.open_duration_ns().saturating_sub(open_before_ns),
            false => self.fmp4.open_duration_ns(),
        };
        for segment in closed {
            self.close_segment(&segment.bytes, segment.duration_ns)?;
        }
        if self.part_target_ms > 0 {
            self.write_part(bytes, chunk_ns)?;
        }
        Ok(())
    }
}

pub(crate) const PLAYLIST_CONTENT_TYPE: &str = "application/vnd.apple.mpegurl";
const PARTED_SEGMENTS_KEPT: usize = 3;
// RFC 8216bis 4.4.3.8: PART-HOLD-BACK is at least three part targets
const PART_HOLD_BACK_TARGETS: u64 = 3;

// seg00003.m4s has parts seg00003.part0.m4s, seg00003.part1.m4s and on, keeping the extension players check
fn part_path(segment_path: &str, part: usize) -> String {
    match segment_path.rsplit_once('.') {
        Some((stem, extension)) => alloc::format!("{stem}.part{part}.{extension}"),
        None => alloc::format!("{segment_path}.part{part}"),
    }
}
const TS_CONTENT_TYPE: &str = "video/mp2t";
const FMP4_CONTENT_TYPE: &str = "video/mp4";
const WEBVTT_CONTENT_TYPE: &str = "text/vtt";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegmentFormat {
    MpegTs,
    Fmp4,
    // timed text cues in, WebVTT segment files out
    WebVtt,
}

impl SegmentFormat {
    fn content_type(self) -> &'static str {
        match self {
            SegmentFormat::MpegTs => TS_CONTENT_TYPE,
            SegmentFormat::Fmp4 => FMP4_CONTENT_TYPE,
            SegmentFormat::WebVtt => WEBVTT_CONTENT_TYPE,
        }
    }
}
#[cfg(feature = "http-server")]
const HTTP_DEFAULT_ADDRESS: &str = "localhost";

fn replace_playlist(path: &str, playlist: &MediaPlaylist) -> Result<(), G2gError> {
    let staging = alloc::format!("{path}.tmp");
    fs::write(&staging, write_media(playlist))
        .map_err(|e| path_io_err(short_type_name::<HlsSink>(), "write", &staging, e))?;
    // a reader polling the live playlist never sees it half written, rename replaces it whole
    fs::rename(&staging, path)
        .map_err(|e| path_io_err(short_type_name::<HlsSink>(), "rename", path, e))
}

pub(crate) fn basename(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

fn accepted_caps() -> Vec<Caps> {
    Vec::from([
        Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegTs,
        },
        Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        },
        Caps::Text {
            format: TextFormat::Utf8,
        },
    ])
}

impl AsyncElement for HlsSink {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    /// Reads host memory, so it takes system frames only. The allocation
    /// cascade turns that into a download demand on a GPU producer.
    fn input_domains(&self) -> g2g_core::memory::DomainSet {
        g2g_core::memory::DomainSet::only(g2g_core::memory::MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        segment_format_of(upstream_caps)?;
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_sink(&self) -> CapsConstraint<'_> {
        CapsConstraint::Accepts(CapsSet::from_alternatives(accepted_caps()))
    }

    fn configure_pipeline(&mut self, absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        let segment_format = segment_format_of(absolute_caps)?;
        let keyed = !self.key_uri.is_empty() || !self.fairplay_key_uri.is_empty();
        if self.encryption_iv.is_some() && !(keyed && segment_format == SegmentFormat::MpegTs) {
            return Err(refusal::<Self>(
                "encryption-iv is the IV of SAMPLE-AES MPEG-TS segments named by key-uri",
            ));
        }
        match segment_format {
            SegmentFormat::MpegTs if keyed => {
                if !self.fairplay_key_uri.is_empty() {
                    return Err(refusal::<Self>(
                        "fairplay-key-uri covers fMP4 segments only",
                    ));
                }
                let iv = self.encryption_iv.ok_or_else(|| {
                    refusal::<Self>("SAMPLE-AES MPEG-TS segments take the tsmux encryption-iv")
                })?;
                self.segment_keys = Vec::from([SegmentKey {
                    method: KeyMethod::SampleAes,
                    uri: self.key_uri.clone(),
                    iv: Some(iv),
                    key_id: None,
                    key_format: None,
                }]);
            }
            SegmentFormat::WebVtt if keyed => {
                return Err(refusal::<Self>("WebVTT segments carry no encryption"));
            }
            _ => {}
        }
        if segment_format == SegmentFormat::WebVtt && !self.i_frame_playlist_location.is_empty() {
            return Err(refusal::<Self>(
                "WebVTT segments have no keyframes for an I-frame playlist",
            ));
        }
        self.segment_format = Some(segment_format);
        if self.part_target_ms > 0 {
            if segment_format != SegmentFormat::Fmp4 || !self.single_media_file.is_empty() {
                g2g_core::g2g_error!(
                    g2g_core::log::Target::category(short_type_name::<Self>()),
                    "part-target writes CMAF parts, so it takes fMP4 input and no single-media-file"
                );
                return Err(G2gError::CapsMismatch);
            }
            let part_target_ms =
                u32::try_from(self.part_target_ms).map_err(|_| G2gError::CapsMismatch)?;
            self.playlist.part_target_ms = Some(part_target_ms);
            self.playlist.server_control = Some(ServerControl {
                can_block_reload: true,
                part_hold_back_ms: Some(
                    part_target_ms.saturating_mul(PART_HOLD_BACK_TARGETS as u32),
                ),
            });
        }
        #[cfg(feature = "http-server")]
        if let (Some(port), None) = (self.http_port, &self.file_server) {
            let server = crate::httpserver::FileServer::bind(&self.http_address, port)?;
            self.publisher = Some(server.publisher().clone());
            self.file_server = Some(server);
        }
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        _out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            #[cfg(feature = "http-server")]
            if let Some(server) = &mut self.file_server {
                server.start()?;
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let slice = frame
                        .domain
                        .require_system_slice(g2g_core::log::short_type_name::<Self>())?;
                    let timing = frame.timing;
                    match self.segment_format.ok_or(G2gError::NotConfigured)? {
                        SegmentFormat::MpegTs => {
                            self.push_ts(slice, timing.pts_ns, timing.keyframe)?
                        }
                        SegmentFormat::Fmp4 => self.push_bmff(slice)?,
                        SegmentFormat::WebVtt => {
                            self.push_cue(slice, timing.pts_ns, timing.duration_ns)?
                        }
                    }
                }
                PipelinePacket::Eos => {
                    match self.segment_format.ok_or(G2gError::NotConfigured)? {
                        SegmentFormat::MpegTs => self.close_open_ts_segment()?,
                        SegmentFormat::Fmp4 => {
                            if let Some(segment) = self.fmp4.finish() {
                                self.close_segment(&segment.bytes, segment.duration_ns)?;
                            }
                        }
                        SegmentFormat::WebVtt => self.close_open_cue_window()?,
                    }
                    self.playlist.end_list = true;
                    self.write_playlist()?;
                    if !self.i_frame_playlist_location.is_empty() {
                        self.i_frame_playlist.end_list = true;
                        self.write_i_frame_playlist()?;
                    }
                }
                PipelinePacket::CapsChanged(c) => {
                    self.segment_format = Some(segment_format_of(&c)?);
                }
                _ => {}
            }
            Ok(())
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        HLSSINK_PROPS
    }

    fn finalizes_on_eos(&self) -> bool {
        true
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "HLS sink",
            "Sink/File",
            "Segments a muxed byte stream and writes an HLS media playlist",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "location" => self.location = value.as_str().ok_or(PropError::Type)?.into(),
            "playlist-location" => {
                self.playlist_location = value.as_str().ok_or(PropError::Type)?.into()
            }
            "init-location" => self.init_location = value.as_str().ok_or(PropError::Type)?.into(),
            "playlist-root" => self.playlist_root = value.as_str().ok_or(PropError::Type)?.into(),
            "single-media-file" => {
                self.single_media_file = value.as_str().ok_or(PropError::Type)?.into()
            }
            "target-duration" => {
                self.target_duration_secs = value.as_uint().ok_or(PropError::Type)?
            }
            "playlist-length" => self.playlist_length = value.as_uint().ok_or(PropError::Type)?,
            "max-files" => self.max_files = value.as_uint().ok_or(PropError::Type)?,
            "key-uri" => self.key_uri = value.as_str().ok_or(PropError::Type)?.into(),
            "fairplay-key-uri" => {
                self.fairplay_key_uri = value.as_str().ok_or(PropError::Type)?.into()
            }
            "encryption-iv" => {
                self.encryption_iv = match value.as_str().ok_or(PropError::Type)? {
                    "" => None,
                    _ => Some(crate::textencoding::hex_bytes(&value)?),
                }
            }
            "part-target" => self.part_target_ms = value.as_uint().ok_or(PropError::Type)?,
            "i-frame-playlist-location" => {
                self.i_frame_playlist_location = value.as_str().ok_or(PropError::Type)?.into()
            }
            #[cfg(feature = "http-server")]
            "http-address" => self.http_address = value.as_str().ok_or(PropError::Type)?.into(),
            #[cfg(feature = "http-server")]
            "http-port" => {
                let port = value.as_uint().ok_or(PropError::Type)?;
                let port = u16::try_from(port).map_err(|_| PropError::Value)?;
                self.http_port = (port != 0).then_some(port);
            }
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "location" => Some(PropValue::Str(self.location.clone())),
            "playlist-location" => Some(PropValue::Str(self.playlist_location.clone())),
            "init-location" => Some(PropValue::Str(self.init_location.clone())),
            "playlist-root" => Some(PropValue::Str(self.playlist_root.clone())),
            "single-media-file" => Some(PropValue::Str(self.single_media_file.clone())),
            "target-duration" => Some(PropValue::Uint(self.target_duration_secs)),
            "playlist-length" => Some(PropValue::Uint(self.playlist_length)),
            "max-files" => Some(PropValue::Uint(self.max_files)),
            "key-uri" => Some(PropValue::Str(self.key_uri.clone())),
            "fairplay-key-uri" => Some(PropValue::Str(self.fairplay_key_uri.clone())),
            "encryption-iv" => Some(PropValue::Str(
                self.encryption_iv
                    .map(|iv| crate::textencoding::hex_encode(&iv))
                    .unwrap_or_default(),
            )),
            "part-target" => Some(PropValue::Uint(self.part_target_ms)),
            "i-frame-playlist-location" => {
                Some(PropValue::Str(self.i_frame_playlist_location.clone()))
            }
            #[cfg(feature = "http-server")]
            "http-address" => Some(PropValue::Str(self.http_address.clone())),
            #[cfg(feature = "http-server")]
            "http-port" => Some(PropValue::Uint(u64::from(self.http_port.unwrap_or(0)))),
            _ => None,
        }
    }
}

/// The container a byte-stream caps names, rejecting anything this sink cannot
/// segment.
fn segment_format_of(caps: &Caps) -> Result<SegmentFormat, G2gError> {
    match caps {
        Caps::ByteStream {
            encoding: ByteStreamEncoding::MpegTs,
        } => Ok(SegmentFormat::MpegTs),
        Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        } => Ok(SegmentFormat::Fmp4),
        Caps::Text {
            format: TextFormat::Utf8,
        } => Ok(SegmentFormat::WebVtt),
        _ => Err(G2gError::CapsMismatch),
    }
}

static HLSSINK_PROPS: &[PropertySpec] = &[
    PropertySpec::new(
        "location",
        PropKind::Str,
        "printf-style segment file pattern, e.g. segment%05d.ts",
    ),
    PropertySpec::new(
        "playlist-location",
        PropKind::Str,
        "path of the .m3u8 media playlist",
    ),
    PropertySpec::new(
        "init-location",
        PropKind::Str,
        "path of the fMP4 init segment named by #EXT-X-MAP",
    ),
    PropertySpec::new(
        "playlist-root",
        PropKind::Str,
        "prefix for the segment URIs written into the playlist",
    ),
    PropertySpec::new(
        "single-media-file",
        PropKind::Str,
        "write every segment, and the fMP4 init segment, into this one file, addressed by byte range (empty = one file per segment)",
    ),
    PropertySpec::new(
        "target-duration",
        PropKind::Uint,
        "target segment duration in seconds (0 = cut at every keyframe)",
    ),
    PropertySpec::new(
        "playlist-length",
        PropKind::Uint,
        "segments listed in the playlist (0 = all)",
    ),
    PropertySpec::new(
        "max-files",
        PropKind::Uint,
        "segment files kept on disk (0 = all)",
    ),
    PropertySpec::new(
        "key-uri",
        PropKind::Str,
        "URI of the content key, written as the identity #EXT-X-KEY of an encrypted stream (SAMPLE-AES for cbcs fMP4 and for MPEG-TS, SAMPLE-AES-CTR for cenc); $KID$ becomes the hex key ID, which key rotation requires; the app serves the key there (empty = not written)",
    ),
    PropertySpec::new(
        "fairplay-key-uri",
        PropKind::Str,
        "FairPlay key URI (skd://...), written as the com.apple.streamingkeydelivery #EXT-X-KEY of a cbcs-encrypted fMP4 stream; $KID$ becomes the hex key ID, which key rotation requires (empty = not written)",
    ),
    PropertySpec::new(
        "encryption-iv",
        PropKind::Str,
        "IV of SAMPLE-AES MPEG-TS segments, 32 hex digits, written into the key-uri #EXT-X-KEY: the tsmux encryption-iv",
    ),
    PropertySpec::new(
        "part-target",
        PropKind::Uint,
        "LL-HLS part target in milliseconds: each CMAF chunk from mp4mux chunk-duration becomes an EXT-X-PART, and the HTTP server holds blocking reloads (0 = no parts)",
    )
    .with_default("0"),
    PropertySpec::new(
        "i-frame-playlist-location",
        PropKind::Str,
        "path of the #EXT-X-I-FRAMES-ONLY playlist listing each keyframe as a byte range of its segment, for trick play (empty = not written)",
    ),
    #[cfg(feature = "http-server")]
    PropertySpec::new(
        "http-address",
        PropKind::Str,
        "address the HTTP server listens on when http-port is set",
    )
    .with_default(HTTP_DEFAULT_ADDRESS),
    #[cfg(feature = "http-server")]
    PropertySpec::new(
        "http-port",
        PropKind::Uint,
        "serve the playlist and segments over HTTP on this port (0 = no server)",
    )
    .with_default("0")
    .with_range("0", "65535"),
];

impl PadTemplates for HlsSink {
    fn pad_templates() -> Vec<PadTemplate> {
        Vec::from([PadTemplate::sink(CapsSet::from_alternatives(
            accepted_caps(),
        ))])
    }
}
