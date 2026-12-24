// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! File source. Reads a file and emits its bytes as `DataFrame` chunks, the
//! playback half of recording (`FileSink` records, `FileSrc` replays). Feed an
//! Annex-B `.h264` recording through `H264Parse` to recover access units for
//! a decoder.
//!
//! A raw byte stream carries no caps, so the caller declares them at
//! construction (`FileSrc::new(path, caps)`); the source produces exactly
//! that declaration to the solver. Chunks carry no timing (`pts_ns` 0):
//! timing for a compressed stream is recovered downstream (parser/decoder),
//! matching how a raw recording loses per-frame boundaries.
//!
//! For a text pipeline / registry build the caps come from the
//! `bytestream-format` property instead: `mpegts` / `matroska` name the
//! container directly, and `auto` sniffs the file header at negotiation (the one
//! case `FileSrc` does I/O before `run`) so `filesrc location=x.webm
//! bytestream-format=auto ! matroskademux` works without naming the container.
//! The `caps` property declares any supported media type. A caps filter
//! connected to the source's only output link supplies its default value.

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;

use std::fs::File;
use std::io::{Read, Seek as _, SeekFrom};
use std::path::PathBuf;

use g2g_core::frame::Frame;
use g2g_core::runtime::{
    eos_then_wait_for_seek, flushing_only, SeekController, SeekFormat, SourceLoop,
};
use g2g_core::{
    ByteStreamEncoding, Caps, CapsConstraint, CapsSet, ConfigureOutcome, ElementMetadata,
    FrameTiming, G2gError, OutputSink, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec, VideoCodec,
};

use crate::filesink::{io_err, path_io_err};
use g2g_core::log::short_type_name;

/// Default read chunk size: large enough to amortize syscalls, small enough
/// that a parser downstream sees steady progress.
const DEFAULT_CHUNK_SIZE: usize = 64 * 1024;

/// # Example
///
/// ```no_run
/// use g2g_core::{ByteStreamEncoding, Caps};
/// use g2g_plugins::filesrc::FileSrc;
///
/// // gst-launch equivalent: filesrc location=clip.ts
/// let src = FileSrc::new(
///     "clip.ts",
///     Caps::ByteStream { encoding: ByteStreamEncoding::MpegTs },
/// )
/// .with_chunk_size(32 * 1024);
/// ```
#[derive(Debug)]
pub struct FileSrc {
    path: PathBuf,
    caps: Caps,
    /// The caps property and its preference-ordered alternatives.
    caps_override: Option<(String, CapsSet)>,
    /// `bytestream-format=auto`: sniff the container from the file header at
    /// negotiation, replacing `caps` with the detected `ByteStream{..}`.
    auto_detect: bool,
    /// `caps` is the container or Annex-B video stream the `location` extension
    /// names. At negotiation the file header is sniffed, and a different
    /// container it recognizes replaces `caps`: a transport stream saved as
    /// `.mpg` is still demuxed as one. A video stream of the same codec replaces
    /// it too, carrying the picture size its SPS gives.
    verify_extension: bool,
    /// `true` once the media type is pinned explicitly (the `new` caps argument or
    /// a `caps` or `bytestream-format` property). While `false` (a bare launch `filesrc`),
    /// setting `location` derives the type from the file extension, so
    /// `filesrc location=movie.mp4` / `subs.vtt` types without an explicit format.
    format_explicit: bool,
    chunk_size: usize,
    /// Chunks to emit before EOS; `u64::MAX` is unlimited.
    target_chunks: u64,
    configured: bool,
    /// Optional byte-offset seek channel. A `FileSrc` is a byte source, so
    /// a [`Seek`](g2g_core::Seek) it observes is in **BYTES** format: `start` is a
    /// file byte offset, not a timestamp. A downstream demuxer drives this to
    /// reposition the read for a time seek it resolved to a byte offset.
    seek: Option<SeekController>,
}

impl FileSrc {
    /// `caps` is the stream's declared format (e.g.
    /// `Caps::CompressedVideo { codec: H264, .. }` for an Annex-B
    /// elementary-stream recording); the file is opened in `run`, so
    /// construction has no filesystem side effects.
    pub fn new(path: impl Into<PathBuf>, caps: Caps) -> Self {
        Self {
            path: path.into(),
            caps,
            caps_override: None,
            auto_detect: false,
            verify_extension: false,
            // The caller pinned the caps, so `location` must not re-type it.
            format_explicit: true,
            chunk_size: DEFAULT_CHUNK_SIZE,
            target_chunks: u64::MAX,
            configured: false,
            seek: None,
        }
    }

    /// A launch-registry `filesrc` with no pinned type: the media type is
    /// derived from the `location` extension unless a `bytestream-format` property
    /// overrides it, so `filesrc location=X.mp4 ! decodebin` and
    /// `filesrc location=X.vtt ! subparse` type without an explicit format. An
    /// unknown or missing extension types by content sniffing at negotiation.
    pub fn untyped() -> Self {
        Self {
            path: PathBuf::new(),
            caps: Caps::ByteStream {
                encoding: ByteStreamEncoding::MpegTs,
            },
            caps_override: None,
            auto_detect: false,
            verify_extension: false,
            format_explicit: false,
            chunk_size: DEFAULT_CHUNK_SIZE,
            target_chunks: u64::MAX,
            configured: false,
            seek: None,
        }
    }

    /// Make the source byte-seekable: `run` polls `controller` between
    /// chunks and, on a flushing seek, emits `Flush`, repositions the file read
    /// to `seek.start` (a **byte** offset, since `FileSrc` is a byte source), and
    /// resumes. A downstream demuxer that resolved a time seek to a byte offset
    /// holds a clone of this controller to drive the reposition.
    pub fn with_seek(mut self, controller: SeekController) -> Self {
        self.seek = Some(controller);
        self
    }

    /// Resolve `bytestream-format=auto`: read the file header once and sniff the
    /// container, replacing `caps`. A no-op unless auto mode is armed; idempotent
    /// (clears the flag), so calling it from both negotiation entry points reads
    /// the header at most once.
    fn resolve_auto_caps(&mut self) -> Result<(), G2gError> {
        if self.verify_extension {
            let header = read_file_header(&self.path, short_type_name::<Self>())?;
            self.verify_extension_against(&header);
        }
        if !self.auto_detect {
            return Ok(());
        }
        let header = read_file_header(&self.path, short_type_name::<Self>())?;
        self.caps = match file_caps_from_header(&header) {
            Some(caps) => caps,
            // gst's filesrc hands unrecognized content on as plain bytes
            None if !self.format_explicit => Caps::ByteStream {
                encoding: ByteStreamEncoding::Raw,
            },
            None => return Err(G2gError::CapsMismatch),
        };
        self.auto_detect = false;
        Ok(())
    }

    /// Replace the extension's container with the one `header` holds, when the
    /// sniff recognizes a container at all, and an extension's video stream with
    /// the sniffed one of the same codec. Anything else keeps the extension.
    fn verify_extension_against(&mut self, header: &[u8]) {
        self.verify_extension = false;
        let Some(sniffed) = file_caps_from_header(header) else {
            return;
        };
        let replaces = match (&self.caps, &sniffed) {
            (Caps::ByteStream { .. }, Caps::ByteStream { encoding }) => {
                *encoding != ByteStreamEncoding::Raw
            }
            (
                Caps::CompressedVideo { codec, .. },
                Caps::CompressedVideo {
                    codec: sniffed_codec,
                    ..
                },
            ) => codec == sniffed_codec,
            _ => false,
        };
        if replaces {
            self.caps = sniffed;
        }
    }

    /// Bytes per emitted `DataFrame`. Clamped to 1 so a misconfigured zero
    /// cannot spin without progress.
    pub fn with_chunk_size(mut self, bytes: usize) -> Self {
        self.chunk_size = bytes.max(1);
        self
    }

    // sniffed content can also be raw data, which a raw parser downstream picks
    fn offered_caps(&self) -> CapsSet {
        if let Some((_, set)) = &self.caps_override {
            return set.clone();
        }
        let raw = Caps::ByteStream {
            encoding: ByteStreamEncoding::Raw,
        };
        let is_sniffed = !self.format_explicit && caps_from_extension(&self.path).is_none();
        if is_sniffed && self.caps != raw {
            return CapsSet::from_alternatives(alloc::vec![self.caps.clone(), raw]);
        }
        CapsSet::one(self.caps.clone())
    }

    fn stated_caps(&self) -> &Caps {
        match &self.caps_override {
            Some((_, set)) => &set.alternatives()[0],
            None => &self.caps,
        }
    }
}

impl SourceLoop for FileSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        if let Err(e) = self.resolve_auto_caps() {
            return core::future::ready(Err(e));
        }
        core::future::ready(Ok(self.stated_caps().clone()))
    }

    /// Produces the declared caps (or, in `auto` mode, the sniffed container).
    /// Synchronous override; auto mode reads the file header once here, otherwise
    /// the file is opened in `run`.
    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        let result = match self.resolve_auto_caps() {
            Ok(()) => Ok(CapsConstraint::Produces(self.offered_caps())),
            Err(e) => Err(e),
        };
        core::future::ready(result)
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn seek_format(&self) -> Option<SeekFormat> {
        Some(SeekFormat::Bytes)
    }

    fn set_seek(&mut self, controller: SeekController) {
        self.seek = Some(controller);
    }

    /// Expose the container caps set by `bytestream-format`, so a
    /// downstream `decodebin` auto-plugs the right demuxer. `None` in
    /// `bytestream-format=auto` mode, where the container is only known after
    /// sniffing the file header at run time.
    fn configured_output_caps(&self) -> Option<Caps> {
        (!self.auto_detect).then(|| self.stated_caps().clone())
    }

    /// Parse-time caps for `decodebin`: sniff a `bytestream-format=auto`
    /// header now (reading the file), so the demuxer is picked from the real
    /// content rather than a possibly-wrong extension. Content the sniff does not
    /// recognize is an error, an unreadable file returns `None`.
    fn probe_output_caps(&mut self) -> Result<Option<Caps>, G2gError> {
        if !self.auto_detect && !self.verify_extension {
            return Ok(self.configured_output_caps());
        }
        // an unreadable file still fails at run, naming its path
        let Ok(header) = read_file_header(&self.path, short_type_name::<Self>()) else {
            return Ok(None);
        };
        if self.verify_extension {
            self.verify_extension_against(&header);
        }
        if self.auto_detect {
            self.caps = file_caps_from_header(&header).ok_or(G2gError::CapsMismatch)?;
            self.auto_detect = false;
        }
        Ok(self.configured_output_caps())
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }

            let mut file = File::open(&self.path)
                .map_err(|e| path_io_err(short_type_name::<Self>(), "open", &self.path, e))?;
            // The file size bounds a downstream demuxer's byte-offset guesses; an
            // unreadable metadata just leaves the length unknown.
            if let (Some(ctl), Ok(meta)) = (self.seek.as_ref(), file.metadata()) {
                ctl.set_stream_len(meta.len());
            }
            let mut sequence = 0u64;
            loop {
                // Checked before the seek handling so num-buffers=0 emits nothing
                // and ends at once, instead of reading a chunk first.
                if sequence >= self.target_chunks {
                    break;
                }

                // A flushing byte-seek repositions the read before the next chunk
                // (GStreamer BYTES-format seek: `start` is a file offset). Emit
                // `Flush` so a downstream demuxer drops its parse buffer and
                // re-syncs from the new position.
                if let Some(seek) = self.seek.as_ref().and_then(|c| c.take_seek(flushing_only)) {
                    out.push(PipelinePacket::Flush).await?;
                    file.seek(SeekFrom::Start(seek.start)).map_err(io_err)?;
                    continue; // re-evaluate from the repositioned offset
                }

                let mut buf = alloc::vec![0u8; self.chunk_size];
                let mut filled = 0usize;
                // A reader may return short reads; fill the chunk until EOF
                // so every frame but the last is exactly chunk_size.
                while filled < buf.len() {
                    let n = file.read(&mut buf[filled..]).map_err(io_err)?;
                    if n == 0 {
                        break;
                    }
                    filled += n;
                }
                if filled == 0 {
                    // EOF: honor a seek that arrived as the read drained (a
                    // reposition before ending), else end the stream.
                    if self.seek.as_ref().is_some_and(SeekController::has_pending) {
                        continue;
                    }
                    if !eos_then_wait_for_seek(self.seek.as_ref(), out).await? {
                        return Ok(sequence);
                    }
                    continue;
                }
                buf.truncate(filled);

                let frame = Frame::from_system_bytes(
                    buf,
                    FrameTiming {
                        // Stamped so downstream sinks can record
                        // glass-to-glass latency; this module implies std.
                        arrival_ns: g2g_core::metrics::monotonic_ns(),
                        ..FrameTiming::default()
                    },
                    sequence,
                );
                sequence += 1;
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }

            out.push(PipelinePacket::Eos).await?;
            Ok(sequence)
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        FILESRC_PROPS
    }

    fn metadata(&self) -> ElementMetadata {
        ElementMetadata::new(
            "File source",
            "Source/File",
            "Reads a local file as a byte stream",
            crate::AARON_BOXER,
        )
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        match name {
            "location" => {
                self.path = PathBuf::from(value.as_str().ok_or(PropError::Type)?);
                // Derive the type from the extension unless it was pinned
                // explicitly (M478); an unknown extension arms content sniffing at
                // negotiation, so a mis-named / extensionless elementary stream
                // (e.g. a `.jsv` JVT conformance vector) still types by content.
                if !self.format_explicit {
                    match caps_from_extension(&self.path) {
                        Some(caps) => {
                            self.verify_extension =
                                names_container(&caps) || names_annexb_video(&caps);
                            self.caps = caps;
                            self.auto_detect = false;
                        }
                        None => {
                            self.verify_extension = false;
                            self.auto_detect = true;
                        }
                    }
                }
                Ok(())
            }
            "caps" => {
                let text = value.as_str().ok_or(PropError::Type)?;
                let set = crate::capsfilter::parse_caps_set(text)
                    .filter(|set| !set.alternatives().is_empty())
                    .ok_or(PropError::Value)?;
                self.caps_override = Some((text.into(), set));
                self.format_explicit = true;
                self.verify_extension = false;
                self.auto_detect = false;
                Ok(())
            }
            "bytestream-format" => {
                let caps = match value.as_str().ok_or(PropError::Type)? {
                    "auto" => None,
                    PLAIN_TEXT_FORMAT => Some(PLAIN_TEXT_CAPS),
                    s => Some(bytestream_format_caps(s).ok_or(PropError::Value)?),
                };
                // An explicit format pins the type; a later `location` won't re-type.
                self.format_explicit = true;
                self.verify_extension = false;
                self.caps_override = None;
                self.auto_detect = caps.is_none();
                if let Some(caps) = caps {
                    self.caps = caps;
                }
                Ok(())
            }
            "blocksize" => {
                let bytes = value.as_uint().ok_or(PropError::Type)?;
                if bytes == 0 {
                    return Err(PropError::Value);
                }
                self.chunk_size = bytes.min(1 << 30) as usize;
                Ok(())
            }
            "num-buffers" => crate::numbuffers::set_num_buffers(&mut self.target_chunks, &value),
            _ => Err(PropError::Unknown),
        }
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "location" => Some(PropValue::Str(self.path.to_string_lossy().into_owned())),
            "blocksize" => Some(PropValue::Uint(self.chunk_size as u64)),
            "num-buffers" => Some(crate::numbuffers::get_num_buffers(self.target_chunks)),
            "caps" => self
                .caps_override
                .as_ref()
                .map(|(text, _)| PropValue::Str(text.clone())),
            "bytestream-format" => {
                if self.auto_detect {
                    return Some(PropValue::Str("auto".into()));
                }
                match self.stated_caps() {
                    caps if *caps == PLAIN_TEXT_CAPS => {
                        Some(PropValue::Str(PLAIN_TEXT_FORMAT.into()))
                    }
                    caps => bytestream_format_name(caps).map(|name| PropValue::Str(name.into())),
                }
            }
            _ => None,
        }
    }
}

/// The `bytestream-format` value that types the file as plain UTF-8 text, for
/// prose whose extension is not `.txt` (content sniffing never claims prose).
const PLAIN_TEXT_FORMAT: &str = "text";

pub(crate) const PLAIN_TEXT_CAPS: Caps = Caps::Text {
    format: g2g_core::TextFormat::Utf8,
};

/// `FileSrc`'s settable properties: the input file path, and the
/// container of a raw byte stream (so a text pipeline can feed a demuxer).
static FILESRC_PROPS: &[PropertySpec] = &[
    PropertySpec::new("location", PropKind::Str, "input file path"),
    PropertySpec::new("caps", PropKind::Str, "output caps in gst-launch syntax"),
    PropertySpec::new(
        "bytestream-format",
        PropKind::Str,
        "container of a raw byte stream: mpegts | matroska | ogg | flv | raw | auto (sniff the header), or text for plain UTF-8 text",
    ),
    PropertySpec::new(
        "blocksize",
        PropKind::Uint,
        "bytes per emitted DataFrame chunk",
    )
    .with_default("65536")
    .with_range("1", "1073741824"),
    crate::numbuffers::num_buffers_property("chunks to emit then EOS (-1 = forever)"),
];

/// Sniff a file's own header for its media type: a container (-> `ByteStream`),
/// a subtitle document (-> `Text`) or an elementary stream, so
/// `bytestream-format=auto` and `splitfilesrc`'s first part both type from
/// content rather than a possibly-wrong extension. Shared so the two cannot
/// drift, including the seekable-file correction below.
pub(crate) fn sniff_file_caps(
    path: &std::path::Path,
    element: &'static str,
) -> Result<Caps, G2gError> {
    let header = read_file_header(path, element)?;
    file_caps_from_header(&header).ok_or(G2gError::CapsMismatch)
}

fn read_file_header(
    path: &std::path::Path,
    element: &'static str,
) -> Result<alloc::vec::Vec<u8>, G2gError> {
    let mut file = File::open(path).map_err(|e| path_io_err(element, "open", path, e))?;
    crate::typefind::read_sniff_window(&mut file).map_err(io_err)
}

fn file_caps_from_header(header: &[u8]) -> Option<Caps> {
    let caps = crate::typefind::sniff_caps(header)?;
    // A file is seekable, so a sniffed ISO-BMFF stream is the whole-file `Mp4`
    // form (demuxed by `mp4demux`), not the streaming `IsoBmff` form (which
    // `fmp4demux` consumes for live HLS / DASH).
    if caps
        == (Caps::ByteStream {
            encoding: ByteStreamEncoding::IsoBmff,
        })
    {
        return Some(Caps::ByteStream {
            encoding: ByteStreamEncoding::Mp4,
        });
    }
    Some(caps)
}

/// Derive the media type from a file extension, so a bare launch
/// `filesrc location=X` types without an explicit `bytestream-format`. Containers
/// map to `Caps::ByteStream`, subtitle documents and plain text to `Caps::Text`,
/// raw Annex-B elementary streams to `Caps::CompressedVideo` at a fixable `Range`
/// placeholder geometry (never `Any`, which cannot fixate; the parser refines
/// via SPS); an unknown extension returns `None`, and the caller then
/// content-sniffs the header. String-only, so it costs no filesystem read at
/// parse time.
pub(crate) fn caps_from_extension(path: &std::path::Path) -> Option<Caps> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    let encoding = match ext.as_str() {
        "ts" | "m2ts" | "mts" => ByteStreamEncoding::MpegTs,
        "mkv" | "webm" => ByteStreamEncoding::Matroska,
        "ogg" | "oga" | "opus" => ByteStreamEncoding::Ogg,
        "flv" => ByteStreamEncoding::Flv,
        // `.m4v` is absent: it names both an MP4 and a raw MPEG-4 Part 2 stream,
        // and sniffing tells them apart.
        "mp4" | "m4a" | "mov" | "qt" => ByteStreamEncoding::Mp4,
        "ivf" => ByteStreamEncoding::Ivf,
        "mpg" | "mpeg" | "vob" => ByteStreamEncoding::MpegPs,
        "mxf" => ByteStreamEncoding::Mxf,
        "y4m" => ByteStreamEncoding::Y4m,
        "aiff" | "aif" | "aifc" => ByteStreamEncoding::Aiff,
        "au" | "snd" => ByteStreamEncoding::Au,
        // A headerless dump: the shape comes from `rawvideoparse` /
        // `rawaudioparse` properties, not from the file.
        "yuv" | "pcm" | "raw" => ByteStreamEncoding::Raw,
        "flac" => {
            return Some(crate::typefind::elementary_audio_caps(
                g2g_core::AudioFormat::Flac,
            ))
        }
        // `.mjpg` / `.mjpeg` are deliberately absent: a multipart MJPEG stream
        // uses them, and sniffing types that correctly.
        "jpg" | "jpeg" => return Some(crate::typefind::elementary_video_caps(VideoCodec::Mjpeg)),
        "png" => return Some(crate::typefind::elementary_video_caps(VideoCodec::Png)),
        "gif" => return Some(crate::typefind::elementary_video_caps(VideoCodec::Gif)),
        "svg" => return Some(crate::typefind::elementary_video_caps(VideoCodec::Svg)),
        "webp" => return Some(crate::typefind::elementary_video_caps(VideoCodec::WebP)),
        "jp2" | "jph" | "j2k" | "j2c" | "jpc" | "jhc" => {
            return Some(crate::typefind::elementary_video_caps(VideoCodec::Jpeg2000))
        }
        "dpx" => return Some(crate::typefind::elementary_video_caps(VideoCodec::Dpx)),
        "tif" | "tiff" => return Some(crate::typefind::elementary_video_caps(VideoCodec::Tiff)),
        "exr" => return Some(crate::typefind::elementary_video_caps(VideoCodec::Exr)),
        "bmp" => return Some(crate::typefind::elementary_video_caps(VideoCodec::Bmp)),
        "pnm" | "ppm" | "pgm" | "pbm" => {
            return Some(crate::typefind::elementary_video_caps(VideoCodec::Pnm))
        }
        "h264" | "264" | "avc" => {
            return Some(crate::typefind::elementary_video_caps(VideoCodec::H264))
        }
        "h265" | "265" | "hevc" => {
            return Some(crate::typefind::elementary_video_caps(VideoCodec::H265))
        }
        "h266" | "266" | "vvc" => {
            return Some(crate::typefind::elementary_video_caps(VideoCodec::H266))
        }
        // Plain prose matches no subtitle syntax, so content sniffing can never
        // reach it: only the extension or `bytestream-format=text` declares it.
        "txt" | "text" => return Some(PLAIN_TEXT_CAPS),
        "json" | "ndjson" => return Some(Caps::Json { format: None }),
        "vtt" => {
            return Some(Caps::Text {
                format: g2g_core::TextFormat::WebVtt,
            })
        }
        "srt" => {
            return Some(Caps::Text {
                format: g2g_core::TextFormat::Srt,
            })
        }
        "ass" | "ssa" => {
            return Some(Caps::Text {
                format: g2g_core::TextFormat::Ssa,
            })
        }
        "ttml" | "dfxp" => {
            return Some(Caps::Text {
                format: g2g_core::TextFormat::Ttml,
            })
        }
        _ => return None,
    };
    Some(Caps::ByteStream { encoding })
}

/// Whether `caps` is a container, the one kind of extension typing a content sniff
/// can correct. A headerless `Raw` dump has no magic to check against.
fn names_container(caps: &Caps) -> bool {
    matches!(caps, Caps::ByteStream { encoding } if *encoding != ByteStreamEncoding::Raw)
}

fn names_annexb_video(caps: &Caps) -> bool {
    matches!(
        caps,
        Caps::CompressedVideo {
            codec: VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H266,
            ..
        }
    )
}

/// Parse a `bytestream-format` value to an encoding (the `auto` value is handled
/// separately in `set_property`). Shared with the TCP byte-stream sources, which
/// take the same property.
fn encoding_from_str(s: &str) -> Option<ByteStreamEncoding> {
    match s {
        "mpegts" | "ts" => Some(ByteStreamEncoding::MpegTs),
        "matroska" | "mkv" | "webm" => Some(ByteStreamEncoding::Matroska),
        "ogg" | "opus" => Some(ByteStreamEncoding::Ogg),
        "flv" => Some(ByteStreamEncoding::Flv),
        // A file MP4 / QuickTime is whole-file (progressive or fragmented);
        // `isobmff` / `cmaf` / `fmp4` name the streaming (incremental) form.
        "mp4" | "mov" | "qt" | "m4v" => Some(ByteStreamEncoding::Mp4),
        "isobmff" | "cmaf" | "fmp4" => Some(ByteStreamEncoding::IsoBmff),
        "ivf" => Some(ByteStreamEncoding::Ivf),
        "iv8" => Some(ByteStreamEncoding::Iv8),
        "mxf" => Some(ByteStreamEncoding::Mxf),
        "mpegps" | "ps" | "mpg" | "vob" => Some(ByteStreamEncoding::MpegPs),
        "wav" => Some(ByteStreamEncoding::Wav),
        "aiff" | "aif" | "aifc" => Some(ByteStreamEncoding::Aiff),
        "au" | "snd" => Some(ByteStreamEncoding::Au),
        "y4m" | "yuv4mpeg" => Some(ByteStreamEncoding::Y4m),
        "multipart" | "mpjpeg" => Some(ByteStreamEncoding::Multipart),
        "srtp" => Some(ByteStreamEncoding::Srtp),
        "rtcp" => Some(ByteStreamEncoding::Rtcp),
        "srtcp" => Some(ByteStreamEncoding::Srtcp),
        "dtls" => Some(ByteStreamEncoding::Dtls),
        "raw" | "yuv" | "pcm" => Some(ByteStreamEncoding::Raw),
        _ => None,
    }
}

const RTP_BYTESTREAM_FORMAT: &str = "rtp";

pub(crate) fn bytestream_format_caps(name: &str) -> Option<Caps> {
    if name == RTP_BYTESTREAM_FORMAT {
        return Some(Caps::ANY_RTP);
    }
    encoding_from_str(name).map(|encoding| Caps::ByteStream { encoding })
}

pub(crate) fn bytestream_format_name(caps: &Caps) -> Option<&'static str> {
    match caps {
        Caps::ByteStream { encoding } => Some(encoding_to_str(*encoding)),
        Caps::Rtp { .. } => Some(RTP_BYTESTREAM_FORMAT),
        _ => None,
    }
}

/// The canonical `bytestream-format` string for an encoding.
fn encoding_to_str(encoding: ByteStreamEncoding) -> &'static str {
    match encoding {
        ByteStreamEncoding::MpegTs => "mpegts",
        ByteStreamEncoding::Matroska => "matroska",
        ByteStreamEncoding::Ogg => "ogg",
        ByteStreamEncoding::Flv => "flv",
        ByteStreamEncoding::IsoBmff => "isobmff",
        ByteStreamEncoding::Mp4 => "mp4",
        ByteStreamEncoding::Ivf => "ivf",
        ByteStreamEncoding::MpegPs => "mpegps",
        ByteStreamEncoding::Wav => "wav",
        ByteStreamEncoding::Aiff => "aiff",
        ByteStreamEncoding::Au => "au",
        ByteStreamEncoding::Y4m => "y4m",
        ByteStreamEncoding::Multipart => "multipart",
        ByteStreamEncoding::Srtp => "srtp",
        ByteStreamEncoding::Rtcp => "rtcp",
        ByteStreamEncoding::Srtcp => "srtcp",
        ByteStreamEncoding::Dtls => "dtls",
        ByteStreamEncoding::Iv8 => "iv8",
        ByteStreamEncoding::Mxf => "mxf",
        ByteStreamEncoding::Raw => "raw",
        // Only encodings produced by `encoding_from_str` / sniffing are stored,
        // so any future `ByteStreamEncoding` variant cannot reach here.
        _ => unreachable!("filesrc names only encodings it recognized"),
    }
}
